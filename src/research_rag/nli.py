"""Optional multilingual natural language inference over literal quotes."""

from __future__ import annotations

import importlib.util
import math
import os
import threading
from typing import Protocol

from research_rag.onnx_support import (
    OnnxModelError,
    OnnxSequenceModel,
    choose_backend,
    find_model_file,
    load_tokenizer,
    onnxruntime_available,
    resolve_threads,
)
from research_rag.rerank import resolve_device, warn_once

DEFAULT_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
ENV_NLI = "RESEARCH_RAG_NLI"
ENV_NLI_BACKEND = "RESEARCH_RAG_NLI_BACKEND"
_MAX_LENGTH = 512
_BATCH_SIZE = 8
_LABELS = {"entailment", "neutral", "contradiction"}

NliScores = dict[str, float]


class NliScorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
        """Return probabilities per (premise, hypothesis), or [] when unavailable."""


class NullNliScorer:
    """Signal callers to use their existing verification path."""

    def score(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
        return []


def _label_order(id2label: dict) -> list[str]:
    labels = {int(index): label.strip().lower() for index, label in id2label.items()}
    if set(labels) != set(range(3)) or set(labels.values()) != _LABELS:
        raise ValueError("NLI model must define entailment, neutral and contradiction in id2label")
    return [labels[index] for index in range(3)]


class _HypothesisTooLong(ValueError):
    pass


def _premise_windows(tokenizer, premises: list[str], hypotheses: list[str],
                     max_length: int) -> list[str]:
    # The premise is already the selected sentence window, centered on the
    # evidence by construction. Preserve it in full whenever it fits.
    special_tokens = tokenizer.num_special_tokens_to_add(pair=True)
    lengths = tokenizer(hypotheses, add_special_tokens=False, verbose=False)["input_ids"]
    budgets = [max_length - special_tokens - len(tokens) for tokens in lengths]
    if min(budgets) < 1:
        raise _HypothesisTooLong
    offsets = tokenizer(
        premises, add_special_tokens=False, return_offsets_mapping=True, verbose=False,
    )["offset_mapping"]
    windows = []
    for premise, spans, budget in zip(premises, offsets, budgets, strict=True):
        if len(spans) > budget:
            first = (len(spans) - budget) // 2
            premise = premise[spans[first][0]:spans[first + budget - 1][1]]
        windows.append(premise)
    return windows


def _softmax(values: list[float]) -> list[float]:
    peak = max(values)
    exps = [math.exp(value - peak) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def _nli_logits_to_scores(logits, labels: list[str]) -> list[NliScores]:
    """Apply the same softmax as the PyTorch backend to identical logits."""
    return [dict(zip(labels, _softmax([float(value) for value in row]), strict=True))
            for row in logits]


def _torch_backend_available() -> bool:
    try:
        return (importlib.util.find_spec("torch") is not None
                and importlib.util.find_spec("transformers") is not None)
    except (ImportError, ValueError):
        # A module is present in sys.modules without a real spec (test stubs).
        return True


class _TransformersNli:
    def __init__(self, name: str, device: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, torch_dtype=torch.float32,
        )
        self.labels = _label_order(self.model.config.id2label)
        self.max_length = min(_MAX_LENGTH, getattr(self.model.config, "max_position_embeddings", _MAX_LENGTH))
        self.model.to(self.device).eval()

    def _premise_windows(self, premises: list[str], hypotheses: list[str]) -> list[str]:
        return _premise_windows(self.tokenizer, premises, hypotheses, self.max_length)

    def score(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
        import torch

        scores = []
        with torch.inference_mode():
            for start in range(0, len(pairs), _BATCH_SIZE):
                premises, hypotheses = map(list, zip(*pairs[start:start + _BATCH_SIZE], strict=True))
                inputs = self.tokenizer(
                    self._premise_windows(premises, hypotheses), hypotheses,
                    padding=True, truncation="only_first", max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                probabilities = self.model(**inputs).logits.softmax(dim=-1).tolist()
                scores.extend(dict(zip(self.labels, row, strict=True)) for row in probabilities)
        return scores


class CrossEncoderNliScorer:
    """Load once on demand and fall back for the process after a backend error."""

    def __init__(self, name: str = DEFAULT_NLI_MODEL, device: str = "cpu"):
        self.name = name
        self.requested_device = device
        self.device: str | None = None  # set after a successful prediction
        self._backend: _TransformersNli | NullNliScorer | None = None
        self._lock = threading.Lock()

    def score(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
        if not pairs:
            return []
        with self._lock:
            try:
                if self._backend is None:
                    self._backend = _TransformersNli(self.name, self.requested_device)
                scores = self._backend.score(pairs)
                if scores and isinstance(self._backend, _TransformersNli):
                    self.device = self._backend.device
                return scores
            except _HypothesisTooLong:
                # The full claim must fit. Use the existing audit for this request.
                return []
            except Exception as exc:  # noqa: BLE001 - optional backend errors vary
                self._backend = NullNliScorer()
                detail = " ".join(str(exc).split())[:160]
                warn_once(
                    f"NLI {self.name} unavailable, using existing verification. "
                    f"Install the 'nli' extra if needed ({type(exc).__name__}: {detail})."
                )
                return self._backend.score(pairs)


class _OnnxNli:
    def __init__(self, name: str, threads: int = 0, *, session=None, tokenizer=None):
        self.name = name
        self.model = session or OnnxSequenceModel(name, threads=threads)
        self.tokenizer = tokenizer or load_tokenizer(name)
        labels = getattr(self.model, "labels", None)
        if not labels or {str(label).strip().lower() for label in labels} != _LABELS:
            raise ValueError("ONNX metadata must define entailment, neutral and contradiction labels")
        self.labels = [str(label).strip().lower() for label in labels]
        self.max_length = min(_MAX_LENGTH, int(getattr(self.model, "max_length", _MAX_LENGTH) or _MAX_LENGTH))

    def score(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
        scores: list[NliScores] = []
        for start in range(0, len(pairs), _BATCH_SIZE):
            premises, hypotheses = map(list, zip(*pairs[start:start + _BATCH_SIZE], strict=True))
            windows = _premise_windows(self.tokenizer, premises, hypotheses, self.max_length)
            inputs = self.tokenizer(
                windows, hypotheses, padding=True, truncation="only_first",
                max_length=self.max_length, return_tensors="np",
            )
            scores.extend(_nli_logits_to_scores(self.model.run(dict(inputs)), self.labels))
        return scores

    def close(self) -> None:
        close = getattr(self.model, "close", None)
        if close is not None:
            close()


class OnnxNliScorer:
    """ONNX Runtime CPU NLI scorer; loads lazily and degrades on backend errors."""

    def __init__(self, name: str = DEFAULT_NLI_MODEL, *, threads: int = 0,
                 session=None, tokenizer=None):
        self.name = name
        self.requested_threads = threads
        self.device = "cpu"
        self._session = session
        self._tokenizer = tokenizer
        self._backend: _OnnxNli | NullNliScorer | None = None
        self._lock = threading.Lock()

    def score(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
        if not pairs:
            return []
        with self._lock:
            try:
                if self._backend is None:
                    self._backend = _OnnxNli(
                        self.name, self.requested_threads,
                        session=self._session, tokenizer=self._tokenizer,
                    )
                return self._backend.score(pairs)
            except _HypothesisTooLong:
                # The full claim must fit. Use the existing audit for this request.
                return []
            except Exception as exc:  # noqa: BLE001 - optional backend errors vary
                self._backend = NullNliScorer()
                detail = " ".join(str(exc).split())[:160]
                warn_once(
                    f"ONNX NLI {self.name} unavailable, using existing verification. "
                    f"Install the 'onnx' extra if needed ({type(exc).__name__}: {detail})."
                )
                return []

    def close(self) -> None:
        backend = self._backend
        self._backend = None
        close = getattr(backend, "close", None)
        if close is not None:
            close()


_CACHE: dict[tuple, NliScorer] = {}
_CACHE_LOCK = threading.Lock()


def configured_nli_name(config) -> str:
    override = os.environ.get(ENV_NLI)
    if override is not None:
        return override.strip() or "none"
    return config.nli_model.strip() or "none"


def configured_nli_backend(config) -> str:
    override = os.environ.get(ENV_NLI_BACKEND)
    value = override if override is not None else getattr(config, "nli_backend", "auto")
    return (value or "auto").strip().lower()


def load_nli_scorer(config) -> NliScorer:
    """Return a process-wide scorer for each model, backend and device."""
    name = configured_nli_name(config)
    if name.lower() == "none":
        return NullNliScorer()
    requested = configured_nli_backend(config)
    backend = choose_backend(
        requested,
        onnx_ok=onnxruntime_available(),
        model_ok=find_model_file(name) is not None,
        torch_ok=_torch_backend_available(),
    )
    if backend == "none":
        if requested == "onnx":
            warn_once(
                f"ONNX NLI {name} is unavailable; install 'research-rag[onnx]' and run "
                "'research-rag export-onnx --model nli'; using existing verification"
            )
        else:
            warn_once(
                f"NLI {name} is unavailable: install 'research-rag[nli]' or export ONNX "
                "with 'research-rag export-onnx --model nli'; using existing verification"
            )
        return NullNliScorer()
    key = ((name, "onnx", resolve_threads(getattr(config, "nli_threads", 0)))
           if backend == "onnx" else (name, "torch", config.nli_device))
    with _CACHE_LOCK:
        scorer = _CACHE.get(key)
        if scorer is None:
            if backend == "onnx":
                scorer = OnnxNliScorer(name, threads=key[2])
            else:
                scorer = CrossEncoderNliScorer(name, config.nli_device)
            _CACHE[key] = scorer
        return scorer

"""Optional cross-encoder reranking of fused retrieval candidates.

The cross-encoder backend needs the ``rerank`` extra (``sentence-transformers``).
Without it, or when the model cannot be loaded (for example, no internet on the
first download), retrieval falls back to :class:`NullReranker`, which keeps the
fused order. Scores are sigmoid-normalized to ``[0, 1]`` so a single abstention
threshold works across queries.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import threading
from typing import Protocol, runtime_checkable

from research_rag.onnx_support import (
    OnnxModelError,
    OnnxSequenceModel,
    choose_backend,
    find_model_file,
    load_tokenizer,
    onnxruntime_available,
    resolve_threads,
)

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
ENV_RERANKER = "RESEARCH_RAG_RERANKER"
ENV_RERANK_DEVICE = "RESEARCH_RAG_RERANK_DEVICE"
ENV_RERANK_BACKEND = "RESEARCH_RAG_RERANK_BACKEND"
_MIN_FREE_CUDA_BYTES = int(2.5 * 1024 ** 3)
_MAX_LENGTH = 512
# Generous bound on characters sent to the tokenizer; the model truncates to
# 512 tokens anyway, this only avoids tokenizing very long passages in full.
_MAX_PASSAGE_CHARS = 4000
_DISABLED_VALUES = {"", "none", "off", "false", "0"}


class RerankerUnavailable(RuntimeError):
    """Raised when a reranker backend cannot score (missing extra, load failure)."""


@runtime_checkable
class Reranker(Protocol):
    name: str
    enabled: bool

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score in [0, 1] per passage (higher is better)."""


class NullReranker:
    """No-op reranker: callers keep the fused retrieval order."""

    name = "none"
    enabled = False

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [0.0] * len(passages)


def sentence_transformers_available() -> bool:
    try:
        return importlib.util.find_spec("sentence_transformers") is not None
    except (ImportError, ValueError):
        return False


def default_reranker_name() -> str:
    return DEFAULT_RERANKER_MODEL if sentence_transformers_available() else "none"


_warned: set[str] = set()


def warn_once(message: str) -> None:
    """Print a one-line warning to stderr once per process."""
    if message in _warned:
        return
    _warned.add(message)
    print(f"research-rag: {message}", file=sys.stderr, flush=True)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def _truncate(text: str) -> str:
    if len(text) <= _MAX_PASSAGE_CHARS:
        return text
    cut = text[:_MAX_PASSAGE_CHARS]
    space = cut.rfind(" ")
    return cut[:space] if space > _MAX_PASSAGE_CHARS // 2 else cut


def resolve_device(requested: str) -> str:
    """Map ``auto|cpu|cuda`` to a concrete device.

    ``auto`` picks CUDA only when there is enough free memory left next to the
    local LLM; otherwise CPU, which is slower but never competes with Ollama.
    """
    requested = (requested or "auto").strip().lower()
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    if requested == "cuda":
        return "cuda"
    try:
        free, _total = torch.cuda.mem_get_info()
    except Exception:  # noqa: BLE001 - driver quirks must not break retrieval
        return "cpu"
    return "cuda" if free > _MIN_FREE_CUDA_BYTES else "cpu"


class CrossEncoderReranker:
    """``sentence_transformers.CrossEncoder`` loaded lazily on first use."""

    enabled = True

    def __init__(self, model: str = DEFAULT_RERANKER_MODEL, *, device: str = "auto", batch_size: int = 16):
        self.name = model
        self.requested_device = device
        self.batch_size = max(1, int(batch_size))
        self.device: str | None = None
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return self._model
        if not self.enabled:
            raise RerankerUnavailable(f"reranker {self.name} is disabled")
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                self._disable("sentence-transformers is not installed (pip install 'research-rag[rerank]')")
                raise RerankerUnavailable(str(exc)) from exc
            device = resolve_device(self.requested_device)
            try:
                from transformers.utils import logging as hf_logging

                hf_logging.disable_progress_bar()  # keep CLI/JSON output clean
            except Exception:  # noqa: BLE001
                pass
            try:
                try:  # cached copy first: works offline and skips a Hub round-trip
                    model = CrossEncoder(self.name, device=device, max_length=_MAX_LENGTH,
                                         local_files_only=True)
                except Exception:  # noqa: BLE001 - not cached yet (or old API): normal load
                    model = CrossEncoder(self.name, device=device, max_length=_MAX_LENGTH)
                if device == "cuda":
                    model.half() if hasattr(model, "half") else model.model.half()
            except Exception as exc:  # noqa: BLE001 - download/load errors vary by backend
                self._disable(f"could not load {self.name} ({type(exc).__name__}: {str(exc)[:160]})")
                raise RerankerUnavailable(str(exc)) from exc
            self.device = device
            self._model = model
        return self._model

    def _disable(self, reason: str) -> None:
        self.enabled = False
        warn_once(f"reranker unavailable, using fused retrieval order: {reason}")

    def _predict(self, model, pairs: list[tuple[str, str]]) -> list[float]:
        import torch

        identity = torch.nn.Identity()
        try:
            raw = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False,
                                activation_fn=identity)
        except TypeError:  # sentence-transformers 3.x
            raw = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False,
                                activation_fct=identity)
        return [_sigmoid(float(value)) for value in list(raw)]

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = self._load()
        pairs = [(query, _truncate(text)) for text in passages]
        try:
            return self._predict(model, pairs)
        except RuntimeError as exc:
            if self.device != "cuda":
                raise
            # CUDA OOM next to the LLM: move to CPU once and retry.
            warn_once(f"reranker moved to CPU after a CUDA error ({str(exc)[:120]})")
            model.to("cpu")
            if hasattr(model, "float"):
                model.float()
            self.device = "cpu"
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            return self._predict(model, pairs)


def _rerank_logits_to_scores(logits) -> list[float]:
    """Apply the same sigmoid used next to the PyTorch predictor."""
    return [_sigmoid(float(row[0] if isinstance(row, (list, tuple)) else row)) for row in logits]


class OnnxReranker:
    """ONNX Runtime CPU cross-encoder, loaded lazily from the export cache."""

    enabled = True

    def __init__(self, model: str = DEFAULT_RERANKER_MODEL, *, threads: int = 0,
                 batch_size: int = 16, session=None, tokenizer=None):
        self.name = model
        self.requested_threads = threads
        self.batch_size = max(1, int(batch_size))
        self.device = "cpu"
        self._model = session
        self._tokenizer = tokenizer
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer
        with self._lock:
            if self._model is None:
                try:
                    self._model = OnnxSequenceModel(self.name, threads=self.requested_threads)
                except OnnxModelError as exc:
                    self._disable(str(exc))
                    raise RerankerUnavailable(str(exc)) from exc
            if self._tokenizer is None:
                try:
                    self._tokenizer = load_tokenizer(self.name)
                except Exception as exc:  # noqa: BLE001 - optional backend errors vary
                    self._disable(f"could not load the tokenizer for {self.name}: {exc}")
                    raise RerankerUnavailable(str(exc)) from exc
        return self._model, self._tokenizer

    def _disable(self, reason: str) -> None:
        self.enabled = False
        warn_once(f"ONNX reranker unavailable, using fused retrieval order: {reason}")

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model, tokenizer = self._load()
        pairs = [(query, _truncate(text)) for text in passages]
        scores: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            queries = [item[0] for item in batch]
            documents = [item[1] for item in batch]
            inputs = tokenizer(
                queries, documents, padding=True, truncation=True,
                max_length=_MAX_LENGTH, return_tensors="np",
            )
            scores.extend(_rerank_logits_to_scores(model.run(dict(inputs))))
        return scores

    def close(self) -> None:
        """Drop the session so the process can release its memory."""
        session = self._model
        self._model = None
        close = getattr(session, "close", None)
        if close is not None:
            close()


_CACHE: dict[tuple, Reranker] = {}


def configured_reranker_name(config) -> str:
    override = os.environ.get(ENV_RERANKER)
    name = override if override is not None else getattr(config, "reranker", "none")
    return (name or "none").strip()


def configured_reranker_backend(config) -> str:
    override = os.environ.get(ENV_RERANK_BACKEND)
    value = override if override is not None else getattr(config, "reranker_backend", "auto")
    return (value or "auto").strip().lower()


def load_reranker(config) -> Reranker:
    """Return the process-wide reranker for ``config`` (lazy; never raises)."""
    name = configured_reranker_name(config)
    if name.lower() in _DISABLED_VALUES:
        return NullReranker()
    requested = configured_reranker_backend(config)
    backend = choose_backend(
        requested,
        onnx_ok=onnxruntime_available(),
        model_ok=find_model_file(name) is not None,
        torch_ok=sentence_transformers_available(),
    )
    if backend == "none":
        if requested == "onnx":
            warn_once(
                f"ONNX reranker {name} is unavailable; install 'research-rag[onnx]' and run "
                "'research-rag export-onnx --model reranker'; using fused retrieval order"
            )
        else:
            warn_once(
                f"reranker {name} is unavailable: install 'research-rag[rerank]' or export "
                "ONNX with 'research-rag export-onnx --model reranker'; using fused retrieval order"
            )
        return NullReranker()
    batch_size = getattr(config, "rerank_batch_size", 16)
    if backend == "onnx":
        threads = resolve_threads(getattr(config, "rerank_threads", 0))
        key = (name, "onnx", threads, batch_size)
        if key not in _CACHE:
            _CACHE[key] = OnnxReranker(name, threads=threads, batch_size=batch_size)
        return _CACHE[key]
    device = os.environ.get(ENV_RERANK_DEVICE) or getattr(config, "rerank_device", "auto")
    key = (name, "torch", device, batch_size)
    if key not in _CACHE:
        _CACHE[key] = CrossEncoderReranker(name, device=device, batch_size=batch_size)
    return _CACHE[key]

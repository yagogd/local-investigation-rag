"""Optional ONNX Runtime CPU backend shared by the reranker and NLI scorer.

The backend is deliberately dependency-light at import time: ``onnxruntime``,
``optimum`` and ``transformers`` are only imported when a model is exported or a
session is created. Exported models live in a user cache directory and carry a
small JSON sidecar with the source model, opset, quantization flag and creation
time so the runtime can pick the right file without guessing.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

ENV_ONNX_DIR = "RESEARCH_RAG_ONNX_DIR"
ONNX_FILENAME = "model.onnx"
QUANTIZED_FILENAME = "model-int8.onnx"
METADATA_FILENAME = "metadata.json"
DEFAULT_THREAD_CAP = 4
_BACKENDS = {"auto", "torch", "onnx"}


class OnnxModelError(RuntimeError):
    """Raised when an ONNX model or the onnxruntime package is unavailable."""


def onnxruntime_available() -> bool:
    try:
        return importlib.util.find_spec("onnxruntime") is not None
    except (ImportError, ValueError):
        return False


def default_onnx_threads() -> int:
    """Default intra-op thread cap: ``min(4, cpu_count)``."""
    return max(1, min(DEFAULT_THREAD_CAP, os.cpu_count() or 1))


def resolve_threads(value: int | str | None) -> int:
    """Return a positive thread count; ``0``/``None``/invalid use the default."""
    try:
        threads = int(value)
    except (TypeError, ValueError):
        threads = 0
    return threads if threads > 0 else default_onnx_threads()


def choose_backend(requested: str, *, onnx_ok: bool, model_ok: bool, torch_ok: bool) -> str:
    """Resolve ``auto|torch|onnx`` to a concrete backend name.

    ``auto`` prefers ONNX only when both the runtime and an exported model
    exist, then falls back to PyTorch, then to no backend. An explicit ``onnx``
    request degrades gracefully to PyTorch when ONNX is unavailable.
    """
    requested = (requested or "auto").strip().lower()
    if requested not in _BACKENDS:
        requested = "auto"
    onnx_usable = bool(onnx_ok and model_ok)
    if requested == "onnx":
        if onnx_usable:
            return "onnx"
        return "torch" if torch_ok else "none"
    if requested == "torch":
        return "torch" if torch_ok else "none"
    if onnx_usable:
        return "onnx"
    return "torch" if torch_ok else "none"


def onnx_cache_dir() -> Path:
    override = os.environ.get(ENV_ONNX_DIR)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "research-rag" / "onnx"


def model_slug(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (model or "").strip())
    return slug.strip("-") or "model"


def model_cache_dir(model: str) -> Path:
    return onnx_cache_dir() / model_slug(model)


def load_metadata(model: str) -> dict:
    path = model_cache_dir(model) / METADATA_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def find_model_file(model: str) -> Path | None:
    """Return the exported ONNX file for ``model``, or ``None`` when missing."""
    directory = model_cache_dir(model)
    name = load_metadata(model).get("file")
    if name:
        candidate = directory / str(name)
        if candidate.is_file():
            return candidate
    for filename in (QUANTIZED_FILENAME, ONNX_FILENAME):
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


def load_tokenizer(model: str):
    """Load the tokenizer saved next to the ONNX export, else from the Hub."""
    from transformers import AutoTokenizer

    directory = model_cache_dir(model)
    if directory.is_dir():
        try:
            return AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
        except Exception:  # noqa: BLE001 - fall through to the source model
            pass
    try:
        return AutoTokenizer.from_pretrained(model, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached yet: normal load
        return AutoTokenizer.from_pretrained(model)


class OnnxSequenceModel:
    """One CPU ONNX Runtime session for a sequence-classification model."""

    def __init__(self, model: str, *, threads: int | str | None = 0):
        path = find_model_file(model)
        if path is None:
            raise OnnxModelError(
                f"no exported ONNX model for {model}; run "
                f"'research-rag export-onnx --model reranker|nli'"
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise OnnxModelError(
                "onnxruntime is not installed (pip install 'research-rag[onnx]')"
            ) from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = resolve_threads(threads)
        options.inter_op_num_threads = 1
        self.name = model
        self.path = path
        self.threads = options.intra_op_num_threads
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {item.name for item in self._session.get_inputs()}
        self.output_names = [item.name for item in self._session.get_outputs()]
        self.labels = load_metadata(model).get("labels")
        self._lock = threading.Lock()

    def run(self, inputs: dict) -> list[list[float]]:
        with self._lock:
            if self._session is None:
                raise OnnxModelError(f"ONNX session for {self.name} is closed")
            feeds = {key: value for key, value in inputs.items() if key in self.input_names}
            outputs = self._session.run(self.output_names[:1], feeds)
        first = outputs[0]
        return first.tolist() if hasattr(first, "tolist") else list(first)

    def close(self) -> None:
        with self._lock:
            self._session = None


def _read_opset(path: Path) -> int | None:
    try:
        import onnx

        model = onnx.load(str(path), load_external_data=False)
        return int(model.opset_import[0].version)
    except Exception:  # noqa: BLE001 - metadata is best-effort
        return None


def _run_optimum_export(model: str, directory: Path) -> dict:
    """Export ``model`` with optimum; returns labels and opset for the metadata."""
    from optimum.onnxruntime import ORTModelForSequenceClassification
    from transformers import AutoTokenizer

    ort_model = ORTModelForSequenceClassification.from_pretrained(model, export=True)
    tokenizer = AutoTokenizer.from_pretrained(model)
    ort_model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    labels = None
    id2label = getattr(getattr(ort_model, "config", None), "id2label", None)
    if id2label:
        labels = [str(id2label[index]) for index in sorted(id2label)]
    return {"labels": labels, "opset": _read_opset(directory / ONNX_FILENAME)}


def _quantize_dynamic_int8(source: Path, destination: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(source), str(destination), weight_type=QuantType.QInt8)


def export_model(model: str, *, quantize: str | None = None, output_dir: Path | None = None) -> dict:
    """Export ``model`` to ONNX and optionally apply dynamic int8 quantization."""
    mode = (quantize or "").strip().lower() or None
    if mode not in {None, "int8"}:
        raise ValueError("only 'int8' quantization is supported")
    directory = Path(output_dir) if output_dir else model_cache_dir(model)
    directory.mkdir(parents=True, exist_ok=True)
    info = _run_optimum_export(model, directory)
    filename = ONNX_FILENAME
    if mode == "int8":
        _quantize_dynamic_int8(directory / ONNX_FILENAME, directory / QUANTIZED_FILENAME)
        filename = QUANTIZED_FILENAME
    metadata = {
        "source": model,
        "opset": info.get("opset"),
        "quantized": mode == "int8",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": filename,
    }
    if info.get("labels"):
        metadata["labels"] = info["labels"]
    (directory / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata

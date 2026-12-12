"""Project configuration: load/save TOML plus secrets resolution."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import tomli_w

from research_rag.onnx_support import default_onnx_threads, resolve_threads
from research_rag.rerank import default_reranker_name

PROJECT_DIR_NAME = ".research-rag"
CONFIG_FILENAME = "config.toml"
SECRETS_FILENAME = "secrets.toml"
STATE_DB_FILENAME = "state.db"
STORE_FILENAME = "index.db"
LEGACY_INDEX_FILENAME = "local-index.json"

ENV_API_KEY = "RESEARCH_RAG_ANYTHINGLLM_API_KEY"

DEFAULT_BASE_URL = "http://localhost:3001"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MAX_FILE_SIZE = 1_048_576  # 1 MiB
DEFAULT_CONTEXT_WINDOW_WORDS = 450
DEFAULT_RERANK_CANDIDATES = 30
DEFAULT_RERANK_DEVICE = "auto"
DEFAULT_RERANK_BATCH_SIZE = 16
DEFAULT_BACKEND_CHOICE = "auto"
# Sigmoid-normalized cross-encoder score below which retrieval abstains.
DEFAULT_RERANK_MIN_SCORE = 0.005
# Provisional NLI thresholds. Calibrate on labeled development data.
DEFAULT_ENTAIL_ACCEPT = 0.80
DEFAULT_CONTRADICT_ACCEPT = 0.80
DEFAULT_BORDERLINE_LOW = 0.35
DEFAULT_BORDERLINE_HIGH = 0.95
DEFAULT_IGNORE = [
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    "__pycache__",
]


class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""


@dataclass
class Config:
    deep_max_llm_calls: int = 12
    project_name: str = "research"
    code_path: Path | None = None
    notes_path: Path | None = None
    papers_path: Path | None = None
    papers_parser: str = "auto"
    zotero_enabled: bool = False
    zotero_collection_key: str | None = None
    zotero_collection_name: str | None = None
    zotero_data_dir: Path | None = None
    backend_type: str = "anythingllm"
    backend_url: str = DEFAULT_BASE_URL
    workspace: str = "research"
    embedding_model: str = "bge-m3:latest"
    chat_model: str = "qwen2.5:7b"
    generation_provider: str = "ollama"
    generation_base_url: str = "http://127.0.0.1:1234/v1"
    generation_model: str = ""
    generation_api_key_env: str = ""
    generation_audit_model: str = ""
    generation_max_tokens: int = 1400
    generation_timeout: float = 180.0
    embedding_on_cpu: bool = True
    answer_language: str = ""
    ignore: list[str] = field(default_factory=lambda: list(DEFAULT_IGNORE))
    max_file_size: int = DEFAULT_MAX_FILE_SIZE
    reranker: str = field(default_factory=default_reranker_name)
    reranker_backend: str = DEFAULT_BACKEND_CHOICE
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES
    rerank_device: str = DEFAULT_RERANK_DEVICE
    rerank_batch_size: int = DEFAULT_RERANK_BATCH_SIZE
    rerank_threads: int = field(default_factory=default_onnx_threads)
    rerank_min_score: float = DEFAULT_RERANK_MIN_SCORE
    abstention: str | None = None
    abstain_model: dict = field(default_factory=dict)
    context_headers: bool = True
    context_window_words: int = DEFAULT_CONTEXT_WINDOW_WORDS
    graph_expansion: bool = False
    stemming: bool = True
    query_cache: bool = True
    query_cache_size: int = 512
    nli_model: str = "none"
    nli_device: str = "cpu"
    nli_backend: str = DEFAULT_BACKEND_CHOICE
    nli_threads: int = field(default_factory=default_onnx_threads)
    entail_accept: float = DEFAULT_ENTAIL_ACCEPT
    contradict_accept: float = DEFAULT_CONTRADICT_ACCEPT
    borderline_low: float = DEFAULT_BORDERLINE_LOW
    borderline_high: float = DEFAULT_BORDERLINE_HIGH


def project_dir(cwd: Path | None = None) -> Path:
    return (cwd if cwd else Path.cwd()) / PROJECT_DIR_NAME


def config_path(cwd: Path | None = None) -> Path:
    return project_dir(cwd) / CONFIG_FILENAME


def secrets_path(cwd: Path | None = None) -> Path:
    return project_dir(cwd) / SECRETS_FILENAME


def state_db_path(cwd: Path | None = None) -> Path:
    return project_dir(cwd) / STATE_DB_FILENAME


def local_index_path(cwd: Path | None = None) -> Path:
    """Legacy single-file JSON index, read only to migrate into the SQLite store."""
    return project_dir(cwd) / LEGACY_INDEX_FILENAME


def local_store_path(cwd: Path | None = None) -> Path:
    """SQLite store with passages, embeddings and the full-text index."""
    return project_dir(cwd) / STORE_FILENAME


def config_exists(cwd: Path | None = None) -> bool:
    return config_path(cwd).exists()


def load_config(cwd: Path | None = None) -> Config:
    path = config_path(cwd)
    if not path.exists():
        raise ConfigError(
            f"Configuration not found at {path}. Run 'research-rag setup' first."
        )
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Could not read config at {path}: {exc}") from exc
    return _from_dict(data)


def save_config(config: Config, cwd: Path | None = None) -> Path:
    directory = project_dir(cwd)
    directory.mkdir(parents=True, exist_ok=True)
    path = config_path(cwd)
    path.write_text(tomli_w.dumps(_to_dict(config)), encoding="utf-8")
    return path


def load_secrets(cwd: Path | None = None) -> dict:
    path = secrets_path(cwd)
    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def save_secrets(secrets: dict, cwd: Path | None = None) -> Path:
    directory = project_dir(cwd)
    directory.mkdir(parents=True, exist_ok=True)
    path = secrets_path(cwd)
    path.write_text(tomli_w.dumps(secrets), encoding="utf-8")
    return path


def get_api_key(cwd: Path | None = None) -> str | None:
    """Resolve the AnythingLLM API key: env var first, then secrets file."""
    from_env = os.environ.get(ENV_API_KEY)
    if from_env:
        return from_env
    secrets = load_secrets(cwd)
    return (secrets.get("anythingllm") or {}).get("api_key")


def get_generation_api_key(config: Config, cwd: Path | None = None) -> str | None:
    """Resolve the generation key from its named environment variable or secrets."""
    return (os.environ.get(config.generation_api_key_env) if config.generation_api_key_env else None) or (load_secrets(cwd).get("generation") or {}).get("api_key")


def _to_dict(config: Config) -> dict:
    return {
        "project": {"name": config.project_name},
        "sources": {
            "code": {"path": str(config.code_path)} if config.code_path else {},
            "notes": {"path": str(config.notes_path)} if config.notes_path else {},
            "papers": {**({"path": str(config.papers_path)} if config.papers_path else {}), "parser": config.papers_parser},
            "zotero": {
                "enabled": config.zotero_enabled,
                "collection_key": config.zotero_collection_key or "",
                "collection_name": config.zotero_collection_name or "",
                **({"data_dir": str(config.zotero_data_dir)} if config.zotero_data_dir else {}),
            },
        },
        "backend": {
            "type": config.backend_type,
            "url": config.backend_url,
            "workspace": config.workspace,
            "embedding_model": config.embedding_model,
            "chat_model": config.chat_model,
            "embedding_on_cpu": config.embedding_on_cpu,
            "answer_language": config.answer_language,
        },
        "deep": {"max_llm_calls": config.deep_max_llm_calls},
        "generation": {
            "provider": config.generation_provider,
            "base_url": config.generation_base_url,
            "model": config.generation_model,
            "api_key_env": config.generation_api_key_env,
            "audit_model": config.generation_audit_model,
            "max_tokens": config.generation_max_tokens,
            "timeout": config.generation_timeout,
        },
        "sync": {
            "ignore": config.ignore,
            "max_file_size": config.max_file_size,
        },
        "retrieval": {
            "reranker": config.reranker,
            "reranker_backend": config.reranker_backend,
            "rerank_candidates": config.rerank_candidates,
            "rerank_device": config.rerank_device,
            "rerank_batch_size": config.rerank_batch_size,
            "rerank_threads": config.rerank_threads,
            "rerank_min_score": config.rerank_min_score,
            **({"abstention": config.abstention} if config.abstention is not None else {}),
            "abstain_model": config.abstain_model,
            "context_headers": config.context_headers,
            "context_window_words": config.context_window_words,
            "graph_expansion": config.graph_expansion,
            "stemming": config.stemming,
            "query_cache": config.query_cache,
            "query_cache_size": config.query_cache_size,
        },
        "verification": {
            "nli_model": config.nli_model,
            "nli_device": config.nli_device,
            "nli_backend": config.nli_backend,
            "nli_threads": config.nli_threads,
            "entail_accept": config.entail_accept,
            "contradict_accept": config.contradict_accept,
            "borderline_low": config.borderline_low,
            "borderline_high": config.borderline_high,
        },
    }


def _from_dict(data: dict) -> Config:
    project = data.get("project", {}) or {}
    sources = data.get("sources", {}) or {}
    code = sources.get("code") or {}
    notes = sources.get("notes") or {}
    zotero = sources.get("zotero") or {}
    backend = data.get("backend", {}) or {}
    generation = data.get("generation", {}) or {}
    provider = str(generation.get("provider", "ollama"))
    if provider not in {"ollama", "openai_compatible"}:
        raise ConfigError(f"Unknown generation provider '{provider}'.")
    sync = data.get("sync", {}) or {}
    retrieval = data.get("retrieval", {}) or {}
    verification = data.get("verification", {}) or {}
    backend_type = str(backend.get("type", "anythingllm"))
    if backend_type not in {"anythingllm", "ollama"}:
        raise ConfigError(f"Unknown backend '{backend_type}'. Use 'ollama' or 'anythingllm'.")
    default_url = DEFAULT_OLLAMA_URL if backend_type == "ollama" else DEFAULT_BASE_URL

    abstention = retrieval.get("abstention")
    if abstention is not None and abstention not in {"off", "lenient", "balanced", "strict", "custom"}:
        raise ConfigError("Unknown abstention level. Use off, lenient, balanced, strict or custom.")
    rerank_device = str(retrieval.get("rerank_device", DEFAULT_RERANK_DEVICE)).strip().lower()
    if rerank_device not in {"auto", "cpu", "cuda"}:
        raise ConfigError(f"Unknown rerank_device '{rerank_device}'. Use 'auto', 'cpu' or 'cuda'.")
    reranker_backend = str(retrieval.get("reranker_backend", DEFAULT_BACKEND_CHOICE)).strip().lower()
    if reranker_backend not in {"auto", "torch", "onnx"}:
        raise ConfigError(
            f"Unknown reranker_backend '{reranker_backend}'. Use 'auto', 'torch' or 'onnx'."
        )
    rerank_threads = resolve_threads(retrieval.get("rerank_threads", 0))

    nli_device = str(verification.get("nli_device", "cpu")).strip().lower()
    if nli_device not in {"cpu", "auto"}:
        raise ConfigError(f"Unknown nli_device '{nli_device}'. Use 'cpu' or 'auto'.")
    nli_backend = str(verification.get("nli_backend", DEFAULT_BACKEND_CHOICE)).strip().lower()
    if nli_backend not in {"auto", "torch", "onnx"}:
        raise ConfigError(f"Unknown nli_backend '{nli_backend}'. Use 'auto', 'torch' or 'onnx'.")
    nli_threads = resolve_threads(verification.get("nli_threads", 0))
    thresholds = {}
    for key, default in {
        "entail_accept": DEFAULT_ENTAIL_ACCEPT,
        "contradict_accept": DEFAULT_CONTRADICT_ACCEPT,
        "borderline_low": DEFAULT_BORDERLINE_LOW,
        "borderline_high": DEFAULT_BORDERLINE_HIGH,
    }.items():
        value = verification.get(key, default)
        if type(value) not in {int, float} or not 0 <= value <= 1:
            raise ConfigError(f"verification.{key} must be a probability between 0 and 1.")
        thresholds[key] = float(value)
    if thresholds["borderline_low"] >= thresholds["borderline_high"]:
        raise ConfigError("verification.borderline_low must be lower than borderline_high.")

    code_path = code.get("path")
    notes_path = notes.get("path")
    papers_path = (sources.get("papers") or {}).get("path")
    papers_parser = str((sources.get("papers") or {}).get("parser", "auto")).lower()
    if papers_parser not in {"auto", "pypdf", "pymupdf", "pymupdf4llm"}:
        raise ConfigError(f"Unknown PDF parser: {papers_parser}")
    zotero_data_dir = zotero.get("data_dir")

    deep_limit = (data.get("deep") or {}).get("max_llm_calls", 12)
    if type(deep_limit) is not int or not 1 <= deep_limit <= 12:
        raise ConfigError("deep.max_llm_calls must be an integer between 1 and 12.")

    return Config(
        deep_max_llm_calls=deep_limit,
        project_name=str(project.get("name", "research")),
        code_path=Path(code_path) if code_path else None,
        notes_path=Path(notes_path) if notes_path else None,
        papers_path=Path(papers_path) if papers_path else None,
        papers_parser=papers_parser,
        zotero_enabled=bool(zotero.get("enabled", False)),
        zotero_collection_key=zotero.get("collection_key") or None,
        zotero_collection_name=zotero.get("collection_name") or None,
        zotero_data_dir=Path(zotero_data_dir) if zotero_data_dir else None,
        backend_type=backend_type,
        backend_url=str(backend.get("url", default_url)),
        workspace=str(backend.get("workspace", "research")),
        embedding_model=str(backend.get("embedding_model", "bge-m3:latest")),
        chat_model=str(backend.get("chat_model", "qwen2.5:7b")),
        generation_provider=provider,
        generation_base_url=str(generation.get("base_url", "http://127.0.0.1:1234/v1")),
        generation_model=str(generation.get("model", "")),
        generation_api_key_env=str(generation.get("api_key_env", "")),
        generation_audit_model=str(generation.get("audit_model", "")),
        generation_max_tokens=int(generation.get("max_tokens", 1400)),
        generation_timeout=float(generation.get("timeout", 180)),
        embedding_on_cpu=bool(backend.get("embedding_on_cpu", True)),
        answer_language=str(backend.get("answer_language", "")),
        ignore=list(sync.get("ignore", DEFAULT_IGNORE)),
        max_file_size=int(sync.get("max_file_size", DEFAULT_MAX_FILE_SIZE)),
        reranker=str(retrieval.get("reranker") or default_reranker_name()),
        reranker_backend=reranker_backend,
        rerank_candidates=max(0, int(retrieval.get("rerank_candidates", DEFAULT_RERANK_CANDIDATES))),
        rerank_device=rerank_device,
        rerank_batch_size=max(1, int(retrieval.get("rerank_batch_size", DEFAULT_RERANK_BATCH_SIZE))),
        rerank_threads=rerank_threads,
        rerank_min_score=float(retrieval.get("rerank_min_score", DEFAULT_RERANK_MIN_SCORE)),
        abstention=abstention,
        abstain_model=dict(retrieval.get("abstain_model") or {}),
        context_headers=bool(retrieval.get("context_headers", True)),
        context_window_words=max(0, int(retrieval.get("context_window_words", DEFAULT_CONTEXT_WINDOW_WORDS))),
        graph_expansion=bool(retrieval.get("graph_expansion", False)),
        stemming=bool(retrieval.get("stemming", True)),
        query_cache=bool(retrieval.get("query_cache", True)),
        query_cache_size=max(0, int(retrieval.get("query_cache_size", 512))),
        nli_model=str(verification.get("nli_model") or "none").strip() or "none",
        nli_device=nli_device,
        nli_backend=nli_backend,
        nli_threads=nli_threads,
        **thresholds,
    )

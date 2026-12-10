"""Project configuration: load/save TOML plus secrets resolution."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import tomli_w

PROJECT_DIR_NAME = ".research-rag"
CONFIG_FILENAME = "config.toml"
SECRETS_FILENAME = "secrets.toml"
STATE_DB_FILENAME = "state.db"

ENV_API_KEY = "RESEARCH_RAG_ANYTHINGLLM_API_KEY"

DEFAULT_BASE_URL = "http://localhost:3001"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MAX_FILE_SIZE = 1_048_576  # 1 MiB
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
    project_name: str = "research"
    code_path: Path | None = None
    notes_path: Path | None = None
    zotero_enabled: bool = False
    zotero_collection_key: str | None = None
    zotero_collection_name: str | None = None
    backend_type: str = "anythingllm"
    backend_url: str = DEFAULT_BASE_URL
    workspace: str = "research"
    embedding_model: str = "bge-m3:latest"
    chat_model: str = "qwen2.5:7b"
    embedding_on_cpu: bool = True
    answer_language: str = ""
    ignore: list[str] = field(default_factory=lambda: list(DEFAULT_IGNORE))
    max_file_size: int = DEFAULT_MAX_FILE_SIZE


def project_dir(cwd: Path | None = None) -> Path:
    return (cwd if cwd else Path.cwd()) / PROJECT_DIR_NAME


def config_path(cwd: Path | None = None) -> Path:
    return project_dir(cwd) / CONFIG_FILENAME


def secrets_path(cwd: Path | None = None) -> Path:
    return project_dir(cwd) / SECRETS_FILENAME


def state_db_path(cwd: Path | None = None) -> Path:
    return project_dir(cwd) / STATE_DB_FILENAME


def local_index_path(cwd: Path | None = None) -> Path:
    return project_dir(cwd) / "local-index.json"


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


def _to_dict(config: Config) -> dict:
    return {
        "project": {"name": config.project_name},
        "sources": {
            "code": {"path": str(config.code_path)} if config.code_path else {},
            "notes": {"path": str(config.notes_path)} if config.notes_path else {},
            "zotero": {
                "enabled": config.zotero_enabled,
                "collection_key": config.zotero_collection_key or "",
                "collection_name": config.zotero_collection_name or "",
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
        "sync": {
            "ignore": config.ignore,
            "max_file_size": config.max_file_size,
        },
    }


def _from_dict(data: dict) -> Config:
    project = data.get("project", {}) or {}
    sources = data.get("sources", {}) or {}
    code = sources.get("code") or {}
    notes = sources.get("notes") or {}
    zotero = sources.get("zotero") or {}
    backend = data.get("backend", {}) or {}
    sync = data.get("sync", {}) or {}
    backend_type = str(backend.get("type", "anythingllm"))
    if backend_type not in {"anythingllm", "ollama"}:
        raise ConfigError(f"Unknown backend '{backend_type}'. Use 'ollama' or 'anythingllm'.")
    default_url = DEFAULT_OLLAMA_URL if backend_type == "ollama" else DEFAULT_BASE_URL

    code_path = code.get("path")
    notes_path = notes.get("path")

    return Config(
        project_name=str(project.get("name", "research")),
        code_path=Path(code_path) if code_path else None,
        notes_path=Path(notes_path) if notes_path else None,
        zotero_enabled=bool(zotero.get("enabled", False)),
        zotero_collection_key=zotero.get("collection_key") or None,
        zotero_collection_name=zotero.get("collection_name") or None,
        backend_type=backend_type,
        backend_url=str(backend.get("url", default_url)),
        workspace=str(backend.get("workspace", "research")),
        embedding_model=str(backend.get("embedding_model", "bge-m3:latest")),
        chat_model=str(backend.get("chat_model", "qwen2.5:7b")),
        embedding_on_cpu=bool(backend.get("embedding_on_cpu", True)),
        answer_language=str(backend.get("answer_language", "")),
        ignore=list(sync.get("ignore", DEFAULT_IGNORE)),
        max_file_size=int(sync.get("max_file_size", DEFAULT_MAX_FILE_SIZE)),
    )

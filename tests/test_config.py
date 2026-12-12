"""Tests for configuration persistence and secret resolution."""

from pathlib import Path

from research_rag.config import (
    Config,
    get_api_key,
    load_config,
    load_secrets,
    save_config,
    save_secrets,
)


def test_config_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config(
        project_name="tfg",
        code_path=Path("C:/projects/tfg"),
        notes_path=Path("C:/vault"),
        workspace="tfg-ws",
        context_window_words=310,
        context_headers=False,
    )
    save_config(cfg)
    loaded = load_config()
    assert loaded.project_name == "tfg"
    assert loaded.code_path == Path("C:/projects/tfg")
    assert loaded.notes_path == Path("C:/vault")
    assert loaded.workspace == "tfg-ws"
    assert loaded.max_file_size == 1_048_576
    assert loaded.context_window_words == 310
    assert loaded.context_headers is False


def test_secrets_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_secrets({"anythingllm": {"api_key": "secret-key"}})
    assert load_secrets()["anythingllm"]["api_key"] == "secret-key"
    assert get_api_key() == "secret-key"


def test_api_key_env_takes_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_secrets({"anythingllm": {"api_key": "file-key"}})
    monkeypatch.setenv("RESEARCH_RAG_ANYTHINGLLM_API_KEY", "env-key")
    assert get_api_key() == "env-key"

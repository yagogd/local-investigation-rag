"""Shared fixtures and helpers for tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from research_rag.models import Document


def _write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


@pytest.fixture(autouse=True)
def _no_cross_encoder_models(monkeypatch):
    """Tests never download or load a cross-encoder; inject a fake instead."""
    monkeypatch.setenv("RESEARCH_RAG_RERANKER", "none")
    monkeypatch.setenv("RESEARCH_RAG_NLI", "none")


@pytest.fixture
def code_repo(tmp_path: Path) -> Path:
    """A small repo exercising filters: gitignore, exclusions, binary, size."""
    root = tmp_path / "repo"
    _write(root / "a.py", "print('a')\n")
    _write(root / "src" / "sub" / "b.py", "def b():\n    return 1\n")
    _write(root / "readme.md", "# Readme\n")
    _write(root / "notebook.ipynb", _notebook_json())
    _write(root / "node_modules" / "dep.js", "module.exports = 1;\n")
    _write(root / "ignored" / "c.py", "secret = True\n")
    _write(root / "big.py", "x" * 2_000_000)
    _write(root / "bin.dat", b"\x00\x01\x02binary")
    _write(root / ".gitignore", "ignored/\n")
    return root


def _notebook_json() -> str:
    import json

    return json.dumps(
        {
            "cells": [
                {"cell_type": "markdown", "source": ["# My notebook"]},
                {"cell_type": "code", "source": ["import numpy as np\n", "print(np)"], "outputs": []},
            ]
        }
    )


@pytest.fixture
def notes_dir(tmp_path: Path) -> Path:
    root = tmp_path / "notes"
    _write(
        root / "noise.md",
        "---\ntitle: Noise experiments\ntags:\n  - tfg\n  - noise\n---\n# Noise experiments\n\nAdded gaussian noise.\n",
    )
    _write(root / "plain.md", "# Plans\n\nSome body without frontmatter.\n")
    _write(root / "todo.txt", "buy milk\n")
    return root


class FakeBackend:
    """In-memory backend for testing the sync engine without AnythingLLM."""

    def __init__(self) -> None:
        self.docs: dict[str, Document] = {}
        self.removed: list[str] = []
        self._counter = 0

    def health_check(self) -> bool:
        return True

    def ensure_workspace(self, name: str) -> str:
        return name

    def add_document(self, document: Document, workspace: str) -> str:
        self._counter += 1
        backend_id = f"backend-{self._counter}"
        self.docs[backend_id] = document
        return backend_id

    def remove_document(self, backend_doc_id: str, workspace: str) -> None:
        self.docs.pop(backend_doc_id, None)
        self.removed.append(backend_doc_id)


@pytest.fixture
def fake_backend() -> FakeBackend:
    return FakeBackend()

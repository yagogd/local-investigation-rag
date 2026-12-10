"""Tests for the AnythingLLM backend adapter, using httpx.MockTransport."""

import json

import httpx
import pytest

from research_rag.backends.anythingllm import AnythingLLMBackend
from research_rag.backends.base import BackendError
from research_rag.models import SourceType
from research_rag.normalize import build_document

BASE = "http://localhost:3001"


def _make_backend(handler):
    transport = httpx.MockTransport(handler)
    return AnythingLLMBackend(BASE, "test-key", transport=transport)


def _doc():
    return build_document(
        source_type=SourceType.CODE, source_key="src/a.py", title="src/a.py", body="print(1)\n"
    )


@pytest.mark.parametrize("with_evidence", [True, False])
def test_ask_returns_retrieved_excerpt_or_no_evidence(with_evidence):
    source = {
        "docSource": "zotero:TFG12345",
        "title": "Synthetic paper",
        "text": "The study used a held-out test set.",
        "description": "coverage: abstract",
    }

    def handler(request):
        if request.url.path == "/api/v1/workspaces":
            return httpx.Response(200, json={"workspaces": [{"name": "TFG", "slug": "tfg"}]})
        assert request.url.path == "/api/v1/workspace/tfg/chat"
        payload = json.loads(request.content)
        assert payload["mode"] == "query"
        assert payload["sessionId"]
        assert "¿Qué se ha hecho?" in payload["message"]
        return httpx.Response(200, json={
            "textResponse": "Se usó un conjunto de prueba independiente.",
            "sources": [source] if with_evidence else [],
        })

    with _make_backend(handler) as backend:
        result = backend.ask("TFG", "¿Qué se ha hecho?")

    if with_evidence:
        assert result["status"] == "retrieved"
        assert result["answer"]
        assert result["evidence"] == [{
            "reference": source["docSource"],
            "excerpt": source["text"],
            "title": source["title"],
            "description": source["description"],
        }]
    else:
        assert result == {"status": "no_evidence", "answer": None, "evidence": []}


def test_health_check_ok():
    def handler(request):
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"settings": {}})

    assert _make_backend(handler).health_check() is True


def test_health_check_down():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    assert _make_backend(handler).health_check() is False


def test_ensure_workspace_creates_when_missing():
    calls = {}

    def handler(request):
        if request.url.path == "/api/v1/workspaces" and request.method == "GET":
            return httpx.Response(200, json={"workspaces": []})
        if request.url.path == "/api/v1/workspace/new":
            calls["created"] = True
            return httpx.Response(200, json={"workspace": {"name": "tfg", "slug": "tfg"}})
        return httpx.Response(404)

    assert _make_backend(handler).ensure_workspace("tfg") == "tfg"
    assert calls["created"] is True


def test_ensure_workspace_reuses_existing():
    def handler(request):
        if request.url.path == "/api/v1/workspaces":
            return httpx.Response(
                200, json={"workspaces": [{"name": "tfg", "slug": "tfg-slug"}]}
            )
        return httpx.Response(404)

    assert _make_backend(handler).ensure_workspace("tfg") == "tfg-slug"


def test_add_document_returns_location():
    payloads = {}

    def handler(request):
        if request.url.path == "/api/v1/document/raw-text":
            payloads["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"documents": [{"location": "custom-documents/a-uuid.json"}]},
            )
        return httpx.Response(404)

    location = _make_backend(handler).add_document(_doc(), "tfg-slug")
    assert location == "custom-documents/a-uuid.json"
    body = payloads["body"]
    assert body["addToWorkspaces"] == "tfg-slug"
    assert body["metadata"]["title"] == "src/a.py"
    assert body["metadata"]["docSource"] == "code:src/a.py"


def test_add_document_raises_on_error():
    def handler(request):
        return httpx.Response(422, json={"error": "missing title"})

    with pytest.raises(BackendError):
        _make_backend(handler).add_document(_doc(), "tfg")


def test_remove_document_unembeds_and_purges():
    calls = {"deleted_names": None}

    def handler(request):
        if request.url.path == "/api/v1/workspace/tfg/update-embeddings":
            return httpx.Response(200, json={})
        if request.url.path == "/api/v1/system/remove-documents":
            calls["deleted_names"] = json.loads(request.content)["names"]
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404)

    _make_backend(handler).remove_document("custom-documents/a-uuid.json", "tfg")
    assert calls["deleted_names"] == ["custom-documents/a-uuid.json"]


def test_remove_document_raises_when_purge_fails():
    def handler(request):
        if request.url.path == "/api/v1/workspace/tfg/update-embeddings":
            return httpx.Response(200, json={})
        return httpx.Response(500, json={"error": "boom"})

    with pytest.raises(BackendError):
        _make_backend(handler).remove_document("custom-documents/a-uuid.json", "tfg")

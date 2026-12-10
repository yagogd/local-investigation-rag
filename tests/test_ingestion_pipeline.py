"""Verify ingestion using synthetic data from a small research project."""

import json
import os
from functools import partial
from uuid import uuid4

import httpx
import pytest
from typer.testing import CliRunner

from research_rag import cli, sync
from research_rag.backends.anythingllm import AnythingLLMBackend
from research_rag.config import Config, save_config, state_db_path
from research_rag.state import State


@pytest.fixture
def research_project(tmp_path, monkeypatch):
    code = tmp_path / "code"
    code.mkdir()
    (code / "evaluation.py").write_text(
        "def score(correct, total):\n    return correct / total\n", encoding="utf-8"
    )
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "protocol.md").write_text(
        "# Evaluation protocol\n\nWe fixed the split seed at 2718.\n",
        encoding="utf-8",
    )
    zotero_items = [
        {
            "key": "PILOT001",
            "data": {"itemType": "journalArticle", "title": "Synthetic pilot study"},
        },
        {
            "key": "PILOT002",
            "data": {
                "itemType": "journalArticle",
                "title": "Synthetic follow-up study",
                "abstractNote": "The follow-up used a separate test set.",
            },
        },
        {
            "key": "PILOT003",
            "data": {"itemType": "journalArticle", "title": "Synthetic bibliography entry"},
        },
    ]

    def zotero_api(request):
        assert request.method == "GET"
        responses = {
            "/api/": {},
            "/api/users/0/collections/TFGPILOT/items/top": zotero_items,
            "/api/users/0/items/PILOT001/children": [
                {"key": "FILE0001", "data": {"itemType": "attachment"}}
            ],
            "/api/users/0/items/PILOT002/children": [],
            "/api/users/0/items/PILOT003/children": [],
            "/api/users/0/items/FILE0001/fulltext": {
                "content": "The pilot measured accuracy on 120 labeled examples."
            },
        }
        return httpx.Response(200, json=responses[request.url.path])

    monkeypatch.setattr(
        sync,
        "scan_zotero",
        partial(sync.scan_zotero, transport=httpx.MockTransport(zotero_api)),
    )
    return Config(
        project_name="TFG pilot",
        code_path=code,
        notes_path=notes,
        zotero_enabled=True,
        zotero_collection_key="TFGPILOT",
        workspace="tfg-pilot",
    )


def test_ingestion_pipeline_tracks_document_lifecycle(tmp_path, research_project, monkeypatch):
    workspace = research_project.workspace
    workspace_created = False
    uploads = {}
    embedded = set()
    document_sequence = 0

    def anythingllm_api(request):
        nonlocal workspace_created, document_sequence
        assert request.headers["Authorization"] == "Bearer pipeline-test"
        route = (request.method, request.url.path)
        if route == ("GET", "/api/v1/system"):
            return httpx.Response(200, json={})
        if route == ("GET", "/api/v1/workspaces"):
            workspaces = [{"name": workspace, "slug": workspace}] if workspace_created else []
            return httpx.Response(200, json={"workspaces": workspaces})
        payload = json.loads(request.content)
        if route == ("POST", "/api/v1/workspace/new"):
            assert payload["name"] == workspace
            workspace_created = True
            return httpx.Response(200, json={"workspace": {"slug": workspace}})
        if route == ("POST", "/api/v1/document/raw-text"):
            assert workspace_created
            assert payload["addToWorkspaces"] == workspace
            document_sequence += 1
            location = f"custom-documents/document-{document_sequence}.json"
            uploads[location] = payload
            embedded.add(location)
            return httpx.Response(200, json={"documents": [{"location": location}]})
        if route == ("POST", f"/api/v1/workspace/{workspace}/update-embeddings"):
            embedded.difference_update(payload["deletes"])
            return httpx.Response(200, json={})
        if route == ("POST", f"/api/v1/workspace/{workspace}/chat"):
            assert payload["mode"] == "query"
            if "matriz de evidencia" in payload["message"]:
                paper = uploads[location_for("zotero:PILOT001")]
                excerpt = paper["textContent"].splitlines()[-1]
                return httpx.Response(200, json={
                    "textResponse": "| Fuente | Hallazgo |\n| --- | --- |\n| PILOT001 | 120 ejemplos |",
                    "sources": [{**paper["metadata"], "text": excerpt}],
                })
            if "temperatura del laboratorio" in payload["message"]:
                return httpx.Response(200, json={"textResponse": "Unknown", "sources": []})
            note = uploads[location_for("notes:protocol.md")]
            excerpt = note["textContent"].splitlines()[-1]
            return httpx.Response(200, json={
                "textResponse": excerpt,
                "sources": [{**note["metadata"], "text": excerpt}],
            })
        if route == ("DELETE", "/api/v1/system/remove-documents"):
            for location in payload["names"]:
                assert location not in embedded
                del uploads[location]
            return httpx.Response(200, json={})
        pytest.fail(f"Unexpected AnythingLLM request: {route}")

    def location_for(source):
        return next(
            key for key, body in uploads.items() if body["metadata"]["docSource"] == source
        )

    transport = httpx.MockTransport(anythingllm_api)
    state_path = state_db_path(tmp_path)
    with AnythingLLMBackend("http://anythingllm.test", "pipeline-test", transport=transport) as backend:
        with State(state_path) as state:
            initial = sync.run_sync(research_project, backend, state)
            assert not initial.failed
            assert initial.added == 5
            assert {record.backend_doc_id for record in state.get_all().values()} == embedded

        expected_content = {
            "code:evaluation.py": "return correct / total",
            "notes:protocol.md": "We fixed the split seed at 2718.",
            "zotero:PILOT001": "The pilot measured accuracy on 120 labeled examples.",
            "zotero:PILOT002": "The follow-up used a separate test set.",
            "zotero:PILOT003": "Synthetic bibliography entry",
        }
        for source, excerpt in expected_content.items():
            payload = uploads[location_for(source)]
            assert excerpt in payload["textContent"]
            assert f"[path: {source.split(':', 1)[1]}]" in payload["textContent"]

        expected_coverage = {
            "zotero:PILOT001": "full_text",
            "zotero:PILOT002": "abstract",
            "zotero:PILOT003": "metadata_only",
        }
        for source, coverage in expected_coverage.items():
            payload = uploads[location_for(source)]
            assert f"[coverage: {coverage}]" in payload["textContent"]
            assert coverage in payload["metadata"]["description"]

        original_note = location_for("notes:protocol.md")
        original_code = location_for("code:evaluation.py")
        with State(state_path) as state:
            unchanged = sync.run_sync(research_project, backend, state)
            assert not unchanged.failed
            assert unchanged.skipped == document_sequence == 5

            (research_project.notes_path / "protocol.md").write_text(
                "# Evaluation protocol\n\nWe fixed the split seed at 3141.\n",
                encoding="utf-8",
            )
            (research_project.code_path / "evaluation.py").unlink()
            changed = sync.run_sync(research_project, backend, state)
            assert not changed.failed
            assert (changed.added, changed.updated, changed.deleted, changed.skipped) == (0, 1, 1, 3)
            assert {record.backend_doc_id for record in state.get_all().values()} == embedded

        assert original_note not in uploads
        assert original_code not in uploads
        updated_note = uploads[location_for("notes:protocol.md")]["textContent"]
        assert "3141" in updated_note
        assert "2718" not in updated_note
        assert len(uploads) == len(embedded) == 4
        response = backend.ask(workspace, "What was the fixed split seed?")
        assert response["status"] == "retrieved"
        assert response["answer"] == "We fixed the split seed at 3141."
        assert response["evidence"][0]["reference"] == "notes:protocol.md"
        assert response["evidence"][0]["excerpt"] == response["answer"]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RESEARCH_RAG_ANYTHINGLLM_API_KEY", "pipeline-test")
    save_config(research_project)
    monkeypatch.setattr(cli, "AnythingLLMBackend", partial(AnythingLLMBackend, transport=transport))
    runner = CliRunner()

    result = runner.invoke(cli.app, ["inventory", "--json"])
    assert result.exit_code == 0, result.output
    inventory = json.loads(result.stdout)
    assert inventory["counts"] == {"notes": 1, "zotero": 3}
    assert any(
        entry["reference"] == "zotero:PILOT002" and entry["coverage"] == "abstract"
        for entry in inventory["documents"]
    )

    result = runner.invoke(cli.app, ["sync", "--review"])
    assert result.exit_code == 0, result.output
    assert "Sync result" in result.stdout
    assert "## Próximos pasos" in result.stdout

    result = runner.invoke(cli.app, ["review", "--json"])
    assert result.exit_code == 0, result.output
    sections = json.loads(result.stdout)
    assert [section["section"] for section in sections] == [
        "Trabajo realizado", "Decisiones y evidencia pendiente", "Próximos pasos",
    ]
    assert all(
        section["evidence"][0]["reference"] == "notes:protocol.md" for section in sections
    )

    result = runner.invoke(cli.app, ["literature", "evaluación"])
    assert result.exit_code == 0, result.output
    assert "| PILOT001 | 120 ejemplos |" in result.stdout
    assert "**[1] zotero:PILOT001 · Synthetic pilot study**" in result.stdout
    assert "coverage: full_text" in result.stdout

    result = runner.invoke(cli.app, ["ask", "--json", "¿Qué temperatura del laboratorio se registró?"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"status": "no_evidence", "answer": None, "evidence": []}


def test_ingestion_with_real_anythingllm(tmp_path, research_project):
    """Optionally smoke-test a dedicated AnythingLLM instance with synthetic data."""
    base_url = os.environ.get("RESEARCH_RAG_SMOKE_BASE_URL")
    api_key = os.environ.get("RESEARCH_RAG_SMOKE_API_KEY")
    if not base_url or not api_key:
        pytest.skip("Set RESEARCH_RAG_SMOKE_BASE_URL and RESEARCH_RAG_SMOKE_API_KEY")

    research_project.workspace = f"research-rag-smoke-{uuid4().hex[:12]}"
    with AnythingLLMBackend(base_url, api_key) as backend, State(tmp_path / "state.db") as state:
        try:
            result = sync.run_sync(research_project, backend, state)
            assert not result.failed, result.errors
            assert result.added == 5
            unchanged = sync.run_sync(research_project, backend, state)
            assert not unchanged.failed, unchanged.errors
            assert unchanged.skipped == 5

            response = backend.ask(
                research_project.workspace,
                "According to the evaluation protocol, what was the fixed split seed?",
            )
            assert response["status"] == "retrieved"
            assert "2718" in response["answer"]
            assert any(
                item["reference"] == "notes:protocol.md" and "2718" in item["excerpt"]
                for item in response["evidence"]
            )
        finally:
            records = state.get_all().values()
            locations = [record.backend_doc_id for record in records if record.backend_doc_id]
            if locations:
                slug = backend.ensure_workspace(research_project.workspace)
                for location in locations:
                    backend.remove_document(location, slug)

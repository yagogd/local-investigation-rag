"""End-to-end test of the sync pipeline using the in-memory FakeBackend."""

import pytest

from research_rag.config import Config
from research_rag.models import Document, SourceType
from research_rag.normalize import build_document
from research_rag.sources import SourceError
from research_rag.state import State
from research_rag.sync import run_sync, scan_sources


def test_run_sync_end_to_end(tmp_path, code_repo, fake_backend):
    config = Config(project_name="test", code_path=code_repo, workspace="tfg")
    with State(tmp_path / "state.db") as state:
        result = run_sync(config, fake_backend, state)
        assert result.added == 4
        assert len(fake_backend.docs) == 4

        # Second run: everything unchanged -> all skipped.
        result = run_sync(config, fake_backend, state)
        assert result.skipped == 4
        assert result.added == 0
        assert len(fake_backend.docs) == 4


def test_scan_sources_includes_zotero_when_enabled(code_repo, monkeypatch):
    zotero_doc = build_document(
        source_type=SourceType.ZOTERO,
        source_key="ITEM1",
        title="A paper",
        body="body",
    )
    monkeypatch.setattr(
        "research_rag.sync.scan_zotero", lambda key, project: [zotero_doc]
    )
    config = Config(
        project_name="test",
        code_path=code_repo,
        zotero_enabled=True,
        zotero_collection_key="COLL1",
    )
    docs = scan_sources(config)
    types = {d.source_type for d in docs}
    assert SourceType.ZOTERO in types
    assert any(d.source_key == "ITEM1" for d in docs)


def test_missing_source_preserves_index(tmp_path, code_repo, fake_backend):
    config = Config(code_path=code_repo)
    with State(tmp_path / "state.db") as state:
        run_sync(config, fake_backend, state)
        previous = state.get_all()
        config.code_path = tmp_path / "missing"

        with pytest.raises(SourceError, match="missing"):
            run_sync(config, fake_backend, state)

        assert state.get_all() == previous
        assert set(fake_backend.docs) == {record.backend_doc_id for record in previous.values()}

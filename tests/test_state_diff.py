"""Tests for the diff engine and sync apply logic."""

from research_rag.backends.base import BackendError
from research_rag.models import SourceType, SyncRecord
from research_rag.normalize import build_document
from research_rag.state import State
from research_rag.sync import apply_plan, compute_plan


def _doc(key: str, body: str):
    return build_document(source_type=SourceType.CODE, source_key=key, title=key, body=body)


def _record(doc, status="synced", backend_doc_id="backend-1"):
    return SyncRecord(
        doc_id=doc.id,
        source_type=doc.source_type.value,
        source_key=doc.source_key,
        title=doc.title,
        content_hash=doc.content_hash,
        backend_doc_id=backend_doc_id,
        status=status,
    )


def test_add_when_new(tmp_path):
    with State(tmp_path / "s.db") as state:
        plan = compute_plan(state, [_doc("a.py", "1")])
        assert len(plan.to_add) == 1
        assert plan.to_skip == 0


def test_skip_when_unchanged(tmp_path):
    doc = _doc("a.py", "1")
    with State(tmp_path / "s.db") as state:
        state.upsert(_record(doc))
        plan = compute_plan(state, [doc])
        assert plan.to_skip == 1
        assert not plan.to_add


def test_update_when_hash_changes(tmp_path):
    old = _doc("a.py", "1")
    new = _doc("a.py", "2")
    with State(tmp_path / "s.db") as state:
        state.upsert(_record(old))
        plan = compute_plan(state, [new])
        assert len(plan.to_update) == 1
        assert plan.to_update[0].content_hash == new.content_hash


def test_delete_when_gone(tmp_path):
    old = _doc("a.py", "1")
    with State(tmp_path / "s.db") as state:
        state.upsert(_record(old))
        plan = compute_plan(state, [])
        assert len(plan.to_delete) == 1
        assert plan.to_delete[0].doc_id == old.id


def test_error_records_retry_as_add(tmp_path):
    doc = _doc("a.py", "1")
    with State(tmp_path / "s.db") as state:
        state.upsert(_record(doc, status="error", backend_doc_id=None))
        plan = compute_plan(state, [doc])
        assert len(plan.to_add) == 1


def test_failed_removal_retries_update_without_duplicate(tmp_path, fake_backend, monkeypatch):
    doc = _doc("a.py", "1")
    updated = _doc("a.py", "2")
    with State(tmp_path / "s.db") as state:
        apply_plan(fake_backend, state, compute_plan(state, [doc]), "ws")

        def fail_remove(*args):
            raise BackendError("temporarily unable to remove")

        with monkeypatch.context() as patch:
            patch.setattr(fake_backend, "remove_document", fail_remove)
            result = apply_plan(fake_backend, state, compute_plan(state, [updated]), "ws")
        assert result.failed
        assert state.get(doc.id).backend_doc_id == "backend-1"

        result = apply_plan(fake_backend, state, compute_plan(state, [updated]), "ws")
        assert result.updated == 1
        assert list(fake_backend.docs.values()) == [updated]


def test_apply_plan_full_cycle(tmp_path, fake_backend):
    with State(tmp_path / "s.db") as state:
        # add
        doc = _doc("a.py", "1")
        result = apply_plan(fake_backend, state, compute_plan(state, [doc]), "ws")
        assert result.added == 1
        rec = state.get(doc.id)
        assert rec.backend_doc_id == "backend-1"
        assert rec.status == "synced"

        # skip
        assert compute_plan(state, [doc]).to_skip == 1

        # update = remove old + add new
        new_doc = _doc("a.py", "2")
        result = apply_plan(fake_backend, state, compute_plan(state, [new_doc]), "ws")
        assert result.updated == 1
        assert "backend-1" in fake_backend.removed
        assert state.get(new_doc.id).backend_doc_id == "backend-2"

        # delete
        result = apply_plan(fake_backend, state, compute_plan(state, []), "ws")
        assert result.deleted == 1
        assert state.get(new_doc.id) is None

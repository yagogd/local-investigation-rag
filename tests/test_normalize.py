"""Tests for normalization and stable identity/hash."""

from research_rag.models import SourceType
from research_rag.normalize import build_document, render_header


def test_build_document_stable_id_and_hash():
    a = build_document(
        source_type=SourceType.CODE, source_key="src/x.py", title="src/x.py", body="print(1)\n"
    )
    b = build_document(
        source_type=SourceType.CODE, source_key="src/x.py", title="src/x.py", body="print(1)\n"
    )
    assert a.id == b.id
    assert a.content_hash == b.content_hash


def test_build_document_hash_changes_with_body():
    a = build_document(source_type=SourceType.CODE, source_key="x.py", title="x.py", body="one")
    b = build_document(source_type=SourceType.CODE, source_key="x.py", title="x.py", body="two")
    assert a.id == b.id  # same logical source
    assert a.content_hash != b.content_hash


def test_different_source_types_do_not_collide():
    code = build_document(source_type=SourceType.CODE, source_key="x", title="x", body="")
    note = build_document(source_type=SourceType.NOTES, source_key="x", title="x", body="")
    assert code.id != note.id


def test_header_contains_project_and_tags():
    header = render_header(
        source_type=SourceType.NOTES,
        source_key="TFG/noise.md",
        title="Noise",
        metadata={"tags": ["tfg", "noise"]},
        project="tfg",
    )
    assert "[project: tfg]" in header
    assert "[tags: tfg, noise]" in header
    assert "[path: TFG/noise.md]" in header

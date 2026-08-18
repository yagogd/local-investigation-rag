"""Tests for the notes source scanner."""

from research_rag.sources.notes import scan_notes


def test_scan_notes_extracts_title_and_tags(notes_dir):
    docs = scan_notes(notes_dir, max_size=1_000_000, project="test")
    by_key = {d.source_key: d for d in docs}

    noise = by_key["noise.md"]
    assert noise.title == "Noise experiments"
    assert noise.metadata["tags"] == ["tfg", "noise"]
    assert "[tags: tfg, noise]" in noise.content


def test_scan_notes_heading_title_fallback(notes_dir):
    docs = scan_notes(notes_dir, max_size=1_000_000, project="test")
    by_key = {d.source_key: d for d in docs}

    plain = by_key["plain.md"]
    assert plain.title == "Plans"


def test_scan_notes_txt(notes_dir):
    docs = scan_notes(notes_dir, max_size=1_000_000, project="test")
    by_key = {d.source_key: d for d in docs}

    assert "todo.txt" in by_key
    assert by_key["todo.txt"].title == "todo"
    assert by_key["todo.txt"].metadata["tags"] == []

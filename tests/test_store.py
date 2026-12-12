import json
import sqlite3

import numpy as np
import pytest

from research_rag.backends.base import BackendError
from research_rag.config import Config
from research_rag.hashing import sha256
from research_rag.local import LocalResearch
from research_rag.models import SourceType
from research_rag.normalize import build_document
from research_rag.store import IndexStore, embedding_key


def _row(reference, text, title="Title", offset=1, **extra):
    full = f"{title}\n{text}"
    return {"reference": reference, "title": title, "coverage": "full_text", "item_type": None,
            "word_offset": offset, "text": full, "hash": sha256(full), **extra}


class CountingClient:
    """Deterministic fake embedder: one-hot-ish vectors derived from the text."""

    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.embedded = []
        self.fail_on_call = fail_on_call

    def models(self):
        return {"bge-m3:latest": "digest-1"}

    def embed(self, model, texts, *, cpu=False):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise BackendError("embedding service unavailable")
        self.embedded.extend(texts)
        return [_fake_vector(text) for text in texts]


def _fake_vector(text):
    rng = np.random.default_rng(int(sha256(text)[:8], 16))
    return rng.normal(size=8).tolist()


def _doc(key, body, title=None, source=SourceType.NOTES):
    return build_document(source_type=source, source_key=key, title=title or key, body=body)


def _config():
    return Config(backend_type="ollama", backend_url="http://ollama.test")


def test_rows_round_trip_with_location_fields_and_arbitrary_metadata(tmp_path):
    store = IndexStore(tmp_path / "index.db")
    rows = [
        _row("zotero:P1", "Intro text.", section="Introduction", page=3, line_start=10, line_end=22,
             authors=["Ada Lovelace"], doi="10.1/x", nested={"a": [1, 2]}),
        _row("notes:a.md", "Plain note.", offset=146),
    ]
    store.publish(rows, {"version": 1, "fingerprint": ["w", "m", "d"], "embedding_key": "m@d"})

    loaded = store.rows()

    assert [row["id"] for row in loaded] == [1, 2]
    first, second = ({k: v for k, v in row.items() if k != "id"} for row in loaded)
    assert first == rows[0]
    assert second == rows[1]
    assert "section" not in second and "page" not in second
    assert store.meta()["fingerprint"] == ["w", "m", "d"]


def test_bm25_weights_titles_and_filters_by_prefix_reference_and_id(tmp_path):
    store = IndexStore(tmp_path / "index.db")
    store.publish([
        _row("zotero:P1", "A body that mentions windows once.", title="Sliding windows"),
        _row("zotero:P2", "Windows windows windows in the body only.", title="Other paper"),
        _row("notes:n.md", "Windows appear in a note.", title="Note"),
        _row("code:x.py", "def unrelated(): pass", title="x.py"),
    ], {"version": 1})

    ranked = store.bm25("windows", 10)
    assert [pid for pid, _ in ranked][:1] == [1]  # the title match outranks term frequency
    assert all(score > 0 for _, score in ranked)
    assert {pid for pid, _ in ranked} == {1, 2, 3}

    assert {pid for pid, _ in store.bm25("windows", 10, prefixes=("notes:",))} == {3}
    assert {pid for pid, _ in store.bm25("windows", 10, prefixes=("notes:", "zotero:"))} == {1, 2, 3}
    assert {pid for pid, _ in store.bm25("windows", 10, references=["zotero:P2"])} == {2}
    assert {pid for pid, _ in store.bm25("windows", 10, ids=[1, 3])} == {1, 3}
    assert len(store.bm25("windows", 1)) == 1
    assert store.bm25("the of and", 10) == []  # stop words only
    # Diacritics and plurals are normalized like retrieval._tokens.
    assert {pid for pid, _ in store.bm25("Wíndows", 10)} == {1, 2, 3}


def test_fts_stays_in_sync_when_a_snapshot_replaces_passages(tmp_path):
    store = IndexStore(tmp_path / "index.db")
    store.publish([_row("notes:a.md", "zebra stripes")], {"version": 1})
    assert store.bm25("zebra", 5)
    store.publish([_row("notes:b.md", "lion mane")], {"version": 1})
    assert store.bm25("zebra", 5) == []
    assert [pid for pid, _ in store.bm25("lion", 5)] == [1]
    # Republishing an identical snapshot only refreshes metadata.
    store.publish([_row("notes:b.md", "lion mane")], {"version": 1, "indexed_at": "later"})
    assert [pid for pid, _ in store.bm25("lion", 5)] == [1]
    assert store.meta()["indexed_at"] == "later"
    store.publish([], {"version": 1})
    assert store.rows() == [] and store.bm25("lion", 5) == []


def test_sync_reuses_embeddings_by_hash_and_matrix_aligns_with_rows(tmp_path):
    client = CountingClient()
    backend = LocalResearch(_config(), tmp_path / "index.db", client)
    shared = "Identical passage text shared by two files."
    first = backend.sync([_doc("a.md", shared, title="Same"), _doc("b.md", shared, title="Same"),
                          _doc("c.md", "A different passage.")])
    assert {key: first[key] for key in ("documents", "passages", "embedded")} == {
        "documents": 3, "passages": 3, "embedded": 2,
    }
    assert first["changes"]["summary"]["added"] == {"notes": 3}

    again = LocalResearch(_config(), tmp_path / "index.db", client)
    assert again.sync([_doc("a.md", shared, title="Same"), _doc("c.md", "A different passage."),
                       _doc("d.md", "Brand new passage.")])["embedded"] == 1
    assert client.embedded[-1] == "Title: d.md | Source: notes\nd.md\nBrand new passage."

    index = again._read_index()
    matrix = again._vectors()
    assert matrix.shape == (3, 8)
    for row, vector in zip(index["passages"], matrix, strict=True):
        expected = np.asarray(_fake_vector(row["context_header"] + "\n" + row["text"]), dtype=np.float32)
        assert np.allclose(vector, expected / np.linalg.norm(expected), atol=1e-6)
    # Unreferenced vectors are garbage collected once a snapshot is published.
    assert again.store.counts()["embeddings"] == 3


@pytest.mark.parametrize("cpu, batch_size", [(True, 4), (False, 24)])
def test_failed_sync_keeps_previous_snapshot_and_resumes_finished_batches(tmp_path, cpu, batch_size):
    path = tmp_path / "index.db"
    config = _config()
    config.embedding_on_cpu = cpu
    LocalResearch(config, path, CountingClient()).sync([_doc("keep.md", "Original text.")])
    store = IndexStore(path)
    before = (store.meta(), store.rows())

    documents = [_doc(f"n{i}.md", f"Distinct passage number {i}.") for i in range(30)]
    failing = CountingClient(fail_on_call=2)
    with pytest.raises(BackendError):
        LocalResearch(config, path, failing).sync(documents)
    assert len(failing.embedded) == batch_size
    assert (store.meta(), store.rows()) == before
    hits = LocalResearch(_config(), path, CountingClient()).search("Original", limit=3)
    assert [hit["reference"] for hit in hits] == ["notes:keep.md"]

    resumed = CountingClient()
    report = LocalResearch(config, path, resumed).sync(documents)
    assert report["embedded"] == len(documents) - batch_size
    assert not set(failing.embedded).intersection(resumed.embedded)
    assert store.counts()["passages"] == 30


def test_legacy_json_index_is_migrated_once_without_reembedding(tmp_path):
    rows = [_row("notes:a.md", "Seed fixed for the split."), _row("zotero:K1", "Paper about windows.")]
    for row in rows:
        row["vector"] = _fake_vector(row["text"])
    fingerprint = ["research", "bge-m3:latest", "digest-1"]
    legacy = tmp_path / "local-index.json"
    legacy.write_text(json.dumps({
        "version": 1, "fingerprint": fingerprint, "indexed_at": "2026-01-01T00:00:00+00:00",
        "passages": rows,
    }), encoding="utf-8")

    client = CountingClient()
    backend = LocalResearch(_config(), tmp_path / "index.db", client)
    status = backend.status()

    assert status["indexed"] and status["passages"] == 2 and status["embeddings"] == 2
    assert status["counts"] == {"notes": 1, "zotero": 1}
    assert status["indexed_at"] == "2026-01-01T00:00:00+00:00"
    assert legacy.exists()
    store = IndexStore(tmp_path / "index.db")
    assert store.meta()["embedding_key"] == embedding_key(fingerprint)
    assert np.allclose(backend._vectors()[0] * np.linalg.norm(rows[0]["vector"]), rows[0]["vector"], atol=1e-5)
    assert "vector" not in store.rows()[0]

    assert backend.sync([_doc("a.md", "Seed fixed for the split.", title="Title")])["embedded"] == 1
    # A later change to the JSON file is ignored: the store is now authoritative.
    legacy.write_text(json.dumps({"passages": []}), encoding="utf-8")
    assert LocalResearch(_config(), tmp_path / "index.db", client).status()["passages"] == 1


def test_hybrid_retrieval_uses_the_persistent_fts_index(tmp_path, monkeypatch):
    client = CountingClient()
    backend = LocalResearch(_config(), tmp_path / "index.db", client)
    backend.sync([
        _doc("drift.md", "Adaptive windowing compares two subwindows of the stream."),
        _doc("garden.md", "Tomatoes need sun and water."),
        _doc("P1", "Concept shift detectors compare windows.", title="Shift paper", source=SourceType.ZOTERO),
    ])
    connect = sqlite3.connect

    def guarded(database, *args, **kwargs):  # the product path must not rebuild FTS per query
        assert database != ":memory:", "in-memory FTS rebuilt for a query"
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", guarded)
    backend.client = None  # lexical channel only
    hits = backend.search_expanded("compare subwindows of the stream", limit=3)
    assert hits[0]["reference"] == "notes:drift.md"
    scoped = backend.search_expanded("compare windows", limit=3, source_type="zotero")
    assert [hit["reference"] for hit in scoped] == ["zotero:P1"]
    # The lexical fallback of dense search also queries the persistent index.
    backend.client = CountingClient(fail_on_call=1)
    backend.__dict__["fingerprint"] = ("research", "bge-m3:latest", "digest-1")
    fallback = backend.search("subwindows stream", limit=2)
    assert fallback[0]["reference"] == "notes:drift.md"
    assert fallback[0]["_retrieval_method"] == "bm25"


def test_cli_status_reports_store_and_reset_deletes_store_and_legacy_index(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from research_rag import cli
    from research_rag.config import local_index_path, local_store_path, save_config

    monkeypatch.chdir(tmp_path)
    save_config(_config())
    local_index_path().write_text(json.dumps({"passages": [
        _row("notes:a.md", "First."), _row("notes:a.md", "Second.", offset=146),
    ]}), encoding="utf-8")
    runner = CliRunner()

    status = runner.invoke(cli.app, ["status"])
    assert status.exit_code == 0, status.output
    assert f"Local index: {local_store_path()}" in status.output.splitlines()
    assert "Local index passages: 2" in status.output
    assert local_store_path().exists() and local_index_path().exists()

    class Confirm:
        def ask(self):
            return True

    monkeypatch.setattr(cli.questionary, "confirm", lambda *args, **kwargs: Confirm())
    reset = runner.invoke(cli.app, ["reset"])
    assert reset.exit_code == 0, reset.output
    assert not local_store_path().exists() and not local_index_path().exists()


def test_empty_or_uninitialized_file_is_not_an_existing_store(tmp_path):
    import sqlite3
    from research_rag.store import IndexStore

    empty = tmp_path / "index.db"
    empty.write_bytes(b"")
    assert not IndexStore(empty).exists()
    assert IndexStore(empty).meta() == {}

    blank = tmp_path / "blank.db"
    sqlite3.connect(blank).close()
    assert not IndexStore(blank).exists()

import importlib.util
import sqlite3

import numpy as np
import pytest

from research_rag import retrieval
from research_rag.config import Config
from research_rag.hashing import sha256
from research_rag.local import LocalResearch
from research_rag.store import SCHEMA_VERSION, IndexStore

HAS_SNOWBALL = importlib.util.find_spec("snowballstemmer") is not None
needs_snowball = pytest.mark.skipif(not HAS_SNOWBALL, reason="snowballstemmer is not installed")


def _row(reference, text, title="Title", offset=1):
    full = f"{title}\n{text}"
    return {"reference": reference, "title": title, "coverage": "full_text", "item_type": None,
            "word_offset": offset, "text": full, "hash": sha256(full)}


def _config(**overrides):
    return Config(backend_type="ollama", backend_url="http://ollama.test", **overrides)


@needs_snowball
def test_stemming_matches_spanish_inflections(tmp_path):
    store = IndexStore(tmp_path / "index.db")
    store.publish([
        _row("notes:es.md", "La recuperaci\u00f3n de los modelos depende del entrenamiento."),
    ], {"version": 1})

    assert [pid for pid, _ in store.bm25("recuperar", 10)] == [1]
    assert [pid for pid, _ in store.bm25("modelo", 10)] == [1]


@needs_snowball
def test_stemming_matches_english_inflections(tmp_path):
    store = IndexStore(tmp_path / "index.db")
    store.publish([
        _row("notes:en.md", "Retrieving relevant passages improves search quality."),
    ], {"version": 1})

    assert [pid for pid, _ in store.bm25("retrieval", 10)] == [1]


def test_accent_folding_matches_unaccented_queries(tmp_path):
    store = IndexStore(tmp_path / "index.db")
    store.publish([_row("notes:accent.md", "La evaluaci\u00f3n fue estable.")], {"version": 1})

    assert [pid for pid, _ in store.bm25("evaluacion", 10)] == [1]


def test_stemming_falls_back_to_raw_tokens_without_snowballstemmer(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "snowballstemmer", None)
    store = IndexStore(tmp_path / "index.db")
    store.publish([
        _row("notes:es.md", "La recuperaci\u00f3n de los modelos depende del entrenamiento."),
    ], {"version": 1})

    # Accent folding and raw token matching still work.
    assert [pid for pid, _ in store.bm25("recuperacion", 10)] == [1]
    # Without the optional stemmer the two inflections are not conflated.
    assert store.bm25("recuperar", 10) == []


_V1_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE passages (
    id INTEGER PRIMARY KEY,
    reference TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    coverage TEXT,
    item_type TEXT,
    word_offset INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL DEFAULT '',
    hash TEXT NOT NULL,
    source_hint TEXT NOT NULL DEFAULT '',
    section TEXT,
    page INTEGER,
    line_start INTEGER,
    line_end INTEGER,
    extra TEXT
);
CREATE INDEX passages_reference ON passages(reference);
CREATE INDEX passages_hash ON passages(hash);
CREATE TABLE embeddings (
    id INTEGER PRIMARY KEY,
    model TEXT NOT NULL,
    hash TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    UNIQUE (model, hash)
);
CREATE VIRTUAL TABLE passages_fts USING fts5(
    title, source_hint, text,
    content='passages', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
"""


def _write_v1_store(path, text="La recuperaci\u00f3n de los modelos depende del entrenamiento."):
    reference = "notes:es.md"
    title = "Title"
    full = f"{title}\n{text}"
    digest = sha256(full)
    blob = np.asarray([1.0, 2.0], dtype="<f4").tobytes()
    with sqlite3.connect(path) as db:
        db.executescript(_V1_SCHEMA)
        db.execute(
            "INSERT INTO passages (id, reference, title, coverage, item_type, word_offset, "
            "text, hash, source_hint, section, page, line_start, line_end, extra) "
            "VALUES (1, ?, ?, 'full_text', NULL, 1, ?, ?, 'note document', NULL, NULL, NULL, NULL, NULL)",
            (reference, title, full, digest),
        )
        db.execute("INSERT INTO passages_fts(passages_fts) VALUES ('rebuild')")
        db.execute(
            "INSERT INTO embeddings (model, hash, dim, vector) VALUES (?, ?, ?, ?)",
            ("m@d", digest, 2, blob),
        )
        db.execute("PRAGMA user_version = 1")
    return reference, digest


def test_v1_store_migrates_to_current_schema_without_reembedding(tmp_path):
    path = tmp_path / "index.db"
    reference, _ = _write_v1_store(path)

    store = IndexStore(path)
    rows = store.rows()

    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        columns = {row[1] for row in db.execute("PRAGMA table_info(passages)")}
    assert "stemmed" in columns
    assert [row["reference"] for row in rows] == [reference]
    assert store.counts()["embeddings"] == 1
    assert store.matrix(rows, "m@d").shape == (1, 2)
    # FTS was rebuilt from stored passages and still serves raw queries.
    assert [pid for pid, _ in store.bm25("recuperacion", 10)] == [1]


@needs_snowball
def test_migration_populates_the_stemmed_index(tmp_path):
    path = tmp_path / "index.db"
    _write_v1_store(path)

    store = IndexStore(path)
    store.rows()  # trigger the migration

    assert [pid for pid, _ in store.bm25("recuperar", 10)] == [1]


def test_query_cache_hit_miss_and_normalized_key(tmp_path):
    class RewriteClient:
        def __init__(self):
            self.calls = []

        def chat(self, model, system, prompt, schema):
            self.calls.append(prompt)
            return {"queries": [f"rewrite of {prompt}"]}

    client = RewriteClient()
    backend = LocalResearch(_config(), tmp_path / "index.db", client)
    backend.store.publish([_row("notes:a.md", "Some passage.")], {"version": 1})

    first, _ = backend._query_variants("dense retrieval")
    second, _ = backend._query_variants("Dense   RETRIEVAL")
    third, _ = backend._query_variants("another question")

    assert len(client.calls) == 2
    assert first[1:] == second[1:]
    assert second[1] == "rewrite of dense retrieval"
    assert third[1] == "rewrite of another question"


def test_query_cache_evicts_least_recently_used_entries(tmp_path):
    store = IndexStore(tmp_path / "index.db")
    store.publish([_row("notes:a.md", "Some passage.")], {"version": 1})

    store.query_cache_put("one", ["a"], max_entries=2)
    assert store.query_cache_get("one") == ["a"]  # touch, becomes most recent
    store.query_cache_put("two", ["b"], max_entries=2)
    store.query_cache_put("three", ["c"], max_entries=2)

    assert store.query_cache_get("one") is None
    assert store.query_cache_get("two") == ["b"]
    assert store.query_cache_get("three") == ["c"]


def test_query_cache_can_be_disabled(tmp_path):
    class RewriteClient:
        calls = 0

        def chat(self, model, system, prompt, schema):
            self.calls += 1
            return {"queries": []}

    client = RewriteClient()
    backend = LocalResearch(_config(query_cache=False), tmp_path / "index.db", client)
    backend.store.publish([_row("notes:a.md", "Some passage.")], {"version": 1})

    backend._query_variants("same query")
    backend._query_variants("same query")

    assert client.calls == 2


def test_stems_are_published_when_search_stemming_disabled_and_rebuilt_after_install(tmp_path, monkeypatch):
    class Stemmer:
        def stemWord(self, word):
            return {"running": "run", "runs": "run"}.get(word, word)
    class Snowball:
        @staticmethod
        def stemmer(language):
            return Stemmer()
    monkeypatch.setattr(retrieval, "snowballstemmer", None)
    monkeypatch.setattr(retrieval, "_STEMMERS", {})
    store = IndexStore(tmp_path / "index.db")
    rows = [_row("notes:a", "running quickly")]
    store.publish(rows, {"stemming": False})
    assert store.meta()["stems_available"] is False
    monkeypatch.setattr(retrieval, "snowballstemmer", Snowball())
    store.publish(rows, {"stemming": False})
    assert store.meta()["stems_available"] is True
    assert [pid for pid, _ in store.bm25("runs", 10)] == [1]


def test_fusion_includes_stem_only_when_raw_fills_limit(tmp_path, monkeypatch):
    class Stemmer:
        def stemWord(self, word):
            return {"running": "run", "runs": "run"}.get(word, word)
    class Snowball:
        @staticmethod
        def stemmer(language):
            return Stemmer()
    monkeypatch.setattr(retrieval, "snowballstemmer", Snowball())
    monkeypatch.setattr(retrieval, "_STEMMERS", {})
    store = IndexStore(tmp_path / "index.db")
    store.publish([_row("notes:stem", "running"), _row("notes:exact", "runs runs", title="runs"),
                   _row("notes:weak", "runs")], {})
    ranked = [pid for pid, _ in store.bm25("runs", 2)]
    assert ranked[0] == 2
    assert 1 in ranked


@pytest.mark.parametrize("layout", ["v1", "graph_v2", "stem_v2"])
def test_migration_rolls_back_all_changes_on_failure(tmp_path, monkeypatch, layout):
    from research_rag import store as module
    path = tmp_path / "index.db"
    _write_v1_store(path)
    with sqlite3.connect(path) as db:
        if layout == "graph_v2":
            db.executescript(module._EDGES_SCHEMA)
        elif layout == "stem_v2":
            db.execute("ALTER TABLE passages ADD COLUMN stemmed TEXT NOT NULL DEFAULT ''")
            db.execute("CREATE VIRTUAL TABLE passages_stem USING fts5(stemmed, content='passages', content_rowid='id')")
            db.execute("CREATE TABLE query_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, used_at INTEGER NOT NULL)")
        db.execute(f"PRAGMA user_version = {1 if layout == 'v1' else 2}")
        before = db.execute("SELECT type, name, sql FROM sqlite_master ORDER BY name").fetchall()
    monkeypatch.setattr(module, "_EDGES_SCHEMA", "CREATE TABLE invalid (;")
    with pytest.raises(module.StoreError):
        IndexStore(path).rows()
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == (1 if layout == "v1" else 2)
        assert db.execute("SELECT type, name, sql FROM sqlite_master ORDER BY name").fetchall() == before
        assert db.execute("SELECT count(*) FROM passages_fts WHERE passages_fts MATCH 'modelos'").fetchone()[0] == 1

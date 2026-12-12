"""Persistent SQLite store for the local passage index.

Layout of ``.research-rag/index.db``:

* ``meta``        key/value snapshot metadata (format version, fingerprint, ...).
* ``passages``    one row per indexed passage. Core citation fields are columns;
                  optional location fields (section, page, lines) are nullable
                  columns and any other metadata round-trips through ``extra``.
* ``embeddings``  content-addressed vectors keyed by (embedding model, passage
                  hash), stored as little-endian float32 blobs. Identical
                  passages share one vector, and vectors survive re-chunking.
* ``passages_fts`` an external-content FTS5 index over title, source hint and
                  text, used for BM25 without rebuilding anything per query.
* ``edges``       deterministic knowledge-graph edges between indexed sources
                  (``src``, ``dst``, ``kind``, ``evidence``).

Publishing a snapshot replaces passages, FTS rows, edges and metadata in one
transaction, so readers always see either the previous or the new snapshot.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from research_rag import retrieval
from research_rag.hashing import sha256
from research_rag.retrieval import (
    _source_hint,
    _stemmed_index_text,
    raw_match_expression,
    stem_match_expression,
)

SCHEMA_VERSION = 3
# Columns stored natively; every other key of a passage row goes to ``extra``.
_CORE_COLUMNS = ("reference", "title", "coverage", "item_type", "word_offset", "text", "hash")
_OPTIONAL_COLUMNS = ("section", "page", "line_start", "line_end")
# Column order of the passages table as written by _encode_row.
_PASSAGE_COLUMNS = (
    "id, reference, title, coverage, item_type, word_offset, text, hash, "
    "source_hint, section, page, line_start, line_end, stemmed, extra"
)
# Keys that describe storage, not the passage, and are never persisted as extra.
_TRANSIENT_KEYS = {"id", "vector", "source_hint", "extra", "stemmed"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS passages (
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
    stemmed TEXT NOT NULL DEFAULT '',
    extra TEXT
);
CREATE INDEX IF NOT EXISTS passages_reference ON passages(reference);
CREATE INDEX IF NOT EXISTS passages_hash ON passages(hash);
-- A rowid table on purpose: WITHOUT ROWID with random hash keys and 4 KiB
-- blobs fragments badly and makes full reads orders of magnitude slower.
CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY,
    model TEXT NOT NULL,
    hash TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    UNIQUE (model, hash)
);
CREATE TABLE IF NOT EXISTS query_cache (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    used_at INTEGER NOT NULL
);
"""
_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
    title, source_hint, text,
    content='passages', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE IF NOT EXISTS passages_stem USING fts5(
    stemmed,
    content='passages', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
"""
_EDGES_SCHEMA = """
CREATE TABLE IF NOT EXISTS edges (
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    kind TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (src, dst, kind, evidence)
);
CREATE INDEX IF NOT EXISTS edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst);
"""
_SCHEMA += _FTS_SCHEMA + _EDGES_SCHEMA
# Same field weights as the in-memory BM25 used elsewhere: title 12, hint 4,
# text 1. Stems live in their own FTS table so raw-match scores keep the exact
# ordering they had before stemming existed.
_BM25_RAW = "bm25(passages_fts, 12.0, 4.0, 1.0)"
_BM25_STEM = "bm25(passages_stem, 1.0)"
# Memory-mapped reads avoid one system call per page when loading vectors.
_MMAP_BYTES = 1 << 30


class StoreError(Exception):
    """Raised when the index store cannot be read or written."""


def embedding_key(fingerprint: Sequence[str] | None) -> str:
    """Identify the embedding space of a snapshot (model name plus digest)."""
    if not fingerprint or len(fingerprint) < 3:
        return ""
    return f"{fingerprint[1]}@{fingerprint[2]}"


def _migrate(db: sqlite3.Connection, version: int) -> None:
    """Upgrade an older schema in place, rebuilding FTS from stored passages.

    Idempotent across the two independent version-2 layouts (graph edges, or
    stemmed FTS + query cache): every step only adds what is missing. The
    migration never re-embeds: vectors are keyed by passage hash and stay
    untouched. Only the stemmed column and the FTS index are recomputed.
    """
    if version not in (1, 2):
        raise StoreError(
            f"Unsupported index store version {version}. Delete the store and sync again."
        )
    db.execute("BEGIN IMMEDIATE")
    try:
        current = db.execute("PRAGMA user_version").fetchone()[0]
        if current == SCHEMA_VERSION:
            db.commit()
            return
        if current not in (1, 2):
            raise StoreError(f"Unsupported index store version {current}.")
        _migrate_in_transaction(db)
        db.commit()
    except BaseException:
        db.rollback()
        raise


def _migrate_in_transaction(db: sqlite3.Connection) -> None:
    columns = {row[1] for row in db.execute("PRAGMA table_info(passages)")}
    if "stemmed" not in columns:
        db.execute("ALTER TABLE passages ADD COLUMN stemmed TEXT NOT NULL DEFAULT ''")
    db.executemany(
        "UPDATE passages SET stemmed = ? WHERE id = ?",
        ((_stemmed_index_text(" ".join(filter(None, (title, hint, text)))), rowid)
         for rowid, title, hint, text in
         db.execute("SELECT id, title, source_hint, text FROM passages").fetchall()),
    )
    db.execute("DROP TABLE IF EXISTS passages_fts")
    db.execute("DROP TABLE IF EXISTS passages_stem")
    for statement in _FTS_SCHEMA.split(";"):
        if statement.strip():
            db.execute(statement)
    db.execute("INSERT INTO passages_fts(passages_fts) VALUES ('rebuild')")
    db.execute("INSERT INTO passages_stem(passages_stem) VALUES ('rebuild')")
    db.execute(
        "CREATE TABLE IF NOT EXISTS query_cache ("
        "key TEXT PRIMARY KEY, value TEXT NOT NULL, used_at INTEGER NOT NULL)"
    )
    for statement in _EDGES_SCHEMA.split(";"):
        if statement.strip():
            db.execute(statement)
    db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
               ("stems_available", json.dumps(retrieval.snowballstemmer is not None)))
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def _to_blob(vector) -> tuple[int, bytes]:
    array = np.asarray(vector, dtype="<f4").ravel()
    return int(array.shape[0]), array.tobytes()


class IndexStore:
    """SQLite-backed passage, embedding and full-text store."""

    def __init__(self, path: Path):
        self.path = Path(path)

    # ------------------------------------------------------------ connections
    def exists(self) -> bool:
        """True only for an initialized store.

        ``sqlite3.connect`` creates an empty file as a side effect, and an
        interrupted first sync can leave one behind; an empty file (or one
        without our schema version) is treated as "no store yet" so the next
        sync initializes it instead of refusing to run.
        """
        try:
            if not self.path.is_file() or self.path.stat().st_size == 0:
                return False
            with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)) as db:
                return db.execute("PRAGMA user_version").fetchone()[0] != 0
        except (OSError, sqlite3.Error):
            return False

    @contextmanager
    def _connect(self, *, create: bool = False) -> Iterator[sqlite3.Connection]:
        if not create and not self.exists():
            raise StoreError(f"No index store at {self.path}.")
        try:
            if create:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            # Short-lived connections keep no file handle open between calls,
            # so Windows can replace or delete the database (sync, reset).
            with closing(sqlite3.connect(self.path, timeout=30)) as db:
                db.row_factory = sqlite3.Row
                db.execute(f"PRAGMA mmap_size = {_MMAP_BYTES}")
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if create and version == 0:
                    db.executescript(_SCHEMA)
                    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    db.commit()
                elif version != SCHEMA_VERSION:
                    _migrate(db, version)
                    db.commit()
                yield db
        except sqlite3.Error as exc:
            raise StoreError(f"Index store error ({self.path}): {exc}") from exc

    # ------------------------------------------------------------------- meta
    def meta(self) -> dict:
        """Return snapshot metadata, or an empty dict when nothing is stored."""
        if not self.exists():
            return {}
        with self._connect() as db:
            return {row["key"]: json.loads(row["value"]) for row in db.execute("SELECT key, value FROM meta")}

    # ------------------------------------------------------------- embeddings
    def embedded_hashes(self, model: str) -> set[str]:
        if not self.exists():
            return set()
        with self._connect() as db:
            return {row[0] for row in db.execute("SELECT hash FROM embeddings WHERE model = ?", (model,))}

    def put_embeddings(self, model: str, vectors: Iterable[tuple[str, Sequence[float]]]) -> None:
        """Persist content-addressed embeddings without touching the published snapshot.

        Vectors are only referenced once a snapshot is published, so storing them
        early lets an interrupted sync resume without re-embedding finished batches.
        """
        with self._connect(create=True) as db, db:
            db.executemany(
                "INSERT OR REPLACE INTO embeddings (model, hash, dim, vector) VALUES (?, ?, ?, ?)",
                ((model, digest, *_to_blob(vector)) for digest, vector in vectors),
            )

    # --------------------------------------------------------------- publish
    def publish(self, rows: list[dict], meta: dict, *,
                embeddings: dict[str, Sequence[float]] | None = None,
                edges: Iterable[dict] | None = None) -> None:
        """Atomically replace the passage snapshot and its metadata.

        ``embeddings`` (hash -> vector) are written in the same transaction under
        ``meta['embedding_key']``. Vectors no snapshot references are dropped.
        ``edges`` (a list of ``src``/``dst``/``kind``/``evidence`` dicts) replace
        the knowledge-graph table when given; ``None`` leaves it untouched.
        """
        meta = {**meta, "stems_available": retrieval.snowballstemmer is not None}
        model = meta.get("embedding_key", "")
        with self._connect(create=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if edges is not None:
                db.execute("DELETE FROM edges")
                db.executemany(
                    "INSERT OR REPLACE INTO edges (src, dst, kind, evidence) VALUES (?, ?, ?, ?)",
                    ((edge["src"], edge["dst"], edge["kind"], edge.get("evidence") or "")
                     for edge in edges),
                )
            if embeddings:
                db.executemany(
                    "INSERT OR REPLACE INTO embeddings (model, hash, dim, vector) VALUES (?, ?, ?, ?)",
                    ((model, digest, *_to_blob(vector)) for digest, vector in embeddings.items()),
                )
            encoded = [_encode_row(position, row)
                       for position, row in enumerate(rows, 1)]
            current = [tuple(row) for row in db.execute(f"SELECT {_PASSAGE_COLUMNS} FROM passages ORDER BY id")]
            if encoded != current:  # an unchanged corpus keeps its rows and FTS index
                db.execute("INSERT INTO passages_fts(passages_fts) VALUES ('delete-all')")
                db.execute("INSERT INTO passages_stem(passages_stem) VALUES ('delete-all')")
                db.execute("DELETE FROM passages")
                placeholders = ", ".join("?" * _PASSAGE_COLUMNS.count(","))
                db.executemany(
                    f"INSERT INTO passages ({_PASSAGE_COLUMNS}) VALUES (?, {placeholders})", encoded,
                )
                db.execute("INSERT INTO passages_fts(passages_fts) VALUES ('rebuild')")
                db.execute("INSERT INTO passages_stem(passages_stem) VALUES ('rebuild')")
            db.execute("DELETE FROM meta")
            db.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                ((key, json.dumps(value, ensure_ascii=False)) for key, value in meta.items()),
            )
            db.execute(
                "DELETE FROM embeddings WHERE NOT (model = ? AND hash IN (SELECT hash FROM passages))",
                (model,),
            )

    # ------------------------------------------------------------------ reads
    def rows(self) -> list[dict]:
        """Return every passage row in id order (the order of :meth:`matrix`)."""
        if not self.exists():
            return []
        with self._connect() as db:
            return [_decode_row(row) for row in db.execute(
                "SELECT id, reference, title, coverage, item_type, word_offset, text, hash, "
                "section, page, line_start, line_end, extra FROM passages ORDER BY id"
            )]

    def reference_hashes(self) -> dict[str, dict]:
        """Per reference of the published snapshot: its title and ordered passage hashes.

        Cheap (no passage text) so a sync can diff the previous snapshot.
        """
        if not self.exists():
            return {}
        snapshot: dict[str, dict] = {}
        with self._connect() as db:
            for reference, title, digest in db.execute(
                "SELECT reference, title, hash FROM passages ORDER BY id"
            ):
                entry = snapshot.setdefault(reference, {"title": title or "", "hashes": []})
                entry["hashes"].append(digest)
        return snapshot

    def matrix(self, rows: list[dict], model: str) -> np.ndarray:
        """Return float32 vectors aligned with ``rows``; rows without a vector are zero.

        Shape is ``(len(rows), dim)``, or ``(len(rows), 0)`` when no row has a vector.
        """
        if not rows or not self.exists():
            return np.zeros((len(rows), 0), dtype=np.float32)
        wanted = {row["hash"] for row in rows}
        with self._connect() as db:
            # A sequential table scan reads the blobs in storage order; going
            # through the (model, hash) index would read them in random order.
            vectors = {
                row[0]: (row[1], row[2]) for row in db.execute(
                    "SELECT hash, dim, vector FROM embeddings NOT INDEXED WHERE model = ?", (model,)
                ) if row[0] in wanted
            }
        dims = {dim for dim, _ in vectors.values()}
        if not dims:
            return np.zeros((len(rows), 0), dtype=np.float32)
        if len(dims) > 1:
            raise StoreError("Stored embeddings have mixed dimensions. Rebuild the local index.")
        dim = dims.pop()
        matrix = np.zeros((len(rows), dim), dtype=np.float32)
        for position, row in enumerate(rows):
            stored = vectors.get(row["hash"])
            if stored is not None:
                matrix[position] = np.frombuffer(stored[1], dtype="<f4")
        return matrix

    def counts(self) -> dict:
        """Cheap statistics without loading passage text."""
        if not self.exists():
            return {"passages": 0, "references": {}, "embeddings": 0}
        with self._connect() as db:
            references = {}
            for row in db.execute(
                "SELECT substr(reference, 1, instr(reference, ':') - 1) AS kind, "
                "COUNT(DISTINCT reference) FROM passages GROUP BY kind"
            ):
                references[row[0]] = row[1]
            passages = db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
            embeddings = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        return {"passages": passages, "references": references, "embeddings": embeddings}

    # ------------------------------------------------------------------ edges
    def graph_edges(self) -> list[dict]:
        """Return every stored knowledge-graph edge."""
        if not self.exists():
            return []
        with self._connect() as db:
            return [
                {"src": row[0], "dst": row[1], "kind": row[2], "evidence": row[3]}
                for row in db.execute("SELECT src, dst, kind, evidence FROM edges")
            ]

    def neighbors(self, reference: str, *, kinds: Sequence[str] | None = None) -> list[dict]:
        """Return incoming and outgoing edges, each with its ``direction``.

        Every entry is ``{"reference", "kind", "evidence", "direction"}`` where
        ``reference`` is the other endpoint and ``direction`` is ``"out"`` when
        ``reference`` is the edge source or ``"in"`` when it is the target.
        """
        if not self.exists():
            return []
        with self._connect() as db:
            rows = db.execute(
                "SELECT src, dst, kind, evidence FROM edges WHERE src = ? OR dst = ?",
                (reference, reference),
            )
            result = []
            for src, dst, kind, evidence in rows:
                if kinds and kind not in kinds:
                    continue
                outgoing = src == reference
                result.append({
                    "reference": dst if outgoing else src, "kind": kind,
                    "evidence": evidence or "", "direction": "out" if outgoing else "in",
                })
        result.sort(key=lambda edge: (edge["kind"], edge["reference"], edge["direction"], edge["evidence"]))
        return result

    def bm25(
        self, query: str, limit: int, *, prefixes: Sequence[str] | None = None,
        references: Iterable[str] | None = None, ids: Iterable[int] | None = None,
        stemming: bool = True,
    ) -> list[tuple[int, float]]:
        """Rank passages with BM25 over the persistent FTS index.

        Returns ``(passage id, score)`` pairs in reciprocal-rank fusion order.
        ``prefixes`` keeps references starting with any prefix (``"zotero:"``),
        ``references`` keeps exact references and ``ids`` keeps passage ids.
        """
        match = raw_match_expression(query)
        if match is None or limit <= 0 or not self.exists():
            return []
        stem_match = stem_match_expression(query) if stemming else None
        # Filters are applied in Python while reading the ranked FTS cursor:
        # pushing a rowid IN (...) or a JOIN into the FTS query makes SQLite probe
        # the full-text index once per candidate row, which is far slower.
        raw_sql = f"SELECT rowid, {_BM25_RAW} AS rank FROM passages_fts WHERE passages_fts MATCH ? ORDER BY rank, rowid"
        stem_sql = f"SELECT rowid, {_BM25_STEM} AS rank FROM passages_stem WHERE passages_stem MATCH ? ORDER BY rank, rowid"
        with self._connect() as db:
            allowed = None if ids is None else set(ids)
            if prefixes or references is not None:
                scoped = self._ids_for(db, prefixes, references)
                allowed = scoped if allowed is None else allowed & scoped
            if stem_match is None:
                rows = ((rowid, max(0.0, -rank)) for rowid, rank in db.execute(raw_sql, (match,))
                        if allowed is None or rowid in allowed)
                return list(islice(rows, limit))
            scores: dict[int, float] = {}
            for sql, expression in ((raw_sql, match), (stem_sql, stem_match)):
                if expression is None:
                    continue
                rank_number = 0
                for rowid, _rank in db.execute(sql, (expression,)):
                    if allowed is not None and rowid not in allowed:
                        continue
                    rank_number += 1
                    scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (60 + rank_number)
                    if rank_number >= limit:
                        break
            return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]

    # ------------------------------------------------------------ query cache
    def query_cache_get(self, key: str) -> list[str] | None:
        """Return cached query rewrites for ``key`` and mark them recently used."""
        if not self.exists():
            return None
        with self._connect() as db:
            row = db.execute("SELECT value FROM query_cache WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            value = row[0]
            db.execute("UPDATE query_cache SET used_at = ? WHERE key = ?", (time.time_ns(), key))
            db.commit()
        try:
            rewrites = json.loads(value)
        except ValueError:
            return None
        return rewrites if isinstance(rewrites, list) else None

    def query_cache_put(self, key: str, rewrites: Sequence[str], *, max_entries: int = 512) -> None:
        """Store query rewrites and evict the least recently used entries over the cap."""
        if max_entries <= 0 or not self.exists():
            return
        with self._connect() as db, db:
            db.execute(
                "INSERT OR REPLACE INTO query_cache (key, value, used_at) VALUES (?, ?, ?)",
                (key, json.dumps(list(rewrites)), time.time_ns()),
            )
            db.execute(
                "DELETE FROM query_cache WHERE key NOT IN ("
                "SELECT key FROM query_cache ORDER BY used_at DESC, key LIMIT ?)",
                (int(max_entries),),
            )

    @staticmethod
    def _ids_for(
        db: sqlite3.Connection, prefixes: Sequence[str] | None, references: Iterable[str] | None,
    ) -> set[int]:
        """Passage ids whose reference matches any prefix and, if given, an exact reference."""
        ids = None
        if prefixes:
            ids = set()
            for prefix in prefixes:
                # Range scan on the reference index; "\U0010ffff" sorts after any suffix.
                ids.update(row[0] for row in db.execute(
                    "SELECT id FROM passages WHERE reference >= ? AND reference < ?",
                    (prefix, prefix + "\U0010ffff"),
                ))
        if references is not None:
            exact = set()
            for reference in set(references):
                exact.update(row[0] for row in db.execute(
                    "SELECT id FROM passages WHERE reference = ?", (reference,)
                ))
            ids = exact if ids is None else ids & exact
        return ids if ids is not None else set()

    # -------------------------------------------------------------- migration
    def import_legacy_json(self, legacy_path: Path) -> bool:
        """Create the store from a legacy ``local-index.json`` without re-embedding.

        The JSON file is left in place. The database is written to a temporary
        file and renamed, so a failed import never leaves a partial store.
        """
        try:
            index = json.loads(Path(legacy_path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
        except (OSError, ValueError) as exc:
            raise StoreError(f"Could not read the legacy local index: {exc}") from exc
        if not isinstance(index, dict) or not isinstance(index.get("passages"), list):
            raise StoreError("The legacy local index is invalid.")
        fingerprint = index.get("fingerprint")
        meta = {
            "version": index.get("version"), "fingerprint": fingerprint,
            "indexed_at": index.get("indexed_at"), "embedding_key": embedding_key(fingerprint),
            "migrated_from": Path(legacy_path).name,
        }
        rows = [dict(row) for row in index["passages"]]
        vectors = {}
        for row in rows:
            row.setdefault("hash", sha256(row.get("text", "")))
            if row.get("vector") is not None:
                vectors[row["hash"]] = row["vector"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, suffix=".db.tmp", delete=False) as handle:
            temp_path = Path(handle.name)
        try:
            IndexStore(temp_path).publish(rows, meta, embeddings=vectors)
            os.replace(temp_path, self.path)
        except OSError as exc:
            raise StoreError(f"Could not migrate the legacy local index: {exc}") from exc
        finally:
            temp_path.unlink(missing_ok=True)
        return True


def _encode_row(position: int, row: dict, *, stemming: bool = True) -> tuple:
    extra = {
        key: value for key, value in row.items()
        if key not in _CORE_COLUMNS and key not in _OPTIONAL_COLUMNS and key not in _TRANSIENT_KEYS
    }
    if isinstance(row.get("extra"), dict):
        extra = {**row["extra"], **extra}
    hint = " ".join(filter(None, (_source_hint(row["reference"], row), row.get("context_header"))))
    stemmed = _stemmed_index_text(
        " ".join(filter(None, (row.get("title"), hint, row.get("text"))))
    ) if stemming else ""
    return (
        position, row["reference"], row.get("title") or "", row.get("coverage"), row.get("item_type"),
        int(row.get("word_offset") or 0), row.get("text") or "", row["hash"],
        hint,
        *(row.get(key) for key in _OPTIONAL_COLUMNS),
        stemmed,
        json.dumps(extra, ensure_ascii=False) if extra else None,
    )


def _decode_row(record: sqlite3.Row) -> dict:
    row = {key: record[key] for key in ("id", *_CORE_COLUMNS)}
    for key in _OPTIONAL_COLUMNS:
        if record[key] is not None:
            row[key] = record[key]
    if record["extra"]:
        for key, value in json.loads(record["extra"]).items():
            row.setdefault(key, value)
    return row

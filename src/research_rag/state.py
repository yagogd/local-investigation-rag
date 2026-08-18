"""SQLite-backed sync state registry."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from research_rag.models import SyncRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_key TEXT NOT NULL,
    title TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    backend_doc_id TEXT,
    status TEXT NOT NULL DEFAULT 'synced',
    last_synced_at TEXT,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source_type, source_key);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_record(row: sqlite3.Row) -> SyncRecord:
    return SyncRecord(
        doc_id=row["doc_id"],
        source_type=row["source_type"],
        source_key=row["source_key"],
        title=row["title"],
        content_hash=row["content_hash"],
        backend_doc_id=row["backend_doc_id"],
        status=row["status"],
        last_synced_at=row["last_synced_at"],
        error_message=row["error_message"],
    )


class State:
    """Thin wrapper around a SQLite database holding per-document sync state."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def __enter__(self) -> "State":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def get(self, doc_id: str) -> SyncRecord | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return _row_to_record(row) if row else None

    def get_all(self) -> dict[str, SyncRecord]:
        rows = self._conn.execute("SELECT * FROM documents").fetchall()
        return {row["doc_id"]: _row_to_record(row) for row in rows}

    def upsert(self, record: SyncRecord) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO documents
                (doc_id, source_type, source_key, title, content_hash,
                 backend_doc_id, status, last_synced_at, error_message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.doc_id,
                record.source_type,
                record.source_key,
                record.title,
                record.content_hash,
                record.backend_doc_id,
                record.status,
                record.last_synced_at,
                record.error_message,
            ),
        )
        self._conn.commit()

    def delete(self, doc_id: str) -> None:
        self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        self._conn.commit()

    def counts(self) -> dict[str, int]:
        """Return ``{source_type: count}`` for currently tracked documents."""
        rows = self._conn.execute(
            "SELECT source_type, COUNT(*) AS n FROM documents GROUP BY source_type"
        ).fetchall()
        return {row["source_type"]: row["n"] for row in rows}

    def error_count(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM documents WHERE status = 'error'"
        ).fetchone()
        return row["n"]

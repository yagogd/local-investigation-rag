"""Core domain models shared across the application.

Deliberately small: we model only what the sync pipeline actually needs.
One source artifact (file / note / paper) maps to exactly one
:class:`Document`; retrieval passages are derived from it by
:mod:`research_rag.chunking`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SourceType(str, Enum):
    """Kinds of sources the tool can ingest."""

    CODE = "code"
    NOTES = "notes"
    ZOTERO = "zotero"
    PAPERS = "papers"


@dataclass
class Document:
    """A normalized, backend-agnostic unit of content to be indexed.

    ``content`` already contains the human-readable citation header, so the
    hash covers both provenance and body. ``metadata`` holds the rich
    structured data that AnythingLLM cannot store natively.
    """

    id: str
    source_type: SourceType
    source_key: str
    title: str
    content: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SyncRecord:
    """Row of persisted sync state for one document."""

    doc_id: str
    source_type: str
    source_key: str
    title: str
    content_hash: str
    backend_doc_id: str | None = None
    status: str = "synced"
    last_synced_at: str | None = None
    error_message: str | None = None


@dataclass
class SyncPlan:
    """Diff between current scan and persisted state."""

    to_add: list[Document] = field(default_factory=list)
    to_update: list[Document] = field(default_factory=list)
    to_delete: list[SyncRecord] = field(default_factory=list)
    to_skip: int = 0

    @property
    def is_empty(self) -> bool:
        return not (self.to_add or self.to_update or self.to_delete)


@dataclass
class SyncResult:
    """Outcome of applying a :class:`SyncPlan` against a backend."""

    added: int = 0
    updated: int = 0
    deleted: int = 0
    skipped: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return bool(self.errors)

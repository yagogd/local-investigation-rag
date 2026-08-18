"""Minimal RAG backend interface.

The interface is intentionally small and honest: AnythingLLM does not expose a
real "update" or "upsert" primitive, so the contract only defines
``add_document`` and ``remove_document``. The sync engine turns a modification
into ``remove(old)`` followed by ``add(new)``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from research_rag.models import Document


class BackendError(Exception):
    """Raised when a backend operation fails in a non-transient way."""


@runtime_checkable
class RagBackend(Protocol):
    def health_check(self) -> bool:
        """Return True when the backend is reachable and authenticated."""
        ...

    def ensure_workspace(self, name: str) -> str:
        """Create the workspace if needed and return its slug."""
        ...

    def add_document(self, document: Document, workspace: str) -> str:
        """Add a document to ``workspace``; return the backend's document id."""
        ...

    def remove_document(self, backend_doc_id: str, workspace: str) -> None:
        """Remove a previously added document (by backend id) from ``workspace``."""
        ...

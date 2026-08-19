"""Sync engine: scan -> diff -> apply against a backend."""

from __future__ import annotations

from research_rag.backends.base import BackendError, RagBackend
from research_rag.config import Config
from research_rag.models import Document, SyncPlan, SyncRecord, SyncResult
from research_rag.sources.code import scan_code
from research_rag.sources.notes import scan_notes
from research_rag.sources.zotero import scan_zotero
from research_rag.state import State, utc_now_iso


def scan_sources(config: Config) -> list[Document]:
    """Collect normalized documents from all enabled sources."""
    docs: list[Document] = []
    if config.code_path:
        docs.extend(
            scan_code(
                config.code_path,
                max_size=config.max_file_size,
                project=config.project_name,
            )
        )
    if config.notes_path:
        docs.extend(
            scan_notes(
                config.notes_path,
                max_size=config.max_file_size,
                project=config.project_name,
            )
        )
    if config.zotero_enabled and config.zotero_collection_key:
        docs.extend(
            scan_zotero(
                config.zotero_collection_key,
                project=config.project_name,
            )
        )
    return docs


def compute_plan(state: State, docs: list[Document]) -> SyncPlan:
    """Diff the current scan against persisted state.

    - new document (or previously errored) -> add
    - changed hash -> update (remove old + add new)
    - unchanged -> skip
    - tracked but no longer present -> delete
    """
    existing = state.get_all()
    plan = SyncPlan()
    seen: set[str] = set()

    for doc in docs:
        seen.add(doc.id)
        record = existing.get(doc.id)
        if record is None or record.status == "error":
            plan.to_add.append(doc)
        elif record.content_hash != doc.content_hash:
            plan.to_update.append(doc)
        else:
            plan.to_skip += 1

    for doc_id, record in existing.items():
        if doc_id not in seen:
            plan.to_delete.append(record)

    return plan


def _error_record(doc: Document, message: str) -> SyncRecord:
    return SyncRecord(
        doc_id=doc.id,
        source_type=doc.source_type.value,
        source_key=doc.source_key,
        title=doc.title,
        content_hash=doc.content_hash,
        backend_doc_id=None,
        status="error",
        last_synced_at=utc_now_iso(),
        error_message=message,
    )


def _synced_record(doc: Document, backend_doc_id: str) -> SyncRecord:
    return SyncRecord(
        doc_id=doc.id,
        source_type=doc.source_type.value,
        source_key=doc.source_key,
        title=doc.title,
        content_hash=doc.content_hash,
        backend_doc_id=backend_doc_id,
        status="synced",
        last_synced_at=utc_now_iso(),
    )


def apply_plan(
    backend: RagBackend,
    state: State,
    plan: SyncPlan,
    workspace: str,
) -> SyncResult:
    """Execute a :class:`SyncPlan` against the backend and persist results."""
    result = SyncResult(skipped=plan.to_skip)

    for doc in plan.to_add:
        try:
            backend_doc_id = backend.add_document(doc, workspace)
            state.upsert(_synced_record(doc, backend_doc_id))
            result.added += 1
        except BackendError as exc:
            result.errors.append((doc.source_key, str(exc)))
            state.upsert(_error_record(doc, str(exc)))

    for doc in plan.to_update:
        record = state.get(doc.id)
        try:
            if record and record.backend_doc_id:
                backend.remove_document(record.backend_doc_id, workspace)
            backend_doc_id = backend.add_document(doc, workspace)
            state.upsert(_synced_record(doc, backend_doc_id))
            result.updated += 1
        except BackendError as exc:
            result.errors.append((doc.source_key, str(exc)))
            state.upsert(_error_record(doc, str(exc)))

    for record in plan.to_delete:
        try:
            if record.backend_doc_id:
                backend.remove_document(record.backend_doc_id, workspace)
            state.delete(record.doc_id)
            result.deleted += 1
        except BackendError as exc:
            result.errors.append((record.source_key, str(exc)))
            record.status = "error"
            record.error_message = str(exc)
            record.last_synced_at = utc_now_iso()
            state.upsert(record)

    return result


def run_sync(config: Config, backend: RagBackend, state: State) -> SyncResult:
    """Full sync pipeline: health check, workspace, scan, diff, apply."""
    if not backend.health_check():
        raise BackendError(
            "AnythingLLM is not reachable or the API key is invalid. "
            "Check the base URL and API key, then run 'research-rag doctor'."
        )
    workspace = backend.ensure_workspace(config.workspace)
    docs = scan_sources(config)
    plan = compute_plan(state, docs)
    return apply_plan(backend, state, plan, workspace)

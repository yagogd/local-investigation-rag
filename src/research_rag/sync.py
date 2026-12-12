"""Sync engine: scan -> diff -> apply against a backend."""

from __future__ import annotations

from research_rag.backends.base import BackendError, RagBackend
from research_rag.config import Config
from research_rag.models import Document, SyncPlan, SyncRecord, SyncResult
from research_rag.sources import SourceError
from research_rag.sources.code import scan_code
from research_rag.sources.notes import scan_notes
from research_rag.sources.papers import scan_papers
from research_rag.sources.zotero import scan_zotero
from research_rag.state import State, utc_now_iso


def scan_sources(config: Config) -> list[Document]:
    """Collect normalized documents from all enabled sources."""
    docs: list[Document] = []
    for path, scan in ((config.code_path, scan_code), (config.notes_path, scan_notes)):
        if path is None:
            continue
        try:
            docs.extend(
                scan(path, max_size=config.max_file_size, project=config.project_name)
            )
        except (OSError, ValueError) as exc:
            raise SourceError(f"Could not scan '{path}': {exc}") from exc
    if config.papers_path is not None:
        try:
            docs.extend(scan_papers(config.papers_path, project=config.project_name, parser=config.papers_parser))
        except (OSError, ValueError) as exc:
            raise SourceError(f"Could not scan '{config.papers_path}': {exc}") from exc
    if config.zotero_enabled:
        if not config.zotero_collection_key:
            raise SourceError("Zotero is enabled but no collection is configured.")
        docs.extend(
            scan_zotero(
                config.zotero_collection_key,
                project=config.project_name,
                **({"pdf_parser": config.papers_parser} if config.papers_parser != "auto" else {}),
                **({"data_dir": config.zotero_data_dir} if config.zotero_data_dir else {}),
            )
        )
    return docs


def compute_plan(state: State, docs: list[Document]) -> SyncPlan:
    """Diff the current scan against persisted state.

    - new document (or retry without a remote id) -> add
    - changed hash or retry with a remote id -> update
    - unchanged -> skip
    - tracked but no longer present -> delete
    """
    existing = state.get_all()
    plan = SyncPlan()
    seen: set[str] = set()

    for doc in docs:
        seen.add(doc.id)
        record = existing.get(doc.id)
        if record is None or (record.status == "error" and not record.backend_doc_id):
            plan.to_add.append(doc)
        elif record.status == "error" or record.content_hash != doc.content_hash:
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
        old_backend_id = record.backend_doc_id if record else None
        try:
            if old_backend_id:
                backend.remove_document(old_backend_id, workspace)
                old_backend_id = None
            backend_doc_id = backend.add_document(doc, workspace)
            state.upsert(_synced_record(doc, backend_doc_id))
            result.updated += 1
        except BackendError as exc:
            result.errors.append((doc.source_key, str(exc)))
            error = _error_record(doc, str(exc))
            error.backend_doc_id = old_backend_id
            state.upsert(error)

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
    docs = scan_sources(config)
    workspace = backend.ensure_workspace(config.workspace)
    plan = compute_plan(state, docs)
    return apply_plan(backend, state, plan, workspace)

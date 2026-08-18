"""AnythingLLM backend adapter.

Encapsulates the AnythingLLM Developer API so that HTTP details do not leak
into the rest of the application. The endpoints used here map to AnythingLLM's
``/api/v1/...`` routes and are kept in one place so they can be adjusted to a
specific installed version without touching the sync engine.

Note on updates: AnythingLLM has no in-place update primitive. A modification
is therefore ``remove_document`` followed by ``add_document``.
"""

from __future__ import annotations

import httpx

from research_rag.backends.base import BackendError
from research_rag.models import Document

_AUTH_HEADER = "Authorization"


def _metadata_for(document: Document) -> dict[str, str]:
    """Map our document onto the (small) native metadata AnythingLLM accepts.

    AnythingLLM only supports a fixed set of keys; richer provenance is already
    embedded in ``document.content`` via the citation header.
    """
    meta: dict[str, str] = {
        "title": document.title,
        "docSource": f"{document.source_type.value}:{document.source_key}",
    }
    description = document.metadata.get("description")
    if description:
        meta["description"] = str(description)

    authors = document.metadata.get("authors")
    if authors:
        if isinstance(authors, (list, tuple)):
            authors = ", ".join(str(a) for a in authors)
        meta["docAuthor"] = str(authors)

    return meta


class AnythingLLMBackend:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={_AUTH_HEADER: f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "AnythingLLMBackend":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def health_check(self) -> bool:
        """Return True when the instance is reachable and the key is valid."""
        try:
            response = self._client.get("/api/v1/system")
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    def ensure_workspace(self, name: str) -> str:
        """Return the slug of ``name``, creating the workspace if necessary."""
        slug = self._find_workspace_slug(name)
        if slug:
            return slug
        try:
            response = self._client.post("/api/v1/workspace/new", json={"name": name})
        except httpx.HTTPError as exc:
            raise BackendError(f"Could not reach AnythingLLM: {exc}") from exc
        if response.status_code >= 400:
            raise BackendError(
                f"Failed to create workspace '{name}': "
                f"HTTP {response.status_code} {response.text}"
            )
        slug = (response.json().get("workspace") or {}).get("slug")
        if slug:
            return slug
        # Some versions may not return the slug on create; resolve it instead.
        slug = self._find_workspace_slug(name)
        if not slug:
            raise BackendError(f"Workspace '{name}' was not found after creation.")
        return slug

    def _find_workspace_slug(self, name: str) -> str | None:
        try:
            response = self._client.get("/api/v1/workspaces")
        except httpx.HTTPError as exc:
            raise BackendError(f"Could not reach AnythingLLM: {exc}") from exc
        if response.status_code >= 400:
            raise BackendError(
                f"Failed to list workspaces: HTTP {response.status_code}"
            )
        workspaces = response.json().get("workspaces", [])
        for workspace in workspaces:
            if workspace.get("name") == name or workspace.get("slug") == name:
                return workspace.get("slug")
        return None

    def add_document(self, document: Document, workspace: str) -> str:
        """Upload ``document`` as raw text and embed it into ``workspace``.

        Returns the backend document id (AnythingLLM's ``location``).
        """
        payload = {
            "textContent": document.content,
            "addToWorkspaces": workspace,
            "metadata": _metadata_for(document),
        }
        try:
            response = self._client.post("/api/v1/document/raw-text", json=payload)
        except httpx.HTTPError as exc:
            raise BackendError(f"Could not reach AnythingLLM: {exc}") from exc
        if response.status_code >= 400:
            raise BackendError(
                f"Failed to add document '{document.source_key}': "
                f"HTTP {response.status_code} {response.text}"
            )
        documents = response.json().get("documents", [])
        if not documents:
            raise BackendError(
                f"AnythingLLM did not return a document id for '{document.source_key}'."
            )
        location = documents[0].get("location")
        if not location:
            raise BackendError(
                f"AnythingLLM returned no 'location' for '{document.source_key}'."
            )
        return location

    def remove_document(self, backend_doc_id: str, workspace: str) -> None:
        """Unembed a document from ``workspace`` and purge it from storage.

        Unembedding is best-effort (a document may already be detached), while
        purging from storage is authoritative: if that fails we surface an
        error so the sync engine does not record a false success.
        """
        try:
            response = self._client.post(
                f"/api/v1/workspace/{workspace}/update-embeddings",
                json={"deletes": [backend_doc_id]},
            )
            if response.status_code >= 400:
                # Not fatal: the document may already be unembedded.
                pass
        except httpx.HTTPError:
            pass

        try:
            response = self._client.request(
                "DELETE",
                "/api/v1/system/remove-documents",
                json={"names": [backend_doc_id]},
            )
        except httpx.HTTPError as exc:
            raise BackendError(f"Could not reach AnythingLLM: {exc}") from exc
        if response.status_code >= 400:
            raise BackendError(
                f"Failed to remove document '{backend_doc_id}': "
                f"HTTP {response.status_code} {response.text}"
            )

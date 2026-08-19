"""Zotero source via the Local API (``http://localhost:23119/api/``).

V1 keeps Zotero simple: for each item in the selected collection we index, in
priority order, the full text, then the abstract, then bare metadata. No PDF
binary upload yet.

Requirements: Zotero Desktop must be running with the Local API enabled
(Settings → Advanced → "Allow other applications on this computer to
communicate with Zotero").
"""

from __future__ import annotations

import re

import httpx

from research_rag.models import Document, SourceType
from research_rag.normalize import build_document
from research_rag.sources import SourceError

LOCAL_API_BASE = "http://localhost:23119/api"

# Item types we skip: attachments and notes are not bibliographic sources.
_SKIP_ITEM_TYPES = {"attachment", "note"}

_YEAR_RE = re.compile(r"(\d{4})")


class ZoteroError(SourceError):
    """Raised when the Zotero Local API is unavailable or misconfigured."""


def _creator_names(data: dict) -> list[str]:
    names: list[str] = []
    for creator in data.get("creators", []) or []:
        first = (creator.get("firstName") or "").strip()
        last = (creator.get("lastName") or "").strip()
        full = (creator.get("name") or "").strip()
        if full:
            names.append(full)
        elif first or last:
            names.append(f"{first} {last}".strip())
    return names


def _year(data: dict) -> str | None:
    for field in ("date", "year"):
        value = data.get(field)
        if value:
            match = _YEAR_RE.search(str(value))
            if match:
                return match.group(1)
    return None


class ZoteroClient:
    """Thin client over the Zotero Local API (read-only in V1)."""

    def __init__(
        self,
        base_url: str = LOCAL_API_BASE,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, transport=transport
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ZoteroClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def is_available(self) -> bool:
        try:
            response = self._client.get("/")
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    def list_collections(self) -> list[dict[str, str]]:
        """Return ``[{"key", "name"}, ...]`` for the local user's collections."""
        response = self._request("GET", "/users/0/collections")
        collections = response.json()
        result: list[dict[str, str]] = []
        for collection in collections:
            key = collection.get("key")
            name = (collection.get("data") or {}).get("name") or key
            if key:
                result.append({"key": key, "name": name})
        return result

    def scan(self, collection_key: str, project: str) -> list[Document]:
        """Return one Document per bibliographic item in ``collection_key``."""
        response = self._request(
            "GET", f"/users/0/collections/{collection_key}/items/top"
        )
        items = response.json()
        docs: list[Document] = []
        for item in items:
            data = item.get("data") or {}
            item_type = data.get("itemType")
            if item_type in _SKIP_ITEM_TYPES:
                continue
            key = item.get("key")
            if not key:
                continue
            title = data.get("title") or key
            abstract = data.get("abstractNote") or ""
            fulltext = self._get_fulltext(key)
            body = fulltext or abstract or ""
            metadata = {
                "item_type": item_type,
                "authors": _creator_names(data),
                "year": _year(data),
                "doi": data.get("DOI") or "",
                "publication": data.get("publicationTitle")
                or data.get("proceedingsTitle")
                or "",
                "collection": collection_key,
            }
            docs.append(
                build_document(
                    source_type=SourceType.ZOTERO,
                    source_key=key,
                    title=title,
                    body=body,
                    metadata=metadata,
                    project=project,
                )
            )
        return docs

    def _get_fulltext(self, item_key: str) -> str | None:
        try:
            children = self._request("GET", f"/users/0/items/{item_key}/children").json()
        except (ZoteroError, httpx.HTTPError):
            return None
        for child in children:
            if (child.get("data") or {}).get("itemType") != "attachment":
                continue
            child_key = child.get("key")
            if not child_key:
                continue
            try:
                response = self._request(
                    "GET", f"/users/0/items/{child_key}/fulltext"
                )
                content = response.json().get("content")
                if content:
                    return content
            except (ZoteroError, httpx.HTTPError):
                continue
        return None

    def _request(self, method: str, path: str) -> httpx.Response:
        try:
            response = self._client.request(method, path)
        except httpx.HTTPError as exc:
            raise ZoteroError(f"Could not reach Zotero Local API: {exc}") from exc
        if response.status_code == 403:
            raise ZoteroError(
                "Zotero Local API is disabled. Enable 'Allow other applications "
                "on this computer to communicate with Zotero' in Settings > Advanced."
            )
        if response.status_code >= 400:
            raise ZoteroError(
                f"Zotero Local API returned HTTP {response.status_code} for {path}."
            )
        return response


def scan_zotero(
    collection_key: str,
    *,
    project: str,
    base_url: str = LOCAL_API_BASE,
    transport: httpx.BaseTransport | None = None,
) -> list[Document]:
    """Scan a Zotero collection and return normalized Documents."""
    with ZoteroClient(base_url=base_url, transport=transport) as client:
        if not client.is_available():
            raise ZoteroError(
                "Zotero is not running or the Local API is unavailable. "
                "Open Zotero and enable the Local API, then retry."
            )
        return client.scan(collection_key, project)

"""Zotero source via the Local API (``http://127.0.0.1:23119/api/``).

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

LOCAL_API_BASE = "http://127.0.0.1:23119/api"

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
        collections = self._get_items("/users/0/collections")
        result: list[dict[str, str]] = []
        for collection in collections:
            key = collection.get("key")
            name = (collection.get("data") or {}).get("name") or key
            if key:
                result.append({"key": key, "name": name})
        return result

    def scan(self, collection_key: str, project: str) -> list[Document]:
        """Return one Document per bibliographic item in ``collection_key``."""
        items = self._get_items(f"/users/0/collections/{collection_key}/items/top")
        docs: list[Document] = []
        for item in items:
            data = item.get("data") or {}
            item_type = data.get("itemType")
            if item_type in _SKIP_ITEM_TYPES:
                continue
            key = item.get("key")
            if not key:
                raise ZoteroError("Zotero returned an item without a key.")
            title = data.get("title") or key
            abstract = data.get("abstractNote") or ""
            fulltext = self._get_fulltext(key)
            body = fulltext or abstract or ""
            metadata = {
                "coverage": "full_text" if fulltext else "abstract" if abstract else "metadata_only",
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
        children = self._get_items(f"/users/0/items/{item_key}/children")
        for child in children:
            if (child.get("data") or {}).get("itemType") != "attachment":
                continue
            child_key = child.get("key")
            if not child_key:
                continue
            path = f"/users/0/items/{child_key}/fulltext"
            response = self._request("GET", path, allow_missing=True)
            if response.status_code == 404:
                continue
            data = self._read_json(response, path)
            if not isinstance(data, dict):
                raise ZoteroError(f"Zotero returned invalid full text for {child_key}.")
            content = data.get("content")
            if isinstance(content, str) and content.strip():
                return content
        return None

    def _get_items(self, path: str) -> list[dict]:
        items = []
        version = None
        total = None
        while True:
            response = self._request("GET", path, params={"start": len(items), "limit": 100})
            data = self._read_json(response, path)
            if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
                raise ZoteroError(f"Zotero returned an invalid item list for {path}.")
            page_version = response.headers.get("Last-Modified-Version")
            page_total = response.headers.get("Total-Results")
            if items and (page_version != version or page_total != total):
                raise ZoteroError(f"Zotero changed while reading {path}. Retry the scan.")
            version, total = page_version, page_total
            items.extend(data)
            if total is None:
                return items
            if not total.isdecimal() or len(items) > int(total):
                raise ZoteroError(f"Zotero returned an invalid item count for {path}.")
            if len(items) == int(total):
                return items
            if not data:
                raise ZoteroError(f"Zotero returned an incomplete item list for {path}.")

    @staticmethod
    def _read_json(response: httpx.Response, path: str):
        try:
            return response.json()
        except ValueError as exc:
            raise ZoteroError(f"Zotero returned invalid JSON for {path}.") from exc

    def _request(
        self, method: str, path: str, *, allow_missing: bool = False,
        params: dict | None = None,
    ) -> httpx.Response:
        try:
            response = self._client.request(method, path, params=params)
        except httpx.HTTPError as exc:
            raise ZoteroError(f"Could not reach Zotero Local API: {exc}") from exc
        if response.status_code == 403:
            raise ZoteroError(
                "Zotero Local API is disabled. Enable 'Allow other applications "
                "on this computer to communicate with Zotero' in Settings > Advanced."
            )
        if response.status_code >= 400 and not (allow_missing and response.status_code == 404):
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

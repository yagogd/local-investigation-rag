"""Zotero source via the Local API (``http://127.0.0.1:23119/api/``).

For each item in the selected collection we index, in priority order: the
text of its local PDF attachment read page by page (so passages get pages and
sections), Zotero's full-text index, the abstract, then bare metadata.

Requirements: Zotero Desktop must be running with the Local API enabled
(Settings → Advanced → "Allow other applications on this computer to
communicate with Zotero").
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import httpx

from research_rag.models import Document, SourceType
from research_rag.normalize import build_document
from research_rag.sources import SourceError
from research_rag.sources.papers import PdfContent, PdfError, read_pdf

logger = logging.getLogger(__name__)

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
        data_dir: Path | None = None,
        read_pdfs: bool = True,
        pdf_parser: str = "auto",
    ):
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, transport=transport
        )
        self.data_dir = Path(data_dir) if data_dir else Path.home() / "Zotero"
        self.read_pdfs = read_pdfs
        self.pdf_parser = pdf_parser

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
            children = self._get_items(f"/users/0/items/{key}/children")
            pdf_result = self._get_local_pdf(children) if self.read_pdfs else None
            pdf, pdf_path = pdf_result if pdf_result else (None, None)
            fulltext = pdf.text if pdf else self._get_fulltext(children)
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
            if pdf:
                metadata["pages"] = len(pdf.pages)
                metadata["attachment_path"] = str(pdf_path.resolve())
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

    def attachment_path(self, attachment: dict) -> Path | None:
        """Resolve the local file of an attachment item, if Zotero exposes one.

        Uses ``links.enclosure.href`` when it is a ``file:`` URL, else
        ``data.path``: ``storage:<name>`` lives in
        ``<data_dir>/storage/<attachment key>/<name>`` and absolute paths are
        linked files. Paths relative to a linked-attachment base directory
        (``attachments:``) cannot be resolved and return ``None``.
        """
        enclosure = ((attachment.get("links") or {}).get("enclosure") or {}).get("href")
        if isinstance(enclosure, str) and enclosure.startswith("file:"):
            parsed = urlparse(enclosure)
            location = f"//{parsed.netloc}{parsed.path}" if parsed.netloc else parsed.path
            return Path(url2pathname(location))
        stored = (attachment.get("data") or {}).get("path")
        key = attachment.get("key")
        if not isinstance(stored, str) or not stored:
            return None
        if stored.startswith("storage:"):
            name = stored.removeprefix("storage:")
            return self.data_dir / "storage" / key / name if key and name else None
        if stored.startswith("attachments:"):
            return None
        path = Path(stored)
        return path if path.is_absolute() else None

    def _get_local_pdf(self, children: list[dict]) -> tuple[PdfContent, Path] | None:
        """Return the text and path of the first readable local PDF attachment."""
        for child in children:
            data = child.get("data") or {}
            if data.get("itemType") != "attachment" or data.get("contentType") != "application/pdf":
                continue
            path = self.attachment_path(child)
            try:
                if path is None or not path.is_file():
                    continue
                content = read_pdf(path, parser=self.pdf_parser)
            except (OSError, PdfError) as exc:
                logger.warning("Falling back to Zotero full text: %s", exc)
                continue
            if content.has_text:
                return content, path
        return None

    def _get_fulltext(self, children: list[dict]) -> str | None:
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
    data_dir: Path | None = None,
    pdf_parser: str = "auto",
) -> list[Document]:
    """Scan a Zotero collection and return normalized Documents."""
    with ZoteroClient(base_url=base_url, transport=transport, data_dir=data_dir, pdf_parser=pdf_parser) as client:
        if not client.is_available():
            raise ZoteroError(
                "Zotero is not running or the Local API is unavailable. "
                "Open Zotero and enable the Local API, then retry."
            )
        return client.scan(collection_key, project)

"""Normalize source artifacts into backend-agnostic :class:`Document` objects."""

from __future__ import annotations

from typing import Any

from research_rag.hashing import sha256, stable_id
from research_rag.models import Document, SourceType

_HEADER_SEPARATOR = "---"


def render_header(
    source_type: SourceType,
    source_key: str,
    title: str,
    metadata: dict[str, Any],
    project: str,
) -> str:
    """Render a human-readable citation header that gets embedded in content.

    AnythingLLM cannot store arbitrary metadata, so provenance is written as
    plain text at the top of the document. This is what the LLM will actually
    cite when answering.
    """
    lines = [
        f"[source_type: {source_type.value}]",
        f"[path: {source_key}]",
    ]
    if title and title != source_key:
        lines.append(f"[title: {title}]")

    tags = metadata.get("tags")
    if tags:
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        lines.append(f"[tags: {', '.join(tags)}]")

    for label in ("authors", "year", "doi", "collection", "coverage"):
        value = metadata.get(label)
        if value:
            lines.append(f"[{label}: {value}]")

    lines.append(f"[project: {project}]")
    lines.append(_HEADER_SEPARATOR)
    return "\n".join(lines) + "\n\n"


def build_document(
    *,
    source_type: SourceType,
    source_key: str,
    title: str,
    body: str,
    metadata: dict[str, Any] | None = None,
    project: str = "research",
) -> Document:
    """Create a normalized :class:`Document` from a source body and metadata.

    The stable ``id`` is derived only from ``source_type`` + ``source_key`` so
    that the same logical source keeps its identity across runs, while the
    content hash captures whether its bytes changed.
    """
    metadata = metadata or {}
    header = render_header(source_type, source_key, title, metadata, project)
    content = header + body
    return Document(
        id=stable_id(source_type.value, source_key),
        source_type=source_type,
        source_key=source_key,
        title=title,
        content=content,
        content_hash=sha256(content),
        metadata=metadata,
    )

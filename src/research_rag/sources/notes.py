"""Notes source: read Markdown/TXT files (e.g. an Obsidian vault folder)."""

from __future__ import annotations

import re
from pathlib import Path

import frontmatter

from research_rag.models import Document, SourceType
from research_rag.normalize import build_document
from research_rag.util.fs import iter_files
from research_rag.util.gitignore import make_ignorer

NOTE_EXTENSIONS = {".md", ".txt"}

_HEADING_RE = re.compile(r"^(#{1,2})\s+(.+)$", re.MULTILINE)


def _extract_headings(text: str, limit: int = 20) -> list[str]:
    return [m.group(2).strip() for m in _HEADING_RE.finditer(text)][:limit]


def _coerce_tags(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(t).strip() for t in value if str(t).strip()]
    if isinstance(value, str):
        return [t.strip() for t in value.split(",") if t.strip()]
    return [str(value)]


def read_note(path: Path) -> tuple[str, dict]:
    """Return ``(body, metadata)`` for a note file."""
    if path.suffix.lower() == ".md":
        try:
            post = frontmatter.load(str(path))
        except Exception:
            body = path.read_text(encoding="utf-8", errors="replace")
            return body, {}
        return post.content, dict(post.metadata)
    body = path.read_text(encoding="utf-8", errors="replace")
    return body, {}


def _title_for(path: Path, body: str, metadata: dict) -> str:
    fm_title = metadata.get("title")
    if fm_title:
        return str(fm_title).strip()
    match = _HEADING_RE.search(body)
    if match:
        return match.group(2).strip()
    return path.stem


def scan_notes(root: Path, *, max_size: int, project: str) -> list[Document]:
    """Scan ``root`` and return one Document per supported note file."""
    ignore = make_ignorer(root)
    docs: list[Document] = []
    for path in iter_files(root, ignore, max_size):
        if path.suffix.lower() not in NOTE_EXTENSIONS:
            continue
        try:
            body, metadata = read_note(path)
        except OSError:
            continue
        if not body.strip():
            continue
        rel = path.relative_to(root).as_posix()
        title = _title_for(path, body, metadata)
        tags = _coerce_tags(metadata.get("tags"))
        doc_meta = {
            "title": title,
            "tags": tags,
            "extension": path.suffix.lower(),
            "headings": _extract_headings(body),
        }
        docs.append(
            build_document(
                source_type=SourceType.NOTES,
                source_key=rel,
                title=title,
                body=body,
                metadata=doc_meta,
                project=project,
            )
        )
    return docs

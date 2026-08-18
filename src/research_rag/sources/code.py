"""Code source: scan a repository folder into :class:`Document` objects."""

from __future__ import annotations

import json
from pathlib import Path

from research_rag.models import Document, SourceType
from research_rag.normalize import build_document
from research_rag.util.fs import iter_files
from research_rag.util.gitignore import make_ignorer

CODE_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".rs",
    ".go",
    ".ipynb",
    ".md",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
}


def read_code_file(path: Path) -> str:
    """Read a code file as text, special-casing Jupyter notebooks."""
    if path.suffix.lower() == ".ipynb":
        return _read_notebook(path)
    return path.read_text(encoding="utf-8", errors="replace")


def _read_notebook(path: Path) -> str:
    """Flatten a notebook into code fences and markdown text."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    data = json.loads(raw)
    parts: list[str] = []
    for cell in data.get("cells", []):
        source = cell.get("source", [])
        if isinstance(source, list):
            source = "".join(source)
        cell_type = cell.get("cell_type")
        if cell_type == "code":
            parts.append("```python\n" + source.rstrip() + "\n```")
        elif cell_type == "markdown":
            parts.append(source.rstrip())
    return "\n\n".join(parts)


def scan_code(root: Path, *, max_size: int, project: str) -> list[Document]:
    """Scan ``root`` and return one Document per supported, non-ignored file."""
    ignore = make_ignorer(root)
    docs: list[Document] = []
    for path in iter_files(root, ignore, max_size):
        suffix = path.suffix.lower()
        if suffix not in CODE_EXTENSIONS:
            continue
        try:
            body = read_code_file(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if not body.strip():
            continue
        rel = path.relative_to(root).as_posix()
        docs.append(
            build_document(
                source_type=SourceType.CODE,
                source_key=rel,
                title=rel,
                body=body,
                metadata={"extension": suffix},
                project=project,
            )
        )
    return docs

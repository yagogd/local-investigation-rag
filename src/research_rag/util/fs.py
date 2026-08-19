"""Filesystem helpers: binary detection, size limits, directory walking."""

from __future__ import annotations

from pathlib import Path

# Directories never traversed, regardless of .gitignore.
EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".research-rag",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    ".tox",
    "target",
}

_BINARY_SNIFF_BYTES = 8192


def is_binary(path: Path) -> bool:
    """Return True if the file looks binary (contains NUL bytes)."""
    try:
        with path.open("rb") as fh:
            chunk = fh.read(_BINARY_SNIFF_BYTES)
    except OSError:
        return False
    return b"\x00" in chunk


def within_size_limit(path: Path, max_size: int) -> bool:
    """Return True if the file size does not exceed ``max_size`` bytes."""
    try:
        return path.stat().st_size <= max_size
    except OSError:
        return False


def iter_files(
    root: Path,
    ignore,
    max_size: int,
) -> list[Path]:
    """Recursively list regular files under ``root``.

    ``ignore`` is a callable that takes a path relative to ``root`` (in
    POSIX form) and returns True when it should be skipped.
    """
    results: list[Path] = []
    for path in sorted(root.rglob("*")):
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        if ignore(rel):
            continue
        if is_binary(path):
            continue
        if not within_size_limit(path, max_size):
            continue
        results.append(path)
    return results

"""Filesystem helpers: binary detection, size limits, directory walking."""

from __future__ import annotations

import os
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
    with path.open("rb") as fh:
        chunk = fh.read(_BINARY_SNIFF_BYTES)
    return b"\x00" in chunk


def within_size_limit(path: Path, max_size: int) -> bool:
    """Return True if the file size does not exceed ``max_size`` bytes."""
    return path.stat().st_size <= max_size


def iter_files(
    root: Path,
    ignore,
    max_size: int,
    extensions: set[str],
) -> list[Path]:
    """Recursively list regular files under ``root``.

    ``ignore`` is a callable that takes a path relative to ``root`` (in
    POSIX form) and returns True when it should be skipped.
    """
    def raise_walk_error(error: OSError) -> None:
        raise error

    results: list[Path] = []
    for folder, directories, filenames in os.walk(root, onerror=raise_walk_error):
        directories[:] = [name for name in directories if name not in EXCLUDED_DIRS]
        for name in filenames:
            path = Path(folder) / name
            if path.suffix.lower() not in extensions or ignore(path.relative_to(root).as_posix()):
                continue
            if within_size_limit(path, max_size) and not is_binary(path):
                results.append(path)
    return sorted(results)

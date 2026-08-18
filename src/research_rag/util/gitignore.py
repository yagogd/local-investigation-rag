"""Respect ``.gitignore`` via ``pathspec``, plus hard-coded exclusions."""

from __future__ import annotations

from pathlib import Path

from pathspec import PathSpec

from research_rag.util.fs import EXCLUDED_DIRS

_COMMENT_CHARS = ("#",)


def load_ignore_spec(root: Path) -> PathSpec:
    """Build a :class:`PathSpec` from the root's ``.gitignore``, if present."""
    gitignore = root / ".gitignore"
    lines: list[str] = []
    if gitignore.is_file():
        try:
            lines = gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
    return PathSpec.from_lines("gitignore", lines)


def make_ignorer(root: Path):
    """Return a predicate ``(rel_posix_path) -> bool``.

    The predicate always excludes the hard-coded directory set (``.git``,
    ``node_modules``, etc.) and additionally applies any ``.gitignore`` rules.
    """
    spec = load_ignore_spec(root)

    def ignore(rel: str) -> bool:
        first = rel.split("/", 1)[0]
        if first in EXCLUDED_DIRS:
            return True
        return spec.match_file(rel)

    return ignore

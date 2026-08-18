"""Deterministic hashing and stable identifier helpers."""

from __future__ import annotations

import hashlib


def sha256(text: str) -> str:
    """Return the hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_id(*parts: str) -> str:
    """Return a short, stable identifier derived from ordered string parts.

    The result is deterministic across runs and machines, which is what the
    sync diff relies on.
    """
    return hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]

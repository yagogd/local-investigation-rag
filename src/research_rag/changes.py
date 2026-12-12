"""Change detection between index snapshots and the per-project sync log.

Every local sync compares the previous published snapshot with the new one,
reference by reference, using the content hashes of their passages. The
result (added / updated / removed references) is appended to
``.research-rag/sync-log.jsonl`` so later commands (``digest``) know what is
new without rescanning anything.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SYNC_LOG_FILENAME = "sync-log.jsonl"
# Share of passages that must change for an update to count as substantial.
SUBSTANTIAL_CHANGE = 0.2


def snapshot_hashes(rows: list[dict]) -> dict[str, dict]:
    """Group passage rows into ``{reference: {"title", "hashes"}}`` (row order kept)."""
    snapshot: dict[str, dict] = {}
    for row in rows:
        entry = snapshot.setdefault(row["reference"], {"title": row.get("title") or "", "hashes": []})
        entry["hashes"].append(row["hash"])
    return snapshot


def changed_ratio(before: list[str], after: list[str]) -> float:
    """Share of passages that differ between two versions of one reference (0..1)."""
    old, new = Counter(before), Counter(after)
    largest = max(sum(old.values()), sum(new.values()))
    if not largest:
        return 0.0
    return round(1 - sum((old & new).values()) / largest, 4)


def _source_type(reference: str) -> str:
    return reference.split(":", 1)[0]


def diff_snapshots(previous: dict[str, dict], current: dict[str, dict]) -> dict:
    """Describe which references were added, updated or removed between snapshots."""
    added, updated, removed = [], [], []
    for reference, entry in current.items():
        before = previous.get(reference)
        if before is None:
            added.append({
                "reference": reference, "source_type": _source_type(reference),
                "title": entry["title"], "passages": len(entry["hashes"]),
            })
        elif before["hashes"] != entry["hashes"]:
            ratio = changed_ratio(before["hashes"], entry["hashes"])
            updated.append({
                "reference": reference, "source_type": _source_type(reference),
                "title": entry["title"], "passages_before": len(before["hashes"]),
                "passages_after": len(entry["hashes"]), "changed_ratio": ratio,
                "substantial": ratio >= SUBSTANTIAL_CHANGE,
            })
    for reference, entry in previous.items():
        if reference not in current:
            removed.append({
                "reference": reference, "source_type": _source_type(reference),
                "title": entry["title"], "passages": len(entry["hashes"]),
            })
    summary = {
        name: dict(Counter(item["source_type"] for item in items))
        for name, items in (("added", added), ("updated", updated), ("removed", removed))
    }
    return {"added": added, "updated": updated, "removed": removed, "summary": summary}


def has_changes(changes: dict | None) -> bool:
    return bool(changes) and any(changes.get(name) for name in ("added", "updated", "removed"))


def append_sync_log(path: Path, changes: dict, *, timestamp: str | None = None) -> dict:
    """Append one sync entry (only when something changed) and return it."""
    entry = {"timestamp": timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds"), **changes}
    if has_changes(changes):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_sync_log(path: Path) -> list[dict]:
    """Return logged sync entries, oldest first; unreadable lines are skipped."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    entries = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and isinstance(entry.get("timestamp"), str):
            entries.append(entry)
    return entries


def format_changes(changes: dict) -> str:
    """One-line human summary, e.g. ``+2 papers, ~1 notes, -1 code``."""
    parts = []
    for name, sign in (("added", "+"), ("updated", "~"), ("removed", "-")):
        for source_type, count in sorted(changes.get("summary", {}).get(name, {}).items()):
            parts.append(f"{sign}{count} {source_type}")
    return ", ".join(parts) or "sin cambios"

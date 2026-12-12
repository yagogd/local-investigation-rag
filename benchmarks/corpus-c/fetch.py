"""Download the corpus-C papers listed in manifest.json and verify checksums.

Usage (from the repository root or any checkout that has the manifest):

    python benchmarks/corpus-c/fetch.py                     # download + verify
    python benchmarks/corpus-c/fetch.py --dest some/dir     # custom target folder
    python benchmarks/corpus-c/fetch.py --verify-only       # only check files

The default destination is ``.research-rag/corpus-c/papers/`` relative to the
current working directory (that folder is gitignored). PDFs are never
committed. Downloads are sequential with a pause between requests and use a
generic User-Agent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
DEFAULT_DEST = Path(".research-rag") / "corpus-c" / "papers"
USER_AGENT = "Mozilla/5.0 (compatible; research-corpus-fetcher/1.0)"
PAUSE_SECONDS = 2.0


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def fetch(dest: Path, verify_only: bool = False) -> int:
    manifest = load_manifest()
    dest.mkdir(parents=True, exist_ok=True)
    failures = 0
    for index, paper in enumerate(manifest["papers"]):
        path = dest / paper["file"]
        expected = paper.get("sha256")
        if path.exists() and expected and sha256_file(path) == expected:
            print(f"ok       {paper['file']}")
            continue
        if verify_only:
            print(f"MISSING  {paper['file']}" if not path.exists() else f"BADHASH  {paper['file']}")
            failures += 1
            continue
        if index:
            time.sleep(PAUSE_SECONDS)
        print(f"download {paper['pdf_url']}")
        data = _get(paper["pdf_url"])
        if not data.startswith(b"%PDF"):
            print(f"ERROR    {paper['file']}: response is not a PDF")
            failures += 1
            continue
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        actual = hashlib.sha256(data).hexdigest()
        if expected and actual != expected:
            print(f"BADHASH  {paper['file']}: expected {expected}, got {actual}")
            tmp.unlink()
            failures += 1
            continue
        tmp.replace(path)
        print(f"ok       {paper['file']} ({len(data)} bytes)")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    failures = fetch(args.dest, verify_only=args.verify_only)
    print(f"{failures} problem(s)" if failures else "all papers present and verified")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

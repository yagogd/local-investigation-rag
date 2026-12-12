"""Download the corpus-B papers listed in manifest.json and verify checksums.

Usage (from the repository root or any checkout that has the manifest):

    python benchmarks/corpus-b/fetch.py                     # download + verify
    python benchmarks/corpus-b/fetch.py --dest some/dir     # custom target folder
    python benchmarks/corpus-b/fetch.py --verify-only       # only check files
    python benchmarks/corpus-b/fetch.py --refresh-manifest  # maintainer only

The default destination is ``.research-rag/corpus-b/papers/`` relative to the
current working directory (that folder is gitignored). PDFs are never
committed. Downloads are sequential with a pause between requests and use a
generic User-Agent.

``--refresh-manifest`` re-reads each arXiv abstract page for metadata and
rewrites the sha256 fields from the downloaded files. Only use it when
building the corpus for the first time: changing checksums afterwards breaks
the frozen gold quotes contract.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
DEFAULT_DEST = Path(".research-rag") / "corpus-b" / "papers"
USER_AGENT = "Mozilla/5.0 (compatible; research-corpus-fetcher/1.0)"
PAUSE_SECONDS = 3.0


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


def _abs_metadata(arxiv_id: str) -> dict:
    page = _get(f"https://arxiv.org/abs/{arxiv_id}").decode("utf-8", errors="replace")

    def meta(name: str) -> list[str]:
        pattern = rf'<meta name="{name}" content="([^"]+)"'
        return [html.unescape(value) for value in re.findall(pattern, page)]

    titles, dates = meta("citation_title"), meta("citation_date")
    if not titles:
        raise RuntimeError(f"arXiv abstract page for {arxiv_id} has no title metadata")
    return {
        "title": titles[0],
        "authors": meta("citation_author"),
        "year": int(dates[0][:4]) if dates else None,
    }


def refresh_manifest(dest: Path) -> None:
    manifest = load_manifest()
    for paper in manifest["papers"]:
        info = _abs_metadata(paper["arxiv_id"])
        paper.update(info)
        path = dest / paper["file"]
        if path.exists():
            paper["sha256"] = sha256_file(path)
            paper["bytes"] = path.stat().st_size
        print(f"refreshed {paper['arxiv_id']}: {paper['title']}")
        time.sleep(PAUSE_SECONDS)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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
            print("         arXiv may have regenerated the PDF; gold quotes must be re-validated.")
            tmp.replace(path)
            failures += 1
            continue
        tmp.replace(path)
        print(f"ok       {paper['file']} ({len(data)} bytes)")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--refresh-manifest", action="store_true")
    args = parser.parse_args(argv)
    if args.refresh_manifest:
        fetch(args.dest)
        refresh_manifest(args.dest)
        return 0
    failures = fetch(args.dest, verify_only=args.verify_only)
    print(f"{failures} problem(s)" if failures else "all papers present and verified")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

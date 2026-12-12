"""Validate the frozen corpus-C question set against its sources.

Pure parsing: no models and no network. PDFs are read with the product's own
parser (``research_rag.sources.papers.read_pdf``, ``pypdf``, as pinned in
``config.toml``) and text is compared under the evaluator's normalization.

Checks:

1. The repository evaluator accepts ``questions.json``.
2. Extra fields are well formed (ids, categories, languages, gold quotes).
3. Every reference resolves; every manifest PDF is present with its pinned sha256.
4. Every gold quote and evidence phrase occurs in its source, and every
   expected reference has a gold quote.
5. ``absent_terms`` of unanswerable cases occur in no source (whole words).

Usage, from the repository root:

    python benchmarks/corpus-c/validate.py [--papers DIR] [--skip-pdfs]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

from research_rag.evaluation import _normalize, evaluate_answers, evaluate_retrieval  # noqa: E402
from research_rag.sources.papers import read_pdf  # noqa: E402
from research_rag.text import quote_in  # noqa: E402

QUESTIONS = HERE / "questions.json"
MANIFEST = HERE / "manifest.json"
ROOTS = {"notes": HERE / "project" / "notes", "code": HERE / "project" / "code"}
DEFAULT_PAPERS = Path(".research-rag") / "corpus-c" / "papers"
CATEGORIES = {
    "paper_concept", "paper_numeric", "method_detail", "notes", "code",
    "cross_source", "comparison", "near_miss", "unanswerable",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(reference: str, papers_dir: Path) -> Path:
    kind, _, rel = reference.partition(":")
    roots = {**ROOTS, "papers": papers_dir}
    if kind not in roots or not rel:
        raise ValueError(f"unknown reference format: {reference}")
    return roots[kind] / rel


@lru_cache(maxsize=None)
def source_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return read_pdf(path, parser="pypdf").text
    return path.read_text(encoding="utf-8")


def check_evaluator_schema(cases: list[dict]) -> list[str]:
    errors = []
    try:
        evaluate_retrieval(lambda query: [], cases, limit=3)
        evaluate_answers(lambda query: {"status": "no_evidence", "answer": ""}, cases)
    except ValueError as exc:
        errors.append(f"the repository evaluator rejects the file: {exc}")
    return errors


def check_fields(cases: list[dict]) -> list[str]:
    errors, seen = [], set()
    for case in cases:
        cid = case.get("id")
        if not cid or cid in seen:
            errors.append(f"missing or duplicate id: {cid!r}")
        seen.add(cid)
        if case.get("category") not in CATEGORIES:
            errors.append(f"{cid}: unknown category {case.get('category')!r}")
        if case.get("language") not in {"en", "es"}:
            errors.append(f"{cid}: language must be 'en' or 'es'")
        expected = case["expected_references"]
        gold = case.get("gold_quote", {})
        if set(expected) & set(case.get("forbidden_references", [])):
            errors.append(f"{cid}: a reference is both expected and forbidden")
        if expected:
            if case.get("category") == "unanswerable":
                errors.append(f"{cid}: unanswerable case has expected references")
            if set(gold) != set(expected):
                errors.append(f"{cid}: needs exactly one gold quote per expected reference")
            if set(case.get("expected_evidence_phrases", {})) - set(expected):
                errors.append(f"{cid}: evidence phrase for an unexpected reference")
        else:
            if case.get("category") != "unanswerable":
                errors.append(f"{cid}: empty expected_references outside 'unanswerable'")
            if gold or case.get("expected_phrases"):
                errors.append(f"{cid}: unanswerable case must not carry gold quotes or phrases")
            if not case.get("absent_terms"):
                errors.append(f"{cid}: unanswerable case needs absent_terms")
    return errors


def check_references(cases: list[dict], papers_dir: Path, skip_pdfs: bool) -> list[str]:
    errors = []
    manifest = {p["file"]: p for p in load_json(MANIFEST)["papers"]}
    if not skip_pdfs:
        for name, paper in manifest.items():
            path = papers_dir / name
            if not path.is_file():
                errors.append(f"{name}: PDF missing at {path} (run fetch.py)")
            elif sha256(path) != paper["sha256"]:
                errors.append(f"{name}: sha256 differs from manifest")
    refs = {r for c in cases for r in c["expected_references"] + c.get("forbidden_references", [])}
    for ref in sorted(refs):
        try:
            path = resolve(ref, papers_dir)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if ref.startswith("papers:"):
            if path.name not in manifest:
                errors.append(f"{ref}: not listed in manifest.json")
        elif not path.is_file():
            errors.append(f"{ref}: file not found")
    return errors


def check_quotes(cases: list[dict], papers_dir: Path, skip_pdfs: bool) -> tuple[list[str], int]:
    errors, checked = [], 0
    for case in cases:
        items = list(case.get("gold_quote", {}).items())
        items += [(ref, phrase) for ref, phrases in case.get("expected_evidence_phrases", {}).items()
                  for phrase in phrases]
        for ref, text in items:
            path = resolve(ref, papers_dir)
            if (skip_pdfs and ref.startswith("papers:")) or not path.is_file():
                continue
            checked += 1
            source = source_text(path)
            # Use the same tolerance for PDF spacing as evaluate_answers.
            if _normalize(text) not in _normalize(source) and not (
                path.suffix.lower() == ".pdf" and quote_in(text, source)
            ):
                errors.append(f"{case['id']}: quote not found in {ref}: {text[:70]!r}")
    return errors, checked


def _words(text: str) -> str:
    """Whitespace-collapsed casefolded text, so absent terms match on word boundaries."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def check_absent_terms(cases: list[dict], papers_dir: Path, skip_pdfs: bool) -> list[str]:
    paths = [p for root in ROOTS.values() for p in root.rglob("*") if p.is_file()]
    if not skip_pdfs:
        paths += sorted(papers_dir.glob("c*.pdf"))
    texts = {path.name: _words(source_text(path)) for path in paths}
    errors = []
    for case in cases:
        for term in case.get("absent_terms", []):
            pattern = re.compile(r"(?<!\w)" + re.escape(_words(term)) + r"(?!\w)")
            hits = [name for name, text in texts.items() if pattern.search(text)]
            if hits:
                errors.append(f"{case['id']}: absent term {term!r} found in {hits}")
    return errors


def validate(papers_dir: Path, skip_pdfs: bool = False) -> tuple[list[str], dict]:
    cases = load_json(QUESTIONS)
    errors = check_evaluator_schema(cases) + check_fields(cases)
    errors += check_references(cases, papers_dir, skip_pdfs)
    quote_errors, checked = check_quotes(cases, papers_dir, skip_pdfs)
    errors += quote_errors + check_absent_terms(cases, papers_dir, skip_pdfs)

    def count(field: str) -> dict:
        values = [case[field] for case in cases]
        return {value: values.count(value) for value in sorted(set(values))}

    return errors, {
        "cases": len(cases),
        "answerable": sum(bool(case["expected_references"]) for case in cases),
        "unanswerable": sum(not case["expected_references"] for case in cases),
        "categories": count("category"),
        "languages": count("language"),
        "quotes_checked": checked,
        "questions_sha256": sha256(QUESTIONS),
        "pdfs_checked": not skip_pdfs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--papers", type=Path, default=DEFAULT_PAPERS)
    parser.add_argument("--skip-pdfs", action="store_true")
    args = parser.parse_args(argv)
    errors, summary = validate(args.papers, args.skip_pdfs)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for error in errors:
        print(f"ERROR {error}".encode("ascii", "backslashreplace").decode())
    print(f"{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

"""Validate the frozen corpus-B question set against its sources.

Checks, in order:

1. ``questions.json`` is accepted by the repository evaluator
   (``evaluate_retrieval`` and ``evaluate_answers`` with stub backends).
2. Extra corpus-B fields are well formed: unique ids, known categories,
   ``gold_quote`` for every answerable case and only for expected references.
3. Every expected/forbidden reference resolves to an existing file
   (``notes:`` -> project/notes, ``code:`` -> project/code,
   ``papers:`` -> the downloaded papers folder, which must be in manifest.json).
4. Every gold quote and every ``expected_evidence_phrases`` entry occurs in the
   source text after the evaluator's normalization (NFKC, casefold, all
   whitespace collapsed, quotes and unicode dashes folded). PDFs are read with pypdf.
5. ``absent_terms`` of unanswerable cases occur in no source at all
   (case-insensitive, whole-word match on whitespace-collapsed text).
6. ``claims.json`` quotes occur in the thesis draft and in the cited paper.

Usage:

    python benchmarks/corpus-b/validate.py [--papers DIR] [--skip-pdfs]

Without ``--skip-pdfs`` missing PDFs are errors; run ``fetch.py`` first.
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
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))

from research_rag.evaluation import evaluate_answers, evaluate_retrieval  # noqa: E402
from research_rag.text import normalize_quote as _normalize, quote_in  # noqa: E402

QUESTIONS = HERE / "questions.json"
CLAIMS = HERE / "claims.json"
MANIFEST = HERE / "manifest.json"
NOTES_ROOT = HERE / "project" / "notes"
CODE_ROOT = HERE / "project" / "code"
DEFAULT_PAPERS = Path(".research-rag") / "corpus-b" / "papers"
CATEGORIES = {
    "paper_concept", "paper_numeric", "method_detail", "notes", "code",
    "cross_source", "comparison", "near_miss", "unanswerable",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_files() -> dict[str, dict]:
    return {paper["file"]: paper for paper in load_json(MANIFEST)["papers"]}


def resolve(reference: str, papers_dir: Path) -> Path:
    kind, _, rel = reference.partition(":")
    roots = {"notes": NOTES_ROOT, "code": CODE_ROOT, "papers": papers_dir}
    if kind not in roots or not rel:
        raise ValueError(f"unknown reference format: {reference}")
    return roots[kind] / rel


@lru_cache(maxsize=None)
def pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def source_text(reference: str, papers_dir: Path) -> str:
    path = resolve(reference, papers_dir)
    if reference.startswith("papers:"):
        return pdf_text(path)
    return path.read_text(encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_evaluator_schema(cases: list[dict]) -> list[str]:
    errors = []
    try:
        evaluate_retrieval(lambda query: [], cases, limit=3)
    except ValueError as exc:
        errors.append(f"evaluate_retrieval rejects the file: {exc}")
    try:
        evaluate_answers(lambda query: {"status": "no_evidence", "answer": ""}, cases)
    except ValueError as exc:
        errors.append(f"evaluate_answers rejects the file: {exc}")
    return errors


def check_fields(cases: list[dict]) -> list[str]:
    errors = []
    seen = set()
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
        if expected:
            if case["category"] == "unanswerable":
                errors.append(f"{cid}: unanswerable case has expected references")
            if not isinstance(gold, dict) or not gold:
                errors.append(f"{cid}: answerable case needs a gold_quote mapping")
                continue
            if set(gold) - set(expected):
                errors.append(f"{cid}: gold_quote keys not in expected_references")
            for key in case.get("expected_evidence_phrases", {}):
                if key not in expected:
                    errors.append(f"{cid}: evidence phrase reference {key} not expected")
            if case.get("require_all_references") and set(gold) != set(expected):
                errors.append(f"{cid}: require_all case needs a gold quote per reference")
        else:
            if case["category"] != "unanswerable":
                errors.append(f"{cid}: empty expected_references outside 'unanswerable'")
            if gold or case.get("expected_phrases"):
                errors.append(f"{cid}: unanswerable case must not carry gold quotes or phrases")
            if not case.get("absent_terms"):
                errors.append(f"{cid}: unanswerable case needs absent_terms")
        if set(expected) & set(case.get("forbidden_references", [])):
            errors.append(f"{cid}: a reference is both expected and forbidden")
    return errors


def all_references(cases: list[dict], claims: list[dict]) -> set[str]:
    refs = {claim["reference"] for claim in claims} | {"code:tex/memoria.tex"}
    for case in cases:
        refs.update(case["expected_references"])
        refs.update(case.get("forbidden_references", []))
    return refs


def check_references(refs: set[str], papers_dir: Path, skip_pdfs: bool) -> list[str]:
    errors = []
    manifest = manifest_files()
    for ref in sorted(refs):
        try:
            path = resolve(ref, papers_dir)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if ref.startswith("papers:"):
            entry = manifest.get(path.name)
            if entry is None:
                errors.append(f"{ref}: not listed in manifest.json")
            elif skip_pdfs:
                continue
            elif not path.exists():
                errors.append(f"{ref}: PDF missing at {path} (run fetch.py)")
            elif sha256(path) != entry["sha256"]:
                errors.append(f"{ref}: sha256 differs from manifest")
        elif not path.is_file():
            errors.append(f"{ref}: file not found at {path}")
    return errors


def _usable(ref: str, papers_dir: Path, skip_pdfs: bool) -> bool:
    if not ref.startswith("papers:"):
        return resolve(ref, papers_dir).is_file()
    return not skip_pdfs and resolve(ref, papers_dir).is_file()


def check_quotes(cases: list[dict], papers_dir: Path, skip_pdfs: bool) -> tuple[list[str], int]:
    errors, checked = [], 0
    for case in cases:
        cid = case["id"]
        items = [("gold_quote", ref, quote) for ref, quote in case.get("gold_quote", {}).items()]
        items += [
            ("evidence phrase", ref, phrase)
            for ref, phrases in case.get("expected_evidence_phrases", {}).items()
            for phrase in phrases
        ]
        for label, ref, text in items:
            if not _usable(ref, papers_dir, skip_pdfs):
                continue
            checked += 1
            if not quote_in(text, source_text(ref, papers_dir)):
                errors.append(f"{cid}: {label} not found in {ref}: {text[:70]!r}")
    return errors, checked


def corpus_refs(papers_dir: Path, skip_pdfs: bool) -> list[str]:
    refs = [f"notes:{p.relative_to(NOTES_ROOT).as_posix()}" for p in NOTES_ROOT.rglob("*.md")]
    refs += [f"code:{p.relative_to(CODE_ROOT).as_posix()}" for p in CODE_ROOT.rglob("*") if p.is_file()]
    if not skip_pdfs:
        refs += [f"papers:{name}" for name in manifest_files() if (papers_dir / name).exists()]
    return refs


def _words(text: str) -> str:
    """Whitespace-collapsed casefolded text, so absent terms match on word boundaries."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def check_absent_terms(cases: list[dict], papers_dir: Path, skip_pdfs: bool) -> list[str]:
    errors = []
    texts = {ref: _words(source_text(ref, papers_dir)) for ref in corpus_refs(papers_dir, skip_pdfs)}
    for case in cases:
        for term in case.get("absent_terms", []):
            pattern = re.compile(r"(?<!\w)" + re.escape(_words(term)) + r"(?!\w)")
            hits = [ref for ref, text in texts.items() if pattern.search(text)]
            if hits:
                errors.append(f"{case['id']}: absent term {term!r} found in {hits}")
    return errors


def check_claims(claims: list[dict], papers_dir: Path, skip_pdfs: bool) -> list[str]:
    errors = []
    raw_tex = source_text("code:tex/memoria.tex", papers_dir)
    tex = _normalize(raw_tex)
    bib = source_text("code:tex/referencias.bib", papers_dir)
    for claim in claims:
        if claim["label"] not in {"cited_supported", "uncited_supported", "contradicted"}:
            errors.append(f"claim {claim['id']}: unknown label {claim['label']!r}")
        if _normalize(claim["tex_quote"]) not in tex:
            errors.append(f"claim {claim['id']}: tex_quote not in memoria.tex")
        key = claim.get("cite_key")
        if claim["label"] == "uncited_supported" and key is not None:
            errors.append(f"claim {claim['id']}: uncited claim has a cite_key")
        if key and (
            not any(f"\\{cmd}{{{key}}}" in raw_tex for cmd in ("cite", "citet"))
            or f"{{{key}," not in bib
        ):
            errors.append(f"claim {claim['id']}: cite key {key} not cited in tex or missing in bib")
        if _usable(claim["reference"], papers_dir, skip_pdfs):
            if not quote_in(claim["paper_quote"], source_text(claim["reference"], papers_dir)):
                errors.append(f"claim {claim['id']}: paper_quote not in {claim['reference']}")
    return errors


def validate(papers_dir: Path, skip_pdfs: bool = False, questions: Path = QUESTIONS) -> tuple[list[str], dict]:
    cases, claims = load_json(questions), load_json(CLAIMS)
    errors = check_evaluator_schema(cases) + check_fields(cases)
    errors += check_references(all_references(cases, claims), papers_dir, skip_pdfs)
    quote_errors, checked = check_quotes(cases, papers_dir, skip_pdfs)
    errors += quote_errors
    errors += check_absent_terms(cases, papers_dir, skip_pdfs)
    errors += check_claims(claims, papers_dir, skip_pdfs)
    categories: dict[str, int] = {}
    for case in cases:
        categories[case["category"]] = categories.get(case["category"], 0) + 1
    summary = {
        "cases": len(cases),
        "answerable": sum(bool(case["expected_references"]) for case in cases),
        "unanswerable": sum(not case["expected_references"] for case in cases),
        "categories": dict(sorted(categories.items())),
        "quotes_checked": checked,
        "claims": len(claims),
        "questions_sha256": sha256(questions),
        "pdfs_checked": not skip_pdfs,
    }
    return errors, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate corpus-B labels.")
    parser.add_argument("--papers", type=Path, default=DEFAULT_PAPERS)
    parser.add_argument("--skip-pdfs", action="store_true")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    args = parser.parse_args(argv)
    errors, summary = validate(args.papers, args.skip_pdfs, args.questions)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for error in errors:
        print(f"ERROR {error}")
    print(f"{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

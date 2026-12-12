"""Offline checks for the frozen corpus-B benchmark assets.

These tests never touch the network. Quote checks against PDFs run only when
the papers were downloaded with ``benchmarks/corpus-b/fetch.py``.
"""

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

CORPUS_B = Path(__file__).resolve().parents[1] / "benchmarks" / "corpus-b"


def _load_validator():
    spec = importlib.util.spec_from_file_location("corpus_b_validate", CORPUS_B / "validate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validator = _load_validator()
CASES = json.loads((CORPUS_B / "questions.json").read_text(encoding="utf-8"))
CLAIMS = json.loads((CORPUS_B / "claims.json").read_text(encoding="utf-8"))
PAPERS_DIR = validator.DEFAULT_PAPERS
for candidate in (Path.cwd(), *Path(__file__).resolve().parents):
    if (candidate / validator.DEFAULT_PAPERS).is_dir():
        PAPERS_DIR = candidate / validator.DEFAULT_PAPERS
        break


def test_questions_are_accepted_by_the_repository_evaluator():
    assert validator.check_evaluator_schema(CASES) == []


def test_corpus_b_fields_are_well_formed():
    assert validator.check_fields(CASES) == []
    unanswerable = [case for case in CASES if not case["expected_references"]]
    assert len(CASES) >= 40
    assert 0.15 <= len(unanswerable) / len(CASES) <= 0.25


def test_project_references_exist_and_papers_are_in_manifest():
    refs = validator.all_references(CASES, CLAIMS)
    assert validator.check_references(refs, PAPERS_DIR, skip_pdfs=True) == []


def test_note_code_and_tex_quotes_are_present():
    errors, checked = validator.check_quotes(CASES, PAPERS_DIR, skip_pdfs=True)
    assert errors == []
    assert checked > 0
    assert validator.check_claims(CLAIMS, PAPERS_DIR, skip_pdfs=True) == []


def test_absent_terms_are_absent_from_project_files():
    assert validator.check_absent_terms(CASES, PAPERS_DIR, skip_pdfs=True) == []


def test_frozen_checksum_matches_readme():
    readme = (CORPUS_B / "README.md").read_text(encoding="utf-8")
    match = re.search(r"questions\.json` sha256: `([0-9a-f]{64})`", readme)
    assert match, "README must record the frozen sha256 of questions.json"
    digest = hashlib.sha256((CORPUS_B / "questions.json").read_bytes()).hexdigest()
    assert digest == match.group(1), "questions.json changed after it was frozen"


def test_pdf_quotes_when_papers_are_downloaded():
    pytest.importorskip("pypdf")
    manifest = validator.manifest_files()
    if not all((PAPERS_DIR / name).is_file() for name in manifest):
        pytest.skip("corpus-B PDFs not downloaded (run benchmarks/corpus-b/fetch.py)")
    errors, _ = validator.validate(PAPERS_DIR, skip_pdfs=False)
    assert errors == []


def test_calibration_questions_when_papers_are_downloaded():
    pytest.importorskip("pypdf")
    if not all((PAPERS_DIR / name).is_file() for name in validator.manifest_files()):
        pytest.skip("corpus-B PDFs not downloaded (run benchmarks/corpus-b/fetch.py)")
    questions = CORPUS_B / "questions-calibration.json"
    errors, summary = validator.validate(PAPERS_DIR, questions=questions)
    assert errors == []
    assert (summary["cases"], summary["answerable"], summary["unanswerable"]) == (40, 15, 25)

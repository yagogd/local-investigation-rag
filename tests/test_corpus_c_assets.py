"""Offline checks for the frozen corpus-C holdout (no network, no PDFs)."""

import importlib.util
import re
from pathlib import Path

CORPUS_C = Path(__file__).resolve().parents[1] / "benchmarks" / "corpus-c"


def _load_validator():
    spec = importlib.util.spec_from_file_location("corpus_c_validate", CORPUS_C / "validate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validator = _load_validator()


def test_committed_corpus_c_assets_validate():
    errors, summary = validator.validate(validator.DEFAULT_PAPERS, skip_pdfs=True)
    assert errors == []
    assert summary["unanswerable"] == 10


def test_questions_match_the_recorded_checksum():
    readme = (CORPUS_C / "README.md").read_text(encoding="utf-8")
    recorded = re.search(r"`questions\.json` sha256: `([0-9a-f]{64})`", readme).group(1)
    assert validator.sha256(validator.QUESTIONS) == recorded


def test_pdf_validation_uses_evaluator_spacing_without_merging_words(tmp_path, monkeypatch):
    (tmp_path / "example.pdf").touch()
    monkeypatch.setattr(validator, "source_text", lambda _: "X2 levels increased in the greenhouse.")
    def check(quote):
        cases = [{"id": "test", "gold_quote": {"papers:example.pdf": quote}}]
        return validator.check_quotes(cases, tmp_path, skip_pdfs=False)

    assert check("X 2 levels increased") == ([], 1)
    assert check("the green house")[0]
    assert check("X 3 levels")[0]

"""Validate the independently authored second corpus-B draft without model calls."""
import json
import os
from collections import Counter
from pathlib import Path

import pytest
from research_rag.text import quote_in

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "corpus-b"
CLAIMS = json.loads((ROOT / "claims2.json").read_text(encoding="utf-8"))
TEX = ROOT / "project2" / "tex" / "capitulo.tex"
BIB = ROOT / "project2" / "tex" / "referencias.bib"


def test_second_draft_labels_and_locations():
    lines = TEX.read_text(encoding="utf-8").splitlines()
    bib = BIB.read_text(encoding="utf-8")
    counts = Counter(c["label"] for c in CLAIMS)
    assert all(counts[label] >= minimum for label, minimum in {
        "cited_supported": 4, "uncited_supported": 4, "contradicted": 3,
        "miscited": 3, "cited_unsupported": 2,
    }.items())
    assert len({c["id"] for c in CLAIMS}) == len(CLAIMS)
    for claim in CLAIMS:
        assert claim["tex_quote"] == lines[claim["line"] - 1]
        assert claim["reference"].startswith("papers:")
        assert claim["paper_quote"]
        key = claim["cite_key"]
        if claim["label"] == "uncited_supported":
            assert key is None and r"\cite{" not in claim["tex_quote"]
        else:
            assert rf"\cite{{{key}}}" in claim["tex_quote"]
            assert f"{{{key}," in bib


def test_second_draft_paper_quotes_when_downloaded():
    pypdf = pytest.importorskip("pypdf")
    papers = Path(os.environ.get("CORPUS_B_PAPERS", ".research-rag/corpus-b/papers"))
    if not all((papers / c["reference"].removeprefix("papers:")).is_file() for c in CLAIMS):
        pytest.skip("corpus-B PDFs not downloaded")
    texts = {}
    for claim in CLAIMS:
        filename = claim["reference"].removeprefix("papers:")
        if filename not in texts:
            texts[filename] = "\n".join(page.extract_text() or "" for page in pypdf.PdfReader(papers / filename).pages)
        assert quote_in(claim["paper_quote"], texts[filename]), claim["id"]

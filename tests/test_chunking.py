"""Tests for structure-aware chunking."""

from collections import Counter
from unittest.mock import patch

from research_rag.chunking import PAGE_BREAK, _paper_heading, _paper_label, chunk_document, iter_chunks
from research_rag.models import SourceType
from research_rag.normalize import build_document
from research_rag.retrieval import iter_passages, requested_families, _requested_types

PYTHON_SOURCE = '''"""Module docstring."""
import os

LIMIT = 3


# Helper used by the pipeline.
@decorator
def first(value):
    """Return the value."""
    return value


class Model:
    """A small model."""

    def fit(self, data):
        return data
'''


def _doc(source_type, key, body, title=None, **metadata):
    return build_document(source_type=source_type, source_key=key, title=title or key,
                          body=body, metadata=metadata)


def _sentences(prefix: str, count: int) -> str:
    return " ".join(f"{prefix} sentence number {i} has several words." for i in range(count))


def test_paper_labels_repair_known_split_words_conservatively():
    for source, expected in [
        ("4 EXPERIMENTAL EV ALUATION", "4 EXPERIMENTAL EVALUATION"),
        ("5 R ESULTS AND ANALYSIS", "5 RESULTS AND ANALYSIS"),
        ("5.2 A NALYSIS", "5.2 ANALYSIS"),
        ("2 R ESULTADOS Y EV ALUACION", "2 RESULTADOS Y EVALUACION"),
        ("1 A SIMPLE BASELINE", "1 A SIMPLE BASELINE"),
        ("I. INTRODUCTION", "I. INTRODUCTION"),
        ("1 Y RESULTADOS", "1 Y RESULTADOS"),
        ("1 O BIEN", "1 O BIEN"),
        ("1 IN ANALYSIS", "1 IN ANALYSIS"),
        ("1 X UNKNOWN", "1 X UNKNOWN"),
    ]:
        assert _paper_label(source) == expected


def test_paper_label_run_in_and_component_limit():
    assert _paper_heading("4.1.3 Hardware & Time Measurements. To evaluate the latency")[0] == "4.1.3 Hardware & Time Measurements"
    assert _paper_heading("4.1.2 Implementation. Our ColBERT models are implemented")[0] == "4.1.2 Implementation"
    assert _paper_label("1 Método. Una explicación breve") == "1 Método. Una explicación breve"
    assert len(_paper_label("1 " + " ".join(["Heading"] * 20)).split()) == 12


def test_paper_label_normalization_does_not_change_passage_body():
    body = ("4 EXPERIMENTAL EV ALUATION\n" + _sentences("Finding", 20)
            + "\n5 R ESULTS AND ANALYSIS\n" + _sentences("Result", 20))
    doc = _doc(SourceType.PAPERS, "sample.pdf", body, coverage="full_text")
    with patch("research_rag.chunking._paper_label", side_effect=lambda text: text):
        before = chunk_document(doc)
    after = chunk_document(doc)
    assert [c["body"].encode("utf-8") for c in before] == [c["body"].encode("utf-8") for c in after]
    assert [c["section"] for c in before] != [c["section"] for c in after]


def test_python_chunks_follow_top_level_definitions_with_line_ranges():
    chunks = chunk_document(_doc(SourceType.CODE, "pkg/model.py", PYTHON_SOURCE))
    by_section = {chunk["section"]: chunk for chunk in chunks}
    assert list(by_section) == [None, "first", "Model"]
    module = by_section[None]
    assert (module["line_start"], module["line_end"]) == (1, 4)
    assert "import os" in module["body"]
    function = by_section["first"]
    assert (function["line_start"], function["line_end"]) == (7, 11)
    assert function["body"].startswith("# Helper used by the pipeline.\n@decorator")
    assert function["text"].startswith("pkg/model.py — first\n")
    assert by_section["Model"]["line_start"] == 14
    assert all(chunk["page"] is None for chunk in chunks)


def test_large_python_class_is_split_by_qualified_method_names():
    methods = "\n".join(
        f"    def method_{i}(self):\n" + "".join(f"        value_{j} = {j}\n" for j in range(30))
        for i in range(4)
    )
    source = "class Big:\n    \"\"\"Docstring.\"\"\"\n\n" + methods
    chunks = chunk_document(_doc(SourceType.CODE, "big.py", source))
    sections = [chunk["section"] for chunk in chunks]
    assert sections == ["Big", "Big.method_0", "Big.method_1", "Big.method_2", "Big.method_3"]
    assert (chunks[0]["line_start"], chunks[0]["line_end"]) == (1, 2)  # class header + docstring
    assert chunks[2]["body"].lstrip().startswith("def method_1")
    assert chunks[2]["line_start"] == chunks[1]["line_end"] + 2  # one blank line between


def test_unparsable_code_falls_back_to_blank_line_windows():
    blocks = ["\n".join(f"line {b}.{i} = value" for i in range(30)) for b in range(4)]
    source = "def broken(:\n" + "\n\n".join(blocks)
    chunks = chunk_document(_doc(SourceType.CODE, "broken.py", source))
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk["section"] is None
        assert chunk["line_end"] - chunk["line_start"] < 80
    # Windows end at blank-line boundaries, never mid-block.
    assert all(chunk["body"].rstrip().endswith("= value") for chunk in chunks)
    starts = [chunk["line_start"] for chunk in chunks]
    assert starts == sorted(starts)


def test_markdown_notes_use_heading_paths_and_merge_tiny_sections():
    body = "\n".join([
        "# Project", "", "## Setup", "Short intro.", "",
        "## Experiments", "", _sentences("Experiment", 12), "",
        "### Noise", "", _sentences("Noise", 12),
    ])
    chunks = chunk_document(_doc(SourceType.NOTES, "plan.md", body, title="Plan"))
    sections = [chunk["section"] for chunk in chunks]
    assert "Project > Experiments" in sections
    assert "Project > Experiments > Noise" in sections
    assert "Project > Setup" not in sections  # tiny section merged into its neighbour
    noise = next(chunk for chunk in chunks if chunk["section"].endswith("Noise"))
    assert noise["text"].startswith("Plan — Project > Experiments > Noise\n")
    assert noise["line_start"] is None


def test_markdown_ignores_hashes_inside_code_fences():
    body = "# Title\n\n" + _sentences("Intro", 10) + "\n\n```\n# not a heading\n```\n"
    chunks = chunk_document(_doc(SourceType.NOTES, "a.md", body))
    assert {chunk["section"] for chunk in chunks} == {"Title"}


def test_long_sections_split_by_paragraphs_with_overlap():
    paragraphs = [_sentences(f"P{i}", 6) for i in range(12)]  # ~48 words each
    body = "# Long\n\n" + "\n\n".join(paragraphs)
    chunks = chunk_document(_doc(SourceType.NOTES, "long.md", body))
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["body"].split()) <= 260
    for previous, current in zip(chunks, chunks[1:]):
        last_paragraph = previous["body"].split("\n\n")[-1]
        assert current["body"].startswith(last_paragraph)


def test_latex_sections_with_line_ranges():
    body = "\n".join([
        r"\documentclass{article}", r"\begin{document}",
        r"\section{Introducción}", _sentences("Intro", 8),
        r"\subsection{Motivación \emph{práctica}}", _sentences("Motive", 8),
        r"\section*{Resultados}", _sentences("Result", 8),
        r"\end{document}",
    ])
    chunks = chunk_document(_doc(SourceType.CODE, "thesis/main.tex", body))
    by_section = {chunk["section"]: chunk for chunk in chunks}
    assert "Introducción > Motivación práctica" in by_section
    result = by_section["Resultados"]
    assert result["line_start"] == 7
    assert result["body"].startswith(r"\section*{Resultados}")


def test_paper_sections_pages_and_reference_exclusion():
    body = "\n".join([
        "A Generic Study", "Jane Doe",
        "Abstract", _sentences("Abstract", 6), "",
        "1 Introduction", _sentences("Intro", 8), "",
        "2 Methods", "2.1 Experimental setup", _sentences("Setup", 8),
        f"\n{PAGE_BREAK}\n",
        "3 Results", _sentences("Result", 8), "",
        "4 Discusión", _sentences("Discussion", 8), "",
        "References",
        "[1] A. Author. A cited work about results. 2020.",
        "2 Entries That Look Numbered",
        "[3] B. Author. Another cited work. 2019.",
    ])
    doc = _doc(SourceType.PAPERS, "study.pdf", body, title="A Generic Study", coverage="full_text")
    chunks = chunk_document(doc)
    sections = [chunk["section"] for chunk in chunks]
    assert "Abstract" in sections
    assert "2 Methods > 2.1 Experimental setup" in sections
    assert "References" not in sections
    assert not any("cited work" in chunk["body"] for chunk in chunks)
    pages = {chunk["section"]: chunk["page"] for chunk in chunks}
    assert pages["1 Introduction"] == 1
    assert pages["3 Results"] == 2
    results = next(chunk for chunk in chunks if chunk["section"] == "3 Results")
    assert results["text"].startswith("A Generic Study — 3 Results\n")
    assert PAGE_BREAK not in results["body"]

    with_refs = chunk_document(doc, include_references=True)
    references = [chunk for chunk in with_refs if chunk["section"] == "References"]
    assert len(references) == 1 and references[0]["excluded"]
    assert "Entries That Look Numbered" in references[0]["body"]


def test_early_references_heading_is_not_treated_as_bibliography():
    body = "\n".join(["Contents", "References", _sentences("Body", 40)])
    chunks = chunk_document(_doc(SourceType.ZOTERO, "KEY1", body))
    assert chunks and all(not chunk["excluded"] for chunk in chunks)
    assert all(chunk["page"] is None for chunk in chunks)  # no page breaks in Zotero text


def test_paper_detects_spanish_headings_and_inline_abstract():
    body = "\n".join([
        "Abstract—" + _sentences("Summary", 6),
        "1. Introducción", _sentences("Intro", 8),
        "2. Metodología", _sentences("Method", 8),
        "3.2 Configuración experimental", _sentences("Config", 8),
        "Conclusiones", _sentences("End", 8),
    ])
    sections = [c["section"] for c in chunk_document(_doc(SourceType.ZOTERO, "K2", body))]
    assert sections[0] == "Abstract"
    assert "1. Introducción" in sections
    assert "2. Metodología > 3.2 Configuración experimental" in sections
    assert "Conclusiones" in sections


def test_word_offsets_are_unique_per_reference():
    paper = _doc(SourceType.ZOTERO, "UNIQ", "\n\n".join(_sentences(f"P{i}", 9) for i in range(40)))
    code = _doc(SourceType.CODE, "m.py", PYTHON_SOURCE)
    note = _doc(SourceType.NOTES, "n.md", "# A\n\n" + _sentences("x", 80))
    chunks = list(iter_chunks([paper, code, note]))
    counts = Counter((chunk["reference"], chunk["word_offset"]) for chunk in chunks)
    assert all(count == 1 for count in counts.values())
    assert len([c for c in chunks if c["reference"] == "zotero:UNIQ"]) > 1


def test_iter_passages_is_backward_compatible():
    empty = _doc(SourceType.CODE, "empty.py", "")
    paper = _doc(SourceType.ZOTERO, "P1", "Results\n" + _sentences("Finding", 5),
                 title="Paper", coverage="full_text")
    rows = list(iter_passages([empty, paper]))
    assert rows[0] == ("code:empty.py", "empty.py", None, 0, "")
    reference, title, coverage, offset, body = rows[1]
    assert (reference, title, coverage, offset) == ("zotero:P1", "Paper", "full_text", 1)
    assert body.startswith("Results\nResults\nFinding")


def test_paper_words_request_one_paper_family():
    requested = _requested_types("What do the papers say about drift?")
    assert requested == {"zotero", "papers"}
    assert requested_families(requested) == {"paper": ("papers", "zotero")}
    mixed = requested_families(_requested_types("Relate the paper to our code"))
    assert set(mixed) == {"paper", "code"}

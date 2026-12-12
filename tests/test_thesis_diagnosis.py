"""Partial, overstated and corrected claims. Synthetic, offline."""

from types import SimpleNamespace

import pytest

from research_rag.diagnosis import diagnose, needs_diagnosis
from research_rag.thesis import ThesisChecker, _numbers, _quantity_mismatch, parse_draft

_QUOTE = "In our experiments the adapter can reduce latency by 12% on news queries."
_HIT = {"reference": "papers:a", "title": "Adapters", "excerpt": _QUOTE}


def research(*responses):
    replies = iter(responses)
    client = SimpleNamespace(chat=lambda *args: next(replies))
    return SimpleNamespace(config=SimpleNamespace(chat_model="fake"), client=client)


def parts(*items, correction=""):
    return {"parts": [{"text": text, "status": status, "sentence_id": number}
                      for text, status, number in items], "correction": correction}


def run(claim, raw, accepted):
    return diagnose(research(raw, {"accepted": accepted}), claim, [(_HIT, _QUOTE)], _numbers)


def test_overstated_claim_gets_an_audited_correction_with_its_literal_quote():
    claim = "The adapter always reduces latency."
    fix = "The adapter can reduce latency by 12% on news queries."
    result = run(claim, parts((claim, "overstated", 1), correction=fix), [2])
    assert result["finding"] == "overstated" and result["correction"] == fix
    assert result["parts"][0]["quote"] == _QUOTE


@pytest.mark.parametrize("correction, accepted", [
    ("The adapter cuts latency by 40%.", [2]),       # invents a figure
    ("The adapter can reduce latency.", []),          # auditor refuses it
])
def test_correction_needs_no_new_figures_and_must_pass_the_audit(correction, accepted):
    claim = "The adapter always reduces latency."
    assert run(claim, parts((claim, "overstated", 1), correction=correction), accepted)["correction"] == ""


def test_partial_support_names_the_unsupported_words():
    claim = "The adapter can reduce latency and it halves memory use."
    result = run(claim, parts(("The adapter can reduce latency", "supported", 1),
                              ("it halves memory use", "not_found", 0)), [])
    assert result["finding"] == "partial"
    assert [p["status"] for p in result["parts"]] == ["supported", "not_found"]


@pytest.mark.parametrize("raw, accepted", [
    (parts(("Something the model invented", "overstated", 1)), []),
    (parts(("The adapter", "overstated", 7)), []),
    (parts(("The adapter", "supported", 1)), []),
    (parts(("The adapter", "overstated", 1)), [1]),   # the source does establish it
])
def test_unverifiable_findings_are_not_reported(raw, accepted):
    assert run("The adapter always reduces latency.", raw, accepted) is None


def test_gate_and_quantity_cue():
    assert needs_diagnosis("The adapter always reduces latency.", [_QUOTE], _numbers)
    assert needs_diagnosis("The adapter reduces latency by 30%.", [_QUOTE], _numbers)
    assert not needs_diagnosis("Latency can drop 12%.", [_QUOTE], _numbers)
    assert _quantity_mismatch("The adapter cuts latency by 30 %.", _QUOTE)
    assert not _quantity_mismatch("The adapter cuts latency by 12 percent.", _QUOTE)
    assert not _quantity_mismatch("The encoder has 30 layers.", _QUOTE)


def test_checker_reports_overstated_citation_with_correction(tmp_path):
    claim = "The adapter always reduces latency."
    fix = "The adapter can reduce latency by 12% on news queries."
    replies = iter([parts((claim, "overstated", 1), correction=fix), {"accepted": [2]}, {"accepted": []}])
    engine = SimpleNamespace(
        config=SimpleNamespace(chat_model="fake"),
        client=SimpleNamespace(chat=lambda *args: next(replies)),
        _checked_index=lambda: {"passages": []},
        _reference_passages=lambda reference, query, *, limit: [_HIT],
        retrieve_passages=lambda query, **kwargs: [],
        verify_hits=lambda *args, **kwargs: {"verdict": "SUPPORTED", "evidence": [
            {**_HIT, "relation": "SUPPORTS"}]},
    )
    path = tmp_path / "draft.tex"
    sentence = parse_draft(path, claim + r" \cite{a}")[0]
    record = ThesisChecker(engine).check_claim(
        sentence, claim, {"a": {"reference": "papers:a"}}, {}, "latex")
    assert record["category"] == "overstated" and record["flag"]
    assert record["correction"]["text"] == fix
    assert record["correction"]["evidence"][0]["quote"] == _QUOTE


def test_supported_citation_is_still_checked_against_the_whole_source(tmp_path):
    claim = "The document encoder is updated during training."
    opposite = "We keep the document encoder fixed and only tune the query side."
    agreeing = {"reference": "papers:a", "title": "A", "excerpt": "We train the retriever and generator jointly."}
    seen = []

    def chat(model, system, prompt, schema):
        seen.append(prompt)
        return {"accepted": [1]}

    engine = SimpleNamespace(
        config=SimpleNamespace(chat_model="fake"), client=SimpleNamespace(chat=chat),
        _checked_index=lambda: {"passages": [{"reference": "papers:a", "title": "A", "text": opposite}]},
        _hit=lambda row, score, method: {**row, "excerpt": row["text"]},
        _reference_passages=lambda reference, query, *, limit: [agreeing],
        retrieve_passages=lambda query, **kwargs: [],
        verify_hits=lambda *args, **kwargs: {"verdict": "SUPPORTED", "evidence": [
            {**agreeing, "relation": "SUPPORTS"}]},
    )
    sentence = parse_draft(tmp_path / "d.tex", claim + r" \cite{a}")[0]
    record = ThesisChecker(engine).check_claim(
        sentence, claim, {"a": {"reference": "papers:a"}}, {}, "latex")
    assert record["category"] == "contradicted"
    assert record["verdict"] == "MIXED_EVIDENCE"
    assert [e["quote"] for e in record["evidence"]] == [agreeing["excerpt"], opposite]
    assert opposite in seen[0]


def test_direction_words_alone_never_contest_a_supported_claim():
    from research_rag.thesis import _opposite_cue

    claim = "Muchos modelos neuronales no consiguen superar a BM25."
    agreeing = "Dense retrievers underperform BM25 under domain shift."
    assert _opposite_cue(claim, agreeing)
    assert not _opposite_cue(claim, agreeing, directions=False)
    assert _opposite_cue("The encoder is updated by training.", "The encoder is kept fixed.",
                         directions=False)

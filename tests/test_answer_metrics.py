from research_rag.evaluation import evaluate_answers


def _case(query):
    return {"query": query, "expected_references": ["source"], "expected_phrases": ["80%"]}


_VALID = {"status": "retrieved", "answer": "80%", "claims": [{"citation": 1}],
          "evidence": [{"reference": "source"}]}
_OMITTED = {"status": "no_evidence", "answer": None, "failure_stage": "audit",
            "failure_reason": "audit_rejected"}


def test_conditional_source_match_keeps_strict_score_and_queries_once():
    cases = [_case(q) for q in ("ok", "wrong", "omitted", "again")]
    cases.append({"query": "negative", "expected_references": []})
    calls = []

    def ask(query):
        calls.append(query)
        if query == "ok":
            return _VALID
        if query == "wrong":
            return {**_VALID, "answer": "50%", "evidence": [{"reference": "wrong"}]}
        return _OMITTED

    report = evaluate_answers(ask, cases)
    assert calls == [case["query"] for case in cases]
    assert report["passed"] == 2
    metrics = report["metrics"]
    assert metrics["answerable_cases"] == 4
    assert metrics["answered_cases"] == metrics["omitted_cases"] == 2
    assert metrics["answer_coverage"] == 0.5
    assert metrics["citation_source_match"] == 0.25
    assert metrics["citation_source_match_when_answered"] == 0.5
    assert metrics["failure_counts"] == {"omission": 2, "missing_references": 1, "missing_phrases": 1}
    assert metrics["failure_stage_counts"] == {"audit": 2}
    assert metrics["failure_reason_counts"] == {"audit_rejected": 2}
    assert report["cases"][2]["failure_stage"] == "audit"
    assert report["cases"][-1]["failures"] == []


def test_omissions_without_known_diagnostics_have_no_inferred_stage():
    answers = [{"status": "no_evidence", "answer": None},
               {**_OMITTED, "failure_stage": [], "failure_reason": "free text"}]
    report = evaluate_answers(lambda q: answers[int(q)], [_case("0"), _case("1")])
    metrics = report["metrics"]
    assert metrics["answer_coverage"] == 0
    assert metrics["citation_source_match_when_answered"] is None
    assert metrics["failure_stage_counts"] == metrics["failure_reason_counts"] == {}
    assert metrics["failure_counts"] == {"omission": 2}


def test_unanswerable_questions_are_excluded_from_coverage():
    report = evaluate_answers(lambda _: _VALID, [{"query": "negative", "expected_references": []}])
    metrics = report["metrics"]
    assert metrics["answer_coverage"] is None
    assert metrics["citation_source_match_when_answered"] is None
    assert metrics["failure_counts"] == {"incorrect_non_abstention": 1}

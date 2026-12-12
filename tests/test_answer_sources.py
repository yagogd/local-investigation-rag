"""Multi-source citations, partial answers, rejection reasons and model comparison."""

import json
from unittest.mock import Mock

from research_rag.citations import answer_document
from research_rag.comparison import compare_models
from research_rag.config import Config
from research_rag.evaluation import evaluate_answers
from research_rag.judge import make_judge
from research_rag.local import LocalResearch


def hit(name, text):
    return {"reference": f"notes:{name}", "title": name, "excerpt": f"{name}\n{text}", "coverage": "full_text"}


RIVER = hit("river", "The river RMSE was 0.26 mm.")
LAKE = hit("lake", "The lake RMSE was 0.52 mm.")


def claim(statement, passage=1, **extra):
    return {"kind": "fact", "statement": statement, "passage_id": passage, "excerpt_ids": [2], **extra}


def engine(tmp_path, generated, accepted):
    client = Mock()
    client.chat.side_effect = [generated, {"accepted": accepted}]
    client.embed.side_effect = lambda model, texts, **kwargs: [[1, 0] for _ in texts]
    return LocalResearch(Config(context_window_words=0), tmp_path / "index.db", client)


def answer(tmp_path, claims, accepted, question="Which RMSE is lower?", missing=()):
    backend = engine(tmp_path, {"claims": claims, "missing": list(missing)}, accepted)
    return backend, backend._answer(question, [RIVER, LAKE])


def test_one_claim_can_cite_two_sources_and_is_audited_with_both(tmp_path):
    also = [{"passage_id": 2, "excerpt_ids": [2]}, {"passage_id": 9, "excerpt_ids": [1]}]
    backend, result = answer(tmp_path, [claim("The river RMSE is lower than the lake one.", also=also)], [1])
    assert result["claims"][0]["citations"] == [1, 2]
    assert result["answer"].endswith("[1][2]")
    assert [item["reference"] for item in result["evidence"]] == ["notes:river", "notes:lake"]
    audit = json.loads(backend.client.chat.call_args.args[2])["candidates"][0]
    assert audit["quotes"] == ["The river RMSE was 0.26 mm.", "The lake RMSE was 0.52 mm."]
    exported = answer_document(result)["claims"][0]["citations"]
    assert [item["reference"] for item in exported] == ["notes:river", "notes:lake"]
    assert [item["reference"] for item in backend.last_context] == ["notes:river", "notes:lake"]


def test_single_quote_comparison_borrows_the_other_side(tmp_path):
    backend, result = answer(tmp_path, [
        claim("The river RMSE is lower than the lake one."), claim("The lake RMSE was 0.52 mm.", 2),
    ], [1, 3])
    first = result["claims"][0]
    assert [result["evidence"][i - 1]["reference"] for i in first["citations"]] == ["notes:river", "notes:lake"]
    assert result["claims"][1]["citation"] == 3


def test_comparison_with_nothing_to_compare_is_dropped_with_a_reason(tmp_path):
    backend, result = answer(tmp_path, [claim("The river RMSE is lower than the lake one.")], [1])
    assert result["status"] == "no_evidence"
    assert result["rejected"][0]["reason"] == "unsupported_comparison"
    assert backend.client.chat.call_count == 1


def test_threshold_is_not_treated_as_a_two_sided_comparison(tmp_path):
    _, result = answer(tmp_path, [claim("The river RMSE was less than 1 mm.")], [1])
    assert result["status"] == "retrieved" and "citations" not in result["claims"][0]


def test_partial_answer_keeps_only_real_gaps(tmp_path):
    _, result = answer(
        tmp_path, [claim("The river RMSE was 0.26 mm.")], [1],
        question="What was the river RMSE and what did the sensor cost?",
        missing=["river RMSE", "sensor cost", "battery weather"],
    )
    assert result["missing"] == ["sensor cost"]
    assert "Sin evidencia en las fuentes" in result["answer"]


def test_every_rejected_claim_reports_stage_and_reason(tmp_path):
    _, result = answer(tmp_path, [
        claim("The river RMSE was 0.26 mm."), claim("Unknown passage.", 9),
        claim("The lake RMSE was 0.26 mm.", 2),
    ], [1])
    assert [(r["stage"], r["reason"]) for r in result["rejected"]] == [
        ("validation", "unknown_passage"), ("audit", "audit_rejected")]


def test_evaluation_attributes_each_failure_to_its_origin():
    def case(query):
        return {"query": query, "expected_references": ["notes:river"], "expected_phrases": ["0.26"],
                "expected_evidence_phrases": {"notes:river": ["0.26"]}}

    context = [{"reference": "notes:river", "excerpt": RIVER["excerpt"]}]
    omitted = {"status": "no_evidence", "answer": None}
    answers = {
        "retrieval": {**omitted, "_context": [], "failure_stage": "retrieval"},
        "generation": {**omitted, "_context": context, "failure_stage": "generation"},
        "verification": {**omitted, "_context": context, "failure_stage": "audit",
                         "rejected": [{"statement": "RMSE 0.26", "stage": "audit", "reason": "audit_rejected"}]},
    }
    report = evaluate_answers(answers.__getitem__, [case(name) for name in answers])
    assert [row["failure_origin"] for row in report["cases"]] == list(answers)
    assert report["metrics"]["failure_origin_counts"] == dict.fromkeys(answers, 1)


def test_judge_grades_answered_cases_and_omissions_count_against_it():
    client = Mock()
    client.chat.return_value = {"verdict": "correct", "supported": False, "reason": "extra detail"}
    good = {"status": "retrieved", "answer": "0.26 [1]", "claims": [{"citation": 1, "statement": "0.26"}],
            "evidence": [RIVER]}
    cases = [{"query": q, "expected_references": ["notes:river"], "expected_phrases": ["0.26"]}
             for q in ("a", "b")]
    report = evaluate_answers(
        {"a": good, "b": {"status": "no_evidence", "answer": None}}.__getitem__, cases,
        judge=make_judge(client, "judge"),
    )
    assert report["metrics"]["semantic_correct_rate"] == 0.5
    assert report["metrics"]["semantically_unsupported_answers"] == 1
    client.chat.assert_called_once()


def test_model_comparison_retrieves_once_and_holds_the_auditor_fixed(tmp_path):
    client = Mock()
    calls = []

    def chat(model, system, prompt, schema):
        calls.append(model)
        if "accepted" in schema["properties"]:
            return {"accepted": [1]}
        return {"claims": [claim("The river RMSE was 0.26 mm.")], "missing": []}

    client.chat.side_effect = chat
    client.embed.side_effect = lambda model, texts, **kwargs: [[1, 0] for _ in texts]
    backend = LocalResearch(Config(context_window_words=0), tmp_path / "index.db", client)
    backend.retrieve_passages = Mock(return_value=[RIVER])
    report = compare_models(backend, [{"query": "River RMSE?", "expected_references": ["notes:river"],
                                       "expected_phrases": ["0.26"]}], ["small", "big"])
    assert backend.retrieve_passages.call_count == 1
    assert calls == ["small", "qwen2.5:7b", "big", "qwen2.5:7b"]
    assert [(row["model"], row["passed"]) for row in report["summary"]] == [("small", 1), ("big", 1)]


def test_excerpt_number_written_as_passage_id_is_repaired_only_when_unambiguous(tmp_path):
    slip = {"kind": "fact", "statement": "The lake RMSE was 0.52 mm.", "passage_id": 7, "excerpt_ids": [7]}
    other = hit("other", "Nothing relevant here.")
    long_lake = hit("lake", "A. B. C. D. E.\nThe lake RMSE was 0.52 mm.")
    long_lake["excerpt"] = "lake\n" + "\n".join(f"Line {n}." for n in range(2, 7)) + "\nThe lake RMSE was 0.52 mm."
    backend = engine(tmp_path, {"claims": [slip], "missing": []}, [1])
    result = backend._answer("What was the lake RMSE?", [other, long_lake])
    assert result["evidence"][0]["reference"] == "notes:lake"
    assert result["evidence"][0]["excerpt"] == "The lake RMSE was 0.52 mm."
    backend = engine(tmp_path, {"claims": [slip], "missing": []}, [1])
    twice = backend._answer("What was the lake RMSE?", [long_lake, {**long_lake, "reference": "notes:copy"}])
    assert twice["rejected"][0]["reason"] == "unknown_passage"


def test_unrequested_code_is_dropped_without_losing_the_statement(tmp_path):
    _, result = answer(
        tmp_path, [claim("The river RMSE was 0.26 mm.", code="print(1)")], [1],
    )
    assert result["status"] == "retrieved" and "code" not in result["claims"][0]
    assert "print(1)" not in result["answer"]


def test_relative_pronouns_are_not_comparisons_and_decimals_do_not_hide_them():
    from research_rag.local import _COMPARISON

    assert not _COMPARISON.search("El método más usado es el que propone Smith.")
    assert not _COMPARISON.search("La mayor parte de los datos que se usaron eran públicos.")
    assert _COMPARISON.search("RF obtains a higher F1 (0.91) than SVM (0.85).")
    assert _COMPARISON.search("El error es menor que el del lago.")


def test_an_unrelated_quote_is_never_borrowed_for_a_comparison(tmp_path):
    storms = hit("storms", "Two storms interrupted the deployment.")
    backend = engine(tmp_path, {"claims": [
        claim("The river RMSE is lower than the lake one."), claim("Two storms interrupted the deployment.", 2),
    ], "missing": []}, [1, 2, 3])
    result = backend._answer("Which RMSE is lower?", [RIVER, storms])
    assert [item["reference"] for item in result["evidence"]] == ["notes:storms"]
    assert result["rejected"][0]["reason"] == "unsupported_comparison"


def test_a_generator_slip_is_not_counted_as_a_verification_failure():
    case = {"query": "q", "expected_references": ["notes:river"], "expected_phrases": ["0.26"]}
    slip = {"status": "no_evidence", "answer": None, "failure_stage": "validation",
            "_context": [{"reference": "notes:river", "excerpt": RIVER["excerpt"]}],
            "rejected": [{"statement": "0.26", "stage": "validation", "reason": "unknown_passage"}]}
    report = evaluate_answers(lambda _: slip, [case])
    assert report["cases"][0]["failure_origin"] == "generation"

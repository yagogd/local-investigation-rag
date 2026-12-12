"""Synthetic, offline regression cases for local answer validation."""

import json
from unittest.mock import Mock

import pytest

from research_rag.config import Config
from research_rag.local import LocalResearch


def hit(text, name="Protocol"):
    return {"reference": f"notes:{name}", "title": name, "excerpt": f"{name}\n{text}"}


def fact(statement, passage=1, excerpt=2):
    return {"kind": "fact", "statement": statement, "passage_id": passage, "excerpt_ids": [excerpt]}


def engine(tmp_path, claims, accepted=()):
    client = Mock()
    client.chat.side_effect = [{"claims": claims}, {"accepted": list(accepted)}]
    client.embed.side_effect = lambda model, texts, **kwargs: [[1, 0] for _ in texts]
    scorer = Mock()
    scorer.score.side_effect = lambda pairs: [{"entailment": 1.0} for _ in pairs]
    return LocalResearch(Config(context_window_words=0), tmp_path / "index.db", client, nli_scorer=scorer)


def test_distinct_numeric_aspects_keep_only_supported_quantities(tmp_path):
    backend = engine(tmp_path, [
        fact("La semilla fue 42."),
        fact("El MAE fue 0.3.", excerpt=3),
        fact("La semilla fue 4."),
        fact("El RMSE fue 0.5.", excerpt=4),
        fact("El RMSE fue 0.5 y el MAE fue 0.3.", excerpt=4),
    ], [1, 2, 3, 4, 5])
    result = backend._answer("¿Qué semilla y RMSE se usaron?", [
        hit("La semilla fue 42. El MAE fue 0.3. El RMSE fue 0.5.")
    ])
    assert [item["excerpt"] for item in result["evidence"]] == ["La semilla fue 42.", "El RMSE fue 0.5."]
    assert [claim["citation"] for claim in result["claims"]] == [1, 2]
    backend.client.embed.assert_called_once()
    backend.nli_scorer.score.assert_called_once()
    assert backend.client.chat.call_count == 2
    assert "failure_stage" not in result


@pytest.mark.parametrize("accepted,reference", [([2], "notes:B"), ([1, 2], "notes:A")])
def test_keep_alternative_quote_until_audit(tmp_path, accepted, reference):
    statement = "Training used a fixed seed."
    backend = engine(tmp_path, [fact(statement), fact(statement), fact(statement, 2)], accepted)
    result = backend._answer("How was training initialized?", [
        hit("Training used a fixed seed.", "A"), hit("The training seed was fixed at 42.", "B"),
    ])
    audit = json.loads(backend.client.chat.call_args.args[2])
    assert [item["id"] for item in audit["candidates"]] == [1, 2]
    assert [item["reference"] for item in result["evidence"]] == [reference]
    assert [claim["citation"] for claim in result["claims"]] == [1]


def test_second_quote_survives_screening_and_is_audited_with_new_id(tmp_path):
    statement = "Training used a fixed seed."
    backend = engine(tmp_path, [fact(statement), fact(statement, 2)], [1])
    backend.client.embed.side_effect = [[[1, 0], [0, 1], [1, 0], [1, 0]]]
    quote = "The training seed was fixed at 42."
    result = backend._answer("Which seed was used?", [
        hit("The training protocol is described below.", "A"), hit(quote, "B"),
    ])
    backend.nli_scorer.score.assert_called_once_with([(quote, statement)])
    candidate, = json.loads(backend.client.chat.call_args.args[2])["candidates"]
    assert (candidate["id"], candidate["quote"]) == (1, quote)
    assert result["evidence"][0]["reference"] == "notes:B"


@pytest.mark.parametrize("stage,reason", [
    ("retrieval", "no_hits"), ("context", "no_passages"), ("generation", "no_claims"),
    ("validation", "invalid_claims"), ("screening", "similarity"),
    ("screening", "entailment"), ("audit", "audit_rejected"),
])
def test_abstention_identifies_first_empty_stage(tmp_path, stage, reason):
    backend = engine(tmp_path, [] if stage == "generation" else [fact("Seed 42.")])
    if reason == "similarity":
        backend.client.embed.side_effect = [[[1, 0], [0, 1]]]
    if reason == "entailment":
        backend.nli_scorer.score.side_effect = [[{"entailment": 0.0}]]
    hits = [] if stage == "retrieval" else [hit("Seed 42.")]
    if stage == "context":
        hits[0]["excerpt"] = ""
    question = "What was the AUROC?" if stage == "validation" else "Which seed?"
    result = backend._answer(question, hits)
    assert result["status"] == "no_evidence"
    assert result["claims"] == result["evidence"] == []
    assert (result["failure_stage"], result["failure_reason"]) == (stage, reason)
    expected_calls = {"retrieval": 0, "context": 0, "audit": 2}.get(stage, 1)
    assert backend.client.chat.call_count == expected_calls
    assert backend.nli_scorer.score.call_count == int(reason in {"entailment", "audit_rejected"})


def test_literature_requires_excerpt_ids_and_keeps_each_study(tmp_path):
    statement = "Both arms were blinded."
    claims = [{**fact(statement, n), "field": "method"} for n in (1, 2)]
    backend = engine(tmp_path, claims, [1, 2])
    result = backend._answer("Methods?", [hit(statement, "A"), hit(statement, "B")], literature=True)
    schema = backend.client.chat.call_args_list[0].args[3]["properties"]["claims"]["items"]
    assert "excerpt_ids" in schema["required"]
    assert set(schema["required"]) <= schema["properties"].keys()
    assert len(result["evidence"]) == 2

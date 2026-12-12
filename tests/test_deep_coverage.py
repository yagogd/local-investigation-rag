from types import SimpleNamespace

import pytest

from research_rag.backends.base import BackendError
from research_rag.deep import deep_research


_QUOTE = "Alpha learns a dense representation using supervised training on paired examples."
_EXTRACT = {"quotes": [{"entity": "Alpha", "aspect": "Training", "passage_id": 1, "quote": _QUOTE}]}


def _compare(*responses, entities=("Alpha", "Beta"), limit=4, hits=True):
    plan = {"entities": list(entities), "questions": ["Training", "Score"]}
    replies = iter([plan, *responses])

    def chat(*args):
        response = next(replies)
        if isinstance(response, Exception):
            raise response
        return response

    def retrieve(aspect, **kwargs):
        if hits and aspect == "Training":
            return [{"reference": "paper", "title": "Survey", "excerpt": _QUOTE}]
        return []

    research = SimpleNamespace(client=SimpleNamespace(chat=chat), retrieve_passages=retrieve,
                               config=SimpleNamespace(deep_max_llm_calls=limit,
                                                      generation_model="", chat_model="fake"))
    return deep_research(research, "Compare " + " and ".join(entities))


def test_missing_entity_is_named_even_when_another_entity_covers_aspect():
    result = _compare(_EXTRACT, {"accepted": [1]})
    assert result["gaps"] == ["Score"]
    assert [row["title"] for row in result["rows"]] == ["Alpha"]
    assert "Beta gaps" in result["answer"]
    assert [(g["entity"], g["aspect"]) for g in result["entity_gaps"]] == [
        ("Alpha", "Score"), ("Beta", "Training"), ("Beta", "Score")]
    assert [item["excerpt"] for item in result["evidence"]] == [_QUOTE]
    assert result["llm_calls"] == 3


@pytest.mark.parametrize("responses, limit, reason", [
    ([], 2, "budget"),
    ([BackendError("offline")], 3, "extraction error"),
    ([{}], 3, "extraction error"),
    ([_EXTRACT, {"accepted": None}], 3, "audit error"),
    ([_EXTRACT, {"accepted": []}], 3, "audit rejected"),
])
def test_unverified_candidates_never_create_evidence(responses, limit, reason):
    result = _compare(*responses, entities=("Alpha",), limit=limit)
    assert result["status"] == "no_evidence"
    assert result["evidence"] == []
    assert result["llm_calls"] <= limit
    assert result["entity_gaps"][0]["reason"] == reason
    assert reason in result["answer"]
    if reason.startswith("audit"):
        assert result["entity_gaps"][1]["reason"] != reason


def test_entity_cap_is_visible_even_without_hits():
    result = _compare(entities=("A", "B", "C", "D", "E", "F", "Gamma"), hits=False)
    assert result["llm_calls"] == 1
    assert len(result["entity_gaps"]) == 12
    assert result["skipped_entities"] == ["Gamma"]
    assert "Skipped Gamma" in result["answer"]

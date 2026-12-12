"""Table results, stated limitations, disagreements and extraction retry."""

from types import SimpleNamespace

from research_rag.backends.base import BackendError
from research_rag.deep import _aspect_queries, _stated_limitations, _substantive_quote, deep_research

_A = "Alpha reaches a recall of 81.2 on the shared benchmark with dense retrieval."
_B = "Beta reaches a recall of 42.0 on the shared benchmark with dense retrieval."


def hit(name, text):
    return {"reference": name, "title": name, "excerpt": text}


def compare(*responses, limit=12):
    replies = iter([{"entities": ["Alpha", "Beta"], "questions": ["Recall", "Data"]}, *responses])
    calls = []

    def chat(*args):
        calls.append(args)
        response = next(replies)
        if isinstance(response, Exception):
            raise response
        return response

    research = SimpleNamespace(
        client=SimpleNamespace(chat=chat),
        retrieve_passages=lambda aspect, **kwargs: [hit("alpha", _A), hit("beta", _B)],
        config=SimpleNamespace(deep_max_llm_calls=limit, generation_model="",
                               generation_audit_model="", chat_model="fake"))
    return deep_research(research, "Compare Alpha and Beta"), calls


def quote(entity, passage, text):
    return {"quotes": [{"entity": entity, "aspect": "Recall", "passage_id": passage, "quote": text}]}


def test_disagreement_between_two_papers_is_reported_with_both_citations():
    pairs = {"pairs": [{"first": 1, "second": 2, "about": "recall on the benchmark"},
                       {"first": 1, "second": 1, "about": "same quote"},
                       {"first": 1, "second": 9, "about": "unknown"}]}
    result, _ = compare(quote("Alpha", 1, _A), quote("Beta", 1, _B), {"accepted": [1, 2]}, pairs)
    assert result["disagreements"] == [{"citations": [1, 2], "about": "recall on the benchmark"}]
    assert "Posibles desacuerdos" in result["answer"]
    assert [item["reference"] for item in result["evidence"]] == ["alpha", "beta"]


def test_one_paper_alone_never_asks_about_disagreements():
    result, calls = compare(quote("Alpha", 1, _A), {"quotes": []}, {"accepted": [1]})
    assert result["disagreements"] == [] and len(calls) == 4


def test_failed_extraction_is_retried_only_when_the_budget_allows():
    result, _ = compare(BackendError("timeout"), quote("Alpha", 1, _A), {"quotes": []}, {"accepted": [1]})
    assert [item["reference"] for item in result["evidence"]] == ["alpha"]
    result, calls = compare(BackendError("timeout"), {"quotes": []}, limit=4)
    assert len(calls) <= 4
    assert any(gap["reason"] == "extraction error" for gap in result["entity_gaps"])


def test_table_rows_count_as_evidence_and_results_add_table_queries():
    row = "ColBERT 36.8 87.9 94.4"
    assert _substantive_quote(row, {"title": "ColBERT", "section": "Results"})
    assert not _substantive_quote("4.2 Results", {"title": "x"})
    assert "Table results comparison" in _aspect_queries("A", "Performance", "How well does it perform?")


def test_stated_limitations_are_literal_and_only_about_the_own_paper():
    own = "Introduction text here. We only evaluate the method on English passages from one corpus."
    other = "A limitation of this approach is that it needs a very large index to work."
    corpus = [{"reference": "a", "title": "A", "text": own}, {"reference": "b", "title": "B", "text": other}]
    found = _stated_limitations(corpus, {"Alpha": "a"})
    assert [(item["entity"], item["reference"]) for item in found] == [("Alpha", "a")]
    assert found[0]["excerpt"] == "We only evaluate the method on English passages from one corpus."
    assert not _stated_limitations(
        [{"reference": "a", "text": "Prior systems fail to scale, unlike our fast method."}], {"A": "a"})


def test_repeated_question_reuses_the_same_plan():
    cache, calls = {}, []

    def chat(model, system, prompt, schema):
        calls.append(system)
        return {"entities": [], "aspects": [{"name": "Recall", "question": "Recall?"},
                                            {"name": "Data", "question": "Data?"}]}

    research = SimpleNamespace(
        client=SimpleNamespace(chat=chat), retrieve_passages=lambda aspect, **kwargs: [],
        config=SimpleNamespace(deep_max_llm_calls=12, generation_model="", chat_model="fake"),
        _cached_rewrites=cache.get, _cache_rewrites=cache.__setitem__)
    first, second = (deep_research(research, "What recall is reported?") for _ in range(2))
    assert len(calls) == 1
    assert first["questions"] == second["questions"] == ["Recall?", "Data?"]

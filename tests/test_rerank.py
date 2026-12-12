"""Cross-encoder reranking stage, tested with injected fake rerankers."""

import json
import sys

import pytest

from research_rag import rerank
from research_rag.benchmarks import RerankedRetriever
from research_rag.config import Config, load_config, save_config
from research_rag.local import LocalResearch
from research_rag.rerank import CrossEncoderReranker, NullReranker, load_reranker, resolve_device

ROWS = [
    {"reference": "notes:a.md", "title": "Window notes", "word_offset": 1,
     "text": "The window detector compares two windows of the stream. Window detector window."},
    {"reference": "notes:b.md", "title": "Detector limits", "word_offset": 1,
     "text": "The window detector has limitations with tiny windows."},
    {"reference": "notes:c.md", "title": "Detector speed", "word_offset": 1,
     "text": "A window detector reacts quickly."},
]


class KeywordReranker:
    """Scores passages by a fixed keyword table and records each call."""

    name = "fake-reranker"
    enabled = True

    def __init__(self, table: dict[str, float]):
        self.table = table
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query, passages):
        self.calls.append((query, list(passages)))
        return [next((value for word, value in self.table.items() if word in text), 0.01)
                for text in passages]


class BrokenReranker:
    name = "broken"
    enabled = True

    def score(self, query, passages):
        raise RuntimeError("CUDA out of memory")


def _backend(tmp_path, reranker, **config):
    rows = [dict(row, coverage="full_text") for row in ROWS]
    index_path = tmp_path / "local-index.json"
    index_path.write_text(json.dumps({"passages": rows}), encoding="utf-8")
    cfg = Config(backend_type="ollama", backend_url="http://ollama.test", **config)
    return LocalResearch(cfg, index_path, client=None, reranker=reranker)


def _fused_order(tmp_path):
    return [hit["reference"] for hit in _backend(tmp_path, NullReranker()).search_expanded(
        "window detector", limit=3)]


def test_reranker_reorders_fused_candidates_and_exposes_its_score(tmp_path):
    fused = _fused_order(tmp_path)
    assert fused[0] == "notes:a.md"
    reranker = KeywordReranker({"limitations": 0.9, "quickly": 0.6})
    backend = _backend(tmp_path, reranker)

    hits = backend.search_expanded("window detector", limit=3)

    assert [hit["reference"] for hit in hits] == ["notes:b.md", "notes:c.md", "notes:a.md"]
    assert [hit["rerank_score"] for hit in hits] == [0.9, 0.6, 0.01]
    assert reranker.calls[0][0] == "window detector"


def test_candidates_beyond_rerank_depth_keep_fused_order(tmp_path):
    fused = _fused_order(tmp_path)
    reranker = KeywordReranker({"limitations": 0.9})
    backend = _backend(tmp_path, reranker, rerank_candidates=2)

    hits = backend.search_expanded("window detector", limit=3)

    assert len(reranker.calls[0][1]) == 2
    head = sorted(fused[:2], key=lambda ref: ref != "notes:b.md")
    assert [hit["reference"] for hit in hits] == [*head, fused[2]]
    assert "rerank_score" not in hits[2]


def test_retrieve_passages_reranks_with_the_original_question_not_rewrites(tmp_path):
    reranker = KeywordReranker({"limitations": 0.9})
    backend = _backend(tmp_path, reranker)

    hits = backend.retrieve_passages("What limits the window detector?",
                                     retrieval_query="window detector limitations")

    assert hits[0]["reference"] == "notes:b.md"
    assert reranker.calls[0][0] == "What limits the window detector?"


def test_low_reranker_score_abstains(tmp_path):
    backend = _backend(tmp_path, KeywordReranker({}), rerank_min_score=0.2)

    assert backend.retrieve_passages("window detector") == []
    assert backend.search_expanded("window detector", limit=3) == []
    assert backend.ask("research", "window detector")["status"] == "no_evidence"
    debug = backend.search_expanded("window detector", limit=3, debug=True)
    assert debug["results"] == [] and debug["rerank_abstained"] is True
    assert {item["reason"] for item in debug["trace"]} == {"rerank_below_threshold"}


def test_score_above_threshold_does_not_abstain(tmp_path):
    backend = _backend(tmp_path, KeywordReranker({"quickly": 0.3}), rerank_min_score=0.2)

    hits = backend.retrieve_passages("window detector")

    assert hits[0]["reference"] == "notes:c.md"


def test_debug_trace_includes_rerank_score(tmp_path):
    backend = _backend(tmp_path, KeywordReranker({"limitations": 0.9}))

    debug = backend.search_expanded("window detector", limit=1, debug=True)

    assert debug["reranker"] == "fake-reranker" and debug["rerank_abstained"] is False
    first = debug["trace"][0]
    assert first["reference"] == "notes:b.md" and first["rerank_score"] == 0.9
    assert first["selected"] and all("rerank_score" in item for item in debug["trace"])


def test_reranker_errors_fall_back_to_fused_order(tmp_path, capsys):
    fused = _fused_order(tmp_path)
    backend = _backend(tmp_path, BrokenReranker())

    assert [hit["reference"] for hit in backend.search_expanded("window detector", limit=3)] == fused
    assert "reranking failed" in capsys.readouterr().err


def test_cross_encoder_load_failure_warns_once_and_falls_back(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import raises ImportError
    monkeypatch.setattr(rerank, "_warned", set())
    fused = _fused_order(tmp_path)
    reranker = CrossEncoderReranker("some/model", device="cpu")
    backend = _backend(tmp_path, reranker)

    first = backend.search_expanded("window detector", limit=3)
    second = backend.search_expanded("window detector", limit=3)

    assert [hit["reference"] for hit in first] == fused == [hit["reference"] for hit in second]
    assert reranker.enabled is False
    assert capsys.readouterr().err.count("reranker unavailable") == 1


def test_load_reranker_respects_config_env_and_missing_extra(monkeypatch):
    monkeypatch.delenv("RESEARCH_RAG_RERANKER", raising=False)
    assert isinstance(load_reranker(Config(reranker="none")), NullReranker)
    monkeypatch.setattr(rerank, "sentence_transformers_available", lambda: False)
    monkeypatch.setattr(rerank, "_warned", set())
    assert isinstance(load_reranker(Config(reranker="BAAI/bge-reranker-v2-m3")), NullReranker)
    monkeypatch.setattr(rerank, "sentence_transformers_available", lambda: True)
    loaded = load_reranker(Config(reranker="org/model", rerank_device="cpu"))
    assert isinstance(loaded, CrossEncoderReranker) and loaded._model is None  # lazy
    assert load_reranker(Config(reranker="org/model", rerank_device="cpu")) is loaded
    monkeypatch.setenv("RESEARCH_RAG_RERANKER", "none")
    assert isinstance(load_reranker(Config(reranker="org/model")), NullReranker)


def test_default_reranker_depends_on_optional_extra(monkeypatch):
    monkeypatch.setattr(rerank, "sentence_transformers_available", lambda: False)
    assert Config().reranker == "none"
    monkeypatch.setattr(rerank, "sentence_transformers_available", lambda: True)
    assert Config().reranker == "BAAI/bge-reranker-v2-m3"


def test_retrieval_config_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_config(Config(reranker="none", rerank_candidates=12, rerank_device="cpu",
                       rerank_batch_size=4, rerank_min_score=0.07))
    loaded = load_config()
    assert (loaded.reranker, loaded.rerank_candidates, loaded.rerank_device,
            loaded.rerank_batch_size, loaded.rerank_min_score) == ("none", 12, "cpu", 4, 0.07)


def test_old_config_without_retrieval_table_uses_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rerank, "sentence_transformers_available", lambda: False)
    (tmp_path / ".research-rag").mkdir()
    (tmp_path / ".research-rag" / "config.toml").write_text('[project]\nname = "x"\n', encoding="utf-8")
    loaded = load_config()
    assert loaded.reranker == "none" and loaded.rerank_candidates == 30
    assert loaded.rerank_device == "auto"


@pytest.mark.parametrize(("requested", "available", "free", "expected"), [
    ("cpu", True, 8e9, "cpu"),
    ("auto", False, 0, "cpu"),
    ("auto", True, 1e9, "cpu"),
    ("auto", True, 4e9, "cuda"),
    ("cuda", True, 1e9, "cuda"),
])
def test_resolve_device(monkeypatch, requested, available, free, expected):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(free), int(8e9)))
    assert resolve_device(requested) == expected


def test_reranked_benchmark_retriever_reorders_first_stage_hits():
    def bm25(query, *, limit):
        return [{"reference": f"r{i}", "title": f"T{i}", "excerpt": f"text {i}", "score": 10 - i}
                for i in range(limit)]

    retriever = RerankedRetriever(bm25, KeywordReranker({"text 3": 0.8}), depth=5)

    hits = retriever("q", limit=2)

    assert [hit["reference"] for hit in hits] == ["r3", "r0"]
    assert retriever.stats()["rerank_queries"] == 1

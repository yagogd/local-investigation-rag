import json
import os
from functools import partial
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from research_rag import cli
from research_rag.backends.ollama import OllamaClient
from research_rag.backends.base import BackendError
from research_rag.config import Config, local_index_path, local_store_path, save_config
from research_rag.hashing import sha256
from research_rag.local import LocalResearch
from research_rag.local import (
    _ANSWER_SCHEMA, _CLAIM_VERIFICATION_QUESTION, _CODE_REQUEST, _PAPER_DISCOVERY_QUESTION, _SYSTEM,
    _estimated_tokens, _explicit_zotero_reference, _render_answer,
    _similarity, _validated_answer,
)
from research_rag.models import SourceType
from research_rag.normalize import build_document
from research_rag.store import IndexStore, embedding_key


def test_local_pilot_sync_answer_and_reject_invented_quote(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    notes.mkdir()
    protocol = notes / "protocol.md"
    protocol.write_text("# Protocol\n\nWe fixed the split seed at 2718.", encoding="utf-8")
    config = Config(notes_path=notes, backend_type="ollama", backend_url="http://ollama.test")
    monkeypatch.chdir(tmp_path)
    save_config(config)
    fail_embeddings = False

    def ollama_api(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": config.embedding_model, "digest": "embedding-test"},
                {"name": config.chat_model, "digest": "chat-test"},
            ]})
        payload = json.loads(request.content)
        if request.url.path == "/api/embed":
            assert payload["model"] == config.embedding_model
            if fail_embeddings:
                return httpx.Response(503, json={"error": "unavailable"})
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0] for _ in payload["input"]]})
        assert request.url.path == "/api/chat"
        assert payload["model"] == config.chat_model
        if "queries" in payload["format"]["properties"]:
            return httpx.Response(200, json={"message": {"content": '{"queries":[]}'}})
        prompt = json.loads(payload["messages"][-1]["content"])
        if "candidates" in prompt:
            accepted = [] if prompt["question"] == "Wait for verification" else [1]
            return httpx.Response(200, json={"message": {"content": json.dumps({"accepted": accepted})}})
        excerpts = prompt["passages"][0]["excerpts"]
        seed = 3141 if any("3141" in text for text in excerpts.values()) else 2718
        excerpt_id = int(next(key for key, text in excerpts.items() if str(seed) in text))
        if prompt["question"] == "Invent a citation":
            excerpt_id = 9999
        content = json.dumps({"claims": [{
            "kind": "fact", "statement": f"The seed was {seed}.", "passage_id": 1,
            "excerpt_ids": [excerpt_id],
        }]})
        return httpx.Response(200, json={"message": {"content": content}})

    monkeypatch.setattr(cli, "OllamaClient", partial(OllamaClient, transport=httpx.MockTransport(ollama_api)))
    runner = CliRunner()
    initial = runner.invoke(cli.app, ["sync"])
    assert initial.exit_code == 0, initial.output
    assert "1 new embeddings" in initial.stdout
    unchanged = runner.invoke(cli.app, ["sync"])
    assert unchanged.exit_code == 0, unchanged.output
    assert "0 new embeddings" in unchanged.stdout

    store = IndexStore(local_store_path())
    assert not local_index_path().exists()
    original_index = (store.meta(), store.rows())
    protocol.write_text("# Protocol\n\nWe fixed the split seed at 3141.", encoding="utf-8")
    fail_embeddings = True
    result = runner.invoke(cli.app, ["sync"])
    assert result.exit_code == 1
    assert (store.meta(), store.rows()) == original_index
    fail_embeddings = False

    result = runner.invoke(cli.app, ["ask", "--json", "What was the seed?"])
    assert result.exit_code == 0, result.output
    answer = json.loads(result.stdout)
    assert set(answer) == {"status", "answer", "claims", "evidence", "context_added"}
    assert answer["context_added"] == []
    assert answer["claims"][0]["citation"] == 1
    assert answer["evidence"][0]["reference"] == "notes:protocol.md"
    assert answer["evidence"][0]["excerpt"] == "We fixed the split seed at 2718."

    result = runner.invoke(cli.app, ["ask", "--json", "Invent a citation"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "no_evidence"

    result = runner.invoke(cli.app, ["ask", "--json", "Wait for verification"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "no_evidence"

    result = runner.invoke(cli.app, ["ask", "--json", "What ROC AUC did we obtain?"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "no_evidence"

    updated = runner.invoke(cli.app, ["sync"])
    assert updated.exit_code == 0, updated.output
    result = runner.invoke(cli.app, ["ask", "--json", "What was the seed?"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["evidence"][0]["excerpt"] == "We fixed the split seed at 3141."

    protocol.unlink()
    emptied = runner.invoke(cli.app, ["sync"])
    assert emptied.exit_code == 0, emptied.output
    result = runner.invoke(cli.app, ["search", "--json", "seed 3141"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "no_match"


def test_local_sync_preserves_zotero_item_type_for_answer_context(tmp_path):
    class Client:
        def models(self):
            return {"bge-m3:latest": "test-digest"}

        def embed(self, model, texts, *, cpu=False):
            return [[1.0, 0.0] for _ in texts]

    config = Config(backend_type="ollama", backend_url="http://ollama.test")
    document = build_document(
        source_type=SourceType.ZOTERO,
        source_key="WEB123",
        title="A drift detection guide",
        body="KL can detect drift in large datasets.",
        metadata={"item_type": "webpage", "coverage": "full_text",
                  "attachment_path": str(tmp_path / "stored.pdf")},
    )
    index_path = tmp_path / "local-index.json"
    backend = LocalResearch(config, index_path, Client())
    backend.sync([document])
    saved = IndexStore(tmp_path / "index.db").rows()
    assert saved[0]["item_type"] == "webpage"
    assert saved[0]["attachment_path"] == str(tmp_path / "stored.pdf")
    hit = backend.search("data drift", limit=1, source_type="zotero")[0]
    assert hit["item_type"] == "webpage"
    assert "attachment_path" not in hit


def test_local_search_falls_back_to_bm25_when_embeddings_fail_or_find_no_hit(tmp_path):
    class Client:
        mode = "normal"

        def models(self):
            return {"bge-m3:latest": "test-digest"}

        def embed(self, model, texts, *, cpu=False):
            if self.mode == "error":
                raise BackendError("embeddings unavailable")
            vector = [0.0, 1.0] if self.mode == "no_hit" else [1.0, 0.0]
            return [vector for _ in texts]

    config = Config(backend_type="ollama", backend_url="http://ollama.test")
    document = build_document(
        source_type=SourceType.NOTES, source_key="protocol.md", title="Evaluation protocol",
        body="We fixed the split seed at 2718 to reproduce the experiment.",
    )
    client = Client()
    backend = LocalResearch(config, local_index_path(tmp_path), client)
    backend.sync([document])

    for mode in ("no_hit", "error"):
        client.mode = mode
        matches = backend.search("What split seed was fixed?", limit=3)
        assert matches[0]["reference"] == "notes:protocol.md"
        assert "seed at 2718" in matches[0]["excerpt"]
        assert matches[0]["locator"] is None
        assert backend.search("Unknown result zqxv98152", limit=3) == []


def test_real_ollama_answer_and_abstention(tmp_path):
    base_url = os.environ.get("RESEARCH_RAG_OLLAMA_SMOKE_URL")
    if not base_url:
        pytest.skip("Set RESEARCH_RAG_OLLAMA_SMOKE_URL to run real model inference.")
    config = Config(
        backend_type="ollama",
        backend_url=base_url,
        chat_model=os.environ.get("RESEARCH_RAG_OLLAMA_SMOKE_CHAT", "qwen2.5:3b"),
    )
    document = build_document(
        source_type=SourceType.NOTES,
        source_key="protocol.md",
        title="Evaluation protocol",
        body="We fixed the split seed at 2718 to reproduce the experiment.",
    )
    with OllamaClient(base_url) as client:
        backend = LocalResearch(config, local_index_path(tmp_path), client)
        assert backend.sync([document])["embedded"] == 1
        grounded = backend.ask(config.workspace, "What split seed was fixed in the evaluation protocol?")
        unsupported = backend.ask(config.workspace, "What AUROC was measured in this experiment?")
    assert grounded["status"] == "retrieved" and "2718" in grounded["answer"]
    assert grounded["evidence"][0]["reference"] == "notes:protocol.md"
    assert unsupported["status"] == "no_evidence"


def test_local_literature_limits_evidence_to_papers(tmp_path):
    config = Config(backend_type="ollama", backend_url="http://ollama.test")
    documents = [
        build_document(
            source_type=SourceType.ZOTERO, source_key="PILOT1", title="Pilot paper",
            body="The experiments used an independent test set.",
            metadata={"coverage": "full_text"},
        ),
        build_document(
            source_type=SourceType.NOTES, source_key="experiment.md",
            title="Experiment", body="The classifier had an accuracy of 80%.",
        ),
    ]

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": config.embedding_model, "digest": "embedding-test"},
            ]})
        payload = json.loads(request.content)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0] for _ in payload["input"]]})
        prompt = json.loads(payload["messages"][-1]["content"])
        if "candidates" in prompt:
            response = {"accepted": [1]}
        else:
            passage, = prompt["passages"]
            assert passage["title"] == "Pilot paper"
            excerpt_id = int(next(key for key, text in passage["excerpts"].items() if "test set" in text))
            response = {"claims": [{
                "kind": "fact", "field": "method", "passage_id": 1,
                "excerpt_ids": [excerpt_id], "statement": "Usó un conjunto de prueba independiente.",
            }]}
        return httpx.Response(200, json={"message": {"content": json.dumps(response)}})

    with OllamaClient(config.backend_url, transport=httpx.MockTransport(handler)) as client:
        backend = LocalResearch(config, local_index_path(tmp_path), client)
        backend.sync(documents)
        result = backend.literature("evaluation")

    assert result["rows"][0]["reference"] == "zotero:PILOT1"
    assert result["rows"][0]["finding"] is None
    assert "Usó un conjunto" in result["rows"][0]["method"]
    assert "No consta" in result["answer"]
    assert result["evidence"][0]["locator"] == "zotero://select/library/items/PILOT1"


def test_similarity_is_cosine_and_handles_zero_vectors():
    assert _similarity([3.0, 4.0], [6.0, 8.0]) == pytest.approx(1.0)
    assert _similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert _similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_ask_verifies_claim_and_derives_verdict_only_from_audited_exact_quotes():
    class Client:
        calls = 0

        def chat(self, model, system, prompt, schema):
            self.calls += 1
            if self.calls == 1:
                assert model == "qwen2.5:7b"
                assert "X increases Y" in prompt
                return {"claim": "X increases Y", "evidence": [
                    {"passage_id": 1, "relation": "CONTRADICTS", "excerpt_ids": [3]},
                    {"passage_id": 999, "relation": "SUPPORTS", "excerpt_ids": [1]},
                ]}
            return {"accepted": [1]}

    client = Client()
    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        Path("unused-index.json"), client,
    )
    searched = []

    def search(query, **kwargs):
        searched.append((query, kwargs))
        return [{
        "reference": "zotero:SOURCE01", "title": "Study", "coverage": "full_text",
        "locator": "zotero://select/library/items/SOURCE01",
        "excerpt": "Study\n\nThe experiment measured X.\n\nX decreased Y in the treatment group.",
        }]

    backend.search = search

    result = backend.ask(
        backend.config.workspace,
        "Contrasta esta afirmación: X increases Y",
    )

    assert _CLAIM_VERIFICATION_QUESTION.search("Contrasta esta afirmación")
    assert result["status"] == "retrieved"
    assert result["verdict"] == "CONTRADICTED"
    assert result["audit_trace"][0]["accepted"] is True
    assert result["audit_trace"][0]["quote"] == "X decreased Y in the treatment group."
    assert searched[0][1]["limit"] == 3
    assert result["evidence"] == [{
        "reference": "zotero:SOURCE01", "title": "Study", "coverage": "full_text",
        "locator": "zotero://select/library/items/SOURCE01",
        "relation": "CONTRADICTS", "excerpt": "X decreased Y in the treatment group.",
    }]
    assert client.calls == 2


def test_claim_verification_downgrades_unreviewed_or_missing_citations_to_abstention():
    class Client:
        def chat(self, model, system, prompt, schema):
            if "candidates" in prompt:
                return {"accepted": []}
            return {"claim": "The claim", "evidence": [
                {"passage_id": 1, "relation": "SUPPORTS", "excerpt_ids": [1]},
            ]}

    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        Path("unused-index.json"), Client(),
    )
    backend.search = lambda query, **kwargs: [{
        "reference": "zotero:SOURCE01", "title": "Study",
        "excerpt": "Study\n\nA finding.",
    }]
    result = backend.ask(backend.config.workspace, "Is it true that The claim?")
    assert result["status"] == "no_evidence"
    assert result["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert result["evidence"] == []


def test_cli_displays_claim_relation_next_to_each_citation(capsys):
    cli._print_answer({
        "status": "retrieved",
        "answer": "**CONTRADICTED / CONTRADICHA**\n\nClaim: X increases Y",
        "evidence": [{
            "reference": "zotero:SOURCE01", "relation": "CONTRADICTS",
            "excerpt": "X decreased Y.",
        }],
    })

    output = capsys.readouterr().out
    assert "CONTRADICTED / CONTRADICHA" in output
    assert "Relación con la afirmación: contradice (CONTRADICTS)" in output
    assert "> X decreased Y." in output


def test_semantic_screen_rejects_weak_inference_but_keeps_supported_fact():
    class SimilarityClient:
        def embed(self, model, texts, *, cpu=False):
            cosine = 0.65
            claim_vector = [cosine, (1 - cosine**2) ** 0.5]
            quote_vector = [1.0, 0.0]
            return [vector for _ in range(len(texts) // 2) for vector in (claim_vector, quote_vector)]

    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        Path("unused-index.json"),
        client=SimilarityClient(),
    )
    candidates = {
        "claims": [
            {"kind": "fact", "statement": "supported fact", "citation": 1},
            {"kind": "inference", "statement": "weak inference", "citation": 2},
        ],
        "evidence": [
            {"excerpt": "fact evidence"},
            {"excerpt": "topically related evidence"},
        ],
    }

    screened = backend._screen_facts(candidates)

    assert [claim["kind"] for claim in screened["claims"]] == ["fact"]




def _index_backend(tmp_path, rows, client=None):
    for row in rows:
        row.setdefault("coverage", "full_text")
        row.setdefault("word_offset", 1)
    index_path = tmp_path / "local-index.json"
    index_path.write_text(json.dumps({"passages": rows}), encoding="utf-8")
    return LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"), index_path, client=client,
    )


def test_expanded_search_works_without_query_rewrite_client(tmp_path):
    backend = _index_backend(tmp_path, [
        {"reference": "zotero:offline", "title": "Offline segmentation",
         "text": "Segmentation happens after signal collection."},
        {"reference": "notes:other.md", "title": "Other", "text": "Unrelated gardening notes."},
    ])

    result = backend.search_expanded("When does segmentation happen?", limit=3)

    assert [hit["reference"] for hit in result] == ["zotero:offline"]


def test_retrieve_passages_keeps_several_passages_per_source_and_each_requested_type(tmp_path):
    rows = [
        {"reference": "zotero:P1", "title": "Stream detector", "word_offset": 1,
         "text": "The detector compares two windows of the stream."},
        {"reference": "zotero:P1", "title": "Stream detector", "word_offset": 200,
         "text": "Experiments show the detector finds window changes quickly."},
        {"reference": "zotero:P1", "title": "Stream detector", "word_offset": 400,
         "text": "The window detector has limitations with tiny windows."},
        {"reference": "code:eval.py", "title": "eval.py", "word_offset": 1,
         "text": "def evaluate(window): return accuracy"},
    ]
    backend = _index_backend(tmp_path, rows)

    hits = backend.retrieve_passages("Relate the window detector paper to our code", limit=4)

    kinds = {hit["reference"].split(":", 1)[0] for hit in hits}
    assert kinds == {"zotero", "code"}
    assert sum(hit["reference"] == "zotero:P1" for hit in hits) == 2


class _ContextClient:
    def __init__(self, keyword, citation=None):
        self.keyword = keyword
        self.citation = citation

    def models(self):
        return {"bge-m3:latest": "test-digest"}

    def embed(self, model, texts, *, cpu=False):
        return [[1.0, 0.0] if self.keyword in text else [0.0, 1.0] for text in texts]

    def chat(self, model, system, prompt, schema):
        if "queries" in schema["properties"]:
            return {"queries": []}
        payload = json.loads(prompt)
        if "candidates" in payload:
            return {"accepted": [candidate["id"] for candidate in payload["candidates"]]}
        self.prompt = payload
        self.input_tokens = sum(_estimated_tokens(text) for text in (system, prompt, json.dumps(schema)))
        for passage in payload["passages"]:
            parts = passage["excerpts"]
            if self.citation and any(self.citation in text for text in parts.values()):
                headings = {passage["title"], f'{passage["title"]} — {passage["section"]}'}
                return {"claims": [{
                    "kind": "fact", "statement": self.citation, "passage_id": passage["id"],
                    "excerpt_ids": [int(n) for n, text in parts.items() if text not in headings],
                }]}
        return {"claims": []}


def _context_backend(tmp_path, client, rows=(), *, window=450):
    config = Config(
        backend_type="ollama", notes_path=tmp_path, papers_path=tmp_path, code_path=tmp_path,
        context_window_words=window,
    )
    backend = LocalResearch(config, local_store_path(tmp_path), client)
    if rows:
        rows = [{**row, "coverage": "full_text", "hash": sha256(row["text"])} for row in rows]
        fingerprint = backend.fingerprint
        backend.store.publish(
            rows, {"version": 1, "fingerprint": list(fingerprint), "embedding_key": embedding_key(fingerprint)},
            embeddings={row["hash"]: vector for row, vector in zip(
                rows, client.embed(config.embedding_model, [row["text"] for row in rows]), strict=True,
            )},
        )
    return backend


def test_context_uses_offset_order_prefers_same_section_and_clips_to_word_budget(tmp_path):
    client = _ContextClient("response")
    backend = _context_backend(tmp_path, client, [
        {"reference": "papers:trial.pdf", "title": "Trial", "word_offset": 40, "section": "Results",
         "text": "Trial — Results\nSuccessive rows define the calibration scale."},
        {"reference": "papers:trial.pdf", "title": "Trial", "word_offset": 1, "section": "Methods",
         "text": "Trial — Methods\ndiscarded lead Old column header"},
        {"reference": "papers:other.pdf", "title": "Other", "word_offset": 22, "section": "Results",
         "text": "Other — Results\nUnrelated document."},
        {"reference": "papers:trial.pdf", "title": "Trial", "word_offset": 20, "section": "Results",
         "text": "Trial — Results\nThe trial reports a measured response."},
    ], window=15)
    hits = backend.retrieve_passages("response", limit=1)
    assert [hit["word_offset"] for hit in hits] == [20]

    passages, added = backend._answer_context("response", hits, _SYSTEM, _ANSWER_SCHEMA)
    assert [passage.hit["word_offset"] for passage in passages] == [20, 40]
    assert [item["reason"] for item in added] == ["next"]
    assert sum(passage.word_count for passage in passages) == 15

    backend.config.context_window_words = 18
    passages, added = backend._answer_context("response", hits, _SYSTEM, _ANSWER_SCHEMA)
    assert [passage.hit["word_offset"] for passage in passages] == [1, 20, 40]
    assert [item["reason"] for item in added] == ["previous", "next"]
    assert passages[0].parts == ["Old column header"]
    assert sum(passage.word_count for passage in passages) == 18

    backend.config.context_window_words = 0
    passages, added = backend._answer_context("response", hits, _SYSTEM, _ANSWER_SCHEMA)
    assert [passage.hit for passage in passages] == hits
    assert added == []


def test_ask_cites_literal_span_with_neighbour_page_and_section(tmp_path):
    quote = "The calibrated result was stable.  Its uncertainty remained low."
    client = _ContextClient("response", "The calibrated result was stable.")
    reference = "papers:trial.pdf"
    backend = _context_backend(tmp_path, client, [
        {"reference": reference, "title": "Trial", "word_offset": 1, "section": "Evaluation", "page": 6,
         "text": "Trial — Evaluation\nThe response was measured."},
        {"reference": reference, "title": "Trial", "word_offset": 20, "section": "Results", "page": 7,
         "text": f"Trial\n{quote}"},
    ])
    assert [hit["word_offset"] for hit in backend.retrieve_passages("response")] == [1]

    result = backend.ask(backend.config.workspace, "response")

    assert set(result) == {"status", "answer", "claims", "evidence", "context_added"}
    assert result["status"] == "retrieved"
    assert result["claims"][0]["citation"] == 1
    evidence, = result["evidence"]
    assert evidence["excerpt"] == quote
    assert evidence["locator"] == (tmp_path / "trial.pdf").as_uri() + "#page=7"
    assert (evidence["word_offset"], evidence["page"], evidence["section"]) == (20, 7, "Results")
    added, = result["context_added"]
    assert (added["passage_id"], added["seed_word_offset"], added["word_offset"]) == (2, 1, 20)
    assert added["locator"] == evidence["locator"]


def test_context_shares_limited_budget_between_same_section_neighbours(tmp_path):
    client = _ContextClient("observations")
    backend = _context_backend(tmp_path, client, [
        {"reference": "notes:trial.md", "title": "Trial", "word_offset": offset, "section": "Results",
         "text": f"Trial — Results\n{body}"}
        for offset, body in [
            (1, "The following table defines the column header"),
            (20, "Measurements provided three observations."),
            (40, "Each row spans a full week of records."),
        ]
    ], window=13)

    backend.ask(backend.config.workspace, "observations")

    assert [list(passage["excerpts"].values()) for passage in client.prompt["passages"]] == [
        ["the column header"], ["Trial — Results", "Measurements provided three observations."], ["Each row spans"],
    ]


def test_adjacent_hits_show_each_chunk_once_without_repeating_index_overlap(tmp_path):
    backend = _context_backend(tmp_path, _ContextClient("seed"), [
        {"reference": "notes:trial.md", "title": "Trial", "word_offset": 1,
         "text": "Trial\nFirst seed opens. Shared marker appears."},
        {"reference": "notes:trial.md", "title": "Trial", "word_offset": 4,
         "text": "Trial\nShared marker appears. Second seed closes."},
        {"reference": "notes:trial.md", "title": "Trial", "word_offset": 7,
         "text": "Trial\nSecond seed closes. Closing paragraph follows."},
    ])
    backend.config.stemming = False  # isolate context assembly from lexical fusion
    hits = backend.retrieve_passages("seed", limit=3)
    # Put the later retrieved chunk first to check relevance order takes priority.
    hits.sort(key=lambda hit: -hit["word_offset"])
    assert [hit["word_offset"] for hit in hits] == [4, 1]

    passages, added = backend._answer_context("seed", hits, _SYSTEM, _ANSWER_SCHEMA)

    assert [passage.hit["word_offset"] for passage in passages] == [4, 7, 1]
    assert [part for passage in passages for part in passage.parts] == [
        "Trial", "Shared marker appears.", "Second seed closes.", "Closing paragraph follows.", "First seed opens.",
    ]
    assert [item["word_offset"] for item in added] == [7]


def test_answer_context_budget_reserves_space_for_ranked_hits_and_model_output(tmp_path):
    client = _ContextClient("measure")
    rows = [
        {"reference": f"notes:{i}.md", "title": f"Study {i}", "word_offset": j,
         "text": f"Study {i}\n" + ("measure " if j == 150 else "") + ("detail " * 120).strip()}
        for i in range(8) for j in (1, 150, 300)
    ]
    backend = _context_backend(tmp_path, client, rows)

    result = backend.ask(backend.config.workspace, "measure")

    assert sum("measure " in text for passage in client.prompt["passages"]
               for text in passage["excerpts"].values()) == 8
    assert 0 < len(result["context_added"]) < 16
    assert client.input_tokens + 1400 + 256 <= 6144
    assert result["status"] == "no_evidence"


def test_answer_context_follows_direct_python_calls_in_the_same_file(tmp_path):
    client = _ContextClient("summarize", "return 17")
    backend = _context_backend(tmp_path, client)
    backend.sync([
        build_document(
            source_type=SourceType.CODE, source_key="module.py", title="module.py",
            body=(
                "def summarize(sample):\n    return calibrate(sample)  # unrelated()\n\n"
                "def combine(samples):\n    return tuple(samples)\n\n"
                "def unrelated():\n    return -1\n\n"
                "def calibrate(sample):\n    return 17"
            ),
        ),
        build_document(
            source_type=SourceType.CODE, source_key="other.py", title="other.py",
            body="def calibrate(sample):\n    return 25",
        ),
    ])

    result = backend.ask(backend.config.workspace, "summarize")

    assert [item["section"] for item in result["context_added"]] == ["combine", "calibrate"]
    assert [item["reason"] for item in result["context_added"]] == ["next", "called_function"]
    assert {passage["reference"] for passage in client.prompt["passages"]} == {"code:module.py"}
    evidence, = result["evidence"]
    assert evidence["section"] == "calibrate"
    assert evidence["line_start"] == 10
    assert evidence["locator"] == (tmp_path / "module.py").as_uri() + "#L10-L11"
    assert evidence["excerpt"] == "def calibrate(sample):\n    return 17"


def test_ask_rejects_questions_about_entities_absent_from_the_corpus(tmp_path):
    backend = _index_backend(tmp_path, [
        {"reference": "notes:a.md", "title": "Notes", "text": "We evaluated the classifier."},
    ])
    called = []
    backend._answer = lambda question, hits, **kwargs: called.append(hits) or _render_answer([], [])

    result = backend.ask("workspace", "What does the ZQXV99 benchmark report?")

    assert result["status"] == "no_evidence"
    assert called == [[]]


def test_mentions_of_code_are_not_mistaken_for_requests_to_write_code():
    assert not _CODE_REQUEST.search("¿Qué demuestra el código y qué evaluaron en el paper?")
    assert _CODE_REQUEST.search("Propón un cambio de código para evaluar el detector.")
    assert _CODE_REQUEST.search("Escribe una función Python breve.")
    assert _CODE_REQUEST.search("Combina ideas e incluye una función breve de código.")


def test_proposed_code_is_rendered_with_its_citation():
    result = _render_answer(
        [{
            "kind": "proposal", "statement": "Use a streaming detector.",
            "citation": 1, "code": "detector.update(error)",
        }],
        [{"reference": "zotero:paper"}],
    )

    assert "**Propuesta.** Use a streaming detector. [1]" in result["answer"]
    assert "```python\ndetector.update(error)\n```" in result["answer"]


def test_paper_discovery_rejects_title_only_and_cross_paper_claims():
    question = "qué papers exploran el tema y qué soluciones proponen"
    assert _PAPER_DISCOVERY_QUESTION.search(question)
    hit = {
        "reference": "zotero:P1", "title": "A test for detecting shift",
        "excerpt": "A test for detecting shift\nWe propose a model-agnostic test that evaluates candidate windows.",
    }
    body = "We propose a model-agnostic test that evaluates candidate windows."
    title_only = _validated_answer(
        [hit], [[hit["title"], body]],
        {"claims": [{"kind": "fact", "statement": "The paper proposes a window test.",
                     "passage_id": 1, "excerpt_ids": [1]}]},
        question=question,
    )
    supported = _validated_answer(
        [hit], [[hit["title"], body]],
        {"claims": [{"kind": "fact", "statement": "The paper proposes a candidate-window test.",
                     "passage_id": 1, "excerpt_ids": [2]}]},
        question=question,
    )
    other = {"reference": "zotero:P2", "title": "Another shift study",
             "excerpt": "Another shift study\nWe compare a different monitoring method."}
    cross_paper = _validated_answer(
        [hit, other],
        [[hit["title"], body], [other["title"], "We compare a different monitoring method."]],
        {"claims": [{"kind": "fact",
                     "statement": "Both A test for detecting shift and Another shift study propose the same solution.",
                     "passage_id": 1, "excerpt_ids": [2]}]},
        question=question,
    )

    assert title_only["status"] == "no_evidence"
    assert supported["status"] == "retrieved"
    assert cross_paper["status"] == "no_evidence"


def test_unrequested_proposals_are_dropped_from_factual_answers():
    hit = {"reference": "zotero:P1", "title": "Paper",
           "excerpt": "Paper\nThe method needs no prior knowledge of the change rate."}
    result = _validated_answer(
        [hit], [["Paper", "The method needs no prior knowledge of the change rate."]],
        {"claims": [{"kind": "proposal", "statement": "Use this method.",
                     "passage_id": 1, "excerpt_ids": [2]}]},
        question="¿Qué método sirve sin conocer la tasa de cambio?",
    )
    assert result["status"] == "no_evidence"


def test_explicit_zotero_scope_requires_one_unambiguous_item_key():
    one_key = "Compare zotero:AAAA1111 with zotero://select/library/items/AAAA1111."
    two_keys = "Compare zotero:AAAA1111 with zotero:BBBB2222."

    assert _explicit_zotero_reference(one_key).group(1) == "AAAA1111"
    assert _explicit_zotero_reference(two_keys) is None


def test_followup_with_unknown_zotero_key_does_not_fall_back_to_general_sources(tmp_path):
    backend = _index_backend(tmp_path, [
        {"reference": "zotero:BBBB2222", "title": "Distances",
         "text": "Wasserstein and PSI are common distance metrics."},
    ])

    result = backend.ask("workspace", "Antes me dijiste zotero:ZZZZ9999, ¿qué métodos se comparan?")

    assert result["status"] == "no_evidence"
    assert result["evidence"] == []


def test_any_explicit_zotero_key_scopes_the_answer_to_that_source(tmp_path):
    backend = _index_backend(tmp_path, [
        {"reference": "zotero:AAAA1111", "title": "Which test is best?", "item_type": "webpage",
         "text": "KL divergence is one of the methods compared in this article."},
        {"reference": "zotero:BBBB2222", "title": "Distances", "item_type": "webpage",
         "text": "Wasserstein distance is commonly used."},
    ])
    observed = {}

    def answer(question, hits, **kwargs):
        observed["references"] = [hit["reference"] for hit in hits]
        return {"status": "retrieved", "answer": "KL is compared.", "evidence": hits, "claims": []}

    backend._answer = answer
    result = backend.ask("workspace", "En zotero:AAAA1111, ¿qué dice sobre KL?")

    assert result["status"] == "retrieved"
    assert observed["references"] == ["zotero:AAAA1111"]


def test_source_code_contains_no_pilot_corpus_rules():
    """Guard against overfitting: product code must stay corpus agnostic."""
    forbidden = (
        "adwin", "bifet", "gavalda", "rl7g284k", "5nel7snw", "2718", "memoria.tex",
        "evaluacion.py", "concepts drifts", "hat-inc", "sea concepts", "kullback",
        "data drift", "ochenta por ciento",
    )
    root = Path(__file__).resolve().parents[1] / "src" / "research_rag"
    offenders = []
    for path in root.rglob("*.py"):
        if path.name == "benchmarks.py":
            continue
        text = path.read_text(encoding="utf-8").casefold()
        offenders.extend(f"{path.name}: {term}" for term in forbidden if term in text)
    assert offenders == []

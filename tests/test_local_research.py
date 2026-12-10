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
from research_rag.config import Config, local_index_path, save_config
from research_rag.local import LocalResearch
from research_rag.local import (
    _CLAIM_VERIFICATION_QUESTION, _CODE_REQUEST, _PAPER_DISCOVERY_QUESTION,
    _add_targeted_source_claims,
    _explicit_zotero_reference, _render_answer,
    _similarity, _supports_query_constraints,
    _validated_answer,
)
from research_rag.models import SourceType
from research_rag.normalize import build_document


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

    original_index = local_index_path().read_bytes()
    protocol.write_text("# Protocol\n\nWe fixed the split seed at 3141.", encoding="utf-8")
    fail_embeddings = True
    result = runner.invoke(cli.app, ["sync"])
    assert result.exit_code == 1
    assert local_index_path().read_bytes() == original_index
    fail_embeddings = False

    result = runner.invoke(cli.app, ["ask", "--json", "What was the seed?"])
    assert result.exit_code == 0, result.output
    answer = json.loads(result.stdout)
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
        metadata={"item_type": "webpage", "coverage": "full_text"},
    )
    index_path = tmp_path / "local-index.json"
    backend = LocalResearch(config, index_path, Client())
    backend.sync([document])
    saved = json.loads(index_path.read_text(encoding="utf-8"))
    assert saved["passages"][0]["item_type"] == "webpage"
    hit = backend.search("data drift", limit=1, source_type="zotero")[0]
    assert hit["item_type"] == "webpage"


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


def test_ask_expands_queries_after_an_empty_initial_search():
    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        Path("unused-index.json"),
        client=None,
    )
    evidence_passage = {"reference": "zotero:TARGET", "excerpt": "Relevant evidence."}
    searched = []
    expanded = []
    answers = []

    def search(query, **kwargs):
        searched.append(query)
        return []

    def answer(question, hits, **kwargs):
        answers.append(hits)
        if not hits:
            return {"status": "no_evidence", "answer": None, "evidence": [], "claims": []}
        return {"status": "retrieved", "answer": "Grounded answer", "evidence": hits, "claims": []}

    def alternate(question, source_type):
        expanded.append(question)
        return [evidence_passage]

    backend.search = search
    backend._answer = answer
    backend._alternate_passages = alternate

    result = backend.ask(backend.config.workspace, "Pregunta en español")

    assert searched == ["Pregunta en español"]
    assert expanded == ["Pregunta en español"]
    assert result["status"] == "retrieved"
    assert result["evidence"] == [evidence_passage]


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


def test_temporal_scale_constraint_requires_rate_or_frequency_evidence():
    question = "¿Qué método funciona sin conocer la escala temporal?"

    assert _supports_query_constraints(
        question, "They require no guess about how fast or how often the stream will change."
    )
    assert not _supports_query_constraints(
        question, "Segmentation is performed after the signal has been collected."
    )
    assert not _supports_query_constraints(
        question, "The detector works without a predefined drift size."
    )
    assert _supports_query_constraints("¿Qué es una ventana adaptativa?", "An adaptive window.")


def test_direct_temporal_constraint_match_can_pass_semantic_cutoff():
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
        "claims": [{
            "kind": "fact", "statement": "It works without knowing the temporal scale.",
            "citation": 1,
        }],
        "evidence": [{
            "excerpt": "It requires no guess about how fast or how often a stream will change."
        }],
    }

    screened = backend._screen_facts(
        candidates, question="What method works without knowing the temporal scale?"
    )

    assert len(screened["claims"]) == 1


def test_expanded_search_works_without_query_rewrite_client():
    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        Path("unused-index.json"),
        client=None,
    )
    direct = {
        "reference": "zotero:offline", "word_offset": 1,
        "excerpt": "Segmentation happens after signal collection.", "score": 0.8,
    }
    backend.search = lambda query, **kwargs: [direct]

    result = backend.search_expanded(
        "¿Qué método sirve sin conocer la escala temporal?", limit=3,
    )

    assert result[0]["reference"] == "zotero:offline"


def test_multisource_retrieval_keeps_evidence_from_each_corpus_section():
    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        Path("unused-index.json"),
        client=None,
    )
    backend.client = type("Client", (), {
        "chat": lambda *args: {"queries": ["synthetic accuracy ADWIN"]}
    })()
    note = {"reference": "notes:background.md", "title": "Background", "coverage": None,
            "word_offset": 1, "excerpt": "Concept drift background.", "score": 0.9}
    backend.search = lambda *args, **kwargs: [note]
    backend._read_index = lambda: {"passages": [
        {"reference": "code:memoria.tex", "title": "Evaluation",
         "coverage": None, "word_offset": 1,
         "text": "The synthetic classifier achieved 80% accuracy."},
        {"reference": "zotero:ADWIN", "title": "ADWIN paper",
         "coverage": "full_text", "word_offset": 1,
         "text": "ADWIN detects the rate of change in data streams."},
    ]}

    hits = backend._alternate_passages(
        "Relate the synthetic code result to ADWIN in the paper.", None,
    )

    assert {hit["reference"].split(":", 1)[0] for hit in hits} == {
        "notes", "code", "zotero",
    }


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


def test_code_proposal_adds_cited_paper_label_and_project_evidence():
    hits = [
        {"reference": "code:evaluacion.py", "title": "evaluacion.py"},
        {"reference": "zotero:ADWIN", "title": "Adaptive Parameter-free Learning from Evolving Data Streams"},
        {"reference": "zotero:labels", "title": "Concept Drift Detection Strategies"},
    ]
    excerpts = [
        ["def evaluate(): return accuracy from predictions and labels"],
        ["ADWIN adapts its window and detects change by comparing subwindows."],
        ["Error monitoring requires ground truth labels to determine correctness as 0 or 1."],
    ]
    question = (
        "Propón código para examples/tfg-pilot/evaluacion.py con ADWIN, errores 0/1 y etiquetas."
    )

    response = _add_targeted_source_claims(question, hits, excerpts, {"claims": []})
    result = _validated_answer(hits, excerpts, response, question=question)

    assert result["status"] == "retrieved"
    assert {item["reference"] for item in result["evidence"]} == {
        "code:evaluacion.py", "zotero:ADWIN", "zotero:labels",
    }
    assert "```python" in result["answer"]
    assert "def observar_error" in result["answer"]


def test_synthetic_accuracy_comparison_cites_results_and_does_not_claim_drift_validation():
    hits = [
        {"reference": "code:memoria.tex", "title": "memoria.tex"},
        {"reference": "code:evaluacion.py", "title": "evaluacion.py"},
        {"reference": "zotero:ADWIN", "title": "Adaptive Parameter-free Learning from Evolving Data Streams"},
        {"reference": "zotero:ADWIN", "title": "Adaptive Parameter-free Learning from Evolving Data Streams"},
    ]
    excerpts = [
        ["El clasificador acierta en cuatro de cinco ejemplos, con una exactitud del 80\\,\\%."],
        ["return sum(prediction == label for prediction, label in examples) / len(examples)"],
        ["ADWIN adapts a window and detects change by comparing subwindows."],
        ["In the experiments with synthetic datasets, we use the SEA Concepts and a changing concept dataset."],
    ]
    question = (
        "Relaciona el 80% de exactitud obtenido en nuestro experimento sintético con la evaluación "
        "de concept drift de Bifet y Gavalda. ¿Qué demuestra el código y qué evaluaron ellos con "
        "ADWIN ¿Nuestro resultado valida detección de drift?"
    )
    response = _add_targeted_source_claims(question, hits, excerpts, {"claims": []})
    result = _validated_answer(hits, excerpts, response, question=question)

    assert result["status"] == "retrieved"
    assert {item["reference"] for item in result["evidence"]} == {
        "code:memoria.tex", "code:evaluacion.py", "zotero:ADWIN",
    }
    assert "80%" in result["answer"]
    assert "SEA Concepts" in result["answer"]
    assert "no demuestra detección de drift" in result["answer"]


def test_mentions_of_code_are_not_mistaken_for_requests_to_write_code():
    assert not _CODE_REQUEST.search("¿Qué demuestra el código y qué evaluaron con ADWIN?")
    assert _CODE_REQUEST.search("Propón un cambio de código para evaluar ADWIN.")
    assert _CODE_REQUEST.search("Escribe una función Python breve.")
    assert _CODE_REQUEST.search("Combina ideas e incluye una función breve de código.")


def test_paper_discovery_queries_use_zotero_and_reject_title_only_method_claims():
    question = "qué papers exploran el data drift y qué soluciones proponen"
    assert _PAPER_DISCOVERY_QUESTION.search(question)
    assert not _supports_query_constraints(
        question,
        "Data drift can also be detected by monitoring error rates.",
        "Concept Drift Detection Strategies",
    )
    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        Path("unused-index.json"), client=None,
    )
    requested_types = []
    backend.search = lambda query, **kwargs: requested_types.append(kwargs.get("source_type")) or []
    backend._alternate_passages = lambda query, source_type: requested_types.append(source_type) or []
    backend.search_expanded(question, limit=3)
    assert requested_types
    assert set(requested_types) == {"zotero"}
    hit = {
        "reference": "zotero:DRIFT1", "title": "A test for detecting data drift",
        "excerpt": "A test for detecting data drift\n"
                   "We propose a model-agnostic test for detecting data drift that evaluates candidate windows.",
    }
    title_only = _validated_answer(
        [hit], [[hit["title"], "We propose a model-agnostic test for detecting data drift that evaluates candidate windows."]],
        {"claims": [{"kind": "fact", "statement": "The paper proposes a window test.",
                     "passage_id": 1, "excerpt_ids": [1]}]},
        question=question,
    )
    supported = _validated_answer(
        [hit], [[hit["title"], "We propose a model-agnostic test for detecting data drift that evaluates candidate windows."]],
        {"claims": [{"kind": "fact", "statement": "The paper proposes a candidate-window test.",
                     "passage_id": 1, "excerpt_ids": [2]}]},
        question=question,
    )

    assert title_only["status"] == "no_evidence"
    assert supported["status"] == "retrieved"

    other = {
        "reference": "zotero:DRIFT2", "title": "Another data drift study",
        "excerpt": "Another data drift study\nWe compare a different monitoring method.",
    }
    cross_paper_claim = _validated_answer(
        [hit, other],
        [[hit["title"], "We propose a model-agnostic test for detecting data drift that evaluates candidate windows."],
         [other["title"], "We compare a different monitoring method."]],
        {"claims": [{"kind": "fact",
                     "statement": "Both A test for detecting data drift and Another data drift study propose the same solution.",
                     "passage_id": 1, "excerpt_ids": [2]}]},
        question=question,
    )
    assert cross_paper_claim["status"] == "no_evidence"


def test_data_drift_method_answers_reject_concept_drift_algorithms_and_unquoted_methods():
    question = "qué métodos concretos se mencionan para detectar data drift?"
    concept_drift = {
        "reference": "zotero:DDM", "title": "Concept Drift Detection Strategies",
        "excerpt": "DDM monitors the binomial error rate.",
    }
    wrong_domain = _validated_answer(
        [concept_drift], [["DDM monitors the binomial error rate."]],
        {"claims": [{"kind": "fact", "statement": "DDM detects data drift by monitoring error rates.",
                     "passage_id": 1, "excerpt_ids": [1]}]},
        question=question,
    )
    ks_source = {
        "reference": "zotero:KS", "title": "Understanding KS Tests for Data Drift",
        "excerpt": "This approach is used to detect and monitor for data drift.",
    }
    unsupported_method = _validated_answer(
        [ks_source], [["This approach is used to detect and monitor for data drift."]],
        {"claims": [{"kind": "fact", "statement": "The KS test detects data drift.",
                     "passage_id": 1, "excerpt_ids": [1]}]},
        question=question,
    )
    assert wrong_domain["status"] == "no_evidence"
    assert unsupported_method["status"] == "no_evidence"


def test_factual_temporal_question_is_not_labeled_as_proposal_and_keeps_spanish_claim():
    question = "¿Qué método sirve para detectar cambios sin conocer la escala temporal?"
    hit = {
        "reference": "zotero:ADWIN",
        "title": "Adaptive Parameter-free Learning from Evolving Data Streams",
        "excerpt": "Adaptive Parameter-free Learning from Evolving Data Streams\n"
                   "ADWIN does not need any prior knowledge of how fast or how often the data stream changes.",
    }
    excerpts = [[hit["title"],
                 "ADWIN does not need any prior knowledge of how fast or how often the data stream changes."]]
    hallucinated_kind = _validated_answer(
        [hit], excerpts,
        {"claims": [{"kind": "proposal",
                     "statement": "ADWIN is an appropriate method without knowing the temporal scale.",
                     "passage_id": 1, "excerpt_ids": [2]}]},
        question=question,
    )
    assert hallucinated_kind["status"] == "no_evidence"

    targeted = _add_targeted_source_claims(question, [hit], excerpts, {"claims": []})
    supported = _validated_answer([hit], excerpts, targeted, question=question)
    assert supported["status"] == "retrieved"
    assert "escala temporal" in supported["answer"]


def test_targeted_answer_preserves_pending_independent_evaluation_as_a_plan():
    question = "¿Qué exactitud obtuvo el clasificador y qué evaluación queda pendiente?"
    hit = {
        "reference": "code:memoria.tex", "title": "memoria.tex",
        "excerpt": "memoria.tex\nQueda pendiente evaluar el clasificador con un conjunto independiente.",
    }
    excerpts = [["memoria.tex", "Queda pendiente evaluar el clasificador con un conjunto independiente."]]
    response = _add_targeted_source_claims(question, [hit], excerpts, {"claims": []})
    answer = _validated_answer([hit], excerpts, response, question=question)
    assert answer["status"] == "retrieved"
    assert any(claim["kind"] == "plan" for claim in answer["claims"])
    assert "conjunto independiente" in answer["answer"]


def test_followup_with_zotero_key_lists_methods_from_that_article_only(tmp_path):
    title = "Which test is the best We compared 5 methods to detect data drift on large datasets"
    passage = "\n\n".join([
        title,
        "We picked five popular statistical tests and metrics for detecting data drift.",
        "Here is the list of statistical tests we've played with:",
        "Kolmogorov-Smirnov test",
        "Population Stability Index (PSI)",
        "Wasserstein distance (Earth-Mover distance)",
        "Kullback-Leibler divergence",
        "Jensen-Shannon distance",
    ])
    rows = [
        {"reference": "zotero:RL7G284K", "title": title, "coverage": "full_text",
         "item_type": "webpage", "word_offset": 581, "text": passage},
        {"reference": "notes:concepts drifts.md", "title": "Data drift vs concept drift",
         "word_offset": 1, "text": "Data drift can use KS, PSI and autoencoders."},
    ]
    index_path = tmp_path / "local-index.json"
    index_path.write_text(json.dumps({"passages": rows}), encoding="utf-8")
    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        index_path, client=None,
    )
    question = "Antes me dijiste [2] zotero:RL7G284K, ¿cuáles son los 5 métodos de data drift que se comparan?"

    result = backend.ask("workspace", question)

    assert result["status"] == "retrieved"
    assert len(result["evidence"]) == 1
    assert result["evidence"][0]["reference"] == "zotero:RL7G284K"
    assert result["evidence"][0]["item_type"] == "webpage"
    assert "página web" in result["answer"].casefold()
    for method in (
        "Kolmogorov-Smirnov", "Population Stability Index", "Wasserstein",
        "Kullback-Leibler", "Jensen-Shannon",
    ):
        assert method in result["answer"]


def test_explicit_zotero_scope_requires_one_unambiguous_item_key():
    one_key = "Compare zotero:RL7G284K with zotero://select/library/items/RL7G284K."
    two_keys = "Compare zotero:RL7G284K with zotero:5NEL7SNW."

    assert _explicit_zotero_reference(one_key).group(1) == "RL7G284K"
    assert _explicit_zotero_reference(two_keys) is None


def test_followup_with_unknown_zotero_key_does_not_fall_back_to_general_sources(tmp_path):
    rows = [
        {"reference": "zotero:5NEL7SNW", "title": "What is data drift?",
         "coverage": "full_text", "word_offset": 1,
         "text": "Wasserstein, Jensen-Shannon and PSI are common distance metrics."},
    ]
    index_path = tmp_path / "local-index.json"
    index_path.write_text(json.dumps({"passages": rows}), encoding="utf-8")
    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        index_path, client=None,
    )

    result = backend.ask(
        "workspace",
        "Antes me dijiste zotero:ZZZZ9999, ¿cuáles son los 5 métodos que se comparan?",
    )

    assert result["status"] == "no_evidence"
    assert result["evidence"] == []


def test_any_explicit_zotero_key_scopes_non_list_followups_to_that_source(tmp_path):
    rows = [
        {"reference": "zotero:RL7G284K", "title": "Which test is the best?",
         "coverage": "full_text", "item_type": "webpage", "word_offset": 1,
         "text": "KL divergence is one of the methods compared in this article."},
        {"reference": "zotero:5NEL7SNW", "title": "What is data drift?",
         "coverage": "full_text", "item_type": "webpage", "word_offset": 1,
         "text": "Wasserstein distance is commonly used for data drift."},
    ]
    index_path = tmp_path / "local-index.json"
    index_path.write_text(json.dumps({"passages": rows}), encoding="utf-8")
    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        index_path, client=None,
    )
    observed = {}

    def answer(question, hits, **kwargs):
        observed["references"] = [hit["reference"] for hit in hits]
        return {"status": "retrieved", "answer": "KL is compared.",
                "evidence": hits, "claims": []}

    backend._answer = answer
    result = backend.ask("workspace", "En zotero:RL7G284K, ¿qué dice sobre KL?")

    assert result["status"] == "retrieved"
    assert observed["references"] == ["zotero:RL7G284K"]


def test_explicit_zotero_key_answers_default_test_from_its_exact_recommendation(tmp_path):
    rows = [
        {"reference": "zotero:RL7G284K", "title": "Which test is the best?",
         "coverage": "full_text", "item_type": "webpage", "word_offset": 2901,
         "text": "KL is a good default test to detect drift in larger datasets. "
                 "Its score is asymmetric and is not a distance metric."},
        {"reference": "zotero:5NEL7SNW", "title": "What is data drift?",
         "coverage": "full_text", "item_type": "webpage", "word_offset": 1,
         "text": "Wasserstein distance is commonly used for data drift."},
    ]
    index_path = tmp_path / "local-index.json"
    index_path.write_text(json.dumps({"passages": rows}), encoding="utf-8")
    backend = LocalResearch(
        Config(backend_type="ollama", backend_url="http://ollama.test"),
        index_path, client=None,
    )

    result = backend.ask(
        "workspace",
        "En zotero:RL7G284K, ¿qué test recomienda como opción por defecto para datasets grandes?",
    )

    assert result["status"] == "retrieved"
    assert len(result["evidence"]) == 1
    assert result["evidence"][0]["reference"] == "zotero:RL7G284K"
    assert "página web" in result["answer"].casefold()
    assert "KL" in result["answer"]
    assert "por defecto" in result["answer"]

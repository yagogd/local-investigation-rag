import io
import json
import tarfile

from research_rag import benchmarks
from research_rag.config import Config
from research_rag.models import SourceType
from research_rag.normalize import build_document


def _doc(key, doi=None, body="A grounded abstract about an algorithm."):
    metadata = {"doi": doi} if doi else {}
    return build_document(
        source_type=SourceType.ZOTERO, source_key=key, title="Paper", body=body,
        metadata=metadata,
    )


def test_load_litqa2_downloads_pinned_public_file_and_caches_metadata(tmp_path, monkeypatch):
    rows = [{
        "id": "q1", "question": "What did the paper find?", "ideal": "A result",
        "distractors": ["B"], "sources": ["https://doi.org/10.1234/ABC"],
        "key-passage": "The result was A.",
    }, {
        "id": "q2", "question": "Can this be answered?", "ideal": "null",
        "distractors": ["B", "C"], "sources": ["https://doi.org/10.5678/DEF"],
        "key-passage": None,
    }]
    body = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()

    class Response:
        content = body

        @staticmethod
        def raise_for_status():
            pass

    monkeypatch.setattr(benchmarks.httpx, "get", lambda *a, **k: Response())
    loaded = benchmarks.load_litqa2(tmp_path)
    assert loaded == rows
    assert len(loaded) == 2
    assert (tmp_path / "litqa2-source.json").exists()
    assert benchmarks.load_litqa2(tmp_path) == rows


def test_litqa2_report_separates_coverage_from_retrieval(tmp_path, monkeypatch):
    row = {
        "id": "covered", "question": "What is the result?", "ideal": "A",
        "sources": ["https://doi.org/10.1234/ABC"], "key-passage": "Result A.",
    }
    docs = [_doc("PAPER1", "10.1234/abc")]
    report = benchmarks.evaluate_litqa2_retrieval(
        [row, {**row, "id": "absent", "sources": ["10.9999/missing"]}],
        docs,
        lambda query: [{"reference": "zotero:PAPER1"}],
        limit=3,
    )
    assert report["covered_cases"] == 1
    assert report["uncovered_cases"] == 1
    assert report["hits"] == 1
    assert report["answerable_recall_at_limit"] == 1.0


def test_litqa2_null_ideal_is_reported_as_unanswerable_not_retrieval_miss():
    rows = [{
        "id": "null", "question": "Unanswerable?", "ideal": "null",
        "sources": ["10.1234/abc"], "key-passage": None,
    }]
    report = benchmarks.evaluate_litqa2_retrieval(
        rows, [_doc("PAPER1", "10.1234/abc")], lambda _: [], limit=3,
    )
    assert report["no_answer_cases_excluded"] == 1
    assert report["covered_no_answer_cases"] == 1
    assert report["answerable_cases"] == 0


def test_scifact_retrieval_uses_evidence_docs_and_skips_unanswerable_claims():
    docs = [_doc("scifact-24"), _doc("scifact-25")]
    claims = [
        {"id": 1, "claim": "Claim with support", "evidence": {"24": [{"label": "SUPPORT"}]}},
        {"id": 2, "claim": "No evidence", "evidence": {}},
    ]
    report = benchmarks.evaluate_scifact_retrieval(
        claims, docs, lambda _: [{"reference": "zotero:scifact-24"}], limit=2,
    )
    assert report["evidence_labeled_cases"] == 1
    assert report["unanswerable_claims_excluded"] == 1
    assert report["hits"] == 1


def test_load_scifact_caches_separately_labeled_train_claims(tmp_path, monkeypatch):
    payloads = {
        "corpus.jsonl": [{"doc_id": 24, "title": "Paper", "abstract": ["A result."]}],
        "claims_dev.jsonl": [{"id": 1, "claim": "dev", "evidence": {}}],
        "claims_train.jsonl": [{"id": 2, "claim": "train", "evidence": {
            "24": [{"label": "CONTRADICT"}],
        }}],
    }
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        for name, rows in payloads.items():
            data = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
            info = tarfile.TarInfo(f"data/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))

    class Response:
        content = archive_bytes.getvalue()

        @staticmethod
        def raise_for_status():
            pass

    monkeypatch.setattr(benchmarks.httpx, "get", lambda *a, **k: Response())
    docs, dev, _ = benchmarks.load_scifact(tmp_path)
    train = benchmarks.load_scifact_training_claims(tmp_path)

    assert len(docs) == 1
    assert dev[0]["claim"] == "dev"
    assert train[0]["claim"] == "train"
    assert train[0]["evidence"]["24"][0]["label"] == "CONTRADICT"


def test_scifact_answer_eval_reports_accuracy_citations_and_abstention():
    docs = [
        _doc("scifact-1", body="The study supports supported-claim findings."),
        _doc("scifact-2", body="The study contradicts refuted-claim findings."),
    ]
    claims = [
        {"id": 1, "claim": "supported-claim", "evidence": {"1": [{"label": "SUPPORT"}]}},
        {"id": 2, "claim": "refuted-claim", "evidence": {"2": [{"label": "CONTRADICT"}]}},
        {"id": 3, "claim": "unknown-claim", "evidence": {}},
    ]

    class Client:
        def chat(self, model, system, prompt, schema):
            if prompt.startswith("CLAIM:\nsupported-claim"):
                return {"assessments": [{
                    "document_id": "[zotero:scifact-1]", "relation": "SUPPORT", "sentence_indices": [1],
                }]}
            if prompt.startswith("CLAIM:\nrefuted-claim"):
                return {"assessments": [{
                    "document_id": "zotero:scifact-2", "relation": "CONTRADICT", "sentence_indices": [1],
                }]}
            return {"assessments": [{
                "document_id": "zotero:scifact-1", "relation": "NOT_ENOUGH_INFO", "sentence_indices": [],
            }]}

    class Retriever:
        def __call__(self, query, *, limit):
            key = "scifact-1" if "supported" in query else "scifact-2" if "refuted" in query else "scifact-1"
            return [{
                "reference": f"zotero:{key}", "title": key,
                "excerpt": next(d.metadata.get("abstract_text", d.content) for d in docs
                                if d.source_key == key),
            }]

    report = benchmarks.evaluate_scifact_answers(
        claims, docs, Retriever(), Client(), "test-model", limit=2,
    )
    assert report["accuracy"] == 1.0
    assert report["macro_f1"] == 1.0
    assert report["abstention_accuracy"] == 1.0
    assert report["answerable_claim_citation_recall"] == 1.0
    assert report["citation_id_validity"] == 1.0
    assert report["retrieval_evidence_recall_at_k"] == 1.0
    assert report["answerable_evidence_selection_rate"] == 1.0
    assert report["evidence_quote_validity"] == 1.0


def test_scifact_product_eval_enforces_effective_three_passage_context(monkeypatch):
    from research_rag import nli

    class NliBackend:
        def __init__(self, model, device):
            self.device = device

        def score(self, pairs):
            return [{"entailment": 0.01, "contradiction": 0.01, "neutral": 0.98} for _ in pairs]

    class Client:
        def chat(self, model, system, prompt, schema):
            return {"claim": "Unanswerable claim", "evidence": []}

    class Retriever:
        def __init__(self):
            self.limits = []

        def __call__(self, query, *, limit):
            self.limits.append(limit)
            return [{
                "reference": "zotero:scifact-1", "title": "Paper",
                "excerpt": "Paper\n\nAn unrelated result.",
            }]

    monkeypatch.setattr(nli, "_CACHE", {})
    monkeypatch.setattr(nli, "_torch_backend_available", lambda: True)
    monkeypatch.setenv(nli.ENV_NLI_BACKEND, "torch")
    monkeypatch.setattr(nli, "_TransformersNli", NliBackend)
    config = Config(backend_type="ollama", nli_model="test/nli")
    for override in ("none", "test/nli"):
        monkeypatch.setenv(nli.ENV_NLI, override)
        retriever = Retriever()
        report = benchmarks.evaluate_scifact_product_answers(
            [{"id": 1, "claim": "Unanswerable claim", "evidence": {}}],
            [_doc("scifact-1")], retriever, Client(), config,
            limit=5, max_cases=1,
        )

        assert retriever.limits == [3, 3]
        assert report["limit"] == 3
        assert report["results"][0]["predicted_verdict"] == "NOT_ENOUGH_INFO"
        assert report["nli_requested"] == report["nli_model"] == override
        assert report["nli_device"] == ("cpu" if override == "test/nli" else None)


def test_synthetic_generation_requires_exact_quote_and_answer_grounding():
    class Client:
        calls = 0

        def chat(self, model, system, prompt, schema):
            self.calls += 1
            return {
                "question": "What threshold did the authors report?",
                "answer": "0.91",
                "supporting_quote": "The reported threshold was 0.91 in validation.",
            }

    rows = [{"reference": "zotero:P1", "title": "Paper", "text": (
        "The reported threshold was 0.91 in validation. " + "Evidence. " * 45
    )}, {"reference": "zotero:P1", "title": "Paper", "text": "Other passage. " * 60}]
    client = Client()
    cases = benchmarks.generate_local_cases(rows, client, "test-model")
    assert len(cases) == 1
    assert client.calls == 1
    assert cases[0]["expected_references"] == ["zotero:P1"]
    assert cases[0]["expected_evidence_phrases"]["zotero:P1"] == [
        "The reported threshold was 0.91 in validation."
    ]
    assert cases[0]["quality"] == "synthetic-unreviewed"
    assert cases[0]["question_kind"] == "single-passage"


def test_synthetic_generation_prompt_excludes_title_from_gold_passage():
    class Client:
        def chat(self, model, system, prompt, schema):
            assert "Ignore the title" in system
            assert prompt.startswith("PASSAGE:\nThe reported threshold")
            return {
                "question": "What threshold was reported?",
                "answer": "0.91",
                "supporting_quote": "The reported threshold was 0.91.",
            }

    passage = {
        "reference": "zotero:P1", "title": "Title says threshold 0.91",
        "text": "Title says threshold 0.91\nThe reported threshold was 0.91. " + "Evidence. " * 40,
    }
    assert benchmarks.generate_local_cases([passage], Client(), "test-model")

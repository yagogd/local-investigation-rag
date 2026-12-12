import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from research_rag import nli
from research_rag.config import Config, load_config, save_config
from research_rag.local import LocalResearch


def _scores(entailment, neutral, contradiction):
    return dict(entailment=entailment, neutral=neutral, contradiction=contradiction)


def test_transformers_scorer_loads_once_and_maps_scores_from_id2label(monkeypatch):
    loads = []
    batches = []

    class Inputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    class Tokenizer:
        def num_special_tokens_to_add(self, pair):
            assert pair
            return 3

        def __call__(self, texts, hypotheses=None, **options):
            if hypotheses is not None:
                batches.append((texts, hypotheses, options))
                return Inputs(size=len(texts))
            spans = [[(i, i + 1) for i in range(len(text))] for text in texts]
            return {"offset_mapping": spans, "input_ids": spans}

    class Logits(list):
        def softmax(self, dim):
            assert dim == -1
            return self

        def tolist(self):
            return list(self)

    class Model:
        config = SimpleNamespace(
            id2label={"2": "Neutral", "0": "CONTRADICTION", "1": "Entailment"},
            max_position_embeddings=512,
        )

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

        def __call__(self, size):
            return SimpleNamespace(logits=Logits([[0.89, 0.02, 0.09]] * size))

    def load_model(name, **kwargs):
        loads.append(name)
        return Model()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext, float32="float32"))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda name: Tokenizer()),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
    ))
    monkeypatch.setattr(nli, "_CACHE", {})
    monkeypatch.delenv(nli.ENV_NLI)
    config = Config(nli_model=nli.DEFAULT_NLI_MODEL)
    scorer = nli.load_nli_scorer(config)
    assert nli.load_nli_scorer(config) is scorer
    assert not loads

    hypothesis = "claim"
    quote = "L" * 100 + "center".center(504, ".") + "R" * 100
    pairs = [(quote, hypothesis)] + [("short quote", hypothesis)] * nli._BATCH_SIZE
    assert scorer.score(pairs) == [_scores(0.02, 0.09, 0.89)] * len(pairs)
    assert [len(batch[0]) for batch in batches] == [nli._BATCH_SIZE, 1]
    assert batches[0][0][0] == quote[100:-100]
    assert batches[0][1] == [hypothesis] * nli._BATCH_SIZE
    assert batches[0][2]["truncation"] == "only_first"
    assert batches[0][2]["max_length"] == 512
    assert scorer.score([("quote", "x" * 510)]) == []
    assert scorer.score([("quote", hypothesis)]) == [_scores(0.02, 0.09, 0.89)]
    assert loads == [nli.DEFAULT_NLI_MODEL]


def test_invalid_label_map_is_rejected():
    with pytest.raises(ValueError, match="id2label"):
        nli._label_order({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})


def test_load_failure_warns_once_and_disables_model(monkeypatch, capsys):
    loads = []

    def fail(name):
        loads.append(name)
        raise OSError("fake weights unavailable")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="float32"))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=fail),
        AutoModelForSequenceClassification=None,
    ))
    monkeypatch.setattr(nli, "_CACHE", {})
    monkeypatch.setenv(nli.ENV_NLI, "test/missing-nli")
    scorer = nli.load_nli_scorer(Config())
    assert scorer.score([]) == []
    assert scorer.score([("quote", "claim")]) == []
    assert scorer.score([("quote", "claim")]) == []
    assert loads == ["test/missing-nli"]
    err = capsys.readouterr().err
    assert err.count("using existing verification") == 1
    assert "fake weights unavailable" in err
    monkeypatch.setenv(nli.ENV_NLI, "none")
    assert isinstance(nli.load_nli_scorer(Config(nli_model="test/missing-nli")), nli.NullNliScorer)


class FakeScorer:
    def __init__(self, scores_by_quote):
        self.scores_by_quote = scores_by_quote
        self.pairs = []

    def score(self, pairs):
        self.pairs.extend(pairs)
        return [self.scores_by_quote[quote] for quote, _ in pairs]


class VerificationClient:
    def __init__(self, evidence, accepted):
        self.evidence = evidence
        self.accepted = accepted
        self.audits = []

    def chat(self, model, system, prompt, schema):
        data = json.loads(prompt)
        if "candidates" in data:
            self.audits.append(data["candidates"])
            return {"accepted": self.accepted}
        return {"claim": data["claim"], "evidence": self.evidence}


def _verification_engine(tmp_path, client, scorer, *sentences):
    engine = LocalResearch(Config(), tmp_path / "index.db", client, nli_scorer=scorer)
    engine.search = lambda query, **kwargs: [{
        "reference": "papers:study", "title": "Study", "coverage": "full_text",
        "locator": "study.pdf#page=1", "excerpt": "Study\n" + " ".join(sentences),
    }]
    return engine


@pytest.mark.parametrize(("draft_relation", "scores", "verdict", "audited"), [
    ("SUPPORTS", _scores(0.80, 0.15, 0.05), "SUPPORTED", False),
    ("CONTRADICTS", _scores(0.05, 0.15, 0.80), "CONTRADICTED", False),
    ("SUPPORTS", _scores(0.02, 0.03, 0.95), "CONTRADICTED", False),
    ("CONTRADICTS", _scores(0.97, 0.02, 0.01), "SUPPORTED", False),
    ("SUPPORTS", _scores(0.08, 0.05, 0.87), "INSUFFICIENT_EVIDENCE", False),
    ("SUPPORTS", _scores(0.15, 0.75, 0.10), "INSUFFICIENT_EVIDENCE", False),
    ("SUPPORTS", _scores(0.35, 0.60, 0.05), "SUPPORTED", True),
])
def test_claim_evidence_routing_preserves_output_schema(tmp_path, draft_relation, scores, verdict, audited):
    claim, quote = "Treatment improves recovery.", "The study reported a treatment effect."
    client = VerificationClient([{"passage_id": 1, "relation": draft_relation, "excerpt_ids": [2]}], [1])
    scorer = FakeScorer({quote: scores})
    engine = _verification_engine(tmp_path, client, scorer, quote)

    result = engine.verify_claim("research", claim)

    assert scorer.pairs == [(quote, claim)]
    assert result["verdict"] == verdict
    assert bool(client.audits) is audited
    assert set(result) == {"status", "answer", "claim", "verdict", "evidence", "audit_trace", "claims"}
    trace = result["audit_trace"][0]
    assert trace["nli"] == scores
    assert trace["accepted"] is bool(result["evidence"])
    if result["evidence"]:
        assert result["evidence"][0] == {
            "reference": "papers:study", "title": "Study", "coverage": "full_text",
            "locator": "study.pdf#page=1", "relation": trace["relation"], "excerpt": quote,
        }
        assert result["claims"] == [{"kind": "verdict", "statement": claim, "citation": 1, "verdict": verdict}]


@pytest.mark.parametrize("audit_accepts", [True, False])
def test_recall_requires_audit_for_a_missed_literal_contradiction(tmp_path, audit_accepts):
    claim = "Treatment improves recovery."
    background = "The study enrolled new patients."
    contradiction = "Treatment delayed recovery."
    client = VerificationClient([], [1] if audit_accepts else [])
    scorer = FakeScorer({background: _scores(0.02, 0.97, 0.01), contradiction: _scores(0.01, 0.01, 0.98)})
    engine = _verification_engine(tmp_path, client, scorer, background, contradiction)

    result = engine.verify_claim("research", claim)

    assert scorer.pairs == [(background, claim), (contradiction, claim)]
    assert client.audits == [[{
        "id": 1, "passage_id": 1, "relation": "CONTRADICTS", "excerpt_ids": [3], "quote": contradiction,
    }]]
    assert result["audit_trace"][0]["accepted"] is audit_accepts
    if audit_accepts:
        assert result["verdict"] == "CONTRADICTED"
        assert result["evidence"][0]["excerpt"] == contradiction
    else:
        assert result["verdict"] == "INSUFFICIENT_EVIDENCE"
        assert result["evidence"] == []


def test_audit_receives_only_pending_ids_and_cannot_restore_dropped_evidence(tmp_path):
    claim = "Treatment improves recovery."
    supporting = "Treatment accelerated recovery."
    unrelated = "The treatment group was recruited first."
    ambiguous = "Recovery was consistent with a possible benefit."
    client = VerificationClient([
        {"passage_id": 1, "relation": "SUPPORTS", "excerpt_ids": [2]},
        {"passage_id": 1, "relation": "SUPPORTS", "excerpt_ids": [3]},
        {"passage_id": 1, "relation": "SUPPORTS", "excerpt_ids": [4]},
    ], [2, 3])
    scorer = FakeScorer({
        supporting: _scores(0.90, 0.09, 0.01),
        unrelated: _scores(0.02, 0.95, 0.03),
        ambiguous: _scores(0.42, 0.53, 0.05),
    })
    engine = _verification_engine(tmp_path, client, scorer, supporting, unrelated, ambiguous)

    result = engine.verify_claim("research", claim)

    assert [candidate["id"] for candidate in client.audits[0]] == [3]
    assert [item["accepted"] for item in result["audit_trace"]] == [True, False, True]
    assert [item["excerpt"] for item in result["evidence"]] == [supporting, ambiguous]


def test_multi_excerpt_draft_uses_an_exact_source_span_for_nli(tmp_path):
    claim = "Treatment improves recovery."
    sentences = (
        "Patients were assigned to two groups.",
        "Both groups received follow-up care.",
        "Treatment accelerated recovery.",
    )
    quote = " ".join(sentences)
    client = VerificationClient([{"passage_id": 1, "relation": "SUPPORTS", "excerpt_ids": [2, 4]}], [])
    scorer = FakeScorer({sentence: _scores(0.02, 0.96, 0.02) for sentence in sentences})
    scorer.scores_by_quote[quote] = _scores(0.92, 0.06, 0.02)
    engine = _verification_engine(tmp_path, client, scorer, *sentences)

    result = engine.verify_claim("research", claim)

    assert scorer.pairs == [(text, claim) for text in (quote, *sentences)]
    assert result["evidence"][0]["excerpt"] == quote
    assert client.audits == []


def test_fact_screen_combines_cosine_and_nli_and_keeps_plans_and_proposals(tmp_path):
    class EmbeddingClient:
        def embed(self, model, texts, *, cpu):
            assert len(texts) == 6
            return [[1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [0, 1]]

    retained_quote = "Treatment shortened recovery time."
    rejected_quote = "Patients were assigned to two groups."
    scorer = FakeScorer({
        retained_quote: _scores(0.92, 0.06, 0.02),
        rejected_quote: _scores(0.03, 0.93, 0.04),
    })
    claims = [
        ("fact", "El tratamiento aceleró la recuperación.", retained_quote),
        ("inference", "La intervención fue eficaz.", rejected_quote),
        ("fact", "Recovery took ten days.", "The paper is about sleep."),
        ("plan", "Run a replication.", retained_quote),
        ("proposal", "Consider a larger trial.", retained_quote),
    ]
    candidates = {
        "claims": [{"kind": kind, "statement": statement, "citation": index}
                   for index, (kind, statement, _) in enumerate(claims, 1)],
        "evidence": [{"excerpt": quote} for _, _, quote in claims],
    }
    engine = LocalResearch(Config(), tmp_path / "index.db", EmbeddingClient(), nli_scorer=scorer)

    result = engine._screen_facts(candidates)

    assert scorer.pairs == [(quote, statement) for _, statement, quote in claims[:2]]
    assert [(claim["kind"], claim["citation"]) for claim in result["claims"]] == [
        ("fact", 1), ("plan", 2), ("proposal", 3),
    ]


def test_verification_config_roundtrip(tmp_path):
    config = Config(nli_model="test/multilingual-nli", nli_device="auto", entail_accept=0.76,
                    contradict_accept=0.84, borderline_low=0.4, borderline_high=0.94)
    path = save_config(config, tmp_path)
    assert "[verification]" in path.read_text(encoding="utf-8")
    assert load_config(tmp_path) == config


def test_recall_scores_first_source_line(tmp_path):
    claim, quote = "A fact.", "A fact."
    client = VerificationClient([], [1])
    scorer = FakeScorer({quote: _scores(0.98, 0.01, 0.01)})
    engine = LocalResearch(Config(), tmp_path / "index.db", client, nli_scorer=scorer)
    hit = {"reference": "notes:a", "title": "Different title", "excerpt": quote}
    result = engine.verify_hits(claim, [hit])
    assert scorer.pairs == [(quote, claim)]
    assert result["verdict"] == "SUPPORTED"


@pytest.mark.parametrize("mode", ["cited", "library"])
def test_thesis_nli_does_not_veto_audited_support(tmp_path, mode):
    quote = "Treatment accelerated recovery."
    client = VerificationClient([{"passage_id": 1, "relation": "SUPPORTS", "excerpt_ids": [2]}], [1])
    engine = _verification_engine(tmp_path, client, FakeScorer({quote: _scores(0.01, 0.98, 0.01)}), quote)
    result = engine.verify_hits("Treatment improves recovery.", engine.search("x"), thesis_nli=mode)
    assert result["verdict"] == "SUPPORTED"
    assert len(client.audits) == 1


def test_thesis_cited_high_entailment_still_requires_audit(tmp_path):
    quote = "Treatment accelerated recovery."
    client = VerificationClient([{"passage_id": 1, "relation": "SUPPORTS", "excerpt_ids": [2]}], [])
    engine = _verification_engine(tmp_path, client, FakeScorer({quote: _scores(0.99, 0.005, 0.005)}), quote)
    result = engine.verify_hits("Treatment improves recovery.", engine.search("x"), thesis_nli="cited")
    assert result["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert len(client.audits) == 1


def test_thesis_nli_never_reverses_draft_relation(tmp_path):
    quote = "Treatment accelerated recovery."
    client = VerificationClient([{"passage_id": 1, "relation": "SUPPORTS", "excerpt_ids": [2]}], [1])
    engine = _verification_engine(tmp_path, client, FakeScorer({quote: _scores(0.01, 0.01, 0.98)}), quote)
    result = engine.verify_hits("Treatment improves recovery.", engine.search("x"), thesis_nli="library")
    assert result["verdict"] == "SUPPORTED"


def test_label_order_uses_model_metadata_for_both_class_orders():
    assert nli._label_order({0: "entailment", 1: "neutral", 2: "contradiction"}) == ["entailment", "neutral", "contradiction"]
    assert nli._label_order({"0": "contradiction", "1": "neutral", "2": "entailment"}) == ["contradiction", "neutral", "entailment"]

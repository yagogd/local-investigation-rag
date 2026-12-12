import importlib.util
import math
from pathlib import Path

import pytest

from research_rag.config import Config, load_config, save_config
from research_rag.evaluation import abstention_metrics, selective_metrics, evaluate_retrieval
from research_rag.local import LocalResearch
from research_rag.retrieval import anchor_signals


def test_selective_metrics_known_prefix_risk():
    cases = [{"confidence": score, "candidate_correct": correct, "expected_references": ["a"]}
             for score, correct in [(0.9, True), (0.8, False), (0.7, True)]]
    metrics = selective_metrics(cases)
    assert metrics["aurc"] == pytest.approx((0 + 1/2 + 1/3)/3)
    assert metrics["risk_at_coverage"]["0.8"] == pytest.approx(1/3)
    assert abstention_metrics([True, False, False], [True, True, False]) == {
        "precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_debug_signals_survive_abstention():
    result = evaluate_retrieval(lambda q: {"results": [], "trace": [{"reference": "x"}],
        "signals": {"max_dense_similarity": 0.7}, "confidence": 0.3},
        [{"query": "q", "expected_references": ["x"]}], 1)
    assert result["cases"][0]["signals"]["max_dense_similarity"] == 0.7
    assert result["cases"][0]["candidate_correct"]
    assert result["abstention"]["precision"] == 0


def test_model_and_config_round_trip(tmp_path):
    model = {"bias": -1.0, "threshold": 0.4, "weights": {"anchor_match_ratio": 2.0}}
    config = Config(abstain_model=model)
    save_config(config, tmp_path)
    config = load_config(tmp_path)
    assert config.abstain_model == model
    research = object.__new__(LocalResearch)
    research.config = config
    assert research.confidence({"anchor_match_ratio": 1}) == pytest.approx(1 / (1 + math.exp(-1)))
    config.abstain_model = {}
    assert research.confidence({}) is None


def test_anchor_variants_and_specific_entities():
    assert anchor_signals("How does IA work?", ["AI system"])[0] == 1
    assert anchor_signals("Study Caf?", ["cafe"])[0] == 1
    assert anchor_signals("Study Modelling", ["modeling"])[0] == 1
    assert anchor_signals("Study Zorblax Qwerton", ["other text"])[1] is not None
    assert anchor_signals("Study ABC123456", ["other text"])[1] == "ABC123456"


def test_calibration_rejects_frozen_paths():
    path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_abstention.py"
    spec = importlib.util.spec_from_file_location("calibration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for path in ("benchmarks/retrieval-holdout.json", "benchmarks/corpus-c/questions.json"):
        with pytest.raises(ValueError, match="Frozen"):
            module.dev_path(path)


def test_channel_signal_extraction():
    research = object.__new__(LocalResearch)
    ranked = [{"reference": "a", "word_offset": 0, "rerank_score": 0.8}]
    details = {("a", 0): {"channel_scores": {"vector": 0.9, "bm25": 3.0},
                          "channel_details": [{"channel": "vector", "rank": 1},
                                              {"channel": "bm25", "rank": 1}]},
               ("b", 0): {"channel_scores": {"bm25": 2.0}, "channel_details": []}}
    signals = research._confidence_signals(ranked, details, 0.5)
    assert signals == {"max_rerank_score": 0.8, "max_dense_similarity": 0.9,
                       "bm25_top_score": 3.0, "bm25_margin": 1.0,
                       "channels_agreeing_top1": 2, "anchor_match_ratio": 0.5}


def test_scaled_model_and_old_model():
    research = object.__new__(LocalResearch)
    research.config = Config(abstain_model={"bias": 0, "weights": {"bm25_top_score": 2},
        "scale": {"bm25_top_score": {"mean": 20, "std": 10}}})
    assert research.confidence({"bm25_top_score": 30}) == pytest.approx(1 / (1 + math.exp(-2)))
    research.config.abstain_model.pop("scale")
    assert research.confidence({"bm25_top_score": 1}) == pytest.approx(1 / (1 + math.exp(-2)))


def test_calibration_threshold_scaling_and_pooled_pairs(tmp_path, monkeypatch, capsys):
    import json
    import sys
    import tomllib
    import numpy as np

    path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_abstention.py"
    spec = importlib.util.spec_from_file_location("calibration_pooled", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows, selected = module.threshold_table(np.array([0.1, 0.4, 0.7, 0.9]),
                                            np.array([0, 0, 1, 1]), 0)
    assert selected == pytest.approx((0.7, 0.5, 1, 0))
    mean, std = module.scale_fit(np.array([[10., 4.], [30., 4.]]))
    assert mean == pytest.approx([20, 4])
    assert std == pytest.approx([10, 1])
    pairs = []
    for i in range(2):
        dataset = tmp_path / f"dev{i}.json"
        evaluation = tmp_path / f"eval{i}.json"
        cases = [{"query": f"{i}-{j}", "expected_references": ["x"] if j >= 2 else [],
                  "signals": {"max_rerank_score": 0.1 + j * 0.2, "bm25_top_score": 10 + j * 20}}
                 for j in range(4)]
        dataset.write_text(json.dumps({"cases": cases}), encoding="utf-8")
        evaluation.write_text(json.dumps({"cases": cases}), encoding="utf-8")
        pairs.extend(["--pair", f"{evaluation}:{dataset}"])
    monkeypatch.setattr(module, "dev_path", lambda p: Path(p))
    monkeypatch.setattr(sys, "argv", ["calibrate", *pairs, "--feature", "bm25_top_score", "--folds", "2", "--max-fpr", "0"])
    module.main()
    output = capsys.readouterr().out
    model = tomllib.loads(output)["retrieval"]["abstain_model"]
    assert list(model["weights"]) == ["bm25_top_score"]
    assert model["scale"]["bm25_top_score"]["mean"] == 40
    assert "answerable_recall" in output and "max_rerank_score floor" in output
    assert "# n=8" in output


def test_preset_levels_custom_and_disabled_reranker(capsys):
    from types import SimpleNamespace
    research = object.__new__(LocalResearch)
    custom = {"bias": 1, "weights": {}}
    research.config = Config(abstain_model=custom)
    research.reranker = SimpleNamespace(enabled=True)
    assert research._abstain_model() == custom
    assert research._abstain_model("custom") == custom
    assert research._abstain_model("off") == {}
    models = [research._abstain_model(level) for level in ("strict", "balanced", "lenient")]
    assert models[0]["threshold"] > models[1]["threshold"] > models[2]["threshold"]
    assert models[0]["weights"] == models[1]["weights"] == models[2]["weights"]
    research.reranker = SimpleNamespace(enabled=False)
    assert research._abstain_model("strict") == {}
    assert research._abstain_model("strict") == {}
    assert capsys.readouterr().err.count("abstention presets require a reranker") <= 1


def test_emit_presets_synthetic(tmp_path, monkeypatch):
    import json
    import sys
    path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_abstention.py"
    spec = importlib.util.spec_from_file_location("calibration_emit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = [{"query": str(i), "expected_references": ["x"] if i >= 4 else [],
              "signals": {"max_rerank_score": i / 8}} for i in range(8)]
    dataset, evaluation, output = (tmp_path / name for name in ("dev.json", "eval.json", "presets.json"))
    for path in (dataset, evaluation):
        path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    monkeypatch.setattr(module, "dev_path", lambda p: Path(p))
    monkeypatch.setattr(sys, "argv", ["calibrate", "--pair", f"{evaluation}:{dataset}", "--folds", "2", "--emit-presets", str(output)])
    module.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["provenance"]["n"] == 8
    assert set(result["presets"]) == {"strict", "balanced", "lenient"}
    assert "max_rerank_score" in result["model"]["weights"]

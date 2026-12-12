"""ONNX CPU backend: selection, score parity, export and config, all with fakes."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from research_rag import cli, nli, onnx_support, rerank
from research_rag.config import Config, load_config, save_config
from research_rag.rerank import CrossEncoderReranker, OnnxReranker


# --------------------------------------------------------------------- fakes
class FakeTokenizer:
    def __call__(self, queries, documents=None, **options):
        return {"input_ids": [[1] for _ in queries], "attention_mask": [[1] for _ in queries]}


class FakeSession:
    def __init__(self, logits, labels=None):
        self.logits = logits
        self.labels = labels
        self.closed = False

    def run(self, inputs):
        return self.logits

    def close(self):
        self.closed = True


class RawPredictor:
    """Minimal stand-in for the PyTorch CrossEncoder predictor."""

    def __init__(self, raw):
        self.raw = raw

    def predict(self, pairs, batch_size, show_progress_bar, **options):
        return self.raw


# ------------------------------------------------------------ backend matrix
@pytest.mark.parametrize(("requested", "onnx_ok", "model_ok", "torch_ok", "expected"), [
    ("auto", True, True, True, "onnx"),
    ("auto", True, False, True, "torch"),
    ("auto", False, True, True, "torch"),
    ("auto", True, True, False, "onnx"),
    ("auto", False, False, False, "none"),
    ("torch", True, True, True, "torch"),
    ("torch", False, False, False, "none"),
    ("onnx", True, True, False, "onnx"),
    ("onnx", True, False, True, "torch"),
    ("onnx", False, False, True, "torch"),
    ("onnx", False, False, False, "none"),
])
def test_backend_selection_matrix(requested, onnx_ok, model_ok, torch_ok, expected):
    assert onnx_support.choose_backend(
        requested, onnx_ok=onnx_ok, model_ok=model_ok, torch_ok=torch_ok
    ) == expected


def test_default_threads_are_capped(monkeypatch):
    monkeypatch.setattr(onnx_support.os, "cpu_count", lambda: 16)
    assert onnx_support.default_onnx_threads() == 4
    monkeypatch.setattr(onnx_support.os, "cpu_count", lambda: 2)
    assert onnx_support.default_onnx_threads() == 2
    assert onnx_support.resolve_threads(0) == 2
    assert onnx_support.resolve_threads("3") == 3


# --------------------------------------------------------------- score parity
def test_onnx_reranker_scores_match_the_torch_path(monkeypatch):
    logits = [[2.0], [-1.0], [0.0]]
    pairs = [("q", "a"), ("q", "b"), ("q", "c")]
    onnx_scores = OnnxReranker(
        "m", session=FakeSession(logits), tokenizer=FakeTokenizer()
    ).score("q", ["a", "b", "c"])

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        nn=SimpleNamespace(Identity=lambda: object()),
    ))
    torch_scores = CrossEncoderReranker("m", device="cpu")._predict(
        RawPredictor([row[0] for row in logits]), pairs
    )

    assert onnx_scores == pytest.approx(torch_scores)


def test_nli_postprocessing_matches_a_softmax_over_identical_logits():
    logits = [[0.5, -1.0, 2.0], [3.0, 0.0, -2.0]]
    labels = ["neutral", "contradiction", "entailment"]

    rows = nli._nli_logits_to_scores(logits, labels)

    for row, expected in zip(rows, logits, strict=True):
        exps = np.exp(np.asarray(expected) - max(expected))
        expected_probs = exps / exps.sum()
        assert list(row) == labels
        assert list(row.values()) == pytest.approx(expected_probs.tolist())
        assert math.isclose(sum(row.values()), 1.0)


class FakeNliTokenizer:
    def num_special_tokens_to_add(self, pair):
        return 3

    def __call__(self, texts, hypotheses=None, **options):
        if hypotheses is None:
            if options.get("return_offsets_mapping"):
                return {"offset_mapping": [[(i, i + 1) for i in range(len(t))] for t in texts]}
            return {"input_ids": [[0] * len(t) for t in texts]}
        return {"input_ids": [[1] for _ in texts], "attention_mask": [[1] for _ in texts]}


def test_onnx_nli_scores_maps_softmax_to_metadata_labels():
    labels = ["entailment", "neutral", "contradiction"]
    session = FakeSession([[0.0, 0.0, 3.0]], labels=labels)
    scorer = nli.OnnxNliScorer("m", session=session, tokenizer=FakeNliTokenizer())

    assert scorer.score([("premise", "hypothesis")])[0]["contradiction"] > 0.9
    scorer.close()
    assert session.closed


# ---------------------------------------------------------------- export path
def test_export_model_writes_metadata_with_mocked_optimum(tmp_path, monkeypatch):
    def fake_export(model, directory):
        (directory / onnx_support.ONNX_FILENAME).write_bytes(b"onnx")
        return {"labels": ["entailment", "neutral", "contradiction"], "opset": 17}

    def fake_quantize(source, destination):
        assert source.name == onnx_support.ONNX_FILENAME
        destination.write_bytes(b"int8")

    monkeypatch.setattr(onnx_support, "_run_optimum_export", fake_export)
    monkeypatch.setattr(onnx_support, "_quantize_dynamic_int8", fake_quantize)

    metadata = onnx_support.export_model("org/model", quantize="int8", output_dir=tmp_path)

    assert metadata["source"] == "org/model"
    assert metadata["opset"] == 17
    assert metadata["quantized"] is True
    assert metadata["file"] == onnx_support.QUANTIZED_FILENAME
    assert metadata["labels"] == ["entailment", "neutral", "contradiction"]
    assert (tmp_path / onnx_support.QUANTIZED_FILENAME).is_file()
    on_disk = json.loads((tmp_path / onnx_support.METADATA_FILENAME).read_text(encoding="utf-8"))
    assert on_disk["created"] and on_disk["quantized"] is True


def test_export_model_without_quantization_keeps_float_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        onnx_support, "_run_optimum_export",
        lambda model, directory: {"labels": None, "opset": 15},
    )
    metadata = onnx_support.export_model("org/model", output_dir=tmp_path)
    assert metadata["file"] == onnx_support.ONNX_FILENAME
    assert metadata["quantized"] is False


def test_export_command_passes_model_and_quantization(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_export(name, quantize=None):
        calls.append((name, quantize))
        return {"source": name, "file": "model-int8.onnx", "opset": 17, "quantized": True}

    monkeypatch.setattr(onnx_support, "export_model", fake_export)

    result = CliRunner().invoke(cli.app, ["export-onnx", "--model", "reranker", "--quantize", "int8"])

    assert result.exit_code == 0, result.output
    assert calls == [(cli.DEFAULT_RERANKER_MODEL, "int8")]

    calls.clear()
    result = CliRunner().invoke(cli.app, ["export-onnx", "--model", "nli"])
    assert result.exit_code == 0, result.output
    assert calls == [(cli.DEFAULT_NLI_MODEL, None)]


def test_export_command_rejects_invalid_arguments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    assert runner.invoke(cli.app, ["export-onnx", "--model", "other"]).exit_code != 0
    assert runner.invoke(
        cli.app, ["export-onnx", "--model", "reranker", "--quantize", "int4"]
    ).exit_code != 0


# ----------------------------------------------------- loader selection/cache
def test_load_reranker_selects_and_shares_the_onnx_backend(monkeypatch):
    monkeypatch.delenv(rerank.ENV_RERANKER, raising=False)
    monkeypatch.setattr(rerank, "_CACHE", {})
    monkeypatch.setattr(rerank, "onnxruntime_available", lambda: True)
    monkeypatch.setattr(rerank, "find_model_file", lambda name: Path("model.onnx"))
    config = Config(reranker="org/model", reranker_backend="onnx", rerank_threads=2)

    first = rerank.load_reranker(config)
    second = rerank.load_reranker(config)

    assert isinstance(first, OnnxReranker)
    assert first is second


def test_load_nli_selects_and_shares_the_onnx_backend(monkeypatch):
    monkeypatch.delenv(nli.ENV_NLI, raising=False)
    monkeypatch.setattr(nli, "_CACHE", {})
    monkeypatch.setattr(nli, "onnxruntime_available", lambda: True)
    monkeypatch.setattr(nli, "find_model_file", lambda name: Path("model.onnx"))
    config = Config(nli_model="org/nli", nli_backend="onnx", nli_threads=2)

    first = nli.load_nli_scorer(config)
    second = nli.load_nli_scorer(config)

    assert isinstance(first, nli.OnnxNliScorer)
    assert first is second


def test_onnx_config_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Config(reranker="none", reranker_backend="onnx", rerank_threads=2,
                    nli_backend="onnx", nli_threads=3)
    save_config(config)
    loaded = load_config()
    assert loaded.reranker_backend == "onnx"
    assert loaded.rerank_threads == 2
    assert loaded.nli_backend == "onnx"
    assert loaded.nli_threads == 3

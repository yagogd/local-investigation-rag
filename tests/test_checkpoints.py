import json
from unittest.mock import Mock

from typer.testing import CliRunner

from research_rag import cli
from research_rag.backends.base import BackendError
from research_rag.config import Config, save_config


def test_resume_keeps_duplicate_questions_distinct_and_invalidates_changed_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Config(backend_type="ollama")
    save_config(config)
    case = {"query": "Unknown?", "expected_references": []}
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case, case]))
    engine = Mock(config=config)
    engine.client.models.return_value = {config.chat_model: "v1"}
    engine._store_meta.return_value = {"indexed_at": "today"}
    engine.store.reference_hashes.return_value = {}
    monkeypatch.setattr(cli, "LocalResearch", lambda *args: engine)
    runner = CliRunner()
    args = ["evaluate", str(path), "--answers", "--resume"]
    empty = {"status": "no_evidence", "answer": None, "claims": [], "evidence": []}
    engine.ask.side_effect = [empty, BackendError("interrupted")]
    first = runner.invoke(cli.app, args)
    assert first.exit_code == 1 and "interrupted" in first.output
    assert len(list((tmp_path / ".research-rag/evaluations").glob("*/*.json"))) == 1
    engine.ask.side_effect = None
    engine.ask.return_value = empty

    def run(reused):
        engine.ask.reset_mock()
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 0, result.output
        report = json.loads(result.output)
        assert report["passed"] == 2
        assert report["checkpoints"] == {"reused": reused, "generated": 2 - reused}
        assert engine.ask.call_count == 2 - reused

    run(1)
    run(2)
    engine.client.models.return_value = {config.chat_model: "v2"}
    run(0)
    engine.store.reference_hashes.return_value = {"notes:a": {"hashes": ["new"]}}
    run(0)
    monkeypatch.setenv("RESEARCH_RAG_RERANKER", "changed")
    run(0)
    path.write_text(json.dumps([case, {**case, "query": "Another?"}]))
    run(0)
    engine.ask.reset_mock()
    assert runner.invoke(cli.app, args[:-1]).exit_code == 0
    assert engine.ask.call_count == 2


def test_resume_requires_answer_mode():
    result = CliRunner().invoke(cli.app, ["evaluate", "irrelevant.json", "--resume"])
    assert result.exit_code == 1 and "--resume requires --answers" in result.output

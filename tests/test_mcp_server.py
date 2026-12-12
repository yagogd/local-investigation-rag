import asyncio
import builtins
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from typer.testing import CliRunner

from research_rag import cli, mcp_server
from research_rag.backends.base import BackendError
from research_rag.chunking import PAGE_BREAK
from research_rag.config import Config, local_store_path, save_config
from research_rag.local import LocalResearch
from research_rag.models import SourceType
from research_rag.normalize import build_document


@pytest.fixture
def worker():
    with ThreadPoolExecutor(max_workers=1) as executor:
        yield executor


@pytest.fixture
def fake_research():
    backend = create_autospec(LocalResearch, instance=True)
    backend.config = Config(workspace="library")
    return backend


def test_search_passes_filter_and_preserves_citable_excerpt(fake_research, worker):
    quote = "Measurements were repeated. " * 120
    fake_research.search_expanded.return_value = [{
        "reference": "papers:study.pdf", "title": "Study", "section": "Results", "page": 3,
        "word_offset": 11, "locator": "file:///papers/study.pdf#page=3",
        "excerpt": "Study — Results\n" + quote, "score": 0.21, "rerank_score": 0.82,
    }]
    tools = mcp_server.ResearchTools(fake_research, worker)
    result = asyncio.run(tools.search("repeated measurements", 2, SourceType.PAPERS))

    fake_research.refresh_index.assert_called_once_with()
    fake_research.search_expanded.assert_called_once_with("repeated measurements", limit=2, source_type="papers")
    assert result["status"] == "retrieved"
    assert result["references"][0]["reference"] == "papers:study.pdf"
    hit, = result["evidence"]
    assert hit == {
        **fake_research.search_expanded.return_value[0],
        "excerpt": quote[:1600],
        "excerpt_truncated": True,
    }


def test_answer_tools_keep_backend_citations_and_abstention(fake_research, worker):
    evidence = [{"reference": "notes:study.md", "excerpt": "The samples were randomized."}]
    answer = {"status": "retrieved", "answer": "Samples were randomized. [1]",
              "claims": [{"citation": 1}], "evidence": evidence}
    abstention = {"status": "no_evidence", "answer": None, "evidence": [], "claims": [],
                  "verdict": "INSUFFICIENT_EVIDENCE"}
    fake_research.ask.return_value = answer
    fake_research.verify_claim.return_value = abstention
    fake_research.literature.return_value = {**answer, "rows": [{"method": "Randomized samples. [1]"}]}
    tools = mcp_server.ResearchTools(fake_research, worker)

    asked = asyncio.run(tools.ask("How were the samples selected?", SourceType.NOTES))
    assert {key: value for key, value in asked.items() if key != "references"} == answer
    assert asked["references"][0]["reference"] == "notes:study.md"
    verified = asyncio.run(tools.verify_claim("The study used blinding."))
    assert verified == {**abstention, "references": []}
    synthesised = asyncio.run(tools.literature("sampling"))
    assert {key: value for key, value in synthesised.items() if key != "references"} == (
        fake_research.literature.return_value
    )
    assert synthesised["references"][0]["reference"] == "notes:study.md"
    fake_research.ask.assert_called_once_with("library", "How were the samples selected?", source_type="notes")
    fake_research.verify_claim.assert_called_once_with("library", "The study used blinding.")
    fake_research.literature.assert_called_once_with("sampling")


def test_comparison_keeps_citations_without_debug_payload(fake_research, worker):
    fake_research.deep_research.return_value = {
        "answer": "Comparison [1]", "rows": [{"title": "Method"}],
        "evidence": [{"reference": "papers:a.pdf", "excerpt": "Literal excerpt."}],
        "trace": {"raw": "a" * 65536}, "passages": ["b" * 65536],
    }
    tools = mcp_server.ResearchTools(fake_research, worker)
    result = asyncio.run(tools.deep_research("Compare methods"))
    assert result["rows"] and result["references"][0]["reference"] == "papers:a.pdf"
    assert "trace" not in result and "passages" not in result


def test_bounds_and_tool_deadline(fake_research, worker, monkeypatch):
    tools = mcp_server.ResearchTools(fake_research, worker)
    with pytest.raises(ValueError, match="limit"):
        asyncio.run(tools.search("query", 25))
    with pytest.raises(ValueError, match="question"):
        asyncio.run(tools.ask(" "))
    fake_research.refresh_index.assert_not_called()

    fake_research.ask.return_value = {"answer": "á" * (64 * 1024)}
    with pytest.raises(BackendError, match="64 KiB"):
        asyncio.run(tools.ask("query"))

    release = Event()
    fake_research.search_expanded.side_effect = lambda *a, **kw: release.wait()
    monkeypatch.setattr(mcp_server, "_SEARCH_TIMEOUT", 0.02)
    try:
        with pytest.raises(BackendError, match="tool deadline exceeded"):
            asyncio.run(tools.search("query"))
    finally:
        release.set()

    fake_research.status.return_value = {"indexed": True}
    assert asyncio.run(tools.status()) == {"indexed": True}


class FakeEmbeddingClient:
    def __init__(self, config):
        self.config = config
        self.embedded = []

    def models(self):
        return {self.config.embedding_model: "fake-digest"}

    def embed(self, model, texts, *, cpu):
        self.embedded.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    def chat(self, model, system, prompt, schema):
        return {"queries": []}


@pytest.fixture
def indexed_library(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_RAG_RERANKER", "none")
    config = Config(backend_type="ollama", notes_path=tmp_path / "notes",
                    papers_path=tmp_path / "papers", reranker="none")
    index = local_store_path(tmp_path)
    client = FakeEmbeddingClient(config)
    notes = build_document(
        source_type=SourceType.NOTES, source_key="studies/plan %25.md", title="Study plan",
        body=("# Recruitment\n\n" + "Participants were recruited from community centres. " * 12
              + "\n\n# Calibration\n\n" + "Calibration used a certified reference instrument. " * 12
              + "\n\n# Analysis\n\n" + "Analysis used a preregistered protocol. " * 12),
        metadata={"coverage": "full_text"},
    )
    paper = build_document(
        source_type=SourceType.PAPERS, source_key="report.pdf", title="Report",
        body=("Methods\n" + "Calibration data came from a quarterly survey. " * 12
              + f"\n{PAGE_BREAK}\nResults\n" + "The survey measured test variation. " * 12),
    )
    LocalResearch(config, index, client).sync([notes, paper])
    return LocalResearch(config, index, client), client, paper


def test_context_source_pagination_and_external_sync(indexed_library, worker, monkeypatch):
    research, client, paper = indexed_library
    tools = mcp_server.ResearchTools(research, worker)
    monkeypatch.setattr(mcp_server, "_PAGE_SIZE", 1)
    source_page = asyncio.run(tools.list_sources())
    assert source_page["next_offset"] == 1
    assert asyncio.run(tools.list_sources(offset=1))["sources"][0]["source_type"] == "papers"
    source, = source_page["sources"]

    outline = asyncio.run(tools.get_document_outline(source["reference"]))
    assert outline["sections"][0]["section"] == "Recruitment"
    middle = asyncio.run(tools.get_document_outline(source["reference"], offset=outline["next_offset"]))
    assert middle["sections"][0]["section"] == "Calibration"
    context = asyncio.run(tools.get_passage(source["reference"], middle["sections"][0]["word_offset"]))
    assert context["passage"]["section"] == "Calibration"
    assert context["passage"]["excerpt"].startswith("# Calibration")
    assert context["previous"]["section"] == "Recruitment"
    assert context["next"]["section"] == "Analysis"
    with pytest.raises(BackendError, match="No passage"):
        asyncio.run(tools.get_passage(source["reference"], 99999))

    paper_first = asyncio.run(tools.get_document_outline("papers:report.pdf"))
    assert paper_first["sections"][0]["page"] == 1
    paper_second = asyncio.run(tools.get_document_outline("papers:report.pdf", offset=1))
    assert paper_second["sections"][0]["page"] == 2
    assert paper_second["sections"][0]["locator"].endswith("#page=2")

    LocalResearch(research.config, research.store.path, client).sync([paper])
    assert asyncio.run(tools.list_sources(SourceType.NOTES)) == {"sources": [], "next_offset": None}


def test_ask_respects_filter_for_explicit_zotero_reference(indexed_library, worker, monkeypatch):
    research, _, _ = indexed_library
    lookup = create_autospec(research._reference_passages)
    monkeypatch.setattr(research, "_reference_passages", lookup)
    tools = mcp_server.ResearchTools(research, worker)
    result = asyncio.run(tools.ask("What was measured in zotero:ABCD1234?", SourceType.NOTES))
    assert result["status"] == "no_evidence"
    lookup.assert_not_called()


def test_mcp_sdk_roundtrip(indexed_library, worker):
    pytest.importorskip("mcp")
    research, client, _ = indexed_library
    server = mcp_server.create_server(mcp_server.ResearchTools(research, worker))
    try:
        from mcp import Client
    except ImportError:
        from mcp.shared.memory import create_connected_server_and_client_session

        connection = create_connected_server_and_client_session(server._mcp_server)
    else:
        connection = Client(server)

    def tool_payload(result):
        assert not result.model_dump(by_alias=True).get("isError"), result.content
        return json.loads(result.content[0].text)

    async def exercise():
        async with connection as session:
            listings = (await session.list_tools()).tools
            assert {tool.name for tool in listings} == {
                "search", "ask", "deep_research", "verify_claim", "literature", "cite", "status",
                "get_passage", "get_document_outline", "list_sources", "graph_neighbors",
            }
            assert "literal" in next(tool.description for tool in listings if tool.name == "search")
            result = await session.call_tool("search", {"query": "calibration", "source_type": "notes"})
            hit, = tool_payload(result)["evidence"]
            assert hit["reference"] == "notes:studies/plan %25.md"
            assert "certified reference instrument" in hit["excerpt"]
            assert hit["section"] == "Calibration"
            assert "calibration" in client.embedded

            error = await session.call_tool("get_document_outline", {"reference": "notes:missing.md"})
            assert error.model_dump(by_alias=True)["isError"]
            assert "No indexed document" in error.content[0].text
            resources = await session.list_resources()
            status_uri = str(resources.resources[0].uri)
            assert status_uri == "research-rag://status"
            status = await session.read_resource(status_uri)
            assert json.loads(status.contents[0].text)["indexed"] is True
            result = await session.call_tool("list_sources", {"source_type": "notes"})
            uri = tool_payload(result)["sources"][0]["resource_uri"]
            outline = await session.read_resource(uri)
            assert json.loads(outline.contents[0].text)["reference"] == hit["reference"]

    asyncio.run(exercise())


def test_cli_missing_extra_has_an_install_hint(monkeypatch):
    real_import = builtins.__import__

    def without_mcp(name, *args, **kwargs):
        if name == "mcp.server.fastmcp":
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_mcp)
    result = CliRunner().invoke(cli.app, ["mcp"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "pip install 'research-rag[mcp]'" in result.stderr


def test_cli_selects_project_from_another_working_directory(tmp_path, monkeypatch):
    project = tmp_path / "research project"
    project.mkdir()
    save_config(Config(backend_type="ollama", notes_path=Path("library")), project)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp_server, "_load_sdk", lambda: None)
    observed = {}

    def fake_server(tools):
        observed["research"] = tools.research
        return SimpleNamespace(run=lambda *, transport: observed.update(transport=transport))

    monkeypatch.setattr(mcp_server, "create_server", fake_server)
    result = CliRunner().invoke(cli.app, ["mcp", "--project", str(project)])
    assert result.exit_code == 0, result.output
    assert observed["transport"] == "stdio"
    assert observed["research"].store.path == local_store_path(project)
    assert observed["research"].config.notes_path == project / "library"
    assert Path.cwd() == tmp_path


def test_abstention_overrides_reach_mcp_tools(fake_research, worker):
    fake_research.search_expanded.return_value = []
    fake_research.ask.return_value = {"evidence": []}
    tools = mcp_server.ResearchTools(fake_research, worker)
    asyncio.run(tools.search("query", abstention="strict"))
    asyncio.run(tools.ask("question", abstention="off"))
    fake_research.search_expanded.assert_called_once_with("query", limit=5, source_type=None, abstention="strict")
    fake_research.ask.assert_called_once_with("library", "question", source_type=None, abstention="off")


def test_cli_abstention_overrides(monkeypatch):
    from unittest.mock import Mock
    backend = Mock(spec=LocalResearch)
    backend.ask.return_value = {"evidence": []}
    backend.verify_claim.return_value = {"evidence": []}
    monkeypatch.setattr(cli, "_run_research_command", lambda fn, _: fn(backend, "library"))
    runner = CliRunner()
    for command, method in (("ask", backend.ask), ("verify", backend.verify_claim)):
        result = runner.invoke(cli.app, [command, "question", "--abstention", "strict"])
        assert result.exit_code == 0, result.exception
        method.assert_called_once_with("library", "question", abstention="strict")
    result = runner.invoke(cli.app, ["search", "question", "--abstention", "invalid"])
    assert result.exit_code != 0

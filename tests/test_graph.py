"""Tests for the deterministic sync-time knowledge graph."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from typer.testing import CliRunner

from research_rag import cli, mcp_server
from research_rag.config import Config, local_store_path, save_config
from research_rag.graph import build_edges, graph_neighbors
from research_rag.local import LocalResearch
from research_rag.models import Document, SourceType
from research_rag.normalize import build_document
from research_rag.store import SCHEMA_VERSION, IndexStore


class _Client:
    """Small deterministic embedder; no model is loaded."""

    def models(self):
        return {"bge-m3:latest": "digest-1"}

    def embed(self, model, texts, *, cpu=False):
        return [
            [float("alpha" in text.casefold()), float("drift" in text.casefold()),
             float("garden" in text.casefold()), float("beta" in text.casefold()), 0.01]
            for text in texts
        ]

    def chat(self, model, system, prompt, schema):
        return {"queries": []}


def _doc(key: str, body: str, *, source=SourceType.CODE, title: str | None = None,
         **metadata) -> Document:
    return build_document(
        source_type=source, source_key=key, title=title or key, body=body, metadata=metadata,
    )


def _pair(edges, source, target, kind):
    return [edge for edge in edges
            if edge["src"] == source and edge["dst"] == target and edge["kind"] == kind]


def test_paper_citations_match_title_doi_arxiv_and_strict_fuzzy_title():
    source = _doc(
        "citing.pdf",
        "Methods\nWe compare against prior work.\n\nReferences\n"
        "[1] A. Author. Some Other Work. 2020. doi:10.1234/abc.\n"
        "[2] B. Author. Exact Title Mentioned Here. 2018.\n"
        "[3] C. Author. Robust Detectlon of Concept Drift. 2019.\n"
        "[4] D. Author. Another Different Work. arXiv:2101.12345.\n",
        source=SourceType.PAPERS, title="A Citing Paper",
    )
    by_doi = _doc("by-doi.pdf", "", source=SourceType.PAPERS,
                  title="Quantum Widget Calibration", doi="10.1234/abc")
    by_title = _doc("by-title.pdf", "", source=SourceType.PAPERS,
                    title="Exact Title Mentioned Here")
    fuzzy = _doc("fuzzy.pdf", "", source=SourceType.PAPERS,
                 title="Robust Detection of Concept Drift")
    by_arxiv = _doc("by-arxiv.pdf", "", source=SourceType.PAPERS,
                    title="Magnetic Lattice Study", arxiv="2101.12345")
    unrelated = _doc("unrelated.pdf", "", source=SourceType.PAPERS,
                     title="Unrelated Work Not Cited")

    edges = build_edges([source, by_doi, by_title, fuzzy, by_arxiv, unrelated])

    assert _pair(edges, "papers:citing.pdf", "papers:by-doi.pdf", "cites")
    assert _pair(edges, "papers:citing.pdf", "papers:by-title.pdf", "cites")
    assert _pair(edges, "papers:citing.pdf", "papers:fuzzy.pdf", "cites")
    assert _pair(edges, "papers:citing.pdf", "papers:by-arxiv.pdf", "cites")
    assert not _pair(edges, "papers:citing.pdf", "papers:unrelated.pdf", "cites")


def test_code_mentions_bibtex_cite_doi_arxiv_title_and_author_year():
    paper = _doc("target.pdf", "", source=SourceType.PAPERS,
                 title="Graph Neural Networks for Retrieval",
                 doi="10.5555/xyz", arxiv="2201.01234", year="2021", authors=["Ada Lovelace"])
    bib = _doc("refs/library.bib",
               "@article{lovelace2021,\n title={Graph Neural Networks for Retrieval},\n"
               " doi={10.5555/xyz}\n}\n")
    cite = _doc("src/cite.py", 'CITATION = r"\\cite{lovelace2021}"\n')
    author_year = _doc("src/author.md", "This follows Lovelace (2021).\n")
    direct = _doc("src/direct.md",
                  "We use 10.5555/xyz and arXiv:2201.01234 for the method.\n")
    title = _doc("src/title.md", "Implements Graph Neural Networks for Retrieval.\n")

    edges = build_edges([paper, bib, cite, author_year, direct, title])

    for source in ("code:src/cite.py", "code:src/author.md", "code:src/direct.md",
                   "code:src/title.md"):
        assert _pair(edges, source, "papers:target.pdf", "mentions")
    assert not _pair(edges, "code:refs/library.bib", "papers:target.pdf", "mentions")


def test_python_imports_link_project_files():
    package = _doc("pkg/__init__.py", "VERSION = 1\n")
    model = _doc("pkg/model.py", "class Model:\n    pass\n")
    util = _doc("pkg/util.py", "def helper():\n    return 1\n")
    train = _doc("pkg/train.py",
                 "from . import model\nfrom pkg.util import helper\nimport pkg.model\n")

    edges = build_edges([package, model, util, train])

    assert _pair(edges, "code:pkg/train.py", "code:pkg/model.py", "imports")
    assert _pair(edges, "code:pkg/train.py", "code:pkg/util.py", "imports")


def test_notes_wikilinks_relative_links_latex_cite_and_include():
    paper = _doc("target.pdf", "", source=SourceType.PAPERS,
                 title="Graph Neural Networks for Retrieval", year="2021",
                 authors=["Ada Lovelace"])
    bib = _doc("refs/library.bib",
               "@article{lovelace2021, title={Graph Neural Networks for Retrieval}}\n")
    index = _doc("vault/index.md",
                 "# Index\n\n[[Other Note]]\n\nSee [details](sub/other.md).\n\n"
                 "\\cite{lovelace2021}\n",
                 source=SourceType.NOTES, title="Index")
    other = _doc("vault/other note.md", "# Other Note\n\nBody.\n",
                 source=SourceType.NOTES, title="Other Note")
    nested = _doc("vault/sub/other.md", "# Nested\n\nBody.\n",
                  source=SourceType.NOTES, title="Nested")
    main = _doc("thesis/main.tex",
                "\\documentclass{article}\n\\input{chapters/intro}\n\\cite{lovelace2021}\n")
    intro = _doc("thesis/chapters/intro.tex", "Intro text.\n")

    edges = build_edges([paper, bib, index, other, nested, main, intro])

    assert _pair(edges, "notes:vault/index.md", "notes:vault/other note.md", "wikilink")
    assert _pair(edges, "notes:vault/index.md", "notes:vault/sub/other.md", "link")
    assert _pair(edges, "notes:vault/index.md", "papers:target.pdf", "cites")
    assert _pair(edges, "code:thesis/main.tex", "code:thesis/chapters/intro.tex", "includes")
    assert _pair(edges, "code:thesis/main.tex", "papers:target.pdf", "cites")


def test_migration_from_v1_adds_edges_table_and_keeps_passages(tmp_path):
    path = tmp_path / "index.db"
    store = IndexStore(path)
    store.publish([{"reference": "notes:a.md", "title": "A", "coverage": "full_text",
                    "item_type": None, "word_offset": 1, "text": "A\nalpha text",
                    "hash": "h1"}], {"version": 1})
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE edges")
        db.execute("PRAGMA user_version = 1")
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1

    reopened = IndexStore(path)
    assert reopened.rows()[0]["reference"] == "notes:a.md"
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='edges'"
        ).fetchone()

    reopened.publish(reopened.rows(), {"version": 2}, edges=[{
        "src": "notes:a.md", "dst": "notes:b.md", "kind": "wikilink", "evidence": "[[B]]",
    }])
    assert reopened.neighbors("notes:a.md") == [{
        "reference": "notes:b.md", "kind": "wikilink", "evidence": "[[B]]", "direction": "out",
    }]


def test_cli_graph_prints_neighbors_and_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Config(backend_type="ollama", reranker="none")
    save_config(config)
    source = _doc("citing.pdf", "References\n[1] A. Author. Target Paper Title Here. 2020.\n",
                  source=SourceType.PAPERS, title="Citing")
    target = _doc("target.pdf", "", source=SourceType.PAPERS, title="Target Paper Title Here")
    LocalResearch(config, local_store_path(), _Client()).sync([source, target])

    runner = CliRunner()
    result = runner.invoke(cli.app, ["graph", "papers:source.pdf"])
    assert result.exit_code != 0  # unknown reference is reported, not a traceback
    result = runner.invoke(cli.app, ["graph", "papers:citing.pdf"])
    assert result.exit_code == 0, result.output
    assert "-> papers:target.pdf [cites]" in result.output

    result = runner.invoke(cli.app, ["graph", "citing.pdf", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference"] == "papers:citing.pdf"
    assert payload["neighbors"][0]["reference"] == "papers:target.pdf"
    assert payload["neighbors"][0]["kind"] == "cites"


def test_graph_expansion_is_opt_in_and_leaves_ranking_unchanged(tmp_path):
    docs = [
        _doc("alpha.md", "# Alpha\n\nAlpha drift detection windows and signals.\n\n"
                         "[[Linked notes]]\n",
             source=SourceType.NOTES, title="Alpha drift notes"),
        _doc("linked.md", "# Linked\n\nGarden notes about tomatoes and water.\n",
             source=SourceType.NOTES, title="Linked notes"),
        _doc("other.md", "# Other\n\nBeta content about something else.\n",
             source=SourceType.NOTES, title="Other notes"),
    ]
    off_config = Config(backend_type="ollama", reranker="none", graph_expansion=False)
    path = tmp_path / "index.db"
    backend = LocalResearch(off_config, path, _Client())
    backend.sync(docs)

    off = backend.search_expanded("alpha drift", limit=2)
    assert [hit["reference"] for hit in off] == ["notes:alpha.md"]

    # Removing edges cannot alter an opt-out ranking.
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM edges")
    assert [hit["reference"] for hit in backend.search_expanded("alpha drift", limit=2)] == [
        "notes:alpha.md"
    ]

    # Re-sync to restore edges, then opt in: the linked neighbor is added.
    backend.sync(docs)
    on_config = Config(backend_type="ollama", reranker="none", graph_expansion=True)
    expanded = LocalResearch(on_config, path, _Client()).search_expanded("alpha drift", limit=2)
    assert [hit["reference"] for hit in expanded] == ["notes:alpha.md", "notes:linked.md"]


def test_mcp_graph_neighbors_tool(tmp_path):
    config = Config(backend_type="ollama", reranker="none")
    source = _doc("citing.pdf", "References\n[1] A. Author. Target Paper Title Here. 2020.\n",
                  source=SourceType.PAPERS, title="Citing")
    target = _doc("target.pdf", "", source=SourceType.PAPERS, title="Target Paper Title Here")
    research = LocalResearch(config, tmp_path / "index.db", _Client())
    research.sync([source, target])

    with ThreadPoolExecutor(max_workers=1) as worker:
        tools = mcp_server.ResearchTools(research, worker)
        result = asyncio.run(tools.graph_neighbors("citing.pdf"))
    assert result["reference"] == "papers:citing.pdf"
    assert result["neighbors"][0]["reference"] == "papers:target.pdf"
    assert result["neighbors"][0]["kind"] == "cites"


def test_migration_from_graph_v2_adds_stemming_and_cache(tmp_path):
    path = tmp_path / "index.db"
    store = IndexStore(path)
    store.publish([{"reference": "notes:a.md", "title": "A", "coverage": "full_text",
                    "item_type": None, "word_offset": 1, "text": "A\nmodelos de recuperación",
                    "hash": "h1"}], {"version": 1})
    with sqlite3.connect(path) as db:  # simulate a graph-only v2 store
        db.execute("DROP TABLE passages_stem")
        db.execute("DROP TABLE query_cache")
        db.execute("PRAGMA user_version = 2")

    reopened = IndexStore(path)
    assert reopened.rows()[0]["reference"] == "notes:a.md"
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"edges", "passages_stem", "query_cache"} <= tables


def test_graph_expansion_uses_fused_order_and_only_excludes_seeds(tmp_path, monkeypatch):
    from research_rag import local
    engine = LocalResearch(Config(), tmp_path / "index.db", _Client())
    ranked = [{"reference": f"notes:{name}", "word_offset": 1, "score": score}
              for name, score in [("low", 0.1), ("high", 0.8), ("middle", 0.4), ("fourth", 0.05)]]
    seen = {}
    def neighbors(store, seeds, *, exclude):
        seen.update(seeds=seeds, exclude=exclude)
        return [("notes:high", "notes:fourth", "link")]
    monkeypatch.setattr(local, "expansion_neighbors", neighbors)
    row = {"reference": "notes:fourth", "title": "Fourth", "word_offset": 1,
           "text": "Fourth", "coverage": "full_text"}
    engine._expand_graph(ranked, [row])
    assert seen["seeds"] == ["notes:high", "notes:middle", "notes:low"]
    assert "notes:fourth" not in seen["exclude"]
    assert ranked[-1]["score"] == 0.2

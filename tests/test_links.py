import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from research_rag import cli, links
from research_rag.config import Config
from research_rag.links import (
    LinkCache, aggregate_coverage, analyze_code, code_chunks, code_query, link_code_to_papers,
    literal_span, paper_coverage, parse_link_verdicts, proposal_diff, propose_code,
    select_chunks, split_identifier,
)
from research_rag.local import LocalResearch
from research_rag.models import SourceType
from research_rag.normalize import build_document

CODE = '''import numpy as np


def max_sim_score(query_vecs, doc_vecs):
    """Score a document against a query."""
    sims = query_vecs @ doc_vecs.T
    return float(sims.max(axis=1).sum())


def load_lines(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read().splitlines()
'''
METHOD_PAPER = (
    "Abstract\nWe study retrieval with token embeddings.\n\n2 Method\n"
    "For each query token embedding we take the maximum cosine similarity over all document "
    "token embeddings. The document score is the sum of these maxima over query tokens. "
    "Embeddings are normalized to unit length before scoring.\n"
)
OTHER_PAPER = (
    "Abstract\nWe describe a survey of reading habits.\n\n2 Results\n"
    "Students read more novels in winter. The survey had many respondents across schools.\n"
)


class FakeClient:
    def __init__(self):
        self.calls = []
        self.accept = True
        self.proposal = None

    def models(self):
        return {"bge-m3:latest": "digest"}

    def embed(self, model, texts, *, cpu=False):
        return [[1.0, 0.0] for _ in texts]

    def chat(self, model, system, prompt, schema):
        keys = set(schema["properties"])
        self.calls.append(keys)
        data = json.loads(prompt) if prompt.startswith("{") else {}
        if "queries" in keys:
            return {"queries": []}
        if "accepted" in keys:
            return {"accepted": [c["id"] for c in data["candidates"]] if self.accept else []}
        if "links" in keys:
            out = []
            for passage in data["passages"]:
                ids = [int(k) for k, v in passage["excerpts"].items() if "maximum" in v]
                if ids and ".max(" in data["code"]["source"]:
                    out.append({"passage_id": passage["passage_id"], "verdict": "IMPLEMENTS",
                                "excerpt_ids": ids, "matches": ["max over document tokens"],
                                "differences": ["paper normalizes embeddings, code does not"]})
                else:
                    out.append({"passage_id": passage["passage_id"], "verdict": "NONE",
                                "excerpt_ids": [], "matches": [], "differences": []})
            return {"links": out}
        if "components" in keys:
            excerpts = data["passages"][0]["excerpts"]
            pick = lambda word: [int(k) for k, v in excerpts.items() if word in v]  # noqa: E731
            return {"components": [
                {"name": "MaxSim scoring", "description": "max similarity summed",
                 "passage_id": 1, "excerpt_ids": pick("maximum")},
                {"name": "Unit normalization", "description": "normalize embeddings",
                 "passage_id": 1, "excerpt_ids": pick("normalized")},
                {"name": "Invented", "description": "bad id", "passage_id": 9, "excerpt_ids": [1]},
            ]}
        if "steps" in keys:
            return self.proposal
        raise AssertionError(keys)


def _research(tmp_path, client=None):
    code_root = tmp_path / "code"
    (code_root / "pkg").mkdir(parents=True)
    (code_root / "pkg" / "score.py").write_text(CODE, encoding="utf-8")
    config = Config(backend_type="ollama", backend_url="http://ollama.test", code_path=code_root)
    research = LocalResearch(config, tmp_path / ".research-rag" / "index.db", client or FakeClient())
    research.reranker = None
    research.sync([
        build_document(source_type=SourceType.CODE, source_key="pkg/score.py", title="pkg/score.py",
                       body=CODE),
        build_document(source_type=SourceType.PAPERS, source_key="late.pdf",
                       title="Late interaction retrieval", body=METHOD_PAPER),
        build_document(source_type=SourceType.PAPERS, source_key="survey.pdf",
                       title="Reading habits", body=OTHER_PAPER),
    ])
    return research


def test_split_identifier_and_code_query():
    assert split_identifier("maxSimScore") == ["max", "sim", "score"]
    assert split_identifier("max_sim_score") == ["max", "sim", "score"]
    assert split_identifier("HTTPServerError") == ["http", "server", "error"]
    chunk = {"symbol": "max_sim_score", "body": CODE.split("\n\n\n")[1]}
    query = code_query(chunk)
    assert query["natural"].startswith("max sim score query vecs doc Score")
    assert "Score a document against a query." in query["natural"]
    assert {"matmul", "max", "sum"} <= set(query["operations"])
    assert "self" not in query["lexical"].split()
    # Windowed fragments that do not parse fall back to word extraction.
    assert "cosine" in code_query({"symbol": "f", "body": "    x = cosine(a,\n"})["lexical"]


def test_literal_span_tolerates_whitespace_and_hyphenation_only():
    passage = "The score is the sum of maxi-\nmum similarities over  query tokens."
    assert literal_span("sum of maximum similarities over query tokens", passage)
    assert not literal_span("sum of mean similarities", passage)
    assert not literal_span("", passage)


def test_parse_link_verdicts_rejects_bad_ids_and_unknown_verdicts():
    passages = [{"reference": "papers:a.pdf", "excerpt": "Title\nFirst sentence. Second sentence."},
                {"reference": "papers:b.pdf", "excerpt": "Title\nOther text."}]
    parsed = parse_link_verdicts({"links": [
        {"passage_id": 1, "verdict": "IMPLEMENTS", "excerpt_ids": [2, 99],
         "matches": ["m"], "differences": ["d"]},
        {"passage_id": 2, "verdict": "MAYBE", "excerpt_ids": [1]},
        {"passage_id": 7, "verdict": "RELATED", "excerpt_ids": [1]},
    ]}, passages)
    assert parsed[0]["verdict"] == "IMPLEMENTS"
    assert parsed[0]["quote"] == "Second sentence."
    assert parsed[0]["differences"] == ["d"]
    assert parsed[1]["verdict"] == "NONE"
    no_quote = parse_link_verdicts({"links": [{"passage_id": 1, "verdict": "RELATED", "excerpt_ids": [5]}]},
                                   passages[:1])
    assert no_quote[0]["verdict"] == "NONE" and no_quote[0]["rejected"] == "quote_not_literal"
    assert parse_link_verdicts({"bad": 1}, passages)[1]["verdict"] == "NONE"


def test_select_chunks_by_file_symbol_and_qualified_name():
    chunks = [{"file": "pkg/a.py", "symbol": "Model.forward"}, {"file": "pkg/b.py", "symbol": "load"}]
    assert select_chunks(chunks, None) == chunks
    assert select_chunks(chunks, "pkg/a.py") == chunks[:1]
    assert select_chunks(chunks, "a.py") == chunks[:1]
    assert select_chunks(chunks, "forward") == chunks[:1]
    assert select_chunks(chunks, "pkg/b.py::load") == chunks[1:]
    assert select_chunks(chunks, "code:pkg/b.py") == chunks[1:]
    assert select_chunks(chunks, "missing") == []


def test_links_are_cited_audited_cached_and_incremental(tmp_path):
    client = FakeClient()
    research = _research(tmp_path, client)
    cache_path = tmp_path / ".research-rag" / "cache" / "links.json"
    result = link_code_to_papers(research)
    assert result["stats"]["chunks"] == 2
    by_symbol = {item["code"]["symbol"]: item for item in result["results"]}
    link, = by_symbol["max_sim_score"]["links"]
    assert link["verdict"] == "IMPLEMENTS"
    assert link["reference"] == "papers:late.pdf"
    assert link["section"] == "2 Method"
    assert "For each query token embedding we take the maximum" in link["quote"]
    assert link["differences"] == ["paper normalizes embeddings, code does not"]
    assert by_symbol["max_sim_score"]["code"]["location"] == "pkg/score.py:4-7"
    assert by_symbol["load_lines"]["links"] == []
    assert cache_path.exists()
    first_calls = len(client.calls)
    assert first_calls == 3  # two judge calls, one audit

    again = link_code_to_papers(research)
    assert len(client.calls) == first_calls
    assert again["stats"]["judged"] == 0 and again["stats"]["cached"] == result["stats"]["judged"]
    assert again["results"][0]["links"] == result["results"][0]["links"]

    # Changing one function only re-judges that function.
    changed = CODE.replace("handle.read()", "handle.read().strip()")
    research.sync([
        build_document(source_type=SourceType.CODE, source_key="pkg/score.py", title="pkg/score.py",
                       body=changed),
        build_document(source_type=SourceType.PAPERS, source_key="late.pdf",
                       title="Late interaction retrieval", body=METHOD_PAPER),
        build_document(source_type=SourceType.PAPERS, source_key="survey.pdf",
                       title="Reading habits", body=OTHER_PAPER),
    ])
    third = link_code_to_papers(research)
    assert len(client.calls) == first_calls + 1
    assert third["stats"]["judged"] == 2 and third["stats"]["cached"] == 2

    with pytest.raises(Exception, match="No indexed Python function"):
        link_code_to_papers(research, "does_not_exist")


def test_links_rejected_by_audit_are_not_reported(tmp_path):
    client = FakeClient()
    client.accept = False
    research = _research(tmp_path, client)
    result = link_code_to_papers(research, "max_sim_score", include_none=True)
    links_ = result["results"][0]["links"]
    assert all(link["verdict"] == "NONE" for link in links_)
    assert any(link.get("proposed_verdict") == "IMPLEMENTS" for link in links_)
    assert result["status"] == "linked"  # include_none lists the rejected candidates
    assert link_code_to_papers(research, "max_sim_score")["status"] == "no_links"


def test_cache_ignores_other_models_and_versions(tmp_path):
    path = tmp_path / "links.json"
    cache = LinkCache(path, "model-a")
    cache.put("c", "p", {"verdict": "IMPLEMENTS"})
    cache.save()
    assert LinkCache(path, "model-a").get("c", "p")["verdict"] == "IMPLEMENTS"
    assert LinkCache(path, "model-b").get("c", "p") is None
    path.write_text(json.dumps({"version": 0, "pairs": {"c:p": {"model": "model-a"}}}), encoding="utf-8")
    assert LinkCache(path, "model-a").get("c", "p") is None


def test_coverage_aggregation_rules():
    passage = {"hash": "h1", "reference": "papers:x.pdf", "title": "X", "section": "Method", "page": 3}
    other = {"hash": "h2", "reference": "papers:x.pdf", "title": "X", "section": "Method", "page": 4}
    components = [
        {"name": "A", "description": "a", "quote": "Sentence A.", "passage": passage},
        {"name": "B", "description": "b", "quote": "Sentence B.", "passage": passage},
        {"name": "C", "description": "c", "quote": "Sentence C.", "passage": other},
    ]
    code = {"reference": "code:m.py", "file": "m.py", "symbol": "f", "line_start": 3, "line_end": 9}
    judgments = {"h1": [{"code": code, "link": {"verdict": "IMPLEMENTS", "quote": "Sentence A."}}]}
    table = {row["name"]: row for row in aggregate_coverage(components, judgments)}
    assert table["A"]["status"] == "implemented"
    assert table["A"]["implementations"][0]["location"] == "m.py:3-9"
    assert table["B"]["status"] == "partial"  # same passage, different quote
    assert table["C"]["status"] == "missing"
    sole = aggregate_coverage(components[2:], {"h2": [{"code": code, "link": {
        "verdict": "IMPLEMENTS", "quote": "Something else."}}]})
    assert sole[0]["status"] == "implemented"
    related = aggregate_coverage(components[2:], {"h2": [{"code": code, "link": {
        "verdict": "RELATED", "quote": "Sentence C."}}]})
    assert related[0]["status"] == "partial"


def test_paper_coverage_end_to_end(tmp_path):
    research = _research(tmp_path)
    result = paper_coverage(research, "late interaction")
    assert result["reference"] == "papers:late.pdf"
    names = {row["name"]: row for row in result["components"]}
    assert set(names) == {"MaxSim scoring", "Unit normalization"}
    assert names["MaxSim scoring"]["status"] == "implemented"
    assert names["MaxSim scoring"]["implementations"][0]["location"] == "pkg/score.py:4-7"
    assert names["Unit normalization"]["status"] == "partial"
    assert names["Unit normalization"]["quote"] == "Embeddings are normalized to unit length before scoring."
    with pytest.raises(Exception, match="No indexed paper"):
        paper_coverage(research, "nonexistent title")


def test_analyze_code_flags_syntax_unknown_imports_and_names():
    report = analyze_code(
        "import numpy as np\nimport faiss\nimport json\nfrom torch import nn\n\n"
        "def f(x):\n    y = helper(x)\n    return mystery(np.max(y))\n",
        project_modules={"numpy"}, project_names={"helper"}, mentioned_text="we use FAISS for search",
    )
    assert report["syntax_ok"]
    assert report["unknown_imports"] == [{"module": "faiss", "mentioned_in_sources": True},
                                         {"module": "torch", "mentioned_in_sources": False}]
    assert report["undefined_names"] == ["mystery"]
    broken = analyze_code("def f(:\n", project_modules=set(), project_names=set())
    assert not broken["syntax_ok"] and broken["syntax_error"].startswith("line 1")


def test_proposal_diff_hoists_missing_imports_and_appends_code():
    original = "import numpy as np\n\n\ndef old():\n    return 1\n"
    code = "import numpy as np\nimport math\n\n\ndef new(x):\n    return math.sqrt(x)\n"
    new_text, diff = proposal_diff(original, code, "pkg/mod.py")
    assert new_text.startswith("import numpy as np\nimport math\n")
    assert new_text.count("import numpy") == 1
    assert new_text.endswith("def new(x):\n    return math.sqrt(x)\n")
    assert diff.startswith("--- a/pkg/mod.py\n+++ b/pkg/mod.py")
    assert "+import math" in diff and "+def new(x):" in diff


def _proposal(code):
    return {"summary": "Proposed MaxSim with normalization. It was tested on our data.",
            "steps": [
                {"description": "Normalize embeddings", "passage_id": 1, "excerpt_ids": [4]},
                {"description": "Take the max per query token", "passage_id": 1, "excerpt_ids": [2]},
                {"description": "Invented step", "passage_id": 4, "excerpt_ids": [1]},
            ], "code": code}


def test_propose_code_validates_steps_code_imports_and_diff(tmp_path):
    client = FakeClient()
    research = _research(tmp_path, client)
    client.proposal = _proposal(
        "```python\nimport torch\n\ndef normalized_max_sim(q, d):\n"
        "    q = q / np.linalg.norm(q, axis=1, keepdims=True)\n    return max_sim_score(q, d)\n```"
    )
    target = tmp_path / "code" / "pkg" / "score.py"
    before = target.read_text(encoding="utf-8")
    result = propose_code(research, "implementa el método de late interaction",
                          reference="papers:late.pdf", target_file="pkg/score.py")
    assert result["status"] == "proposed"
    assert result["tested"] is False
    assert [step["description"] for step in result["steps"]] == ["Normalize embeddings",
                                                                 "Take the max per query token"]
    assert result["steps"][0]["quote"] == "Embeddings are normalized to unit length before scoring."
    assert result["steps"][0]["quote_ref"]["section"] == "2 Method"
    assert result["code"].startswith("import torch")
    assert any("'torch'" in warning for warning in result["warnings"])
    assert any("tested" in warning for warning in result["warnings"])
    assert "tested" not in result["summary"].replace("[not tested]", "")
    assert result["analysis"]["undefined_names"] == []  # max_sim_score is a project helper
    assert "+import torch" in result["diff"] and "+def normalized_max_sim(q, d):" in result["diff"]
    assert target.read_text(encoding="utf-8") == before  # never writes without --write


def test_propose_code_rejects_unsupported_or_unparseable_code(tmp_path):
    client = FakeClient()
    research = _research(tmp_path, client)
    client.proposal = _proposal("def broken(:\n    pass")
    result = propose_code(research, "implement late interaction", reference="late.pdf",
                          target_file="pkg/score.py")
    assert result["status"] == "invalid_code" and "diff" not in result
    assert any("does not parse" in warning for warning in result["warnings"])
    client.accept = False
    client.proposal = _proposal("def ok():\n    return 1\n")
    rejected = propose_code(research, "implement late interaction", reference="late.pdf")
    assert rejected["status"] == "no_evidence" and rejected["code"] is None


def test_cli_links_coverage_and_implement(tmp_path, monkeypatch):
    client = FakeClient()
    research = _research(tmp_path, client)
    monkeypatch.setattr(cli, "load_config", lambda: research.config)
    monkeypatch.setattr(cli, "local_store_path", lambda: research.store.path)

    class Ctx:
        def __init__(self, url):
            pass

        def __enter__(self):
            return client

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(cli, "OllamaClient", Ctx)
    runner = CliRunner()
    shown = runner.invoke(cli.app, ["links", "pkg/score.py"])
    assert shown.exit_code == 0, shown.output
    assert "## pkg/score.py:4-7 · max_sim_score" in shown.stdout
    assert "**IMPLEMENTS** Late interaction retrieval (papers:late.pdf) · Sección: 2 Method" in shown.stdout
    assert "≠ paper normalizes embeddings, code does not" in shown.stdout
    as_json = json.loads(runner.invoke(cli.app, ["links", "max_sim_score", "--json"]).stdout)
    assert as_json["results"][0]["links"][0]["verdict"] == "IMPLEMENTS"
    missing = runner.invoke(cli.app, ["links", "nope", "--json"])
    assert missing.exit_code == 1 and "error" in json.loads(missing.stdout)

    covered = runner.invoke(cli.app, ["coverage", "late.pdf"])
    assert covered.exit_code == 0, covered.output
    assert "MaxSim scoring — IMPLEMENTADO" in covered.stdout
    assert "-> pkg/score.py:4-7 (max_sim_score, IMPLEMENTS)" in covered.stdout

    client.proposal = _proposal("def normalized(q):\n    return q\n")
    target = tmp_path / "code" / "pkg" / "score.py"
    printed = runner.invoke(cli.app, ["implement", "implement late interaction", "--paper", "late.pdf",
                                      "--target", "pkg/score.py"])
    assert printed.exit_code == 0, printed.output
    assert "+def normalized(q):" in printed.stdout
    assert "no se ha probado" in printed.stdout
    assert "def normalized" not in target.read_text(encoding="utf-8")
    written = runner.invoke(cli.app, ["implement", "implement late interaction", "--paper", "late.pdf",
                                      "--target", "pkg/score.py", "--write"])
    assert written.exit_code == 0, written.output
    assert "def normalized(q):" in target.read_text(encoding="utf-8")
    assert runner.invoke(cli.app, ["implement", "x", "--write"]).exit_code != 0


def test_corpus_b_link_ground_truth_and_scoring():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "corpus-b" / "eval_links.py"
    spec = importlib.util.spec_from_file_location("eval_links", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = json.loads(path.with_name("questions.json").read_text(encoding="utf-8"))
    pairs = module.ground_truth(cases)
    assert pairs and all(pair["file"].endswith(".py") and pair["paper"].startswith("papers:")
                         for pair in pairs)
    pair = pairs[0]
    code = {"file": pair["file"], "symbol": pair["symbol"], "location": "x"}
    result = {"results": [
        {"code": code, "links": [{"reference": pair["paper"], "verdict": "IMPLEMENTS"},
                                 {"reference": "papers:other.pdf", "verdict": "IMPLEMENTS"}]},
    ]}
    report = module.evaluate(result, pairs[:1])
    assert report["recall_implements"] == 1.0
    assert report["labeled_chunk_precision"] == 0.5
    assert report["precision_lower_bound"] == 0.5

@pytest.mark.parametrize("heading", ["3 Proposed Method", "III. METHODOLOGY", "4 Metodologíaa", "5 Algoritmo propuesto"])
def test_method_passages_prefer_titled_method_even_when_only_one(monkeypatch, heading):
    rows = [
        {"reference": "papers:x", "section": "Experiments and Results", "text": "X\nMethod baseline results", "word_offset": 0},
        {"reference": "papers:x", "section": heading, "text": "X\nThe proposed procedure.", "word_offset": 1},
    ]
    monkeypatch.setattr(links, "_rows", lambda research: rows)
    monkeypatch.setattr(links, "rank_passages", lambda research, query, scope: scope)
    assert links.method_passages(object(), "papers:x") == [rows[1]]


def test_method_passages_use_algorithmic_content_without_titles(monkeypatch):
    rows = [
        {"reference": "papers:x", "section": None, "text": "X\nGeneral discussion.", "word_offset": 0},
        {"reference": "papers:x", "section": None, "text": "X\nAlgorithm pseudocode:\n1. Compute scores\n2. Return scores", "word_offset": 1},
    ]
    monkeypatch.setattr(links, "_rows", lambda research: rows)
    monkeypatch.setattr(links, "rank_passages", lambda research, query, scope: scope)
    assert links.method_passages(object(), "papers:x") == [rows[1]]


def test_code_to_paper_graph_edge_is_high_precision_evidence(tmp_path, monkeypatch):
    research = _research(tmp_path)
    research.sync([
        build_document(source_type=SourceType.CODE, source_key="pkg/other.py",
                       title="pkg/other.py",
                       body='CITED = r"\\cite{explicit2021}"\n\n\ndef unrelated_calc(value):\n'
                            "    total = value + 1\n    total = total * 2\n    return total\n"),
        build_document(source_type=SourceType.CODE, source_key="refs/library.bib",
                       title="refs/library.bib",
                       body="@article{explicit2021, title={Explicit Target Paper}}\n"),
        build_document(source_type=SourceType.PAPERS, source_key="explicit.pdf",
                       title="Explicit Target Paper", body="Abstract\nSoil moisture.\n"),
    ])
    assert research.store.neighbors("code:pkg/other.py")[0]["reference"] == "papers:explicit.pdf"

    monkeypatch.setattr(links, "rank_passages", lambda *args, **kwargs: [])
    result = link_code_to_papers(research, "unrelated_calc", include_none=True)
    link, = result["results"][0]["links"]
    assert link["reference"] == "papers:explicit.pdf"

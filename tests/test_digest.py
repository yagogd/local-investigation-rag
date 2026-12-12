import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from research_rag import cli, digest as digest_module
from research_rag.changes import (
    SYNC_LOG_FILENAME,
    changed_ratio,
    diff_snapshots,
    read_sync_log,
)
from research_rag.config import Config, local_store_path, project_dir, save_config
from research_rag.digest import (
    DIGESTS_DIRNAME,
    Digester,
    DigestIndex,
    numbers_grounded,
    project_kind,
    render_markdown,
    run_digest,
)
from research_rag.local import LocalResearch
from research_rag.models import SourceType
from research_rag.normalize import build_document

_VOCAB = ("sketch", "stream", "window", "accuracy", "baseline", "memory", "budget", "error")

PAPER_BODY = (
    "# Abstract\n\nWe propose a sketch method for stream summaries under a memory budget. "
    "It keeps a sliding window of counters.\n\n"
    "# Results\n\nThe sketch reaches an accuracy of 91.5 on the stream benchmark. "
    "It beats the exact baseline while using less memory.\n\n"
    "# Limitations\n\nThe error grows when the window is very short."
)
NOTE_BODY = (
    "# Open questions\n\nHow large should the sliding window be for my stream?\n\n"
    "Is the memory budget of the device enough?"
)
CODE_BODY = (
    "def update_window(stream, size):\n"
    "    \"\"\"Sliding window over the stream with a memory budget.\"\"\"\n"
    "    return stream[-size:]\n"
)


def _vector(text):
    lowered = text.casefold()
    return [float(lowered.count(word)) for word in _VOCAB] + [0.1]


class FakeClient:
    """Deterministic embedder plus a scripted chat model keyed by the JSON schema."""

    def __init__(self):
        self.chats = []

    def models(self):
        return {"bge-m3:latest": "embed-1"}

    def embed(self, model, texts, *, cpu=False):
        return [_vector(text) for text in texts]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def chat(self, model, system, prompt, schema):
        payload = json.loads(prompt)
        self.chats.append((schema, payload))
        properties = schema["properties"]
        if "verdict" in properties:
            rejected = "REJECT" in payload["candidate"]["statement"]
            return {"reason": "scripted", "verdict": "reject" if rejected else "accept"}
        item = properties["items"]["items"]["properties"]
        if "field" in item:
            return {"items": self._card(payload["passages"])}
        if "paper_passage_id" in item:
            return {"items": self._relations(payload["paper_passages"], payload["project_passages"])}
        return {"items": self._overview(payload["sources"])}

    @staticmethod
    def _find(passages, needle):
        for passage in passages:
            for key, text in passage["excerpts"].items():
                if needle in text:
                    return passage["id"], int(key)
        raise AssertionError(f"{needle!r} not in context")

    def _card(self, passages):
        contribution = self._find(passages, "We propose")
        results = self._find(passages, "accuracy of")
        limitation = self._find(passages, "error grows")
        return [
            {"field": "contribution", "statement": "Los autores proponen un sketch para flujos.",
             "passage_id": contribution[0], "excerpt_ids": [contribution[1]]},
            {"field": "results", "statement": "Alcanza una exactitud de 91,5.",
             "passage_id": results[0], "excerpt_ids": [results[1]]},
            # Invented number: not in the quote.
            {"field": "results", "statement": "Alcanza una exactitud de 97.",
             "passage_id": results[0], "excerpt_ids": [results[1]]},
            # Invalid excerpt id.
            {"field": "method", "statement": "Usa una ventana deslizante.",
             "passage_id": contribution[0], "excerpt_ids": [99]},
            {"field": "limitations", "statement": "REJECT el error crece con ventanas cortas.",
             "passage_id": limitation[0], "excerpt_ids": [limitation[1]]},
        ]

    def _relations(self, paper, project):
        paper_id = self._find(paper, "sliding window")
        note_id = self._find(project, "How large")
        return [
            {"kind": "connection", "type": "answers_question", "usefulness": 2,
             "statement": "Tu nota pregunta por el tamaño de la ventana; el paper usa una ventana deslizante.",
             "paper_passage_id": paper_id[0], "paper_excerpt_ids": [paper_id[1]],
             "project_passage_id": note_id[0], "project_excerpt_ids": [note_id[1]]},
            {"kind": "proposal", "type": "baseline", "usefulness": 3,
             "statement": "Añadir el sketch como baseline frente a tu ventana.",
             "paper_passage_id": paper_id[0], "paper_excerpt_ids": [paper_id[1]],
             "project_passage_id": note_id[0], "project_excerpt_ids": [note_id[1]]},
            # Missing project-side evidence: must be dropped.
            {"kind": "proposal", "type": "metric", "usefulness": 3,
             "statement": "Medir la exactitud.",
             "paper_passage_id": paper_id[0], "paper_excerpt_ids": [paper_id[1]],
             "project_passage_id": note_id[0], "project_excerpt_ids": []},
            {"kind": "proposal", "type": "experiment", "usefulness": 3,
             "statement": "Repetir el experimento.",
             "paper_passage_id": paper_id[0], "paper_excerpt_ids": [paper_id[1]],
             "project_passage_id": 99, "project_excerpt_ids": [1]},
            # Generic advice the audit rejects.
            {"kind": "proposal", "type": "experiment", "usefulness": 3,
             "statement": "REJECT escribir mejor.",
             "paper_passage_id": paper_id[0], "paper_excerpt_ids": [paper_id[1]],
             "project_passage_id": note_id[0], "project_excerpt_ids": [note_id[1]]},
        ]

    @staticmethod
    def _overview(sources):
        return [{"kind": "theme", "statement": "Ambos papers usan ventanas.",
                 "citations": [{"source_id": 1, "excerpt_ids": [1]}, {"source_id": 2, "excerpt_ids": [1]}]}]


@pytest.fixture(autouse=True)
def _no_embedding_screen(request, monkeypatch):
    """The bag-of-words fake embedder cannot model Spanish paraphrases of English quotes."""
    if "embedding_screen" not in request.node.name:
        monkeypatch.setattr(digest_module, "_MIN_STATEMENT_SIMILARITY", -1.0)
        monkeypatch.setattr(digest_module, "_MIN_SIDE_SIMILARITY", -1.0)


def _config():
    return Config(backend_type="ollama", backend_url="http://ollama.test")


def _docs(paper_body=PAPER_BODY, extra_paper=None):
    docs = [
        build_document(source_type=SourceType.PAPERS, source_key="sketch.pdf", title="Stream sketches",
                       body=paper_body),
        build_document(source_type=SourceType.NOTES, source_key="questions.md", title="questions",
                       body=NOTE_BODY),
        build_document(source_type=SourceType.CODE, source_key="window.py", title="window.py", body=CODE_BODY),
    ]
    if extra_paper:
        docs.append(build_document(source_type=SourceType.PAPERS, source_key="other.pdf",
                                   title="Window budgets", body=extra_paper))
    return docs


def test_sync_records_added_updated_and_removed_references(tmp_path):
    research = LocalResearch(_config(), tmp_path / "index.db", FakeClient())
    first = research.sync(_docs())
    assert first["changes"]["summary"]["added"] == {"code": 1, "notes": 1, "papers": 1}

    unchanged = research.sync(_docs())
    assert unchanged["changes"]["summary"] == {"added": {}, "updated": {}, "removed": {}}

    edited = PAPER_BODY.replace("91.5", "92.5").replace("very short", "tiny")
    second = research.sync([*_docs(edited)[:2]])  # code removed, paper edited
    assert [item["reference"] for item in second["changes"]["updated"]] == ["papers:sketch.pdf"]
    assert second["changes"]["updated"][0]["substantial"] is True
    assert [item["reference"] for item in second["changes"]["removed"]] == ["code:window.py"]

    log = read_sync_log(tmp_path / SYNC_LOG_FILENAME)
    assert len(log) == 2  # the unchanged sync is not logged
    assert log[1]["summary"]["removed"] == {"code": 1}


def test_changed_ratio_and_diff_snapshots():
    assert changed_ratio(["a", "b", "c", "d"], ["a", "b", "c", "x"]) == 0.25
    assert changed_ratio([], []) == 0.0
    diff = diff_snapshots({"papers:a": {"title": "A", "hashes": ["1"]}},
                          {"papers:a": {"title": "A", "hashes": ["1", "2", "3", "4", "5", "6"]}})
    assert diff["updated"][0]["changed_ratio"] == round(1 - 1 / 6, 4)


def test_project_kinds_and_number_grounding():
    assert project_kind("papers:x.pdf") is None and project_kind("zotero:ABC") is None
    assert project_kind("code:tex/main.tex") == "thesis"
    assert project_kind("code:src/train.py") == "code"
    assert project_kind("code:README.md") == "doc"
    assert project_kind("notes:idea.md") == "note"
    assert numbers_grounded("Alcanza 91,5 %", "accuracy of 91.50")
    assert not numbers_grounded("Alcanza 97", "accuracy of 91.5")
    assert numbers_grounded("Con 1000 ejemplos", "trained using only 1,000 examples")
    assert numbers_grounded("Con 1.000 ejemplos", "trained using only 1,000 examples")


def test_digest_grounds_card_requires_both_sides_and_dedupes(tmp_path):
    client = FakeClient()
    research = LocalResearch(_config(), tmp_path / "index.db", client)
    research.sync(_docs())

    digest = run_digest(research, tmp_path, since="last")
    assert digest["status"] == "digested"
    [paper] = digest["papers"]
    assert paper["reference"] == "papers:sketch.pdf" and paper["status"] == "nuevo"
    # Invented number, invalid excerpt and audit-rejected statements are dropped.
    assert [(item["field"], item["statement"]) for item in paper["card"]] == [
        ("contribution", "Los autores proponen un sketch para flujos."),
        ("results", "Alcanza una exactitud de 91,5."),
    ]
    assert paper["card"][1]["quote"] == "The sketch reaches an accuracy of 91.5 on the stream benchmark."
    assert {"section", "page", "location", "locator"} <= set(paper["card"][1])
    assert {link["reference"] for link in paper["links"]} >= {"notes:questions.md"}
    assert [item["type"] for item in paper["connections"]] == ["answers_question"]
    # Only the proposal with evidence on both sides that passed the audit survives.
    assert [item["type"] for item in paper["proposals"]] == ["baseline"]
    proposal = paper["proposals"][0]
    assert "sliding window" in proposal["paper"]["quote"]
    assert proposal["project"]["reference"] == "notes:questions.md"
    assert "How large" in proposal["project"]["quote"]

    markdown_path = Path(digest["markdown_path"])
    assert markdown_path.parent == tmp_path / DIGESTS_DIRNAME and markdown_path.exists()
    assert "Ficha del paper" in markdown_path.read_text(encoding="utf-8")
    saved = json.loads(markdown_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved["papers"][0]["reference"] == "papers:sketch.pdf"
    index = DigestIndex(tmp_path / DIGESTS_DIRNAME)
    assert "papers:sketch.pdf" in index.papers

    # Nothing changed since the last digest: no new digest.
    assert run_digest(research, tmp_path, since="last")["status"] == "no_changes"
    # An unchanged paper is still digested when requested explicitly.
    forced = run_digest(research, tmp_path, papers=["sketch"], save=False)
    assert [paper["status"] for paper in forced["papers"]] == ["solicitado"]
    assert run_digest(research, tmp_path, papers=["missing"], save=False)["missing"] == ["missing"]

    # A substantial update is digested again.
    research.sync(_docs(PAPER_BODY.replace("91.5", "93.5").replace("very short", "tiny")))
    again = run_digest(research, tmp_path, since="last")
    assert [(paper["reference"], paper["status"]) for paper in again["papers"]] == [
        ("papers:sketch.pdf", "actualizado"),
    ]
    assert run_digest(research, tmp_path, since="last")["status"] == "no_changes"


def test_digest_since_date_caps_papers_and_overview(tmp_path):
    research = LocalResearch(_config(), tmp_path / "index.db", FakeClient())
    other = ("# Abstract\n\nWe propose a sliding window with a memory budget.\n\n"
             "# Results\n\nIt reaches an accuracy of 91.5 and the error grows slowly.")
    research.sync(_docs(extra_paper=other))
    capped = run_digest(research, tmp_path, since="2000-01-01", max_papers=1)
    assert len(capped["papers"]) == 1 and len(capped["deferred"]) == 1
    # The deferred paper is picked up first by the next digest.
    rest = run_digest(research, tmp_path, since="last")
    assert len(rest["papers"]) == 1 and rest["papers"][0]["reference"] == capped["deferred"][0]

    both = run_digest(research, tmp_path, papers=["sketch.pdf", "other.pdf"], save=False)
    assert both["overview"]["items"][0]["kind"] == "theme"
    assert len({c["reference"] for c in both["overview"]["items"][0]["citations"]}) == 2
    assert "## Visión de conjunto" in both["markdown"]


def test_related_items_aggregate_similarity_per_reference(tmp_path):
    research = LocalResearch(_config(), tmp_path / "index.db", FakeClient())
    research.sync(_docs())
    digester = Digester(research)
    links = digester.related_items("papers:sketch.pdf")
    assert links and all(link["kind"] in {"note", "code"} for link in links)
    assert links == sorted(links, key=lambda link: -link["score"])
    for link in links:
        assert digester.rows[link["paper_position"]]["reference"] == "papers:sketch.pdf"
        paper_vec = digester.matrix[link["paper_position"]]
        project_vec = digester.matrix[link["project_position"]]
        assert np.isclose(float(paper_vec @ project_vec), link["similarity"], atol=1e-3)
    code = next(link for link in links if link["kind"] == "code")
    assert code["project_label"].startswith("window.py:L")


def test_render_markdown_labels_suggestions_and_quotes():
    digest = {
        "generated_at": "2026-12-10T10:30:00+01:00", "status": "digested", "missing": [], "deferred": [],
        "overview": None,
        "papers": [{
            "reference": "papers:a.pdf", "title": "Paper A", "status": "nuevo", "changed_ratio": None,
            "errors": [], "links": [],
            "card": [{"field": "results", "statement": "Logra 0.9.", "quote": "It gets 0.9.",
                      "location": "Sección: Results · p. 4"}],
            "connections": [],
            "proposals": [{
                "type": "citation", "statement": "Citar el paper en tu memoria.",
                "paper": {"location": "p. 4", "quote": "It gets 0.9."},
                "project": {"label": "tex/main.tex:L3-5", "quote": "Our method is accurate."},
            }],
        }],
    }
    markdown = render_markdown(digest)
    assert "## Paper A" in markdown
    assert "**Resultados clave.** Logra 0.9. (Sección: Results · p. 4)" in markdown
    assert "  > It gets 0.9." in markdown
    assert "1. **Sugerencia · Cita para una afirmación existente.** Citar el paper en tu memoria." in markdown
    assert "`tex/main.tex:L3-5`" in markdown and "    > Our method is accurate." in markdown
    assert "No hay papers nuevos" in render_markdown({**digest, "papers": [], "status": "no_changes"})


def test_cli_sync_digest_and_digest_command(tmp_path, monkeypatch):
    for folder, name, body in (("papers", "sketch.md", PAPER_BODY), ("notes", "questions.md", NOTE_BODY)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / name).write_text(body, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    save_config(Config(notes_path=tmp_path / "notes", papers_path=tmp_path / "papers",
                       backend_type="ollama", backend_url="http://ollama.test"))
    client = FakeClient()
    monkeypatch.setattr(cli, "OllamaClient", lambda url: client)
    from research_rag import sync as sync_module

    def scan(path, project="research", **kwargs):
        return [build_document(source_type=SourceType.PAPERS, source_key="sketch.pdf",
                               title="Stream sketches", body=PAPER_BODY)]

    monkeypatch.setattr(sync_module, "scan_papers", scan)

    runner = CliRunner()
    result = runner.invoke(cli.app, ["sync", "--digest"])
    assert result.exit_code == 0, result.output
    assert "Changes: +1 notes, +1 papers" in result.stdout
    assert "## Stream sketches" in result.stdout
    assert "Sugerencia" in result.stdout
    digests = list((project_dir() / DIGESTS_DIRNAME).glob("*.md"))
    assert len(digests) == 1
    assert local_store_path().exists()

    result = runner.invoke(cli.app, ["digest", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "no_changes"

    result = runner.invoke(cli.app, ["digest", "--json", "--paper", "papers:sketch.pdf"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["papers"][0]["card"] and payload["markdown_path"].endswith(".md")

    result = runner.invoke(cli.app, ["watch", "--max-runs", "1"])
    assert result.exit_code == 0, result.output
    assert "Changes: sin cambios" in result.stdout


def test_embedding_screen_drops_statements_far_from_a_quote(tmp_path):
    research = LocalResearch(_config(), tmp_path / "index.db", FakeClient())
    research.sync(_docs())
    digester = Digester(research)
    assert digester._grounded_by_embedding([
        ("sketch stream memory", ["The sketch keeps a stream summary in memory."]),
        ("sketch stream memory", ["The sketch keeps a stream summary.", "The error grows."]),
    ], 0.5) == [True, False]


def test_relation_evidence_covers_sections_and_reports_stage_counts(tmp_path):
    class EvidenceClient(FakeClient):
        def _relations(self, paper, project):
            paper_id = self._find(paper, "error grows")
            project_id = self._find(project, "How large")
            base = {"kind": "proposal", "type": "limitation", "usefulness": 2,
                    "paper_passage_id": paper_id[0], "paper_excerpt_ids": [paper_id[1]],
                    "project_passage_id": project_id[0], "project_excerpt_ids": [project_id[1]]}
            return [{**base, "statement": "Discuss the short window limitation."},
                    {**base, "statement": "REJECT unrelated advice."},
                    {**base, "statement": "Missing evidence.", "paper_excerpt_ids": [999]}]

    research = LocalResearch(_config(), tmp_path / "index.db", EvidenceClient())
    research.sync(_docs())
    digester = Digester(research)
    ref = "papers:sketch.pdf"
    links = digester.related_items(ref)
    # Simulate retrieval selecting only a different paper section.
    links = [dict(link, paper_position=digester.by_reference[ref][0]) for link in links]
    counts = {}
    _, proposals = digester.relations(ref, links, [], counts)
    assert [item["type"] for item in proposals] == ["limitation"]
    assert counts == {"generated": 3, "grounded": 2, "audited": 1}


def test_context_accepts_only_literal_quotes_from_supplied_passages():
    context = digest_module._Context([{"reference": "papers:x", "text": "Title\nThe method uses a sliding window."}])
    assert context.literal_quote("uses a sliding window") is not None
    assert context.literal_quote("uses an imaginary window") is None

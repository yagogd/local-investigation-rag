import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from research_rag import cli
from research_rag.backends.base import BackendError
from research_rag.config import Config, save_config
from research_rag.local import LocalResearch
from research_rag.models import SourceType
from research_rag.normalize import build_document
from research_rag.thesis import (
    BibEntry, CheckCache, Sentence, ThesisChecker, classify_sentences, find_bib_files,
    heuristic_label, library_catalog, match_reference, parse_bib, parse_draft, render_markdown,
    resolve_keys,
)

# ---------------------------------------------------------------- parsing


LATEX = r"""\documentclass{article}
\usepackage{amsmath} % preamble is ignored \cite{preamble}
\begin{document}
\chapter{Estado del arte}
\section{Recuperación}
Los recuperadores \emph{densos} superan a BM25 \cite{alpha, beta}. Según
\citet[p.~3]{gamma}, el coste es $O(n^2)$ por consulta.
% Una frase comentada \cite{hidden} no cuenta.
Esto es 50\,\% más rápido \parencite{delta} y \autocite[véase][]{eps}.

\begin{figure}
\caption{Una figura \cite{figcite}.}
\end{figure}
\subsection{Detalles}
Por ejemplo, et al. no corta la frase.
\begin{itemize}
  \item Primer elemento de la lista con texto.
\end{itemize}
\end{document}
"""


def test_latex_sentences_keep_location_sections_and_multi_key_cites(tmp_path):
    draft = tmp_path / "draft.tex"
    draft.write_text(LATEX, encoding="utf-8")
    sentences = parse_draft(draft)
    texts = [item.text for item in sentences]
    assert texts[0] == "Los recuperadores densos superan a BM25."
    assert sentences[0].cite_keys == ["alpha", "beta"]
    assert sentences[0].line_start == 6
    assert sentences[0].section == "Estado del arte > Recuperación"
    assert sentences[1].cite_keys == ["gamma"]
    assert "$O(n^2)$" in sentences[1].text
    assert (sentences[1].line_start, sentences[1].line_end) == (6, 7)
    assert sentences[2].cite_keys == ["delta", "eps"]
    assert "50 % más rápido" in sentences[2].text
    all_keys = {key for item in sentences for key in item.cite_keys}
    assert not all_keys & {"preamble", "hidden", "figcite"}
    assert not any("comentada" in text or "figura" in text for text in texts)
    detail = next(item for item in sentences if item.text.startswith("Por ejemplo"))
    assert detail.text == "Por ejemplo, et al. no corta la frase."
    assert detail.section == "Estado del arte > Recuperación > Detalles"
    assert detail.line_start == 15
    assert texts[-1] == "Primer elemento de la lista con texto."


def test_markdown_sentences_and_pandoc_cites(tmp_path):
    draft = tmp_path / "draft.md"
    draft.write_text(
        "---\ntitle: T\n---\n# Intro\n\nDense models *outperform* BM25 [@a2020; @b2021, p. 4]. "
        "As @c2019 shows, my_var stays.\n\n## Método\n<!-- oculto @x -->\n"
        "```python\nx = 1. Y = 2.\n```\n- Usamos un [enlace](http://x) en la lista.\n",
        encoding="utf-8",
    )
    sentences = parse_draft(draft)
    assert sentences[0].text == "Dense models outperform BM25."
    assert sentences[0].cite_keys == ["a2020", "b2021"]
    assert sentences[0].line_start == 6 and sentences[0].section == "Intro"
    assert sentences[1].cite_keys == ["c2019"] and "my_var" in sentences[1].text
    assert sentences[-1].text == "Usamos un enlace en la lista."
    assert sentences[-1].section == "Intro > Método"
    assert all("x" not in item.cite_keys for item in sentences)


# ------------------------------------------------------------ bibliography

BIB = r"""
@string{foo = "bar"}
@inproceedings{alpha,
  title  = {{Alpha}: Dense Retrieval for {Open} Questions},
  author = {M{\"u}ller, Ana and Pérez, Luis},
  year   = 2020,
  eprint = {2101.00001},
}
@article{beta,
  title = "Beta Generators Reduce Hallucination",
  doi = {https://doi.org/10.1234/Beta.5},
  year = {2021}
}
@misc{gamma, title = {Something Not In The Library At All}, year = {2019}}
"""


def test_parse_bib_fields_and_identifiers():
    entries = parse_bib(BIB)
    assert set(entries) == {"alpha", "beta", "gamma"}
    assert entries["alpha"].title == "Alpha: Dense Retrieval for Open Questions"
    assert entries["alpha"].authors.startswith("Müller, Ana")
    assert entries["alpha"].year == "2020"
    assert entries["alpha"].arxiv_id == "2101.00001"
    assert entries["beta"].doi == "10.1234/beta.5"
    assert entries["beta"].title == "Beta Generators Reduce Hallucination"


def test_bib_entries_match_library_by_arxiv_doi_and_title():
    rows = [
        {"reference": "papers:2101.00001v2.pdf", "title": "untitled scan", "text": "Body",
         "word_offset": 0},
        {"reference": "zotero:ABCD1234", "title": "Some Zotero item", "word_offset": 0,
         "text": "Published as doi:10.1234/BETA.5 in a journal."},
        {"reference": "papers:theta.pdf", "title": "Theta: learning to rank, revisited",
         "text": "Intro", "word_offset": 0},
        {"reference": "notes:alpha.md", "title": "Alpha: Dense Retrieval for Open Questions",
         "text": "my notes", "word_offset": 0},
    ]
    catalog = library_catalog(rows)
    assert "notes:alpha.md" not in catalog
    entries = parse_bib(BIB)
    assert match_reference(entries["alpha"], catalog) == ("papers:2101.00001v2.pdf", "arxiv")
    assert match_reference(entries["beta"], catalog) == ("zotero:ABCD1234", "doi")
    theta = BibEntry("theta", "article", {"title": "{Theta}: Learning to Rank Revisited"})
    assert match_reference(theta, catalog) == ("papers:theta.pdf", "title")
    resolved = resolve_keys(["alpha", "gamma", "nobib"], entries, catalog)
    assert resolved["gamma"]["reference"] is None and resolved["gamma"]["in_bib"]
    assert resolved["nobib"] == {"reference": None, "method": "", "title": None, "in_bib": False}


def test_find_bib_files_uses_bibliography_command_and_folder(tmp_path):
    (tmp_path / "refs").mkdir()
    (tmp_path / "refs" / "main.bib").write_text(BIB, encoding="utf-8")
    (tmp_path / "local.bib").write_text("", encoding="utf-8")
    draft = tmp_path / "d.tex"
    draft.write_text(r"\bibliography{refs/main}", encoding="utf-8")
    names = [path.name for path in find_bib_files(draft)]
    assert names == ["main.bib", "local.bib"]


# ---------------------------------------------------------- classification

def _sentence(text, keys=(), sid=1):
    return Sentence(sid, "d.tex", 1, 1, "", text, list(keys))


def test_classifier_uses_llm_and_falls_back_to_heuristics():
    class Client:
        def __init__(self, fail):
            self.fail = fail

        def chat(self, model, system, prompt, schema):
            if self.fail:
                raise BackendError("down")
            items = json.loads(prompt)["sentences"]
            return {"items": [
                {"id": items[0]["id"], "label": "literature_claim",
                 "claim": "Dense retrievers outperform lexical baselines."},
                {"id": items[1]["id"], "label": "bogus", "claim": ""},
                # A claim copied from another sentence is discarded.
                {"id": items[3]["id"], "label": "literature_claim",
                 "claim": "Dense retrievers outperform lexical baselines on most datasets."},
            ]}

    sentences = [
        _sentence("Dense retrievers outperform lexical baselines on most datasets.", sid=1),
        _sentence("Hemos implementado el sistema con una arquitectura modular sencilla.", sid=2),
        _sentence("Queda pendiente evaluar el sistema con usuarios reales del grupo.", sid=3),
        _sentence("Los modelos generativos alucinan menos con contexto recuperado.", sid=4),
    ]
    labels = classify_sentences(Client(False), "m", sentences)
    assert labels[1] == {"label": "literature_claim",
                         "claim": "Dense retrievers outperform lexical baselines.", "method": "llm"}
    assert labels[4] == {"label": "literature_claim", "claim": "", "method": "llm"}
    assert labels[2]["method"] == "heuristic" and labels[2]["label"] == "other"
    assert labels[3]["label"] == "plan"
    fallback = classify_sentences(Client(True), "m", sentences)
    assert fallback[1] == {"label": "literature_claim", "claim": "", "method": "heuristic"}
    assert heuristic_label(_sentence("Short one.")) == "other"
    assert heuristic_label(_sentence("Our system is built as a modular pipeline here", ["k"])) == \
        "literature_claim"


# ------------------------------------------------------------- end to end

LIBRARY = [
    ("papers", "2101.00001.pdf", "Alpha: Dense Retrieval for Open Questions",
     "Alpha retrievers outperform lexical baselines on news data. The index uses product "
     "quantization to save memory."),
    ("papers", "beta.pdf", "Beta Generators Reduce Hallucination",
     "Beta generators reduce hallucination rate in long contexts. We evaluate on five corpora."),
    ("notes", "ideas.md", "Ideas", "Gamma models never converge on tiny datasets."),
]
DRAFT = r"""\section{Antecedentes}
Alpha retrievers outperform lexical baselines on news data \cite{alpha}.
Beta generators increase hallucination rate in long contexts \cite{beta}.
Beta generators reduce hallucination rate in long contexts.
Gamma models never converge on tiny datasets.
Alpha retrievers are trained only on cooking recipes \cite{alpha}.
Unknown widgets improve everything everywhere always \cite{missing}.
We implemented the whole pipeline in Python ourselves.
"""


def _words(text):
    return set(re.findall(r"[a-z]{4,}", text.casefold()))


class FakeClient:
    """Deterministic stand-in for Ollama: constant embeddings, rule-based chat."""

    def __init__(self):
        self.calls = {"classify": 0, "verify": 0, "audit": 0, "rewrite": 0}

    def models(self):
        return {"bge-m3:latest": "digest"}

    def embed(self, model, texts, *, cpu=False):
        return [[1.0, 0.0] for _ in texts]

    def chat(self, model, system, prompt, schema):
        properties = schema["properties"]
        payload = json.loads(prompt) if prompt.startswith("{") else {}
        if "queries" in properties:
            self.calls["rewrite"] += 1
            return {"queries": []}
        if "items" in properties:
            self.calls["classify"] += 1
            return {"items": [
                {"id": item["id"],
                 "label": "own_method" if "implemented" in item["text"] else "literature_claim",
                 "claim": ""}
                for item in payload["sentences"]
            ]}
        if "evidence" in properties:
            self.calls["verify"] += 1
            claim = _words(payload["claim"])
            evidence = []
            for passage in payload["passages"]:
                for number, text in passage["excerpts"].items():
                    if len(claim & _words(text)) >= 4 and number != "1":
                        relation = ("CONTRADICTS" if "increase" in payload["claim"]
                                    and "reduce" in text else "SUPPORTS")
                        if "cooking" in payload["claim"]:
                            continue
                        evidence.append({"passage_id": passage["passage_id"], "relation": relation,
                                         "excerpt_ids": [int(number)]})
            return {"claim": payload["claim"], "evidence": evidence}
        if "accepted" in properties:
            self.calls["audit"] += 1
            return {"accepted": [item["id"] for item in payload["candidates"]]}
        if "parts" in properties:
            self.calls["diagnose"] = self.calls.get("diagnose", 0) + 1
            return {"parts": [], "correction": ""}
        raise AssertionError(f"unexpected schema {schema}")


def _library(tmp_path, client):
    config = Config(backend_type="ollama", backend_url="http://ollama.test",
                    papers_path=tmp_path / "papers", notes_path=tmp_path / "notes")
    documents = [build_document(source_type=SourceType(kind), source_key=key, title=title, body=body)
                 for kind, key, title, body in LIBRARY]
    research = LocalResearch(config, tmp_path / ".research-rag" / "index.db", client)
    research.store.path.parent.mkdir(parents=True, exist_ok=True)
    research.sync(documents)
    return config, research


def _draft(tmp_path):
    folder = tmp_path / "tex"
    folder.mkdir()
    (folder / "refs.bib").write_text(BIB, encoding="utf-8")
    draft = folder / "draft.tex"
    draft.write_text(DRAFT, encoding="utf-8")
    return draft


def test_checker_routes_cited_uncited_and_contradicted_claims(tmp_path):
    client = FakeClient()
    _, research = _library(tmp_path, client)
    draft = _draft(tmp_path)
    report = ThesisChecker(research, cache_path=tmp_path / "cache.json").run(draft)
    by_line = {item["line_start"]: item for item in report["items"]}

    supported = by_line[2]
    assert supported["category"] == "cited_supported"
    assert supported["resolved"] == {"alpha": "papers:2101.00001.pdf"}
    assert supported["evidence"][0]["quote"] == "Alpha retrievers outperform lexical baselines on news data."

    contradicted = by_line[3]
    assert contradicted["category"] == "contradicted"
    assert contradicted["evidence"][0]["relation"] == "CONTRADICTS"
    assert contradicted["evidence"][0]["reference"] == "papers:beta.pdf"

    missing = by_line[4]
    assert missing["category"] == "uncited_supported"
    assert missing["suggestion"]["cite"] == r"\cite{beta}"
    assert missing["suggestion"]["quote"].startswith("Beta generators reduce")

    # Only paper families are searched: the notes file does not count as literature.
    assert by_line[5]["category"] == "no_evidence"
    assert by_line[6]["category"] == "cited_unsupported"
    assert by_line[7]["category"] == "cited_unsupported"
    assert by_line[7]["checked_references"] == []
    assert 8 not in by_line  # own method, not a claim

    unresolved = {entry["key"]: entry for entry in report["unresolved_keys"]}
    assert unresolved["missing"]["lines"] == [7] and not unresolved["missing"]["in_bib"]
    assert report["summary"]["contradicted"] == 1

    markdown = render_markdown(report)
    assert "## Contradicciones con la bibliografía (1)" in markdown
    assert r"`\cite{beta}`" in markdown
    assert "`missing` (líneas 7): no aparece en ningún .bib" in markdown
    assert markdown.index("Contradicciones") < markdown.index("Citas que no respaldan")


def test_checker_cache_reuses_results_and_rechecks_changed_sentences(tmp_path):
    client = FakeClient()
    _, research = _library(tmp_path, client)
    draft = _draft(tmp_path)
    cache = tmp_path / "cache" / "check.json"
    first = ThesisChecker(research, cache_path=cache).run(draft)
    calls = dict(client.calls)
    assert cache.is_file() and first["cache_hits"] == 0

    second = ThesisChecker(research, cache_path=cache).run(draft)
    assert client.calls == calls
    assert second["cache_hits"] == first["claims_checked"]
    assert [item["category"] for item in second["items"]] == [item["category"] for item in first["items"]]

    draft.write_text(DRAFT.replace("tiny datasets", "small datasets"), encoding="utf-8")
    third = ThesisChecker(research, cache_path=cache).run(draft)
    assert client.calls["classify"] == calls["classify"] + 1
    assert third["cache_hits"] == first["claims_checked"] - 1

    # A new index snapshot invalidates verifications but keeps classifications.
    stored = json.loads(cache.read_text(encoding="utf-8"))
    stored["index"] = "older-snapshot"
    cache.write_text(json.dumps(stored), encoding="utf-8")
    assert CheckCache(cache, "newer").checks == {} and CheckCache(cache, "newer").classes


def test_checker_limit_and_section_scope(tmp_path):
    client = FakeClient()
    _, research = _library(tmp_path, client)
    draft = _draft(tmp_path)
    checker = ThesisChecker(research)
    limited = checker.run(draft, limit=2)
    assert limited["claims_checked"] == 2 and limited["claims_skipped_by_limit"] == 4
    assert checker.run(draft, section="otra sección")["claims_checked"] == 0


def test_check_thesis_cli_json_and_markdown(tmp_path, monkeypatch):
    client = FakeClient()
    config, _ = _library(tmp_path, client)
    monkeypatch.chdir(tmp_path)
    save_config(config)
    draft = _draft(tmp_path)

    class Factory:
        def __init__(self, url):
            pass

        def __enter__(self):
            return client

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(cli, "OllamaClient", Factory)
    runner = CliRunner()
    result = runner.invoke(cli.app, ["check-thesis", str(draft), "--json", "--limit", "3"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["claims_checked"] == 3
    assert (tmp_path / ".research-rag" / "cache" / "check-thesis.json").is_file()

    out = tmp_path / "report.md"
    result = runner.invoke(cli.app, ["check-thesis", str(draft), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "# Revisión de afirmaciones: draft.tex" in result.stdout
    assert out.read_text(encoding="utf-8").startswith("# Revisión de afirmaciones")


def test_check_thesis_cli_reports_missing_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_config(Config(backend_type="ollama", backend_url="http://ollama.test"))
    draft = tmp_path / "d.tex"
    draft.write_text("Hola mundo con una frase larga suficiente.", encoding="utf-8")

    class Factory:
        def __init__(self, url):
            pass

        def __enter__(self):
            return FakeClient()

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(cli, "OllamaClient", Factory)
    result = CliRunner().invoke(cli.app, ["check-thesis", str(draft), "--json"])
    assert result.exit_code == 1
    assert "No local index" in json.loads(result.stdout)["error"]

def test_metadata_identifiers_and_citation_boundaries():
    catalog = library_catalog([
        {"reference": "papers:scan.pdf", "title": "Scan", "text": "body", "doi": "10.1234/EXAMPLE", "arxiv": "2401.12345v2"},
    ])
    assert match_reference(BibEntry("d", "article", {"doi": "10.1234/example"}), catalog) == ("papers:scan.pdf", "doi")
    assert match_reference(BibEntry("a", "article", {"eprint": "2401.12345"}), catalog) == ("papers:scan.pdf", "arxiv")
    items = parse_draft(Path("draft.tex"), r"First claim has $x=1.2$ and holds. \cite{a,b} Next claim is also true \footnote{See \cite{c}}.")
    assert len(items) == 2
    assert items[0].cite_keys == ["a", "b"]
    assert items[1].cite_keys == ["c"]


def test_miscited_and_trace_with_fake_client(tmp_path):
    client = FakeClient()
    _, research = _library(tmp_path, client)
    draft = _draft(tmp_path)
    draft.write_text("Beta generators reduce hallucination rate in long contexts \\cite{alpha}.\n", encoding="utf-8")
    item = ThesisChecker(research).run(draft)["items"][0]
    assert item["category"] == "miscited"
    assert item["suggestion"]["reference"] == "papers:beta.pdf"
    assert item["trace"]["resolved_citations"] == {"alpha": "papers:2101.00001.pdf"}
    assert item["trace"]["cited_hits"] and item["trace"]["library_hits"]
    assert item["trace"]["library_hits_verdict"] == "SUPPORTED"
    assert item["trace"]["verdict"] == "miscited"


def test_recall_classification_keeps_factual_sentences_even_if_model_rejects_them():
    class RejectingClient:
        def chat(self, model, system, prompt, schema):
            return {"items": [{"id": item["id"], "label": "other", "claim": ""}
                              for item in json.loads(prompt)["sentences"]]}

    sentences = [_sentence("Each passage is encoded separately and the decoder combines their representations.", sid=1),
                 _sentence("Models perform worse when relevant information appears in the middle.", sid=2),
                 _sentence("XYZ works.", sid=3),
                 _sentence("The measurement was 17.", sid=4),
                 _sentence("En este capitulo presentamos la estructura del documento.", sid=5),
                 _sentence("We plan to evaluate this approach in future work.", sid=6)]
    labels = classify_sentences(RejectingClient(), "m", sentences)
    assert all(labels[i]["label"] == "literature_claim" for i in range(1, 5))
    from research_rag.thesis import is_candidate
    assert not is_candidate(sentences[4]) and not is_candidate(sentences[5])


def test_cited_and_library_retrieval_pass_evidence_to_verifier():
    from types import SimpleNamespace

    class Research:
        config = SimpleNamespace(chat_model="fake")
        client = None
        def __init__(self):
            self.scoped_limit = 0
            self.library_options = None
            self.verified = []
        def _checked_index(self):
            return {"passages": []}
        def _reference_passages(self, reference, query, *, limit):
            self.scoped_limit = limit
            return [{"reference": reference, "word_offset": i} for i in range(limit)]
        def retrieve_passages(self, query, **kwargs):
            self.library_options = kwargs
            return [{"reference": "papers:other", "word_offset": 1}]
        def verify_hits(self, claim, hits, **kwargs):
            self.verified.append(hits)
            return {"verdict": "CONTRADICTED", "evidence": [], "audit_trace": []}

    research = Research()
    checker = ThesisChecker(research)
    sentence = _sentence("A named system updates its index during training.", ["source"])
    record = checker.check_claim(sentence, sentence.text, {"source": {"reference": "papers:source"}}, {}, "latex")
    assert research.scoped_limit > 3
    assert len(research.verified[0]) == research.scoped_limit
    assert record["category"] == "contradicted"
    checker.check_claim(_sentence("The model performs poorly on unseen domains."),
                        "The model performs poorly on unseen domains.", {}, {}, "latex")
    assert research.library_options["limit"] > 5
    assert research.verified[-1][0]["reference"] == "papers:other"


def test_synthetic_draft_keeps_uncited_assertions(tmp_path):
    from research_rag.thesis import is_candidate, parse_draft
    draft = tmp_path / "draft.tex"
    draft.write_text("Each passage is encoded separately and the decoder combines their representations.\n"
                     "Models perform worse when evidence appears in the middle of a context.\n", encoding="utf-8")
    sentences = parse_draft(draft, draft.read_text(encoding="utf-8"))
    assert len(sentences) == 2 and all(is_candidate(item) for item in sentences)


def test_bilingual_thesis_verification_uses_context_and_literal_span(tmp_path):
    class BilingualClient(FakeClient):
        def chat(self, model, system, prompt, schema):
            payload = json.loads(prompt)
            if "evidence" in schema["properties"]:
                assert "different languages" in system
                assert payload["claim"] == "El sistema reduce el error."
                return {"claim": payload["claim"], "evidence": [
                    {"passage_id": 1, "relation": "SUPPORTS", "excerpt_ids": [1, 2]}]}
            if "accepted" in schema["properties"]:
                candidate = payload["candidates"][0]
                assert "different languages" in system
                assert "passage_context" in candidate
                assert candidate["quote"] == "The system was tested.  Error decreased."
                return {"accepted": [candidate["id"]]}
            return super().chat(model, system, prompt, schema)

    _, research = _library(tmp_path, BilingualClient())
    hit = {"reference": "papers:test.pdf", "title": "Test", "excerpt":
           "The system was tested.  Error decreased.", "locator": "test"}
    result = ThesisChecker(research)._verify("El sistema reduce el error.", [hit])
    assert result["verdict"] == "SUPPORTED"
    assert result["evidence"][0]["excerpt"] == hit["excerpt"]


def test_only_actionable_findings_are_flagged(tmp_path):
    _, research = _library(tmp_path, FakeClient())
    report = ThesisChecker(research).run(_draft(tmp_path))
    by_line = {item["line_start"]: item for item in report["items"]}
    assert by_line[3]["flag"] is True
    assert by_line[4]["flag"] is False
    assert by_line[5]["flag"] is False
    assert by_line[6]["flag"] is True
    assert by_line[7]["flag"] is False


def test_numeric_cited_retrieval_prefers_matching_prose_and_context():
    from types import SimpleNamespace
    from research_rag.thesis import _numbers
    assert _numbers('0,5 % y 1.234') == _numbers('0.5 percent and 1,234')
    class Research:
        config = SimpleNamespace(chat_model='fake')
        client = None
        def _checked_index(self):
            return {'passages': [
                {'reference': 'papers:a', 'word_offset': 0, 'text': 'Figure 2: Overview.'},
                {'reference': 'papers:a', 'word_offset': 1, 'text': 'The experiment used a control group.'},
                {'reference': 'papers:a', 'word_offset': 2, 'text': 'The increase was 0.5 percent.'},
                {'reference': 'papers:a', 'word_offset': 3, 'text': 'This result was statistically significant.'}]}
        def _reference_passages(self, reference, query, *, limit):
            return [self._hit(self._checked_index()['passages'][0], 1, 'fake')]
        def _hit(self, row, score, method):
            return {**row, 'excerpt': row['text']}
    hits = ThesisChecker(Research())._cited_hits('El aumento fue del 0,5 %.', ['papers:a'])
    assert hits[0]['word_offset'] == 2
    assert {1, 3} <= {h['word_offset'] for h in hits}
    assert hits[-1]['word_offset'] == 0


def test_cited_contradiction_pass_requires_literal_quote():
    from types import SimpleNamespace
    class Research:
        config = SimpleNamespace(chat_model='fake')
        client = None
        def __init__(self): self.calls = 0
        def _checked_index(self): return {'passages': []}
        def _reference_passages(self, reference, query, *, limit):
            if 'fixed unchanged' in query:
                return [{'reference': reference, 'word_offset': 1, 'excerpt': 'The document encoder remains fixed.'}]
            return [{'reference': reference, 'word_offset': 0, 'excerpt': 'The model was trained.'}]
        def verify_hits(self, claim, hits, **kwargs):
            if 'specifically for CONTRADICTS' in kwargs['verify_system']:
                return {'verdict': 'CONTRADICTED', 'evidence': [{'reference': 'papers:a', 'relation': 'CONTRADICTS', 'excerpt': 'The document encoder remains fixed.'}]}
            return {'verdict': 'INSUFFICIENT_EVIDENCE', 'evidence': []}
        def retrieve_passages(self, *args, **kwargs): return []
    claim = 'El codificador de documentos se actualiza durante el entrenamiento.'
    result = ThesisChecker(Research()).check_claim(_sentence(claim, ['a']), claim, {'a': {'reference': 'papers:a'}}, {}, 'latex')
    assert result['category'] == 'contradicted'
    assert result['evidence'][0]['quote'] == 'The document encoder remains fixed.'
    assert result['trace']['contradiction_hits_verdict'] == 'CONTRADICTED'


def test_sentence_contradiction_paths_and_cited_precedence():
    from types import SimpleNamespace
    from research_rag.nli import NullNliScorer

    claim = "El sistema ajusta el encoder durante el entrenamiento."
    quote = "The encoder remains frozen during training."
    hit = {"reference": "papers:a", "title": "A", "excerpt": quote,
           "locator": "page 3", "word_offset": 1}

    class Client:
        def __init__(self):
            self.calls = []
        def chat(self, model, system, prompt, schema):
            payload = json.loads(prompt)
            self.calls.append(payload)
            return {"accepted": [1]}

    class Scorer:
        def __init__(self, value):
            self.value = value
        def score(self, pairs):
            assert pairs == [(quote, claim)]
            return [{"contradiction": self.value} for _ in pairs]

    class Research:
        config = SimpleNamespace(chat_model="fake", contradict_accept=0.8, borderline_low=0.4)
        def __init__(self, scorer):
            self.nli_scorer = scorer
            self.client = Client()
        def _checked_index(self):
            return {"passages": []}
        def _reference_passages(self, reference, query, *, limit):
            return [hit]
        def retrieve_passages(self, query, **kwargs):
            return [hit]
        def verify_hits(self, claim, hits, **kwargs):
            return {"verdict": "INSUFFICIENT_EVIDENCE", "evidence": []}

    for scorer, calls in [(Scorer(0.9), 1), (NullNliScorer(), 1)]:
        research = Research(scorer)
        checker = ThesisChecker(research)
        result = checker.check_claim(_sentence(claim, ["a"]), claim,
                                     {"a": {"reference": "papers:a"}}, {}, "latex")
        assert result["category"] == "contradicted"
        assert result["evidence"][0]["quote"] == quote
        assert result["evidence"][0]["locator"] == "page 3"
        # The contradiction audit, apart from the later part-by-part diagnosis.
        assert len([call for call in research.client.calls if "candidates" in call]) == calls
        uncited = checker.check_claim(_sentence(claim), claim, {}, {}, "latex")
        assert uncited["category"] == "contradicted"

    research = Research(Scorer(0.1))
    assert ThesisChecker(research)._sentence_contradictions(claim, [hit])
    assert research.client.calls


def test_nli_contradiction_requires_shared_entity_and_audit():
    from types import SimpleNamespace
    class Scorer:
        def score(self, pairs):
            return [{"contradiction": 0.99} for _ in pairs]
    class Client:
        def __init__(self): self.calls = []
        def chat(self, model, system, prompt, schema):
            self.calls.append(json.loads(prompt))
            return {"accepted": []}
    class Research:
        config = SimpleNamespace(chat_model="fake", contradict_accept=0.8)
        nli_scorer = Scorer()
        client = Client()
        def _checked_index(self): return {"passages": []}
    checker = ThesisChecker(Research())
    unrelated = {"reference": "papers:a", "excerpt": "The patients received treatment."}
    related = {"reference": "papers:b", "excerpt": "The encoder remained frozen."}
    assert checker._sentence_contradictions("The encoder was updated.", [unrelated, related]) == []
    assert [c["quote"] for c in checker.client.calls[0]["candidates"]] == [related["excerpt"]]

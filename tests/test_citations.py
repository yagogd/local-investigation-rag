import json
from contextlib import nullcontext
from types import SimpleNamespace

from typer.testing import CliRunner

from research_rag import citations, cli


def test_records_keys_exports_and_fallbacks(tmp_path):
    rows = [
        {'reference': 'zotero:B', 'title': 'The Café {Data} & AI', 'authors': ['José García'],
         'year': '2021', 'publication': 'Journal', 'doi': '10.1234/abc', 'item_type': 'journalArticle'},
        {'reference': 'zotero:A', 'title': 'The Café {Data} & AI', 'authors': ['José García'], 'year': '2021'},
        {'reference': 'papers:a.pdf', 'text': 'doi: 10.1234/example. arXiv:2101.12345v2'},
        {'reference': 'code:main.py', 'line_start': 3, 'line_end': 8},
    ]
    records = citations.citation_records(['zotero:B', 'zotero:A', 'zotero:B', 'papers:a.pdf', 'code:main.py'], rows,
                                         config=SimpleNamespace(code_path=tmp_path))
    assert [r['key'] for r in records[:2]] == ['garcia2021cafea', 'garcia2021cafe']
    assert len(records) == 4
    assert records[2]['doi'] == '10.1234/example'
    assert records[2]['arxiv'] == '2101.12345v2'
    assert records[3]['url'].endswith('main.py#L3-L8')
    bib = citations.to_bibtex(records)
    assert r"Caf{\'e} \{Data\} \& AI" in bib
    assert '@article{garcia2021cafea' in bib and 'journal = {Journal}' in bib
    csl = json.loads(citations.to_csl_json(records))
    assert csl[0]['author'][0] == {'family': 'García', 'given': 'José'}
    assert csl[0]['DOI'] == '10.1234/abc'
    ris = citations.to_ris(records)
    assert 'TY  - JOUR' in ris and 'DO  - 10.1234/abc' in ris and 'ER  - ' in ris
    assert citations.build_citation('notes:missing.md', [])['title'] == 'missing.md'


def test_cli_formats_with_fake_client(monkeypatch):
    evidence = [{'reference': 'papers:a.pdf', 'title': 'Paper', 'excerpt': 'quoted', 'page': 7, 'section': 'Results'},
                {'reference': 'papers:a.pdf', 'title': 'Paper', 'excerpt': 'other', 'page': 9, 'section': 'Discussion'}]
    result = {'status': 'retrieved', 'answer': 'Claim [2]', 'claims': [{'statement': 'Claim', 'citation': 2}], 'evidence': evidence}
    class FakeResearch:
        def __init__(self, config, path, client): self.config = config
        def ask(self, workspace, question): return result
        def deep_research(self, question):
            return {**result, 'answer': '| Comparison | [2] |', 'claims': [], 'rows': []}
        def verify_claim(self, workspace, question): return result
        def literature(self, topic): return result
        def search_expanded(self, query, **kwargs): return evidence
        def _read_index(self): return {'passages': evidence}
    monkeypatch.setattr(cli, 'load_config', lambda: SimpleNamespace(backend_type='ollama', workspace='test'))
    monkeypatch.setattr(cli, 'create_research_client', lambda *args, **kwargs: nullcontext(object()))
    monkeypatch.setattr(cli, 'LocalResearch', FakeResearch)
    runner = CliRunner()
    deep = ['ask', 'compare', '--deep', '--format']
    doc = json.loads(runner.invoke(cli.app, deep + ['json']).output)
    assert not doc['abstained'] and doc['references'][0]['reference'] == 'papers:a.pdf'
    assert '| Comparison | [1, p. 9] |' in runner.invoke(cli.app, deep + ['markdown']).output
    assert '@' in runner.invoke(cli.app, deep + ['bibtex']).output
    for command in ('ask', 'verify', 'literature', 'search'):
        out = runner.invoke(cli.app, [command, 'test', '--format', 'json'])
        assert out.exit_code == 0, out.output
        doc = json.loads(out.output)
        assert set(doc) == {'answer', 'claims', 'references', 'abstained'}
        assert len(doc['references']) == 1 and not doc['abstained']
        if command != 'search':
            assert doc['claims'][0] == {'text': 'Claim', 'citations': [{'reference': 'papers:a.pdf', 'quote': 'other', 'page': 9, 'section': 'Discussion', 'relation': 'supports'}]}
            md = runner.invoke(cli.app, [command, 'test', '--format', 'markdown'])
            assert md.exit_code == 0 and 'Claim [1, p. 9]' in md.output
        plain = runner.invoke(cli.app, [command, 'test'])
        explicit = runner.invoke(cli.app, [command, 'test', '--format', 'text'])
        assert plain.exit_code == explicit.exit_code == 0
        assert plain.output == explicit.output


def test_cite_cli_exports_and_unknown_reference(monkeypatch):
    class FakeStore:
        def __init__(self, path): pass
        def exists(self): return True
        def rows(self): return [{'reference': 'zotero:ABC', 'title': 'A Study', 'authors': ['Ada Smith'], 'year': '2020'}]
    monkeypatch.setattr(cli, 'load_config', lambda: SimpleNamespace())
    monkeypatch.setattr(cli, 'IndexStore', FakeStore)
    runner = CliRunner()
    for fmt, expected in [('bibtex', '@article{smith2020study'), ('csl', '"id": "smith2020study"'), ('ris', 'TY  - GEN')]:
        out = runner.invoke(cli.app, ['cite', 'zotero:ABC', '--format', fmt])
        assert out.exit_code == 0 and expected in out.output
    out = runner.invoke(cli.app, ['cite', 'zotero:MISSING'])
    assert out.exit_code != 0 and 'No indexed document matches' in out.output


def test_pdf_arxiv_bibtex_and_literal_identifiers():
    record = citations.build_citation("papers:2307.03172.pdf", [{
        "title": "A Study of Context", "authors": ["Ana P\u00e9rez"],
        "reference": "papers:2307.03172.pdf",
    }])
    record["url"] = "file:///paper_folder/test.pdf#page=1"
    bib = citations.to_bibtex([record])
    assert "@misc{perez2023study" in bib
    assert "eprint = {2307.03172}" in bib
    assert "archivePrefix = {arXiv}" in bib
    assert "url = {file:///paper_folder/test.pdf#page=1}" in bib
    record["doi"] = "10.1234/a_b"
    assert "doi = {10.1234/a_b}" in citations.to_bibtex([record])

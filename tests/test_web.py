import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from research_rag.web.server import Backend, create_app, safe_file_links, serve


class Fake:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def call(self, operation, **args):
        if operation == 'sync':
            self.started.set()
            self.release.wait(5)
        return {'operation': operation, **args}

    def digest(self):
        return {'suggestions': ['example']}


@pytest.fixture
def client():
    backend = Fake()
    with TestClient(create_app(backend), base_url='http://127.0.0.1') as client:
        client.backend = backend
        yield client
        backend.release.set()


HEADERS = {'X-Research-Rag': '1'}


def test_queries_and_other_endpoints(client):
    for op in ('ask', 'search', 'verify'):
        result = client.post('/api/query/' + op, json={'text': 'question'}, headers=HEADERS)
        assert result.status_code == 200 and result.json()['operation'] == op
    for op, data in [('links', {'target': 'x.py'}), ('coverage', {'reference': 'papers:x'}), ('cite', {'references': ['papers:x']})]:
        assert client.post('/api/' + op, json=data, headers=HEADERS).json()['operation'] == op
    assert client.get('/api/sources').json()['operation'] == 'sources'
    assert client.get('/api/digest').json()['suggestions'] == ['example']
    assert client.get('/').status_code == 200
    assert client.get('/api/settings', headers={'Accept-Language': 'es-ES, en;q=0.8'}).json() == {'language': 'es'}
    assert client.get('/api/settings', headers={'Accept-Language': 'en'}).json() == {'language': 'en'}
    assert client.post('/api/query/ask', json={'text': 'x'}).status_code == 403
    assert client.post('/api/query/ask', json={'text': 'x'}, headers={**HEADERS, 'Origin': 'http://evil.example'}).status_code == 403
    assert client.get('/', headers={'Host': 'evil.example'}).status_code == 403
    assert client.post('/api/query/ask', json={'text': 'x', 'abstention': 'bad'}, headers=HEADERS).status_code == 422
    assert client.post('/api/query/ask', json={'text': '   '}, headers=HEADERS).status_code == 422


def test_sync_job_single_flight(client):
    assert client.post('/api/sync', json={}, headers=HEADERS).status_code == 200
    assert client.backend.started.wait(2)
    assert client.get('/api/job').json()['state'] == 'running'
    assert client.post('/api/sync', json={}, headers=HEADERS).status_code == 409
    client.backend.release.set()
    for _ in range(100):
        job = client.get('/api/job').json()
        if job['state'] != 'running':
            break
    assert job['state'] == 'completed'


def test_safe_file_links(tmp_path):
    root = tmp_path / 'papers'; root.mkdir()
    config = SimpleNamespace(papers_path=root, code_path=None, notes_path=None)
    good = (root / 'paper.pdf').as_uri() + '#page=2'
    bad = (root / '..' / 'secret.pdf').absolute().as_uri()
    assert safe_file_links({'good': good, 'bad': bad, 'unc': 'file://evil/secret.pdf'}, config) == {'good': good, 'bad': None, 'unc': None}


def test_link_roots_are_lazy_and_resolved_once_per_response(tmp_path, monkeypatch):
    root = tmp_path / 'papers'
    config = SimpleNamespace(papers_path=root)
    urls = [(root / f'{i}.pdf').as_uri() for i in range(10)]
    resolved = []
    original = Path.resolve

    def resolve(path, *args, **kwargs):
        resolved.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', resolve)
    assert safe_file_links([{'attachment_path': urls[0], 'title': 'A'}], config) == [{'title': 'A'}]
    assert not resolved
    assert safe_file_links({'nested': [urls]}, config) == {'nested': [urls]}
    assert resolved.count(root) == 1


def test_backend_skips_unneeded_passage_reads_and_keeps_diagnostics(monkeypatch):
    from research_rag.web import server
    backend = Backend()
    config = SimpleNamespace(workspace='test', backend_url='http://ollama.test', reranker='off')
    failure = {'status': 'no_evidence', 'evidence': [], 'failure_stage': 'audit',
               'failure_reason': 'audit_rejected'}
    research = SimpleNamespace(
        _read_index=lambda: pytest.fail('unexpected passage read'),
        _store_meta=lambda: {'indexed_at': 'test'},
        sync=lambda docs: {'count': len(docs)},
        ask=lambda *args, **kwargs: failure.copy(),
        search_expanded=lambda *args, **kwargs: [],
    )
    monkeypatch.setattr(backend, 'research', lambda: nullcontext((research, config)))
    monkeypatch.setattr(server, 'scan_sources', lambda config: [])
    monkeypatch.setattr(server, 'link_code_to_papers', lambda research, target: target)
    monkeypatch.setattr(server, 'paper_coverage', lambda research, ref: ref)
    monkeypatch.setattr('httpx.get', lambda *args, **kwargs: SimpleNamespace(is_success=True))
    assert backend.status()['index_present']
    assert backend.call('sync') == {'count': 0}
    assert backend.call('links', target='example.py') == 'example.py'
    assert backend.call('coverage', reference='papers:x') == 'papers:x'
    assert backend.call('search', text='example')['status'] == 'no_match'
    result = backend.call('ask', text='example')
    assert result['abstained']
    assert (result['failure_stage'], result['failure_reason']) == ('audit', 'audit_rejected')


def test_only_checks_pdf_once_for_cited_item(monkeypatch, tmp_path):
    pdf = tmp_path / 'private.pdf'
    checked = []

    def is_file(path):
        checked.append(path)
        return True

    monkeypatch.setattr(Path, 'is_file', is_file)
    result = {'evidence': [{'reference': 'zotero:A'}]}
    Backend._mark_local_pdfs(result, [
        {'reference': 'zotero:A', 'attachment_path': str(pdf)},
        {'reference': 'zotero:A', 'attachment_path': str(pdf)},
        {'reference': 'zotero:B', 'attachment_path': str(tmp_path / 'other.pdf')},
    ])
    assert checked == [pdf]
    assert result['evidence'][0] == {'reference': 'zotero:A', 'local_pdf': True}


def test_serve_binds_loopback(monkeypatch):
    import uvicorn
    args = {}
    monkeypatch.setattr(uvicorn, 'run', lambda app, **kwargs: args.update(kwargs))
    serve()
    assert args == {'host': '127.0.0.1', 'port': 8765}


def test_indexed_source_access(tmp_path, monkeypatch):
    from contextlib import contextmanager
    papers = tmp_path / 'papers'; papers.mkdir()
    code = tmp_path / 'code'; code.mkdir()
    (papers / 'paper.pdf').write_bytes(b'%PDF-1.4 example')
    zotero_pdf = tmp_path / 'zotero.pdf'
    zotero_pdf.write_bytes(b'%PDF-1.4 zotero')
    (code / 'example.py').write_text('one\ntwo\nthree\n', encoding='utf-8')
    (tmp_path / 'secret.txt').write_text('secret')
    config = SimpleNamespace(papers_path=papers, code_path=code, notes_path=None)
    rows = [{'reference': 'papers:paper.pdf'}, {'reference': 'code:example.py'},
            {'reference': 'zotero:ITEM1', 'attachment_path': str(zotero_pdf)},
            {'reference': 'zotero:ITEM2'},
            {'reference': 'code:../secret.txt'}]
    backend = Backend()
    @contextmanager
    def research():
        yield SimpleNamespace(_read_index=lambda: {'passages': rows}), config
    monkeypatch.setattr(backend, 'research', research)
    with TestClient(create_app(backend), base_url='http://127.0.0.1') as client:
        pdf = client.get('/api/source/papers%3Apaper.pdf')
        assert pdf.status_code == 200 and pdf.content.startswith(b'%PDF')
        assert pdf.headers['content-type'] == 'application/pdf'
        assert pdf.headers['content-disposition'] == 'inline'
        assert client.get('/api/source/zotero%3AITEM1').content == b'%PDF-1.4 zotero'
        assert client.get('/api/source/zotero%3AITEM2').status_code == 404
        assert client.get('/api/source/code%3Aexample.py').text.splitlines() == ['one', 'two', 'three']
        for ref in ('code:../secret.txt', 'code:/secret.txt', 'code:unknown.py', '../secret.txt'):
            from urllib.parse import quote
            assert client.get('/api/source/' + quote(ref, safe='')).status_code == 404
        assert client.get('/viewer?ref=code%3Aexample.py').status_code == 200
        viewer = client.get('/viewer.js').text
        assert "source-line.highlight" in viewer and "location.hash.match" in viewer
        assert 'item.local_pdf' in client.get('/app.js').text


def test_zotero_pdf_availability_does_not_expose_local_path(tmp_path):
    pdf = tmp_path / 'private.pdf'
    pdf.write_bytes(b'%PDF-1.4 private')
    result = {'evidence': [{'reference': 'zotero:ITEM1'}, {'reference': 'zotero:ITEM2'}]}
    marked = Backend._mark_local_pdfs(result, [
        {'reference': 'zotero:ITEM1', 'attachment_path': str(pdf)},
        {'reference': 'zotero:ITEM2', 'attachment_path': str(tmp_path / 'missing.pdf')},
    ])
    assert marked['evidence'] == [{'reference': 'zotero:ITEM1', 'local_pdf': True},
                                   {'reference': 'zotero:ITEM2'}]
    assert str(pdf) not in str(marked)
    marked['evidence'][0]['attachment_path'] = str(pdf)
    assert str(pdf) not in str(safe_file_links(marked, SimpleNamespace()))


def test_status_with_fake_backend():
    class StatusFake(Fake):
        def status(self):
            return {'index_present': False, 'ollama_reachable': False, 'reranker_enabled': False}
    with TestClient(create_app(StatusFake()), base_url='http://127.0.0.1') as client:
        assert client.get('/api/status').json() == {'index_present': False, 'ollama_reachable': False, 'reranker_enabled': False}
        script = client.get('/app.js').text
        assert 'No index found' in script and 'Ollama is unreachable' in script
        assert 'abstention is unavailable' in script and "$('#sync').click()" in script

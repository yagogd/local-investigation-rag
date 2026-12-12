import importlib.util
from pathlib import Path

import pytest

from research_rag.config import Config
from research_rag.hashing import sha256
from research_rag.local import LocalResearch
from research_rag.models import SourceType
from research_rag.normalize import build_document
from research_rag.retrieval import context_header
from research_rag.text import normalize_quote


@pytest.mark.parametrize(('left', 'right'), [
    ('o\ufb03ce', 'office'),
    ('\uff21', 'a'),
    ('exam-\nple', 'example'),
    ('exam-\r\n  ple', 'example'),
    ('a\n \t b', 'a b'),
    ('\u201cHi\u201d \u2018there\u2019', '"hi" \'there\''),
    ('a\u2014b \u2010 c\u2011d', 'a-b - c-d'),
])
def test_quote_normalization(left, right):
    assert normalize_quote(left) == normalize_quote(right)


def test_validator_checks_synthetic_sources_with_same_normalization(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'benchmarks' / 'corpus-b' / 'validate.py'
    spec = importlib.util.spec_from_file_location('corpus_b_validate', path)
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    monkeypatch.setattr(validator, 'NOTES_ROOT', tmp_path)
    (tmp_path / 'fixture.md').write_text('An office has an example and “quotes”.', encoding='utf-8')
    case = {'id': 'fixture', 'gold_quote': {'notes:fixture.md': 'O\ufb03ce has an exam-\nple'},
            'expected_evidence_phrases': {'notes:fixture.md': ['"QUOTES"', 'missing text']}}
    errors, checked = validator.check_quotes([case], tmp_path, False)
    assert checked == 3
    assert len(errors) == 1 and 'missing text' in errors[0]


@pytest.mark.parametrize(('reference', 'section', 'expected'), [
    ('papers:paper.pdf', '3 Method > 3.2 Loss', 'Section: 3 Method > 3.2 Loss'),
    ('notes:note.md', 'Notes > Detail', 'Section: Notes > Detail'),
    ('code:src/model.py', 'Model.loss', 'File: src/model.py'),
])
def test_context_header(reference, section, expected):
    header = context_header({'reference': reference, 'title': 'A title', 'section': section})
    assert 'Title: A title' in header and f'Source: {reference.split(":")[0]}' in header
    assert expected in header and f'Section: {section}' in header


class Embedder:
    def __init__(self):
        self.inputs = []

    def models(self):
        return {'bge-m3:latest': 'digest'}

    def embed(self, model, texts, *, cpu=False):
        self.inputs.extend(texts)
        return [[1.0, 0.0] for _ in texts]


def test_headers_indexed_but_not_quoted_and_flag_restores_input(tmp_path):
    client = Embedder()
    config = Config(backend_type='ollama')
    backend = LocalResearch(config, tmp_path / 'index.db', client)
    doc = build_document(source_type=SourceType.CODE, source_key='rarepath/model.py',
                         title='Model', body='def compute():\n    return 17\n')
    backend.sync([doc])
    row = backend.store.rows()[0]
    assert 'File: rarepath/model.py' in row['context_header']
    assert row['hash'] == sha256(client.inputs[-1])
    assert backend.store.bm25('rarepath', 5)
    assert row['context_header'] not in backend._passage(row)['excerpt']
    original_hash = row['hash']
    renamed = build_document(source_type=SourceType.CODE, source_key='otherpath/model.py',
                             title='Model', body='def compute():\n    return 17\n')
    assert backend.sync([renamed])['embedded'] == 1
    renamed_row = backend.store.rows()[0]
    assert renamed_row['text'] == row['text']
    assert renamed_row['hash'] != original_hash
    config.context_headers = False
    assert backend.sync([doc])['embedded'] == 1
    row = backend.store.rows()[0]
    assert row['context_header'] == ''
    assert client.inputs[-1] == row['text']
    assert row['hash'] == sha256(row['text']) != original_hash
    assert not backend.store.bm25('rarepath', 5)


def test_quote_in_ignores_pdf_spacing_and_hyphenation():
    from research_rag.text import quote_in
    assert quote_in("returning top 100 pas- sages", "Returning top 100 passages per question")
    assert quote_in("This creates B train- ing instances", "this createsB training instances")
    assert quote_in("zero-shot performances", "the best zeroshot performances")
    assert quote_in("B\u2212 1 negative", "there are B-1 negative passages")
    assert not quote_in("", "anything")
    assert not quote_in("dense retrieval wins", "sparse retrieval wins")


def test_quote_does_not_merge_ordinary_words():
    from research_rag.text import quote_in
    assert not quote_in("the rapist", "therapist")
    assert not quote_in("one word", "oneword")
    assert not quote_in("THE RAPIST", "THERAPIST")

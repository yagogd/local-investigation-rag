from research_rag.chunking import chunk_document, TARGET_MAX_WORDS
from research_rag.models import SourceType
from research_rag.normalize import build_document
from research_rag.sources.papers import normalize_pages, _order_blocks


def doc(key, body, kind=SourceType.CODE):
    return build_document(source_type=kind, source_key=key, title=key, body=body, metadata={}, project="test")


def test_normalize_pdf_pages():
    pages = ["Header\nA ﬁne ap-\nproximately state-of-the-art BERT-\nbase.\nFooter\n1",
             "Header\nApproximately text.\nFooter\n2", "Header\nMore text.\nFooter\n3"]
    result = normalize_pages(pages)
    assert len(result) == 3
    assert "A fine approximately state-of-the-art BERT-base." in result[0]
    assert all("Header" not in p and "Footer" not in p for p in result)
    assert all(not p.endswith(str(i)) for i, p in enumerate(result, 1))


def test_columns():
    blocks = [(0, 0, 40, 10, "left 1"), (60, 0, 100, 10, "right 1"),
              (0, 20, 40, 30, "left 2"), (60, 20, 100, 30, "right 2")]
    assert [b[4] for b in _order_blocks(blocks)] == ["left 1", "left 2", "right 1", "right 2"]


def test_structured_entries_and_line_ranges():
    for key, body, expected, line in [
        ("a.json", '{\n  "run": {\n    "mrr": 0.75\n  }\n}', 'run.mrr = 0.75', 3),
        ("a.yaml", 'run:\n  mrr: 0.75\n', 'run.mrr = 0.75', 2),
        ("a.csv", 'run,mrr\nx,0.75\n', 'run = x | mrr = 0.75', 2),
    ]:
        chunks = chunk_document(doc(key, body))
        entry = next(c for c in chunks if expected in c['text'])
        assert entry['line_start'] == line == entry['line_end']
        assert '0.75' in entry['body']


def test_latex_table_companion_keeps_literal():
    body = '\\begin{tabular}{lc}\nModel & MRR \\\\\nRun X & 0.75 \\\\\n\\end{tabular}'
    chunks = chunk_document(doc('paper.tex', body))
    assert any('Run X | MRR: 0.75' in c['text'] and body in c['body'] for c in chunks)


def test_markdown_table_is_not_split():
    table = '| Model | Score |\n| --- | --- |\n| A | 0.75 |\n| B | 0.85 |'
    body = ' '.join(['word'] * (TARGET_MAX_WORDS - 10)) + '\n' + table + '\n' + ' '.join(['more'] * 80)
    chunks = chunk_document(doc('paper.pdf', body, SourceType.PAPERS))
    assert any(table in c['body'] for c in chunks)


def test_page_boundaries_remain_attributable():
    chunks = chunk_document(doc('p.pdf', 'First page text.\n\f\nSecond page text.', SourceType.PAPERS))
    assert [(c['page'], c['body']) for c in chunks] == [(1, 'First page text.'), (2, 'Second page text.')]


def test_retrieval_companion_does_not_appear_in_evidence():
    from research_rag.local import LocalResearch
    chunk = next(c for c in chunk_document(doc('a.csv', 'run,mrr\nx,0.75\n')) if 'run = x' in c['text'])
    from research_rag.config import Config
    engine = object.__new__(LocalResearch)
    engine.config = Config()
    row = {**chunk, 'item_type': None}
    result = engine._passage(row)
    assert 'run = x' not in result['excerpt']
    assert 'x,0.75' in result['excerpt']

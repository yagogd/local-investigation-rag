"""Tests for the PDF folder source, Zotero local PDFs and page-aware locators."""

import json
from pathlib import Path

import httpx

from research_rag.chunking import chunk_document
from research_rag.config import Config, load_config, save_config
from research_rag.local import LocalResearch
from research_rag.sources.papers import read_pdf, scan_papers
from research_rag.sources.zotero import ZoteroClient
from research_rag.sync import scan_sources


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(path: Path, pages: list[list[str]], *, title: str | None = None,
             heading_size: int | None = None) -> Path:
    """Write a minimal text PDF: one Helvetica text stream per page.

    With ``heading_size`` the first line of the first page is set in a larger font.
    """
    objects: list[bytes] = []
    page_ids = [4 + 2 * i for i in range(len(pages))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for index, lines in enumerate(pages):
        commands = ["BT", "72 740 Td", "16 TL"]
        for number, line in enumerate(lines):
            size = heading_size if heading_size and index == 0 and number == 0 else 11
            commands.append(f"/F1 {size} Tf ({_escape(line)}) Tj T*")
        commands.append("ET")
        stream = "\n".join(commands).encode("latin-1")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_ids[index] + 1} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    info_id = None
    if title:
        objects.append(f"<< /Title ({_escape(title)}) >>".encode("latin-1"))
        info_id = len(objects)
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    output += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    trailer = f"<< /Size {len(objects) + 1} /Root 1 0 R"
    trailer += f" /Info {info_id} 0 R >>" if info_id else " >>"
    output += f"trailer\n{trailer}\nstartxref\n{xref}\n%%EOF\n".encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(output))
    return path


PAGES = [
    ["Abstract", "We study generic signals in streams.", "",
     "1 Introduction", "Streams change over time and models degrade."],
    ["3 Results", "The detector reached an accuracy of 91 percent.", "",
     "References", "[1] A. Author. Prior work. 2020."],
]


def test_read_pdf_extracts_pages_and_metadata_title(tmp_path):
    pdf = make_pdf(tmp_path / "paper.pdf", PAGES, title="Generic Stream Study")
    content = read_pdf(pdf)
    assert content.title == "Generic Stream Study"
    assert len(content.pages) == 2
    assert "accuracy of 91 percent" in content.pages[1]
    assert content.text.count("\f") == 1


def test_pdf_title_falls_back_to_large_line_then_filename(tmp_path):
    large = make_pdf(tmp_path / "large.pdf", [["Detecting Change In Streams", "body text here"]],
                     heading_size=24)
    assert read_pdf(large).title == "Detecting Change In Streams"
    plain = make_pdf(tmp_path / "plain" / "my-paper.pdf", [["x", "y"]])
    docs = scan_papers(plain.parent, project="p")
    assert docs[0].title == "my-paper"


def test_scan_papers_builds_documents_with_page_aware_chunks(tmp_path):
    root = tmp_path / "pdfs"
    make_pdf(root / "sub" / "study.pdf", PAGES, title="Generic Stream Study")
    (root / "broken.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    (root / "notes.txt").write_text("ignored", encoding="utf-8")
    docs = scan_papers(root, project="p")
    assert [doc.source_key for doc in docs] == ["sub/study.pdf"]
    doc = docs[0]
    assert doc.source_type.value == "papers"
    assert doc.metadata["coverage"] == "full_text"
    assert doc.metadata["item_type"] == "pdf"
    assert doc.metadata["pages"] == 2
    chunks = chunk_document(doc, include_references=True)
    by_section = {chunk["section"]: chunk for chunk in chunks}
    assert by_section["3 Results"]["page"] == 2
    assert by_section["3 Results"]["reference"] == "papers:sub/study.pdf"
    assert by_section["References"]["excluded"]
    assert all(chunk["page"] in {1, 2} for chunk in chunks)
    assert chunks[0]["page"] == 1


def test_config_roundtrip_papers_path_and_zotero_data_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_config(Config(papers_path=Path("C:/papers"), zotero_data_dir=Path("D:/Zotero")))
    loaded = load_config()
    assert loaded.papers_path == Path("C:/papers")
    assert loaded.zotero_data_dir == Path("D:/Zotero")
    save_config(Config())
    assert load_config().papers_path is None


def test_scan_sources_includes_papers_folder(tmp_path):
    make_pdf(tmp_path / "pdfs" / "a.pdf", PAGES, title="Generic Stream Study")
    docs = scan_sources(Config(papers_path=tmp_path / "pdfs"))
    assert [f"{d.source_type.value}:{d.source_key}" for d in docs] == ["papers:a.pdf"]


# ------------------------------------------------------------------ Zotero PDFs
ITEM = {"key": "ITEM1", "data": {"itemType": "journalArticle", "title": "A paper", "creators": []}}


def _zotero(children, *, data_dir, fulltext_calls):
    def handler(request):
        path = request.url.path
        if path == "/api/users/0/collections/C1/items/top":
            return httpx.Response(200, json=[ITEM])
        if path == "/api/users/0/items/ITEM1/children":
            return httpx.Response(200, json=children)
        if path.endswith("/fulltext"):
            fulltext_calls.append(path)
            return httpx.Response(200, json={"content": "Indexed full text"})
        return httpx.Response(404)

    return ZoteroClient(transport=httpx.MockTransport(handler), data_dir=data_dir)


def _pdf_child(path_value, key="ATT1", href=None):
    child = {"key": key, "data": {"itemType": "attachment", "contentType": "application/pdf",
                                  "path": path_value}}
    if href:
        child["links"] = {"enclosure": {"href": href}}
    return child


def test_zotero_prefers_local_pdf_from_storage(tmp_path):
    data_dir = tmp_path / "Zotero"
    make_pdf(data_dir / "storage" / "ATT1" / "paper.pdf", PAGES)
    calls = []
    client = _zotero([_pdf_child("storage:paper.pdf")], data_dir=data_dir, fulltext_calls=calls)
    doc, = client.scan("C1", project="p")
    assert calls == []
    assert doc.metadata["coverage"] == "full_text"
    assert doc.metadata["pages"] == 2
    pages = {c["section"]: c["page"] for c in chunk_document(doc)}
    assert pages["3 Results"] == 2


def test_zotero_falls_back_to_fulltext_when_pdf_is_missing(tmp_path):
    calls = []
    client = _zotero([_pdf_child("storage:missing.pdf")], data_dir=tmp_path, fulltext_calls=calls)
    doc, = client.scan("C1", project="p")
    assert calls == ["/api/users/0/items/ATT1/fulltext"]
    assert "Indexed full text" in doc.content
    assert "pages" not in doc.metadata


def test_zotero_attachment_path_resolution(tmp_path):
    client = ZoteroClient(data_dir=tmp_path / "Zotero")
    assert client.attachment_path(_pdf_child("storage:a b.pdf", key="K1")) == (
        tmp_path / "Zotero" / "storage" / "K1" / "a b.pdf"
    )
    linked = tmp_path / "linked.pdf"
    assert client.attachment_path(_pdf_child(str(linked))) == linked
    assert client.attachment_path(_pdf_child("attachments:rel/a.pdf")) is None
    assert client.attachment_path(_pdf_child(None)) is None
    href = linked.resolve().as_uri()
    assert client.attachment_path(_pdf_child(None, href=href)) == linked.resolve()


# ------------------------------------------------------------- locators & hits
def _backend(tmp_path, rows):
    index_path = tmp_path / "local-index.json"
    index_path.write_text(json.dumps({"passages": rows}), encoding="utf-8")
    config = Config(backend_type="ollama", backend_url="http://ollama.test",
                    code_path=tmp_path / "repo", papers_path=tmp_path / "pdfs")
    return LocalResearch(config, index_path, client=None)


def test_locators_include_lines_and_pages(tmp_path):
    backend = _backend(tmp_path, [])
    code = backend._locator("code:src/m.py", {"line_start": 3, "line_end": 9})
    assert code.endswith("/repo/src/m.py#L3-L9")
    paper = backend._locator("papers:a.pdf", {"page": 7})
    assert paper.endswith("/pdfs/a.pdf#page=7")
    assert backend._locator("zotero:ABCD1234", {"page": 2}) == "zotero://select/library/items/ABCD1234"
    assert "#" not in backend._locator("code:src/m.py")


def test_paper_questions_search_both_paper_sources_without_reserving_others(tmp_path):
    rows = [
        {"reference": "papers:a.pdf", "title": "Drift study", "text": "Drift detection results in streams.",
         "section": "3 Results", "page": 4},
        {"reference": "zotero:Z1", "title": "Drift survey", "text": "A survey of drift detection."},
        {"reference": "code:drift.py", "title": "drift.py", "text": "def drift detection(): pass"},
        {"reference": "notes:drift.md", "title": "Drift", "text": "Drift detection notes."},
    ]
    for row in rows:
        row.update(coverage="full_text", word_offset=1)
    backend = _backend(tmp_path, rows)
    hits = backend.search_expanded("What do the papers say about drift detection?", limit=4)
    assert {hit["reference"] for hit in hits} == {"papers:a.pdf", "zotero:Z1"}
    paper = next(hit for hit in hits if hit["reference"] == "papers:a.pdf")
    assert (paper["section"], paper["page"]) == ("3 Results", 4)
    assert paper["locator"].endswith("a.pdf#page=4")

    mixed = backend.retrieve_passages("Relate the drift paper to our code", limit=2)
    kinds = {hit["reference"].split(":", 1)[0] for hit in mixed}
    assert "code" in kinds and kinds & {"papers", "zotero"}


def test_first_page_layout_metadata_and_identifiers():
    from research_rag.sources.papers import _layout_metadata, _identifiers

    lines = [(50, 20, "Modelos de lenguaje"), (75, 20, "en contexto"),
             (115, 11, "Ana P\u00e9rez and Luis Garc\u00eda"),
             (140, 10, "Universidad de Madrid"), (200, 12, "Resumen"),
             (500, 35, "Accuracy versus position")]
    title, authors = _layout_metadata(lines, 800)
    assert title == "Modelos de lenguaje en contexto"
    assert authors == ["Ana P\u00e9rez", "Luis Garc\u00eda"]
    assert _identifiers(Path("2307.03172.pdf"), "arXiv:2307.03172v2") == (None, "2307.03172")
    assert _identifiers(Path("paper.pdf"), "doi:10.1234/abc_def.") == ("10.1234/abc_def", None)
    assert _identifiers(Path("paper.pdf"), "No identifiers") == (None, None)


def test_layout_rejects_axis_and_abstract():
    from research_rag.sources.papers import _layout_metadata
    assert _layout_metadata([(500, 22, "Position of answer"), (600, 10, "0.2 0.4")], 800) == (None, [])


def test_pdf_metadata_repairs_titles_and_names():
    from research_rag.sources.papers import _authors, _clean_title

    assert _clean_title("SELF -RAG: L EARNING TO RETRIEVE , G ENERATE , AND CRITIQUE THROUGH SELF -R EFLECTION") == "Self-RAG: Learning To Retrieve, Generate, And Critique Through Self-Reflection"
    assert _clean_title("APPROXIMATE NEAREST NEIGHBOR CON- TRASTIVE LEARNING WITH BERT") == "Approximate Nearest Neighbor Contrastive Learning With BERT"
    assert _authors("Barlas O\u02d8guz; Nelson F . Liu") == ["Barlas O\u011fuz", "Nelson F. Liu"]
    assert _authors("Anonymous Submission; Facebook AI Research; Ubiquitous Knowledge Processing Lab (UKP-TUDA)") == []


def test_layout_extracts_multiline_authors_with_marks_and_emails():
    from research_rag.sources.papers import _layout_metadata

    lines = [(50, 20, "A Paper About Models"),
             (90, 9, "Ada Lovelace\u00b9, Alan Turing\u2217\u2020, and Emmy Noether\u00b2"),
             (105, 9, "Grace Hopper\u2020, Katherine Johnson\u00b3"),
             (120, 9, "Jane Doe\u2666 jane@example.com"),
             (135, 9, "Some University")]
    assert _layout_metadata(lines, 800)[1] == ["Ada Lovelace", "Alan Turing", "Emmy Noether", "Grace Hopper", "Katherine Johnson", "Jane Doe"]


def test_index_uses_extracted_title_and_rejects_arxiv_stamp(tmp_path, monkeypatch):
    from research_rag.sources import papers
    from research_rag.chunking import chunk_document

    path = tmp_path / "sample.pdf"
    path.write_bytes(b"pdf")
    stamp = "arXiv:2112.09118v4 [cs.IR] 29 Aug 2022"
    monkeypatch.setattr(papers, "_read_with_pypdf", lambda _: papers.PdfContent(
        pages=[stamp + "\nA Proper Research Title\n\nAbstract\nBody text."], title=stamp))
    docs = papers.scan_papers(tmp_path, project="test", parser="pypdf")
    assert docs[0].title == "A Proper Research Title"
    assert all(chunk["title"] == docs[0].title for chunk in chunk_document(docs[0]))
    assert stamp not in docs[0].content

    monkeypatch.setattr(papers, "_read_with_pypdf", lambda _: papers.PdfContent(
        pages=["Figure label\n\nAbstract\nBody text."], title="Extracted Metadata Title"))
    doc = papers.scan_papers(tmp_path, project="test", parser="pypdf")[0]
    assert doc.title == "Extracted Metadata Title"
    assert all(chunk["title"] == doc.title for chunk in chunk_document(doc))

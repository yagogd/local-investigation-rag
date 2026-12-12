"""Tests for the Zotero Local API source."""

import httpx
import pytest

from research_rag.sources.zotero import (
    ZoteroClient,
    ZoteroError,
    scan_zotero,
)

COLLECTION = [
    {"key": "COLL1", "version": 1, "data": {"name": "TFG", "parentCollection": False}}
]

ITEM_WITH_FULLTEXT = {
    "key": "ITEM1",
    "version": 1,
    "data": {
        "itemType": "journalArticle",
        "title": "A paper",
        "DOI": "10.1/foo",
        "date": "2021-03-15",
        "abstractNote": "Abstract text",
        "publicationTitle": "Journal X",
        "creators": [{"firstName": "Jane", "lastName": "Doe"}],
    },
}

ITEM_NO_FULLTEXT = {
    "key": "ITEM2",
    "version": 1,
    "data": {
        "itemType": "conferencePaper",
        "title": "No fulltext paper",
        "abstractNote": "Only abstract",
        "creators": [],
    },
}

ITEM_ATTACHMENT = {
    "key": "ATT",
    "version": 1,
    "data": {"itemType": "attachment", "title": "paper.pdf"},
}

ITEM_NOTE = {"key": "N1", "version": 1, "data": {"itemType": "note", "title": "a note"}}

CHILD_ATTACHMENT = [
    {"key": "ATT1", "version": 1, "data": {"itemType": "attachment", "title": "paper.pdf"}}
]


def _client(handler) -> ZoteroClient:
    return ZoteroClient(transport=httpx.MockTransport(handler))


def _json_response(status, payload):
    return httpx.Response(status, json=payload)


def test_is_available_ok():
    def handler(request):
        return httpx.Response(200, json={})

    assert _client(handler).is_available() is True


def test_is_available_down():
    def handler(request):
        raise httpx.ConnectError("refused")

    assert _client(handler).is_available() is False


def test_list_collections():
    def handler(request):
        assert request.url.path == "/api/users/0/collections"
        return _json_response(200, COLLECTION)

    collections = _client(handler).list_collections()
    assert collections == [{"key": "COLL1", "name": "TFG"}]


@pytest.mark.parametrize("changed", [False, True])
def test_list_collections_follows_pages_and_rejects_mixed_versions(changed):
    seen = []

    def handler(request):
        start = int(request.url.params["start"])
        seen.append(start)
        key = f"COLL{start}"
        return httpx.Response(200, json=[{"key": key, "data": {"name": key}}], headers={
            "Total-Results": "2",
            "Last-Modified-Version": "6" if changed and start else "5",
        })

    with _client(handler) as client:
        if changed:
            with pytest.raises(ZoteroError, match="changed while reading"):
                client.list_collections()
        else:
            assert [item["key"] for item in client.list_collections()] == ["COLL0", "COLL1"]
    assert seen == [0, 1]


def test_scan_uses_fulltext_then_metadata():
    def handler(request):
        path = request.url.path
        if path == "/api/users/0/collections/COLL1/items/top":
            return _json_response(200, [ITEM_WITH_FULLTEXT, ITEM_ATTACHMENT, ITEM_NOTE])
        if path == "/api/users/0/items/ITEM1/children":
            return _json_response(200, CHILD_ATTACHMENT)
        if path == "/api/users/0/items/ATT1/fulltext":
            return _json_response(200, {"content": "Full text body"})
        return httpx.Response(404)

    docs = _client(handler).scan("COLL1", project="tfg")
    assert len(docs) == 1

    doc = docs[0]
    assert doc.source_type.value == "zotero"
    assert doc.source_key == "ITEM1"
    assert doc.title == "A paper"
    assert "Full text body" in doc.content
    assert doc.metadata["authors"] == ["Jane Doe"]
    assert doc.metadata["year"] == "2021"
    assert doc.metadata["doi"] == "10.1/foo"


def test_scan_falls_back_to_abstract():
    def handler(request):
        path = request.url.path
        if path == "/api/users/0/collections/COLL1/items/top":
            return _json_response(200, [ITEM_NO_FULLTEXT])
        if path == "/api/users/0/items/ITEM2/children":
            return _json_response(200, [])
        return httpx.Response(404)

    docs = _client(handler).scan("COLL1", project="tfg")
    assert len(docs) == 1
    assert "Only abstract" in docs[0].content


def test_scan_records_the_pdf_that_supplied_full_text(tmp_path, monkeypatch):
    from types import SimpleNamespace

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 example")
    monkeypatch.setattr("research_rag.sources.zotero.read_pdf", lambda path, parser: SimpleNamespace(
        text="PDF body", pages=["PDF body"], has_text=True,
    ))

    def handler(request):
        if request.url.path.endswith("/items/top"):
            return _json_response(200, [ITEM_WITH_FULLTEXT])
        if request.url.path.endswith("/children"):
            return _json_response(200, [{"key": "ATT1", "data": {
                "itemType": "attachment", "contentType": "application/pdf", "path": str(pdf),
            }}])
        return httpx.Response(404)

    with _client(handler) as client:
        doc, = client.scan("COLL1", project="tfg")
    assert doc.metadata["attachment_path"] == str(pdf.resolve())
    assert doc.metadata["coverage"] == "full_text"
    assert "PDF body" in doc.content


@pytest.mark.parametrize("status", [404, 503])
def test_fulltext_missing_falls_back_but_server_error_aborts(status):
    def handler(request):
        if request.url.path.endswith("/items/top"):
            return _json_response(200, [ITEM_WITH_FULLTEXT])
        if request.url.path.endswith("/children"):
            return _json_response(200, CHILD_ATTACHMENT)
        return httpx.Response(status)

    with _client(handler) as client:
        if status == 404:
            doc, = client.scan("COLL1", project="tfg")
            assert doc.metadata["coverage"] != "full_text"
        else:
            with pytest.raises(ZoteroError, match="503"):
                client.scan("COLL1", project="tfg")


def test_scan_raises_when_local_api_disabled():
    def handler(request):
        return httpx.Response(403, json={})

    with pytest.raises(ZoteroError):
        _client(handler).scan("COLL1", project="tfg")


def test_scan_zotero_requires_available():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ZoteroError):
        scan_zotero("COLL1", project="tfg", transport=httpx.MockTransport(handler))

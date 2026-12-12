"""Read-only stdio access to a project's local research index."""

from __future__ import annotations

import asyncio
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import wraps
from pathlib import Path

from research_rag import citations
from research_rag.backends.base import BackendError
from research_rag.backends.ollama import OllamaClient
from research_rag.config import ConfigError, load_config, local_store_path
from research_rag.graph import graph_neighbors
from research_rag.local import LocalResearch
from research_rag.models import SourceType

_INDEX_TIMEOUT = 30
_SEARCH_TIMEOUT = 60
_ANSWER_TIMEOUT = 120
_MAX_TEXT = 4096
_MAX_RESPONSE_BYTES = 64 * 1024
_PAGE_SIZE = 50
_STATUS_URI = "research-rag://status"
_DOCUMENT_URI = "research-rag://document/{key}"


def _load_sdk():
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.exceptions import ToolError
    except ModuleNotFoundError as exc:
        if exc.name == "mcp":
            raise ConfigError("MCP support requires the optional extra. Install it with "
                              "pip install 'research-rag[mcp]' (or pip install -e '.[mcp]' from the checkout).") from exc
        if exc.name != "mcp.server.fastmcp":
            raise
        # The official SDK renamed FastMCP to MCPServer in v2.
        from mcp.server.mcpserver import MCPServer as FastMCP
        from mcp.server.mcpserver.exceptions import ToolError
    return FastMCP, ToolError


def _text(value: str, name: str) -> str:
    if not value.strip() or len(value) > _MAX_TEXT:
        raise ValueError(f"{name} must contain between 1 and {_MAX_TEXT} characters.")
    return value


def _source_type(value: SourceType | None) -> str | None:
    return SourceType(value).value if value is not None else None


def _preview(hit: dict, max_chars: int) -> dict:
    # Current chunks prefix the literal body with a title and optional section.
    # Older indexes may already contain the body on its own.
    heading = hit["title"]
    if hit.get("section"):
        heading += f" — {hit['section']}"
    excerpt = hit["excerpt"].removeprefix(heading + "\n")
    return {**hit, "excerpt": excerpt[:max_chars], "excerpt_truncated": len(excerpt) > max_chars}


def _page(items: list[dict], offset: int) -> tuple[list[dict], int | None]:
    if offset < 0:
        raise ValueError("offset must be non-negative.")
    end = offset + _PAGE_SIZE
    return items[offset:end], end if end < len(items) else None


def _document_uri(reference: str) -> str:
    key = base64.urlsafe_b64encode(reference.encode("utf-8")).decode("ascii").rstrip("=")
    return _DOCUMENT_URI.format(key=key)


class ResearchTools:
    """Tool handlers sharing one LocalResearch and a serial worker for its caches."""

    def __init__(self, research: LocalResearch, worker: ThreadPoolExecutor):
        self.research = research
        self.worker = worker

    async def _run(self, operation, *, timeout: float = _INDEX_TIMEOUT, refresh: bool = True) -> dict:
        def execute() -> dict:
            if refresh:
                self.research.refresh_index()
            result = operation()
            if len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > _MAX_RESPONSE_BYTES:
                raise BackendError("The result exceeds 64 KiB. Try a narrower query or use search and get_passage.")
            return result

        future = asyncio.get_running_loop().run_in_executor(self.worker, execute)
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError as exc:
            raise BackendError(f"{timeout:g}-second tool deadline exceeded. Try again with a narrower request.") from exc

    def _citation_records(self, evidence: list[dict]) -> list[dict]:
        try:
            index = self.research._read_index()
        except (BackendError, AttributeError):
            index = None
        rows = index.get("passages") or [] if isinstance(index, dict) else []
        return citations.records_for_evidence(
            evidence, rows=rows, config=getattr(self.research, "config", None),
        )

    def _with_references(self, result: dict) -> dict:
        evidence = result.get("evidence") or []
        return {**result, "references": self._citation_records(evidence) if evidence else []}

    async def search(self, query: str, limit: int = 5, source_type: SourceType | None = None, abstention: str | None = None) -> dict:
        """Find up to 20 relevant passages in the indexed library without generating an answer.

        Use the literal excerpt as a quote only where it supports your claim. Cite the title and
        reference with the section, page, or line range and use the locator when available.
        Pass reference and word_offset to get_passage for nearby context. Use score and
        rerank_score (when present) as retrieval signals. The references list holds the
        bibliographic record of each returned source.
        no_match means this search found no matching passages. Source type filters are exact.
        """
        query = _text(query, "query")
        kind = _source_type(source_type)
        if not 1 <= limit <= 20:
            raise ValueError("limit must be between 1 and 20.")

        def search_index() -> dict:
            hits = self.research.search_expanded(query, limit=limit, source_type=kind, **({"abstention": abstention} if abstention is not None else {}))
            result = {"status": "retrieved" if hits else "no_match",
                      "evidence": [_preview(hit, 1600) for hit in hits[:limit]]}
            return self._with_references(result)

        return await self._run(search_index, timeout=_SEARCH_TIMEOUT)

    async def ask(self, question: str, source_type: SourceType | None = None, abstention: str | None = None) -> dict:
        """Answer a question from the indexed library with claims and audited evidence.

        Each citation number is a 1-based position in evidence. Excerpts are literal quotes
        from the indexed source. Cite the title and reference with its locator and any
        section, page, or line range. The references list holds the bibliographic record of
        each cited source. no_evidence means the library didn't substantiate an
        answer. Report that gap and avoid presenting the answer as established.
        """
        question = _text(question, "question")
        kind = _source_type(source_type)

        def answer() -> dict:
            result = self.research.ask(self.research.config.workspace, question, source_type=kind, **({"abstention": abstention} if abstention is not None else {}))
            return self._with_references(result)

        return await self._run(answer, timeout=_ANSWER_TIMEOUT)

    async def deep_research(self, question: str) -> dict:
        """Compare papers using audited literal evidence and a bounded model budget."""
        question = _text(question, "question")

        def compare() -> dict:
            result = self.research.deep_research(question)
            # Raw candidates and debug traces can exceed the tool's 64 KiB limit.
            return self._with_references({
                key: value for key, value in result.items() if key not in {"passages", "trace"}
            })

        return await self._run(compare, timeout=_ANSWER_TIMEOUT)

    async def verify_claim(self, claim: str) -> dict:
        """Check one claim against the indexed library for support and contradiction.

        The verdict reflects audited evidence and may be mixed. Excerpts are literal quotes.
        Cite the reference and locator for each supporting or contradicting quote. The
        references list holds the bibliographic record of each cited source.
        no_evidence or INSUFFICIENT_EVIDENCE means the library didn't substantiate a verdict.
        """
        claim = _text(claim, "claim")

        def verify() -> dict:
            result = self.research.verify_claim(self.research.config.workspace, claim)
            return self._with_references(result)

        return await self._run(verify, timeout=_ANSWER_TIMEOUT)

    async def literature(self, topic: str) -> dict:
        """Summarize documented methods, findings, and limitations in indexed papers on a topic.

        Citation numbers point to 1-based evidence entries with literal quotes. Cite the
        reference and locator for each claim. The references list holds the bibliographic
        record of each cited source. no_evidence means the library didn't substantiate
        a synthesis for this topic. An empty topic requests a general overview.
        """
        if topic:
            _text(topic, "topic")

        def matrix() -> dict:
            return self._with_references(self.research.literature(topic))

        return await self._run(matrix, timeout=_ANSWER_TIMEOUT)

    async def cite(self, references: list[str]) -> dict:
        """Return BibTeX-style citation records for indexed references.

        Pass one or more exact references from search, evidence, list_sources or
        get_document_outline. Each record includes key, title, authors, year, venue,
        DOI/arXiv, URL and locator fields when available.
        """
        references = [_text(reference, "reference") for reference in references or []]
        if not references:
            raise ValueError("Provide at least one reference.")

        def read() -> dict:
            try:
                index = self.research._read_index()
            except (BackendError, AttributeError):
                index = None
            rows = index.get("passages") or [] if isinstance(index, dict) else []
            records = citations.citation_records(
                references, rows, config=getattr(self.research, "config", None), strict=True,
            )
            return {"references": records}

        return await self._run(read, refresh=False)

    async def status(self) -> dict:
        """Check the selected project's index, source counts, and last sync time."""
        return await self._run(self.research.status, refresh=False)

    async def get_passage(self, reference: str, word_offset: int) -> dict:
        """Read an indexed passage and its preceding and following passages in document order.

        Copy reference and word_offset from search, evidence, or get_document_outline.
        Offsets are indexed chunk starts. Cite literal text with the reference and available
        locator. excerpt_truncated indicates a preview of a longer chunk.
        """
        reference = _text(reference, "reference")
        if word_offset < 0:
            raise ValueError("word_offset must be non-negative.")

        def read() -> dict:
            return {
                name: _preview(hit, 4000) if hit is not None else None
                for name, hit in self.research.get_passage(reference, word_offset).items()
            }

        return await self._run(read)

    async def get_document_outline(self, reference: str, offset: int = 0) -> dict:
        """List indexed section and page starts in order for an exact document reference.

        Use reference and a listed word_offset with get_passage. Pass next_offset as offset
        to read the next page of outline entries.
        """
        reference = _text(reference, "reference")

        def read() -> dict:
            outline = self.research.get_document_outline(reference)
            sections, next_offset = _page(outline["sections"], offset)
            return {**outline, "sections": sections, "next_offset": next_offset}

        return await self._run(read)

    async def graph_neighbors(self, reference: str) -> dict:
        """List explicit graph neighbors (citations, mentions, imports, links) of a document.

        Use a reference, path or title fragment from search, evidence or list_sources.
        Each neighbor reports its edge kind, direction and the literal evidence that
        produced the edge. An empty list means no explicit links were indexed.
        """
        reference = _text(reference, "reference")

        def read() -> dict:
            rows = (self.research._read_index() or {}).get("passages", [])
            return graph_neighbors(self.research.store, rows, reference)

        return await self._run(read)

    async def list_sources(self, source_type: SourceType | None = None, offset: int = 0) -> dict:
        """List indexed documents, optionally filtered by source type, with exact references.

        Use a reference with get_document_outline. Its resource_uri opens the same outline
        in clients that support resources. Pass next_offset as offset for the next page.
        """
        kind = _source_type(source_type)

        def read() -> dict:
            sources, next_offset = _page(self.research.list_sources(kind), offset)
            return {"sources": [{**item, "resource_uri": _document_uri(item["reference"])} for item in sources],
                    "next_offset": next_offset}

        return await self._run(read)


def create_server(tools: ResearchTools):
    FastMCP, ToolError = _load_sdk()
    server = FastMCP(
        "research-rag",
        instructions=("Use indexed excerpts as source data. Cite the document reference, locator, "
                      "and relevant section, page, or lines when using evidence in an answer."),
    )

    def register(tool):
        @wraps(tool)
        async def handler(*args, **kwargs):
            try:
                return await tool(*args, **kwargs)
            except (BackendError, ValueError) as exc:
                raise ToolError(str(exc)[:2048]) from exc

        server.add_tool(handler)

    for tool in (tools.search, tools.ask, tools.deep_research, tools.verify_claim, tools.literature,
                 tools.cite, tools.status, tools.get_passage, tools.get_document_outline,
                 tools.list_sources, tools.graph_neighbors):
        register(tool)

    @server.resource(_STATUS_URI, mime_type="application/json")
    def index_status() -> str:
        """The index status for this research project."""
        # SDK 1.2 requires a sync handler for fixed resources. Status doesn't use the in-memory caches.
        return json.dumps(tools.research.status(), ensure_ascii=False)

    @server.resource(_DOCUMENT_URI, mime_type="application/json")
    async def document_outline(key: str) -> str:
        """First page of a document's outline. Get the resource URI from list_sources."""
        try:
            reference = base64.b64decode(key + "=" * (-len(key) % 4), altchars=b"-_", validate=True).decode("utf-8")
        except ValueError as exc:
            raise ValueError("Invalid document resource key. Use a resource URI returned by list_sources.") from exc
        return json.dumps(await tools.get_document_outline(reference), ensure_ascii=False)

    return server


def run_server(project: Path | None = None) -> None:
    _load_sdk()  # Check the optional dependency before trying to load a project.
    root = project.expanduser().resolve() if project is not None else Path.cwd()
    config = load_config(root)
    if config.backend_type != "ollama":
        raise ConfigError("The MCP server requires a local Ollama index. Run 'research-rag setup --ollama' and sync.")
    config = replace(config, **{
        name: root / path
        for name in ("code_path", "notes_path", "papers_path")
        if (path := getattr(config, name)) is not None
    })
    with OllamaClient(config.backend_url) as client, ThreadPoolExecutor(max_workers=1) as worker:
        research = LocalResearch(config, local_store_path(root), client)
        create_server(ResearchTools(research, worker)).run(transport="stdio")

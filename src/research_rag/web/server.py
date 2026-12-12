"""Loopback-only web API for the existing local research backend."""
from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from research_rag import citations
from research_rag.backends.client import create_research_client
from research_rag.backends.ollama import OllamaClient
from research_rag.config import load_config, local_store_path, project_dir
from research_rag.local import LocalResearch
from research_rag.links import link_code_to_papers, paper_coverage
from research_rag.sync import scan_sources


def safe_file_links(value, config):
    """Remove file URLs that escape their configured source root, including symlinks."""
    from urllib.parse import unquote
    from urllib.request import url2pathname
    roots = [Path(p).resolve() for p in (getattr(config, name, None) for name in ("papers_path", "code_path", "notes_path")) if p]
    if isinstance(value, list):
        return [safe_file_links(v, config) for v in value]
    if isinstance(value, dict):
        return {k: safe_file_links(v, config) for k, v in value.items() if k != "attachment_path"}
    if isinstance(value, str) and value.lower().startswith("file:"):
        try:
            parts = urlsplit(value)
            if parts.netloc:
                return None
            path = Path(url2pathname(unquote(parts.path))).resolve()
            if not any(path.is_relative_to(root) for root in roots):
                return None
        except (OSError, ValueError):
            return None
    return value


class Backend:
    @staticmethod
    def _mark_local_pdfs(result, rows):
        """Expose PDF availability without sending Zotero's private file paths."""
        available = {row["reference"] for row in rows
                     if row.get("reference", "").startswith("zotero:")
                     and row.get("attachment_path")
                     and Path(row["attachment_path"]).suffix.casefold() == ".pdf"
                     and Path(row["attachment_path"]).is_file()}
        if isinstance(result, dict):
            for item in result.get("evidence") or []:
                if isinstance(item, dict) and item.get("reference") in available:
                    item["local_pdf"] = True
        return result

    @contextmanager
    def research(self):
        config = load_config()
        if config.backend_type != "ollama":
            raise ValueError("The web interface requires the local Ollama backend.")
        with create_research_client(config, ollama_factory=OllamaClient) as client:
            yield LocalResearch(config, local_store_path(), client), config

    def call(self, operation, **args):
        with self.research() as (research, config):
            rows = (research._read_index() or {}).get("passages", [])
            if operation == "sources":
                return safe_file_links(citations.citation_records([s["reference"] for s in research.list_sources()], rows, config=config), config)
            if operation == "sync":
                return research.sync(scan_sources(config))
            if operation == "links":
                return link_code_to_papers(research, args["target"])
            if operation == "coverage":
                return paper_coverage(research, args["reference"])
            if operation == "cite":
                records = safe_file_links(citations.citation_records(args["references"], rows, config=config, strict=True), config)
                return {"bibtex": citations.to_bibtex(records), "csl": citations.to_csl_json(records), "ris": citations.to_ris(records)}
            if operation == "ask":
                result = research.deep_research(args["text"]) if args.get("deep") else research.ask(config.workspace, args["text"], abstention=args.get("abstention"))
                if args.get("deep"):
                    result.pop("trace", None)
                    result.pop("passages", None)
                    result["references"] = citations.records_for_evidence(result.get("evidence") or [], rows=rows, config=config)
                    return safe_file_links(self._mark_local_pdfs(result, rows), config)
            elif operation == "verify":
                result = research.verify_claim(config.workspace, args["text"], abstention=args.get("abstention"))
            else:
                matches = research.search_expanded(args["text"], limit=50, abstention=args.get("abstention"))
                result = {"status": "retrieved" if matches else "no_match", "evidence": matches}
            document = citations.answer_document(result, rows=rows, config=config, require_claims=operation != "search")
            # Preserve verdict and raw evidence for verification and ranked search.
            document.update({k: result[k] for k in ("verdict", "evidence", "status") if k in result})
            return safe_file_links(self._mark_local_pdfs(document, rows), config)

    def source(self, reference):
        with self.research() as (research, config):
            rows = (research._read_index() or {}).get("passages", [])
            indexed = [row for row in rows if row.get("reference") == reference]
            if not indexed:
                return None
            family, separator, key = reference.partition(":")
            if family == "zotero":
                paths = {row.get("attachment_path") for row in indexed if row.get("attachment_path")}
                if len(paths) != 1:
                    return None
                path = Path(paths.pop()).resolve()
                return path if path.suffix.casefold() == ".pdf" and path.is_file() else None
            if not separator or family not in {"papers", "code", "notes"}:
                return None
            root = getattr(config, f"{family}_path", None)
            if not root or not key or Path(key).is_absolute():
                return None
            root = Path(root).resolve()
            path = (root / key).resolve()
            return path if path.is_relative_to(root) and path.is_file() else None

    def status(self):
        import httpx
        config = load_config()
        with self.research() as (research, _):
            indexed = bool(research._read_index())
        try:
            response = httpx.get(config.backend_url.rstrip("/") + "/api/tags", timeout=2)
            reachable = response.is_success
        except httpx.HTTPError:
            reachable = False
        reranker = os.getenv("RESEARCH_RAG_RERANKER", config.reranker).strip().lower()
        return {"index_present": indexed, "ollama_reachable": reachable,
                "reranker_enabled": reranker not in {"", "none", "off", "false", "0"}}

    def digest(self):
        folder = project_dir() / "digests"
        files = sorted((p for p in folder.glob("*.json") if p.name != "index.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return json.loads(files[0].read_text(encoding="utf-8")) if files else None


class Query(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    abstention: str | None = None
    deep: bool = False


class Target(BaseModel):
    target: str = Field(min_length=1, max_length=4096)


class Reference(BaseModel):
    reference: str = Field(min_length=1, max_length=4096)


class References(BaseModel):
    references: list[str] = Field(max_length=100)


def create_app(backend=None):
    backend = backend or Backend()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()
    job = {"state": "idle", "progress": ""}

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "").lower()
        if host not in {"localhost", "127.0.0.1", } and not host.startswith(("localhost:", "127.0.0.1:")):
            return __import__("fastapi").responses.JSONResponse({"error": "Invalid host"}, status_code=403)
        if request.method != "GET":
            origin = request.headers.get("origin")
            if (request.headers.get("x-research-rag") != "1" or
                not request.headers.get("content-type", "").lower().startswith("application/json") or
                (origin and (urlsplit(origin).scheme != "http" or urlsplit(origin).netloc.lower() != host))):
                return __import__("fastapi").responses.JSONResponse({"error": "Invalid request"}, status_code=403)
        return await call_next(request)

    @app.get("/")
    def index():
        return FileResponse(Path(__file__).parent / "index.html", headers={"Content-Security-Policy": "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"})

    @app.get("/viewer")
    def viewer():
        return FileResponse(Path(__file__).parent / "viewer.html", headers={"Content-Security-Policy": "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"})

    @app.get("/viewer.js")
    def viewer_js():
        return FileResponse(Path(__file__).parent / "viewer.js", media_type="text/javascript")

    @app.get("/api/source/{reference:path}")
    def source(reference: str):
        try:
            path = backend.source(reference)
            if not path:
                raise HTTPException(404)
            return FileResponse(path, headers={"Content-Disposition": "inline", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; sandbox"})
        except (OSError, ValueError, AttributeError):
            raise HTTPException(404)

    @app.get("/api/status")
    def status():
        try:
            return backend.status()
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/app.js")
    def js():
        return FileResponse(Path(__file__).parent / "app.js", media_type="text/javascript")

    @app.get("/style.css")
    def css():
        return FileResponse(Path(__file__).parent / "style.css", media_type="text/css")

    def invoke(name, **kwargs):
        try:
            return backend.call(name, **kwargs)
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/query/{operation}")
    def query(operation: str, data: Query):
        if operation not in {"ask", "search", "verify"}:
            raise HTTPException(404)
        if not data.text.strip():
            raise HTTPException(422, "Provide a non-empty query")
        if data.abstention not in {None, "off", "lenient", "balanced", "strict", "custom"} or (data.deep and (operation != "ask" or data.abstention not in (None, "off"))):
            raise HTTPException(422, "Invalid abstention or deep comparison combination")
        return invoke(operation, text=data.text.strip(), abstention=data.abstention, deep=data.deep)

    @app.get("/api/settings")
    def settings(request: Request):
        language = request.headers.get("accept-language", "en").split(",")[0].strip().lower()
        return {"language": "es" if language.startswith("es") else "en"}

    @app.get("/api/sources")
    def sources():
        return invoke("sources")

    @app.get("/api/digest")
    def digest():
        try:
            return backend.digest()
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/links")
    def links(data: Target):
        return invoke("links", target=data.target)

    @app.post("/api/coverage")
    def coverage(data: Reference):
        return invoke("coverage", reference=data.reference)

    @app.post("/api/cite")
    def cite(data: References):
        return invoke("cite", references=data.references)

    @app.post("/api/sync")
    def sync():
        with lock:
            if job["state"] == "running":
                raise HTTPException(409, "Sync already running")
            job.update(state="running", progress="Scanning and indexing", result=None, error=None)
        def run():
            try:
                result = backend.call("sync")
                with lock:
                    job.update(state="completed", progress="Complete", result=result)
            except Exception as exc:
                with lock:
                    job.update(state="failed", progress="Failed", error=str(exc))
        threading.Thread(target=run, daemon=True).start()
        return {"state": "running"}

    @app.get("/api/job")
    def get_job():
        with lock:
            return dict(job)

    return app


def serve(port: int = 8765):
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=port)

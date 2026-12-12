"""Command-line interface: setup, sync, status, doctor."""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import questionary
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from research_rag import __version__, citations
from research_rag.backends.anythingllm import AnythingLLMBackend
from research_rag.backends.base import BackendError
from research_rag.backends.ollama import OllamaClient
from research_rag.backends.client import create_research_client
from research_rag.benchmarks import (
    RerankedRetriever, _PreparedBM25, evaluate_litqa2_retrieval, evaluate_scifact_answers,
    evaluate_scifact_product_answers, load_scifact_training_claims,
    evaluate_scifact_retrieval, generate_local_cases, load_litqa2, load_scifact,
    save_cases,
)
from research_rag.config import (
    DEFAULT_BASE_URL,
    DEFAULT_OLLAMA_URL,
    ENV_API_KEY,
    Config,
    ConfigError,
    config_exists,
    config_path,
    get_api_key,
    load_config,
    local_index_path,
    local_store_path,
    project_dir,
    save_config,
    save_secrets,
    state_db_path,
)
from research_rag.changes import format_changes, has_changes
from research_rag.digest import run_digest
from research_rag.evaluation import answer_with_context, evaluate_answers, evaluate_retrieval
from research_rag.graph import graph_neighbors
from research_rag.links import (
    link_code_to_papers, paper_coverage, paper_location, propose_code, write_proposal,
)
from research_rag import onnx_support
from research_rag.local import LocalResearch
from research_rag.nli import DEFAULT_NLI_MODEL, configured_nli_name
from research_rag.rerank import (
    DEFAULT_RERANKER_MODEL, NullReranker, configured_reranker_name, load_reranker,
)
from research_rag.review import LITERATURE_QUESTION, review_project
from research_rag.retrieval import PAPER_SOURCE_TYPES, search_documents
from research_rag.sources import SourceError
from research_rag.sources.zotero import ZoteroClient, ZoteroError
from research_rag.state import State
from research_rag.store import IndexStore, StoreError
from research_rag.sync import run_sync, scan_sources
from research_rag.thesis import CACHE_FILENAME, ThesisChecker, render_markdown
from research_rag.util.folder_picker import pick_folder

app = typer.Typer(add_completion=False, help="Local research assistant for evidence and project review.")
benchmark_app = typer.Typer(add_completion=False, help="Run public and local QA evaluations.")
app.add_typer(benchmark_app, name="benchmark")
console = Console()


def _configure_encoding() -> None:
    """Reconfigure stdout/stderr to UTF-8 for Windows legacy consoles.

    Prevents ``UnicodeEncodeError`` when printing check marks on a console
    whose default codepage cannot encode them.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"research-rag {__version__}")
        raise typer.Exit()


@app.callback()
def cli_options(
    version: bool = typer.Option(False, "--version", is_eager=True, callback=_show_version,
                                 help="Show the installed version and exit."),
) -> None:
    """Local research assistant for evidence and project review."""


def main() -> None:
    _configure_encoding()
    app()


def mcp_main() -> None:
    _configure_encoding()
    typer.run(serve_mcp)


@app.command("mcp")
def serve_mcp(
    project: Path | None = typer.Option(None, "--project", help="Project folder (defaults to the current directory)."),
) -> None:
    """Expose the local research index to MCP clients over stdio."""
    from research_rag.mcp_server import run_server

    try:
        run_server(project)
    except (ConfigError, BackendError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "workspace"


def _pick_folder(label: str, initial_dir: str | None = None) -> str | None:
    use_picker = questionary.confirm(
        f"Open a native folder picker for the {label}?", default=True
    ).ask()
    if use_picker:
        path = pick_folder(title=f"Select {label}", initial_dir=initial_dir)
        if path:
            return path
        console.print(
            "[yellow]Folder picker unavailable or cancelled; fall back to manual entry.[/yellow]"
        )
    return questionary.path(f"{label} folder path:", only_directories=True).ask()


def _setup_zotero() -> tuple[bool, str | None, str | None]:
    """Interactively connect Zotero. Returns ``(enabled, key, name)``."""
    connect = questionary.confirm("Connect Zotero?", default=True).ask()
    if not connect:
        return False, None, None

    client = ZoteroClient()
    try:
        if not client.is_available():
            console.print(
                "[yellow]Zotero not detected. Make sure it is running with the "
                "Local API enabled (Settings > Advanced).[/yellow]"
            )
            return False, None, None
        collections = client.list_collections()
    except ZoteroError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        return False, None, None
    finally:
        client.close()

    if not collections:
        console.print("[yellow]No Zotero collections found; source disabled.[/yellow]")
        return False, None, None

    choices = [
        questionary.Choice(title=collection["name"], value=collection["key"])
        for collection in collections
    ]
    selected = questionary.select("Select collection:", choices=choices).ask()
    if not selected:
        return False, None, None
    name = next(c["name"] for c in collections if c["key"] == selected)
    return True, selected, name


@app.command()
def setup(ollama: bool = typer.Option(False, "--ollama")) -> None:
    """Interactively create the project configuration."""
    console.print("[bold]Research RAG setup[/bold]\n")

    project_name = questionary.text(
        "Project name", default=Path.cwd().name
    ).ask()
    if not project_name:
        raise typer.Exit(1)

    code_path = _pick_folder("code", initial_dir=str(Path.cwd()))
    if not code_path:
        console.print("[yellow]No code folder selected; code source disabled.[/yellow]")

    include_notes = questionary.confirm(
        "Select a notes folder (e.g. an Obsidian vault)?", default=True
    ).ask()
    notes_path = None
    if include_notes:
        notes_path = _pick_folder("notes", initial_dir=str(Path.cwd()))
        if not notes_path:
            console.print("[yellow]No notes folder selected; notes source disabled.[/yellow]")

    papers_path = None
    if questionary.confirm("Select a folder of PDF papers?", default=False).ask():
        papers_path = _pick_folder("papers", initial_dir=str(Path.cwd()))
        if not papers_path:
            console.print("[yellow]No papers folder selected; PDF source disabled.[/yellow]")

    zotero_enabled, zotero_key, zotero_name = _setup_zotero()

    backend_name = "Ollama" if ollama else "AnythingLLM"
    default_url = DEFAULT_OLLAMA_URL if ollama else DEFAULT_BASE_URL
    backend_url = questionary.text(
        f"{backend_name} base URL", default=default_url
    ).ask() or default_url
    workspace = questionary.text(
        "Workspace name", default=_slugify(project_name)
    ).ask() or _slugify(project_name)

    env_key = os.environ.get(ENV_API_KEY)
    if ollama:
        api_key = None
    elif env_key:
        console.print("[green]API key found in environment; skipping prompt.[/green]")
        api_key = None
    else:
        api_key = questionary.password(
            "AnythingLLM API key (leave blank to rely on env var)"
        ).ask()

    config = Config(
        project_name=project_name,
        code_path=Path(code_path) if code_path else None,
        notes_path=Path(notes_path) if notes_path else None,
        papers_path=Path(papers_path) if papers_path else None,
        zotero_enabled=zotero_enabled,
        zotero_collection_key=zotero_key,
        zotero_collection_name=zotero_name,
        backend_type=backend_name.lower(),
        backend_url=backend_url,
        workspace=workspace,
    )

    cfg = save_config(config)
    if api_key:
        save_secrets({"anythingllm": {"api_key": api_key}})

    # Initialize an empty state database so subsequent commands work cleanly.
    with State(state_db_path()):
        pass

    console.print(f"\n[green]Configuration complete.[/green]")
    console.print(f"  config: {cfg}")
    console.print("\nNext steps:")
    console.print("  research-rag doctor")
    console.print("  research-rag sync")


@app.command()
def sync(
    review_after: bool = typer.Option(False, "--review"),
    digest_after: bool = typer.Option(
        False, "--digest", help="Digest the papers added or changed by this sync.",
    ),
) -> None:
    """Scan sources and synchronize the configured index."""
    config = _require_config()
    if config.backend_type == "ollama":
        report = _local_sync(config)
        if review_after:
            _run_research_command(review_project, as_json=False)
        if digest_after:
            _digest_command(changes=report.get("changes") or {}, as_json=False)
        return
    if digest_after:
        console.print("The digest needs the local (Ollama) backend.", style="yellow")
    api_key = get_api_key()
    if not api_key:
        console.print(
            "[red]No AnythingLLM API key found. Set RESEARCH_RAG_ANYTHINGLLM_API_KEY "
            "or re-run 'research-rag setup'.[/red]"
        )
        raise typer.Exit(1)

    try:
        with (
            State(state_db_path()) as state,
            AnythingLLMBackend(config.backend_url, api_key) as backend,
        ):
            result = run_sync(config, backend, state)
    except (BackendError, SourceError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)

    _print_sync_result(result)
    if result.failed:
        raise typer.Exit(1)
    if review_after:
        _run_research_command(review_project, as_json=False)


def _local_sync(config: Config) -> dict:
    try:
        typer.echo("Scanning and indexing local sources...", err=True)
        with create_research_client(config, ollama_factory=OllamaClient) as client:
            report = LocalResearch(config, local_store_path(), client).sync(scan_sources(config))
    except (BackendError, SourceError) as exc:
        console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc
    typer.echo(
        f"Indexed {report['documents']} documents, {report['passages']} passages "
        f"({report['embedded']} new embeddings)."
    )
    if report.get("changes") is not None:
        typer.echo(f"Changes: {format_changes(report['changes'])}")
    return report


@app.command()
def digest(
    since: str = typer.Option("last", "--since", help="'last' (since the previous digest) or an ISO date."),
    paper: list[str] = typer.Option(None, "--paper", help="Digest this paper (reference, key or title)."),
    max_papers: int = typer.Option(5, "--max-papers", min=1),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Proactive digest: card, project links and suggestions for new papers."""
    _digest_command(since=since, papers=paper or None, as_json=as_json, max_papers=max_papers)


def _digest_command(
    *, since: str = "last", papers: list[str] | None = None, changes: dict | None = None,
    as_json: bool = False, max_papers: int = 5,
) -> None:
    try:
        config = load_config()
        if config.backend_type != "ollama":
            raise BackendError("The digest needs the local (Ollama) backend.")
        with create_research_client(config, ollama_factory=OllamaClient) as client:
            result = run_digest(
                LocalResearch(config, local_store_path(), client), project_dir(),
                since=since, papers=papers, changes=changes, max_papers=max_papers,
            )
    except (BackendError, ConfigError, ValueError) as exc:
        if as_json:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc
    if as_json:
        typer.echo(json.dumps({key: value for key, value in result.items() if key != "markdown"},
                              ensure_ascii=False))
        return
    typer.echo(result["markdown"])
    if result.get("markdown_path"):
        typer.echo(f"Digest saved to {result['markdown_path']}", err=True)


@app.command()
def watch(
    interval: float = typer.Option(10.0, "--interval", min=0.1, help="Minutes between syncs."),
    digest_changes: bool = typer.Option(True, "--digest/--no-digest"),
    max_runs: int = typer.Option(0, "--max-runs", hidden=True),
) -> None:
    """Poll the sources, sync on change and digest new papers (Ctrl+C to stop)."""
    import time

    config = _require_config()
    if config.backend_type != "ollama":
        console.print("watch needs the local (Ollama) backend.", style="red")
        raise typer.Exit(1)
    runs = 0
    try:
        while True:
            try:
                report = _local_sync(config)
            except typer.Exit:
                report = {}
            if digest_changes and has_changes(report.get("changes")):
                try:
                    _digest_command(changes=report["changes"])
                except typer.Exit:
                    pass
            runs += 1
            if max_runs and runs >= max_runs:
                break
            time.sleep(interval * 60)
    except KeyboardInterrupt:
        typer.echo("Stopped watching.", err=True)


def _check_abstention(level):
    if level is not None and level not in {"off", "lenient", "balanced", "strict", "custom"}:
        raise typer.BadParameter("Use off, lenient, balanced, strict, or custom.", param_hint="--abstention")


@app.command()
def ask(
    question: str,
    as_json: bool = typer.Option(False, "--json"),
    format: str | None = typer.Option(
        None, "--format", case_sensitive=False,
        help="text, json, markdown or bibtex (stable citations schema).",
    ),
    deep: bool = typer.Option(False, "--deep", help="Multi-paper deep research (comparison table)."),
    debug: bool = typer.Option(False, "--debug", help="Print deep research diagnostics."),
    abstention: str | None = typer.Option(None, "--abstention", help="off, lenient, balanced, strict, or custom."),
) -> None:
    """Ask the indexed project a question and return the retrieved evidence."""
    if not question.strip():
        raise typer.BadParameter("Provide a non-empty question.")

    _check_abstention(abstention)
    if debug and not deep:
        raise typer.BadParameter("--debug requires --deep.")

    def run(backend, workspace):
        if deep:
            if not isinstance(backend, LocalResearch):
                raise BackendError("Deep research requires the local backend.")
            if abstention is not None:
                raise BackendError("--abstention is not supported with --deep.")
            return backend.deep_research(question)
        if abstention is not None and not isinstance(backend, LocalResearch):
            raise BackendError("--abstention requires the local backend.")
        return backend.ask(workspace, question, **({"abstention": abstention} if abstention is not None else {}))

    if format and _check_format(format) != "text":
        _run_format_command(run, _check_format(format), require_claims=not deep)
        return
    if debug:
        _run_research_command(run, as_json, debug=True)
    else:
        _run_research_command(run, as_json)


@app.command()
def verify(
    claim: str,
    abstention: str | None = typer.Option(None, "--abstention"),
    as_json: bool = typer.Option(False, "--json"),
    format: str | None = typer.Option(
        None, "--format", case_sensitive=False,
        help="text, json, markdown or bibtex (stable citations schema).",
    ),
) -> None:
    """Check one claim against the indexed library for support or contradiction."""
    if not claim.strip():
        raise typer.BadParameter("Provide a non-empty claim.")

    _check_abstention(abstention)

    def operation(backend, workspace):
        method = getattr(backend, "verify_claim", None)
        if method is None:
            raise BackendError("Claim verification requires the local Ollama backend.")
        return method(workspace, claim, **({"abstention": abstention} if abstention is not None else {}))

    if format and _check_format(format) != "text":
        _run_format_command(operation, _check_format(format))
        return
    _run_research_command(operation, as_json)


@app.command()
def review(as_json: bool = typer.Option(False, "--json")) -> None:
    """Review progress, evidence gaps and proposed next steps."""
    _run_research_command(review_project, as_json)


@app.command()
def literature(
    topic: str = typer.Argument(""),
    as_json: bool = typer.Option(False, "--json"),
    format: str | None = typer.Option(
        None, "--format", case_sensitive=False,
        help="text, json, markdown or bibtex (stable citations schema).",
    ),
) -> None:
    """Generate a Markdown evidence matrix from the retrieved literature."""
    question = LITERATURE_QUESTION
    if topic.strip():
        question += f" Tema de interés: {topic.strip()}"
    def build_matrix(backend, workspace):
        if isinstance(backend, LocalResearch):
            return backend.literature(topic.strip())
        return backend.ask(workspace, question, source_type=PAPER_SOURCE_TYPES)

    if format and _check_format(format) != "text":
        _run_format_command(build_matrix, _check_format(format))
        return
    _run_research_command(build_matrix, as_json)


@app.command("check-thesis")
def check_thesis(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True,
                                help="LaTeX (.tex) or Markdown (.md) draft."),
    as_json: bool = typer.Option(False, "--json", help="Print the structured result as JSON."),
    limit: int | None = typer.Option(None, "--limit", min=0, help="Check at most N claims."),
    section: str | None = typer.Option(None, "--section", help="Only sentences whose section path contains this text."),
    out: Path | None = typer.Option(None, "--out", help="Write the Markdown report to this file."),
    bib: list[Path] = typer.Option([], "--bib", help="BibTeX file(s); default: those named by or next to the draft."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Ignore and do not update the result cache."),
) -> None:
    """Audit a thesis/paper draft: are its claims supported by the cited (or any) library paper?"""
    progress = Console(stderr=True)
    try:
        config = load_config()
        if config.backend_type != "ollama":
            raise BackendError("check-thesis requires the local Ollama backend.")
        cache = None if no_cache else project_dir() / "cache" / CACHE_FILENAME
        with create_research_client(config, ollama_factory=OllamaClient) as client:
            checker = ThesisChecker(
                LocalResearch(config, local_store_path(), client), cache_path=cache,
                progress=lambda message: progress.print(escape(message), style="dim"),
            )
            report = checker.run(path, limit=limit, section=section, bib_paths=bib or None)
    except (BackendError, ConfigError, OSError) as exc:
        if as_json:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc
    markdown = render_markdown(report)
    if out:
        out.write_text(markdown, encoding="utf-8")
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False))
    else:
        typer.echo(markdown)
        if out:
            progress.print(f"Informe guardado en {escape(str(out))}")


def _run_local_command(operation, as_json: bool, printer) -> None:
    """Run ``operation(LocalResearch)`` on the local Ollama index and print its result."""
    try:
        config = load_config()
        if config.backend_type != "ollama":
            raise BackendError("This command requires the local Ollama backend.")
        with create_research_client(config, ollama_factory=OllamaClient) as client:
            result = operation(LocalResearch(config, local_store_path(), client))
    except (BackendError, ConfigError, OSError) as exc:
        if as_json:
            typer.echo(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc
    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=False))
    else:
        printer(result)


def _print_quote(text: str | None, indent: str = "") -> None:
    for line in (text or "").splitlines():
        typer.echo(f"{indent}> {line}")


def _print_links(result: dict) -> None:
    linked = [item for item in result["results"] if item["links"]]
    if not linked:
        typer.echo("No audited code-to-paper link was found.")
    for item in linked:
        typer.echo(f"\n## {item['code']['location']} · {item['code']['symbol']}")
        for link in item["links"]:
            typer.echo(f"\n**{link['verdict']}** {paper_location(link)}")
            _print_quote(link.get("quote"))
            for match in link.get("matches") or []:
                typer.echo(f"  = {match}")
            for difference in link.get("differences") or []:
                typer.echo(f"  ≠ {difference}")
    stats = result["stats"]
    typer.echo(
        f"\n{stats['chunks']} funciones/clases; {stats['chunks_with_implements']} con IMPLEMENTS; "
        f"{stats['judged']} pares juzgados, {stats['cached']} desde caché."
    )


@app.command()
def links(
    target: str = typer.Argument(None, help="File path, file.py::symbol or symbol name (default: all code)."),
    as_json: bool = typer.Option(False, "--json"),
    show_none: bool = typer.Option(False, "--all", help="Also list candidates judged NONE."),
) -> None:
    """Link the code's functions/classes to the paper passages describing their algorithm."""
    _run_local_command(
        lambda research: link_code_to_papers(research, target, include_none=show_none),
        as_json, _print_links,
    )


def _print_coverage(result: dict) -> None:
    if not result["components"]:
        typer.echo(f"No method components with quotes were found for {result['reference']}.")
        return
    typer.echo(f"# {result['title']} ({result['reference']})")
    labels = {"implemented": "IMPLEMENTADO", "partial": "PARCIAL / RELACIONADO",
              "missing": "NO IMPLEMENTADO"}
    for component in result["components"]:
        typer.echo(f"\n## {component['name']} — {labels[component['status']]}")
        typer.echo(component["description"])
        typer.echo(paper_location(component))
        _print_quote(component["quote"])
        for item in component["implementations"]:
            typer.echo(f"  -> {item['location']} ({item['symbol']}, {item['verdict']})")
            for difference in item.get("differences") or []:
                typer.echo(f"     ≠ {difference}")
    summary = result["summary"]
    typer.echo(
        f"\nImplementados: {summary['implemented']} · parciales: {summary['partial']} · "
        f"sin implementar: {summary['missing']}"
    )


@app.command()
def coverage(reference: str, as_json: bool = typer.Option(False, "--json")) -> None:
    """Which methods/components of a paper are implemented in the code and which are missing."""
    _run_local_command(lambda research: paper_coverage(research, reference), as_json, _print_coverage)


def _print_proposal(result: dict) -> None:
    for warning in result.get("warnings") or []:
        typer.echo(f"AVISO: {warning}")
    if not result.get("code"):
        typer.echo("No se propone código: ningún paso tiene una cita auditada que lo respalde.")
        return
    if result.get("summary"):
        typer.echo(result["summary"])
    typer.echo("\nPasos:")
    for number, step in enumerate(result["steps"], 1):
        mark = "" if step.get("supported") else " (cita no aceptada por la auditoría)"
        typer.echo(f"{number}. {step['description']}{mark}")
        typer.echo(f"   {paper_location(step['quote_ref'])}")
        _print_quote(step["quote"], indent="   ")
    if result.get("style_context"):
        typer.echo("\nCódigo del proyecto usado como contexto: " + ", ".join(result["style_context"]))
    if result.get("diff"):
        typer.echo("\n" + result["diff"])
    else:
        typer.echo(f"\n```python\n{result['code']}\n```")
    typer.echo("Propuesta generada sin ejecutar: el código no se ha probado.")


@app.command()
def implement(
    request: str,
    paper: str = typer.Option(None, "--paper", help="Paper reference, key or title fragment."),
    target: str = typer.Option(None, "--target", help="Python file to extend (shows a diff)."),
    as_json: bool = typer.Option(False, "--json"),
    write: bool = typer.Option(False, "--write", help="Write the proposal into --target."),
) -> None:
    """Propose code implementing a paper's method, each step tied to a cited quote."""
    if not request.strip():
        raise typer.BadParameter("Provide a non-empty request.")
    if write and not target:
        raise typer.BadParameter("--write requires --target.")

    def operation(research):
        result = propose_code(research, request, reference=paper, target_file=target)
        if write and result.get("new_text"):
            result["written"] = str(write_proposal(result))
        return result

    def printer(result):
        _print_proposal(result)
        if result.get("written"):
            typer.echo(f"Escrito en {result['written']}.")
        elif write:
            typer.echo("No se escribió nada: no hay un diff validado.")

    _run_local_command(operation, as_json, printer)


def _check_format(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {"text", "json", "markdown", "bibtex"}:
        raise typer.BadParameter("--format must be text, json, markdown or bibtex.")
    return normalized


def _research_rows(research) -> list[dict]:
    try:
        index = research._read_index()
    except (BackendError, AttributeError):
        return []
    return index.get("passages") or [] if isinstance(index, dict) else []


def _format_result(result: dict, fmt: str, *, research=None, require_claims: bool = True) -> str:
    rows = _research_rows(research) if research is not None else []
    config = getattr(research, "config", None) if research is not None else None
    evidence = result.get("evidence") or []
    if fmt == "bibtex":
        return citations.to_bibtex(
            citations.records_for_evidence(evidence, rows=rows, config=config)
        ).rstrip("\n")
    document = citations.answer_document(
        result, rows=rows, config=config, require_claims=require_claims,
    )
    if fmt == "json":
        return json.dumps(document, ensure_ascii=False)
    return citations.render_markdown(result, document=document)


def _run_format_command(operation, fmt: str, *, require_claims: bool = True) -> None:
    """Run an answer operation and print it as json, markdown or bibtex."""
    try:
        config = load_config()
        if config.backend_type == "ollama":
            with create_research_client(config, ollama_factory=OllamaClient) as client:
                research = LocalResearch(config, local_store_path(), client)
                result = operation(research, config.workspace)
                output = _format_result(
                    result, fmt, research=research, require_claims=require_claims,
                )
        else:
            api_key = get_api_key()
            if not api_key:
                raise BackendError(f"No AnythingLLM API key found. Set {ENV_API_KEY}.")
            with AnythingLLMBackend(config.backend_url, api_key) as backend:
                result = operation(backend, config.workspace)
                output = _format_result(result, fmt, require_claims=require_claims)
    except (BackendError, ConfigError, OSError, ValueError) as exc:
        if fmt == "json":
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc
    typer.echo(output)


def _run_research_command(operation, as_json: bool, debug: bool = False) -> None:
    try:
        config = load_config()
        if config.backend_type == "ollama":
            with create_research_client(config, ollama_factory=OllamaClient) as client:
                result = operation(LocalResearch(config, local_store_path(), client), config.workspace)
        else:
            api_key = get_api_key()
            if not api_key:
                raise BackendError(f"No AnythingLLM API key found. Set {ENV_API_KEY}.")
            with AnythingLLMBackend(config.backend_url, api_key) as backend:
                result = operation(backend, config.workspace)
    except (BackendError, ConfigError) as exc:
        if as_json:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc

    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=False))
    elif isinstance(result, list):
        for section in result:
            typer.echo(f"\n## {section['section']}\n")
            _print_answer(section)
    else:
        _print_answer(result)
        if debug and "trace" in result:
            typer.echo("\nDeep research trace:")
            typer.echo(json.dumps(result["trace"], ensure_ascii=False, indent=2))


def _print_answer(result: dict) -> None:
    if result["status"] == "no_evidence":
        typer.echo("No usable evidence was found for this question.")
        if result.get("answer"):
            typer.echo(result["answer"])
        if "llm_calls" in result:
            typer.echo(f"LLM calls: {result['llm_calls']} / {result['max_llm_calls']}")
    else:
        typer.echo(result["answer"])
        for number, item in enumerate(result["evidence"], 1):
            title = item.get("title")
            label = f" · {title}" if title else ""
            item_type = item.get("item_type")
            kind = f" ({item_type})" if item_type else ""
            typer.echo(f"\n**[{number}] {item['reference']}{kind}{label}**")
            relation = item.get("relation")
            if relation in {"SUPPORTS", "CONTRADICTS"}:
                relation_label = "apoya" if relation == "SUPPORTS" else "contradice"
                typer.echo(f"Relación con la afirmación: {relation_label} ({relation})")
            location = _location_label(item)
            if location:
                typer.echo(location)
            if item.get("locator"):
                typer.echo(item["locator"])
            description = item.get("description")
            if isinstance(description, str) and description.startswith("coverage: "):
                typer.echo(description)
            elif item.get("coverage"):
                typer.echo(f"coverage: {item['coverage']}")
            for line in item["excerpt"].splitlines():
                typer.echo(f"> {line}")


def _location_label(item: dict) -> str:
    """Human-readable passage location, e.g. ``Sección: Results · p. 7``."""
    parts = []
    if item.get("section"):
        parts.append(f"Sección: {item['section']}")
    if item.get("page"):
        parts.append(f"p. {item['page']}")
    if item.get("line_start"):
        end = item.get("line_end") or item["line_start"]
        parts.append(f"líneas {item['line_start']}-{end}")
    return " · ".join(parts)


def _print_sync_result(result) -> None:
    table = Table(title="Sync result")
    table.add_column("Action", style="bold")
    table.add_column("Count", justify="right")
    table.add_row("[green]added[/green]", str(result.added))
    table.add_row("[cyan]updated[/cyan]", str(result.updated))
    table.add_row("[yellow]deleted[/yellow]", str(result.deleted))
    table.add_row("skipped", str(result.skipped))
    if result.errors:
        table.add_row("[red]errors[/red]", str(len(result.errors)))
    console.print(table)
    if result.errors:
        console.print("[red]Errors:[/red]")
        for source_key, message in result.errors:
            console.print(f"  - {source_key}: {message}")


@app.command()
def search(
    query: str,
    abstention: str | None = typer.Option(None, "--abstention"),
    limit: int = typer.Option(5, min=1, max=50),
    as_json: bool = typer.Option(False, "--json"),
    lexical: bool = typer.Option(False, "--lexical"),
    debug: bool = typer.Option(False, "--debug", help="Show retrieval channels, scores, and exclusions."),
    format: str | None = typer.Option(
        None, "--format", case_sensitive=False,
        help="text, json, markdown or bibtex (stable citations schema).",
    ),
) -> None:
    """Retrieve cited passages directly from the live sources."""
    if not query.strip():
        raise typer.BadParameter("Provide a non-empty query.")
    _check_abstention(abstention)
    research = None
    try:
        config = load_config()
        if config.backend_type == "ollama" and not lexical:
            with create_research_client(config, ollama_factory=OllamaClient) as client:
                backend = LocalResearch(config, local_store_path(), client)
                research = backend
                matches = backend.search_expanded(query, limit=limit, debug=debug, **({"abstention": abstention} if abstention is not None else {}))
        else:
            if abstention is not None:
                raise BackendError("--abstention requires local hybrid search.")
            matches = search_documents(scan_sources(config), query, limit=limit, debug=debug)
    except (BackendError, ConfigError, SourceError) as exc:
        if as_json or format == "json":
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc
    trace = None
    debug_details = {}
    if debug:
        trace = matches.get("trace", [])
        debug_details = {key: value for key, value in matches.items()
                         if key not in {"results", "trace"}}
        matches = matches.get("results", [])
    result = {"status": "retrieved" if matches else "no_match", "evidence": matches}
    if debug:
        result["debug"] = {"candidates": trace, **debug_details}
    if format and _check_format(format) != "text":
        typer.echo(_format_result(
            result, _check_format(format), research=research, require_claims=False,
        ))
        return
    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=False))
    elif matches:
        for item in matches:
            location = _location_label(item)
            heading = f"{item['reference']} · {item['title']}" + (f"\n{location}" if location else "")
            typer.echo(f"{heading}\n{item['excerpt']}\n")
        if debug:
            typer.echo("Retrieval trace:")
            for item in trace:
                channel_scores = item.get("channel_scores", {})
                channel_ranks = item.get("channel_ranks", {})
                typer.echo(
                    f"  {item['reference']} selected={item['selected']} reason={item['reason']} "
                    f"bm25={item.get('bm25_score', channel_scores.get('bm25'))} "
                    f"vector={channel_scores.get('vector')} rerank={item.get('rerank_score')} "
                    f"ranks={channel_ranks}"
                )
    else:
        typer.echo("No matching passages.")
        if debug:
            typer.echo("Retrieval trace:")
            for item in trace:
                typer.echo(
                    f"  {item['reference']} selected={item['selected']} reason={item['reason']} "
                    f"scores={item.get('channel_scores', {'bm25': item.get('bm25_score')})}"
                )
            if debug_details.get("rerank_abstained"):
                typer.echo("Abstained: best reranker score is below rerank_min_score.")
            if debug_details.get("rejected_anchor"):
                typer.echo(f"Rejected unmatched entity: {debug_details['rejected_anchor']}")


@app.command()
def cite(
    references: list[str] = typer.Argument(..., help="One or more indexed references, e.g. zotero:KEY or papers:file.pdf."),
    format: str = typer.Option(
        "bibtex", "--format", case_sensitive=False, help="bibtex, csl or ris.",
    ),
) -> None:
    """Export bibliographic records for indexed references."""
    fmt = format.strip().lower()
    if fmt not in {"bibtex", "csl", "ris"}:
        raise typer.BadParameter("--format must be bibtex, csl or ris.")
    try:
        config = load_config()
        store = IndexStore(local_store_path())
        if not store.exists():
            raise BackendError("No local index found. Run 'research-rag sync'.")
        rows = store.rows()
        records = citations.citation_records(references, rows, config=config, strict=True)
    except (BackendError, ConfigError, StoreError, ValueError) as exc:
        console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc
    if fmt == "bibtex":
        typer.echo(citations.to_bibtex(records).rstrip("\n"))
    elif fmt == "csl":
        typer.echo(citations.to_csl_json(records))
    else:
        typer.echo(citations.to_ris(records).rstrip("\n"))


@app.command()
def graph(
    reference: str = typer.Argument(..., help="Reference, path or title fragment."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show explicit graph neighbors (citations, mentions, imports, links)."""
    try:
        load_config()
        store = IndexStore(local_store_path())
        if not store.exists():
            raise BackendError("No local index found. Run 'research-rag sync'.")
        report = graph_neighbors(store, store.rows(), reference)
    except (BackendError, ConfigError, StoreError, ValueError) as exc:
        if as_json:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False))
        return
    typer.echo(report["reference"])
    if not report["neighbors"]:
        typer.echo("No graph edges.")
        return
    for edge in report["neighbors"]:
        arrow = "->" if edge["direction"] == "out" else "<-"
        typer.echo(f"  {arrow} {edge['reference']} [{edge['kind']}] {edge['evidence']}")


@app.command()
def evaluate(
    cases: Path, limit: int = typer.Option(3, min=1, max=50),
    lexical: bool = typer.Option(False, "--lexical"),
    answers: bool = typer.Option(False, "--answers"),
    resume: bool = typer.Option(False, "--resume", help="Save and reuse completed --answers cases locally."),
    generation_model: list[str] = typer.Option(
        [], "--generation-model",
        help="Compare answer models over identical retrieval. Repeat once per model.",
    ),
    judge: str = typer.Option("", "--judge", help="Ollama model that grades --answers semantically."),
) -> None:
    """Measure retrieval or generated answers against a labeled JSON file."""
    try:
        if resume and not answers:
            raise ValueError("--resume requires --answers.")
        if (generation_model or judge) and not answers:
            raise ValueError("--generation-model and --judge require --answers.")
        if generation_model and resume:
            raise ValueError("--resume cannot be combined with --generation-model.")
        prompts = json.loads(cases.read_text(encoding="utf-8-sig"))
        if isinstance(prompts, dict) and isinstance(prompts.get("cases"), list):
            prompts = prompts["cases"]
        config = load_config()
        if answers and (lexical or config.backend_type != "ollama"):
            raise ValueError("Answer evaluation requires the local Ollama backend.")
        if config.backend_type == "ollama" and not lexical:
            with create_research_client(config, ollama_factory=OllamaClient) as client:
                backend = LocalResearch(config, local_store_path(), client)
                grader = None
                if judge:
                    from research_rag.judge import make_judge

                    grader = make_judge(client, judge)
                if resume:
                    from research_rag.checkpoints import evaluate_resumable

                    result = evaluate_resumable(
                        backend, prompts, project_dir() / "evaluations", judge=grader,
                    )
                elif generation_model:
                    from research_rag.comparison import compare_models

                    result = compare_models(backend, prompts, generation_model, judge=grader)
                elif answers:
                    result = evaluate_answers(
                        lambda query: answer_with_context(backend, query), prompts, judge=grader,
                    )
                else:
                    result = evaluate_retrieval(
                        lambda query: backend.search_expanded(query, limit=limit, debug=True), prompts, limit,
                    )
        else:
            documents = scan_sources(config)
            result = evaluate_retrieval(
                lambda query: search_documents(documents, query, limit=limit), prompts, limit,
            )
    except (BackendError, OSError, ValueError, ConfigError, SourceError, StoreError) as exc:
        typer.echo(json.dumps({"error": str(exc)}))
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))


@benchmark_app.command("litqa2")
def benchmark_litqa2(
    limit: int = typer.Option(5, min=1, max=50),
    refresh: bool = typer.Option(False, "--refresh", help="Download the pinned public split again."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Evaluate retrieval for public LitQA2 papers present in the configured corpus."""
    try:
        config = load_config()
        rows = load_litqa2(local_index_path().parent / "benchmarks", refresh=refresh)
        documents = scan_sources(config)
        if config.backend_type == "ollama":
            with create_research_client(config, ollama_factory=OllamaClient) as client:
                backend = LocalResearch(config, local_store_path(), client)
                report = evaluate_litqa2_retrieval(
                    rows, documents, lambda query: backend.search_expanded(query, limit=limit),
                    limit=limit,
                )
        else:
            report = evaluate_litqa2_retrieval(
                rows, documents,
                lambda query: search_documents(documents, query, limit=limit), limit=limit,
            )
    except (BackendError, OSError, ValueError, ConfigError, SourceError) as exc:
        typer.echo(json.dumps({"error": str(exc)}, ensure_ascii=False))
        raise typer.Exit(1) from exc
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False))
    else:
        typer.echo(
            f"LitQA2 public: {report['benchmark_cases']} preguntas; "
            f"{report['covered_cases']} cubiertas por el corpus "
            f"({report['corpus_coverage']:.1%})."
        )
        typer.echo(
            f"Recall@{limit} entre papers presentes: "
            f"{report['answerable_recall_at_limit']:.1%} "
            f"({report['hits']}/{report['covered_cases']}); MRR "
            f"{report['mean_reciprocal_rank']:.3f}."
        )
        typer.echo(
            "Este comando mide recuperación por DOI, no exactitud de respuesta; "
            "papers ausentes se cuentan como cobertura, no como fallos."
        )


@benchmark_app.command("scifact")
def benchmark_scifact(
    limit: int = typer.Option(5, min=1, max=50),
    split: str = typer.Option("dev", "--split", help="SciFact claim split: dev or train."),
    refresh: bool = typer.Option(False, "--refresh", help="Download the official dataset release again."),
    answers: bool = typer.Option(False, "--answers", help="Run end-to-end verdict and citation QA with Ollama."),
    product_answers: bool = typer.Option(False, "--product-answers", help="Run sampled claims through LocalResearch.ask. Set RESEARCH_RAG_NLI to a model ID or 'none' to override verification settings."),
    chat_model: str | None = typer.Option(None, "--chat-model", help="Override the configured Ollama chat model for a benchmark run."),
    max_cases: int | None = typer.Option(None, min=1, max=809, help="Limit QA cases; product mode defaults to a stratified sample of 30."),
    skip_cases: int = typer.Option(0, min=0, max=808, help="Skip positions in a deterministic round-robin label order; late slices may be imbalanced after a class is exhausted."),
    rerun_answers: bool = typer.Option(False, "--rerun-answers", help="Ignore cached QA outputs and recompute."),
    rerank: bool = typer.Option(False, "--rerank", help="Rerank the BM25 top candidates with the configured cross-encoder (retrieval mode)."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run the SciFact dev retrieval benchmark over its bundled abstract corpus."""
    try:
        cache_dir = local_index_path().parent / "benchmarks"
        documents, claims, _ = load_scifact(cache_dir, refresh=refresh)
        if split == "train":
            claims = load_scifact_training_claims(cache_dir)
        elif split != "dev":
            raise ValueError("SciFact split must be either 'dev' or 'train'.")
        retriever = _PreparedBM25(documents)
        try:
            if answers and product_answers:
                raise ValueError("Choose either --answers or --product-answers, not both.")
            if answers or product_answers:
                config = load_config()
                if config.backend_type != "ollama":
                    raise ValueError("SciFact answer evaluation requires the configured Ollama backend.")
                if chat_model:
                    config.chat_model = chat_model
                    config.generation_model = chat_model
                with create_research_client(config, ollama_factory=OllamaClient) as client:
                    if product_answers:
                        report = evaluate_scifact_product_answers(
                            claims, documents, retriever, client, config,
                            limit=limit, max_cases=max_cases or 30, skip_cases=skip_cases,
                        )
                    else:
                        report = evaluate_scifact_answers(
                            claims, documents, retriever, client, config.generation_model or config.chat_model,
                            limit=limit, max_cases=max_cases, skip_cases=skip_cases,
                            cache_path=cache_dir / "scifact-answer-cache.json",
                            refresh_cache=rerun_answers,
                        )
            elif rerank:
                config = load_config() if config_exists() else Config()
                reranker = load_reranker(config)
                if isinstance(reranker, NullReranker):
                    raise ValueError("--rerank needs a configured reranker and the 'rerank' extra.")
                depth = max(limit, config.rerank_candidates)
                reranked = RerankedRetriever(retriever, reranker, depth=depth)
                report = evaluate_scifact_retrieval(
                    claims, documents, lambda query: reranked(query, limit=limit), limit=limit,
                    score_scope=f"BM25 top-{depth} reranked by {reranker.name} over the official "
                                "SciFact abstract corpus",
                )
                report.update(reranked.stats(), reranker=reranker.name,
                              rerank_device=getattr(reranker, "device", None), rerank_candidates=depth)
            else:
                report = evaluate_scifact_retrieval(
                    claims, documents,
                    lambda query: retriever(query, limit=limit), limit=limit,
                )
        finally:
            retriever.close()
        report["dataset_split"] = split
        report["dataset_cases"] = len(claims)
    except (BackendError, OSError, ValueError) as exc:
        typer.echo(json.dumps({"error": str(exc)}, ensure_ascii=False))
        raise typer.Exit(1) from exc
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False))
    elif answers or product_answers:
        typer.echo(
            f"SciFact RAG: accuracy {report['accuracy']:.1%}, macro-F1 "
            f"{report['macro_f1']:.3f}, n={report['evaluated_cases']} "
            f"(model {report['model']}, BM25 top-{report['limit']})."
        )
        if product_answers:
            typer.echo(
                f"NLI model used: {report['nli_model']} "
                f"(requested: {report['nli_requested']}, device: {report['nli_device'] or 'n/a'})."
            )
        typer.echo(
            f"Abstention accuracy: {report['abstention_accuracy']:.1%}; "
            f"retrieval evidence recall@{limit}: {report['retrieval_evidence_recall_at_k']:.1%}; "
            f"cited evidence recall: {report['answerable_claim_citation_recall']:.1%}; "
            f"citation precision: {report['citation_precision'] if report['citation_precision'] is not None else 'n/a'}."
        )
    else:
        typer.echo(
            f"SciFact dev: recall@{limit} {report['answerable_recall_at_limit']:.1%} "
            f"({report['hits']}/{report['evidence_labeled_cases']} claims con evidencia); "
            f"MRR {report['mean_reciprocal_rank']:.3f}."
        )
        if rerank:
            typer.echo(
                f"Reranker {report['reranker']} ({report.get('rerank_device')}) sobre BM25 "
                f"top-{report['rerank_candidates']}: {report.get('rerank_seconds_mean')} s/consulta."
            )
        typer.echo(
            f"BM25 sobre {report['corpus_documents']} abstracts; "
            f"{report['unanswerable_claims_excluded']} claims sin evidencia anotada excluidas."
        )


@benchmark_app.command("generate-local")
def benchmark_generate_local(
    limit: int = typer.Option(100, min=1, max=2000),
    output: Path = typer.Option(Path(".research-rag/benchmarks/local-synthetic.json")),
) -> None:
    """Generate quote-grounded synthetic QA cases from the local Ollama index."""
    try:
        config = load_config()
        if config.backend_type != "ollama":
            raise ValueError("Synthetic case generation currently requires the local Ollama index.")
        with create_research_client(config, ollama_factory=OllamaClient) as client:
            backend = LocalResearch(config, local_store_path(), client)
            index = backend._read_index()
            if not index or not index.get("passages"):
                raise ValueError("The local index is empty; run 'research-rag sync' first.")
            cases = generate_local_cases(index["passages"], client, config.generation_model or config.chat_model, limit=limit)
        if not cases:
            raise ValueError("The model produced no quote-validated cases; check the chat model and corpus.")
        save_cases(output, cases, metadata={
            "kind": "synthetic-unreviewed",
            "source": "local indexed passages",
            "count": len(cases),
            "generator_model": config.generation_model or config.chat_model,
            "created_by": "research-rag benchmark generate-local",
        })
    except (BackendError, OSError, ValueError, ConfigError) as exc:
        typer.echo(json.dumps({"error": str(exc)}, ensure_ascii=False))
        raise typer.Exit(1) from exc
    typer.echo(f"Generadas {len(cases)} preguntas con cita textual validada: {output}")
    typer.echo("Son datos sintéticos sin revisión humana; úsalos para diagnóstico, no como holdout independiente.")


@app.command("export-onnx")
def export_onnx(
    model: str = typer.Option(..., "--model", help="Which model to export: reranker or nli."),
    quantize: str = typer.Option("", "--quantize", help="Optional quantization: int8."),
) -> None:
    """Export a reranker or NLI model to ONNX for the CPU backend."""
    kind = model.strip().lower()
    if kind not in {"reranker", "nli"}:
        raise typer.BadParameter("choose 'reranker' or 'nli'", param_hint="--model")
    mode = quantize.strip().lower() or None
    if mode is not None and mode != "int8":
        raise typer.BadParameter("only 'int8' quantization is supported", param_hint="--quantize")
    config = load_config() if config_exists() else Config()
    if kind == "reranker":
        name = configured_reranker_name(config)
        if name.lower() in {"", "none", "off", "false", "0"}:
            name = DEFAULT_RERANKER_MODEL
    else:
        name = configured_nli_name(config)
        if name.lower() == "none":
            name = DEFAULT_NLI_MODEL
    try:
        metadata = onnx_support.export_model(name, quantize=mode)
    except Exception as exc:  # noqa: BLE001 - optional export backend errors vary
        console.print(f"[red]ONNX export failed:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    directory = onnx_support.model_cache_dir(name)
    console.print(f"[green]Exported[/green] {escape(name)} -> {escape(str(directory))}")
    console.print(
        f"  file: {metadata.get('file')}  opset: {metadata.get('opset')}  "
        f"quantized: {metadata.get('quantized')}"
    )


@app.command()
def inventory(as_json: bool = typer.Option(False, "--json")) -> None:
    """List the current source documents without contacting AnythingLLM."""
    try:
        config = load_config()
        documents = scan_sources(config)
    except (ConfigError, SourceError) as exc:
        if as_json:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            console.print(escape(str(exc)), style="red")
        raise typer.Exit(1) from exc

    entries = [
        {
            "reference": f"{doc.source_type.value}:{doc.source_key}",
            "title": doc.title,
            "coverage": doc.metadata.get("coverage"),
            "doi": doc.metadata.get("doi") or None,
        }
        for doc in documents
    ]
    if as_json:
        typer.echo(json.dumps({
            "project": config.project_name,
            "workspace": config.workspace,
            "counts": dict(Counter(doc.source_type.value for doc in documents)),
            "documents": entries,
        }, ensure_ascii=False))
        return

    table = Table(title=f"Source inventory ({len(entries)} documents)")
    for column in ("Reference", "Title", "Coverage"):
        table.add_column(column)
    for entry in entries:
        table.add_row(escape(entry["reference"]), escape(entry["title"]), entry["coverage"] or "")
    console.print(table)


@app.command()
def status() -> None:
    """Show the current sync state."""
    config = _require_config()
    console.print(f"[bold]Project:[/bold] {config.project_name}")
    console.print(f"[bold]Workspace:[/bold] {config.workspace}")

    table = Table(title="Synced documents")
    table.add_column("Source", style="bold")
    table.add_column("Documents", justify="right")
    errors = 0
    if config.backend_type == "ollama":
        try:
            with create_research_client(config, ollama_factory=OllamaClient) as client:
                report = LocalResearch(config, local_store_path(), client).status()
        except BackendError as exc:
            console.print(escape(str(exc)), style="red")
            raise typer.Exit(1) from exc
        counts = report["counts"]
        # Keep paths copyable in narrow terminals and redirected logs.
        typer.echo(f"Local index: {report['store']}")
        typer.echo(f"Local index passages: {report['passages']} ({report['embeddings']} stored embeddings)")
        if report["indexed_at"]:
            typer.echo(f"Last sync (UTC): {report['indexed_at']}")
    else:
        with State(state_db_path()) as state:
            counts = state.counts()
            errors = state.error_count()
    for source_type in ("code", "notes", "papers", "zotero"):
        table.add_row(source_type, str(counts.get(source_type, 0)))
    if errors:
        table.add_row("[red]with errors[/red]", str(errors))
    console.print(table)


@app.command()
def doctor() -> None:
    """Check the health of the environment and integrations."""
    results: list[tuple[str, bool, str]] = []

    py_ok = sys.version_info >= (3, 11)
    results.append(
        ("Python", py_ok, f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    )

    if not config_exists():
        results.append(("Configuration", False, "missing — run 'research-rag setup'"))
        _print_doctor(results)
        raise typer.Exit(1)

    config = _require_config()
    results.append(("Configuration", True, str(config_path())))

    for label, path in (("Code folder", config.code_path), ("Notes folder", config.notes_path)):
        if path is None:
            results.append((label, True, "not configured"))
        elif path.is_dir():
            results.append((label, True, str(path)))
        else:
            results.append((label, False, f"missing: {path}"))

    if config.zotero_enabled and not config.zotero_collection_key:
        results.append(("Zotero", False, "collection key missing"))
    elif config.zotero_enabled:
        zotero_ok, zotero_detail = _check_zotero(config.zotero_collection_key)
        results.append(("Zotero", zotero_ok, zotero_detail))
    else:
        results.append(("Zotero", True, "not configured"))

    if config.backend_type == "ollama":
        try:
            with create_research_client(config, ollama_factory=OllamaClient) as client:
                models = client.models()
                if config.generation_provider == "openai_compatible":
                    try:
                        generation_models = client.chat_client.models()
                        requested = [config.generation_model or config.chat_model]
                        if config.generation_audit_model:
                            requested.append(config.generation_audit_model)
                        missing = [model for model in requested if model not in generation_models]
                        results.append(("Generation", not missing, f"Models unavailable: {', '.join(missing)}" if missing else config.generation_base_url))
                    except BackendError as exc:
                        results.append(("Generation", False, str(exc)))
            results.append(("Ollama", True, config.backend_url))
            checks = [("Embeddings", config.embedding_model)]
            if config.generation_provider == "ollama":
                checks.append(("Chat", config.generation_model or config.chat_model))
                if config.generation_audit_model:
                    checks.append(("Audit", config.generation_audit_model))
            for label, model in checks:
                detail = model if model in models else f"run 'ollama pull {model}'"
                results.append((label, model in models, detail))
        except BackendError as exc:
            results.append(("Ollama", False, str(exc)))
        _print_doctor(results)
        if any(not ok for _, ok, _ in results):
            raise typer.Exit(1)
        return

    sqlite_ok = _check_sqlite()
    results.append(("SQLite", sqlite_ok, str(state_db_path())))

    api_key = get_api_key()
    results.append(("API key", api_key is not None, "set" if api_key else "missing"))

    if api_key:
        backend = AnythingLLMBackend(config.backend_url, api_key)
        try:
            healthy = backend.health_check()
            results.append(("AnythingLLM", healthy, config.backend_url))
            if healthy:
                try:
                    slug = backend.ensure_workspace(config.workspace)
                    results.append(("Workspace", True, slug))
                except BackendError as exc:
                    results.append(("Workspace", False, str(exc)))
        except Exception as exc:  # pragma: no cover - defensive
            results.append(("AnythingLLM", False, str(exc)))
        finally:
            backend.close()
    else:
        results.append(("AnythingLLM", False, "skipped — no API key"))
        results.append(("Workspace", False, "skipped — no API key"))

    _print_doctor(results)
    if any(not ok for _, ok, _ in results):
        raise typer.Exit(1)


def _check_sqlite() -> bool:
    try:
        with State(state_db_path()):
            return True
    except Exception:
        return False


def _check_zotero(collection_key: str) -> tuple[bool, str]:
    try:
        with ZoteroClient() as client:
            if not client.is_available():
                return False, "not running or Local API disabled"
            for collection in client.list_collections():
                if collection["key"] == collection_key:
                    return True, collection["name"]
        return False, f"collection '{collection_key}' not found"
    except ZoteroError as exc:
        return False, str(exc)


@app.command()
def reset() -> None:
    """Delete local sync state (documents in AnythingLLM are left untouched)."""
    if not config_exists():
        console.print("[yellow]No configuration found; nothing to reset.[/yellow]")
        raise typer.Exit(0)

    config = _require_config()
    local = config.backend_type == "ollama"
    message = "Delete the local search index?" if local else (
        "Delete local sync state? Documents already in AnythingLLM must be removed manually in its UI."
    )
    confirmed = questionary.confirm(message, default=False).ask()
    if not confirmed:
        raise typer.Exit(0)

    paths = [local_store_path(), local_index_path()] if local else [state_db_path()]
    existing = [path for path in paths if path.exists()]
    for path in existing:
        path.unlink()
    if existing:
        console.print("[green]Sync state reset.[/green]")
    else:
        console.print("No sync state found.")


def _print_doctor(results: list[tuple[str, bool, str]]) -> None:
    for label, ok, detail in results:
        mark = "[green]✓[/green]" if ok else "[red]✗[/red]"
        console.print(f"  {mark} {label:<16} {detail}")
    console.print()


def _require_config() -> Config:
    try:
        return load_config()
    except ConfigError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

@app.command("serve")
def serve_web(port: int = typer.Option(8765, min=1, max=65535)) -> None:
    """Serve the researcher interface on localhost."""
    try:
        from research_rag.web.server import serve
    except ImportError as exc:
        raise typer.BadParameter('Install the web extra: pip install "research-rag[web]"') from exc
    serve(port)

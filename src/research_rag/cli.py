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

from research_rag import __version__
from research_rag.backends.anythingllm import AnythingLLMBackend
from research_rag.backends.base import BackendError
from research_rag.backends.ollama import OllamaClient
from research_rag.benchmarks import (
    _PreparedBM25, evaluate_litqa2_retrieval, evaluate_scifact_answers,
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
    save_config,
    save_secrets,
    state_db_path,
)
from research_rag.evaluation import evaluate_answers, evaluate_retrieval
from research_rag.local import LocalResearch
from research_rag.review import LITERATURE_QUESTION, review_project
from research_rag.retrieval import search_documents
from research_rag.sources import SourceError
from research_rag.sources.zotero import ZoteroClient, ZoteroError
from research_rag.state import State
from research_rag.sync import run_sync, scan_sources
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


def main() -> None:
    _configure_encoding()
    app()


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
def sync(review_after: bool = typer.Option(False, "--review")) -> None:
    """Scan sources and synchronize the configured index."""
    config = _require_config()
    if config.backend_type == "ollama":
        try:
            typer.echo("Scanning and indexing local sources...", err=True)
            with OllamaClient(config.backend_url) as client:
                report = LocalResearch(config, local_index_path(), client).sync(scan_sources(config))
        except (BackendError, SourceError) as exc:
            console.print(escape(str(exc)), style="red")
            raise typer.Exit(1) from exc
        typer.echo(
            f"Indexed {report['documents']} documents, {report['passages']} passages "
            f"({report['embedded']} new embeddings)."
        )
        if review_after:
            _run_research_command(review_project, as_json=False)
        return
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


@app.command()
def ask(question: str, as_json: bool = typer.Option(False, "--json")) -> None:
    """Ask the indexed project a question and return the retrieved evidence."""
    if not question.strip():
        raise typer.BadParameter("Provide a non-empty question.")
    _run_research_command(lambda backend, workspace: backend.ask(workspace, question), as_json)


@app.command()
def review(as_json: bool = typer.Option(False, "--json")) -> None:
    """Review progress, evidence gaps and proposed next steps."""
    _run_research_command(review_project, as_json)


@app.command()
def literature(topic: str = typer.Argument(""), as_json: bool = typer.Option(False, "--json")) -> None:
    """Generate a Markdown evidence matrix from the retrieved literature."""
    question = LITERATURE_QUESTION
    if topic.strip():
        question += f" Tema de interés: {topic.strip()}"
    def build_matrix(backend, workspace):
        if isinstance(backend, LocalResearch):
            return backend.literature(topic.strip())
        return backend.ask(workspace, question, source_type="zotero")

    _run_research_command(build_matrix, as_json)


def _run_research_command(operation, as_json: bool) -> None:
    try:
        config = load_config()
        if config.backend_type == "ollama":
            with OllamaClient(config.backend_url) as client:
                result = operation(LocalResearch(config, local_index_path(), client), config.workspace)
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


def _print_answer(result: dict) -> None:
    if result["status"] == "no_evidence":
        typer.echo("No usable evidence was found for this question.")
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
            if item.get("locator"):
                typer.echo(item["locator"])
            description = item.get("description")
            if isinstance(description, str) and description.startswith("coverage: "):
                typer.echo(description)
            elif item.get("coverage"):
                typer.echo(f"coverage: {item['coverage']}")
            for line in item["excerpt"].splitlines():
                typer.echo(f"> {line}")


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
    limit: int = typer.Option(5, min=1, max=50),
    as_json: bool = typer.Option(False, "--json"),
    lexical: bool = typer.Option(False, "--lexical"),
    debug: bool = typer.Option(False, "--debug", help="Show retrieval channels, scores, and exclusions."),
) -> None:
    """Retrieve cited passages directly from the live sources."""
    if not query.strip():
        raise typer.BadParameter("Provide a non-empty query.")
    try:
        config = load_config()
        if config.backend_type == "ollama" and not lexical:
            with OllamaClient(config.backend_url) as client:
                backend = LocalResearch(config, local_index_path(), client)
                matches = backend.search_expanded(query, limit=limit, debug=debug)
        else:
            matches = search_documents(scan_sources(config), query, limit=limit, debug=debug)
    except (BackendError, ConfigError, SourceError) as exc:
        if as_json:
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
    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=False))
    elif matches:
        for item in matches:
            typer.echo(f"{item['reference']} · {item['title']}\n{item['excerpt']}\n")
        if debug:
            typer.echo("Retrieval trace:")
            for item in trace:
                channel_scores = item.get("channel_scores", {})
                channel_ranks = item.get("channel_ranks", {})
                typer.echo(
                    f"  {item['reference']} selected={item['selected']} reason={item['reason']} "
                    f"bm25={item.get('bm25_score', channel_scores.get('bm25'))} "
                    f"vector={channel_scores.get('vector')} ranks={channel_ranks}"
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
            if debug_details.get("rejected_anchor"):
                typer.echo(f"Rejected unmatched entity: {debug_details['rejected_anchor']}")


@app.command()
def evaluate(
    cases: Path, limit: int = typer.Option(3, min=1, max=50),
    lexical: bool = typer.Option(False, "--lexical"),
    answers: bool = typer.Option(False, "--answers"),
) -> None:
    """Measure retrieval or generated answers against a labeled JSON file."""
    try:
        prompts = json.loads(cases.read_text(encoding="utf-8-sig"))
        if isinstance(prompts, dict) and isinstance(prompts.get("cases"), list):
            prompts = prompts["cases"]
        config = load_config()
        if answers and (lexical or config.backend_type != "ollama"):
            raise ValueError("Answer evaluation requires the local Ollama backend.")
        if config.backend_type == "ollama" and not lexical:
            with OllamaClient(config.backend_url) as client:
                backend = LocalResearch(config, local_index_path(), client)
                if answers:
                    result = evaluate_answers(lambda query: backend.ask(config.workspace, query), prompts)
                else:
                    result = evaluate_retrieval(
                        lambda query: backend.search_expanded(query, limit=limit), prompts, limit,
                    )
        else:
            documents = scan_sources(config)
            result = evaluate_retrieval(
                lambda query: search_documents(documents, query, limit=limit), prompts, limit,
            )
    except (BackendError, OSError, ValueError, ConfigError, SourceError) as exc:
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
            with OllamaClient(config.backend_url) as client:
                backend = LocalResearch(config, local_index_path(), client)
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
    product_answers: bool = typer.Option(False, "--product-answers", help="Run sampled claims through LocalResearch.ask and its citation audit."),
    chat_model: str | None = typer.Option(None, "--chat-model", help="Override the configured Ollama chat model for a benchmark run."),
    max_cases: int | None = typer.Option(None, min=1, max=809, help="Limit QA cases; product mode defaults to a stratified sample of 30."),
    skip_cases: int = typer.Option(0, min=0, max=808, help="Skip positions in a deterministic round-robin label order; late slices may be imbalanced after a class is exhausted."),
    rerun_answers: bool = typer.Option(False, "--rerun-answers", help="Ignore cached QA outputs and recompute."),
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
                with OllamaClient(config.backend_url) as client:
                    if product_answers:
                        report = evaluate_scifact_product_answers(
                            claims, documents, retriever, client, config,
                            limit=limit, max_cases=max_cases or 30, skip_cases=skip_cases,
                        )
                    else:
                        report = evaluate_scifact_answers(
                            claims, documents, retriever, client, config.chat_model,
                            limit=limit, max_cases=max_cases, skip_cases=skip_cases,
                            cache_path=cache_dir / "scifact-answer-cache.json",
                            refresh_cache=rerun_answers,
                        )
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
        with OllamaClient(config.backend_url) as client:
            backend = LocalResearch(config, local_index_path(), client)
            index = backend._read_index()
            if not index or not index.get("passages"):
                raise ValueError("The local index is empty; run 'research-rag sync' first.")
            cases = generate_local_cases(index["passages"], client, config.chat_model, limit=limit)
        if not cases:
            raise ValueError("The model produced no quote-validated cases; check the chat model and corpus.")
        save_cases(output, cases, metadata={
            "kind": "synthetic-unreviewed",
            "source": "local indexed passages",
            "count": len(cases),
            "generator_model": config.chat_model,
            "created_by": "research-rag benchmark generate-local",
        })
    except (BackendError, OSError, ValueError, ConfigError) as exc:
        typer.echo(json.dumps({"error": str(exc)}, ensure_ascii=False))
        raise typer.Exit(1) from exc
    typer.echo(f"Generadas {len(cases)} preguntas con cita textual validada: {output}")
    typer.echo("Son datos sintéticos sin revisión humana; úsalos para diagnóstico, no como holdout independiente.")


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
            with OllamaClient(config.backend_url) as client:
                report = LocalResearch(config, local_index_path(), client).status()
        except BackendError as exc:
            console.print(escape(str(exc)), style="red")
            raise typer.Exit(1) from exc
        counts = report["counts"]
        console.print(f"Local index passages: {report['passages']}")
        if report["indexed_at"]:
            typer.echo(f"Last sync (UTC): {report['indexed_at']}")
    else:
        with State(state_db_path()) as state:
            counts = state.counts()
            errors = state.error_count()
    for source_type in ("code", "notes", "zotero"):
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
            with OllamaClient(config.backend_url) as client:
                models = client.models()
            results.append(("Ollama", True, config.backend_url))
            for label, model in (("Embeddings", config.embedding_model), ("Chat", config.chat_model)):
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

    db_path = local_index_path() if local else state_db_path()
    if db_path.exists():
        db_path.unlink()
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

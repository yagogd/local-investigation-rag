"""Command-line interface: setup, sync, status, doctor."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import questionary
import typer
from rich.console import Console
from rich.table import Table

from research_rag import __version__
from research_rag.backends.anythingllm import AnythingLLMBackend
from research_rag.backends.base import BackendError
from research_rag.config import (
    DEFAULT_BASE_URL,
    ENV_API_KEY,
    Config,
    ConfigError,
    config_exists,
    config_path,
    get_api_key,
    load_config,
    save_config,
    save_secrets,
    state_db_path,
)
from research_rag.sources import SourceError
from research_rag.sources.zotero import ZoteroClient, ZoteroError
from research_rag.state import State
from research_rag.sync import run_sync
from research_rag.util.folder_picker import pick_folder

app = typer.Typer(add_completion=False, help="Local-first RAG ingest for AnythingLLM.")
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
def setup() -> None:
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

    backend_url = questionary.text(
        "AnythingLLM base URL", default=DEFAULT_BASE_URL
    ).ask() or DEFAULT_BASE_URL
    workspace = questionary.text(
        "AnythingLLM workspace name", default=_slugify(project_name)
    ).ask() or _slugify(project_name)

    env_key = os.environ.get(ENV_API_KEY)
    if env_key:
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
def sync() -> None:
    """Scan sources and synchronize changes with AnythingLLM."""
    config = _require_config()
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
def status() -> None:
    """Show the current sync state."""
    config = _require_config()
    console.print(f"[bold]Project:[/bold] {config.project_name}")
    console.print(f"[bold]Workspace:[/bold] {config.workspace}")

    table = Table(title="Synced documents")
    table.add_column("Source", style="bold")
    table.add_column("Documents", justify="right")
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

    config = load_config()
    results.append(("Configuration", True, str(config_path())))

    for label, path in (("Code folder", config.code_path), ("Notes folder", config.notes_path)):
        if path is None:
            results.append((label, True, "not configured"))
        elif path.is_dir():
            results.append((label, True, str(path)))
        else:
            results.append((label, False, f"missing: {path}"))

    if config.zotero_enabled and config.zotero_collection_key:
        zotero_ok, zotero_detail = _check_zotero(config.zotero_collection_name)
        results.append(("Zotero", zotero_ok, zotero_detail))
    else:
        results.append(("Zotero", True, "not configured"))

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


def _check_zotero(collection_name: str | None) -> tuple[bool, str]:
    client = ZoteroClient()
    try:
        if client.is_available():
            return True, collection_name or "available"
        return False, "not running or Local API disabled"
    except Exception as exc:  # pragma: no cover - defensive
        return False, str(exc)
    finally:
        client.close()


@app.command()
def reset() -> None:
    """Delete local sync state (documents in AnythingLLM are left untouched)."""
    if not config_exists():
        console.print("[yellow]No configuration found; nothing to reset.[/yellow]")
        raise typer.Exit(0)

    confirmed = questionary.confirm(
        "Delete local sync state? Documents already in AnythingLLM must be "
        "removed manually in its UI.",
        default=False,
    ).ask()
    if not confirmed:
        raise typer.Exit(0)

    db_path = state_db_path()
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

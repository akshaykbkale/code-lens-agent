"""CLI entry point for the code understanding agent."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

app = typer.Typer(
    name="code-lens-agent",
    help=(
        "AI-powered code understanding agent. "
        "Index a repository once, then ask unlimited questions."
    ),
    add_completion=False,
)
console = Console()


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def resolve_repo_url(repo_ref: str) -> str:
    """Convert short references like 'owner/repo' to full GitHub URLs.

    Args:
        repo_ref: A full URL, 'owner/repo', or partial repo name.

    Returns:
        Full HTTPS URL.

    Raises:
        ValueError: If the reference cannot be resolved to a URL.
    """
    ref = repo_ref.strip()
    if ref.startswith("http://") or ref.startswith("https://"):
        return ref
    if "/" in ref and not ref.startswith("/"):
        return f"https://github.com/{ref}"
    raise ValueError(
        f"Cannot resolve '{repo_ref}'. Use a full URL or 'owner/repo' format."
    )


def _resolve_scope(scope: str, kb) -> Optional[str]:
    """Resolve a user-supplied scope string to a concrete directory path.

    Accepts service names (e.g., 'auth'), root paths (e.g., 'src/auth'),
    or any partial path that matches files in the index.

    Args:
        scope: User-supplied scope string.
        kb: Loaded KnowledgeBase instance.

    Returns:
        Resolved directory path string, or None if no match found.
    """
    scope_lower = scope.lower().strip().strip("/")

    # Check detected services first
    for svc in kb.services.get("services", []):
        if scope_lower == svc.get("name", "").lower():
            return svc["root_path"]
        if scope_lower == svc.get("root_path", "").lower():
            return svc["root_path"]

    # Check for matching chunks by file path substring
    matching_chunks = [
        c for c in kb.chunk_map.values()
        if scope_lower in c.file_path.lower()
    ]
    if matching_chunks:
        paths = [c.file_path for c in matching_chunks]
        if len(paths) == 1:
            return os.path.dirname(paths[0]) or scope
        common = os.path.commonpath(paths) if len(paths) > 1 else os.path.dirname(paths[0])
        return common if common else scope

    return None


async def ensure_indexed(
    repo_ref: str,
    settings,
    force_refresh: bool = False,
) -> object:
    """Guarantee that a repo is indexed and return a loaded KnowledgeBase.

    On the fast path (already indexed), this just loads the index from disk.
    On the slow path, it runs the full indexing pipeline.

    Args:
        repo_ref: Full URL, 'owner/repo', or partial name.
        settings: Application Settings instance.
        force_refresh: If True, check for new commits and re-index if found.

    Returns:
        A KnowledgeBase instance ready for querying.
    """
    from code_lens_agent.indexer.pipeline import incremental_reindex, index_repository
    from code_lens_agent.indexer.git_cloner import get_remote_head_sha
    from code_lens_agent.storage.index_registry import IndexRegistry
    from code_lens_agent.storage.knowledge_base import KnowledgeBase

    registry = IndexRegistry(settings)

    # Try to find an existing index using flexible name matching
    manifest = registry.find_repo(repo_ref)

    if manifest and manifest.status == "ready" and not force_refresh:
        return KnowledgeBase(registry.index_dir(manifest.repo_url))

    # Resolve to a full URL for indexing
    repo_url = resolve_repo_url(repo_ref)

    if manifest and force_refresh:
        try:
            remote_sha = await get_remote_head_sha(repo_url)
            if not registry.needs_refresh(repo_url, remote_sha):
                return KnowledgeBase(registry.index_dir(repo_url))
            # Incremental re-index
            await incremental_reindex(repo_url, settings)
            return KnowledgeBase(registry.index_dir(repo_url))
        except Exception as exc:
            console.print(f"[yellow]Warning: refresh check failed ({exc}). Using cached index.[/yellow]")
            return KnowledgeBase(registry.index_dir(manifest.repo_url))

    # Full indexing pipeline
    await index_repository(repo_url, settings)
    return KnowledgeBase(registry.index_dir(repo_url))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def index(
    repo_url: str = typer.Argument(
        help="GitHub repo URL (e.g., https://github.com/acme/api)"
    ),
    branch: str = typer.Option("main", "-b", "--branch", help="Branch to index"),
) -> None:
    """Index a repository (one-time operation). Run before asking questions."""
    asyncio.run(_index(repo_url, branch))


async def _index(repo_url: str, branch: str) -> None:
    from code_lens_agent.config import Settings
    from code_lens_agent.indexer.pipeline import index_repository
    from code_lens_agent.storage.index_registry import IndexRegistry
    from code_lens_agent.storage.knowledge_base import KnowledgeBase

    settings = Settings(default_branch=branch)
    registry = IndexRegistry(settings)

    # Check if already indexed
    if registry.is_indexed(repo_url):
        manifest = registry.load_manifest(repo_url)
        kb = KnowledgeBase(registry.index_dir(repo_url))
        console.print(
            f"[green]Already indexed![/green] "
            f"{manifest.total_chunks} chunks, {manifest.total_symbols} symbols"
        )
        console.print(
            f"[dim]Indexed at: {manifest.indexed_at.strftime('%Y-%m-%d %H:%M')}[/dim]"
        )
        _show_services(kb)
        return

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Indexing repository...", total=None)
        manifest = await index_repository(repo_url, settings)
        progress.update(task, description="Done!", completed=True)

    console.print(f"\n[green]Indexed successfully![/green]")
    console.print(f"  Files:   {manifest.total_files}")
    console.print(f"  Chunks:  {manifest.total_chunks}")
    console.print(f"  Symbols: {manifest.total_symbols}")
    console.print(f"  Time:    {manifest.index_duration_seconds:.1f}s")

    kb = KnowledgeBase(registry.index_dir(repo_url))
    _show_services(kb)

    slug = manifest.repo_slug.split("_", 1)[-1].replace("_", "/") if "_" in manifest.repo_slug else manifest.repo_slug
    console.print(f"\n[bold]Now ask questions:[/bold]")
    console.print(f'  code-lens-agent ask {slug} "How does authentication work?"')


def _show_services(kb) -> None:
    """Print detected services to the console."""
    services = kb.services.get("services", [])
    if services and len(services) > 1:
        console.print(f"\n[bold]Detected services:[/bold]")
        for svc in services:
            console.print(
                f"  • {svc['name']} ({svc['root_path']}) — {svc.get('file_count', '?')} files"
            )


@app.command()
def ask(
    repo: str = typer.Argument(
        help="Repo name, slug, or URL (e.g., 'acme/ecommerce-api' or 'ecommerce-api')"
    ),
    question: str = typer.Argument(help="Your question about the codebase"),
    scope: Optional[str] = typer.Option(
        None,
        "--scope",
        "-s",
        help="Scope to a service/directory (e.g., 'src/auth', 'cart')",
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="Check for new commits and re-index changed files before querying",
    ),
    verbose: bool = typer.Option(False, "-v", help="Show agent reasoning steps"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override LLM model"),
) -> None:
    """Ask a question about an indexed repository."""
    asyncio.run(_ask(repo, question, scope, refresh, verbose, model))


async def _ask(
    repo: str,
    question: str,
    scope: Optional[str],
    refresh: bool,
    verbose: bool,
    model: Optional[str],
) -> None:
    from code_lens_agent.agent.orchestrator import AgentOrchestrator
    from code_lens_agent.config import Settings
    from code_lens_agent.storage.index_registry import IndexRegistry

    settings = Settings()
    if model:
        settings.llm_model = model

    registry = IndexRegistry(settings)
    manifest = registry.find_repo(repo)

    if manifest is None:
        console.print(f"[yellow]Repository '{repo}' is not indexed yet.[/yellow]")
        try:
            repo_url = resolve_repo_url(repo)
            console.print(f"Run: [bold]code-lens-agent index {repo_url}[/bold]")
        except ValueError:
            console.print("Run: [bold]code-lens-agent index <github-url>[/bold]")
        raise typer.Exit(1)

    console.print(
        f"[dim]Loaded index: {manifest.total_chunks} chunks, "
        f"{manifest.total_symbols} symbols[/dim]"
    )

    # Load knowledge base (possibly with refresh)
    kb = await ensure_indexed(manifest.repo_url, settings, force_refresh=refresh)

    # Resolve scope
    resolved_scope = None
    if scope:
        resolved_scope = _resolve_scope(scope, kb)
        if resolved_scope:
            console.print(f"[dim]Scoped to: {resolved_scope}[/dim]")
        else:
            console.print(
                f"[yellow]Warning: scope '{scope}' didn't match any service. "
                f"Searching entire repo.[/yellow]"
            )

    # Run agent
    console.print(f"\n[bold]Q:[/bold] {question}\n")

    agent = AgentOrchestrator(settings, kb, scope=resolved_scope)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Thinking...", total=None)
        result = await agent.run(question, kb.repo_summary)
        progress.update(task, completed=True)

    console.print(Markdown(result.answer))

    if verbose:
        console.print(
            f"\n[dim]Iterations: {result.iterations} | "
            f"Tools: {len(result.tool_calls)} | "
            f"Tokens: {result.tokens_used}[/dim]"
        )
        if result.tool_calls:
            console.print("\n[dim]Tool calls:[/dim]")
            for tc in result.tool_calls:
                console.print(f"  [dim]{tc['iteration']}. {tc['tool']}({str(tc['args'])[:80]})[/dim]")


@app.command()
def chat(
    repo: str = typer.Argument(help="Repo name or URL"),
    scope: Optional[str] = typer.Option(None, "--scope", "-s", help="Scope to a service"),
) -> None:
    """Interactive chat — ask multiple questions about a repo."""
    asyncio.run(_chat(repo, scope))


async def _chat(repo: str, scope: Optional[str]) -> None:
    from code_lens_agent.agent.orchestrator import AgentOrchestrator
    from code_lens_agent.config import Settings
    from code_lens_agent.storage.index_registry import IndexRegistry

    settings = Settings()
    registry = IndexRegistry(settings)

    manifest = registry.find_repo(repo)
    if not manifest:
        console.print(f"[yellow]'{repo}' is not indexed. Run: code-lens-agent index <url>[/yellow]")
        raise typer.Exit(1)

    kb = await ensure_indexed(manifest.repo_url, settings)
    resolved_scope = _resolve_scope(scope, kb) if scope else None

    console.print(f"[bold]Chat mode[/bold] — {manifest.repo_slug}")
    console.print(
        f"[dim]{manifest.total_chunks} chunks | "
        f"{manifest.total_symbols} symbols | "
        f"Scope: {resolved_scope or 'entire repo'}[/dim]"
    )

    services = kb.services.get("services", [])
    if services and len(services) > 1:
        console.print(f"\n[dim]Available services (use --scope to focus):[/dim]")
        for svc in services:
            console.print(f"  [dim]• {svc['name']} ({svc['root_path']})[/dim]")

    console.print(f"\nType your questions. Ctrl+C or 'exit' to quit.\n")

    conversation_history: list[dict] = []
    agent = AgentOrchestrator(settings, kb, scope=resolved_scope)

    while True:
        try:
            question = console.input("[bold green]> [/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not question:
            continue

        if question.lower() in ("exit", "quit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        # In-chat scope switching
        if question.startswith("/scope "):
            new_scope_raw = question[7:].strip()
            if new_scope_raw.lower() == "all":
                resolved_scope = None
            else:
                resolved_scope = _resolve_scope(new_scope_raw, kb) or new_scope_raw
            agent = AgentOrchestrator(settings, kb, scope=resolved_scope)
            console.print(f"[dim]Scope changed to: {resolved_scope or 'entire repo'}[/dim]\n")
            continue

        if question == "/services":
            for svc in services:
                console.print(f"  • {svc['name']} ({svc['root_path']})")
            console.print()
            continue

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("Thinking...", total=None)
            result = await agent.run(
                question, kb.repo_summary, conversation_history=conversation_history
            )
            progress.update(task, completed=True)

        console.print()
        console.print(Markdown(result.answer))
        console.print()

        # Maintain rolling conversation history (keep last 10 turns)
        conversation_history.append({"role": "user", "content": question})
        conversation_history.append({"role": "assistant", "content": result.answer})
        if len(conversation_history) > 20:
            conversation_history = conversation_history[-20:]


@app.command()
def repos() -> None:
    """List all indexed repositories."""
    from code_lens_agent.config import Settings
    from code_lens_agent.storage.index_registry import IndexRegistry

    settings = Settings()
    registry = IndexRegistry(settings)
    indexed = registry.list_indexed_repos()

    if not indexed:
        console.print("[dim]No repositories indexed yet.[/dim]")
        console.print("Run: [bold]code-lens-agent index https://github.com/owner/repo[/bold]")
        return

    table = Table(title="Indexed repositories")
    table.add_column("Repo", style="bold")
    table.add_column("Chunks", justify="right")
    table.add_column("Symbols", justify="right")
    table.add_column("Indexed at")
    table.add_column("Status")

    for m in sorted(indexed, key=lambda x: x.indexed_at, reverse=True):
        short_name = m.repo_slug.replace("github.com_", "").replace("_", "/", 1)
        status_str = (
            "[green]ready[/green]" if m.status == "ready" else f"[red]{m.status}[/red]"
        )
        table.add_row(
            short_name,
            str(m.total_chunks),
            str(m.total_symbols),
            m.indexed_at.strftime("%Y-%m-%d %H:%M"),
            status_str,
        )

    console.print(table)


@app.command()
def reindex(
    repo: str = typer.Argument(help="Repo to force re-index"),
    branch: str = typer.Option("main", "-b", "--branch", help="Branch to index"),
) -> None:
    """Force a full re-index of a repository (deletes the existing index first)."""
    asyncio.run(_reindex(repo, branch))


async def _reindex(repo: str, branch: str) -> None:
    from code_lens_agent.config import Settings
    from code_lens_agent.storage.index_registry import IndexRegistry

    settings = Settings(default_branch=branch)
    registry = IndexRegistry(settings)
    manifest = registry.find_repo(repo)
    if manifest:
        console.print(f"[yellow]Deleting existing index for {manifest.repo_slug}...[/yellow]")
        registry.delete_index(manifest.repo_url)
        await _index(manifest.repo_url, branch)
    else:
        try:
            repo_url = resolve_repo_url(repo)
            await _index(repo_url, branch)
        except ValueError as exc:
            console.print(f"[red]Error: {exc}[/red]")
            raise typer.Exit(1)


@app.command()
def clear(
    repo: str = typer.Argument(help="Repo to remove from index"),
) -> None:
    """Remove a repository's index from disk."""
    from code_lens_agent.config import Settings
    from code_lens_agent.storage.index_registry import IndexRegistry

    settings = Settings()
    registry = IndexRegistry(settings)
    manifest = registry.find_repo(repo)
    if manifest:
        registry.delete_index(manifest.repo_url)
        console.print(f"[green]Cleared index for {manifest.repo_slug}[/green]")
    else:
        console.print(f"[yellow]No index found for '{repo}'[/yellow]")


@app.command()
def services(
    repo: str = typer.Argument(help="Repo to show services for"),
) -> None:
    """Show detected services/modules in an indexed repository."""
    from code_lens_agent.config import Settings
    from code_lens_agent.storage.index_registry import IndexRegistry
    from code_lens_agent.storage.knowledge_base import KnowledgeBase

    settings = Settings()
    registry = IndexRegistry(settings)
    manifest = registry.find_repo(repo)

    if not manifest:
        console.print(f"[yellow]'{repo}' is not indexed.[/yellow]")
        raise typer.Exit(1)

    kb = KnowledgeBase(registry.index_dir(manifest.repo_url))
    svcs = kb.services.get("services", [])

    if not svcs:
        console.print("[dim]No distinct services detected.[/dim]")
        return

    table = Table(title=f"Services in {manifest.repo_slug}")
    table.add_column("Service", style="bold")
    table.add_column("Path")
    table.add_column("Files", justify="right")
    table.add_column("Chunks", justify="right")

    for svc in svcs:
        table.add_row(
            svc.get("name", "?"),
            svc.get("root_path", "?"),
            str(svc.get("file_count", "?")),
            str(svc.get("chunk_count", "?")),
        )

    console.print(table)


if __name__ == "__main__":
    app()

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import networkx as nx

from code_lens_agent.config import Settings
from code_lens_agent.indexer.language_detector import LanguageInfo
from code_lens_agent.models.schemas import CodeChunk, RepoSummary
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

# Config file names that identify the tech stack
PACKAGE_CONFIG_FILES = [
    "package.json",
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "Gemfile",
    "composer.json",
    "Pipfile",
    "mix.exs",
]


class RepoSummarizer:
    """Generates a structured summary of a repository using the LLM."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def summarize(
        self,
        repo_path: Path,
        lang_info: LanguageInfo,
        graph: nx.DiGraph,
        chunks: list[CodeChunk],
    ) -> RepoSummary:
        """Generate a RepoSummary for the repository.

        Collects structural data and calls the LLM to generate descriptions.
        """
        repo_name = repo_path.name

        # Collect structural information
        dir_tree = _build_dir_tree(repo_path, max_depth=2)
        readme_content = _read_readme(repo_path)
        package_info = _read_package_configs(repo_path)
        top_symbols = _get_top_symbols(graph, top_n=20)

        # Group files by top-level directory
        file_groups = _group_files_by_dir(chunks)

        # Detect entry points
        entry_points = _detect_entry_points(repo_path, chunks)

        # Generate tech stack list
        tech_stack = _build_tech_stack(lang_info, package_info)

        # Attempt LLM summarization
        architecture_summary = ""
        directory_summaries: dict[str, str] = {}

        try:
            llm_result = await self._call_llm_for_summary(
                repo_name=repo_name,
                dir_tree=dir_tree,
                readme_content=readme_content,
                package_info=package_info,
                top_symbols=top_symbols,
                lang_info=lang_info,
                file_groups=file_groups,
            )
            architecture_summary = llm_result.get("architecture_summary", "")
            directory_summaries = llm_result.get("directory_summaries", {})
        except Exception as exc:
            logger.warning("repo_summarizer.llm_failed", error=str(exc))
            # Provide a basic summary from structural data
            architecture_summary = _build_basic_summary(repo_name, lang_info, package_info)

        return RepoSummary(
            name=repo_name,
            url="",  # Filled by caller
            primary_language=lang_info.primary,
            languages=lang_info.percentages,
            framework=lang_info.framework,
            tech_stack=tech_stack,
            architecture_summary=architecture_summary,
            directory_summaries=directory_summaries,
            entry_points=entry_points,
            total_files=len(set(c.file_path for c in chunks)),
            total_chunks=len(chunks),
            total_symbols=graph.number_of_nodes(),
        )

    async def _call_llm_for_summary(
        self,
        repo_name: str,
        dir_tree: str,
        readme_content: str,
        package_info: str,
        top_symbols: list[str],
        lang_info: LanguageInfo,
        file_groups: dict[str, list[str]],
    ) -> dict[str, Any]:
        """Call the LLM to generate architecture summary and directory descriptions."""
        # Build prompt
        dirs_list = "\n".join(
            f"- {d}: {', '.join(files[:5])}{'...' if len(files) > 5 else ''}"
            for d, files in list(file_groups.items())[:20]
        )

        prompt = f"""Analyze this repository and provide a concise summary.

Repository: {repo_name}
Primary Language: {lang_info.primary}
Framework: {lang_info.framework or "unknown"}

Directory Structure:
{dir_tree[:2000]}

README (first 1500 chars):
{readme_content[:1500]}

Package Config:
{package_info[:1000]}

Top Symbols (most connected):
{chr(10).join(top_symbols[:20])}

File Groups by Directory:
{dirs_list}

Respond with ONLY a JSON object in this exact format:
{{
  "architecture_summary": "2-3 sentence description of what this repo does and its architecture",
  "directory_summaries": {{
    "dir_name": "one sentence description of what this directory contains"
  }}
}}"""

        if self.settings.llm_provider == "anthropic":
            return await self._call_anthropic(prompt)
        elif self.settings.llm_provider == "openai":
            return await self._call_openai(prompt)
        elif self.settings.llm_provider == "google":
            return await self._call_google(prompt)
        else:
            raise RuntimeError(f"Unsupported LLM provider: {self.settings.llm_provider}")

    async def _call_anthropic(self, prompt: str) -> dict[str, Any]:
        """Call Anthropic Claude for the summary."""
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=self.settings.anthropic_api_key)
        response = await client.messages.create(
            model=self.settings.planning_model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text.strip()
        # Extract JSON from the response
        return _parse_json_response(text)

    async def _call_openai(self, prompt: str) -> dict[str, Any]:
        """Call OpenAI for the summary."""
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.choices[0].message.content.strip()
        return _parse_json_response(text)

    async def _call_google(self, prompt: str) -> dict[str, Any]:
        """Call Google Gemini for the summary."""
        import asyncio
        from google import genai
        from google.genai import types as gtypes

        client = genai.Client(api_key=self.settings.google_api_key)

        def _sync_call():
            response = client.models.generate_content(
                model=self.settings.llm_model,
                contents=prompt,
                config=gtypes.GenerateContentConfig(max_output_tokens=1024, temperature=0.0),
            )
            return response.text or ""

        text = await asyncio.get_event_loop().run_in_executor(None, _sync_call)
        return _parse_json_response(text.strip())


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _build_dir_tree(repo_path: Path, max_depth: int = 2) -> str:
    """Build a textual directory tree (2 levels deep)."""
    lines: list[str] = []

    def walk(path: Path, depth: int, prefix: str) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name))
        except PermissionError:
            return

        for entry in entries:
            if entry.name.startswith(".") or entry.name in (
                "node_modules",
                "__pycache__",
                "vendor",
                ".git",
                "dist",
                "build",
            ):
                continue
            if entry.is_dir():
                lines.append(f"{prefix}{entry.name}/")
                walk(entry, depth + 1, prefix + "  ")
            else:
                lines.append(f"{prefix}{entry.name}")

    walk(repo_path, 0, "")
    return "\n".join(lines)


def _read_readme(repo_path: Path) -> str:
    """Read the README file content."""
    for name in ("README.md", "README.rst", "README.txt", "README", "readme.md"):
        readme = repo_path / name
        if readme.exists():
            try:
                return readme.read_text(errors="replace")[:3000]
            except Exception:
                pass
    return ""


def _read_package_configs(repo_path: Path) -> str:
    """Read relevant package config files."""
    parts: list[str] = []
    for config_name in PACKAGE_CONFIG_FILES:
        config_path = repo_path / config_name
        if config_path.exists():
            try:
                content = config_path.read_text(errors="replace")[:2000]
                parts.append(f"=== {config_name} ===\n{content}")
            except Exception:
                pass
    return "\n\n".join(parts[:3])  # Limit to 3 config files


def _get_top_symbols(graph: nx.DiGraph, top_n: int = 20) -> list[str]:
    """Get the most-connected symbols by degree centrality."""
    if graph.number_of_nodes() == 0:
        return []
    try:
        centrality = nx.degree_centrality(graph)
        top = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [f"{node_id} (centrality: {score:.3f})" for node_id, score in top]
    except Exception:
        return []


def _group_files_by_dir(chunks: list[CodeChunk]) -> dict[str, list[str]]:
    """Group file paths by their top-level directory."""
    groups: dict[str, list[str]] = {}
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.file_path in seen:
            continue
        seen.add(chunk.file_path)
        parts = chunk.file_path.split("/")
        top_dir = parts[0] if len(parts) > 1 else "."
        groups.setdefault(top_dir, []).append(chunk.file_path)
    return dict(sorted(groups.items()))


def _detect_entry_points(repo_path: Path, chunks: list[CodeChunk]) -> list[str]:
    """Detect likely entry point files."""
    entry_points: list[str] = []
    entry_patterns = [
        "main.py",
        "app.py",
        "server.py",
        "index.py",
        "manage.py",
        "wsgi.py",
        "asgi.py",
        "main.go",
        "main.ts",
        "main.js",
        "index.ts",
        "index.js",
        "app.ts",
        "app.js",
        "server.ts",
        "server.js",
        "main.rs",
        "lib.rs",
    ]

    chunk_files = {c.file_path for c in chunks}
    for pattern in entry_patterns:
        for f in chunk_files:
            if f.endswith(pattern) or f == pattern:
                entry_points.append(f)

    return entry_points[:10]


def _build_tech_stack(lang_info: LanguageInfo, package_info: str) -> list[str]:
    """Build a list of technologies used."""
    stack: list[str] = []

    # Add primary languages (> 5% of codebase)
    for lang, pct in sorted(lang_info.percentages.items(), key=lambda x: x[1], reverse=True):
        if pct > 0.05:
            stack.append(lang)

    if lang_info.framework:
        stack.insert(0, lang_info.framework)

    # Check for common tools in package config
    tool_patterns = [
        ("docker", "Docker"),
        ("kubernetes", "Kubernetes"),
        ("terraform", "Terraform"),
        ("postgres", "PostgreSQL"),
        ("redis", "Redis"),
        ("elasticsearch", "Elasticsearch"),
        ("rabbitmq", "RabbitMQ"),
        ("kafka", "Kafka"),
        ("celery", "Celery"),
        ("pytest", "pytest"),
        ("jest", "Jest"),
        ("webpack", "Webpack"),
        ("vite", "Vite"),
    ]
    package_lower = package_info.lower()
    for pattern, name in tool_patterns:
        if pattern in package_lower and name not in stack:
            stack.append(name)

    return stack[:15]


def _build_basic_summary(
    repo_name: str, lang_info: LanguageInfo, package_info: str
) -> str:
    """Build a basic summary without LLM when the LLM call fails."""
    primary = lang_info.primary
    framework = f" using {lang_info.framework}" if lang_info.framework else ""
    return (
        f"{repo_name} is a {primary} project{framework}. "
        f"The codebase contains {len(lang_info.percentages)} language(s). "
        f"See the directory structure for details on organization."
    )


def _parse_json_response(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from LLM response text."""
    # Find JSON block (may be wrapped in ```json ... ```)
    import re

    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if json_match:
        text = json_match.group(1)
    else:
        # Find raw JSON object
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            text = json_match.group(0)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "architecture_summary": text[:500] if text else "",
            "directory_summaries": {},
        }

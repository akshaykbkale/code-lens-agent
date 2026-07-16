"""Hierarchical summary builder: generates directory and file-level summaries (Technique 3)."""
from __future__ import annotations

import os
from collections import defaultdict

from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import CodeChunk, SummaryLevel, SummaryNode
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class HierarchyBuilder:
    """Build a two-level summary tree: directories → files."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._provider = None

    def _get_provider(self):
        if self._provider is None:
            saved = self.settings.llm_model
            self.settings.llm_model = (
                self.settings.context_enrichment_model or self.settings.llm_model
            )
            provider = self.settings.llm_provider
            try:
                if provider == "google":
                    from code_lens_agent.llm.google_provider import GoogleProvider
                    self._provider = GoogleProvider(self.settings)
                elif provider == "openai":
                    from code_lens_agent.llm.openai_provider import OpenAIProvider
                    self._provider = OpenAIProvider(self.settings)
                else:
                    from code_lens_agent.llm.anthropic_provider import AnthropicProvider
                    self._provider = AnthropicProvider(self.settings)
            finally:
                self.settings.llm_model = saved
        return self._provider

    async def build(
        self,
        chunks: list[CodeChunk],
        file_contents: dict[str, str],
    ) -> list[SummaryNode]:
        """Generate file-level and directory-level SummaryNodes."""
        nodes: list[SummaryNode] = []

        # Group chunks by file
        files_to_chunks: dict[str, list[CodeChunk]] = defaultdict(list)
        for chunk in chunks:
            files_to_chunks[chunk.file_path].append(chunk)

        logger.info("hierarchy_builder.file_summaries_start", files=len(files_to_chunks))

        # File-level summaries
        file_nodes: dict[str, SummaryNode] = {}
        for file_path, file_chunks in files_to_chunks.items():
            summary = await self._summarize_file(file_path, file_chunks, file_contents)
            node = SummaryNode(
                id=f"file:{file_path}",
                level=SummaryLevel.FILE,
                path=file_path,
                name=os.path.basename(file_path),
                summary=summary,
                chunk_ids=[c.id for c in file_chunks],
                token_count=len(summary.split()),
            )
            file_nodes[file_path] = node
            nodes.append(node)

        logger.info("hierarchy_builder.file_summaries_done", count=len(file_nodes))

        # Directory-level summaries
        dirs: dict[str, list[str]] = defaultdict(list)
        for file_path in files_to_chunks:
            dir_path = os.path.dirname(file_path) or "."
            dirs[dir_path].append(file_path)

        for dir_path, files in dirs.items():
            if len(files) < 2:
                continue  # Skip single-file directories — not worth summarising
            file_summaries = [file_nodes[f].summary for f in files if f in file_nodes]
            summary = await self._summarize_directory(dir_path, files, file_summaries)
            node = SummaryNode(
                id=f"dir:{dir_path}",
                level=SummaryLevel.DIRECTORY,
                path=dir_path,
                name=os.path.basename(dir_path) or dir_path,
                summary=summary,
                child_ids=[f"file:{f}" for f in files],
                token_count=len(summary.split()),
            )
            nodes.append(node)

        logger.info("hierarchy_builder.done", total_nodes=len(nodes))
        return nodes

    async def _summarize_file(
        self,
        file_path: str,
        chunks: list[CodeChunk],
        file_contents: dict[str, str],
    ) -> str:
        symbols = [c.name for c in chunks if c.name][:15]
        content_preview = file_contents.get(file_path, "")[:2000]
        prompt = (
            f"File: {file_path}\n"
            f"Symbols: {', '.join(symbols)}\n\n"
            f"Content preview:\n{content_preview}\n\n"
            "In 2-3 sentences describe: what this file does, its role in the codebase, "
            "and what key business logic or functionality it provides. Be specific."
        )
        try:
            provider = self._get_provider()
            result = await provider.complete(
                system="You write concise, accurate code file summaries.",
                messages=[{"role": "user", "content": prompt}],
                tools=None,
                max_tokens=150,
                temperature=0.0,
            )
            text = self._extract_text(result)
            if text:
                return text
        except Exception as exc:
            logger.warning("hierarchy_builder.file_failed", path=file_path, error=str(exc)[:80])
        return f"{os.path.basename(file_path)}: contains {', '.join(symbols[:5])}."

    async def _summarize_directory(
        self,
        dir_path: str,
        files: list[str],
        file_summaries: list[str],
    ) -> str:
        summaries_text = "\n".join(
            f"- {os.path.basename(f)}: {s}"
            for f, s in zip(files, file_summaries)
        )[:3000]
        prompt = (
            f"Directory: {dir_path}\n"
            f"Contains {len(files)} files:\n{summaries_text}\n\n"
            "In 2-3 sentences describe the overall responsibility of this module/directory "
            "and how it fits into the codebase."
        )
        try:
            provider = self._get_provider()
            result = await provider.complete(
                system="You write concise code module summaries.",
                messages=[{"role": "user", "content": prompt}],
                tools=None,
                max_tokens=150,
                temperature=0.0,
            )
            text = self._extract_text(result)
            if text:
                return text
        except Exception as exc:
            logger.warning("hierarchy_builder.dir_failed", path=dir_path, error=str(exc)[:80])
        return f"{dir_path}: module containing {len(files)} files."

    def _extract_text(self, result) -> str:
        for block in result.content:
            t = getattr(block, "text", None) or (
                block.get("text") if isinstance(block, dict) else None
            )
            if t:
                return t.strip()
        return ""

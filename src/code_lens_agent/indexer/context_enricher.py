"""Contextual retrieval: enrich chunks with LLM-generated context blurbs."""
from __future__ import annotations
import asyncio
import re
from typing import Optional

import networkx as nx

from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import CodeChunk
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


def _count_tokens(text: str) -> int:
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    if _count_tokens(text) <= max_tokens:
        return text
    lines = text.splitlines()
    mid = len(lines) // 2
    return "\n".join(lines[:mid] + ["... (truncated) ..."] + lines[-max(1, mid // 2):])


class ContextEnricher:
    """Add LLM-generated context blurbs to each chunk before embedding."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.batch_size = settings.context_enrichment_batch_size
        self._provider = self._build_provider()

    def _build_provider(self):
        provider = self.settings.llm_provider
        saved_model = self.settings.llm_model
        self.settings.llm_model = self.settings.context_enrichment_model or self.settings.llm_model
        try:
            if provider == "google":
                from code_lens_agent.llm.google_provider import GoogleProvider
                return GoogleProvider(self.settings)
            elif provider == "openai":
                from code_lens_agent.llm.openai_provider import OpenAIProvider
                return OpenAIProvider(self.settings)
            else:
                from code_lens_agent.llm.anthropic_provider import AnthropicProvider
                return AnthropicProvider(self.settings)
        finally:
            self.settings.llm_model = saved_model

    async def enrich_chunks(
        self,
        chunks: list[CodeChunk],
        file_contents: dict[str, str],
        graph: Optional[nx.DiGraph] = None,
    ) -> list[CodeChunk]:
        """Add context_blurb and summary_text to child chunks (functions/methods)."""
        children = [c for c in chunks if c.level != "file"]
        logger.info("context_enricher.start", total=len(children))

        for batch_start in range(0, len(children), self.batch_size):
            batch = children[batch_start:batch_start + self.batch_size]
            tasks = [
                self._enrich_single(chunk, file_contents, graph)
                for chunk in batch
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.warning("context_enricher.chunk_failed",
                                   chunk=batch[i].id, error=str(result)[:80])

            logger.info("context_enricher.progress",
                        done=min(batch_start + self.batch_size, len(children)),
                        total=len(children))

        return chunks

    async def _enrich_single(
        self,
        chunk: CodeChunk,
        file_contents: dict[str, str],
        graph: Optional[nx.DiGraph],
    ) -> None:
        full_file = file_contents.get(chunk.file_path, "")
        truncated_file = _truncate_to_tokens(full_file, 4000)
        graph_ctx = self._get_graph_context(chunk, graph) if graph else ""

        prompt = (
            f"<document>\n{truncated_file}\n</document>\n\n"
            f"Here is a chunk from that file (lines {chunk.start_line}-{chunk.end_line}):\n"
            f"<chunk>\n{chunk.content}\n</chunk>\n"
            + (f"\n{graph_ctx}\n" if graph_ctx else "")
            + "\nProvide:\n"
            "CONTEXT: 2-3 sentences explaining what this chunk does, its role in the codebase, "
            "what calls it and what it calls, and any key business rules.\n"
            "SUMMARY: 1-2 sentences plain English description for matching conceptual queries.\n\n"
            "Format exactly:\nCONTEXT: <sentences>\nSUMMARY: <sentences>"
        )

        result = await self._provider.complete(
            system="You are a senior engineer writing concise code documentation.",
            messages=[{"role": "user", "content": prompt}],
            tools=None,
            max_tokens=250,
            temperature=0.0,
        )

        text = ""
        for block in result.content:
            t = getattr(block, "text", None) or (
                block.get("text") if isinstance(block, dict) else None
            )
            if t:
                text = t
                break

        chunk.context_blurb = self._extract(text, "CONTEXT")
        chunk.summary_text = self._extract(text, "SUMMARY")
        if not chunk.signature_text and chunk.name:
            parts = [*(chunk.decorators or []), chunk.name or "",
                     chunk.signature or "", chunk.docstring or ""]
            chunk.signature_text = "\n".join(p for p in parts if p)

    def _get_graph_context(self, chunk: CodeChunk, graph: nx.DiGraph) -> str:
        if not chunk.name or not graph:
            return ""
        symbol_id = f"{chunk.file_path}:{chunk.name}"
        if not graph.has_node(symbol_id):
            return ""
        callers = [graph.nodes[s].get("name", s.split(":")[-1])
                   for s, _ in graph.in_edges(symbol_id)][:4]
        callees = [graph.nodes[t].get("name", t.split(":")[-1])
                   for _, t in graph.out_edges(symbol_id)][:4]
        parts = []
        if callers:
            parts.append(f"Called by: {', '.join(callers)}")
        if callees:
            parts.append(f"Calls: {', '.join(callees)}")
        return "\n".join(parts)

    def _extract(self, text: str, section: str) -> str:
        m = re.search(rf"{section}:\s*(.*?)(?=\n[A-Z]+:|$)", text, re.DOTALL)
        return m.group(1).strip() if m else ""

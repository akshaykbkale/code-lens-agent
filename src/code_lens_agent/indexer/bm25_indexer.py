from __future__ import annotations

import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from code_lens_agent.models.schemas import CodeChunk
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class BM25Index:
    """BM25 keyword search index over code chunks.

    Uses code-aware tokenization to handle camelCase and snake_case identifiers.
    """

    def __init__(self) -> None:
        self.bm25: BM25Okapi | None = None
        self.chunk_ids: list[str] = []
        self.corpus: list[list[str]] = []

    def build(self, chunks: list[CodeChunk]) -> None:
        """Build the BM25 index from a list of CodeChunks."""
        self.chunk_ids = [c.id for c in chunks]
        self.corpus = [self._tokenize(c) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus)
        logger.info("bm25.built", chunks=len(chunks))

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """Search the BM25 index for the most relevant chunks.

        Returns:
            List of (chunk_id, score) pairs, sorted by descending score.
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index has not been built. Call build() first.")

        tokens = self._tokenize_query(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        top_indices = scores.argsort()[-top_k:][::-1]
        return [(self.chunk_ids[i], float(scores[i])) for i in top_indices if scores[i] > 0]

    def _tokenize(self, chunk: CodeChunk) -> list[str]:
        """Code-aware tokenization combining file path, name, docstring, and content."""
        # Combine all text fields
        text_parts = [chunk.file_path]
        if chunk.name:
            text_parts.append(chunk.name)
        if chunk.parent_name:
            text_parts.append(chunk.parent_name)
        if chunk.docstring:
            text_parts.append(chunk.docstring)
        if chunk.signature:
            text_parts.append(chunk.signature)
        text_parts.append(chunk.content)

        text = " ".join(text_parts)
        return self._split_tokens(text)

    def _tokenize_query(self, query: str) -> list[str]:
        """Tokenize a query string."""
        return [w.lower() for w in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", query)]

    def _split_tokens(self, text: str) -> list[str]:
        """Split text into tokens with camelCase and snake_case expansion."""
        tokens: list[str] = []
        for word in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text):
            lower = word.lower()
            tokens.append(lower)

            # Split camelCase: getUserProfile → [get, user, profile]
            camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)", word)
            for part in camel_parts:
                if len(part) > 1:
                    tokens.append(part.lower())

            # Split snake_case: get_user_profile → [get, user, profile]
            if "_" in word:
                for part in word.split("_"):
                    if len(part) > 1:
                        tokens.append(part.lower())

        return tokens

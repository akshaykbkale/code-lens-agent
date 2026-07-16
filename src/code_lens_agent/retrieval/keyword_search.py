"""BM25 keyword search wrapper."""

from __future__ import annotations

from typing import Optional

from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class KeywordSearch:
    """Wraps the BM25Index from the indexer for retrieval-time use."""

    def __init__(self, bm25, chunk_map=None) -> None:
        """
        Args:
            bm25: A BM25Index instance (from code_lens_agent.indexer.bm25_indexer).
            chunk_map: Optional dict[chunk_id, CodeChunk] used for scope filtering.
        """
        self.bm25 = bm25
        self.chunk_map = chunk_map or {}

    def search(
        self,
        query: str,
        top_k: int = 20,
        scope: Optional[str] = None,
    ) -> list[tuple[str, float]]:
        """Return a ranked list of (chunk_id, bm25_score) tuples.

        Args:
            query: Search query string.
            top_k: Maximum number of results.
            scope: Optional directory prefix to restrict results.

        Returns:
            List of (chunk_id, score) sorted by descending BM25 score.
        """
        if self.bm25 is None:
            logger.warning("keyword_search.no_bm25_index")
            return []

        try:
            # Fetch more results if scope filtering will reduce the count
            fetch_k = top_k * 3 if scope else top_k
            raw_results = self.bm25.search(query, top_k=fetch_k)

            if not scope:
                return raw_results[:top_k]

            # Filter by scope: chunk_id starts with scope or chunk file_path contains scope
            filtered: list[tuple[str, float]] = []
            for chunk_id, score in raw_results:
                # Try chunk_map first for accurate file_path check
                chunk = self.chunk_map.get(chunk_id)
                if chunk:
                    if chunk.file_path.startswith(scope) or scope in chunk.file_path:
                        filtered.append((chunk_id, score))
                else:
                    # Fall back to checking the chunk_id string itself
                    if scope in chunk_id:
                        filtered.append((chunk_id, score))
                if len(filtered) >= top_k:
                    break

            return filtered

        except Exception as exc:
            logger.warning("keyword_search.search_failed", error=str(exc))
            return []

"""Semantic (vector) search using ChromaDB."""

from __future__ import annotations

from typing import Optional

from code_lens_agent.models.schemas import CodeChunk
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class SemanticSearch:
    """Semantic similarity search against the ChromaDB vector store."""

    def __init__(self, collection, chunk_map: dict[str, CodeChunk]) -> None:
        self.collection = collection
        self.chunk_map = chunk_map

    async def search(
        self,
        query: str,
        top_k: int = 20,
        scope: Optional[str] = None,
    ) -> list[tuple[str, float]]:
        """Return a ranked list of (chunk_id, similarity_score) tuples.

        Args:
            query: Natural language query string.
            top_k: Maximum number of results to return.
            scope: Optional directory prefix to restrict results.

        Returns:
            List of (chunk_id, score) sorted by descending similarity.
        """
        if self.collection is None:
            logger.warning("semantic_search.no_collection")
            return []

        try:
            collection_count = self.collection.count()
            if collection_count == 0:
                return []

            n_results = min(top_k, collection_count)

            where_filter = None
            if scope:
                where_filter = {"file_path": {"$contains": scope}}

            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_filter,
                include=["distances"],
            )

            chunk_ids: list[str] = results["ids"][0] if results["ids"] else []
            distances: list[float] = results["distances"][0] if results["distances"] else []

            # ChromaDB returns cosine distances in [0, 2]; convert to similarity in [-1, 1]
            # For cosine space configured as "cosine", distance = 1 - similarity
            return [
                (cid, 1.0 - dist)
                for cid, dist in zip(chunk_ids, distances)
            ]

        except Exception as exc:
            logger.warning("semantic_search.query_failed", error=str(exc))
            return []

    async def search_by_embedding(
        self,
        embedding: list[float],
        top_k: int = 20,
        scope: Optional[str] = None,
    ) -> list[tuple[str, float]]:
        """Search using a pre-computed embedding vector (e.g., from HyDE).

        Args:
            embedding: Query embedding vector.
            top_k: Maximum number of results to return.
            scope: Optional directory prefix to restrict results.

        Returns:
            List of (chunk_id, score) sorted by descending similarity.
        """
        if self.collection is None:
            logger.warning("semantic_search.no_collection")
            return []

        try:
            collection_count = self.collection.count()
            if collection_count == 0:
                return []

            n_results = min(top_k, collection_count)

            where_filter = None
            if scope:
                where_filter = {"file_path": {"$contains": scope}}

            results = self.collection.query(
                query_embeddings=[embedding],
                n_results=n_results,
                where=where_filter,
                include=["distances"],
            )

            chunk_ids: list[str] = results["ids"][0] if results["ids"] else []
            distances: list[float] = results["distances"][0] if results["distances"] else []

            return [
                (cid, 1.0 - dist)
                for cid, dist in zip(chunk_ids, distances)
            ]

        except Exception as exc:
            logger.warning("semantic_search.embedding_query_failed", error=str(exc))
            return []

"""Cross-encoder rerankers for improving retrieval precision."""

from __future__ import annotations

from typing import Optional

from code_lens_agent.models.schemas import CodeChunk
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class CohereReranker:
    """Reranker using the Cohere rerank-v3.5 model."""

    def __init__(self, settings) -> None:
        import cohere  # type: ignore

        self.client = cohere.AsyncClient(api_key=settings.cohere_api_key)

    async def rerank(
        self,
        query: str,
        chunk_ids: list[str],
        chunk_map: dict[str, CodeChunk],
        top_k: int = 15,
    ) -> list[tuple[str, float]]:
        """Rerank chunks using Cohere's cross-encoder model.

        Args:
            query: The search query.
            chunk_ids: Candidate chunk IDs to rerank.
            chunk_map: Mapping from chunk_id to CodeChunk.
            top_k: Maximum number of results to return.

        Returns:
            List of (chunk_id, relevance_score) sorted by descending score.
        """
        valid_ids = [cid for cid in chunk_ids if cid in chunk_map]
        if not valid_ids:
            return []

        try:
            documents = [chunk_map[cid].content[:2000] for cid in valid_ids]
            response = await self.client.rerank(
                query=query,
                documents=documents,
                model="rerank-v3.5",
                top_n=min(top_k, len(valid_ids)),
            )
            return [
                (valid_ids[r.index], r.relevance_score)
                for r in response.results
            ]
        except Exception as exc:
            logger.warning("cohere_reranker.failed", error=str(exc))
            return [(cid, 1.0) for cid in valid_ids[:top_k]]


class FlashRankReranker:
    """Local reranker using the FlashRank ms-marco model (no API key needed)."""

    def __init__(self) -> None:
        from flashrank import Ranker  # type: ignore

        self.ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")

    async def rerank(
        self,
        query: str,
        chunk_ids: list[str],
        chunk_map: dict[str, CodeChunk],
        top_k: int = 15,
    ) -> list[tuple[str, float]]:
        """Rerank chunks using a local FlashRank model.

        Args:
            query: The search query.
            chunk_ids: Candidate chunk IDs to rerank.
            chunk_map: Mapping from chunk_id to CodeChunk.
            top_k: Maximum number of results to return.

        Returns:
            List of (chunk_id, relevance_score) sorted by descending score.
        """
        valid_ids = [cid for cid in chunk_ids if cid in chunk_map]
        if not valid_ids:
            return []

        try:
            passages = [
                {"id": cid, "text": chunk_map[cid].content[:2000]}
                for cid in valid_ids
            ]
            reranked = self.ranker.rerank(query, passages)
            return [(r["id"], float(r["score"])) for r in reranked[:top_k]]
        except Exception as exc:
            logger.warning("flashrank_reranker.failed", error=str(exc))
            return [(cid, 1.0) for cid in valid_ids[:top_k]]


class NoReranker:
    """Pass-through reranker that preserves the original ordering."""

    async def rerank(
        self,
        query: str,
        chunk_ids: list[str],
        chunk_map: dict[str, CodeChunk],
        top_k: int = 15,
    ) -> list[tuple[str, float]]:
        """Return chunks in their original order with uniform scores."""
        return [(cid, 1.0) for cid in chunk_ids[:top_k] if cid in chunk_map]


def create_reranker(settings):
    """Factory function: select the appropriate reranker based on settings.

    Priority:
        1. Cohere (if provider == "cohere" and API key is set)
        2. FlashRank (if provider == "flashrank")
        3. NoReranker (fallback)
    """
    if settings.reranker_provider == "cohere" and settings.cohere_api_key:
        try:
            return CohereReranker(settings)
        except Exception as exc:
            logger.warning("reranker.cohere_init_failed", error=str(exc))

    if settings.reranker_provider == "flashrank":
        try:
            return FlashRankReranker()
        except Exception as exc:
            logger.warning("reranker.flashrank_init_failed", error=str(exc))

    return NoReranker()

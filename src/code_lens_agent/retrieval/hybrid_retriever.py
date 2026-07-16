"""Hybrid retrieval combining semantic, keyword, graph, and path-scoring strategies."""

from __future__ import annotations

from typing import Optional

import networkx as nx
import tiktoken

from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import CodeChunk, RepoSummary, RetrievedChunk
from code_lens_agent.retrieval.graph_traversal import expand_via_graph
from code_lens_agent.retrieval.keyword_search import KeywordSearch
from code_lens_agent.retrieval.path_scorer import apply_path_scoring
from code_lens_agent.retrieval.reranker import create_reranker
from code_lens_agent.retrieval.semantic_search import SemanticSearch
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

_encoder = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    """Approximate token count using the cl100k_base tokenizer."""
    return len(_encoder.encode(text))


def reciprocal_rank_fusion(
    result_lists: list[list[tuple[str, int]]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion (RRF).

    Each item's RRF score is the sum of 1/(k + rank) across all lists
    where it appears.  Higher scores indicate stronger consensus across
    retrieval methods.

    Args:
        result_lists: List of ranked lists.  Each inner list is a sequence
            of (chunk_id, rank_index) tuples in ascending rank order.
        k: Smoothing constant (default 60 per the original RRF paper).

    Returns:
        List of (chunk_id, rrf_score) sorted by descending score.
    """
    scores: dict[str, float] = {}
    for results in result_lists:
        for chunk_id, rank in results:
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def select_within_budget(
    reranked: list[tuple[str, float]],
    chunk_map: dict[str, CodeChunk],
    token_budget: int,
) -> list[RetrievedChunk]:
    """Select the highest-scored chunks that fit within the token budget.

    Args:
        reranked: Scored (chunk_id, score) list sorted by descending score.
        chunk_map: Mapping from chunk_id to CodeChunk.
        token_budget: Maximum total token count allowed.

    Returns:
        List of RetrievedChunk objects that fit within the budget.
    """
    selected: list[RetrievedChunk] = []
    used_tokens = 0

    for chunk_id, score in reranked:
        chunk = chunk_map.get(chunk_id)
        if not chunk:
            continue

        tokens = chunk.token_count or _count_tokens(chunk.content)
        # Always include at least the top result even if it exceeds the budget alone
        if used_tokens + tokens > token_budget and selected:
            break

        selected.append(RetrievedChunk(chunk=chunk, score=score, source="hybrid"))
        used_tokens += tokens

    return selected


class HybridRetriever:
    """Multi-strategy retriever combining semantic, keyword, graph, and path signals.

    Pipeline:
        1. Semantic search (ChromaDB vector similarity)       → top 20
        2. BM25 keyword search                                → top 20
        3. File path scoring boost                            → re-score both lists
        4. Graph expansion (1-hop call/import neighbours)     → additional chunks
        4b. HyDE semantic search (if enabled)                 → additional candidates
        5. Reciprocal Rank Fusion                             → merge all lists
        6. Cross-encoder reranker (Cohere or FlashRank)       → rescore top N
        7. Token budget selection                             → final context
        7b. Parent expansion (if enabled)                     → richer context
    """

    def __init__(
        self,
        semantic_search: SemanticSearch,
        keyword_search: KeywordSearch,
        graph: nx.DiGraph,
        chunk_map: dict[str, CodeChunk],
        settings: Settings,
    ) -> None:
        self.semantic = semantic_search
        self.keyword = keyword_search
        self.graph = graph
        self.chunk_map = chunk_map
        self.settings = settings
        self.reranker = create_reranker(settings)

        # Optional components — instantiated lazily
        self._query_classifier = None
        self._hyde_generator = None

    def _get_query_classifier(self):
        if self._query_classifier is None:
            from code_lens_agent.retrieval.query_classifier import QueryClassifier
            self._query_classifier = QueryClassifier()
        return self._query_classifier

    def _get_hyde_generator(self):
        if self._hyde_generator is None:
            from code_lens_agent.retrieval.hyde_generator import HyDEGenerator
            self._hyde_generator = HyDEGenerator(self.settings)
        return self._hyde_generator

    async def retrieve(
        self,
        query: str,
        scope: Optional[str] = None,
        repo_summary: Optional[RepoSummary] = None,
    ) -> list[RetrievedChunk]:
        """Execute the full hybrid retrieval pipeline.

        Args:
            query: Natural language query from the user or agent.
            scope: Optional directory prefix to restrict the search.
            repo_summary: Optional repo summary used for HyDE generation.

        Returns:
            Ranked list of RetrievedChunk objects within the token budget.
        """
        # 0. Query classification (adaptive strategy selection)
        query_plan = None
        use_hyde = False
        if self.settings.enable_query_classification:
            classifier = self._get_query_classifier()
            query_plan = classifier.classify(query)
            use_hyde = query_plan.use_hyde
            logger.debug(
                "hybrid_retriever.query_classified",
                query_type=query_plan.query_type.value,
                use_hyde=use_hyde,
            )

        # 1. Semantic search
        logger.debug("hybrid_retriever.semantic_search", query=query[:60])
        semantic_results = await self.semantic.search(
            query,
            top_k=self.settings.semantic_search_top_k,
            scope=scope,
        )

        # 2. BM25 keyword search
        logger.debug("hybrid_retriever.keyword_search", query=query[:60])
        keyword_results = self.keyword.search(
            query,
            top_k=self.settings.keyword_search_top_k,
            scope=scope,
        )

        # 3. Path scoring — boost results from query-relevant directories
        path_boosted_sem = apply_path_scoring(query, semantic_results, self.chunk_map)
        path_boosted_kw = apply_path_scoring(query, keyword_results, self.chunk_map)

        # 4. Graph expansion — pull 1-hop neighbours of top 10 results
        combined_top = path_boosted_sem[:10] + path_boosted_kw[:10]
        top_ids = list(dict.fromkeys(cid for cid, _ in combined_top))  # deduplicate, preserve order
        expanded = expand_via_graph(
            top_chunk_ids=top_ids[:10],
            graph=self.graph,
            chunk_map=self.chunk_map,
            hops=self.settings.graph_expansion_hops,
        )

        # 4b. HyDE — generate hypothetical code and search with its embedding
        hyde_results: list[tuple[str, float]] = []
        if self.settings.enable_hyde and use_hyde and repo_summary is not None:
            try:
                hyde_gen = self._get_hyde_generator()
                hyde_embedding = await hyde_gen.generate_hyde_embedding(query, repo_summary)
                if hyde_embedding is not None:
                    hyde_raw = await self.semantic.search_by_embedding(
                        hyde_embedding,
                        top_k=self.settings.semantic_search_top_k,
                        scope=scope,
                    )
                    hyde_results = hyde_raw
                    logger.debug("hybrid_retriever.hyde_results", count=len(hyde_results))
            except Exception as exc:
                logger.warning("hybrid_retriever.hyde_failed", error=str(exc)[:100])

        # 5. Reciprocal Rank Fusion — convert to (chunk_id, rank_index) format
        sem_ranked = [(cid, rank) for rank, (cid, _) in enumerate(path_boosted_sem)]
        kw_ranked = [(cid, rank) for rank, (cid, _) in enumerate(path_boosted_kw)]
        exp_ranked = [(cid, rank) for rank, (cid, _) in enumerate(expanded)]

        all_lists = [sem_ranked, kw_ranked, exp_ranked]
        if hyde_results:
            hyde_ranked = [(cid, rank) for rank, (cid, _) in enumerate(hyde_results)]
            all_lists.append(hyde_ranked)

        fused = reciprocal_rank_fusion(all_lists)
        logger.debug("hybrid_retriever.rrf_candidates", count=len(fused))

        # 6. Rerank the top candidates
        top_candidate_ids = [cid for cid, _ in fused[: self.settings.reranker_top_k]]
        try:
            reranked = await self.reranker.rerank(
                query,
                top_candidate_ids,
                self.chunk_map,
                top_k=self.settings.final_context_max_chunks,
            )
        except Exception as exc:
            logger.warning("hybrid_retriever.reranker_failed", error=str(exc))
            reranked = fused[: self.settings.final_context_max_chunks]

        # Fall back to fused ordering if reranker returned nothing
        if not reranked:
            reranked = fused[: self.settings.final_context_max_chunks]

        # 7. Select within token budget
        selected = select_within_budget(
            reranked, self.chunk_map, self.settings.code_context_token_budget
        )

        # 7b. Parent expansion — add parent file chunks for richer context
        if self.settings.enable_parent_expansion:
            from code_lens_agent.retrieval.parent_expander import ParentExpander
            selected = ParentExpander().expand(
                selected,
                self.chunk_map,
                token_budget=self.settings.parent_expansion_token_budget,
            )

        logger.debug(
            "hybrid_retriever.final_selection",
            chunks=len(selected),
            tokens=sum(c.chunk.token_count or _count_tokens(c.chunk.content) for c in selected),
        )
        return selected

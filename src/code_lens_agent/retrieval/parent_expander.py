"""Parent-child chunk expansion for richer LLM context."""
from __future__ import annotations
from code_lens_agent.models.schemas import CodeChunk, RetrievedChunk
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class ParentExpander:
    """When a child chunk is retrieved, optionally include its parent (full file)."""

    def expand(
        self,
        retrieved: list[RetrievedChunk],
        chunk_map: dict[str, CodeChunk],
        token_budget: int = 3000,
    ) -> list[RetrievedChunk]:
        """Expand top retrieved chunks to include their parent if budget allows."""
        expanded: list[RetrievedChunk] = list(retrieved)
        added_parents: set[str] = set()
        used_tokens = sum(r.chunk.token_count for r in expanded)

        # Only try to expand the top 5 results
        for rc in retrieved[:5]:
            parent_id = rc.chunk.parent_chunk_id
            if not parent_id or parent_id in added_parents:
                continue
            parent = chunk_map.get(parent_id)
            if not parent:
                continue
            if used_tokens + parent.token_count > token_budget:
                continue

            parent_rc = RetrievedChunk(
                chunk=parent,
                score=rc.score * 0.9,  # Slightly lower score than the child
                source="parent_expansion",
                expanded_from_parent=True,
            )
            expanded.append(parent_rc)
            added_parents.add(parent_id)
            used_tokens += parent.token_count
            logger.debug("parent_expander.expanded", child=rc.chunk.id, parent=parent_id)

        return expanded

"""Graph-based retrieval: follow call edges to find related code chunks."""

from __future__ import annotations

import networkx as nx

from code_lens_agent.models.schemas import CodeChunk
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


def expand_via_graph(
    top_chunk_ids: list[str],
    graph: nx.DiGraph,
    chunk_map: dict[str, CodeChunk],
    hops: int = 1,
) -> list[tuple[str, float]]:
    """For each top chunk, follow call edges N hops to find related chunks.

    Outgoing edges (callees) receive a score of 0.7 — what this code calls
    is highly relevant to understanding it.

    Incoming edges (callers) receive a score of 0.5 — what calls this code
    provides useful context but is secondary.

    Args:
        top_chunk_ids: Chunk IDs from initial retrieval to expand from.
        graph: The NetworkX symbol graph built during indexing.
        chunk_map: Mapping from chunk_id to CodeChunk.
        hops: Number of graph hops to follow (currently only 1 is used).

    Returns:
        Sorted list of (chunk_id, score) for neighboring chunks.
    """
    if not graph or graph.number_of_nodes() == 0:
        return []

    neighbor_chunks: dict[str, float] = {}

    for chunk_id in top_chunk_ids:
        chunk = chunk_map.get(chunk_id)
        if not chunk or not chunk.name:
            continue

        symbol_id = f"{chunk.file_path}:{chunk.name}"
        if not graph.has_node(symbol_id):
            # Try parent_name qualified symbol
            if chunk.parent_name:
                symbol_id = f"{chunk.file_path}:{chunk.parent_name}.{chunk.name}"
                if not graph.has_node(symbol_id):
                    continue
            else:
                continue

        # Follow outgoing edges (what does this call?)
        try:
            for _, target, data in graph.out_edges(symbol_id, data=True):
                target_data = graph.nodes.get(target, {})
                target_chunk_id = target_data.get("chunk_id")
                if target_chunk_id and target_chunk_id != chunk_id:
                    neighbor_chunks[target_chunk_id] = max(
                        neighbor_chunks.get(target_chunk_id, 0.0), 0.7
                    )
        except Exception as exc:
            logger.debug("graph_traversal.out_edges_error", error=str(exc))

        # Follow incoming edges (what calls this?)
        try:
            for source, _, data in graph.in_edges(symbol_id, data=True):
                source_data = graph.nodes.get(source, {})
                source_chunk_id = source_data.get("chunk_id")
                if source_chunk_id and source_chunk_id != chunk_id:
                    neighbor_chunks[source_chunk_id] = max(
                        neighbor_chunks.get(source_chunk_id, 0.0), 0.5
                    )
        except Exception as exc:
            logger.debug("graph_traversal.in_edges_error", error=str(exc))

    return sorted(neighbor_chunks.items(), key=lambda x: x[1], reverse=True)

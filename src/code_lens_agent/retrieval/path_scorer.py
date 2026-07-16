"""File path relevance scoring to boost query-relevant results."""

from __future__ import annotations

from code_lens_agent.models.schemas import CodeChunk

# Maps domain concepts to typical file path keywords
PATH_KEYWORD_MAP: dict[str, list[str]] = {
    "auth": ["auth", "authentication", "login", "session", "oauth", "jwt", "token"],
    "database": ["models", "schema", "migrations", "repositories", "db", "prisma", "orm"],
    "api": ["routes", "controllers", "handlers", "api", "endpoints", "views"],
    "config": ["config", "settings", "env", "constants"],
    "middleware": ["middleware", "interceptors", "filters", "guards"],
    "test": ["test", "spec", "tests", "__tests__"],
    "payment": ["payment", "billing", "stripe", "checkout", "invoice"],
    "email": ["email", "mail", "notification", "smtp"],
    "queue": ["queue", "worker", "job", "task", "celery", "bull"],
    "cache": ["cache", "redis", "memcached"],
}


def apply_path_scoring(
    query: str,
    results: list[tuple[str, float]],
    chunk_map: dict[str, CodeChunk],
) -> list[tuple[str, float]]:
    """Boost scores for chunks whose file paths match query-relevant keywords.

    For each domain whose keywords appear in the query, any chunk whose file
    path also contains those keywords receives a small score boost.

    Args:
        query: The user's natural language query.
        results: List of (chunk_id, base_score) tuples.
        chunk_map: Mapping from chunk_id to CodeChunk for path lookup.

    Returns:
        Re-sorted list of (chunk_id, adjusted_score) tuples.
    """
    query_lower = query.lower()

    # Pre-compute which domains are relevant to this query
    active_keywords: list[str] = []
    for domain, keywords in PATH_KEYWORD_MAP.items():
        if any(kw in query_lower for kw in keywords):
            active_keywords.extend(keywords)

    if not active_keywords:
        return results  # No path boosting needed

    boosted: list[tuple[str, float]] = []
    for chunk_id, score in results:
        chunk = chunk_map.get(chunk_id)
        if not chunk:
            boosted.append((chunk_id, score))
            continue

        path_lower = chunk.file_path.lower()
        boost = sum(0.1 for kw in active_keywords if kw in path_lower)
        boosted.append((chunk_id, score + boost))

    return sorted(boosted, key=lambda x: x[1], reverse=True)

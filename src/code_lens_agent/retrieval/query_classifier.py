"""Rule-based query classifier for adaptive retrieval."""
from __future__ import annotations
import re
from code_lens_agent.models.schemas import QueryPlan, QueryType


class QueryClassifier:
    FLOW_PATTERNS = [
        r"how does .* work", r"what happens when", r"walk me through",
        r"explain the .* flow", r"trace the", r"step by step",
        r"what.s the process", r"lifecycle of", r"how is .* implemented",
    ]
    ARCHITECTURE_PATTERNS = [
        r"architecture", r"structure", r"organized", r"design of",
        r"what modules", r"high.?level", r"overview", r"what services",
    ]
    REFERENCE_PATTERNS = [
        r"find .*function", r"where is .* defined", r"where is .* used",
        r"who calls", r"what calls", r"references to", r"which file",
    ]
    DEBUG_PATTERNS = [
        r"why does .* fail", r"error", r"bug", r"broken",
        r"not working", r"crash", r"exception", r"why is .* wrong",
    ]
    DATA_MODEL_PATTERNS = [
        r"schema", r"database", r"model", r"migration", r"table",
        r"what data", r"fields", r"columns",
    ]

    def classify(self, query: str) -> QueryPlan:
        q = query.lower().strip()

        query_type = QueryType.GENERAL
        for p in self.FLOW_PATTERNS:
            if re.search(p, q):
                query_type = QueryType.FLOW
                break
        if query_type == QueryType.GENERAL:
            for p in self.ARCHITECTURE_PATTERNS:
                if re.search(p, q):
                    query_type = QueryType.ARCHITECTURE
                    break
        if query_type == QueryType.GENERAL:
            for p in self.REFERENCE_PATTERNS:
                if re.search(p, q):
                    query_type = QueryType.REFERENCE
                    break
        if query_type == QueryType.GENERAL:
            for p in self.DEBUG_PATTERNS:
                if re.search(p, q):
                    query_type = QueryType.DEBUG
                    break
        if query_type == QueryType.GENERAL:
            for p in self.DATA_MODEL_PATTERNS:
                if re.search(p, q):
                    query_type = QueryType.DATA_MODEL
                    break

        return self._build_plan(query_type, query)

    def _build_plan(self, query_type: QueryType, query: str) -> QueryPlan:
        identifiers = self._extract_identifiers(query)
        STRATEGY_MAP = {
            QueryType.FLOW: QueryPlan(
                query_type=QueryType.FLOW,
                search_strategies=["semantic", "hyde", "graph", "keyword"],
                initial_queries=[query],
                grep_patterns=identifiers,
                use_hyde=True,
                search_summary_levels=["file", "symbol"],
            ),
            QueryType.ARCHITECTURE: QueryPlan(
                query_type=QueryType.ARCHITECTURE,
                search_strategies=["summaries", "semantic", "keyword"],
                initial_queries=[query],
                use_hyde=False,
                search_summary_levels=["repo", "directory"],
            ),
            QueryType.REFERENCE: QueryPlan(
                query_type=QueryType.REFERENCE,
                search_strategies=["grep", "keyword", "graph"],
                initial_queries=[query],
                grep_patterns=identifiers,
                use_hyde=False,
            ),
            QueryType.DEBUG: QueryPlan(
                query_type=QueryType.DEBUG,
                search_strategies=["grep", "semantic", "hyde", "keyword"],
                initial_queries=[query],
                grep_patterns=identifiers + self._extract_error_patterns(query),
                use_hyde=True,
                search_summary_levels=["symbol"],
            ),
            QueryType.DATA_MODEL: QueryPlan(
                query_type=QueryType.DATA_MODEL,
                search_strategies=["keyword", "semantic", "summaries"],
                initial_queries=[query],
                grep_patterns=["class.*Model", "CREATE TABLE", "schema"],
                target_directories=["models", "schema", "migrations", "prisma"],
                use_hyde=False,
                search_summary_levels=["file"],
            ),
            QueryType.GENERAL: QueryPlan(
                query_type=QueryType.GENERAL,
                search_strategies=["semantic", "keyword", "graph", "summaries"],
                initial_queries=[query],
                grep_patterns=identifiers,
                use_hyde=True,
                search_summary_levels=["directory", "file"],
            ),
        }
        return STRATEGY_MAP.get(query_type, STRATEGY_MAP[QueryType.GENERAL])

    def _extract_identifiers(self, query: str) -> list[str]:
        STOP = {"how", "does", "the", "what", "when", "where", "this", "that",
                "work", "with", "and", "for", "are", "from", "file", "code"}
        words = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]{2,}', query)
        return [w for w in words if w.lower() not in STOP][:5]

    def _extract_error_patterns(self, query: str) -> list[str]:
        return re.findall(r'[A-Z][a-zA-Z]*(?:Error|Exception)|"[^"]{5,}"', query)

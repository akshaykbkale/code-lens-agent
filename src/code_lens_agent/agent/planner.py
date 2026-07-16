"""Query analysis and search planning."""

from __future__ import annotations

import re
from typing import Optional

from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import RepoSummary
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class QueryPlanner:
    """Analyzes a natural language question to derive an initial search plan.

    The planner is intentionally lightweight — it runs synchronously without
    an LLM call, using heuristics to speed up the agent's first iteration.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def plan(self, question: str, repo_summary: RepoSummary) -> dict:
        """Analyse the question and produce an initial search strategy.

        Args:
            question: The user's natural language question.
            repo_summary: High-level metadata about the indexed repository.

        Returns:
            A dict with keys:
                - keywords: List of important terms extracted from the question.
                - search_strategy: "grep_first" or "semantic_first".
                - likely_files: Candidate file paths to start from.
        """
        words = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", question)

        # Filter out short stop-words
        keywords = [w for w in words if len(w) > 3][:5]

        # If the question contains a CamelCase name or snake_case identifier,
        # a targeted grep is more efficient than a semantic search.
        has_specific_identifier = any(
            "_" in w or (w[0].isupper() and not w.isupper()) for w in words
        )
        search_strategy = "grep_first" if has_specific_identifier else "semantic_first"

        likely_files = self._guess_files(question, repo_summary)

        logger.debug(
            "planner.plan",
            strategy=search_strategy,
            keywords=keywords,
            likely_files=likely_files,
        )

        return {
            "keywords": keywords,
            "search_strategy": search_strategy,
            "likely_files": likely_files,
        }

    def _guess_files(self, question: str, repo_summary: RepoSummary) -> list[str]:
        """Heuristically guess which files are relevant to the question.

        Starts from the repo's known entry points, then tries to match
        common domain keywords (auth, payment, etc.) to directory names.
        """
        candidates: list[str] = list(repo_summary.entry_points[:3])
        q_lower = question.lower()

        for dir_name, summary in repo_summary.directory_summaries.items():
            if any(kw in q_lower for kw in dir_name.lower().split("/")):
                candidates.append(dir_name)

        return candidates[:5]

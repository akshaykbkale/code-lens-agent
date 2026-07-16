"""Token budget management for the agent's context window."""

from __future__ import annotations

from code_lens_agent.llm.token_counter import count_tokens
from code_lens_agent.models.schemas import RetrievedChunk


class ContextManager:
    """Tracks token usage and enforces the context token budget.

    Used to ensure the agent doesn't exceed the configured token limit
    when accumulating retrieved code chunks for the LLM's context.
    """

    def __init__(self, token_budget: int) -> None:
        self.budget = token_budget
        self.used = 0

    def fits(self, text: str) -> bool:
        """Return True if adding this text would stay within the budget."""
        return self.used + count_tokens(text) <= self.budget

    def add(self, text: str) -> bool:
        """Attempt to add text to the tracked usage.

        Args:
            text: Text whose token cost should be tracked.

        Returns:
            True if the text was within budget and was counted, False otherwise.
        """
        tokens = count_tokens(text)
        if self.used + tokens <= self.budget:
            self.used += tokens
            return True
        return False

    def remaining(self) -> int:
        """Return the number of tokens remaining in the budget."""
        return max(0, self.budget - self.used)

    def reset(self) -> None:
        """Reset the usage counter."""
        self.used = 0

    def select_chunks(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Select as many chunks as fit within the token budget.

        Chunks are selected in the order provided (i.e., by score); the first
        chunk that would exceed the budget stops the selection.  The first chunk
        is always included even if it is over budget on its own.

        Args:
            chunks: Scored chunks sorted by descending relevance.

        Returns:
            Subset of chunks that fit within the token budget.
        """
        selected: list[RetrievedChunk] = []
        used = 0

        for rc in chunks:
            tokens = count_tokens(rc.chunk.content)
            if used + tokens > self.budget and selected:
                break
            selected.append(rc)
            used += tokens

        return selected

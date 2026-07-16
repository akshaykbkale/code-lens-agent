"""Abstract LLM provider protocol and shared data types."""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

from code_lens_agent.models.schemas import CompletionResult, Usage

__all__ = ["LLMProvider", "Usage", "CompletionResult"]


@runtime_checkable
class LLMProvider(Protocol):
    """Abstract interface that all LLM providers must satisfy.

    Providers must implement:
        - complete(): Send a completion request with optional tool definitions.
        - count_tokens(): Approximate the token count of a text string.
    """

    async def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> CompletionResult:
        """Send a completion request to the LLM.

        Args:
            system: System prompt text.
            messages: Conversation history in provider-specific format.
            tools: Optional list of tool/function definitions.
            max_tokens: Maximum output tokens to generate.
            temperature: Sampling temperature (0.0 = deterministic).

        Returns:
            CompletionResult with content blocks, usage stats, and stop reason.
        """
        ...

    def count_tokens(self, text: str) -> int:
        """Approximate token count for budgeting purposes.

        Args:
            text: Input text to count tokens for.

        Returns:
            Estimated number of tokens.
        """
        ...

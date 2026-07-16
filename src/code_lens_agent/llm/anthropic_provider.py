"""Anthropic Claude provider via the anthropic SDK."""

from __future__ import annotations

from typing import Any, Optional

import tiktoken

from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import CompletionResult, Usage
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

_encoder = tiktoken.get_encoding("cl100k_base")


class AnthropicProvider:
    """LLM provider backed by Anthropic's Claude models.

    Implements the LLMProvider protocol defined in llm/base.py.
    """

    def __init__(self, settings: Settings) -> None:
        import anthropic  # type: ignore

        self.client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        self.model = settings.llm_model

    async def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> CompletionResult:
        """Send a completion request to Claude.

        Args:
            system: System prompt text injected before the conversation.
            messages: Conversation history in Anthropic message format.
            tools: Optional Anthropic-format tool definitions.
            max_tokens: Maximum tokens in the response.
            temperature: Sampling temperature (0.0 for deterministic output).

        Returns:
            CompletionResult with raw content blocks, usage, and stop_reason.
        """
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            temperature=temperature,
        )
        if tools:
            kwargs["tools"] = tools

        try:
            response = await self.client.messages.create(**kwargs)
            return CompletionResult(
                content=response.content,
                usage=Usage(
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                ),
                stop_reason=response.stop_reason,
            )
        except Exception as exc:
            logger.error("anthropic_provider.complete_failed", error=str(exc))
            raise

    def count_tokens(self, text: str) -> int:
        """Approximate token count using the cl100k_base tokenizer.

        Note: This is an approximation; Claude uses its own tokenizer.
        For budgeting purposes the approximation is close enough.
        """
        return len(_encoder.encode(text))

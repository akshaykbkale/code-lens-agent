"""Token counting utilities using tiktoken."""

from __future__ import annotations

from typing import Any

import tiktoken

_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens in a text string using the cl100k_base tokenizer.

    This tokenizer is used by GPT-3.5/GPT-4/Claude (approximate for Claude).

    Args:
        text: Input text.

    Returns:
        Number of tokens.
    """
    return len(_encoder.encode(text))


def count_message_tokens(messages: list[dict[str, Any]]) -> int:
    """Count tokens across a list of conversation messages.

    Handles both string content and list-of-blocks content (Anthropic format).

    Args:
        messages: List of message dicts with "role" and "content" keys.

    Returns:
        Total estimated token count.
    """
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += count_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text") or block.get("content") or ""
                    total += count_tokens(str(text))
                elif hasattr(block, "text"):
                    total += count_tokens(block.text or "")
                elif hasattr(block, "content"):
                    total += count_tokens(str(block.content or ""))
    return total

"""OpenAI-compatible LLM provider (GPT-4o, DeepSeek, Groq, etc.)."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Optional

import tiktoken

from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import CompletionResult, Usage
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

_encoder = tiktoken.get_encoding("cl100k_base")


def _anthropic_tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic-style tool definitions to OpenAI function-calling format.

    Anthropic format:
        {"name": "...", "description": "...", "input_schema": {...}}

    OpenAI format:
        {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    """
    openai_tools: list[dict[str, Any]] = []
    for tool in tools:
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
        )
    return openai_tools


_KNOWN_TOOLS = {
    "search_code", "grep", "read_file", "find_references",
    "get_callers", "get_callees", "list_directory",
    "get_file_summary", "get_symbol_info", "search_by_file_path",
}


def _extract_text_tool_calls(text: str) -> list[Any]:
    """Fallback: parse tool calls that the model embedded as JSON text.

    Local models (llama3.1, mistral, etc.) sometimes output tool calls as
    plain JSON instead of using the API's function-calling mechanism.
    Handles two common formats:
      {"name": "search_code", "parameters": {...}}
      {"name": "search_code", "arguments": {...}}
    """
    from types import SimpleNamespace

    blocks: list[Any] = []

    # Find balanced JSON objects (handles nested braces)
    def _find_json_objects(s: str) -> list[str]:
        results = []
        depth = 0
        start = -1
        for i, ch in enumerate(s):
            if ch == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and start != -1:
                    results.append(s[start:i + 1])
                    start = -1
        return results

    for obj_str in _find_json_objects(text):
        try:
            obj = json.loads(obj_str)
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        if name not in _KNOWN_TOOLS:
            continue
        args = obj.get("parameters") or obj.get("arguments") or obj.get("input") or {}
        blocks.append(SimpleNamespace(
            type="tool_use",
            id=f"call_{uuid.uuid4().hex[:8]}",
            name=name,
            input=args,
        ))
    return blocks


def _openai_response_to_anthropic_blocks(response) -> list[dict[str, Any]]:
    """Convert an OpenAI chat completion response to Anthropic-style content blocks.

    The agent orchestrator expects content to be a list of objects with a
    .type attribute ("text" or "tool_use") and an .id / .name / .input for
    tool_use blocks.

    We create simple namespace objects that mimic the Anthropic SDK's return
    type so the orchestrator does not need to be provider-aware.

    Includes a fallback that parses text-embedded JSON tool calls produced by
    local models (e.g., llama3.1 via Ollama) that don't always use the
    function-calling API even when tools are provided.
    """
    from types import SimpleNamespace

    blocks: list[Any] = []
    message = response.choices[0].message

    # Proper function-calling response
    if message.tool_calls:
        for tool_call in message.tool_calls:
            try:
                input_data = json.loads(tool_call.function.arguments)
            except (json.JSONDecodeError, AttributeError):
                input_data = {}

            block = SimpleNamespace(
                type="tool_use",
                id=tool_call.id,
                name=tool_call.function.name,
                input=input_data,
            )
            blocks.append(block)
        return blocks

    if message.content:
        # Try to extract text-format tool calls first (local model fallback)
        text_tool_blocks = _extract_text_tool_calls(message.content)
        if text_tool_blocks:
            logger.debug(
                "openai_provider.text_tool_call_detected",
                count=len(text_tool_blocks),
            )
            return text_tool_blocks

        # Plain text response — the model is done
        blocks.append(SimpleNamespace(type="text", text=message.content))

    return blocks


class OpenAIProvider:
    """LLM provider backed by any OpenAI-compatible API.

    Works with:
        - OpenAI GPT-4o / GPT-4o-mini
        - Azure OpenAI
        - DeepSeek, Groq, Together AI, Ollama, etc. (via llm_base_url)

    Implements the LLMProvider protocol defined in llm/base.py.
    """

    def __init__(self, settings: Settings) -> None:
        from openai import AsyncOpenAI  # type: ignore

        client_kwargs: dict[str, Any] = {"api_key": settings.openai_api_key}
        if settings.llm_base_url:
            client_kwargs["base_url"] = settings.llm_base_url

        self.client = AsyncOpenAI(**client_kwargs)
        self.model = settings.llm_model

    async def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> CompletionResult:
        """Send a completion request to the OpenAI-compatible endpoint.

        Automatically converts Anthropic-style messages (with tool_result
        content blocks) into OpenAI's tool message format so the
        orchestrator can use either provider without modification.

        Args:
            system: System prompt text.
            messages: Conversation history (Anthropic message format).
            tools: Optional Anthropic-format tool definitions.
            max_tokens: Maximum output tokens.
            temperature: Sampling temperature.

        Returns:
            CompletionResult with Anthropic-compatible content blocks.
        """
        # Prepend system message
        openai_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system}
        ]

        # Convert Anthropic message format to OpenAI format
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if isinstance(content, str):
                openai_messages.append({"role": role, "content": content})
            elif isinstance(content, list):
                # Handle tool_result blocks (from user turn after tool calls)
                if role == "user" and any(
                    isinstance(b, dict) and b.get("type") == "tool_result"
                    for b in content
                ):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "tool_result":
                            openai_messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": block.get("tool_use_id", ""),
                                    "content": block.get("content", ""),
                                }
                            )
                else:
                    # Flatten content blocks to text for simplicity
                    text_parts: list[str] = []
                    for block in content:
                        if hasattr(block, "text"):
                            text_parts.append(block.text)
                        elif isinstance(block, dict):
                            text_parts.append(
                                block.get("text", block.get("content", str(block)))
                            )
                    openai_messages.append(
                        {"role": role, "content": "\n".join(text_parts)}
                    )

        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            messages=openai_messages,
            temperature=temperature,
        )

        if tools:
            kwargs["tools"] = _anthropic_tools_to_openai(tools)
            kwargs["tool_choice"] = "auto"

        try:
            response = await self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            logger.error("openai_provider.complete_failed", error=str(exc))
            raise

        content_blocks = _openai_response_to_anthropic_blocks(response)

        usage = response.usage
        return CompletionResult(
            content=content_blocks,
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
            ),
            stop_reason=response.choices[0].finish_reason if response.choices else None,
        )

    def count_tokens(self, text: str) -> int:
        """Approximate token count using the cl100k_base tokenizer."""
        return len(_encoder.encode(text))

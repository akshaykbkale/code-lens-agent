"""Google AI Studio (Gemini) LLM provider using the google-genai SDK."""

from __future__ import annotations

import json
from typing import Any

import tiktoken

from code_lens_agent.config import Settings
from code_lens_agent.llm.base import CompletionResult, Usage

_encoder = tiktoken.get_encoding("cl100k_base")


class _TextBlock:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _ToolUseBlock:
    def __init__(self, id: str, name: str, input: dict) -> None:
        self.type = "tool_use"
        self.id = id
        self.name = name
        self.input = input


class GoogleProvider:
    """Provider for Google AI Studio (Gemini) models.

    Uses the `google-genai` SDK (>= 1.0).
    Converts Anthropic-style tool schemas → Gemini FunctionDeclarations and
    normalises responses into the same content-block format so the rest of
    the agent is provider-agnostic.

    Recommended models:
      - gemini-2.0-flash       (fast, free tier)
      - gemini-1.5-pro         (best quality, free tier with rate limits)
      - gemini-2.5-pro-preview (latest, may require paid tier)
    """

    def __init__(self, settings: Settings) -> None:
        try:
            from google import genai
            from google.genai import types as gtypes
        except ImportError as exc:
            raise ImportError(
                "google-genai is not installed. Run: pip install google-genai"
            ) from exc

        self._client = genai.Client(api_key=settings.google_api_key)
        self._gtypes = gtypes
        self.model_name = settings.llm_model  # e.g. "gemini-2.0-flash"

    # ------------------------------------------------------------------
    # Public interface (matches LLMProvider protocol)
    # ------------------------------------------------------------------

    async def complete(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> CompletionResult:
        import asyncio

        return await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self._complete_sync(system, messages, tools, max_tokens, temperature),
        )

    def count_tokens(self, text: str) -> int:
        return len(_encoder.encode(text))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _complete_sync(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None,
        max_tokens: int,
        temperature: float,
    ) -> CompletionResult:
        gtypes = self._gtypes

        # Build config
        config_kwargs: dict[str, Any] = {
            "max_output_tokens": max_tokens,
            "temperature": temperature,
            "system_instruction": system,
        }

        # Convert Anthropic tool schemas → Gemini FunctionDeclarations
        if tools:
            config_kwargs["tools"] = [self._build_tools(tools)]

        config = gtypes.GenerateContentConfig(**config_kwargs)

        # Convert Anthropic-style messages → Gemini Content list
        contents = self._convert_messages(messages)

        response = self._client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )

        return self._parse_response(response)

    def _build_tools(self, tools: list[dict]) -> Any:
        """Convert Anthropic tool list → a single Gemini Tool with all function declarations."""
        gtypes = self._gtypes
        declarations = []
        for tool in tools:
            schema = tool.get("input_schema", {})
            properties: dict[str, Any] = {}
            for prop_name, prop_def in schema.get("properties", {}).items():
                properties[prop_name] = gtypes.Schema(
                    type=self._json_type(prop_def.get("type", "string")),
                    description=prop_def.get("description", ""),
                )

            declarations.append(
                gtypes.FunctionDeclaration(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    parameters=gtypes.Schema(
                        type="OBJECT",
                        properties=properties,
                        required=schema.get("required", []),
                    ),
                )
            )
        return gtypes.Tool(function_declarations=declarations)

    @staticmethod
    def _json_type(t: str) -> str:
        return {
            "string": "STRING",
            "integer": "INTEGER",
            "number": "NUMBER",
            "boolean": "BOOLEAN",
            "array": "ARRAY",
            "object": "OBJECT",
        }.get(t.lower(), "STRING")

    def _convert_messages(self, messages: list[dict]) -> list[Any]:
        """Convert Anthropic messages → list of Gemini Content objects."""
        gtypes = self._gtypes
        contents = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            gemini_role = "user" if role == "user" else "model"

            if isinstance(content, str):
                contents.append(
                    gtypes.Content(role=gemini_role, parts=[gtypes.Part(text=content)])
                )

            elif isinstance(content, list):
                parts = []
                for block in content:
                    if hasattr(block, "type"):
                        # Anthropic SDK objects
                        if block.type == "text":
                            parts.append(gtypes.Part(text=block.text))
                        elif block.type == "tool_use":
                            # Model called a tool — represent as text summary
                            parts.append(
                                gtypes.Part(
                                    text=f"[Tool call: {block.name}({json.dumps(block.input)})]"
                                )
                            )
                    elif isinstance(block, dict):
                        if block.get("type") == "tool_result":
                            result_text = (
                                f"[Tool result for {block.get('tool_use_id', '')}]:\n"
                                f"{block.get('content', '')}"
                            )
                            parts.append(gtypes.Part(text=result_text))
                        elif block.get("type") == "text":
                            parts.append(gtypes.Part(text=block.get("text", "")))
                        else:
                            parts.append(gtypes.Part(text=str(block)))

                if parts:
                    contents.append(gtypes.Content(role=gemini_role, parts=parts))

        return contents

    def _parse_response(self, response: Any) -> CompletionResult:
        """Parse a Gemini response into Anthropic-style content blocks."""
        content_blocks: list[Any] = []
        input_tokens = 0
        output_tokens = 0
        stop_reason = "end_turn"

        try:
            if response.usage_metadata:
                input_tokens = response.usage_metadata.prompt_token_count or 0
                output_tokens = response.usage_metadata.candidates_token_count or 0
        except Exception:
            pass

        try:
            for candidate in response.candidates:
                for part in candidate.content.parts:
                    if part.function_call:
                        fc = part.function_call
                        args = dict(fc.args) if fc.args else {}
                        content_blocks.append(
                            _ToolUseBlock(
                                id=f"gemini_{fc.name}_{len(content_blocks)}",
                                name=fc.name,
                                input=args,
                            )
                        )
                        stop_reason = "tool_use"
                    elif part.text:
                        content_blocks.append(_TextBlock(part.text))
        except Exception:
            pass

        # Fallback: use response.text
        if not content_blocks:
            try:
                content_blocks.append(_TextBlock(response.text or ""))
            except Exception:
                content_blocks.append(_TextBlock(""))

        return CompletionResult(
            content=content_blocks,
            usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
            stop_reason=stop_reason,
        )

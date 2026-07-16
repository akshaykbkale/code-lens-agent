"""AWS Bedrock LLM provider using the Converse API."""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any, Optional

from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import CompletionResult, Usage
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


def _anthropic_tools_to_bedrock(tools: list[dict]) -> dict:
    """Convert Anthropic tool definitions to Bedrock toolConfig format."""
    bedrock_tools = []
    for tool in tools:
        bedrock_tools.append({
            "toolSpec": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "inputSchema": {
                    "json": tool.get("input_schema", {"type": "object", "properties": {}})
                },
            }
        })
    return {"tools": bedrock_tools}


def _messages_to_bedrock(messages: list[dict]) -> list[dict]:
    """Convert Anthropic-format messages to Bedrock Converse format.

    Handles:
    - Plain string content → [{"text": "..."}]
    - Assistant content blocks (SimpleNamespace or dict) → text/toolUse blocks
    - User tool_result blocks → toolResult blocks
    """
    bedrock_messages = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if isinstance(content, str):
            bedrock_messages.append({"role": role, "content": [{"text": content}]})
            continue

        if isinstance(content, list):
            # User turn with tool_result blocks
            if role == "user" and any(
                (isinstance(b, dict) and b.get("type") == "tool_result")
                for b in content
            ):
                bedrock_content = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        result_text = block.get("content", "")
                        bedrock_content.append({
                            "toolResult": {
                                "toolUseId": block.get("tool_use_id", ""),
                                "content": [{"text": str(result_text)}],
                                "status": "success",
                            }
                        })
                if bedrock_content:
                    bedrock_messages.append({"role": "user", "content": bedrock_content})
                continue

            # Assistant turn with mixed content blocks
            bedrock_content = []
            for block in content:
                # SimpleNamespace objects from prior provider responses
                block_type = getattr(block, "type", None) or (
                    block.get("type") if isinstance(block, dict) else None
                )
                if block_type == "text":
                    text = getattr(block, "text", None) or (
                        block.get("text", "") if isinstance(block, dict) else ""
                    )
                    if text:
                        bedrock_content.append({"text": text})
                elif block_type == "tool_use":
                    tool_id = getattr(block, "id", None) or (
                        block.get("id", "") if isinstance(block, dict) else ""
                    )
                    tool_name = getattr(block, "name", None) or (
                        block.get("name", "") if isinstance(block, dict) else ""
                    )
                    tool_input = getattr(block, "input", None) or (
                        block.get("input", {}) if isinstance(block, dict) else {}
                    )
                    bedrock_content.append({
                        "toolUse": {
                            "toolUseId": tool_id,
                            "name": tool_name,
                            "input": tool_input,
                        }
                    })
            if bedrock_content:
                bedrock_messages.append({"role": role, "content": bedrock_content})

    return bedrock_messages


def _bedrock_response_to_blocks(response: dict) -> list[Any]:
    """Convert Bedrock Converse response to Anthropic-compatible content blocks."""
    blocks = []
    output = response.get("output", {})
    message = output.get("message", {})
    content = message.get("content", [])

    for block in content:
        if "text" in block:
            blocks.append(SimpleNamespace(type="text", text=block["text"]))
        elif "toolUse" in block:
            tool_use = block["toolUse"]
            blocks.append(SimpleNamespace(
                type="tool_use",
                id=tool_use.get("toolUseId", f"call_{uuid.uuid4().hex[:8]}"),
                name=tool_use.get("name", ""),
                input=tool_use.get("input", {}),
            ))

    return blocks


class BedrockProvider:
    """AWS Bedrock LLM provider using the Converse API.

    Supports all Bedrock models: Claude, Llama, Mistral, Titan, Cohere, etc.
    Uses boto3 synchronously in a thread pool to avoid blocking the event loop.

    Credentials are resolved in order:
      1. Explicit aws_access_key_id + aws_secret_access_key from settings
      2. Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
      3. IAM role / instance profile (for EC2/ECS/Lambda)
    """

    def __init__(self, settings: Settings) -> None:
        import boto3

        self.model = settings.llm_model
        # Cross-region inference profiles (us.anthropic.*) work from any US region,
        # but the boto3 client must be in a region where your account has Bedrock access.
        region = settings.aws_region or "us-east-1"
        boto_kwargs: dict[str, Any] = {
            "region_name": region,
        }
        if settings.aws_access_key_id and settings.aws_secret_access_key:
            boto_kwargs["aws_access_key_id"] = settings.aws_access_key_id
            boto_kwargs["aws_secret_access_key"] = settings.aws_secret_access_key
            if settings.aws_session_token:
                boto_kwargs["aws_session_token"] = settings.aws_session_token

        self._client = boto3.client("bedrock-runtime", **boto_kwargs)
        logger.debug("bedrock_provider.init", model=self.model, region=boto_kwargs["region_name"])

    def _call_converse(self, kwargs: dict) -> dict:
        """Synchronous boto3 call — runs in thread pool."""
        return self._client.converse(**kwargs)

    async def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> CompletionResult:
        bedrock_messages = _messages_to_bedrock(messages)

        kwargs: dict[str, Any] = {
            "modelId": self.model,
            "messages": bedrock_messages,
            "inferenceConfig": {
                "maxTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if tools:
            kwargs["toolConfig"] = _anthropic_tools_to_bedrock(tools)

        logger.info("bedrock_provider.calling_converse",
                    model=self.model,
                    region=self._client.meta.region_name,
                    has_tools=bool(tools))
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None, lambda: self._call_converse(kwargs)
            )
        except Exception as exc:
            logger.error("bedrock_provider.complete_failed",
                         model=self.model,
                         region=self._client.meta.region_name,
                         error=str(exc)[:400])
            raise

        content_blocks = _bedrock_response_to_blocks(response)

        usage = response.get("usage", {})
        stop_reason = response.get("stopReason", "end_turn")
        # Normalise Bedrock stop reasons to Anthropic equivalents
        if stop_reason == "tool_use":
            stop_reason = "tool_use"
        elif stop_reason in ("max_tokens",):
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        return CompletionResult(
            content=content_blocks,
            usage=Usage(
                input_tokens=usage.get("inputTokens", 0),
                output_tokens=usage.get("outputTokens", 0),
            ),
            stop_reason=stop_reason,
        )

    def count_tokens(self, text: str) -> int:
        """Approximate token count (tiktoken cl100k_base)."""
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))

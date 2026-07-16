"""Tool executor: routes agent tool calls to KnowledgeBase methods."""

from __future__ import annotations

from typing import Optional

from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class ToolExecutor:
    """Routes tool calls from the agent loop to the appropriate KnowledgeBase method.

    If a scope is set (e.g., "src/auth"), it is automatically injected into
    tool calls that support scoping so the agent's searches stay focused.
    """

    def __init__(self, kb, scope: Optional[str] = None) -> None:
        """
        Args:
            kb: A KnowledgeBase instance with all tool method implementations.
            scope: Optional directory prefix to restrict search results.
        """
        self.kb = kb
        self.scope = scope

        # Tools that accept a 'scope' keyword argument
        self._scope_aware_tools = {
            "search_code",
            "grep",
            "find_references",
        }

    async def execute(self, tool_name: str, args: dict) -> str:
        """Execute a named tool with the provided arguments.

        Injects the scope into args for scope-aware tools, then dispatches
        to the corresponding KnowledgeBase method.

        Args:
            tool_name: Name of the tool to invoke (must match AGENT_TOOLS).
            args: Tool arguments as provided by the LLM.

        Returns:
            String result to pass back to the LLM as a tool result.
        """
        # Inject scope for tools that support it
        if self.scope and tool_name in self._scope_aware_tools:
            args = {**args, "scope": self.scope}

        # Normalize parameter aliases for read_file
        # LLMs often send line_start/line_end but the method expects start_line/end_line
        if tool_name == "read_file":
            args = dict(args)
            if "line_start" in args and "start_line" not in args:
                args["start_line"] = args.pop("line_start")
            if "line_end" in args and "end_line" not in args:
                args["end_line"] = args.pop("line_end")

        handlers = {
            "search_code": self.kb.search_code,
            "grep": self.kb.grep,
            "read_file": self.kb.read_file,
            "find_references": self.kb.find_references,
            "get_callers": self.kb.get_callers,
            "get_callees": self.kb.get_callees,
            "list_directory": self.kb.list_directory,
            "get_file_summary": self.kb.get_file_summary,
            "get_symbol_info": self.kb.get_symbol_info,
            "search_by_file_path": self.kb.search_by_file_path,
            "search_summaries": self.kb.search_summaries,
        }

        handler = handlers.get(tool_name)
        if not handler:
            logger.warning("tool_executor.unknown_tool", tool=tool_name)
            return f"Unknown tool: {tool_name}"

        try:
            logger.debug("tool_executor.executing", tool=tool_name, args=str(args)[:200])
            result = await handler(**args)
            return result if isinstance(result, str) else str(result)
        except TypeError as exc:
            # Invalid arguments — return a helpful error message
            logger.warning("tool_executor.invalid_args", tool=tool_name, error=str(exc))
            return f"Tool error ({tool_name}): invalid arguments — {exc}"
        except Exception as exc:
            logger.warning("tool_executor.error", tool=tool_name, error=str(exc))
            return f"Tool error ({tool_name}): {exc}"

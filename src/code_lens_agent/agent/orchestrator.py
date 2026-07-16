"""Agent orchestrator: the main plan → act → observe → synthesize loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from code_lens_agent.agent.tool_executor import ToolExecutor
from code_lens_agent.agent.tools import AGENT_TOOLS
from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import AgentResult, AgentState, RepoSummary
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

# Locate prompts directory relative to this file
_PROMPTS_DIR = Path(__file__).parent.parent.parent.parent / "prompts"

# ---------------------------------------------------------------------------
# Response format templates — injected based on LLM-classified query intent
# ---------------------------------------------------------------------------
OUTPUT_FORMATS: dict[str, str] = {
    "diagram": """\
Produce a Mermaid diagram that shows the complete flow or architecture.

```mermaid
flowchart TD
    A[Entry point] --> B[Next step]
    ...
```

- Use `flowchart TD` for top-down flows, `flowchart LR` for left-to-right pipelines.
- Nodes = key functions / classes / components.  Label each with its name and (file:line).
- Edges = labeled with what triggers the connection: calls, returns, emits, imports, etc.
- After the diagram, write 2-3 sentences explaining what it shows.
- Still cite file:line for anything you mention in prose.""",

    "code": """\
Show the relevant implementation with precise citations.

- Lead with the key function or class and its location (file:line).
- Quote the most important code sections — not whole files, just the critical parts.
- For each quoted block explain in 1-2 sentences what it does and WHY.
- Note important edge cases, error paths, or configuration that affects behavior.
- Finish with a one-sentence summary of the overall approach.""",

    "list": """\
Return a focused, scannable answer — no long prose.

- Use a markdown table when showing file→role or key→value relationships.
- Use a bullet list for sequential steps or a set of items.
- Every item must include its file:line reference.
- One line per item — be concise.
- Do NOT use Overview / Flow / Key Business Rules / Gaps section headers.""",

    "brief": """\
Answer directly and concisely.

- 2-4 sentences maximum.
- Lead with the direct answer to the question.
- Include the single most important file:line citation.
- Do NOT use section headers or bullet lists.
- If the answer requires more detail, say so and offer to elaborate.""",

    "full": """\
**Overview** (2-3 sentences, plain language, no code)

**Flow / Architecture** (step-by-step with file:line citations for each step)

**Key Business Rules** (extracted from the code — the WHY, not just the WHAT — with citations)

**Key Files**
| File | Role |
|------|------|
| `path/to/file.py` | What it does |

**Gaps** (anything you could not trace — be honest)""",
}

_CLASSIFICATION_PROMPT = """\
Classify the best response format for a coding question. Reply with ONE word only.

Repository: {repo_name} | Language: {language}{framework_hint}

FORMAT RULES:
- diagram → user says "diagram", "flowchart", "mermaid", "visualize", "draw", "chart"
- code    → user says "show me the code", "implementation of", "what does X look like"
- list    → user wants enumeration: "list all", "what files", "what endpoints", "which classes"
- brief   → simple factual lookup: "what is X", "does it support Y", "which file has Z", "is X true/false"
- full    → deep explanation: "how does X work", "explain X", "walk me through", "why does", "how is X implemented", "what happens when"

EXAMPLES:
"can you make a mermaid diagram?" → diagram
"draw the architecture" → diagram
"show me the login code" → code
"what does the auth middleware look like?" → code
"what files handle authentication?" → list
"list all API endpoints" → list
"does Flask support blueprints?" → brief
"what is a context processor?" → brief
"which file defines the app factory?" → brief
"how does request dispatching work?" → full
"how does authentication flow work?" → full
"explain the middleware pipeline" → full
"walk me through the request lifecycle" → full
"why does Flask use application contexts?" → full
"what happens when a route is matched?" → full

Question: "{question}"
Format:"""


def _load_system_prompt() -> str:
    """Load the system prompt template from disk."""
    prompt_path = _PROMPTS_DIR / "system_prompt.md"
    if prompt_path.exists():
        return prompt_path.read_text()
    logger.warning("orchestrator.system_prompt_not_found", path=str(prompt_path))
    return (
        "You are a senior software engineer analyzing a codebase to answer questions. "
        "Use the provided tools to search, read, and navigate the code. "
        "Always cite specific file paths and line numbers in your answers."
    )


class AgentOrchestrator:
    """Runs the agentic plan → act → observe loop using Claude with tool-calling.

    The agent iterates by:
        1. Sending the user's question (and prior conversation) to the LLM.
        2. If the LLM calls tools, execute them and feed results back.
        3. Repeat until the LLM produces a text-only response (no tool calls)
           or the iteration limit is reached.
    """

    def __init__(
        self,
        settings: Settings,
        kb,
        scope: Optional[str] = None,
    ) -> None:
        """
        Args:
            settings: Application settings including API keys and limits.
            kb: KnowledgeBase instance loaded from disk.
            scope: Optional directory prefix to restrict all tool searches.
        """
        self.settings = settings
        self.kb = kb
        self.scope = scope
        self.executor = ToolExecutor(kb, scope=scope)
        self._provider = self._build_provider()
        self._system_prompt_template = _load_system_prompt()

    def _build_provider(self):
        """Instantiate the appropriate LLM provider based on settings."""
        provider = self.settings.llm_provider

        if provider == "openai":
            from code_lens_agent.llm.openai_provider import OpenAIProvider
            return OpenAIProvider(self.settings)

        if provider == "google":
            from code_lens_agent.llm.google_provider import GoogleProvider
            return GoogleProvider(self.settings)

        if provider == "bedrock":
            from code_lens_agent.llm.bedrock_provider import BedrockProvider
            return BedrockProvider(self.settings)

        # Default: Anthropic
        from code_lens_agent.llm.anthropic_provider import AnthropicProvider
        return AnthropicProvider(self.settings)

    async def _classify_query(self, question: str, repo_summary: RepoSummary) -> str:
        """Use the planning model to classify the query into a response format.

        Returns one of: diagram | code | list | brief | full
        Falls back to "full" on any error.
        """
        framework_hint = f" | Framework: {repo_summary.framework}" if repo_summary.framework else ""
        prompt = _CLASSIFICATION_PROMPT.format(
            repo_name=repo_summary.name,
            language=repo_summary.primary_language,
            framework_hint=framework_hint,
            question=question,
        )
        try:
            # Use the cheaper planning model for classification
            saved_model = self.settings.llm_model
            self.settings.llm_model = self.settings.planning_model
            result = await self._provider.complete(
                system="You are a query classifier. Reply with exactly one word.",
                messages=[{"role": "user", "content": prompt}],
                tools=None,
                max_tokens=10,
                temperature=0.0,
            )
            self.settings.llm_model = saved_model

            # Extract the single-word response
            raw = ""
            for block in result.content:
                if hasattr(block, "text"):
                    raw = block.text.strip().lower()
                    break
                if isinstance(block, str):
                    raw = block.strip().lower()
                    break

            detected = raw.split()[0] if raw else "full"
            if detected not in OUTPUT_FORMATS:
                detected = "full"

            # Safety override: unmistakable "how does / explain / why / file questions" → full
            q_lower = question.lower()
            full_triggers = ("how does", "how do", "how is", "how are", "explain",
                             "walk me through", "why does", "why is", "what happens when",
                             "what's happening", "whats happening", "what is happening",
                             "what does this file", "explain this file", "what does this do")
            if detected in ("brief", "list") and any(q_lower.startswith(t) or f" {t}" in q_lower for t in full_triggers):
                detected = "full"
                logger.info("orchestrator.classify_override", reason="full_trigger_keyword")

            logger.info("orchestrator.query_classified", format=detected, question=question[:60])
            return detected

        except Exception as exc:
            logger.warning("orchestrator.classify_failed", error=str(exc))
            return "full"

    def _build_system_prompt(self, repo_summary: RepoSummary, output_format: str = "full") -> str:
        """Inject repository metadata and the chosen output format template."""
        repo_context_lines = [
            f"**Repository:** {repo_summary.name} ({repo_summary.url})",
            f"**Primary language:** {repo_summary.primary_language}",
        ]
        if repo_summary.framework:
            repo_context_lines.append(f"**Framework:** {repo_summary.framework}")
        if repo_summary.tech_stack:
            repo_context_lines.append(f"**Tech stack:** {', '.join(repo_summary.tech_stack)}")
        if repo_summary.architecture_summary:
            repo_context_lines.append(f"\n{repo_summary.architecture_summary}")
        if repo_summary.entry_points:
            repo_context_lines.append(
                f"**Entry points:** {', '.join(repo_summary.entry_points[:5])}"
            )

        # Directory map: group chunks by top-level directory with counts
        try:
            dir_map = self._build_directory_map()
            if dir_map:
                repo_context_lines.append("\n**Directory map** (dir → chunk count):")
                for d, count in dir_map:
                    repo_context_lines.append(f"  {d}/  ({count} chunks)")
        except Exception:
            pass

        # Top symbols by graph centrality — the most-connected functions
        try:
            top_symbols = self._get_top_symbols()
            if top_symbols:
                repo_context_lines.append("\n**Key symbols** (most connected):")
                repo_context_lines.append("  " + ", ".join(top_symbols))
        except Exception:
            pass

        # Per-directory summaries if available
        if repo_summary.directory_summaries:
            repo_context_lines.append("\n**Module summaries:**")
            for path, summary in list(repo_summary.directory_summaries.items())[:8]:
                repo_context_lines.append(f"  `{path}`: {summary}")

        if self.scope:
            repo_context_lines.append(
                f"\n**Scope:** Your search is restricted to: `{self.scope}`"
            )

        repo_context = "\n".join(repo_context_lines)
        format_template = OUTPUT_FORMATS.get(output_format, OUTPUT_FORMATS["full"])
        return (
            self._system_prompt_template
            .replace("{repo_summary}", repo_context)
            .replace("{output_format}", format_template)
        )

    def _build_directory_map(self) -> list[tuple[str, int]]:
        """Return top-level directories sorted by chunk count."""
        from collections import Counter
        counts: Counter = Counter()
        for chunk in self.kb.chunk_map.values():
            parts = chunk.file_path.split("/")
            top = parts[0] if len(parts) > 1 else "."
            counts[top] += 1
        return counts.most_common(12)

    def _get_top_symbols(self) -> list[str]:
        """Return the 15 most graph-central symbol names."""
        import networkx as nx
        graph = self.kb.graph
        if graph.number_of_nodes() == 0:
            return []
        centrality = nx.degree_centrality(graph)
        top = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:15]
        names = []
        for node_id, _ in top:
            data = graph.nodes.get(node_id, {})
            name = data.get("name") or node_id.split(":")[-1]
            if name and name not in names:
                names.append(name)
        return names[:15]

    def _detect_file_in_question(self, question: str) -> Optional[str]:
        """Return a filename mentioned in the question, if any.

        Matches patterns like 'LR.py', 'auth/service.ts', 'models.py'.
        """
        import re
        # Match bare filenames or relative paths with common extensions
        matches = re.findall(
            r'\b([\w./-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|rb|cpp|c|h|cs|swift|kt|sql|yaml|yml|toml|json|md))\b',
            question,
            re.IGNORECASE,
        )
        return matches[0] if matches else None

    async def _preflight_read_file(
        self, filename: str, messages: list[dict[str, Any]], state: AgentState
    ) -> None:
        """If a file is mentioned in the question, read it before the main loop.

        Injects the file content as a synthetic tool result so the agent
        starts with full context rather than having to discover the file.
        """
        import uuid
        # First, find the exact path via search_by_file_path
        find_result = await self.executor.execute(
            "search_by_file_path", {"pattern": filename}
        )
        state.tool_calls.append({"tool": "search_by_file_path", "args": {"pattern": filename},
                                  "result_size": len(find_result), "iteration": 0})

        # Extract the first matching path from the result
        import re
        paths = re.findall(r'[\w./-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|rb|cpp|c|h|cs|swift|kt)', find_result)
        target = paths[0] if paths else filename

        # Read the file
        read_result = await self.executor.execute("read_file", {"path": target})
        state.tool_calls.append({"tool": "read_file", "args": {"path": target},
                                  "result_size": len(read_result), "iteration": 0})

        # Inject as synthetic assistant tool call + result into the conversation
        tool_id = f"preflight_{uuid.uuid4().hex[:8]}"
        messages.append({
            "role": "assistant",
            "content": [
                type("Block", (), {"type": "tool_use", "id": tool_id,
                                   "name": "read_file", "input": {"path": target}})()
            ],
        })
        messages.append({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": read_result}],
        })
        logger.info("orchestrator.preflight_read", file=target, size=len(read_result))

    async def run(
        self,
        question: str,
        repo_summary: RepoSummary,
        conversation_history: Optional[list[dict[str, Any]]] = None,
    ) -> AgentResult:
        """Execute the agentic reasoning loop.

        Args:
            question: The user's natural language question.
            repo_summary: High-level metadata about the repository.
            conversation_history: Optional prior conversation for chat mode.

        Returns:
            AgentResult with the final answer, tool call log, and usage stats.
        """
        state = AgentState(max_iterations=self.settings.max_agent_iterations)

        # Classify query intent → pick the best response format
        output_format = await self._classify_query(question, repo_summary)
        system_prompt = self._build_system_prompt(repo_summary, output_format)

        # Build initial message list
        messages: list[dict[str, Any]] = []

        # Inject prior conversation history if provided (chat mode)
        if conversation_history:
            messages.extend(conversation_history)

        # Add the current question
        messages.append({"role": "user", "content": question})

        # Pre-flight: if a specific file is named in the question, read it first
        mentioned_file = self._detect_file_in_question(question)
        if mentioned_file:
            try:
                await self._preflight_read_file(mentioned_file, messages, state)
            except Exception as exc:
                logger.warning("orchestrator.preflight_failed", file=mentioned_file, error=str(exc))

        logger.info(
            "orchestrator.run_start",
            question=question[:80],
            scope=self.scope,
            max_iterations=state.max_iterations,
        )

        while not state.should_stop and state.iteration < state.max_iterations:
            state.iteration += 1
            logger.debug("orchestrator.iteration", n=state.iteration)

            try:
                result = await self._provider.complete(
                    system=system_prompt,
                    messages=messages,
                    tools=AGENT_TOOLS,
                    max_tokens=self.settings.response_token_budget,
                    temperature=0.0,
                )
            except Exception as exc:
                logger.error("orchestrator.llm_error", error=str(exc))
                raise

            # Accumulate token usage
            state.tokens_used += (
                result.usage.input_tokens + result.usage.output_tokens
            )

            # Append assistant response to conversation
            assistant_content = result.content
            messages.append({"role": "assistant", "content": assistant_content})

            # Identify tool-use blocks
            tool_use_blocks = [
                b for b in assistant_content
                if hasattr(b, "type") and b.type == "tool_use"
            ]

            if not tool_use_blocks:
                # Enforce a minimum number of real tool calls before accepting the answer.
                # Preflight calls (iteration 0) count toward the minimum.
                real_tool_calls = len(state.tool_calls)
                min_tools = 1
                if real_tool_calls < min_tools and state.iteration < state.max_iterations:
                    # Ask the agent to keep researching
                    logger.info(
                        "orchestrator.forcing_more_research",
                        tool_calls_so_far=real_tool_calls,
                        minimum=min_tools,
                    )
                    messages.append({
                        "role": "user",
                        "content": (
                            f"You have only used {real_tool_calls} tool call(s). "
                            f"Please use at least {min_tools} tools to verify your answer "
                            f"before writing your final response."
                        ),
                    })
                    continue

                # Agent has finished reasoning
                state.should_stop = True
                state.stop_reason = "agent_decided_done"
                logger.info(
                    "orchestrator.done",
                    iterations=state.iteration,
                    tokens=state.tokens_used,
                )
                break

            # Execute tool calls and collect results
            tool_results: list[dict[str, Any]] = []
            for tool_block in tool_use_blocks:
                tool_name = tool_block.name
                tool_args = tool_block.input if isinstance(tool_block.input, dict) else {}

                logger.debug("orchestrator.tool_call", tool=tool_name, args=str(tool_args)[:200])

                result_text = await self.executor.execute(tool_name, tool_args)

                # Truncate very long tool results to avoid blowing the context window
                max_result_chars = 8000
                if len(result_text) > max_result_chars:
                    result_text = result_text[:max_result_chars] + "\n...(truncated)"

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_block.id,
                        "content": result_text,
                    }
                )

                state.tool_calls.append(
                    {
                        "tool": tool_name,
                        "args": tool_args,
                        "result_size": len(result_text),
                        "iteration": state.iteration,
                    }
                )

            messages.append({"role": "user", "content": tool_results})

        # Handle max iterations reached without a final text answer
        if state.iteration >= state.max_iterations and not state.should_stop:
            state.stop_reason = "max_iterations"
            logger.warning("orchestrator.max_iterations_reached", iterations=state.iteration)

        final_answer = self._extract_final_answer(messages)

        # Force synthesis when:
        # - no text answer was found (max iterations hit while still using tools), OR
        # - the answer looks like planning/intent rather than a real answer
        hit_max = state.stop_reason == "max_iterations"
        if (self._is_non_answer(final_answer) or hit_max) and state.tool_calls:
            logger.info("orchestrator.forcing_synthesis", reason="non_answer_detected")
            try:
                format_template = OUTPUT_FORMATS.get(output_format, OUTPUT_FORMATS["full"])

                # Build a clean, tool-block-free prompt from the research history.
                # Passing the raw message history (with toolUse/toolResult blocks) to a
                # synthesis call with tools=None fails on Bedrock (requires toolConfig
                # whenever tool blocks are present). Building a fresh prompt avoids this.
                research_lines: list[str] = []
                tool_idx = 0
                for msg in messages:
                    role = msg.get("role")
                    content = msg.get("content", [])
                    if role == "assistant" and isinstance(content, list):
                        for block in content:
                            btype = getattr(block, "type", None) or (
                                block.get("type") if isinstance(block, dict) else None
                            )
                            if btype == "tool_use":
                                tool_idx += 1
                                name = getattr(block, "name", None) or (
                                    block.get("name", "") if isinstance(block, dict) else ""
                                )
                                args = getattr(block, "input", None) or (
                                    block.get("input", {}) if isinstance(block, dict) else {}
                                )
                                research_lines.append(f"[Tool {tool_idx}: {name} {args}]")
                    elif role == "user" and isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "tool_result":
                                result = str(block.get("content", ""))[:2000]
                                research_lines.append(f"Result:\n{result}")

                research_context = "\n".join(research_lines)
                synthesis_messages = [{
                    "role": "user",
                    "content": (
                        f"Research findings from codebase:\n\n{research_context}\n\n"
                        f"Based on the above research, answer this question: \"{question}\"\n\n"
                        f"Format:\n{format_template}\n\n"
                        f"Cite file:line for every claim. Answer directly — do not say what you will do."
                    ),
                }]
                synth_result = await self._provider.complete(
                    system=system_prompt,
                    messages=synthesis_messages,
                    tools=None,          # No tools — answer only
                    max_tokens=self.settings.response_token_budget,
                    temperature=0.0,
                )
                state.tokens_used += (
                    synth_result.usage.input_tokens + synth_result.usage.output_tokens
                )
                for block in synth_result.content:
                    text = getattr(block, "text", None) or (
                        block.get("text") if isinstance(block, dict) else None
                    )
                    if text and len(text.strip()) > 30:
                        final_answer = text.strip()
                        break
            except Exception as exc:
                logger.warning("orchestrator.forced_synthesis_failed", error=str(exc)[:400])

        return AgentResult(
            answer=final_answer or "I was unable to generate a complete answer. Please try rephrasing your question.",
            tool_calls=state.tool_calls,
            iterations=state.iteration,
            tokens_used=state.tokens_used,
            sources=self._extract_sources(state.tool_calls),
            response_format=output_format,
        )

    def _extract_final_answer(self, messages: list[dict[str, Any]]) -> str:
        """Extract the last text response from the assistant's messages.

        Iterates backwards through the message history to find the most
        recent assistant turn that contains a text block.
        """
        for msg in reversed(messages):
            if msg.get("role") != "assistant":
                continue

            content = msg.get("content", "")

            if isinstance(content, str) and content:
                return content

            if isinstance(content, list):
                text_parts: list[str] = []
                for block in content:
                    if hasattr(block, "type") and block.type == "text":
                        text = getattr(block, "text", "")
                        if text:
                            text_parts.append(text)
                    elif isinstance(block, dict) and block.get("type") == "text":
                        text = block.get("text", "")
                        if text:
                            text_parts.append(text)
                if text_parts:
                    return "\n\n".join(text_parts)

        return ""  # empty → _is_non_answer returns True → forces synthesis pass

    def _is_non_answer(self, text: str) -> bool:
        """Return True if the text looks like planning/intent rather than a real answer."""
        if not text or len(text.strip()) < 20:
            return True
        t = text.strip().lower()
        # Starts with planning language
        planning_prefixes = (
            "to answer", "i will", "i'll", "let me", "i need to",
            "i'm going to", "i would", "i should", "first, i",
            "to find", "to understand", "i can use",
        )
        if any(t.startswith(p) for p in planning_prefixes):
            return True
        # Very short responses for non-brief queries
        if len(text.strip()) < 80:
            return True
        return False

    def _extract_sources(self, tool_calls: list[dict]) -> list[dict[str, Any]]:
        """Extract file path citations from tool call arguments.

        Used to populate the 'sources' field in AgentResult for API responses.
        """
        sources: list[dict[str, Any]] = []
        seen: set[str] = set()

        for tc in tool_calls:
            args = tc.get("args", {})
            # read_file and get_file_summary have explicit 'path' arguments
            path = args.get("path")
            if path and path not in seen:
                seen.add(path)
                sources.append({"file": path, "tool": tc["tool"]})

        return sources

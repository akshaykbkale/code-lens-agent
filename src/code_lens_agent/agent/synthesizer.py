"""Response synthesis: format collected code context into structured answers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from code_lens_agent.models.schemas import RepoSummary, RetrievedChunk
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

# Locate the prompts directory relative to this file's package root
_PROMPTS_DIR = Path(__file__).parent.parent.parent.parent / "prompts"


class ResponseSynthesizer:
    """Formats retrieved code context into a prompt for the final synthesis pass.

    The synthesizer is optional — the main agent loop can produce the final
    answer inline during tool-calling.  This class is provided for use cases
    that prefer a dedicated synthesis step (e.g., streaming responses or
    two-stage pipelines).
    """

    def __init__(self, settings) -> None:
        self.settings = settings
        self.prompt_template = self._load_prompt()

    def _load_prompt(self) -> str:
        prompt_path = _PROMPTS_DIR / "synthesizer_prompt.md"
        if prompt_path.exists():
            return prompt_path.read_text()
        logger.warning("synthesizer.prompt_not_found", path=str(prompt_path))
        return ""

    def format_context(self, chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into a readable code context block.

        Each chunk is rendered as a fenced code block with its file path
        and line range as a header.

        Args:
            chunks: Scored RetrievedChunk objects.

        Returns:
            Markdown-formatted string suitable for inclusion in a prompt.
        """
        if not chunks:
            return "(No code context retrieved.)"

        parts: list[str] = []
        for rc in chunks:
            chunk = rc.chunk
            header = f"### {chunk.file_path}:{chunk.start_line}-{chunk.end_line}"
            if chunk.name:
                header += f"  ({chunk.chunk_type.value}: {chunk.name})"
            parts.append(
                f"{header}\n"
                f"```{chunk.language}\n"
                f"{chunk.content}\n"
                f"```"
            )
        return "\n\n".join(parts)

    def build_synthesis_prompt(
        self,
        question: str,
        repo_summary: RepoSummary,
        chunks: list[RetrievedChunk],
        tool_call_history: Optional[list[dict]] = None,
    ) -> str:
        """Build the final synthesis prompt by filling in the template.

        Args:
            question: The user's original question.
            repo_summary: Repository metadata.
            chunks: Retrieved code chunks.
            tool_call_history: Optional summary of tool calls made by the agent.

        Returns:
            Fully rendered synthesis prompt string.
        """
        if not self.prompt_template:
            # Inline fallback prompt if template file is missing
            return (
                f"Question: {question}\n\n"
                f"Repository: {repo_summary.name} ({repo_summary.url})\n\n"
                f"Code context:\n{self.format_context(chunks)}"
            )

        history_text = ""
        if tool_call_history:
            history_lines = [
                f"- {tc.get('tool', 'unknown')}({tc.get('args', {})})"
                for tc in tool_call_history[-10:]
            ]
            history_text = "\n".join(history_lines)

        repo_context = (
            f"**{repo_summary.name}** ({repo_summary.url})\n"
            f"Primary language: {repo_summary.primary_language}\n"
            f"Framework: {repo_summary.framework or 'unknown'}\n"
            f"{repo_summary.architecture_summary}"
        )

        return (
            self.prompt_template
            .replace("{repo_summary}", repo_context)
            .replace("{retrieved_code_with_file_paths_and_line_numbers}", self.format_context(chunks))
            .replace("{tool_call_history_summary}", history_text)
            .replace("{question}", question)
        )

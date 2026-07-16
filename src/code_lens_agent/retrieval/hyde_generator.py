"""HyDE: Hypothetical Document Embeddings for improved retrieval."""
from __future__ import annotations
from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import RepoSummary
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class HyDEGenerator:
    """Generate hypothetical code snippets and embed them for better retrieval."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._provider = None
        self._embedder = None

    def _get_provider(self):
        if self._provider is None:
            saved = self.settings.llm_model
            self.settings.llm_model = self.settings.hyde_model or self.settings.llm_model
            llm_provider = self.settings.llm_provider
            if llm_provider == "google":
                from code_lens_agent.llm.google_provider import GoogleProvider
                self._provider = GoogleProvider(self.settings)
            elif llm_provider == "openai":
                from code_lens_agent.llm.openai_provider import OpenAIProvider
                self._provider = OpenAIProvider(self.settings)
            else:
                from code_lens_agent.llm.anthropic_provider import AnthropicProvider
                self._provider = AnthropicProvider(self.settings)
            self.settings.llm_model = saved
        return self._provider

    def _get_embedder(self):
        if self._embedder is None:
            from code_lens_agent.indexer.embedder import Embedder
            self._embedder = Embedder(self.settings)
        return self._embedder

    async def generate_hyde_embedding(
        self, query: str, repo_summary: RepoSummary
    ) -> list[float] | None:
        """Generate a hypothetical code snippet and return its embedding."""
        try:
            provider = self._get_provider()
            prompt = (
                f"You are a developer working on a {repo_summary.primary_language} project"
                + (f" using {repo_summary.framework}" if repo_summary.framework else "")
                + f'.\n\nThe user is asking: "{query}"\n\n'
                "Write a SHORT realistic code snippet (10-20 lines) that would be "
                "the actual implementation answering this question. Use realistic "
                "function/variable names and include business logic comments.\n\n"
                "Output ONLY the code, no explanation."
            )
            result = await provider.complete(
                system="You write realistic code snippets.",
                messages=[{"role": "user", "content": prompt}],
                tools=None,
                max_tokens=300,
                temperature=0.3,
            )
            hypothetical_code = ""
            for block in result.content:
                text = getattr(block, "text", None) or (
                    block.get("text") if isinstance(block, dict) else None
                )
                if text:
                    hypothetical_code = text.strip()
                    break

            if not hypothetical_code:
                return None

            embedder = self._get_embedder()
            return await embedder.embed_query(hypothetical_code)

        except Exception as exc:
            logger.warning("hyde.failed", error=str(exc)[:100])
            return None

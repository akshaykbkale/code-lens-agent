from __future__ import annotations


class CodeAgentError(Exception):
    """Base exception for all code-lens-agent errors."""


class IndexError(CodeAgentError):
    """Raised when indexing fails."""


class RepoTooLargeError(IndexError):
    """Raised when a repository exceeds the configured size limit."""


class UnsupportedLanguageError(IndexError):
    """Raised when a language has no supported parser."""


class EmbeddingError(CodeAgentError):
    """Raised when embedding generation fails."""


class LLMError(CodeAgentError):
    """Raised when an LLM call fails."""


class RetrievalError(CodeAgentError):
    """Raised when retrieval fails."""


class ToolError(CodeAgentError):
    """Raised when an agent tool call fails."""


class RepoNotIndexedError(CodeAgentError):
    """Raised when a query is attempted on a repo that has not been indexed."""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ChunkType(str, Enum):
    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    MODULE = "module"
    CONFIG = "config"
    SCHEMA = "schema"
    TEST = "test"
    DOCUMENTATION = "documentation"
    UNKNOWN = "unknown"


class ChunkLevel(str, Enum):
    FILE = "file"
    CLASS = "class"
    FUNCTION = "function"
    BLOCK = "block"


class CodeChunk(BaseModel):
    """A semantically meaningful unit of code extracted from the repo."""

    id: str = Field(description="Unique ID: '{file_path}:{start_line}:{end_line}'")
    file_path: str = Field(description="Relative path from repo root")
    language: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content: str
    chunk_type: ChunkType = ChunkType.UNKNOWN
    name: Optional[str] = None  # Symbol name
    parent_name: Optional[str] = None  # Enclosing class/module
    signature: Optional[str] = None  # Function signature
    docstring: Optional[str] = None  # Leading comment/docstring
    imports: list[str] = Field(default_factory=list)
    exports: list[str] = Field(default_factory=list)
    decorators: list[str] = Field(default_factory=list)
    token_count: int = 0
    content_hash: str = ""  # For cache invalidation

    # Contextual retrieval
    context_blurb: str = ""
    summary_text: str = ""
    signature_text: str = ""

    # Parent-child linking
    level: str = "function"          # ChunkLevel value
    parent_chunk_id: Optional[str] = None
    child_chunk_ids: list[str] = Field(default_factory=list)

    @property
    def embedding_text(self) -> str:
        """Composite text optimized for embedding quality."""
        parts = []
        if self.context_blurb:
            parts.append(self.context_blurb)
            parts.append("")
        parts.append(f"File: {self.file_path}")
        if self.name:
            parts.append(f"{self.chunk_type.value}: {self.name}")
        if self.signature:
            parts.append(f"Signature: {self.signature}")
        if self.docstring:
            parts.append(f"Description: {self.docstring}")
        parts.append(self.content)
        return "\n".join(parts)


class SummaryLevel(str, Enum):
    REPO = "repo"
    DIRECTORY = "directory"
    FILE = "file"
    SYMBOL = "symbol"


class SummaryNode(BaseModel):
    id: str
    level: SummaryLevel
    path: str
    name: str
    summary: str
    parent_id: Optional[str] = None
    child_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    token_count: int = 0


class QueryType(str, Enum):
    FLOW = "flow"
    ARCHITECTURE = "architecture"
    REFERENCE = "reference"
    BUSINESS_LOGIC = "business_logic"
    DEBUG = "debug"
    DATA_MODEL = "data_model"
    INTEGRATION = "integration"
    GENERAL = "general"


class QueryPlan(BaseModel):
    query_type: QueryType
    search_strategies: list[str]
    initial_queries: list[str]
    grep_patterns: list[str] = Field(default_factory=list)
    target_directories: list[str] = Field(default_factory=list)
    use_hyde: bool = False
    search_summary_levels: list[str] = Field(default_factory=list)


class EdgeType(str, Enum):
    CALLS = "calls"
    IMPORTS = "imports"
    EXTENDS = "extends"
    IMPLEMENTS = "implements"
    USES = "uses"
    EXPORTS = "exports"
    OVERRIDES = "overrides"


class SymbolNode(BaseModel):
    """A named symbol in the codebase (function, class, variable, etc.)."""

    id: str = Field(description="Unique: '{file_path}:{name}'")
    name: str
    qualified_name: str  # e.g., "UserService.authenticate"
    file_path: str
    line_number: int
    symbol_type: str  # function, method, class, interface, variable, type
    chunk_id: str  # Links to the CodeChunk containing this symbol


class SymbolEdge(BaseModel):
    """A directed relationship between two symbols."""

    source_id: str
    target_id: str
    edge_type: EdgeType
    file_path: str
    line_number: int


class RetrievedChunk(BaseModel):
    """A code chunk with retrieval metadata."""

    chunk: CodeChunk
    score: float
    source: str  # "semantic", "keyword", "graph", "path"
    expanded_from_parent: bool = False


class RepoSummary(BaseModel):
    """High-level summary of the repository."""

    name: str
    url: str
    primary_language: str
    languages: dict[str, float]  # language -> percentage
    framework: Optional[str] = None
    tech_stack: list[str] = Field(default_factory=list)
    architecture_summary: str = ""
    directory_summaries: dict[str, str] = Field(default_factory=dict)
    entry_points: list[str] = Field(default_factory=list)
    total_files: int = 0
    total_chunks: int = 0
    total_symbols: int = 0


class AgentState(BaseModel):
    """Tracks the agent's progress through the reasoning loop."""

    iteration: int = 0
    max_iterations: int = 8
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    tokens_used: int = 0
    token_budget: int = 12_000
    should_stop: bool = False
    stop_reason: Optional[str] = None


class AgentResult(BaseModel):
    """The result of an agent run."""

    answer: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    iterations: int = 0
    tokens_used: int = 0
    sources: list[dict[str, Any]] = Field(default_factory=list)
    response_format: str = "full"  # diagram | code | list | brief | full


class IndexResult(BaseModel):
    """Summary of a completed indexing run."""

    repo_url: str
    total_files: int
    total_chunks: int
    total_symbols: int
    total_edges: int


class Usage(BaseModel):
    """Token usage from an LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CompletionResult(BaseModel):
    """Result from an LLM completion call."""

    content: Any  # Raw content blocks from the provider
    usage: Usage
    stop_reason: Optional[str] = None


class IndexManifest(BaseModel):
    """Tracks what was indexed and when — the source of truth for 'is this repo indexed?'"""

    # Identity
    repo_url: str  # https://github.com/acme/ecommerce-api
    repo_slug: str  # github.com_acme_ecommerce-api
    branch: str  # main
    commit_sha: str  # abc123def... (HEAD at index time)

    # Timestamps
    indexed_at: datetime  # When indexing completed
    index_duration_seconds: float  # How long indexing took

    # Stats
    total_files: int
    total_chunks: int
    total_symbols: int
    total_edges: int
    languages: dict[str, float]  # {python: 0.65, typescript: 0.30, ...}
    framework: Optional[str] = None  # "fastapi", "nextjs", "django", etc.

    # Versions (for cache invalidation on agent upgrades)
    agent_version: str  # "0.1.0"
    embedding_model: str  # "voyage-code-3"
    chunker_version: str  # "v2" — bump when chunking logic changes

    # Status
    status: Literal["ready", "indexing", "failed", "stale"]
    error: Optional[str] = None  # If status == "failed"

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    # --- LLM Provider ---
    llm_provider: Literal["anthropic", "openai", "google", "litellm", "bedrock"] = "anthropic"
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    llm_model: str = "claude-sonnet-4-20250514"
    llm_base_url: Optional[str] = None  # For OpenAI-compatible providers
    planning_model: str = "gemini-2.0-flash"  # Cheaper model for planning

    # --- Embedding Provider ---
    embedding_provider: Literal["voyage", "openai", "jina", "local"] = "voyage"
    voyage_api_key: Optional[str] = None
    embedding_model: str = "voyage-code-3"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Reranker ---
    reranker_provider: Literal["cohere", "flashrank", "none"] = "cohere"
    cohere_api_key: Optional[str] = None

    # --- AWS Bedrock ---
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_session_token: Optional[str] = None
    aws_region: str = "us-east-1"

    # --- Agent Settings ---
    max_agent_iterations: int = 8
    max_tool_calls_per_iteration: int = 3
    code_context_token_budget: int = 12_000
    response_token_budget: int = 4_000

    # --- Retrieval Settings ---
    semantic_search_top_k: int = 20
    keyword_search_top_k: int = 20
    reranker_top_k: int = 30
    graph_expansion_hops: int = 1
    final_context_max_chunks: int = 25

    # --- Storage ---
    data_dir: str = Field(default="~/.code-lens-agent")
    cache_dir: str = Field(default="~/.code-lens-agent/cache")

    # --- Indexing ---
    max_repo_size_mb: int = 500
    max_file_count: int = 10_000
    chunk_target_tokens: int = 500  # Target chunk size
    chunk_max_tokens: int = 1_500  # Max chunk size
    chunk_min_tokens: int = 50  # Min chunk size (merge below this)
    embedding_batch_size: int = 100
    max_concurrent_embeddings: int = 5

    # --- Rate Limiting ---
    embedding_rate_limit_rpm: int = 300
    llm_rate_limit_rpm: int = 60

    # --- Branch ---
    default_branch: str = "main"

    # Contextual retrieval (technique 1)
    enable_contextual_retrieval: bool = False   # disabled by default (costs API calls)
    context_enrichment_model: str = ""          # empty = use llm_model
    context_enrichment_batch_size: int = 20

    # Multi-representation indexing (technique 2)
    enable_multi_representation: bool = False   # disabled by default

    # Hierarchical summaries (technique 3)
    enable_hierarchical_summaries: bool = False

    # HyDE (technique 4)
    enable_hyde: bool = True                    # enabled — zero index cost
    hyde_model: str = ""                        # empty = use llm_model

    # Parent-child linking (technique 5)
    enable_parent_expansion: bool = True
    parent_expansion_token_budget: int = 3_000

    # Framework-aware chunking (technique 6)
    enable_framework_chunking: bool = True

    # Query classification (technique 8)
    enable_query_classification: bool = True

    model_config = {"env_file": ".env", "env_prefix": "CODE_AGENT_"}

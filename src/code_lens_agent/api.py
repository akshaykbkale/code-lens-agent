"""FastAPI web server for the code understanding agent."""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, AsyncIterator, Optional
from urllib.parse import urlparse

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Code Understanding Agent",
    description=(
        "AI-powered code understanding agent. "
        "Index a repository once with POST /api/index, then ask questions with POST /api/ask."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class IndexRequest(BaseModel):
    repo_url: str
    branch: str = "main"
    llm: Optional[LLMConfig] = None
    embedding: Optional[EmbeddingConfig] = None
    reranker: Optional[RerankerConfig] = None


class IndexResponse(BaseModel):
    status: str  # "indexed" | "already_indexed" | "indexing_failed"
    repo_slug: str
    total_files: int = 0
    total_chunks: int = 0
    total_symbols: int = 0
    services: list[dict[str, Any]] = []
    error: Optional[str] = None


class LLMConfig(BaseModel):
    """LLM provider config sent from the UI settings."""
    provider: str            # google | anthropic | openai | ollama | bedrock
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None  # For Ollama / OpenAI-compatible endpoints
    # AWS Bedrock
    aws_secret_key: Optional[str] = None
    aws_region: Optional[str] = None
    aws_session_token: Optional[str] = None


class EmbeddingConfig(BaseModel):
    """Embedding provider config sent from the UI settings."""
    provider: str            # voyage | openai | local
    model: str
    api_key: Optional[str] = None


class RerankerConfig(BaseModel):
    """Reranker config sent from the UI settings."""
    provider: str            # cohere | flashrank | none
    api_key: Optional[str] = None


class AskRequest(BaseModel):
    repo: str  # Short name, slug, or full URL
    question: str
    scope: Optional[str] = None
    refresh: bool = False
    llm: Optional[LLMConfig] = None        # UI-selected provider; overrides .env defaults
    embedding: Optional[EmbeddingConfig] = None
    reranker: Optional[RerankerConfig] = None


class AskResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    iterations: int = 0
    tokens_used: int = 0
    scope_used: Optional[str] = None


class RepoListItem(BaseModel):
    repo_url: str
    repo_slug: str
    branch: str
    status: str
    total_chunks: int
    total_symbols: int
    total_files: int
    indexed_at: str
    framework: Optional[str] = None
    languages: dict[str, float] = {}


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _apply_llm_config(settings, llm: Optional[LLMConfig]) -> None:
    """Override settings with provider config from the UI request."""
    if not llm:
        return
    provider = llm.provider.lower()
    # "ollama" is just openai-compatible with a custom base_url
    if provider == "ollama":
        settings.llm_provider = "openai"
        settings.openai_api_key = llm.api_key or "ollama"
        base = (llm.base_url or "http://localhost:11434").rstrip("/")
        if not base.endswith("/v1"):
            base = base + "/v1"
        settings.llm_base_url = base
    elif provider == "google":
        settings.llm_provider = "google"
        if llm.api_key:
            settings.google_api_key = llm.api_key
    elif provider == "anthropic":
        settings.llm_provider = "anthropic"
        if llm.api_key:
            settings.anthropic_api_key = llm.api_key
    elif provider == "openai":
        settings.llm_provider = "openai"
        if llm.api_key:
            settings.openai_api_key = llm.api_key
        if llm.base_url:
            settings.llm_base_url = llm.base_url
    elif provider == "bedrock":
        settings.llm_provider = "bedrock"
        if llm.api_key:
            settings.aws_access_key_id = llm.api_key
        if llm.aws_secret_key:
            settings.aws_secret_access_key = llm.aws_secret_key
        if llm.aws_region:
            settings.aws_region = llm.aws_region
        if llm.aws_session_token:
            settings.aws_session_token = llm.aws_session_token
    settings.llm_model = llm.model
    settings.planning_model = llm.model  # use same model for classification


def _clean_error(exc: Exception) -> str:
    """Convert a raw provider exception into a short, readable message."""
    raw = str(exc)

    # Google / gRPC quota / rate-limit
    if "RESOURCE_EXHAUSTED" in raw or "429" in raw:
        return "Rate limit reached (429). The provider quota is exhausted — wait a moment or switch to a different model."

    # Auth failures
    if "UNAUTHENTICATED" in raw or "401" in raw or "invalid_api_key" in raw.lower() or "api_key" in raw.lower():
        return "Invalid API key (401). Check your provider API key in Settings."

    # Permission / billing
    if "PERMISSION_DENIED" in raw or "403" in raw:
        return "Permission denied (403). Your API key may not have access to this model, or billing is not enabled."

    # Not found / wrong model
    if "NOT_FOUND" in raw or "404" in raw or "model_not_found" in raw.lower():
        return "Model not found (404). The selected model may not exist or has been renamed — check your model ID in Settings."

    # Connection errors
    if "Connection" in raw or "connect" in raw.lower() or "refused" in raw.lower():
        return "Could not connect to the provider. Check your network or base URL."

    # Timeout
    if "timeout" in raw.lower() or "timed out" in raw.lower():
        return "Request timed out. The provider took too long to respond."

    # Try to extract 'message' field from JSON-like error string
    import re
    m = re.search(r"'message':\s*'([^']{10,300})'", raw)
    if m:
        return m.group(1).rstrip(".")

    # Fallback: first 200 chars, stripped of Python dict noise
    return raw[:200]


def _apply_embedding_config(settings, embedding: Optional[EmbeddingConfig]) -> None:
    """Override embedding settings from the UI request."""
    if not embedding:
        return
    provider = embedding.provider.lower()
    settings.embedding_provider = provider
    settings.embedding_model = embedding.model
    if provider == "voyage" and embedding.api_key:
        settings.voyage_api_key = embedding.api_key
    elif provider == "openai" and embedding.api_key:
        settings.openai_api_key = embedding.api_key
    elif provider == "local":
        settings.local_embedding_model = embedding.model


def _apply_reranker_config(settings, reranker: Optional[RerankerConfig]) -> None:
    """Override reranker settings from the UI request."""
    if not reranker:
        return
    settings.reranker_provider = reranker.provider.lower()
    if reranker.provider == "cohere" and reranker.api_key:
        settings.cohere_api_key = reranker.api_key


def _resolve_scope(scope: str, kb) -> Optional[str]:
    """Resolve a user-supplied scope string to a concrete directory path."""
    scope_lower = scope.lower().strip().strip("/")

    for svc in kb.services.get("services", []):
        if scope_lower == svc.get("name", "").lower():
            return svc["root_path"]
        if scope_lower == svc.get("root_path", "").lower():
            return svc["root_path"]

    matching = [c for c in kb.chunk_map.values() if scope_lower in c.file_path.lower()]
    if matching:
        paths = [c.file_path for c in matching]
        common = os.path.commonpath(paths) if len(paths) > 1 else os.path.dirname(paths[0])
        return common if common else scope

    return None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/index", response_model=IndexResponse)
async def index_endpoint(request: IndexRequest) -> IndexResponse:
    """Index a repository.

    If the repository is already indexed and up to date, returns immediately
    with status "already_indexed".  Otherwise runs the full indexing pipeline.

    This endpoint is synchronous (blocks until indexing completes).  For
    background indexing use POST /api/index/async (not yet implemented).
    """
    from code_lens_agent.config import Settings
    from code_lens_agent.indexer.pipeline import index_repository
    from code_lens_agent.storage.index_registry import IndexRegistry
    from code_lens_agent.storage.knowledge_base import KnowledgeBase

    settings = Settings(default_branch=request.branch)
    _apply_llm_config(settings, request.llm)
    _apply_embedding_config(settings, request.embedding)
    _apply_reranker_config(settings, request.reranker)
    registry = IndexRegistry(settings)

    # Fast path: already indexed
    if registry.is_indexed(request.repo_url):
        manifest = registry.load_manifest(request.repo_url)
        kb = KnowledgeBase(registry.index_dir(request.repo_url))
        return IndexResponse(
            status="already_indexed",
            repo_slug=manifest.repo_slug,
            total_files=manifest.total_files,
            total_chunks=manifest.total_chunks,
            total_symbols=manifest.total_symbols,
            services=kb.services.get("services", []),
        )

    try:
        manifest = await index_repository(request.repo_url, settings)
        kb = KnowledgeBase(registry.index_dir(request.repo_url))
        return IndexResponse(
            status="indexed",
            repo_slug=manifest.repo_slug,
            total_files=manifest.total_files,
            total_chunks=manifest.total_chunks,
            total_symbols=manifest.total_symbols,
            services=kb.services.get("services", []),
        )
    except Exception as exc:
        logger.error("api.index_failed", repo=request.repo_url, error=str(exc))
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}")


@app.post("/api/ask", response_model=AskResponse)
async def ask_endpoint(request: AskRequest) -> AskResponse:
    """Ask a question about an indexed repository.

    The repository must be indexed first via POST /api/index.  Returns a
    structured answer with file citations, tool call log, and token usage.
    """
    from code_lens_agent.agent.orchestrator import AgentOrchestrator
    from code_lens_agent.config import Settings
    from code_lens_agent.indexer.pipeline import incremental_reindex
    from code_lens_agent.indexer.git_cloner import get_remote_head_sha
    from code_lens_agent.storage.index_registry import IndexRegistry
    from code_lens_agent.storage.knowledge_base import KnowledgeBase

    settings = Settings()
    _apply_llm_config(settings, request.llm)
    _apply_embedding_config(settings, request.embedding)
    _apply_reranker_config(settings, request.reranker)
    registry = IndexRegistry(settings)

    manifest = registry.find_repo(request.repo)
    if manifest is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Repository '{request.repo}' is not indexed. "
                f"POST /api/index first."
            ),
        )

    # Optional refresh
    if request.refresh:
        try:
            remote_sha = await get_remote_head_sha(manifest.repo_url)
            if registry.needs_refresh(manifest.repo_url, remote_sha):
                manifest = await incremental_reindex(manifest.repo_url, settings)
        except Exception as exc:
            logger.warning("api.refresh_failed", error=str(exc))

    kb = KnowledgeBase(registry.index_dir(manifest.repo_url), settings=settings)
    resolved_scope = _resolve_scope(request.scope, kb) if request.scope else None

    agent = AgentOrchestrator(settings, kb, scope=resolved_scope)

    try:
        result = await agent.run(request.question, kb.repo_summary)
    except Exception as exc:
        logger.error("api.ask_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=_clean_error(exc))

    return AskResponse(
        answer=result.answer,
        sources=result.sources,
        tool_calls=result.tool_calls,
        iterations=result.iterations,
        tokens_used=result.tokens_used,
        scope_used=resolved_scope,
    )


@app.get("/api/repos", response_model=list[RepoListItem])
async def list_repos() -> list[RepoListItem]:
    """List all indexed repositories with their metadata."""
    from code_lens_agent.config import Settings
    from code_lens_agent.storage.index_registry import IndexRegistry

    registry = IndexRegistry(Settings())
    manifests = registry.list_indexed_repos()

    return [
        RepoListItem(
            repo_url=m.repo_url,
            repo_slug=m.repo_slug,
            branch=m.branch,
            status=m.status,
            total_chunks=m.total_chunks,
            total_symbols=m.total_symbols,
            total_files=m.total_files,
            indexed_at=m.indexed_at.isoformat(),
            framework=m.framework,
            languages=m.languages,
        )
        for m in sorted(manifests, key=lambda x: x.indexed_at, reverse=True)
    ]


@app.get("/api/repos/{repo_slug}/services")
async def get_services(repo_slug: str) -> dict:
    """Return the auto-detected service map for a repository."""
    from code_lens_agent.config import Settings
    from code_lens_agent.storage.index_registry import IndexRegistry
    from code_lens_agent.storage.knowledge_base import KnowledgeBase

    registry = IndexRegistry(Settings())
    manifest = registry.find_repo(repo_slug)
    if not manifest:
        raise HTTPException(status_code=404, detail="Repository not found")

    kb = KnowledgeBase(registry.index_dir(manifest.repo_url))
    return kb.services


class TestProviderRequest(BaseModel):
    provider: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: str


@app.post("/api/test-provider")
async def test_provider(request: TestProviderRequest) -> dict:
    """Test connectivity and latency for a provider configuration."""
    start = time.time()
    try:
        if request.provider == "ollama":
            import httpx
            base = (request.base_url or "http://localhost:11434").rstrip("/")
            async with httpx.AsyncClient(timeout=5) as client:
                res = await client.get(f"{base}/api/tags")
                res.raise_for_status()
            return {"success": True, "latency_ms": int((time.time() - start) * 1000)}

        if request.provider in ("openai", "deepseek", "groq", "lmstudio", "custom"):
            from openai import AsyncOpenAI
            client = AsyncOpenAI(
                api_key=request.api_key or "ollama",
                base_url=request.base_url,
            )
            await client.chat.completions.create(
                model=request.model,
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=5,
            )
            return {"success": True, "latency_ms": int((time.time() - start) * 1000)}

        if request.provider == "anthropic":
            import anthropic
            client = anthropic.AsyncAnthropic(api_key=request.api_key)
            await client.messages.create(
                model=request.model,
                max_tokens=5,
                messages=[{"role": "user", "content": "Hi"}],
            )
            return {"success": True, "latency_ms": int((time.time() - start) * 1000)}

        if request.provider == "google":
            from google import genai
            client = genai.Client(api_key=request.api_key)
            client.models.generate_content(model=request.model, contents="Hi")
            return {"success": True, "latency_ms": int((time.time() - start) * 1000)}

        return {"success": False, "error": f"Unknown provider: {request.provider}"}

    except Exception as exc:
        return {"success": False, "error": str(exc)[:200], "latency_ms": int((time.time() - start) * 1000)}


class StreamAskRequest(BaseModel):
    repo: str
    question: str
    scope: Optional[str] = None
    llm: Optional[LLMConfig] = None
    embedding: Optional[EmbeddingConfig] = None
    reranker: Optional[RerankerConfig] = None


async def _stream_agent(
    repo: str,
    question: str,
    scope: Optional[str],
    llm: Optional[LLMConfig] = None,
    embedding: Optional[EmbeddingConfig] = None,
    reranker: Optional[RerankerConfig] = None,
) -> AsyncIterator[str]:
    """Run the agent and yield SSE events."""

    def _sse(event_type: str, data: dict) -> str:
        return f"data: {json.dumps({'type': event_type, **data})}\n\n"

    from code_lens_agent.config import Settings
    from code_lens_agent.storage.index_registry import IndexRegistry
    from code_lens_agent.storage.knowledge_base import KnowledgeBase
    from code_lens_agent.agent.orchestrator import AgentOrchestrator

    settings = Settings()
    _apply_llm_config(settings, llm)
    _apply_embedding_config(settings, embedding)
    _apply_reranker_config(settings, reranker)
    registry = IndexRegistry(settings)
    manifest = registry.find_repo(repo)

    if manifest is None:
        yield _sse("error", {"message": f"Repository '{repo}' is not indexed."})
        return

    kb = KnowledgeBase(registry.index_dir(manifest.repo_url), settings=settings)
    resolved_scope = _resolve_scope(scope, kb) if scope else None

    # Patch the orchestrator to emit events via a queue
    event_queue: asyncio.Queue[Optional[dict]] = asyncio.Queue()

    agent = AgentOrchestrator(settings, kb, scope=resolved_scope)

    # Monkey-patch tool execution to emit thinking events
    original_execute = agent.executor.execute

    step_counter = [0]

    async def patched_execute(tool_name: str, args: dict) -> str:
        step_counter[0] += 1
        await event_queue.put({
            "type": "thinking_start",
            "step": step_counter[0],
            "action": tool_name,
            "query": args.get("query", args.get("pattern", args.get("path", ""))),
        })
        result = await original_execute(tool_name, args)
        lines = result.strip().split("\n")
        summary = f"{len(lines)} line{'s' if len(lines) != 1 else ''} returned"
        await event_queue.put({
            "type": "thinking_step",
            "step": step_counter[0],
            "action": tool_name,
            "result_summary": summary,
        })
        return result

    agent.executor.execute = patched_execute  # type: ignore

    # Run agent in background task, put None sentinel when done
    async def run_agent():
        try:
            result = await agent.run(question, kb.repo_summary)
            await event_queue.put({"type": "answer_start"})
            # Stream answer word-by-word for a typewriter effect
            words = result.answer.split(" ")
            for i, word in enumerate(words):
                chunk = word + (" " if i < len(words) - 1 else "")
                await event_queue.put({"type": "answer_token", "token": chunk})
                if i % 10 == 0:
                    await asyncio.sleep(0)  # yield to event loop occasionally
            await event_queue.put({
                "type": "answer_done",
                "iterations": result.iterations,
                "tokens_used": result.tokens_used,
                "response_format": result.response_format,
            })
        except Exception as exc:
            await event_queue.put({"type": "error", "message": _clean_error(exc)})
        finally:
            await event_queue.put(None)  # sentinel

    task = asyncio.create_task(run_agent())

    # Heartbeat task: keeps the SSE connection alive during long LLM calls
    # (Bedrock iterations without tool use can take 30-40s each; 3 in a row
    # would silently exceed the 120s wait_for timeout and kill the stream.)
    async def heartbeat():
        while True:
            await asyncio.sleep(15)
            await event_queue.put({"type": "heartbeat"})

    hb_task = asyncio.create_task(heartbeat())

    try:
        while True:
            event = await asyncio.wait_for(event_queue.get(), timeout=120)
            if event is None:
                break
            event_type = event.pop("type")
            if event_type == "heartbeat":
                # Send SSE comment as keep-alive (ignored by client)
                yield ": heartbeat\n\n"
            else:
                yield _sse(event_type, event)
    finally:
        hb_task.cancel()
        task.cancel()


@app.post("/api/ask/stream")
async def ask_stream(request: StreamAskRequest) -> StreamingResponse:
    """Stream agent thinking steps and answer as SSE events."""
    return StreamingResponse(
        _stream_agent(request.repo, request.question, request.scope, request.llm, request.embedding, request.reranker),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/providers/{provider}/models")
async def list_provider_models(
    provider: str,
    api_key: str = "",
    base_url: str = "",
    aws_secret_key: str = "",
    aws_region: str = "us-east-2",
    aws_session_token: str = "",
) -> dict:
    """Fetch available models from a provider's live API.

    Returns {"models": [{"id": str, "name": str}]} or {"models": [], "error": str}.
    """
    import httpx

    try:
        if provider == "anthropic":
            async with httpx.AsyncClient(timeout=10) as client:
                res = await client.get(
                    "https://api.anthropic.com/v1/models",
                    headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                )
                res.raise_for_status()
                data = res.json()
                models = [
                    {"id": m["id"], "name": m.get("display_name", m["id"])}
                    for m in data.get("data", [])
                ]
                return {"models": models}

        elif provider == "google":
            async with httpx.AsyncClient(timeout=10) as client:
                res = await client.get(
                    f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
                )
                res.raise_for_status()
                data = res.json()
                models = []
                for m in data.get("models", []):
                    if "generateContent" in m.get("supportedGenerationMethods", []):
                        model_id = m["name"].replace("models/", "")
                        models.append({"id": model_id, "name": m.get("displayName", model_id)})
                return {"models": models}

        elif provider in ("openai", "deepseek", "groq", "lmstudio", "custom"):
            urls = {
                "openai": "https://api.openai.com/v1/models",
                "deepseek": "https://api.deepseek.com/models",
                "groq": "https://api.groq.com/openai/v1/models",
            }
            url = urls.get(provider) or f"{base_url.rstrip('/')}/models"
            async with httpx.AsyncClient(timeout=10) as client:
                res = await client.get(url, headers={"Authorization": f"Bearer {api_key}"})
                res.raise_for_status()
                data = res.json()
                raw = data.get("data", [])
                # For OpenAI, keep only chat-capable models
                if provider == "openai":
                    raw = [
                        m for m in raw
                        if m["id"].startswith(("gpt-", "o1", "o3", "o4"))
                        and "audio" not in m["id"]
                        and "realtime" not in m["id"]
                        and "tts" not in m["id"]
                        and "whisper" not in m["id"]
                        and "dall" not in m["id"]
                        and "embedding" not in m["id"]
                    ]
                models = [{"id": m["id"], "name": m.get("name", m["id"])} for m in raw]
                return {"models": sorted(models, key=lambda x: x["id"], reverse=True)}

        elif provider == "ollama":
            base = (base_url or "http://localhost:11434").rstrip("/")
            async with httpx.AsyncClient(timeout=5) as client:
                res = await client.get(f"{base}/api/tags")
                res.raise_for_status()
                data = res.json()
                models = [{"id": m["name"], "name": m["name"]} for m in data.get("models", [])]
                return {"models": models}

        elif provider == "bedrock":
            import boto3
            region = aws_region or "us-east-1"
            boto_kwargs: dict = {"region_name": region}
            if api_key and aws_secret_key:
                boto_kwargs["aws_access_key_id"] = api_key
                boto_kwargs["aws_secret_access_key"] = aws_secret_key
                if aws_session_token:
                    boto_kwargs["aws_session_token"] = aws_session_token
            loop = asyncio.get_event_loop()
            bedrock_client = boto3.client("bedrock", **boto_kwargs)

            def _list_models() -> list[dict]:
                models: list[dict] = []
                seen: set = set()

                # 1. Cross-region inference profiles — these are the IDs that
                #    actually work with the Converse API (us.anthropic.* etc.)
                try:
                    paginator_kwargs: dict = {"typeEquals": "SYSTEM_DEFINED"}
                    resp = bedrock_client.list_inference_profiles(**paginator_kwargs)
                    while True:
                        for p in resp.get("inferenceProfileSummaries", []):
                            pid = p.get("inferenceProfileId", "")
                            pname = p.get("inferenceProfileName", pid)
                            status = p.get("status", "ACTIVE")
                            if pid and pid not in seen and status == "ACTIVE":
                                seen.add(pid)
                                models.append({"id": pid, "name": pname})
                        next_token = resp.get("nextToken")
                        if not next_token:
                            break
                        resp = bedrock_client.list_inference_profiles(
                            **paginator_kwargs, nextToken=next_token
                        )
                except Exception:
                    pass  # list_inference_profiles unavailable in some regions/boto3 versions

                # 2. Foundation models — fallback for any model without a cross-region profile
                resp2 = bedrock_client.list_foundation_models(byOutputModality="TEXT")
                for m in resp2.get("modelSummaries", []):
                    model_id = m.get("modelId", "")
                    name = m.get("modelName", model_id)
                    provider_name = m.get("providerName", "")
                    inference_types = m.get("inferenceTypesSupported", [])
                    if "ON_DEMAND" not in inference_types:
                        continue
                    if model_id not in seen:
                        seen.add(model_id)
                        models.append({"id": model_id, "name": f"{provider_name} — {name}"})

                return sorted(models, key=lambda x: x["id"])

            models = await loop.run_in_executor(None, _list_models)
            return {"models": models}

        else:
            return {"models": [], "error": f"Provider '{provider}' does not support model listing"}

    except httpx.HTTPStatusError as exc:
        return {"models": [], "error": f"API error {exc.response.status_code}: {exc.response.text[:200]}"}
    except Exception as exc:
        return {"models": [], "error": str(exc)[:300]}


@app.delete("/api/repos/{repo_slug}")
async def delete_repo(repo_slug: str) -> dict:
    """Delete a repository index from disk."""
    from code_lens_agent.storage.index_registry import IndexRegistry
    from code_lens_agent.config import Settings
    registry = IndexRegistry(Settings())
    manifest = registry.find_repo(repo_slug)
    if not manifest:
        raise HTTPException(status_code=404, detail=f"Repo '{repo_slug}' not found")
    registry.delete_index(manifest.repo_url)
    return {"status": "deleted", "repo_slug": repo_slug}


@app.post("/api/repos/{repo_slug}/reindex")
async def reindex_repo(repo_slug: str) -> dict:
    """Delete and fully re-index a repository."""
    from code_lens_agent.storage.index_registry import IndexRegistry
    from code_lens_agent.indexer.pipeline import index_repository
    from code_lens_agent.config import Settings
    settings = Settings()
    registry = IndexRegistry(settings)
    manifest = registry.find_repo(repo_slug)
    if not manifest:
        raise HTTPException(status_code=404, detail=f"Repo '{repo_slug}' not found")
    repo_url = manifest.repo_url
    registry.delete_index(repo_url)
    try:
        new_manifest = await index_repository(repo_url, settings)
        return {
            "status": "reindexed",
            "repo_slug": new_manifest.repo_slug,
            "total_chunks": new_manifest.total_chunks,
            "total_symbols": new_manifest.total_symbols,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_clean_error(exc))


@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}

from __future__ import annotations

import asyncio
from typing import Optional

import diskcache

from code_lens_agent.config import Settings
from code_lens_agent.models.schemas import CodeChunk
from code_lens_agent.utils.errors import EmbeddingError
from code_lens_agent.utils.logger import get_logger
from code_lens_agent.utils.rate_limiter import AsyncRateLimiter

logger = get_logger(__name__)


class Embedder:
    """Generates embeddings for code chunks with batching, caching, and rate limiting."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.embedding_model
        self.batch_size = settings.embedding_batch_size
        self.rate_limiter = AsyncRateLimiter(settings.embedding_rate_limit_rpm)
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_embeddings)

        # Initialize cache
        from pathlib import Path

        cache_dir = Path(settings.cache_dir).expanduser() / "embeddings"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache = diskcache.Cache(str(cache_dir))

        # Initialize provider client (lazy)
        self._client = None

    def _get_client(self):
        """Lazily initialize the embedding provider client."""
        if self._client is not None:
            return self._client

        provider = self.settings.embedding_provider
        if provider == "voyage":
            import voyageai
            self._client = voyageai.AsyncClient(api_key=self.settings.voyage_api_key)
        elif provider == "openai":
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        elif provider == "local":
            from sentence_transformers import SentenceTransformer
            self._client = SentenceTransformer(self.settings.local_embedding_model)
        else:
            raise EmbeddingError(f"Unsupported embedding provider: {provider}")
        return self._client

    async def _embed_batch_voyage(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts using VoyageAI."""
        import voyageai

        client = self._get_client()
        await self.rate_limiter.acquire()

        max_retries = 5
        for attempt in range(max_retries):
            try:
                response = await client.embed(
                    texts=texts,
                    model=self.model,
                    input_type="document",
                )
                return response.embeddings
            except Exception as exc:
                error_str = str(exc)
                # Rate limit errors need a long backoff
                is_rate_limit = "rate limit" in error_str.lower() or "429" in error_str or "rpm" in error_str.lower()
                if attempt < max_retries - 1:
                    wait = 20 * (attempt + 1) if is_rate_limit else 2 ** attempt
                    logger.warning(
                        "embedder.retry",
                        attempt=attempt + 1,
                        error=error_str[:120],
                        wait=wait,
                    )
                    await asyncio.sleep(wait)
                else:
                    raise EmbeddingError(f"Embedding failed after {max_retries} attempts: {exc}") from exc

        return []  # unreachable

    async def _embed_batch_openai(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts using OpenAI."""
        client = self._get_client()
        await self.rate_limiter.acquire()

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await client.embeddings.create(
                    input=texts,
                    model=self.model or "text-embedding-3-small",
                )
                return [item.embedding for item in response.data]
            except Exception as exc:
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    logger.warning(
                        "embedder.retry",
                        attempt=attempt + 1,
                        error=str(exc),
                        wait=wait,
                    )
                    await asyncio.sleep(wait)
                else:
                    raise EmbeddingError(f"Embedding failed after {max_retries} attempts: {exc}") from exc

        return []

    async def _embed_batch_local(self, texts: list[str]) -> list[list[float]]:
        """Embed using a local sentence-transformers model (no API key needed)."""
        import asyncio
        model = self._get_client()
        # Run in thread pool to avoid blocking the event loop
        embeddings = await asyncio.get_event_loop().run_in_executor(
            None, lambda: model.encode(texts, show_progress_bar=False)
        )
        return [e.tolist() for e in embeddings]

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Dispatch to the correct embedding provider."""
        async with self._semaphore:
            provider = self.settings.embedding_provider
            if provider == "voyage":
                return await self._embed_batch_voyage(texts)
            elif provider == "openai":
                return await self._embed_batch_openai(texts)
            elif provider == "local":
                return await self._embed_batch_local(texts)
            else:
                raise EmbeddingError(f"Unsupported embedding provider: {provider}")

    async def embed_chunks(self, chunks: list[CodeChunk]) -> list[list[float]]:
        """Embed all chunks with batching, caching, and rate limiting.

        Returns a list of embedding vectors in the same order as the input chunks.
        """
        if not chunks:
            return []

        results: list[Optional[list[float]]] = [None] * len(chunks)
        to_embed: list[tuple[int, str]] = []

        # Cache key includes model so switching providers doesn't cause dim mismatch
        cache_prefix = f"{self.settings.embedding_provider}:{self.settings.embedding_model}:"

        # Check cache first
        for i, chunk in enumerate(chunks):
            cache_key = cache_prefix + chunk.content_hash
            cached = self._cache.get(cache_key)
            if cached is not None:
                results[i] = cached
            else:
                to_embed.append((i, chunk.embedding_text))

        if to_embed:
            logger.info(
                "embedder.embedding",
                total=len(to_embed),
                cached=len(chunks) - len(to_embed),
            )

        # Batch embed uncached chunks — run sequentially so rate limiting works
        num_batches = (len(to_embed) + self.batch_size - 1) // self.batch_size
        for batch_idx, batch_start in enumerate(range(0, len(to_embed), self.batch_size)):
            batch = to_embed[batch_start : batch_start + self.batch_size]
            indices = [item[0] for item in batch]
            texts = [item[1] for item in batch]

            if num_batches > 1:
                logger.info(
                    "embedder.batch_progress",
                    batch=batch_idx + 1,
                    total=num_batches,
                    chunks=len(texts),
                )

            try:
                batch_result = await self._embed_batch(texts)
                for idx, embedding in zip(indices, batch_result):
                    results[idx] = embedding
                    self._cache.set(cache_prefix + chunks[idx].content_hash, embedding)
            except Exception as exc:
                logger.error("embedder.batch_failed", batch=batch_idx, error=str(exc))
                dim = 1536
                for idx in indices:
                    results[idx] = [0.0] * dim

        # Detect actual embedding dimension from first successful result
        dim = next((len(r) for r in results if r is not None), None)
        # Fill any remaining Nones with None (pipeline will skip these)
        # Only use zero-vector if we have no successful embeddings at all
        for i, r in enumerate(results):
            if r is None:
                results[i] = [0.0] * dim if dim else None

        return results  # type: ignore

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed raw text strings (no chunk wrapping). No caching — used for multi-rep/summary indexing."""
        if not texts:
            return []
        results: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            try:
                batch_result = await self._embed_batch(batch)
                results.extend(batch_result)
            except Exception as exc:
                logger.warning("embedder.embed_texts_failed", error=str(exc)[:100])
                dim = len(results[0]) if results else 1536
                results.extend([[0.0] * dim] * len(batch))
        return results

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query string using the configured provider.

        Uses the provider's query-optimised input type where available.
        """
        provider = self.settings.embedding_provider
        client = self._get_client()

        if provider == "voyage":
            response = await client.embed([text], model=self.model, input_type="query")
            return response.embeddings[0]

        elif provider == "openai":
            response = await client.embeddings.create(
                input=[text],
                model=self.model or "text-embedding-3-small",
            )
            return response.data[0].embedding

        elif provider == "local":
            embedding = await asyncio.get_event_loop().run_in_executor(
                None, lambda: client.encode([text], show_progress_bar=False)
            )
            return embedding[0].tolist()

        raise EmbeddingError(f"Unsupported embedding provider: {provider}")

    def close(self) -> None:
        """Close the embedding cache."""
        self._cache.close()

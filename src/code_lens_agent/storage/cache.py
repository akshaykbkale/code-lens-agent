from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import diskcache


class EmbeddingCache:
    """Disk-backed cache for embedding vectors, keyed by content hash."""

    def __init__(self, cache_dir: str) -> None:
        cache_path = Path(cache_dir).expanduser() / "embeddings"
        cache_path.mkdir(parents=True, exist_ok=True)
        self.cache = diskcache.Cache(str(cache_path))

    def get(self, key: str) -> Optional[list[float]]:
        """Retrieve a cached embedding vector by content hash key."""
        return self.cache.get(key)

    def set(self, key: str, value: list[float]) -> None:
        """Store an embedding vector under the given key."""
        self.cache.set(key, value)

    def delete(self, key: str) -> None:
        """Remove a cached embedding."""
        self.cache.delete(key)

    def clear(self) -> None:
        """Clear all cached embeddings."""
        self.cache.clear()

    def close(self) -> None:
        """Close the cache."""
        self.cache.close()

    def __len__(self) -> int:
        return len(self.cache)

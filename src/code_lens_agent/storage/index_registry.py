from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from code_lens_agent.models.schemas import IndexManifest
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

CURRENT_AGENT_VERSION = "0.1.0"
CHUNKER_VERSION = "v1"


class IndexRegistry:
    """Manages the lifecycle of repository indexes on disk.

    All indexes live under:
        {data_dir}/indexes/{repo_slug}/

    The manifest.json file within each index directory is the source of truth
    for whether a repository is indexed and ready to query.
    """

    def __init__(self, settings) -> None:
        self.root = Path(settings.data_dir).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self._settings = settings

    def repo_slug(self, repo_url: str) -> str:
        """Convert a repository URL to a filesystem-safe slug.

        Example:
            https://github.com/acme/ecommerce-api
            → github.com_acme_ecommerce-api
        """
        parsed = urlparse(repo_url)
        path = parsed.path.strip("/").removesuffix(".git")
        hostname = parsed.hostname or "unknown"
        slug = f"{hostname}_{path.replace('/', '_')}"
        # Replace characters that are problematic on some filesystems
        slug = slug.replace(":", "_").replace(" ", "_")
        return slug

    def index_dir(self, repo_url: str) -> Path:
        """Return the directory path for a repository's index."""
        return self.root / "indexes" / self.repo_slug(repo_url)

    def is_indexed(self, repo_url: str) -> bool:
        """Return True if a valid, ready index exists for the given repository.

        An index is considered invalid if:
        - The manifest is missing or corrupt
        - The index status is not "ready"
        - The agent version differs (chunking may have changed)
        - The embedding model differs
        """
        manifest = self.load_manifest(repo_url)
        if manifest is None:
            return False
        if manifest.status != "ready":
            return False
        if manifest.agent_version != CURRENT_AGENT_VERSION:
            logger.info(
                "index_registry.version_mismatch",
                repo=manifest.repo_slug,
                index_version=manifest.agent_version,
                current_version=CURRENT_AGENT_VERSION,
            )
            return False
        if manifest.embedding_model != self._settings.embedding_model:
            logger.info(
                "index_registry.embedding_model_mismatch",
                repo=manifest.repo_slug,
                index_model=manifest.embedding_model,
                current_model=self._settings.embedding_model,
            )
            return False
        return True

    def needs_refresh(self, repo_url: str, remote_sha: str) -> bool:
        """Return True if the remote repo has new commits since the last index.

        Args:
            repo_url: The repository URL.
            remote_sha: The current HEAD SHA from the remote.
        """
        if not remote_sha:
            return False
        manifest = self.load_manifest(repo_url)
        if manifest is None:
            return True
        return manifest.commit_sha != remote_sha

    def load_manifest(self, repo_url: str) -> Optional[IndexManifest]:
        """Load the manifest for a repository. Returns None if not found."""
        manifest_path = self.index_dir(repo_url) / "manifest.json"
        if not manifest_path.exists():
            return None
        try:
            return IndexManifest.model_validate_json(manifest_path.read_text())
        except Exception as exc:
            logger.warning(
                "index_registry.manifest_corrupt",
                path=str(manifest_path),
                error=str(exc),
            )
            return None

    def save_manifest(self, manifest: IndexManifest) -> None:
        """Save a manifest to disk."""
        idx_dir = self.root / "indexes" / manifest.repo_slug
        idx_dir.mkdir(parents=True, exist_ok=True)
        (idx_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2))

    def list_indexed_repos(self) -> list[IndexManifest]:
        """Return manifests for all indexed repositories."""
        repos: list[IndexManifest] = []
        indexes_dir = self.root / "indexes"
        if not indexes_dir.exists():
            return repos

        for idx_dir in indexes_dir.iterdir():
            if not idx_dir.is_dir():
                continue
            manifest_path = idx_dir / "manifest.json"
            if not manifest_path.exists():
                continue
            try:
                manifest = IndexManifest.model_validate_json(manifest_path.read_text())
                repos.append(manifest)
            except Exception as exc:
                logger.debug(
                    "index_registry.skip_corrupt_manifest",
                    path=str(manifest_path),
                    error=str(exc),
                )

        return repos

    def find_repo(self, query: str) -> Optional[IndexManifest]:
        """Find an indexed repository by partial name, slug, or full URL.

        Accepts:
            - Full URL:     https://github.com/acme/ecommerce-api
            - Owner/repo:   acme/ecommerce-api
            - Partial name: ecommerce-api
            - Repo slug:    github.com_acme_ecommerce-api
        """
        repos = self.list_indexed_repos()
        if not repos:
            return None

        query_lower = query.lower().strip().rstrip("/").removesuffix(".git")

        # 1. Exact URL match
        for r in repos:
            if r.repo_url.lower().rstrip("/").removesuffix(".git") == query_lower:
                return r

        # 2. Exact slug match
        for r in repos:
            if r.repo_slug.lower() == query_lower:
                return r

        # 3. Owner/repo format: "acme/ecommerce-api"
        if "/" in query_lower and not query_lower.startswith("http"):
            normalized = query_lower.replace("/", "_")
            for r in repos:
                if normalized in r.repo_slug.lower():
                    return r

        # 4. Partial name match against slug
        for r in repos:
            if query_lower in r.repo_slug.lower():
                return r

        # 5. Partial name match against repo URL
        for r in repos:
            if query_lower in r.repo_url.lower():
                return r

        return None

    def delete_index(self, repo_url: str) -> None:
        """Remove all index files for a repository from disk."""
        idx_dir = self.index_dir(repo_url)
        if idx_dir.exists():
            shutil.rmtree(idx_dir)
            logger.info("index_registry.deleted", slug=self.repo_slug(repo_url))
        else:
            logger.info(
                "index_registry.delete_not_found",
                slug=self.repo_slug(repo_url),
            )

    def get_clone_dir(self, repo_url: str) -> Path:
        """Return the local clone directory for a repository."""
        return self.root / "clones" / self.repo_slug(repo_url)

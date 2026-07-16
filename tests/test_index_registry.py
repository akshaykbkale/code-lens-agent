from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from code_lens_agent.models.schemas import IndexManifest
from code_lens_agent.storage.index_registry import CHUNKER_VERSION, CURRENT_AGENT_VERSION, IndexRegistry


@pytest.fixture
def registry(settings) -> IndexRegistry:
    return IndexRegistry(settings)


def _make_manifest(
    repo_url: str,
    registry: IndexRegistry,
    status: str = "ready",
) -> IndexManifest:
    return IndexManifest(
        repo_url=repo_url,
        repo_slug=registry.repo_slug(repo_url),
        branch="main",
        commit_sha="abc123",
        indexed_at=datetime.now(timezone.utc),
        index_duration_seconds=10.0,
        total_files=50,
        total_chunks=200,
        total_symbols=100,
        total_edges=50,
        languages={"python": 1.0},
        framework=None,
        agent_version=CURRENT_AGENT_VERSION,
        embedding_model="voyage-code-3",
        chunker_version=CHUNKER_VERSION,
        status=status,
    )


def test_repo_slug_github(registry):
    slug = registry.repo_slug("https://github.com/acme/ecommerce-api")
    assert slug == "github.com_acme_ecommerce-api"


def test_repo_slug_removes_git(registry):
    slug = registry.repo_slug("https://github.com/acme/my-repo.git")
    assert ".git" not in slug


def test_save_and_load_manifest(registry):
    repo_url = "https://github.com/test/myrepo"
    manifest = _make_manifest(repo_url, registry)
    registry.save_manifest(manifest)

    loaded = registry.load_manifest(repo_url)
    assert loaded is not None
    assert loaded.repo_url == repo_url
    assert loaded.status == "ready"


def test_is_indexed_ready(registry, settings):
    repo_url = "https://github.com/test/ready-repo"
    manifest = _make_manifest(repo_url, registry)
    registry.save_manifest(manifest)

    assert registry.is_indexed(repo_url) is True


def test_is_indexed_failed(registry):
    repo_url = "https://github.com/test/failed-repo"
    manifest = _make_manifest(repo_url, registry, status="failed")
    registry.save_manifest(manifest)

    assert registry.is_indexed(repo_url) is False


def test_is_indexed_missing(registry):
    assert registry.is_indexed("https://github.com/test/nonexistent") is False


def test_needs_refresh_same_sha(registry):
    repo_url = "https://github.com/test/stable-repo"
    manifest = _make_manifest(repo_url, registry)
    registry.save_manifest(manifest)

    assert registry.needs_refresh(repo_url, "abc123") is False


def test_needs_refresh_new_sha(registry):
    repo_url = "https://github.com/test/updated-repo"
    manifest = _make_manifest(repo_url, registry)
    registry.save_manifest(manifest)

    assert registry.needs_refresh(repo_url, "newsha456") is True


def test_find_repo_by_partial_name(registry):
    repo_url = "https://github.com/acme/ecommerce-api"
    manifest = _make_manifest(repo_url, registry)
    registry.save_manifest(manifest)

    found = registry.find_repo("ecommerce")
    assert found is not None
    assert found.repo_url == repo_url


def test_find_repo_by_full_url(registry):
    repo_url = "https://github.com/acme/ecommerce-api"
    manifest = _make_manifest(repo_url, registry)
    registry.save_manifest(manifest)

    found = registry.find_repo("https://github.com/acme/ecommerce-api")
    assert found is not None


def test_find_repo_not_found(registry):
    assert registry.find_repo("does-not-exist-at-all") is None


def test_list_indexed_repos(registry):
    for url in [
        "https://github.com/a/repo1",
        "https://github.com/b/repo2",
    ]:
        registry.save_manifest(_make_manifest(url, registry))

    repos = registry.list_indexed_repos()
    assert len(repos) >= 2


def test_delete_index(registry):
    repo_url = "https://github.com/test/to-delete"
    manifest = _make_manifest(repo_url, registry)
    registry.save_manifest(manifest)
    assert registry.load_manifest(repo_url) is not None

    registry.delete_index(repo_url)
    assert registry.load_manifest(repo_url) is None

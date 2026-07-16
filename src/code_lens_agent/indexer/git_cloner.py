from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

import git
import httpx

from code_lens_agent.utils.errors import RepoTooLargeError
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# File filtering constants
# ---------------------------------------------------------------------------

SKIP_DIRS = {
    ".git",
    "node_modules",
    "vendor",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    "out",
    "target",
    "bin",
    "obj",
    ".idea",
    ".vscode",
    ".next",
    ".nuxt",
    "coverage",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "__snapshots__",
    "fixtures",
    ".terraform",
}

SKIP_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Gemfile.lock",
    "poetry.lock",
    "Cargo.lock",
    "go.sum",
    "composer.lock",
    "Pipfile.lock",
}

SKIP_EXTENSIONS = {
    # Binary image/font files
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".ico",
    ".webp",
    ".bmp",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".otf",
    # Archives
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".rar",
    ".7z",
    # Compiled / native
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".o",
    ".a",
    # Documents
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    # Python / Java bytecode
    ".pyc",
    ".pyo",
    ".class",
    ".jar",
    # Minified / generated
    ".min.js",
    ".min.css",
    ".bundle.js",
    ".map",
    ".pb.go",
    ".pb2.py",
}

SOURCE_EXTENSIONS = {
    # Source languages
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".rb",
    ".php",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".swift",
    ".kt",
    ".kts",
    ".scala",
    ".ex",
    ".exs",
    ".erl",
    ".hs",
    ".lua",
    ".r",
    ".R",
    ".jl",
    ".dart",
    ".vue",
    ".svelte",
    # Config & infra
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".env.example",
    ".env.sample",
    ".tf",
    ".hcl",
    ".sql",
    ".prisma",
    ".graphql",
    ".proto",
    # Docs
    ".md",
    ".rst",
    ".txt",
    # Docker / CI / scripts
    ".sh",
    ".bash",
}

# Files to include by exact name (no extension match needed)
SOURCE_FILENAMES = {
    "Dockerfile",
    "Makefile",
    "Jenkinsfile",
    ".env.example",
    ".env.sample",
    "Procfile",
    ".gitignore",
    "docker-compose.yml",
    "docker-compose.yaml",
}

# Large data file extensions — skip if > 100 KB
LARGE_DATA_EXTENSIONS = {".json", ".csv", ".xml", ".sql"}
LARGE_DATA_SIZE_LIMIT = 100 * 1024  # 100 KB


def _repo_slug(repo_url: str) -> str:
    """Convert a GitHub URL to a filesystem-safe slug."""
    parsed = urlparse(repo_url)
    path = parsed.path.strip("/").removesuffix(".git")
    return f"{parsed.hostname}_{path.replace('/', '_')}"


def _is_binary(path: Path) -> bool:
    """Return True if the file contains null bytes in the first 8 KB."""
    try:
        with open(path, "rb") as f:
            chunk = f.read(8192)
        return b"\x00" in chunk
    except OSError:
        return True


def iter_source_files(repo_path: Path) -> Iterator[Path]:
    """Yield all source files in the repository, skipping binary/generated content."""
    for path in repo_path.rglob("*"):
        if not path.is_file():
            continue

        # Skip files in excluded directories
        parts = path.relative_to(repo_path).parts
        if any(part in SKIP_DIRS for part in parts[:-1]):
            continue

        # Skip lock / generated files by exact name
        if path.name in SKIP_FILES:
            continue

        # Check extension
        suffix = path.suffix.lower()
        # Handle compound suffixes like .min.js
        if path.name.endswith(".min.js") or path.name.endswith(".min.css"):
            continue
        if path.name.endswith(".pb.go") or path.name.endswith(".pb2.py"):
            continue

        # Accept if extension is in SOURCE_EXTENSIONS or file is named explicitly
        if suffix not in SOURCE_EXTENSIONS and path.name not in SOURCE_FILENAMES:
            continue

        # Skip explicitly excluded extensions
        if suffix in SKIP_EXTENSIONS:
            continue

        # Skip large data files
        if suffix in LARGE_DATA_EXTENSIONS:
            try:
                if path.stat().st_size > LARGE_DATA_SIZE_LIMIT:
                    continue
            except OSError:
                continue

        # Skip binary files
        if _is_binary(path):
            continue

        yield path


async def git_clone(repo_url: str, settings) -> tuple[Path, str]:
    """Clone a repository (shallow) and return (local_path, commit_sha).

    Caches clones in {data_dir}/clones/{slug}/ and reuses them if cloned
    within the last 24 hours unless forced.
    """
    from pathlib import Path as _Path

    data_dir = _Path(settings.data_dir).expanduser()
    clone_root = data_dir / "clones"
    clone_root.mkdir(parents=True, exist_ok=True)

    slug = _repo_slug(repo_url)
    clone_path = clone_root / slug

    # Reuse cached clone if it exists and is fresh (< 24 hours old)
    marker = clone_path / ".clone_timestamp"
    if clone_path.exists() and marker.exists():
        try:
            cloned_at = float(marker.read_text().strip())
            if time.time() - cloned_at < 86_400:
                repo = git.Repo(clone_path)
                commit_sha = repo.head.commit.hexsha
                logger.info("git_clone.using_cache", slug=slug, sha=commit_sha[:8])
                return clone_path, commit_sha
        except Exception:
            pass  # Fall through and re-clone

    # Remove stale clone directory
    if clone_path.exists():
        import shutil

        shutil.rmtree(clone_path)

    logger.info("git_clone.cloning", url=repo_url, path=str(clone_path))

    # Run git clone in a thread so it doesn't block the event loop
    loop = asyncio.get_event_loop()

    def _clone() -> git.Repo:
        return git.Repo.clone_from(
            repo_url,
            clone_path,
            depth=1,
            single_branch=True,
        )

    repo = await loop.run_in_executor(None, _clone)
    commit_sha = repo.head.commit.hexsha

    # Write timestamp marker
    marker.write_text(str(time.time()))

    logger.info(
        "git_clone.done",
        slug=slug,
        sha=commit_sha[:8],
        files=sum(1 for _ in clone_path.rglob("*") if _.is_file()),
    )
    return clone_path, commit_sha


async def get_remote_head_sha(repo_url: str) -> str:
    """Get the HEAD commit SHA of a remote repository without cloning.

    Uses the GitHub API when possible; falls back to git ls-remote.
    """
    # Try GitHub API first (fast)
    parsed = urlparse(repo_url)
    if parsed.hostname in ("github.com", "www.github.com"):
        path_parts = parsed.path.strip("/").removesuffix(".git").split("/")
        if len(path_parts) >= 2:
            owner, repo_name = path_parts[0], path_parts[1]
            api_url = f"https://api.github.com/repos/{owner}/{repo_name}/commits/HEAD"
            try:
                async with httpx.AsyncClient(timeout=10) as client:
                    response = await client.get(
                        api_url,
                        headers={"Accept": "application/vnd.github.sha"},
                    )
                    if response.status_code == 200:
                        return response.text.strip()
            except Exception:
                pass

    # Fall back to git ls-remote
    loop = asyncio.get_event_loop()

    def _ls_remote() -> str:
        result = git.cmd.Git().ls_remote(repo_url, "HEAD")
        # Output format: "abc123\tHEAD"
        sha = result.split("\t")[0].strip()
        return sha

    try:
        sha = await loop.run_in_executor(None, _ls_remote)
        return sha
    except Exception as exc:
        logger.warning("get_remote_head_sha.failed", url=repo_url, error=str(exc))
        return ""

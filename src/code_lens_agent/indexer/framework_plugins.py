"""Framework-aware chunking plugins."""
from __future__ import annotations
from pathlib import Path
from code_lens_agent.models.schemas import CodeChunk
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class FrameworkPlugin:
    def detect(self, repo_path: Path, lang_info) -> bool:
        raise NotImplementedError

    def annotate_chunks(self, chunks: list[CodeChunk], file_contents: dict[str, str]) -> list[CodeChunk]:
        return chunks


class DjangoPlugin(FrameworkPlugin):
    def detect(self, repo_path: Path, lang_info) -> bool:
        for fname in ("requirements.txt", "pyproject.toml", "setup.py"):
            p = repo_path / fname
            if p.exists() and "django" in p.read_text(errors="replace").lower():
                return True
        return False

    def annotate_chunks(self, chunks, file_contents):
        for chunk in chunks:
            if "views.py" in chunk.file_path and chunk.name:
                if not chunk.context_blurb:
                    chunk.context_blurb = f"Django view: {chunk.name} in {chunk.file_path}. " + (chunk.context_blurb or "")
        return chunks


class FastAPIPlugin(FrameworkPlugin):
    def detect(self, repo_path: Path, lang_info) -> bool:
        for fname in ("requirements.txt", "pyproject.toml"):
            p = repo_path / fname
            if p.exists() and "fastapi" in p.read_text(errors="replace").lower():
                return True
        return False

    def annotate_chunks(self, chunks, file_contents):
        import re
        for chunk in chunks:
            if chunk.decorators:
                for dec in chunk.decorators:
                    m = re.search(r'@(?:app|router)\.(get|post|put|delete|patch)\(["\']([^"\']+)', dec, re.IGNORECASE)
                    if m:
                        method, path = m.group(1).upper(), m.group(2)
                        prefix = f"FastAPI route: {method} {path}. "
                        chunk.context_blurb = prefix + (chunk.context_blurb or "")
                        break
        return chunks


class ReactPlugin(FrameworkPlugin):
    def detect(self, repo_path: Path, lang_info) -> bool:
        pkg = repo_path / "package.json"
        return pkg.exists() and '"react"' in pkg.read_text(errors="replace")

    def annotate_chunks(self, chunks, file_contents):
        for chunk in chunks:
            if chunk.file_path.endswith((".tsx", ".jsx")) and chunk.chunk_type.value == "function":
                if not chunk.context_blurb:
                    chunk.context_blurb = f"React component/hook: {chunk.name or chunk.file_path}. "
        return chunks


PLUGINS = [DjangoPlugin(), FastAPIPlugin(), ReactPlugin()]


def apply_framework_plugins(
    chunks: list[CodeChunk],
    repo_path: Path,
    lang_info,
    file_contents: dict[str, str],
) -> list[CodeChunk]:
    """Detect framework and annotate chunks with framework-specific context."""
    for plugin in PLUGINS:
        try:
            if plugin.detect(repo_path, lang_info):
                name = plugin.__class__.__name__
                logger.info("framework_plugin.detected", plugin=name)
                chunks = plugin.annotate_chunks(chunks, file_contents)
        except Exception as exc:
            logger.warning("framework_plugin.error", plugin=plugin.__class__.__name__, error=str(exc))
    return chunks

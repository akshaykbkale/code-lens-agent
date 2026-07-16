from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".ex": "elixir",
    ".exs": "elixir",
    ".erl": "erlang",
    ".hs": "haskell",
    ".lua": "lua",
    ".r": "r",
    ".R": "r",
    ".jl": "julia",
    ".dart": "dart",
    ".vue": "vue",
    ".svelte": "svelte",
    ".sql": "sql",
    ".graphql": "graphql",
    ".proto": "protobuf",
    ".tf": "terraform",
    ".hcl": "hcl",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".md": "markdown",
    ".rst": "rst",
    ".sh": "bash",
    ".bash": "bash",
}

# Maps framework name → list of marker files/packages that indicate the framework
FRAMEWORK_MARKERS: dict[str, list[str]] = {
    "fastapi": ["fastapi"],
    "django": ["django"],
    "flask": ["flask"],
    "nextjs": ["next.config.js", "next.config.ts", "next.config.mjs"],
    "react": ["react"],
    "vue": ["vue"],
    "nuxt": ["nuxt.config.js", "nuxt.config.ts"],
    "express": ["express"],
    "nestjs": ["@nestjs/core"],
    "spring": ["spring-boot"],
    "rails": ["rails"],
    "laravel": ["laravel"],
    "gin": ["gin-gonic/gin"],
    "echo": ["labstack/echo"],
    "actix": ["actix-web"],
    "axum": ["axum"],
    "rocket": ["rocket"],
    "phoenix": ["phoenix"],
    "svelte": ["@sveltejs/kit", "svelte"],
    "angular": ["@angular/core"],
    "prisma": ["prisma"],
    "sqlalchemy": ["sqlalchemy"],
    "celery": ["celery"],
}


@dataclass
class LanguageInfo:
    """Result of language detection on a repository."""

    primary: str = "unknown"
    percentages: dict[str, float] = field(default_factory=dict)
    framework: str | None = None
    all_languages: set[str] = field(default_factory=set)


def detect_languages(repo_path: Path) -> LanguageInfo:
    """Detect languages and framework used in the repository."""
    counts: dict[str, int] = {}

    for path in repo_path.rglob("*"):
        if not path.is_file():
            continue
        # Skip hidden dirs and common non-source dirs
        parts = path.relative_to(repo_path).parts
        if any(
            part.startswith(".")
            or part
            in (
                "node_modules",
                "vendor",
                "__pycache__",
                "dist",
                "build",
                "target",
                ".git",
            )
            for part in parts[:-1]
        ):
            continue

        ext = path.suffix.lower()
        lang = EXTENSION_TO_LANGUAGE.get(ext)
        if lang:
            counts[lang] = counts.get(lang, 0) + 1

    if not counts:
        return LanguageInfo()

    total = sum(counts.values())
    percentages = {lang: round(count / total, 4) for lang, count in counts.items()}
    primary = max(counts, key=counts.__getitem__)

    framework = _detect_framework(repo_path)

    return LanguageInfo(
        primary=primary,
        percentages=percentages,
        framework=framework,
        all_languages=set(counts.keys()),
    )


def _detect_framework(repo_path: Path) -> str | None:
    """Detect the primary framework from package manifests."""
    # Check package.json (Node.js)
    pkg_json = repo_path / "package.json"
    if pkg_json.exists():
        try:
            data = json.loads(pkg_json.read_text(errors="replace"))
            all_deps: dict[str, str] = {}
            all_deps.update(data.get("dependencies", {}))
            all_deps.update(data.get("devDependencies", {}))

            for framework, markers in FRAMEWORK_MARKERS.items():
                for marker in markers:
                    if marker in all_deps or any(
                        f.endswith(marker) for f in (repo_path).iterdir() if f.is_file()
                    ):
                        return framework
        except Exception:
            pass

    # Check pyproject.toml / requirements.txt / setup.py (Python)
    for manifest_name in ["pyproject.toml", "requirements.txt", "setup.py", "Pipfile"]:
        manifest = repo_path / manifest_name
        if manifest.exists():
            try:
                content = manifest.read_text(errors="replace").lower()
                for framework, markers in FRAMEWORK_MARKERS.items():
                    for marker in markers:
                        if marker.lower() in content:
                            return framework
            except Exception:
                pass

    # Check go.mod (Go)
    go_mod = repo_path / "go.mod"
    if go_mod.exists():
        try:
            content = go_mod.read_text(errors="replace").lower()
            for framework, markers in FRAMEWORK_MARKERS.items():
                for marker in markers:
                    if marker.lower() in content:
                        return framework
        except Exception:
            pass

    # Check Cargo.toml (Rust)
    cargo_toml = repo_path / "Cargo.toml"
    if cargo_toml.exists():
        try:
            content = cargo_toml.read_text(errors="replace").lower()
            for framework, markers in FRAMEWORK_MARKERS.items():
                for marker in markers:
                    if marker.lower() in content:
                        return framework
        except Exception:
            pass

    # Check for framework-specific config files
    for framework, markers in FRAMEWORK_MARKERS.items():
        for marker in markers:
            if (repo_path / marker).exists():
                return framework

    return None

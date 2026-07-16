from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional

import tiktoken

from code_lens_agent.models.schemas import ChunkType, CodeChunk, SymbolNode
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count the approximate number of tokens using tiktoken cl100k_base."""
    return len(_encoder.encode(text))


def content_hash(text: str) -> str:
    """Generate a short SHA-256 hash of text content for cache invalidation."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Extension → language mapping (used for chunk metadata)
# ---------------------------------------------------------------------------

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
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
    ".scala": "scala",
    ".sql": "sql",
    ".graphql": "graphql",
    ".proto": "protobuf",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".md": "markdown",
    ".rst": "rst",
    ".sh": "bash",
    ".bash": "bash",
    ".tf": "terraform",
    ".hcl": "hcl",
}

# File types that are chunked as a single file (no AST decomposition)
WHOLE_FILE_EXTENSIONS = {
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".sql",
    ".prisma",
    ".proto",
    ".tf",
    ".hcl",
    ".sh",
    ".bash",
    ".env.example",
    ".env.sample",
}

# Extensions for files that should be chunked by Markdown heading
MARKDOWN_EXTENSIONS = {".md", ".rst"}


def _extract_imports_from_content(content: str, language: str) -> list[str]:
    """Extract import lines from file content for prepending to chunks."""
    import_lines: list[str] = []
    lines = content.split("\n")

    if language == "python":
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")) and not stripped.startswith("#"):
                import_lines.append(line)
    elif language in ("javascript", "typescript"):
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("import ") or "require(" in stripped:
                import_lines.append(line)
    elif language == "go":
        in_import = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("import ("):
                in_import = True
                import_lines.append(line)
            elif in_import:
                import_lines.append(line)
                if stripped == ")":
                    in_import = False
            elif stripped.startswith("import "):
                import_lines.append(line)
    elif language == "java":
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("import ") or stripped.startswith("package "):
                import_lines.append(line)
    elif language == "rust":
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("use ") or stripped.startswith("extern crate"):
                import_lines.append(line)

    return import_lines[:50]  # Cap to avoid over-long import sections


def _find_decorators_before_line(lines: list[str], line_index: int, language: str) -> list[str]:
    """Find decorator lines immediately preceding the given line index."""
    decorators: list[str] = []
    idx = line_index - 1
    while idx >= 0:
        stripped = lines[idx].strip()
        if language == "python" and stripped.startswith("@"):
            decorators.insert(0, lines[idx])
            idx -= 1
        elif language in ("javascript", "typescript") and stripped.startswith("@"):
            decorators.insert(0, lines[idx])
            idx -= 1
        else:
            break
    return decorators


def _extract_docstring(lines: list[str], body_start: int, language: str) -> Optional[str]:
    """Try to extract a docstring from the beginning of a function/class body."""
    if body_start >= len(lines):
        return None

    if language == "python":
        # Look for triple-quoted string at start of body
        joined = " ".join(lines[body_start : body_start + 10])
        match = re.search(r'"""(.*?)"""', joined, re.DOTALL)
        if match:
            return match.group(1).strip()[:400]
        match = re.search(r"'''(.*?)'''", joined, re.DOTALL)
        if match:
            return match.group(1).strip()[:400]
    elif language in ("javascript", "typescript", "java", "go", "rust", "c", "cpp"):
        # Look for /** ... */ or // comment block
        idx = body_start - 1
        comment_lines: list[str] = []
        while idx >= 0:
            stripped = lines[idx].strip()
            if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
                comment_lines.insert(0, stripped.lstrip("/*").strip())
                idx -= 1
            else:
                break
        if comment_lines:
            return " ".join(comment_lines)[:400]
    return None


def chunk_file(
    file_path: Path,
    content: str,
    symbols: list[SymbolNode],
    settings,
    repo_path: Optional[Path] = None,
) -> list[CodeChunk]:
    """Chunk a single source file into semantically meaningful CodeChunks."""
    ext = file_path.suffix.lower()
    rel_path = str(file_path.relative_to(repo_path)) if repo_path else str(file_path)
    language = EXTENSION_TO_LANGUAGE.get(ext, "unknown")
    lines = content.split("\n")

    chunks: list[CodeChunk] = []

    # --- Config / data files: one chunk per file ---
    if ext in WHOLE_FILE_EXTENSIONS or file_path.name in ("Dockerfile", "Makefile", "Procfile"):
        tokens = count_tokens(content)
        if tokens > 0:
            chunks.append(
                _make_chunk(
                    file_path=rel_path,
                    language=language if language != "unknown" else _guess_language(file_path),
                    start_line=1,
                    end_line=len(lines),
                    content=content,
                    chunk_type=ChunkType.CONFIG,
                    settings=settings,
                )
            )
        return chunks

    # --- Markdown / RST: chunk by heading ---
    if ext in MARKDOWN_EXTENSIONS:
        return _chunk_markdown(rel_path, content, lines, settings)

    # --- Source code: chunk by AST symbol boundaries ---
    if not symbols:
        # No symbols extracted — chunk by lines
        return _chunk_by_lines(rel_path, language, content, lines, settings)

    import_lines = _extract_imports_from_content(content, language)
    import_block = "\n".join(import_lines) if import_lines else ""

    # Build a map from line number → symbol for fast lookup
    # Sort symbols by start line
    sorted_symbols = sorted(symbols, key=lambda s: s.line_number)

    covered_lines: set[int] = set()

    for symbol in sorted_symbols:
        start_line = symbol.line_number
        # Determine end line from chunk_id format "file:start:end"
        end_line = _symbol_end_line(symbol, lines)

        if end_line <= start_line:
            end_line = min(start_line + 50, len(lines))

        # Check if this symbol is already covered by a parent
        if start_line in covered_lines:
            continue

        # Extract symbol content
        sym_lines = lines[start_line - 1 : end_line]
        sym_content = "\n".join(sym_lines)

        # Determine chunk type
        chunk_type = _symbol_type_to_chunk_type(symbol.symbol_type)

        # Build context: prepend class declaration for methods
        context_prefix = ""
        if symbol.symbol_type == "method" and symbol.qualified_name:
            parent = symbol.qualified_name.rsplit(".", 1)[0] if "." in symbol.qualified_name else None
            if parent:
                context_prefix = f"# Context: method of {parent}\n"

        # Prepend imports for functions (not methods — they inherit from class context)
        preamble = ""
        if chunk_type in (ChunkType.FUNCTION, ChunkType.MODULE) and import_block:
            preamble = import_block + "\n\n"

        full_content = context_prefix + preamble + sym_content

        # Check token budget
        tokens = count_tokens(full_content)
        if tokens < settings.chunk_min_tokens:
            # Too small — skip (will be included in module-level chunk)
            continue

        # Split if over max tokens (but keep logical units together)
        if tokens > settings.chunk_max_tokens:
            sub_chunks = _split_large_chunk(
                rel_path, language, full_content, start_line, end_line, symbol, settings
            )
            chunks.extend(sub_chunks)
        else:
            # Find docstring
            docstring = _extract_docstring(sym_lines, 1, language)

            # Find decorators
            decorators = _find_decorators_before_line(lines, start_line - 1, language)

            chunk = _make_chunk(
                file_path=rel_path,
                language=language,
                start_line=start_line,
                end_line=end_line,
                content=full_content,
                chunk_type=chunk_type,
                name=symbol.name,
                parent_name=_extract_parent_name(symbol),
                signature=_extract_signature(sym_lines, language),
                docstring=docstring,
                decorators=[d.strip() for d in decorators],
                imports=import_lines,
                settings=settings,
            )
            chunks.append(chunk)

        # Mark these lines as covered
        for ln in range(start_line, end_line + 1):
            covered_lines.add(ln)

    # --- Module-level chunk: everything not covered by a symbol ---
    module_lines: list[str] = []
    module_start: Optional[int] = None

    for i, line in enumerate(lines, start=1):
        if i not in covered_lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                if module_start is None:
                    module_start = i
                module_lines.append(line)

    if module_lines and module_start is not None:
        module_content = "\n".join(module_lines)
        tokens = count_tokens(module_content)
        if tokens >= settings.chunk_min_tokens:
            chunks.append(
                _make_chunk(
                    file_path=rel_path,
                    language=language,
                    start_line=module_start,
                    end_line=len(lines),
                    content=module_content,
                    chunk_type=ChunkType.MODULE,
                    settings=settings,
                )
            )

    return chunks


def chunk_all_files(
    source_files: list[Path],
    all_symbols: dict[str, list[SymbolNode]],
    repo_path: Path,
    settings,
) -> list[CodeChunk]:
    """Chunk all source files in the repository."""
    all_chunks: list[CodeChunk] = []
    for file_path in source_files:
        try:
            content = file_path.read_text(errors="replace")
            rel_path = str(file_path.relative_to(repo_path))
            symbols = all_symbols.get(rel_path, [])
            file_chunks = chunk_file(file_path, content, symbols, settings, repo_path)
            all_chunks.extend(file_chunks)
        except Exception as exc:
            logger.warning("chunker.failed", path=str(file_path), error=str(exc))

    logger.info("chunker.complete", total_chunks=len(all_chunks), total_files=len(source_files))
    return all_chunks


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_chunk(
    file_path: str,
    language: str,
    start_line: int,
    end_line: int,
    content: str,
    chunk_type: ChunkType,
    settings=None,
    name: Optional[str] = None,
    parent_name: Optional[str] = None,
    signature: Optional[str] = None,
    docstring: Optional[str] = None,
    decorators: Optional[list[str]] = None,
    imports: Optional[list[str]] = None,
) -> CodeChunk:
    """Create a CodeChunk with computed id, token_count, and content_hash."""
    chunk_id = f"{file_path}:{start_line}:{end_line}"
    tokens = count_tokens(content)
    chash = content_hash(content)

    return CodeChunk(
        id=chunk_id,
        file_path=file_path,
        language=language,
        start_line=start_line,
        end_line=end_line,
        content=content,
        chunk_type=chunk_type,
        name=name,
        parent_name=parent_name,
        signature=signature,
        docstring=docstring,
        decorators=decorators or [],
        imports=imports or [],
        token_count=tokens,
        content_hash=chash,
    )


def _symbol_end_line(symbol: SymbolNode, lines: list[str]) -> int:
    """Determine the end line of a symbol from its chunk_id or heuristics."""
    # chunk_id format: "file:start:end"
    parts = symbol.chunk_id.split(":")
    if len(parts) >= 3:
        try:
            end = int(parts[-1])
            return min(end, len(lines))
        except ValueError:
            pass

    # Fallback: use indentation heuristic for Python-like languages
    start = symbol.line_number - 1  # 0-indexed
    if start >= len(lines):
        return len(lines)

    # Find the end by looking for dedent / blank line patterns
    # Simple approach: scan forward and look for line at same or lower indent
    if start >= len(lines):
        return len(lines)

    base_indent = len(lines[start]) - len(lines[start].lstrip())
    end = start + 1
    while end < len(lines):
        line = lines[end]
        stripped = line.strip()
        if not stripped:
            end += 1
            continue
        current_indent = len(line) - len(line.lstrip())
        if current_indent <= base_indent and stripped and not stripped.startswith("#"):
            break
        end += 1

    return min(end, len(lines))


def _symbol_type_to_chunk_type(symbol_type: str) -> ChunkType:
    mapping = {
        "function": ChunkType.FUNCTION,
        "method": ChunkType.METHOD,
        "class": ChunkType.CLASS,
        "interface": ChunkType.CLASS,
        "struct": ChunkType.CLASS,
        "enum": ChunkType.CLASS,
        "trait": ChunkType.CLASS,
        "type": ChunkType.SCHEMA,
        "impl": ChunkType.CLASS,
    }
    return mapping.get(symbol_type, ChunkType.UNKNOWN)


def _extract_parent_name(symbol: SymbolNode) -> Optional[str]:
    """Extract the parent class/module name from a symbol."""
    if "." in symbol.qualified_name:
        return symbol.qualified_name.rsplit(".", 1)[0]
    if "::" in symbol.qualified_name:
        return symbol.qualified_name.rsplit("::", 1)[0]
    return None


def _extract_signature(lines: list[str], language: str) -> Optional[str]:
    """Extract the function/class signature (first non-empty line)."""
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith(("#", "//", "/*", "*")):
            return stripped[:200]
    return None


def _split_large_chunk(
    file_path: str,
    language: str,
    content: str,
    start_line: int,
    end_line: int,
    symbol: SymbolNode,
    settings,
) -> list[CodeChunk]:
    """Split an oversized chunk into smaller pieces at logical boundaries."""
    chunks: list[CodeChunk] = []
    lines = content.split("\n")
    target = settings.chunk_target_tokens
    max_tok = settings.chunk_max_tokens

    current_lines: list[str] = []
    current_start = start_line

    for i, line in enumerate(lines):
        current_lines.append(line)
        tokens = count_tokens("\n".join(current_lines))

        if tokens >= target:
            # Try to find a logical break point (blank line or dedented line)
            chunk_content = "\n".join(current_lines)
            chunk_end = current_start + len(current_lines) - 1
            if count_tokens(chunk_content) >= settings.chunk_min_tokens:
                chunks.append(
                    _make_chunk(
                        file_path=file_path,
                        language=language,
                        start_line=current_start,
                        end_line=chunk_end,
                        content=chunk_content,
                        chunk_type=_symbol_type_to_chunk_type(symbol.symbol_type),
                        name=symbol.name,
                        settings=settings,
                    )
                )
            current_start = chunk_end + 1
            current_lines = []

    # Remaining lines
    if current_lines:
        remaining = "\n".join(current_lines)
        if count_tokens(remaining) >= settings.chunk_min_tokens:
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    language=language,
                    start_line=current_start,
                    end_line=end_line,
                    content=remaining,
                    chunk_type=_symbol_type_to_chunk_type(symbol.symbol_type),
                    name=symbol.name,
                    settings=settings,
                )
            )

    return chunks if chunks else [
        _make_chunk(
            file_path=file_path,
            language=language,
            start_line=start_line,
            end_line=end_line,
            content=content,
            chunk_type=_symbol_type_to_chunk_type(symbol.symbol_type),
            name=symbol.name,
            settings=settings,
        )
    ]


def _chunk_by_lines(
    file_path: str,
    language: str,
    content: str,
    lines: list[str],
    settings,
) -> list[CodeChunk]:
    """Chunk a file purely by line count when AST parsing is unavailable."""
    chunks: list[CodeChunk] = []
    target = settings.chunk_target_tokens
    current_lines: list[str] = []
    current_start = 1

    for i, line in enumerate(lines, start=1):
        current_lines.append(line)
        tokens = count_tokens("\n".join(current_lines))
        if tokens >= target:
            chunk_content = "\n".join(current_lines)
            if count_tokens(chunk_content) >= settings.chunk_min_tokens:
                chunks.append(
                    _make_chunk(
                        file_path=file_path,
                        language=language,
                        start_line=current_start,
                        end_line=i,
                        content=chunk_content,
                        chunk_type=ChunkType.UNKNOWN,
                        settings=settings,
                    )
                )
            current_start = i + 1
            current_lines = []

    if current_lines:
        remaining = "\n".join(current_lines)
        if count_tokens(remaining) >= settings.chunk_min_tokens:
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    language=language,
                    start_line=current_start,
                    end_line=len(lines),
                    content=remaining,
                    chunk_type=ChunkType.UNKNOWN,
                    settings=settings,
                )
            )

    return chunks


def _chunk_markdown(
    file_path: str,
    content: str,
    lines: list[str],
    settings,
) -> list[CodeChunk]:
    """Chunk a Markdown file by ## heading sections."""
    chunks: list[CodeChunk] = []
    section_lines: list[str] = []
    section_start = 1

    heading_re = re.compile(r"^#{1,3}\s+")

    for i, line in enumerate(lines, start=1):
        if heading_re.match(line):
            # Flush current section if it has content
            if section_lines:
                section_content = "\n".join(section_lines).strip()
                if section_content and count_tokens(section_content) >= 3:
                    chunks.append(
                        _make_chunk(
                            file_path=file_path,
                            language="markdown",
                            start_line=section_start,
                            end_line=i - 1,
                            content=section_content,
                            chunk_type=ChunkType.DOCUMENTATION,
                            settings=settings,
                        )
                    )
            section_start = i
            section_lines = [line]
        else:
            section_lines.append(line)

    # Final section
    if section_lines:
        section_content = "\n".join(section_lines).strip()
        if section_content and count_tokens(section_content) >= 3:
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    language="markdown",
                    start_line=section_start,
                    end_line=len(lines),
                    content=section_content,
                    chunk_type=ChunkType.DOCUMENTATION,
                    settings=settings,
                )
            )

    return chunks


def _guess_language(file_path: Path) -> str:
    """Guess the language of a file from its name when extension doesn't match."""
    name = file_path.name.lower()
    if name in ("dockerfile",):
        return "dockerfile"
    if name in ("makefile",):
        return "makefile"
    if name in ("jenkinsfile",):
        return "groovy"
    return "unknown"

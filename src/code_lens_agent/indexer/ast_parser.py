from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from code_lens_agent.indexer.language_detector import LanguageInfo
from code_lens_agent.models.schemas import SymbolNode
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

# Mapping from file extension to tree-sitter language name
EXTENSION_TO_TS_LANG: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "c_sharp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
}


def get_tree_sitter_parser(ext: str):
    """Get a tree-sitter parser for the given file extension.

    Returns None if the language is not supported.
    Uses individual tree-sitter language packages (tree-sitter >= 0.24).
    """
    lang_name = EXTENSION_TO_TS_LANG.get(ext.lower())
    if not lang_name:
        return None
    try:
        from tree_sitter import Language, Parser

        _LANG_MODULE_MAP = {
            "python": "tree_sitter_python",
            "javascript": "tree_sitter_javascript",
            "typescript": "tree_sitter_typescript",
            "tsx": "tree_sitter_typescript",
            "go": "tree_sitter_go",
            "rust": "tree_sitter_rust",
            "java": "tree_sitter_java",
        }
        module_name = _LANG_MODULE_MAP.get(lang_name)
        if not module_name:
            return None

        import importlib
        lang_module = importlib.import_module(module_name)

        # tree-sitter-typescript exposes separate typescript() and tsx() functions
        if lang_name == "tsx":
            lang_func = getattr(lang_module, "language_tsx", None) or getattr(lang_module, "tsx", None) or getattr(lang_module, "language", None)
        elif lang_name == "typescript":
            lang_func = getattr(lang_module, "language_typescript", None) or getattr(lang_module, "typescript", None) or getattr(lang_module, "language", None)
        else:
            lang_func = getattr(lang_module, "language", None)

        if lang_func is None:
            return None

        # tree-sitter >= 0.24 API: Language(capsule) + Parser(language)
        language = Language(lang_func())
        parser = Parser(language)
        return parser
    except Exception as exc:
        logger.debug("tree_sitter.unavailable", ext=ext, error=str(exc))
        return None


def parse_file(
    file_path: Path,
    content: str,
    lang_info: LanguageInfo,
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Parse a source file and extract symbols and imports.

    Returns:
        (symbols, imports) where:
            symbols: list of SymbolNode objects
            imports: list of dicts with keys: source, names, line
    """
    ext = file_path.suffix.lower()

    # Try tree-sitter first
    parser = get_tree_sitter_parser(ext)
    if parser is not None:
        try:
            return _parse_with_tree_sitter(parser, file_path, content, ext)
        except Exception as exc:
            logger.warning(
                "ast_parser.tree_sitter_failed",
                path=str(file_path),
                error=str(exc),
            )

    # Fall back to regex-based extraction
    return _parse_with_regex(file_path, content, ext)


# ---------------------------------------------------------------------------
# Tree-sitter based parsing
# ---------------------------------------------------------------------------

def _parse_with_tree_sitter(
    parser,
    file_path: Path,
    content: str,
    ext: str,
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Use tree-sitter to extract symbols from source code."""
    tree = parser.parse(content.encode("utf-8", errors="replace"))
    root = tree.root_node

    symbols: list[SymbolNode] = []
    imports: list[dict[str, Any]] = []
    file_path_str = str(file_path)

    if ext == ".py":
        symbols, imports = _extract_python(root, content, file_path_str)
    elif ext in (".js", ".jsx"):
        symbols, imports = _extract_javascript(root, content, file_path_str)
    elif ext in (".ts", ".tsx"):
        symbols, imports = _extract_typescript(root, content, file_path_str)
    elif ext == ".go":
        symbols, imports = _extract_go(root, content, file_path_str)
    elif ext == ".rs":
        symbols, imports = _extract_rust(root, content, file_path_str)
    elif ext == ".java":
        symbols, imports = _extract_java(root, content, file_path_str)
    else:
        # Generic extraction: look for common node types
        symbols, imports = _extract_generic(root, content, file_path_str)

    return symbols, imports


def _node_text(node, content: str) -> str:
    """Extract the text of a tree-sitter node."""
    return content[node.start_byte:node.end_byte]


def _get_docstring_python(node, content: str) -> Optional[str]:
    """Extract Python docstring from a function/class body."""
    # Body is typically the last child
    for child in node.children:
        if child.type == "block":
            for stmt in child.children:
                if stmt.type == "expression_statement":
                    for expr in stmt.children:
                        if expr.type == "string":
                            text = _node_text(expr, content).strip("\"' \t\n")
                            return text[:500]  # cap docstring length
    return None


def _extract_python(
    root, content: str, file_path: str
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Extract Python functions, classes, and imports."""
    symbols: list[SymbolNode] = []
    imports: list[dict[str, Any]] = []
    lines = content.split("\n")

    def walk(node, parent_class: Optional[str] = None):
        if node.type == "function_definition":
            name_node = node.child_by_field_name("name")
            if name_node:
                func_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                sym_type = "method" if parent_class else "function"
                qualified = f"{parent_class}.{func_name}" if parent_class else func_name
                chunk_id = f"{file_path}:{line}:{node.end_point[0] + 1}"
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{func_name}",
                        name=func_name,
                        qualified_name=qualified,
                        file_path=file_path,
                        line_number=line,
                        symbol_type=sym_type,
                        chunk_id=chunk_id,
                    )
                )

        elif node.type == "class_definition":
            name_node = node.child_by_field_name("name")
            if name_node:
                class_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                chunk_id = f"{file_path}:{line}:{node.end_point[0] + 1}"
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{class_name}",
                        name=class_name,
                        qualified_name=class_name,
                        file_path=file_path,
                        line_number=line,
                        symbol_type="class",
                        chunk_id=chunk_id,
                    )
                )
                for child in node.children:
                    walk(child, parent_class=class_name)
                return

        elif node.type == "import_statement":
            # import foo, import foo as bar
            names = []
            for child in node.children:
                if child.type == "dotted_name":
                    names.append(_node_text(child, content))
                elif child.type == "aliased_import":
                    for subchild in child.children:
                        if subchild.type == "dotted_name":
                            names.append(_node_text(subchild, content))
                            break
            if names:
                imports.append(
                    {"source": names[0], "names": names, "line": node.start_point[0] + 1}
                )

        elif node.type == "import_from_statement":
            source = ""
            names = []
            for child in node.children:
                if child.type == "relative_import":
                    source = _node_text(child, content)
                elif child.type == "dotted_name" and not source:
                    source = _node_text(child, content)
                elif child.type == "import":
                    pass
                elif child.type == "wildcard_import":
                    names.append("*")
                elif child.type == "dotted_name" and source:
                    names.append(_node_text(child, content))
                elif child.type == "aliased_import":
                    for subchild in child.children:
                        if subchild.type == "dotted_name":
                            names.append(_node_text(subchild, content))
                            break
            imports.append({"source": source, "names": names, "line": node.start_point[0] + 1})
            return

        for child in node.children:
            walk(child, parent_class=parent_class)

    walk(root)
    return symbols, imports


def _extract_javascript(
    root, content: str, file_path: str
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Extract JavaScript functions, classes, and imports."""
    symbols: list[SymbolNode] = []
    imports: list[dict[str, Any]] = []

    def walk(node, parent_class: Optional[str] = None):
        if node.type in ("function_declaration", "function"):
            name_node = node.child_by_field_name("name")
            if name_node:
                func_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                sym_type = "method" if parent_class else "function"
                qualified = f"{parent_class}.{func_name}" if parent_class else func_name
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{func_name}",
                        name=func_name,
                        qualified_name=qualified,
                        file_path=file_path,
                        line_number=line,
                        symbol_type=sym_type,
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )

        elif node.type == "lexical_declaration":
            # const/let foo = function / arrow function
            for child in node.children:
                if child.type == "variable_declarator":
                    name_node = child.child_by_field_name("name")
                    value_node = child.child_by_field_name("value")
                    if name_node and value_node and value_node.type in (
                        "arrow_function",
                        "function",
                    ):
                        func_name = _node_text(name_node, content)
                        line = node.start_point[0] + 1
                        symbols.append(
                            SymbolNode(
                                id=f"{file_path}:{func_name}",
                                name=func_name,
                                qualified_name=func_name,
                                file_path=file_path,
                                line_number=line,
                                symbol_type="function",
                                chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                            )
                        )

        elif node.type == "class_declaration":
            name_node = node.child_by_field_name("name")
            if name_node:
                class_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{class_name}",
                        name=class_name,
                        qualified_name=class_name,
                        file_path=file_path,
                        line_number=line,
                        symbol_type="class",
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )
                for child in node.children:
                    walk(child, parent_class=class_name)
                return

        elif node.type == "method_definition":
            name_node = node.child_by_field_name("name")
            if name_node and parent_class:
                method_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{parent_class}.{method_name}",
                        name=method_name,
                        qualified_name=f"{parent_class}.{method_name}",
                        file_path=file_path,
                        line_number=line,
                        symbol_type="method",
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )

        elif node.type == "import_statement":
            source = ""
            names: list[str] = []
            for child in node.children:
                if child.type == "string":
                    source = _node_text(child, content).strip("\"'")
                elif child.type == "import_clause":
                    for sub in child.children:
                        if sub.type == "identifier":
                            names.append(_node_text(sub, content))
                        elif sub.type == "named_imports":
                            for item in sub.children:
                                if item.type == "import_specifier":
                                    for n in item.children:
                                        if n.type == "identifier":
                                            names.append(_node_text(n, content))
                                            break
                        elif sub.type == "namespace_import":
                            names.append("*")
            if source:
                imports.append({"source": source, "names": names, "line": node.start_point[0] + 1})
            return

        for child in node.children:
            walk(child, parent_class=parent_class)

    walk(root)
    return symbols, imports


def _extract_typescript(
    root, content: str, file_path: str
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Extract TypeScript symbols (builds on JS extraction, adds interfaces/types)."""
    symbols, imports = _extract_javascript(root, content, file_path)

    def walk_ts(node):
        if node.type == "interface_declaration":
            name_node = node.child_by_field_name("name")
            if name_node:
                iface_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{iface_name}",
                        name=iface_name,
                        qualified_name=iface_name,
                        file_path=file_path,
                        line_number=line,
                        symbol_type="interface",
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )
        elif node.type == "type_alias_declaration":
            name_node = node.child_by_field_name("name")
            if name_node:
                type_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{type_name}",
                        name=type_name,
                        qualified_name=type_name,
                        file_path=file_path,
                        line_number=line,
                        symbol_type="type",
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )
        for child in node.children:
            walk_ts(child)

    walk_ts(root)
    return symbols, imports


def _extract_go(
    root, content: str, file_path: str
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Extract Go functions, methods, types, and imports."""
    symbols: list[SymbolNode] = []
    imports: list[dict[str, Any]] = []

    def walk(node):
        if node.type == "function_declaration":
            name_node = node.child_by_field_name("name")
            if name_node:
                func_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{func_name}",
                        name=func_name,
                        qualified_name=func_name,
                        file_path=file_path,
                        line_number=line,
                        symbol_type="function",
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )

        elif node.type == "method_declaration":
            name_node = node.child_by_field_name("name")
            receiver = node.child_by_field_name("receiver")
            receiver_type = ""
            if receiver:
                # Extract receiver type name
                receiver_text = _node_text(receiver, content)
                match = re.search(r"\*?(\w+)", receiver_text)
                if match:
                    receiver_type = match.group(1)
            if name_node:
                method_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                qualified = f"{receiver_type}.{method_name}" if receiver_type else method_name
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{qualified}",
                        name=method_name,
                        qualified_name=qualified,
                        file_path=file_path,
                        line_number=line,
                        symbol_type="method",
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )

        elif node.type == "type_declaration":
            for child in node.children:
                if child.type == "type_spec":
                    name_node = child.child_by_field_name("name")
                    if name_node:
                        type_name = _node_text(name_node, content)
                        line = node.start_point[0] + 1
                        symbols.append(
                            SymbolNode(
                                id=f"{file_path}:{type_name}",
                                name=type_name,
                                qualified_name=type_name,
                                file_path=file_path,
                                line_number=line,
                                symbol_type="type",
                                chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                            )
                        )

        elif node.type == "import_declaration":
            for child in node.children:
                if child.type == "import_spec":
                    path_node = child.child_by_field_name("path")
                    if path_node:
                        source = _node_text(path_node, content).strip('"')
                        pkg_name = source.split("/")[-1]
                        imports.append(
                            {
                                "source": source,
                                "names": [pkg_name],
                                "line": node.start_point[0] + 1,
                            }
                        )
                elif child.type == "import_spec_list":
                    for spec in child.children:
                        if spec.type == "import_spec":
                            path_node = spec.child_by_field_name("path")
                            if path_node:
                                source = _node_text(path_node, content).strip('"')
                                pkg_name = source.split("/")[-1]
                                imports.append(
                                    {
                                        "source": source,
                                        "names": [pkg_name],
                                        "line": spec.start_point[0] + 1,
                                    }
                                )
            return

        for child in node.children:
            walk(child)

    walk(root)
    return symbols, imports


def _extract_rust(
    root, content: str, file_path: str
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Extract Rust functions, structs, enums, traits, and use declarations."""
    symbols: list[SymbolNode] = []
    imports: list[dict[str, Any]] = []

    def walk(node, parent_struct: Optional[str] = None):
        if node.type == "function_item":
            name_node = node.child_by_field_name("name")
            if name_node:
                func_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                qualified = f"{parent_struct}::{func_name}" if parent_struct else func_name
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{qualified}",
                        name=func_name,
                        qualified_name=qualified,
                        file_path=file_path,
                        line_number=line,
                        symbol_type="method" if parent_struct else "function",
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )

        elif node.type in ("struct_item", "enum_item", "trait_item", "impl_item"):
            name_node = node.child_by_field_name("name")
            type_map = {
                "struct_item": "struct",
                "enum_item": "enum",
                "trait_item": "trait",
                "impl_item": "impl",
            }
            sym_type = type_map.get(node.type, "type")
            if name_node:
                struct_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{struct_name}",
                        name=struct_name,
                        qualified_name=struct_name,
                        file_path=file_path,
                        line_number=line,
                        symbol_type=sym_type,
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )
                for child in node.children:
                    walk(child, parent_struct=struct_name)
                return

        elif node.type == "use_declaration":
            use_text = _node_text(node, content)
            # Strip 'use' keyword and semicolon
            use_path = re.sub(r"^use\s+", "", use_text).strip().rstrip(";")
            parts = use_path.split("::")
            source = "::".join(parts[:-1])
            name = parts[-1].strip("{} ")
            imports.append(
                {"source": source, "names": [name], "line": node.start_point[0] + 1}
            )
            return

        for child in node.children:
            walk(child, parent_struct=parent_struct)

    walk(root)
    return symbols, imports


def _extract_java(
    root, content: str, file_path: str
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Extract Java classes, methods, and imports."""
    symbols: list[SymbolNode] = []
    imports: list[dict[str, Any]] = []

    def walk(node, parent_class: Optional[str] = None):
        if node.type in ("class_declaration", "interface_declaration", "enum_declaration"):
            name_node = node.child_by_field_name("name")
            if name_node:
                class_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                sym_type = node.type.replace("_declaration", "")
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{class_name}",
                        name=class_name,
                        qualified_name=class_name,
                        file_path=file_path,
                        line_number=line,
                        symbol_type=sym_type,
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )
                for child in node.children:
                    walk(child, parent_class=class_name)
                return

        elif node.type == "method_declaration":
            name_node = node.child_by_field_name("name")
            if name_node:
                method_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                qualified = f"{parent_class}.{method_name}" if parent_class else method_name
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{qualified}",
                        name=method_name,
                        qualified_name=qualified,
                        file_path=file_path,
                        line_number=line,
                        symbol_type="method",
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )

        elif node.type == "import_declaration":
            import_text = _node_text(node, content)
            match = re.search(r"import\s+(static\s+)?([^;]+);", import_text)
            if match:
                full_path = match.group(2).strip()
                parts = full_path.split(".")
                source = ".".join(parts[:-1])
                name = parts[-1]
                imports.append(
                    {"source": source, "names": [name], "line": node.start_point[0] + 1}
                )
            return

        for child in node.children:
            walk(child, parent_class=parent_class)

    walk(root)
    return symbols, imports


def _extract_generic(
    root, content: str, file_path: str
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Generic tree-sitter extraction for unknown language grammars."""
    symbols: list[SymbolNode] = []
    imports: list[dict[str, Any]] = []

    # Look for function and class-like nodes by common names
    function_types = {
        "function_definition",
        "function_declaration",
        "method_definition",
        "method_declaration",
        "arrow_function",
    }
    class_types = {"class_definition", "class_declaration"}

    def walk(node):
        if node.type in function_types or node.type in class_types:
            name_node = node.child_by_field_name("name")
            if name_node:
                sym_name = _node_text(name_node, content)
                line = node.start_point[0] + 1
                sym_type = "function" if node.type in function_types else "class"
                symbols.append(
                    SymbolNode(
                        id=f"{file_path}:{sym_name}",
                        name=sym_name,
                        qualified_name=sym_name,
                        file_path=file_path,
                        line_number=line,
                        symbol_type=sym_type,
                        chunk_id=f"{file_path}:{line}:{node.end_point[0] + 1}",
                    )
                )
        for child in node.children:
            walk(child)

    walk(root)
    return symbols, imports


# ---------------------------------------------------------------------------
# Regex-based fallback parsing
# ---------------------------------------------------------------------------

# Language-specific regex patterns: (symbol_type, pattern, name_group)
REGEX_PATTERNS: dict[str, list[tuple[str, re.Pattern, int]]] = {
    "python": [
        ("function", re.compile(r"^(?:async\s+)?def\s+(\w+)\s*\(", re.MULTILINE), 1),
        ("class", re.compile(r"^class\s+(\w+)", re.MULTILINE), 1),
    ],
    "javascript": [
        ("function", re.compile(r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(", re.MULTILINE), 1),
        ("class", re.compile(r"^(?:export\s+)?class\s+(\w+)", re.MULTILINE), 1),
        ("function", re.compile(r"^(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(", re.MULTILINE), 1),
    ],
    "typescript": [
        ("function", re.compile(r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*[<(]", re.MULTILINE), 1),
        ("class", re.compile(r"^(?:export\s+)?(?:abstract\s+)?class\s+(\w+)", re.MULTILINE), 1),
        ("interface", re.compile(r"^(?:export\s+)?interface\s+(\w+)", re.MULTILINE), 1),
        ("type", re.compile(r"^(?:export\s+)?type\s+(\w+)\s*=", re.MULTILINE), 1),
        ("function", re.compile(r"^(?:export\s+)?(?:const|let)\s+(\w+)\s*=\s*(?:async\s+)?\(", re.MULTILINE), 1),
    ],
    "go": [
        ("function", re.compile(r"^func\s+(\w+)\s*\(", re.MULTILINE), 1),
        ("method", re.compile(r"^func\s+\(\w+\s+\*?(\w+)\)\s+(\w+)\s*\(", re.MULTILINE), 2),
        ("type", re.compile(r"^type\s+(\w+)\s+(?:struct|interface)", re.MULTILINE), 1),
    ],
    "rust": [
        ("function", re.compile(r"^(?:pub\s+)?(?:async\s+)?fn\s+(\w+)\s*[<(]", re.MULTILINE), 1),
        ("struct", re.compile(r"^(?:pub\s+)?struct\s+(\w+)", re.MULTILINE), 1),
        ("enum", re.compile(r"^(?:pub\s+)?enum\s+(\w+)", re.MULTILINE), 1),
        ("trait", re.compile(r"^(?:pub\s+)?trait\s+(\w+)", re.MULTILINE), 1),
    ],
    "java": [
        ("class", re.compile(r"^(?:public\s+)?(?:abstract\s+)?class\s+(\w+)", re.MULTILINE), 1),
        ("interface", re.compile(r"^(?:public\s+)?interface\s+(\w+)", re.MULTILINE), 1),
        ("method", re.compile(r"^\s+(?:public|private|protected|static).*?(\w+)\s*\(", re.MULTILINE), 1),
    ],
    "ruby": [
        ("class", re.compile(r"^class\s+(\w+)", re.MULTILINE), 1),
        ("function", re.compile(r"^\s*def\s+(\w+)", re.MULTILINE), 1),
    ],
    "php": [
        ("class", re.compile(r"^class\s+(\w+)", re.MULTILINE), 1),
        ("function", re.compile(r"^(?:public|private|protected|static|\s)*function\s+(\w+)\s*\(", re.MULTILINE), 1),
    ],
}

IMPORT_PATTERNS: dict[str, list[tuple[re.Pattern, str]]] = {
    "python": [
        (re.compile(r"^from\s+([\w.]+)\s+import\s+(.+)$", re.MULTILINE), "from_import"),
        (re.compile(r"^import\s+([\w.,\s]+)$", re.MULTILINE), "import"),
    ],
    "javascript": [
        (re.compile(r"""^import\s+.*?from\s+['"]([^'"]+)['"]""", re.MULTILINE), "es_import"),
        (re.compile(r"""require\s*\(\s*['"]([^'"]+)['"]\s*\)""", re.MULTILINE), "require"),
    ],
    "typescript": [
        (re.compile(r"""^import\s+.*?from\s+['"]([^'"]+)['"]""", re.MULTILINE), "es_import"),
    ],
    "go": [
        (re.compile(r'^\s*"([^"]+)"', re.MULTILINE), "go_import"),
    ],
    "rust": [
        (re.compile(r"^use\s+([\w:]+)", re.MULTILINE), "use"),
    ],
    "java": [
        (re.compile(r"^import\s+([\w.]+);", re.MULTILINE), "java_import"),
    ],
}


def _parse_with_regex(
    file_path: Path,
    content: str,
    ext: str,
) -> tuple[list[SymbolNode], list[dict[str, Any]]]:
    """Fallback regex-based symbol extraction."""
    from code_lens_agent.indexer.language_detector import EXTENSION_TO_LANGUAGE

    lang = EXTENSION_TO_LANGUAGE.get(ext.lower(), "unknown")
    symbols: list[SymbolNode] = []
    imports: list[dict[str, Any]] = []
    file_path_str = str(file_path)
    lines = content.split("\n")

    # Extract symbols
    patterns = REGEX_PATTERNS.get(lang, [])
    for sym_type, pattern, name_group in patterns:
        for match in pattern.finditer(content):
            name = match.group(name_group)
            if not name or len(name) < 2:
                continue
            line_no = content[: match.start()].count("\n") + 1
            symbols.append(
                SymbolNode(
                    id=f"{file_path_str}:{name}",
                    name=name,
                    qualified_name=name,
                    file_path=file_path_str,
                    line_number=line_no,
                    symbol_type=sym_type,
                    chunk_id=f"{file_path_str}:{line_no}:{line_no + 10}",
                )
            )

    # Extract imports
    import_patterns = IMPORT_PATTERNS.get(lang, [])
    for pattern, imp_type in import_patterns:
        for match in pattern.finditer(content):
            line_no = content[: match.start()].count("\n") + 1
            if imp_type == "from_import":
                source = match.group(1)
                names_str = match.group(2)
                names = [n.strip().split(" as ")[0].strip() for n in names_str.split(",")]
                imports.append({"source": source, "names": names, "line": line_no})
            elif imp_type == "import":
                names_str = match.group(1)
                names = [n.strip().split(" as ")[0].strip() for n in names_str.split(",")]
                for name in names:
                    imports.append({"source": name, "names": [name], "line": line_no})
            else:
                source = match.group(1)
                name = source.split("/")[-1].split(".")[-1]
                imports.append({"source": source, "names": [name], "line": line_no})

    return symbols, imports

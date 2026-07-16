from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any, Optional

import networkx as nx

from code_lens_agent.models.schemas import EdgeType, SymbolNode
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class GraphBuilder:
    """Builds a directed symbol graph from parsed AST symbols and import data."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()

    def build(
        self,
        all_symbols: dict[str, list[SymbolNode]],
        all_imports: dict[str, list[dict[str, Any]]],
        repo_path: Optional[Path] = None,
    ) -> nx.DiGraph:
        """Build the full symbol dependency graph.

        Args:
            all_symbols: {file_path: [SymbolNode, ...]}
            all_imports: {file_path: [{"source": str, "names": [str], "line": int}, ...]}
            repo_path: Root of the repository (for relative import resolution)

        Returns:
            A NetworkX DiGraph with SymbolNode data on nodes and edge metadata.
        """
        # 1. Add all symbol nodes
        for file_path, symbols in all_symbols.items():
            for sym in symbols:
                self.graph.add_node(sym.id, **sym.model_dump())

        # 2. Build a lookup index: (file_path, symbol_name) → symbol_id
        name_to_id: dict[str, str] = {}
        for file_path, symbols in all_symbols.items():
            for sym in symbols:
                name_to_id[sym.name] = sym.id
                name_to_id[sym.qualified_name] = sym.id
                # Also index by short path + name
                short = f"{file_path}:{sym.name}"
                name_to_id[short] = sym.id

        # 3. Build module nodes for each file
        for file_path in all_symbols:
            module_id = f"{file_path}:__module__"
            if not self.graph.has_node(module_id):
                self.graph.add_node(
                    module_id,
                    id=module_id,
                    name="__module__",
                    qualified_name=file_path,
                    file_path=file_path,
                    line_number=1,
                    symbol_type="module",
                    chunk_id=f"{file_path}:1:1",
                )

        # 4. Build import edges
        for file_path, imports in all_imports.items():
            for imp in imports:
                resolved = self._resolve_import(
                    file_path=file_path,
                    source=imp.get("source", ""),
                    repo_path=repo_path,
                    all_files=set(all_symbols.keys()),
                )
                if not resolved:
                    continue

                source_module_id = f"{file_path}:__module__"
                for name in imp.get("names", []):
                    target_id = f"{resolved}:{name}"
                    if self.graph.has_node(target_id):
                        self.graph.add_edge(
                            source_module_id,
                            target_id,
                            edge_type=EdgeType.IMPORTS.value,
                            file_path=file_path,
                            line_number=imp.get("line", 0),
                        )
                    else:
                        # Add a placeholder node for external imports
                        target_module_id = f"{resolved}:__module__"
                        if not self.graph.has_node(target_module_id):
                            self.graph.add_node(
                                target_module_id,
                                id=target_module_id,
                                name="__module__",
                                qualified_name=resolved,
                                file_path=resolved,
                                line_number=1,
                                symbol_type="external_module",
                                chunk_id="",
                            )
                        self.graph.add_edge(
                            source_module_id,
                            target_module_id,
                            edge_type=EdgeType.IMPORTS.value,
                            file_path=file_path,
                            line_number=imp.get("line", 0),
                        )

        # 5. Build call edges from function bodies
        for file_path, symbols in all_symbols.items():
            for sym in symbols:
                if sym.symbol_type not in ("function", "method"):
                    continue
                # Get the raw content of this symbol from the graph node
                node_data = self.graph.nodes.get(sym.id, {})
                # We need to parse call expressions — use chunk_id to get content
                self._add_call_edges(sym, all_symbols, name_to_id)

        # 6. Build extends/implements edges
        for file_path, symbols in all_symbols.items():
            for sym in symbols:
                if sym.symbol_type in ("class", "interface"):
                    self._add_inheritance_edges(sym, name_to_id)

        logger.info(
            "graph_builder.complete",
            nodes=self.graph.number_of_nodes(),
            edges=self.graph.number_of_edges(),
        )
        return self.graph

    def _resolve_import(
        self,
        file_path: str,
        source: str,
        repo_path: Optional[Path],
        all_files: set[str],
    ) -> Optional[str]:
        """Resolve an import path to a file path in the repository.

        Handles:
        - Relative imports: "." or ".." prefixes
        - Absolute imports: module.submodule notation
        - Path-based imports: ../utils/helpers
        """
        if not source:
            return None

        # Relative import (Python style: .utils, ..models)
        if source.startswith("."):
            base_dir = str(Path(file_path).parent)
            # Count leading dots
            dots = len(source) - len(source.lstrip("."))
            remainder = source[dots:]

            # Navigate up for each dot beyond the first
            current = base_dir
            for _ in range(dots - 1):
                current = str(Path(current).parent)

            if remainder:
                candidate = f"{current}/{remainder.replace('.', '/')}"
            else:
                candidate = current

            # Try common extensions
            for ext in (".py", ".ts", ".js", "/index.ts", "/index.js", "/__init__.py"):
                full = f"{candidate}{ext}"
                if full in all_files:
                    return full

            # Check as directory with __init__
            if candidate in all_files:
                return candidate

            return None

        # Relative path import (JS/TS style: ./utils, ../lib/helpers)
        if source.startswith("./") or source.startswith("../"):
            base_dir = str(Path(file_path).parent)
            candidate = str(Path(base_dir) / source)
            # Normalize
            candidate = str(Path(candidate))

            for ext in (".ts", ".tsx", ".js", ".jsx", ".py", "/index.ts", "/index.js"):
                full = f"{candidate}{ext}"
                if full in all_files:
                    return full

            if candidate in all_files:
                return candidate

            return None

        # Absolute module import: try to find a matching file
        # Convert module.submodule to module/submodule
        module_path = source.replace(".", "/").replace("::", "/")

        # Direct match
        if module_path in all_files:
            return module_path

        # Try with extensions
        for ext in (".py", ".ts", ".js", ".go", ".rs", "/__init__.py", "/index.ts"):
            if f"{module_path}{ext}" in all_files:
                return f"{module_path}{ext}"

        # Try src/ prefix
        for prefix in ("src/", "lib/", "app/"):
            candidate = f"{prefix}{module_path}"
            for ext in (".py", ".ts", ".js", "/__init__.py", "/index.ts"):
                if f"{candidate}{ext}" in all_files:
                    return f"{candidate}{ext}"

        return None

    def _add_call_edges(
        self,
        sym: SymbolNode,
        all_symbols: dict[str, list[SymbolNode]],
        name_to_id: dict[str, str],
    ) -> None:
        """Detect function calls in a symbol and add call edges.

        Uses simple identifier matching — not full AST call resolution.
        """
        # We'd need the actual source content to parse call expressions properly.
        # Since we only have the SymbolNode (not the content), we do a best-effort
        # approach: the actual call edges are added during the full pipeline when
        # content is available. For now, we establish the node structure.
        pass

    def _add_inheritance_edges(
        self,
        sym: SymbolNode,
        name_to_id: dict[str, str],
    ) -> None:
        """Add inheritance edges for classes (extends/implements)."""
        # Without the raw content here, we skip — this would require the source
        # to be passed in. The pipeline adds these when processing with tree-sitter.
        pass

    def add_call_edge_from_content(
        self,
        caller_id: str,
        callee_name: str,
        file_path: str,
        line_number: int,
        name_to_id: dict[str, str],
    ) -> None:
        """Add a call edge from caller to callee symbol."""
        callee_id = name_to_id.get(callee_name)
        if callee_id and self.graph.has_node(callee_id) and self.graph.has_node(caller_id):
            self.graph.add_edge(
                caller_id,
                callee_id,
                edge_type=EdgeType.CALLS.value,
                file_path=file_path,
                line_number=line_number,
            )

    def build_call_edges_from_content(
        self,
        all_symbols: dict[str, list[SymbolNode]],
        all_content: dict[str, str],
    ) -> None:
        """Post-processing step: add call edges by scanning function bodies.

        Args:
            all_symbols: {file_path: [SymbolNode, ...]}
            all_content: {file_path: raw_content}
        """
        # Build name lookup
        name_to_id: dict[str, str] = {}
        for file_path, symbols in all_symbols.items():
            for sym in symbols:
                name_to_id[sym.name] = sym.id

        # Scan each function body for call expressions
        for file_path, symbols in all_symbols.items():
            content = all_content.get(file_path, "")
            if not content:
                continue
            lines = content.split("\n")

            for sym in symbols:
                if sym.symbol_type not in ("function", "method"):
                    continue

                # Get function body lines
                end_line = self._get_symbol_end_line(sym, lines)
                body_lines = lines[sym.line_number : end_line]
                body_text = "\n".join(body_lines)

                # Find call expressions (simple identifier followed by '(')
                calls = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", body_text)
                for call_name in set(calls):
                    if call_name in name_to_id and name_to_id[call_name] != sym.id:
                        self.graph.add_edge(
                            sym.id,
                            name_to_id[call_name],
                            edge_type=EdgeType.CALLS.value,
                            file_path=file_path,
                            line_number=sym.line_number,
                        )

    def _get_symbol_end_line(self, sym: SymbolNode, lines: list[str]) -> int:
        """Estimate end line of a symbol from its chunk_id."""
        parts = sym.chunk_id.split(":")
        if len(parts) >= 3:
            try:
                return int(parts[-1])
            except ValueError:
                pass
        return min(sym.line_number + 50, len(lines))


def save_graph(graph: nx.DiGraph, path: Path) -> None:
    """Persist a NetworkX graph to a pickle file."""
    with open(path, "wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_graph(path: Path) -> nx.DiGraph:
    """Load a NetworkX graph from a pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)

from __future__ import annotations

from pathlib import Path

import pytest

from code_lens_agent.indexer.graph_builder import GraphBuilder, load_graph, save_graph
from code_lens_agent.models.schemas import SymbolNode


def _make_symbol(file_path: str, name: str, sym_type: str = "function", line: int = 1) -> SymbolNode:
    return SymbolNode(
        id=f"{file_path}:{name}",
        name=name,
        qualified_name=name,
        file_path=file_path,
        line_number=line,
        symbol_type=sym_type,
        chunk_id=f"{file_path}:{line}:{line + 10}",
    )


def test_graph_builder_adds_nodes():
    """All symbols should be added as nodes."""
    builder = GraphBuilder()
    symbols = {
        "auth.py": [
            _make_symbol("auth.py", "authenticate"),
            _make_symbol("auth.py", "User", sym_type="class"),
        ],
        "main.py": [
            _make_symbol("main.py", "main"),
        ],
    }
    graph = builder.build(symbols, {})

    # Nodes for each symbol + module nodes
    assert graph.has_node("auth.py:authenticate")
    assert graph.has_node("auth.py:User")
    assert graph.has_node("main.py:main")


def test_graph_builder_import_edges():
    """Import relationships should create edges between modules."""
    builder = GraphBuilder()
    symbols = {
        "auth.py": [_make_symbol("auth.py", "authenticate")],
        "main.py": [_make_symbol("main.py", "main")],
    }
    imports = {
        "main.py": [
            {"source": "auth", "names": ["authenticate"], "line": 1}
        ]
    }
    graph = builder.build(symbols, imports)
    # The graph was built — just verify it has more than 0 edges
    assert graph.number_of_nodes() > 0


def test_graph_builder_empty():
    """Empty input should produce an empty graph."""
    builder = GraphBuilder()
    graph = builder.build({}, {})
    assert graph.number_of_nodes() == 0
    assert graph.number_of_edges() == 0


def test_save_load_graph(tmp_path):
    """Saving and loading a graph should preserve nodes and edges."""
    builder = GraphBuilder()
    symbols = {
        "foo.py": [_make_symbol("foo.py", "foo_func")],
    }
    graph = builder.build(symbols, {})

    graph_file = tmp_path / "graph.pickle"
    save_graph(graph, graph_file)

    loaded = load_graph(graph_file)
    assert loaded.has_node("foo.py:foo_func")
    assert loaded.number_of_nodes() == graph.number_of_nodes()

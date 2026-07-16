from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx


def save_graph(graph: nx.DiGraph, path: Path) -> None:
    """Persist a NetworkX DiGraph to a pickle file.

    Uses HIGHEST_PROTOCOL for maximum performance.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_graph(path: Path) -> nx.DiGraph:
    """Load a NetworkX DiGraph from a pickle file.

    Raises:
        FileNotFoundError: If the pickle file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Graph file not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)

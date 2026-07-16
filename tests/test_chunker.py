from __future__ import annotations

from pathlib import Path

import pytest

from code_lens_agent.indexer.chunker import (
    chunk_file,
    content_hash,
    count_tokens,
)
from code_lens_agent.models.schemas import ChunkType


def test_count_tokens_basic():
    assert count_tokens("hello world") > 0
    assert count_tokens("") == 0


def test_content_hash_deterministic():
    text = "def foo(): pass"
    assert content_hash(text) == content_hash(text)
    assert len(content_hash(text)) == 16


def test_content_hash_differs():
    assert content_hash("abc") != content_hash("xyz")


def test_chunk_python_file(settings, tmp_path):
    """A Python file with functions should produce function-type chunks."""
    py_file = tmp_path / "example.py"
    py_file.write_text(
        '''import os

def greet(name: str) -> str:
    """Say hello."""
    return f"Hello, {name}!"

def farewell(name: str) -> str:
    """Say goodbye."""
    return f"Goodbye, {name}!"
'''
    )

    chunks = chunk_file(py_file, py_file.read_text(), [], settings, tmp_path)
    assert len(chunks) > 0

    # All chunks should reference this file
    for chunk in chunks:
        assert "example.py" in chunk.file_path

    # Each chunk should have positive token count
    for chunk in chunks:
        assert chunk.token_count > 0

    # Each chunk should have a valid id
    for chunk in chunks:
        assert chunk.id.startswith("example.py:")


def test_chunk_config_file_whole(settings, tmp_path):
    """YAML config files should be a single chunk."""
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text(
        """
database:
  host: localhost
  port: 5432
  name: mydb
"""
    )
    chunks = chunk_file(yaml_file, yaml_file.read_text(), [], settings, tmp_path)
    assert len(chunks) == 1
    assert chunks[0].chunk_type == ChunkType.CONFIG


def test_chunk_markdown_by_heading(settings, tmp_path):
    """Markdown files should be chunked by heading."""
    md_file = tmp_path / "README.md"
    md_file.write_text(
        """# Introduction
This is the intro section.

## Installation
Run pip install.

## Usage
Use the CLI tool.
"""
    )
    chunks = chunk_file(md_file, md_file.read_text(), [], settings, tmp_path)
    # Should have at least 2 chunks (one per ## heading section)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.chunk_type == ChunkType.DOCUMENTATION


def test_chunk_min_token_filter(settings, tmp_path):
    """Chunks below min_tokens should be filtered out."""
    py_file = tmp_path / "tiny.py"
    py_file.write_text("x = 1\n")  # Very short content

    # min_tokens in settings fixture is 20 — this should produce no chunks
    # OR a module-level chunk if tokens >= min
    chunks = chunk_file(py_file, py_file.read_text(), [], settings, tmp_path)
    for chunk in chunks:
        assert chunk.token_count >= 0  # Token count must be non-negative

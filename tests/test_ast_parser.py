from __future__ import annotations

from pathlib import Path

import pytest

from code_lens_agent.indexer.ast_parser import parse_file
from code_lens_agent.indexer.language_detector import LanguageInfo


def _lang_info(primary: str = "python") -> LanguageInfo:
    return LanguageInfo(primary=primary, percentages={primary: 1.0})


def test_parse_python_functions(tmp_path):
    """Python function definitions should be extracted."""
    py_file = tmp_path / "example.py"
    py_file.write_text(
        '''def hello(name: str) -> str:
    """Say hello."""
    return f"Hello, {name}!"

def goodbye(name: str) -> str:
    return f"Bye, {name}!"
'''
    )
    symbols, imports = parse_file(py_file, py_file.read_text(), _lang_info())
    names = [s.name for s in symbols]
    assert "hello" in names
    assert "goodbye" in names


def test_parse_python_class(tmp_path):
    """Python class definitions should be extracted."""
    py_file = tmp_path / "model.py"
    py_file.write_text(
        '''class User:
    """A user model."""
    def __init__(self, name):
        self.name = name

    def greet(self):
        return f"Hello, {self.name}"
'''
    )
    symbols, _ = parse_file(py_file, py_file.read_text(), _lang_info())
    names = [s.name for s in symbols]
    assert "User" in names


def test_parse_python_imports(tmp_path):
    """Python import statements should be extracted."""
    py_file = tmp_path / "importer.py"
    py_file.write_text(
        '''import os
import sys
from pathlib import Path
from typing import Optional, List
'''
    )
    _, imports = parse_file(py_file, py_file.read_text(), _lang_info())
    assert len(imports) > 0
    sources = [imp["source"] for imp in imports]
    assert any("pathlib" in s or "os" in s for s in sources)


def test_parse_empty_file(tmp_path):
    """Parsing an empty file should return empty lists."""
    py_file = tmp_path / "empty.py"
    py_file.write_text("")
    symbols, imports = parse_file(py_file, "", _lang_info())
    assert symbols == []
    assert imports == []


def test_parse_javascript_functions(tmp_path):
    """JavaScript function declarations should be extracted."""
    js_file = tmp_path / "utils.js"
    js_file.write_text(
        '''function calculateTotal(price, tax) {
    return price + (price * tax);
}

const formatCurrency = (amount) => {
    return `$${amount.toFixed(2)}`;
};
'''
    )
    symbols, _ = parse_file(js_file, js_file.read_text(), _lang_info("javascript"))
    names = [s.name for s in symbols]
    assert "calculateTotal" in names


def test_parse_fallback_regex(tmp_path):
    """Files with unsupported extensions should fall back to regex."""
    rb_file = tmp_path / "example.rb"
    rb_file.write_text(
        '''class OrderService
  def create_order(user, items)
    # Create a new order
  end

  def cancel_order(order_id)
    # Cancel an order
  end
end
'''
    )
    symbols, _ = parse_file(rb_file, rb_file.read_text(), _lang_info("ruby"))
    names = [s.name for s in symbols]
    assert len(names) > 0

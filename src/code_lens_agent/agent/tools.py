"""Tool definitions for the agent's tool-calling loop.

All tools are defined in Anthropic's tool-schema format, which is also
compatible with OpenAI's function-calling format after conversion.
"""

from __future__ import annotations

AGENT_TOOLS: list[dict] = [
    {
        "name": "search_code",
        "description": (
            "Semantic search across the codebase. Use this to find code related to a concept, "
            "feature, or behavior. Returns ranked code chunks with file paths and line numbers."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language query describing what you're looking for",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of results (default: 10, max: 20)",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "grep",
        "description": (
            "Exact text/regex search across all files. Use to find specific function names, "
            "variable names, string literals, error messages. Returns matching lines with context."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Text or regex pattern to search for",
                },
                "file_pattern": {
                    "type": "string",
                    "description": "Optional glob to filter files (e.g., '*.py', 'src/auth/**')",
                },
                "max_results": {
                    "type": "integer",
                    "default": 20,
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "read_file",
        "description": (
            "Read the contents of a specific file. Optionally specify a line range. "
            "Use when you know which file to examine or need full context around a function."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path from repo root",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Optional start line (1-indexed)",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Optional end line (1-indexed, inclusive)",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "find_references",
        "description": (
            "Find all places where a symbol (function, class, variable) is referenced across "
            "the codebase. Returns call sites, imports, and usage locations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol_name": {
                    "type": "string",
                    "description": "Name of the symbol",
                },
                "file_path": {
                    "type": "string",
                    "description": "Optional: file where symbol is defined (for disambiguation)",
                },
            },
            "required": ["symbol_name"],
        },
    },
    {
        "name": "get_callers",
        "description": (
            "Find all functions that CALL a given function. "
            "Trace what triggers a piece of logic."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "function_name": {
                    "type": "string",
                },
                "file_path": {
                    "type": "string",
                    "description": "Optional: file where function is defined",
                },
            },
            "required": ["function_name"],
        },
    },
    {
        "name": "get_callees",
        "description": (
            "Find all functions that a given function CALLS. "
            "Trace what a function does internally."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "function_name": {
                    "type": "string",
                },
                "file_path": {
                    "type": "string",
                    "description": "Optional: file where function is defined",
                },
            },
            "required": ["function_name"],
        },
    },
    {
        "name": "list_directory",
        "description": (
            "List files and subdirectories. Understand project structure or find files "
            "in a specific area."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path relative to repo root (use '.' for root)",
                },
                "depth": {
                    "type": "integer",
                    "default": 2,
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_file_summary",
        "description": (
            "Get a quick summary of a file: its purpose, exports, and role. "
            "Cheaper than reading the full file."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_symbol_info",
        "description": (
            "Get detailed info about a symbol: type, location, signature, docstring, "
            "what it calls, what calls it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol_name": {
                    "type": "string",
                },
                "file_path": {
                    "type": "string",
                    "description": "Optional: for disambiguation",
                },
            },
            "required": ["symbol_name"],
        },
    },
    {
        "name": "search_by_file_path",
        "description": (
            "Find files matching a path pattern. Use when you know part of the file name "
            "or directory."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": (
                        "Glob or partial path (e.g., 'auth', '*.controller.py', 'middleware/')"
                    ),
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "search_summaries",
        "description": (
            "Search high-level architectural summaries of directories and files. Use this for "
            "questions about codebase structure, module responsibilities, or 'how is this "
            "organized'. Returns directory and file-level summaries."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Architecture or structure question",
                },
            },
            "required": ["query"],
        },
    },
]

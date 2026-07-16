# Code Lens Agent

> Point it at any public GitHub repo, ask a question in plain English, and get a **cited, grounded explanation** of how the code actually works — business logic, architecture, data flow, and infrastructure — with exact `file:line` references.

Code Lens Agent indexes a repository once (AST parsing → chunking → embeddings → symbol graph → BM25), then runs an **agentic reasoning loop** that searches, reads, and traces the code across files before answering. It ships as a **CLI**, a **FastAPI** server, and a **Next.js** web UI.

---

## Demo

<!--
  To embed the demo video:
  1. Open this README on GitHub (or a new issue / release) in the web editor.
  2. Drag-and-drop your .mp4 file into the box below — GitHub uploads it and
     replaces this comment with a rendered player URL like:
        https://github.com/<owner>/<repo>/assets/<id>/<file>.mp4
  3. Commit. The video will render inline here.
-->

<!-- 👇 Drop the demo video here 👇 -->

[_Demo video coming soon — drag the recording into the section above on GitHub._](https://github.com/user-attachments/assets/f3603e4f-c89e-4af6-a280-a9f60e298d82)

---

## Features

- **Index once, query many** — clone + parse + embed a repo a single time; every later question loads the pre-built index from disk instantly.
- **Agentic retrieval, not one-shot RAG** — the agent iterates: semantic search → read → trace callers/callees → search again, until it can ground every claim.
- **Hybrid retrieval** — semantic (vector) + BM25 keyword + symbol-graph traversal, fused with Reciprocal Rank Fusion and cross-encoder reranking.
- **Cited answers** — every claim points to a specific `path/to/file.py:42`; the agent says "I can't see this" rather than guessing.
- **Service-scoped questions** — auto-detects services/modules in monorepos; scope a question to `--scope payments`.
- **Multi-provider** — Anthropic, OpenAI, Google Gemini, AWS Bedrock, Ollama / any OpenAI-compatible endpoint, plus LiteLLM.
- **Three interfaces** — Typer CLI, FastAPI REST + SSE streaming, and a Next.js UI with live "thinking" steps and Mermaid diagrams.

---

## How it works

```
        Repo URL + question
                │
     ┌──────────▼───────────┐        one-time per repo
     │   Indexing pipeline   │  clone → detect langs → AST parse →
     │                       │  chunk → embed → symbol graph → BM25 →
     └──────────┬───────────┘  repo summary → detect services → persist
                │
     ┌──────────▼───────────┐        every question
     │  Agent orchestrator   │  plan → call tools → observe → repeat
     │  (plan / act / loop)  │
     └──────────┬───────────┘
                │ tools: search_code, grep, read_file, find_references,
                │        get_callers, get_callees, list_directory,
                │        get_file_summary, get_symbol_info,
                │        search_by_file_path, search_summaries
     ┌──────────▼───────────┐
     │    Knowledge base     │  ChromaDB (vectors) · BM25 · NetworkX graph ·
     │   (loaded from disk)  │  chunk store · repo summary · services
     └──────────────────────┘
```

Indexes are persisted under `~/.code-lens-agent/` — nothing is re-cloned or re-embedded unless you `reindex` or pass `--refresh`.

**Advanced retrieval techniques** (toggleable in [config.py](src/code_lens_agent/config.py)): HyDE query expansion, parent-child chunk expansion, framework-aware chunking, and query classification are on by default; contextual retrieval, multi-representation indexing, and hierarchical summaries are available and off by default.

---

## Requirements

- **Python 3.9+** (3.11+ recommended)
- **Node.js 18+** (only for the web UI)
- API keys for your chosen providers (see [Configuration](#configuration))

---

## Installation

```bash
git clone <this-repo-url>
cd code-lens-agent

# with uv (recommended)
uv sync

# or with pip
pip install -e ".[dev]"
```

This installs the `code-lens-agent` CLI.

---

## Configuration

All settings are read from environment variables (or a `.env` file) with the prefix **`CODE_AGENT_`**. Create a `.env` in the project root:

```bash
# --- LLM (answering) ---
CODE_AGENT_LLM_PROVIDER=anthropic          # anthropic | openai | google | bedrock | litellm
CODE_AGENT_LLM_MODEL=claude-sonnet-4-20250514
CODE_AGENT_ANTHROPIC_API_KEY=sk-ant-...
# CODE_AGENT_OPENAI_API_KEY=sk-...
# CODE_AGENT_GOOGLE_API_KEY=...

# --- Embeddings (indexing) ---
CODE_AGENT_EMBEDDING_PROVIDER=voyage        # voyage | openai | local
CODE_AGENT_EMBEDDING_MODEL=voyage-code-3
CODE_AGENT_VOYAGE_API_KEY=pa-...
# For fully local embeddings, set EMBEDDING_PROVIDER=local (uses sentence-transformers)

# --- Reranker (optional) ---
CODE_AGENT_RERANKER_PROVIDER=cohere         # cohere | flashrank (local) | none
CODE_AGENT_COHERE_API_KEY=...
```

**Minimal setup:** an LLM key + an embedding key. Set `RERANKER_PROVIDER=flashrank` for a free local reranker, or `none` to skip reranking. See [config.py](src/code_lens_agent/config.py) for the full list of knobs (token budgets, chunk sizes, top-k values, rate limits).

---

## Usage — CLI

Indexing is a **one-time** step per repo; then ask as many questions as you like.

```bash
# 1. Index a repository (clone, parse, embed, persist)
code-lens-agent index https://github.com/pallets/flask

# 2. Ask questions (instant — loads the saved index)
code-lens-agent ask flask "How does route matching work?"

# Scope a question to a service / directory
code-lens-agent ask flask "How are requests dispatched?" --scope src/flask

# See the agent's reasoning and tool calls
code-lens-agent ask -v flask "How does the app context work?"

# Interactive multi-question session
code-lens-agent chat flask
```

**Management commands:**

| Command | Description |
|---------|-------------|
| `code-lens-agent repos` | List all indexed repositories |
| `code-lens-agent services <repo>` | Show auto-detected services/modules |
| `code-lens-agent ask <repo> "..." --refresh` | Re-index changed files, then ask |
| `code-lens-agent reindex <repo>` | Force a full re-index |
| `code-lens-agent clear <repo>` | Remove a repo's index from disk |

A repo can be referenced by full URL, `owner/repo`, or a partial name once indexed.

---

## Usage — Web UI + API

Start the FastAPI backend:

```bash
uvicorn code_lens_agent.api:app --reload --port 8000
```

Then start the Next.js UI:

```bash
cd ui
npm install
npm run dev          # http://localhost:3000
```

The UI talks to the backend at `http://localhost:8000` by default; override with `NEXT_PUBLIC_API_URL`. It lets you configure providers/keys in **Settings**, index repos, watch live agent "thinking" steps, and view answers with rendered Mermaid diagrams.

**Key API endpoints** (interactive docs at `http://localhost:8000/docs`):

| Method & path | Purpose |
|---------------|---------|
| `POST /api/index` | Index a repository |
| `POST /api/ask` | Ask a question (structured answer + citations) |
| `POST /api/ask/stream` | Ask with SSE streaming of thinking steps + answer |
| `GET /api/repos` | List indexed repositories |
| `GET /api/repos/{slug}/services` | Service map for a repo |
| `POST /api/repos/{slug}/reindex` · `DELETE /api/repos/{slug}` | Manage an index |
| `GET /api/providers/{provider}/models` · `POST /api/test-provider` | Provider/model discovery + connectivity test |

---

## Supported languages

Full AST parsing (symbols, imports, call graph) via tree-sitter for **Python, JavaScript, TypeScript, JSX/TSX, Go, Rust, and Java**. Other languages and config/infra files (YAML, JSON, TOML, Terraform, SQL, Dockerfile, Markdown, …) fall back to regex/line-based chunking so they're still searchable.

---

## Project structure

```
src/code_lens_agent/
├── cli.py            # Typer CLI (index, ask, chat, repos, services, reindex, clear)
├── api.py            # FastAPI server (REST + SSE streaming)
├── config.py         # Pydantic settings (CODE_AGENT_* env vars)
├── indexer/          # clone → parse → chunk → embed → graph → summarize
├── retrieval/        # semantic + BM25 + graph + rerank + HyDE + RRF
├── agent/            # orchestrator, tools, planner, synthesizer, context mgmt
├── llm/              # provider adapters: anthropic / openai / google / bedrock
├── storage/          # index registry, knowledge base, ChromaDB, graph, cache
└── models/           # Pydantic schemas (CodeChunk, SymbolNode, manifests, …)

ui/                   # Next.js web front-end
tests/                # pytest suite
```

---

## Testing

```bash
pytest tests/ -v

# with coverage
pytest tests/ --cov=code_lens_agent --cov-report=html
```

---

## License

[MIT](LICENSE) © 2026 Akshay Kale

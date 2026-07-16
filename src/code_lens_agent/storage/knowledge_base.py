from __future__ import annotations

import fnmatch
import json
import os
import pickle
import re
from pathlib import Path
from typing import Any, Optional

import networkx as nx

from code_lens_agent.models.schemas import CodeChunk, RepoSummary
from code_lens_agent.storage.file_store import FileStore
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)


class KnowledgeBase:
    """In-memory view of a repository's pre-built index.

    All data is loaded lazily from disk on first access to minimize startup time.
    Provides tool method implementations called by the AgentOrchestrator.
    """

    def __init__(self, index_dir: Path, settings=None) -> None:
        self.index_dir = index_dir
        self.settings = settings  # Optional; used for query-time embedding
        self._chunks: Optional[dict[str, CodeChunk]] = None
        self._graph: Optional[nx.DiGraph] = None
        self._bm25 = None
        self._chroma_collection = None
        self._repo_summary: Optional[RepoSummary] = None
        self._services: Optional[dict[str, Any]] = None
        self._file_store: Optional[FileStore] = None

    # ------------------------------------------------------------------
    # Lazy-loaded properties
    # ------------------------------------------------------------------

    @property
    def repo_summary(self) -> RepoSummary:
        if self._repo_summary is None:
            data = json.loads((self.index_dir / "repo_summary.json").read_text())
            self._repo_summary = RepoSummary.model_validate(data)
        return self._repo_summary

    @property
    def chunk_map(self) -> dict[str, CodeChunk]:
        if self._chunks is None:
            self._chunks = {}
            chunks_path = self.index_dir / "chunks.jsonl"
            if chunks_path.exists():
                with open(chunks_path) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            chunk = CodeChunk.model_validate_json(line)
                            self._chunks[chunk.id] = chunk
                        except Exception as exc:
                            logger.debug("kb.chunk_parse_error", error=str(exc))
        return self._chunks

    @property
    def graph(self) -> nx.DiGraph:
        if self._graph is None:
            graph_path = self.index_dir / "graph.pickle"
            if graph_path.exists():
                with open(graph_path, "rb") as f:
                    self._graph = pickle.load(f)
            else:
                self._graph = nx.DiGraph()
        return self._graph

    @property
    def bm25(self):
        if self._bm25 is None:
            bm25_path = self.index_dir / "bm25_index.pickle"
            if bm25_path.exists():
                with open(bm25_path, "rb") as f:
                    self._bm25 = pickle.load(f)
        return self._bm25

    @property
    def chroma_collection(self):
        if self._chroma_collection is None:
            import chromadb

            client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"))
            try:
                self._chroma_collection = client.get_collection("code_chunks")
            except Exception as exc:
                logger.warning("kb.chroma_not_found", error=str(exc))
                self._chroma_collection = None
        return self._chroma_collection

    @property
    def _chroma_client(self):
        """Shared ChromaDB persistent client."""
        import chromadb
        return chromadb.PersistentClient(path=str(self.index_dir / "chroma"))

    @property
    def summary_collection(self):
        """ChromaDB collection for summary/docstring embeddings (multi-rep technique 2)."""
        try:
            return self._chroma_client.get_collection("summary_chunks")
        except Exception:
            return None

    @property
    def signature_collection(self):
        """ChromaDB collection for name+signature embeddings (multi-rep technique 2)."""
        try:
            return self._chroma_client.get_collection("signature_chunks")
        except Exception:
            return None

    @property
    def summary_nodes_collection(self):
        """ChromaDB collection for hierarchical directory/file summaries (technique 3)."""
        try:
            return self._chroma_client.get_collection("summary_nodes")
        except Exception:
            return None

    @property
    def summary_nodes(self) -> list[dict]:
        """Loaded SummaryNode objects from disk (technique 3)."""
        summaries_path = self.index_dir / "summaries.json"
        if not summaries_path.exists():
            return []
        try:
            return json.loads(summaries_path.read_text())
        except Exception:
            return []

    @property
    def services(self) -> dict[str, Any]:
        if self._services is None:
            services_path = self.index_dir / "services.json"
            if services_path.exists():
                self._services = json.loads(services_path.read_text())
            else:
                self._services = {}
        return self._services

    @property
    def file_store(self) -> Optional[FileStore]:
        """Return a FileStore pointing to the cloned repo if available."""
        if self._file_store is None:
            # Look for a clone directory adjacent to the index directory
            # Convention: {data_dir}/clones/{slug}/
            idx_parent = self.index_dir.parent.parent  # data_dir
            slug = self.index_dir.name
            clone_dir = idx_parent / "clones" / slug
            if clone_dir.exists():
                self._file_store = FileStore(clone_dir)
        return self._file_store

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def _query_collection(
        self,
        collection,
        query_embedding: list[float],
        n_results: int,
        scope: Optional[str],
    ) -> list[tuple[str, float]]:
        """Query a ChromaDB collection with a pre-computed embedding. Returns (id, score) list."""
        if collection is None:
            return []
        try:
            count = collection.count()
            if count == 0:
                return []
            where = {"file_path": {"$contains": scope}} if scope else None
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, count),
                where=where,
                include=["distances"],
            )
            ids = results["ids"][0] if results["ids"] else []
            distances = results["distances"][0] if results["distances"] else []
            return [(cid, 1.0 - dist) for cid, dist in zip(ids, distances)]
        except Exception as exc:
            logger.debug("kb.collection_query_failed", error=str(exc)[:80])
            return []

    async def search_code(
        self,
        query: str,
        max_results: int = 10,
        scope: Optional[str] = None,
    ) -> str:
        """Semantic search across the codebase using ChromaDB."""
        collection = self.chroma_collection
        if collection is None:
            # Fall back to BM25 if vector store unavailable
            return await self.keyword_search(query, max_results=max_results, scope=scope)

        try:
            where_filter = None
            if scope:
                # ChromaDB $contains operator on file_path metadata
                where_filter = {"file_path": {"$contains": scope}}

            # Get query embedding (or use text query for local embedder)
            query_embedding = None
            if self.settings and self.settings.embedding_provider != "local":
                from code_lens_agent.indexer.embedder import Embedder
                embedder = Embedder(self.settings)
                query_embedding = await embedder.embed_query(query)

            # Query main code collection
            if query_embedding is not None:
                main_results = self._query_collection(
                    collection, query_embedding, max_results * 2, scope
                )
            else:
                # Fall back to text query for local embedder
                count = collection.count()
                res = collection.query(
                    query_texts=[query],
                    n_results=min(max_results * 2, count) if count > 0 else 1,
                    where=where_filter,
                    include=["documents", "metadatas", "distances"],
                )
                ids = res["ids"][0] if res["ids"] else []
                distances = res["distances"][0] if res["distances"] else []
                main_results = [(cid, 1.0 - dist) for cid, dist in zip(ids, distances)]

            # Multi-representation: also query summary and signature collections
            all_lists = [[(cid, rank) for rank, (cid, _) in enumerate(main_results)]]

            if query_embedding is not None:
                sum_results = self._query_collection(
                    self.summary_collection, query_embedding, max_results, scope
                )
                sig_results = self._query_collection(
                    self.signature_collection, query_embedding, max_results, scope
                )
                if sum_results:
                    all_lists.append([(cid, rank) for rank, (cid, _) in enumerate(sum_results)])
                if sig_results:
                    all_lists.append([(cid, rank) for rank, (cid, _) in enumerate(sig_results)])

            # RRF merge
            if len(all_lists) > 1:
                rrf_scores: dict[str, float] = {}
                for ranked_list in all_lists:
                    for chunk_id, rank in ranked_list:
                        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
                sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
                chunk_ids = [cid for cid, _ in sorted_ids[:max_results]]
                scores = {cid: score for cid, score in sorted_ids}
            else:
                chunk_ids = [cid for cid, _ in main_results[:max_results]]
                scores = {cid: score for cid, score in main_results}

            if not chunk_ids:
                return "No results found."

            # Fetch metadata for the selected chunk_ids from the main collection
            # We need metadatas to render the formatted output
            try:
                fetch_res = collection.get(
                    ids=chunk_ids,
                    include=["metadatas", "documents"],
                )
                # Build lookup: id → metadata
                id_to_meta = {}
                if fetch_res["ids"]:
                    for fid, fmeta in zip(fetch_res["ids"], fetch_res["metadatas"]):
                        id_to_meta[fid] = fmeta
            except Exception:
                id_to_meta = {}

            lines = [f"Found {len(chunk_ids)} results for: '{query}'\n"]
            for i, doc_id in enumerate(chunk_ids, start=1):
                metadata = id_to_meta.get(doc_id, {})
                score = scores.get(doc_id, 0.0)
                file_path = metadata.get("file_path", "unknown")
                start_line = metadata.get("start_line", 0)
                end_line = metadata.get("end_line", 0)
                name = metadata.get("name", "")
                chunk_type = metadata.get("chunk_type", "unknown")
                docstring = metadata.get("docstring", "")

                header = f"\n[{i}] {file_path}:{start_line}-{end_line}"
                if name:
                    header += f" | {chunk_type}: {name}"
                header += f" | score: {score:.3f}"
                lines.append(header)

                # Show context_blurb or summary_text if available (contextual retrieval)
                context_blurb = metadata.get("context_blurb", "")
                summary_text = metadata.get("summary_text", "")
                if context_blurb:
                    lines.append(f"  Context: {context_blurb[:300]}")
                elif summary_text:
                    lines.append(f"  Summary: {summary_text[:200]}")
                elif docstring:
                    lines.append(f"  Description: {docstring[:300]}")

                # Call graph context — who calls this and what does it call
                if name:
                    callers = self._get_callers_brief(name, file_path)
                    callees = self._get_callees_brief(name, file_path)
                    if callers:
                        lines.append(f"  Called by: {', '.join(callers)}")
                    if callees:
                        lines.append(f"  Calls: {', '.join(callees)}")

                # Line-numbered code snippet
                chunk = self.chunk_map.get(doc_id)
                if chunk:
                    numbered = self._number_lines(chunk.content, chunk.start_line, max_chars=1500)
                    lines.append(f"```\n{numbered}\n```")

            return "\n".join(lines)

        except Exception as exc:
            logger.warning("kb.search_code_failed", error=str(exc))
            return f"Search error: {exc}"

    async def keyword_search(
        self,
        query: str,
        max_results: int = 20,
        scope: Optional[str] = None,
    ) -> str:
        """BM25 keyword search (fallback or direct call)."""
        bm25 = self.bm25
        if bm25 is None:
            return "BM25 index not available."

        try:
            results = bm25.search(query, top_k=max_results)
            if not results:
                return f"No BM25 results for: '{query}'"

            lines = [f"BM25 results for '{query}':\n"]
            for chunk_id, score in results:
                if scope and scope not in chunk_id:
                    continue
                chunk = self.chunk_map.get(chunk_id)
                if chunk:
                    lines.append(
                        f"  {chunk.file_path}:{chunk.start_line}-{chunk.end_line}"
                        f" | {chunk.chunk_type.value}: {chunk.name or 'unknown'}"
                        f" | score: {score:.3f}"
                    )
            return "\n".join(lines) if len(lines) > 1 else f"No matching results for '{query}'"
        except Exception as exc:
            return f"Keyword search error: {exc}"

    async def grep(
        self,
        pattern: str,
        file_pattern: Optional[str] = None,
        max_results: int = 20,
        scope: Optional[str] = None,
    ) -> str:
        """Regex search across all indexed chunks."""
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            return f"Invalid regex pattern: {exc}"

        matches: list[str] = []

        for chunk_id, chunk in self.chunk_map.items():
            if scope and not chunk.file_path.startswith(scope):
                continue
            if file_pattern and not self._match_glob(chunk.file_path, file_pattern):
                continue

            for i, line in enumerate(chunk.content.splitlines(), start=chunk.start_line):
                if compiled.search(line):
                    matches.append(f"{chunk.file_path}:{i}: {line.strip()}")
                    if len(matches) >= max_results:
                        break

            if len(matches) >= max_results:
                break

        if not matches:
            return f"No matches found for pattern: '{pattern}'"

        header = f"Found {len(matches)} match(es) for '{pattern}':"
        return header + "\n" + "\n".join(matches)

    async def read_file(
        self,
        path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> str:
        """Read the contents of a file from the cloned repository."""
        fs = self.file_store
        if fs is None:
            # Fall back to reconstructing from chunk_map
            return self._reconstruct_file_from_chunks(path, start_line, end_line)

        try:
            content = fs.read(path, start_line, end_line)
            line_info = ""
            effective_start = start_line or 1
            if start_line or end_line:
                line_info = f" (lines {start_line or 1}-{end_line or 'end'})"
            header = f"=== {path}{line_info} ===\n"
            numbered = self._number_lines(content, effective_start, max_chars=8000)
            return header + numbered
        except FileNotFoundError:
            return f"File not found: {path}"
        except Exception as exc:
            return f"Error reading file: {exc}"

    async def find_references(
        self,
        symbol_name: str,
        file_path: Optional[str] = None,
    ) -> str:
        """Find all places where a symbol is referenced across the codebase."""
        # Use grep to find usages
        pattern = rf"\b{re.escape(symbol_name)}\b"
        results = await self.grep(pattern, max_results=30)

        # Also look in the graph for edges pointing to this symbol
        graph_refs: list[str] = []
        target_id = None

        for node_id, data in self.graph.nodes(data=True):
            if data.get("name") == symbol_name:
                if file_path is None or data.get("file_path") == file_path:
                    target_id = node_id
                    break

        if target_id:
            for source, _, edge_data in self.graph.in_edges(target_id, data=True):
                source_data = self.graph.nodes.get(source, {})
                edge_type = edge_data.get("edge_type", "unknown")
                fp = source_data.get("file_path", "unknown")
                line = edge_data.get("line_number", 0)
                graph_refs.append(f"  {fp}:{line} [{edge_type}] → {symbol_name}")

        output = [f"References to '{symbol_name}':"]
        if graph_refs:
            output.append("\nGraph relationships:")
            output.extend(graph_refs)
        output.append("\nText occurrences:")
        output.append(results)

        return "\n".join(output)

    async def get_callers(
        self,
        function_name: str,
        file_path: Optional[str] = None,
    ) -> str:
        """Find all functions that call the given function."""
        # Find the target symbol in the graph
        target_ids = self._find_symbol_ids(function_name, file_path)

        if not target_ids:
            # Fall back to grep
            pattern = rf"\b{re.escape(function_name)}\s*\("
            return f"Symbol '{function_name}' not found in graph. Grep results:\n" + await self.grep(
                pattern, max_results=20
            )

        callers: list[str] = []
        for target_id in target_ids:
            for source, _, edge_data in self.graph.in_edges(target_id, data=True):
                edge_type = edge_data.get("edge_type", "")
                if edge_type == "calls":
                    source_data = self.graph.nodes.get(source, {})
                    fp = source_data.get("file_path", "?")
                    name = source_data.get("name", source)
                    line = edge_data.get("line_number", 0)
                    callers.append(f"  {fp}:{line} — {name}()")

        if not callers:
            # Fall back to grep
            pattern = rf"\b{re.escape(function_name)}\s*\("
            grep_results = await self.grep(pattern, max_results=20)
            return f"No call graph edges found for '{function_name}'. Grep results:\n{grep_results}"

        output = [f"Functions that call '{function_name}':"]
        output.extend(callers)
        return "\n".join(output)

    async def get_callees(
        self,
        function_name: str,
        file_path: Optional[str] = None,
    ) -> str:
        """Find all functions called by the given function."""
        target_ids = self._find_symbol_ids(function_name, file_path)

        if not target_ids:
            return f"Symbol '{function_name}' not found in the symbol graph."

        callees: list[str] = []
        for source_id in target_ids:
            for _, target, edge_data in self.graph.out_edges(source_id, data=True):
                edge_type = edge_data.get("edge_type", "")
                if edge_type == "calls":
                    target_data = self.graph.nodes.get(target, {})
                    fp = target_data.get("file_path", "?")
                    name = target_data.get("name", target)
                    line = target_data.get("line_number", 0)
                    callees.append(f"  {fp}:{line} — {name}()")

        if not callees:
            return f"No outgoing call edges found for '{function_name}' in the graph."

        output = [f"Functions called by '{function_name}':"]
        output.extend(callees)
        return "\n".join(output)

    async def list_directory(self, path: str, depth: int = 2) -> str:
        """List files and directories in a tree format."""
        fs = self.file_store
        if fs is not None:
            return fs.list_dir(path, depth)

        # Fall back to reconstructing from chunk file paths
        path = path.rstrip("/")
        prefix = "" if path == "." else path + "/"
        matching = [
            c.file_path
            for c in self.chunk_map.values()
            if c.file_path.startswith(prefix) or path == "."
        ]

        if not matching:
            return f"No files found under: {path}"

        # Build a simple tree from paths
        seen: set[str] = set()
        lines: list[str] = [f"{path}/"]
        for fp in sorted(set(matching)):
            rel = fp[len(prefix):] if prefix else fp
            parts = rel.split("/")
            for i, part in enumerate(parts):
                key = "/".join(parts[: i + 1])
                if key not in seen:
                    seen.add(key)
                    indent = "  " * (i + 1)
                    if i < len(parts) - 1:
                        lines.append(f"{indent}{part}/")
                    else:
                        lines.append(f"{indent}{part}")

        return "\n".join(lines)

    async def get_file_summary(self, path: str) -> str:
        """Return a quick summary of a file: purpose, exports, role."""
        # Find all chunks for this file
        file_chunks = [c for c in self.chunk_map.values() if c.file_path == path]

        if not file_chunks:
            return f"File not found in index: {path}"

        file_chunks.sort(key=lambda c: c.start_line)

        # Build summary
        lines = [f"=== Summary of {path} ==="]
        lines.append(f"Language: {file_chunks[0].language}")
        lines.append(f"Chunks: {len(file_chunks)}")

        # List symbols
        symbols = [(c.name, c.chunk_type.value, c.start_line) for c in file_chunks if c.name]
        if symbols:
            lines.append("\nSymbols:")
            for name, sym_type, start in symbols[:20]:
                lines.append(f"  {sym_type}: {name} (line {start})")

        # Show docstrings for top-level symbols
        docs = [(c.name, c.docstring) for c in file_chunks if c.docstring and c.name]
        if docs:
            lines.append("\nDocumentation:")
            for name, doc in docs[:5]:
                lines.append(f"  {name}: {doc[:200]}")

        return "\n".join(lines)

    async def get_symbol_info(
        self,
        symbol_name: str,
        file_path: Optional[str] = None,
    ) -> str:
        """Get detailed info about a symbol from the graph and chunk_map."""
        # Find in graph
        symbol_ids = self._find_symbol_ids(symbol_name, file_path)

        lines = [f"Symbol: {symbol_name}"]

        if symbol_ids:
            node_data = self.graph.nodes.get(symbol_ids[0], {})
            lines.append(f"Type: {node_data.get('symbol_type', 'unknown')}")
            lines.append(f"File: {node_data.get('file_path', 'unknown')}")
            lines.append(f"Line: {node_data.get('line_number', '?')}")
            lines.append(f"Qualified name: {node_data.get('qualified_name', symbol_name)}")

            # Find the chunk
            chunk_id = node_data.get("chunk_id")
            if chunk_id:
                chunk = self.chunk_map.get(chunk_id)
                if chunk:
                    if chunk.signature:
                        lines.append(f"Signature: {chunk.signature}")
                    if chunk.docstring:
                        lines.append(f"Docstring: {chunk.docstring[:300]}")
                    lines.append(f"\nCode (lines {chunk.start_line}-{chunk.end_line}):")
                    lines.append(f"```\n{chunk.content[:800]}\n```")

            # Callers
            callers_result = await self.get_callers(symbol_name, file_path)
            lines.append(f"\n{callers_result}")

            # Callees
            callees_result = await self.get_callees(symbol_name, file_path)
            lines.append(f"\n{callees_result}")

        else:
            # Search in chunk_map
            matching_chunks = [
                c for c in self.chunk_map.values()
                if c.name == symbol_name
                and (file_path is None or c.file_path == file_path)
            ]

            if not matching_chunks:
                return f"Symbol '{symbol_name}' not found in the index."

            for chunk in matching_chunks[:3]:
                lines.append(f"\nFound in: {chunk.file_path}:{chunk.start_line}")
                lines.append(f"Type: {chunk.chunk_type.value}")
                if chunk.signature:
                    lines.append(f"Signature: {chunk.signature}")
                if chunk.docstring:
                    lines.append(f"Docstring: {chunk.docstring[:200]}")
                lines.append(f"```\n{chunk.content[:600]}\n```")

        return "\n".join(lines)

    async def search_summaries(self, query: str, max_results: int = 8) -> str:
        """Search hierarchical directory/file summaries (technique 3). Best for architecture questions."""
        collection = self.summary_nodes_collection
        if collection is None:
            return "Hierarchical summaries not available. Re-index with enable_hierarchical_summaries=true."

        try:
            count = collection.count()
            if count == 0:
                return "No summary nodes indexed."

            if self.settings and self.settings.embedding_provider != "local":
                from code_lens_agent.indexer.embedder import Embedder
                embedder = Embedder(self.settings)
                q_emb = await embedder.embed_query(query)
                results = collection.query(
                    query_embeddings=[q_emb],
                    n_results=min(max_results, count),
                    include=["documents", "metadatas", "distances"],
                )
            else:
                results = collection.query(
                    query_texts=[query],
                    n_results=min(max_results, count),
                    include=["documents", "metadatas", "distances"],
                )

            if not results["ids"] or not results["ids"][0]:
                return "No summary matches found."

            lines = [f"Architecture/structure search results for: '{query}'\n"]
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                level = meta.get("level", "?")
                path = meta.get("path", "?")
                score = 1.0 - dist
                lines.append(f"[{level.upper()}] {path} (score: {score:.3f})")
                lines.append(f"  {doc}")
                lines.append("")

            return "\n".join(lines)
        except Exception as exc:
            logger.warning("kb.search_summaries_failed", error=str(exc)[:100])
            return f"Summary search error: {exc}"

    async def search_by_file_path(self, pattern: str) -> str:
        """Find files matching a path pattern (glob or partial path)."""
        pattern_lower = pattern.lower()

        matching_files: list[str] = []
        seen: set[str] = set()

        for chunk in self.chunk_map.values():
            fp = chunk.file_path
            if fp in seen:
                continue
            seen.add(fp)

            # Match against glob pattern or substring
            if (
                fnmatch.fnmatch(fp.lower(), f"*{pattern_lower}*")
                or pattern_lower in fp.lower()
                or fnmatch.fnmatch(os.path.basename(fp).lower(), f"*{pattern_lower}*")
            ):
                matching_files.append(fp)

        if not matching_files:
            return f"No files found matching: '{pattern}'"

        matching_files.sort()
        header = f"Files matching '{pattern}' ({len(matching_files)} found):"
        return header + "\n" + "\n".join(f"  {f}" for f in matching_files[:50])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _number_lines(content: str, start_line: int, max_chars: int = 1500) -> str:
        """Return code with line numbers prepended, truncated to max_chars."""
        lines = content.splitlines()
        numbered = []
        total = 0
        for i, line in enumerate(lines, start=start_line):
            entry = f"{i:4d} | {line}"
            total += len(entry) + 1
            if total > max_chars:
                numbered.append("     | ... (truncated)")
                break
            numbered.append(entry)
        return "\n".join(numbered)

    def _get_callers_brief(self, name: str, file_path: str) -> list[str]:
        """Return up to 5 caller names from the graph."""
        target_ids = self._find_symbol_ids(name, file_path)
        callers: list[str] = []
        for tid in target_ids:
            for src, _, edge_data in self.graph.in_edges(tid, data=True):
                if edge_data.get("edge_type") == "calls":
                    src_name = self.graph.nodes[src].get("name", "")
                    if src_name and src_name not in callers:
                        callers.append(src_name)
                if len(callers) >= 5:
                    break
        return callers

    def _get_callees_brief(self, name: str, file_path: str) -> list[str]:
        """Return up to 5 callee names from the graph."""
        target_ids = self._find_symbol_ids(name, file_path)
        callees: list[str] = []
        for tid in target_ids:
            for _, dst, edge_data in self.graph.out_edges(tid, data=True):
                if edge_data.get("edge_type") == "calls":
                    dst_name = self.graph.nodes[dst].get("name", "")
                    if dst_name and dst_name not in callees:
                        callees.append(dst_name)
                if len(callees) >= 5:
                    break
        return callees

    def _find_symbol_ids(
        self,
        symbol_name: str,
        file_path: Optional[str] = None,
    ) -> list[str]:
        """Find all graph node IDs for a symbol by name."""
        results: list[str] = []
        for node_id, data in self.graph.nodes(data=True):
            if data.get("name") == symbol_name:
                if file_path is None or data.get("file_path") == file_path:
                    results.append(node_id)
        return results

    def _match_glob(self, path: str, glob_pattern: str) -> bool:
        """Check if a path matches a glob pattern."""
        return fnmatch.fnmatch(path, glob_pattern) or fnmatch.fnmatch(
            path, f"*/{glob_pattern}"
        )

    def _reconstruct_file_from_chunks(
        self,
        path: str,
        start_line: Optional[int],
        end_line: Optional[int],
    ) -> str:
        """Reconstruct file content from chunks when the clone is not available."""
        file_chunks = [
            c for c in self.chunk_map.values() if c.file_path == path
        ]
        if not file_chunks:
            return f"File not found: {path}"

        file_chunks.sort(key=lambda c: c.start_line)

        lines_dict: dict[int, str] = {}
        for chunk in file_chunks:
            for i, line in enumerate(chunk.content.splitlines(), start=chunk.start_line):
                if i not in lines_dict:
                    lines_dict[i] = line

        if not lines_dict:
            return f"No content available for: {path}"

        max_line = max(lines_dict.keys())
        content_lines = [
            lines_dict.get(i, "") for i in range(1, max_line + 1)
        ]

        if start_line:
            content_lines = content_lines[start_line - 1 :]
        if end_line:
            content_lines = content_lines[: end_line - (start_line or 1) + 1]

        return f"=== {path} (reconstructed from chunks) ===\n" + "\n".join(content_lines)

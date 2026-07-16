from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb

from code_lens_agent import __version__
from code_lens_agent.config import Settings
from code_lens_agent.indexer.ast_parser import parse_file
from code_lens_agent.indexer.bm25_indexer import BM25Index
from code_lens_agent.indexer.chunker import chunk_all_files, content_hash
from code_lens_agent.indexer.embedder import Embedder
from code_lens_agent.indexer.git_cloner import git_clone, iter_source_files
from code_lens_agent.indexer.graph_builder import GraphBuilder, save_graph
from code_lens_agent.indexer.language_detector import detect_languages
from code_lens_agent.indexer.repo_summarizer import RepoSummarizer
from code_lens_agent.models.schemas import ChunkType, CodeChunk, IndexManifest
from code_lens_agent.storage.index_registry import CHUNKER_VERSION, IndexRegistry
from code_lens_agent.utils.logger import get_logger

logger = get_logger(__name__)

# Batch size for ChromaDB upserts
CHROMA_BATCH_SIZE = 500


async def index_repository(repo_url: str, settings: Settings) -> IndexManifest:
    """Full indexing pipeline. Persists everything to disk.

    Steps:
      1.  Clone the repository
      2.  Detect languages & frameworks
      3.  Iterate & filter source files
      4.  Parse all files (AST symbols + imports)
      5.  Chunk all files
      6.  Build symbol graph
      7.  Generate embeddings
      8.  Store in persistent ChromaDB
      9.  Build BM25 index
      10. Generate repo summary
      11. Persist BM25, graph, chunks, summary
      12. Save file hashes (for incremental re-indexing)
      13. Auto-detect services
      14. Save manifest (marks index as READY)
    """
    start_time = time.time()
    registry = IndexRegistry(settings)
    idx_dir = registry.index_dir(repo_url)
    idx_dir.mkdir(parents=True, exist_ok=True)

    # Mark as indexing in progress
    _write_status(idx_dir, "indexing")

    try:
        # 1. Clone
        logger.info("pipeline.clone", url=repo_url)
        repo_path, commit_sha = await git_clone(repo_url, settings)

        # 2. Detect languages & frameworks
        logger.info("pipeline.detect_languages")
        lang_info = detect_languages(repo_path)
        logger.info(
            "pipeline.languages_detected",
            primary=lang_info.primary,
            framework=lang_info.framework,
        )

        # 3. Iterate source files
        source_files = list(iter_source_files(repo_path))
        if len(source_files) > settings.max_file_count:
            logger.warning(
                "pipeline.too_many_files",
                count=len(source_files),
                limit=settings.max_file_count,
            )
            source_files = source_files[: settings.max_file_count]

        logger.info("pipeline.files_found", count=len(source_files))

        # 4. Parse all files
        logger.info("pipeline.parsing")
        all_symbols: dict[str, list] = {}
        all_imports: dict[str, list] = {}
        all_content: dict[str, str] = {}

        for file_path in source_files:
            try:
                content = file_path.read_text(errors="replace")
                rel_path = str(file_path.relative_to(repo_path))
                all_content[rel_path] = content
                symbols, imports = parse_file(file_path, content, lang_info)
                all_symbols[rel_path] = symbols
                all_imports[rel_path] = imports
            except Exception as exc:
                logger.warning("pipeline.parse_error", path=str(file_path), error=str(exc))

        total_symbols = sum(len(v) for v in all_symbols.values())
        logger.info("pipeline.parse_complete", symbols=total_symbols)

        # 5. Chunk all files
        logger.info("pipeline.chunking")
        chunks = chunk_all_files(source_files, all_symbols, repo_path, settings)
        logger.info("pipeline.chunks_created", count=len(chunks))

        # 6. Build symbol graph
        logger.info("pipeline.building_graph")
        builder = GraphBuilder()
        graph = builder.build(all_symbols, all_imports, repo_path)

        # Enrich with call edges from content
        builder.build_call_edges_from_content(all_symbols, all_content)

        # 6b. Framework-aware chunking annotations (technique 6)
        if settings.enable_framework_chunking:
            from code_lens_agent.indexer.framework_plugins import apply_framework_plugins
            chunks = apply_framework_plugins(chunks, repo_path, lang_info, all_content)
            logger.info("pipeline.framework_plugins_applied")

        # 6c. Context enrichment (technique 1) — optional, costs LLM API calls
        if settings.enable_contextual_retrieval:
            logger.info("pipeline.context_enrichment_start", chunks=len(chunks))
            from code_lens_agent.indexer.context_enricher import ContextEnricher
            enricher = ContextEnricher(settings)
            chunks = await enricher.enrich_chunks(chunks, all_content, graph)
            logger.info("pipeline.context_enrichment_done")

        logger.info(
            "pipeline.graph_complete",
            nodes=graph.number_of_nodes(),
            edges=graph.number_of_edges(),
        )

        # 7 & 8. Generate embeddings + store in ChromaDB
        logger.info("pipeline.embedding")
        chroma_client = chromadb.PersistentClient(path=str(idx_dir / "chroma"))

        # Delete existing collection if present (full re-index)
        try:
            chroma_client.delete_collection("code_chunks")
        except Exception:
            pass

        collection = chroma_client.get_or_create_collection(
            name="code_chunks",
            metadata={"hnsw:space": "cosine"},
        )

        embedder = Embedder(settings)
        try:
            embeddings = await embedder.embed_chunks(chunks)

            # Upsert into ChromaDB — skip chunks with failed (zero-vector) embeddings
            # so ChromaDB never sees inconsistent dimensions.
            valid_pairs = [
                (c, e) for c, e in zip(chunks, embeddings)
                if e is not None and any(v != 0.0 for v in e[:5])
            ]
            skipped = len(chunks) - len(valid_pairs)
            if skipped:
                logger.warning("pipeline.embeddings_skipped", skipped=skipped,
                               reason="rate_limit_or_api_error")
            logger.info("pipeline.storing_vectors", chunks=len(valid_pairs))
            for i in range(0, len(valid_pairs), CHROMA_BATCH_SIZE):
                batch = valid_pairs[i : i + CHROMA_BATCH_SIZE]
                batch_chunks = [p[0] for p in batch]
                batch_embeddings = [p[1] for p in batch]

                collection.upsert(
                    ids=[c.id for c in batch_chunks],
                    embeddings=batch_embeddings,
                    documents=[c.content[:2000] for c in batch_chunks],
                    metadatas=[
                        {
                            "file_path": c.file_path,
                            "name": c.name or "",
                            "chunk_type": c.chunk_type.value,
                            "start_line": c.start_line,
                            "end_line": c.end_line,
                            "language": c.language,
                            "parent_name": c.parent_name or "",
                            "docstring": (c.docstring or "")[:500],
                            "token_count": c.token_count,
                            "level": c.level,
                            "parent_chunk_id": c.parent_chunk_id or "",
                            "context_blurb": (c.context_blurb or "")[:500],
                            "summary_text": (c.summary_text or "")[:300],
                        }
                        for c in batch_chunks
                    ],
                )

            # Technique 2: Multi-representation indexing
            if settings.enable_multi_representation:
                logger.info("pipeline.multi_representation_start")

                # Summary collection (conceptual/docstring embeddings)
                try:
                    chroma_client.delete_collection("summary_chunks")
                except Exception:
                    pass
                sum_col = chroma_client.get_or_create_collection(
                    "summary_chunks", metadata={"hnsw:space": "cosine"}
                )
                sum_pairs = [
                    (c, c.summary_text or c.docstring or "")
                    for c in chunks
                    if (c.summary_text or c.docstring)
                ]
                if sum_pairs:
                    sum_texts = [t for _, t in sum_pairs]
                    sum_embs = await embedder.embed_texts(sum_texts)
                    valid_sum = [
                        (c, e)
                        for (c, _), e in zip(sum_pairs, sum_embs)
                        if e and any(v != 0.0 for v in e[:5])
                    ]
                    if valid_sum:
                        sum_col.upsert(
                            ids=[c.id for c, _ in valid_sum],
                            embeddings=[e for _, e in valid_sum],
                            documents=[c.summary_text or c.docstring or "" for c, _ in valid_sum],
                            metadatas=[
                                {
                                    "file_path": c.file_path,
                                    "name": c.name or "",
                                    "start_line": c.start_line,
                                    "end_line": c.end_line,
                                    "chunk_type": c.chunk_type.value,
                                }
                                for c, _ in valid_sum
                            ],
                        )

                # Signature collection (name + signature embeddings — good for find-by-name)
                try:
                    chroma_client.delete_collection("signature_chunks")
                except Exception:
                    pass
                sig_col = chroma_client.get_or_create_collection(
                    "signature_chunks", metadata={"hnsw:space": "cosine"}
                )
                sig_pairs = [
                    (c, f"{c.name} {c.signature or ''}".strip())
                    for c in chunks
                    if c.name and c.chunk_type.value in ("function", "method", "class")
                ]
                if sig_pairs:
                    sig_texts = [t for _, t in sig_pairs]
                    sig_embs = await embedder.embed_texts(sig_texts)
                    valid_sig = [
                        (c, e)
                        for (c, _), e in zip(sig_pairs, sig_embs)
                        if e and any(v != 0.0 for v in e[:5])
                    ]
                    if valid_sig:
                        sig_col.upsert(
                            ids=[c.id for c, _ in valid_sig],
                            embeddings=[e for _, e in valid_sig],
                            documents=[f"{c.name} {c.signature or ''}".strip() for c, _ in valid_sig],
                            metadatas=[
                                {
                                    "file_path": c.file_path,
                                    "name": c.name or "",
                                    "start_line": c.start_line,
                                    "end_line": c.end_line,
                                    "chunk_type": c.chunk_type.value,
                                }
                                for c, _ in valid_sig
                            ],
                        )
                logger.info(
                    "pipeline.multi_representation_done",
                    summary_chunks=len(sum_pairs),
                    sig_chunks=len(sig_pairs),
                )

            # Technique 3: Hierarchical summaries
            if settings.enable_hierarchical_summaries:
                logger.info("pipeline.hierarchical_summaries_start")
                from code_lens_agent.indexer.hierarchy_builder import HierarchyBuilder

                builder = HierarchyBuilder(settings)
                summary_nodes = await builder.build(chunks, all_content)

                # Save as JSON
                (idx_dir / "summaries.json").write_text(
                    json.dumps([n.model_dump() for n in summary_nodes], indent=2, default=str)
                )

                # Embed and store in ChromaDB
                if summary_nodes:
                    sn_texts = [n.summary for n in summary_nodes]
                    sn_embs = await embedder.embed_texts(sn_texts)
                    try:
                        chroma_client.delete_collection("summary_nodes")
                    except Exception:
                        pass
                    sn_col = chroma_client.get_or_create_collection(
                        "summary_nodes", metadata={"hnsw:space": "cosine"}
                    )
                    valid_sn = [
                        (n, e)
                        for n, e in zip(summary_nodes, sn_embs)
                        if e and any(v != 0.0 for v in e[:5])
                    ]
                    if valid_sn:
                        sn_col.upsert(
                            ids=[n.id for n, _ in valid_sn],
                            embeddings=[e for _, e in valid_sn],
                            documents=[n.summary for n, _ in valid_sn],
                            metadatas=[
                                {"level": n.level.value, "path": n.path, "name": n.name}
                                for n, _ in valid_sn
                            ],
                        )
                logger.info("pipeline.hierarchical_summaries_done", nodes=len(summary_nodes))

        finally:
            embedder.close()

        # 9. Build BM25 index
        logger.info("pipeline.building_bm25")
        bm25_index = BM25Index()
        bm25_index.build(chunks)
        with open(idx_dir / "bm25_index.pickle", "wb") as f:
            pickle.dump(bm25_index, f, protocol=pickle.HIGHEST_PROTOCOL)

        # 10. Generate repo summary
        logger.info("pipeline.summarizing")
        summarizer = RepoSummarizer(settings)
        repo_summary = await summarizer.summarize(repo_path, lang_info, graph, chunks)
        repo_summary.url = repo_url
        repo_summary.total_chunks = len(chunks)
        repo_summary.total_symbols = graph.number_of_nodes()
        (idx_dir / "repo_summary.json").write_text(repo_summary.model_dump_json(indent=2))

        # 11. Persist graph and chunks
        logger.info("pipeline.persisting_artifacts")
        save_graph(graph, idx_dir / "graph.pickle")

        with open(idx_dir / "chunks.jsonl", "w") as f:
            for chunk in chunks:
                f.write(chunk.model_dump_json() + "\n")

        # 12. Save file hashes (for incremental re-indexing)
        file_hashes: dict[str, str] = {}
        for file_path in source_files:
            try:
                rel = str(file_path.relative_to(repo_path))
                file_hashes[rel] = content_hash(
                    all_content.get(rel, file_path.read_text(errors="replace"))
                )
            except Exception:
                pass
        (idx_dir / "file_hashes.json").write_text(json.dumps(file_hashes, indent=2))

        # 13. Auto-detect services
        logger.info("pipeline.detecting_services")
        services = detect_services(repo_path, chunks, graph)
        (idx_dir / "services.json").write_text(json.dumps(services, indent=2))

        # 14. Save manifest (marks index as READY)
        duration = time.time() - start_time
        manifest = IndexManifest(
            repo_url=repo_url,
            repo_slug=registry.repo_slug(repo_url),
            branch=settings.default_branch,
            commit_sha=commit_sha,
            indexed_at=datetime.now(timezone.utc),
            index_duration_seconds=duration,
            total_files=len(source_files),
            total_chunks=len(chunks),
            total_symbols=graph.number_of_nodes(),
            total_edges=graph.number_of_edges(),
            languages=lang_info.percentages,
            framework=lang_info.framework,
            agent_version=__version__,
            embedding_model=settings.embedding_model,
            chunker_version=CHUNKER_VERSION,
            status="ready",
        )
        registry.save_manifest(manifest)

        logger.info(
            "pipeline.complete",
            repo=repo_url,
            files=len(source_files),
            chunks=len(chunks),
            symbols=graph.number_of_nodes(),
            duration=f"{duration:.1f}s",
        )
        return manifest

    except Exception as exc:
        logger.error("pipeline.failed", repo=repo_url, error=str(exc))
        # Write failure manifest
        duration = time.time() - start_time
        manifest = IndexManifest(
            repo_url=repo_url,
            repo_slug=registry.repo_slug(repo_url),
            branch=settings.default_branch,
            commit_sha="",
            indexed_at=datetime.now(timezone.utc),
            index_duration_seconds=duration,
            total_files=0,
            total_chunks=0,
            total_symbols=0,
            total_edges=0,
            languages={},
            framework=None,
            agent_version=__version__,
            embedding_model=settings.embedding_model,
            chunker_version=CHUNKER_VERSION,
            status="failed",
            error=str(exc),
        )
        registry.save_manifest(manifest)
        raise


async def incremental_reindex(repo_url: str, settings: Settings) -> IndexManifest:
    """Re-index only the files that changed since the last index.

    Falls back to full re-index if the diff cannot be computed.
    """
    registry = IndexRegistry(settings)
    idx_dir = registry.index_dir(repo_url)

    # Load old file hashes
    file_hashes_path = idx_dir / "file_hashes.json"
    if not file_hashes_path.exists():
        logger.info("incremental_reindex.no_hashes_fallback_full")
        return await index_repository(repo_url, settings)

    old_hashes: dict[str, str] = json.loads(file_hashes_path.read_text())

    # Clone fresh (shallow)
    repo_path, new_sha = await git_clone(repo_url, settings)

    # Detect languages
    lang_info = detect_languages(repo_path)

    # Compute new hashes
    new_hashes: dict[str, str] = {}
    source_files = list(iter_source_files(repo_path))
    for f in source_files:
        rel = str(f.relative_to(repo_path))
        try:
            new_hashes[rel] = content_hash(f.read_text(errors="replace"))
        except Exception:
            pass

    # Compute diff
    added = set(new_hashes) - set(old_hashes)
    removed = set(old_hashes) - set(new_hashes)
    modified = {
        f
        for f in set(new_hashes) & set(old_hashes)
        if new_hashes[f] != old_hashes[f]
    }
    changed = added | modified

    if not changed and not removed:
        logger.info("incremental_reindex.no_changes")
        return registry.load_manifest(repo_url)  # type: ignore

    logger.info(
        "incremental_reindex.changes",
        added=len(added),
        modified=len(modified),
        removed=len(removed),
    )

    # Load existing chunks
    existing_chunks: dict[str, CodeChunk] = {}
    chunks_path = idx_dir / "chunks.jsonl"
    if chunks_path.exists():
        with open(chunks_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        chunk = CodeChunk.model_validate_json(line)
                        existing_chunks[chunk.id] = chunk
                    except Exception:
                        pass

    # Remove stale chunks from ChromaDB
    stale_chunk_ids = [
        cid
        for cid, chunk in existing_chunks.items()
        if chunk.file_path in (changed | removed)
    ]

    chroma_client = chromadb.PersistentClient(path=str(idx_dir / "chroma"))
    try:
        collection = chroma_client.get_collection("code_chunks")
        if stale_chunk_ids:
            # ChromaDB delete in batches
            for i in range(0, len(stale_chunk_ids), 500):
                collection.delete(ids=stale_chunk_ids[i : i + 500])
    except Exception as exc:
        logger.warning("incremental_reindex.chroma_delete_failed", error=str(exc))
        # Fall back to full re-index
        return await index_repository(repo_url, settings)

    # Parse and chunk only changed files
    all_symbols: dict[str, list] = {}
    all_imports: dict[str, list] = {}
    all_content: dict[str, str] = {}
    new_chunks: list[CodeChunk] = []

    for rel_path in changed:
        full_path = repo_path / rel_path
        if not full_path.exists():
            continue
        try:
            content = full_path.read_text(errors="replace")
            all_content[rel_path] = content
            symbols, imports = parse_file(full_path, content, lang_info)
            all_symbols[rel_path] = symbols
            all_imports[rel_path] = imports
            file_chunks = __import__(
                "code_lens_agent.indexer.chunker", fromlist=["chunk_file"]
            ).chunk_file(full_path, content, symbols, settings, repo_path)
            new_chunks.extend(file_chunks)
        except Exception as exc:
            logger.warning("incremental_reindex.parse_error", path=rel_path, error=str(exc))

    # Embed new chunks
    if new_chunks:
        embedder = Embedder(settings)
        try:
            new_embeddings = await embedder.embed_chunks(new_chunks)
        finally:
            embedder.close()

        # Upsert new chunks
        for i in range(0, len(new_chunks), CHROMA_BATCH_SIZE):
            batch = new_chunks[i : i + CHROMA_BATCH_SIZE]
            batch_emb = new_embeddings[i : i + CHROMA_BATCH_SIZE]
            collection.upsert(
                ids=[c.id for c in batch],
                embeddings=batch_emb,
                documents=[c.content[:2000] for c in batch],
                metadatas=[
                    {
                        "file_path": c.file_path,
                        "name": c.name or "",
                        "chunk_type": c.chunk_type.value,
                        "start_line": c.start_line,
                        "end_line": c.end_line,
                        "language": c.language,
                        "parent_name": c.parent_name or "",
                        "docstring": (c.docstring or "")[:500],
                        "token_count": c.token_count,
                        "level": c.level,
                        "parent_chunk_id": c.parent_chunk_id or "",
                        "context_blurb": (c.context_blurb or "")[:500],
                        "summary_text": (c.summary_text or "")[:300],
                    }
                    for c in batch
                ],
            )

    # Rebuild full chunk set: keep unchanged + add new
    surviving_chunks = [
        c for c in existing_chunks.values() if c.file_path not in (changed | removed)
    ]
    all_chunks = surviving_chunks + new_chunks

    # Rebuild BM25 (fast)
    bm25_index = BM25Index()
    bm25_index.build(all_chunks)
    with open(idx_dir / "bm25_index.pickle", "wb") as f:
        pickle.dump(bm25_index, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Rebuild graph (fast for small repos)
    # Load existing graph and re-run build with updated symbols
    existing_all_symbols: dict[str, list] = {}
    existing_all_imports: dict[str, list] = {}
    for chunk in surviving_chunks:
        # We can't fully reconstruct symbols from chunks alone — rebuild partially
        pass

    # For simplicity, rebuild graph from scratch with available data
    builder = GraphBuilder()
    # Merge old and new symbol data (best effort)
    merged_symbols = {**existing_all_symbols, **all_symbols}
    merged_imports = {**existing_all_imports, **all_imports}
    new_graph = builder.build(merged_symbols, merged_imports, repo_path)
    save_graph(new_graph, idx_dir / "graph.pickle")

    # Update chunks.jsonl
    with open(idx_dir / "chunks.jsonl", "w") as f:
        for chunk in all_chunks:
            f.write(chunk.model_dump_json() + "\n")

    # Update file hashes
    (idx_dir / "file_hashes.json").write_text(json.dumps(new_hashes, indent=2))

    # Update manifest
    manifest = registry.load_manifest(repo_url)
    if manifest:
        manifest.commit_sha = new_sha
        manifest.indexed_at = datetime.now(timezone.utc)
        manifest.total_chunks = len(all_chunks)
        manifest.total_symbols = new_graph.number_of_nodes()
        manifest.total_edges = new_graph.number_of_edges()
        registry.save_manifest(manifest)
        return manifest

    # Fall back to full re-index if manifest is missing
    return await index_repository(repo_url, settings)


def detect_services(
    repo_path: Path,
    chunks: list[CodeChunk],
    graph,
) -> dict[str, Any]:
    """Auto-detect service/module boundaries in the repository.

    Tries multiple strategies in order:
    1. Docker Compose services
    2. Monorepo package directories (apps/, services/, packages/)
    3. Top-level source subdirectories
    4. Single-service (entire repo)
    """
    # Strategy 1: Docker Compose
    for compose_name in ("docker-compose.yml", "docker-compose.yaml"):
        compose_path = repo_path / compose_name
        if compose_path.exists():
            services = _detect_from_docker_compose(compose_path, repo_path, chunks)
            if services:
                return {"services": services, "detection_method": "docker_compose"}

    # Strategy 2: Monorepo directories
    for marker_dir in ("apps", "services", "packages", "modules", "microservices"):
        marker_path = repo_path / marker_dir
        if marker_path.is_dir():
            services = _detect_from_monorepo_dirs(marker_path, repo_path, chunks)
            if services:
                return {"services": services, "detection_method": "monorepo_dirs"}

    # Strategy 3: Source subdirectories
    for src_dir_name in ("src", "app", "lib", "pkg"):
        src_dir = repo_path / src_dir_name
        if src_dir.is_dir():
            services = _detect_from_subdirectories(src_dir, repo_path, chunks, graph)
            if services and len(services) > 1:
                return {"services": services, "detection_method": "directory_structure"}

    # Strategy 4: Single service
    repo_name = repo_path.name
    return {
        "services": [
            {
                "name": repo_name,
                "root_path": ".",
                "description": "Entire repository",
                "entry_points": [],
                "file_count": len({c.file_path for c in chunks if c.chunk_type != ChunkType.TEST}),
                "chunk_count": len(chunks),
            }
        ],
        "detection_method": "single_service",
    }


def _detect_from_docker_compose(
    compose_path: Path, repo_path: Path, chunks: list[CodeChunk]
) -> list[dict[str, Any]]:
    """Detect services from docker-compose.yml."""
    try:
        import yaml  # type: ignore

        with open(compose_path) as f:
            compose = yaml.safe_load(f)

        if not compose or "services" not in compose:
            return []

        services = []
        for svc_name, svc_config in (compose.get("services") or {}).items():
            build = svc_config.get("build", {})
            if isinstance(build, str):
                context = build
            elif isinstance(build, dict):
                context = build.get("context", ".")
            else:
                context = "."

            # Normalize context path
            svc_path = str(Path(context)).lstrip("./")
            svc_chunks = [
                c for c in chunks if c.file_path.startswith(svc_path or ".")
            ]

            services.append(
                {
                    "name": svc_name,
                    "root_path": svc_path or ".",
                    "description": f"Docker service: {svc_name}",
                    "entry_points": [],
                    "file_count": len({c.file_path for c in svc_chunks}),
                    "chunk_count": len(svc_chunks),
                }
            )
        return services
    except Exception as exc:
        logger.debug("detect_services.docker_compose_failed", error=str(exc))
        return []


def _detect_from_monorepo_dirs(
    marker_path: Path, repo_path: Path, chunks: list[CodeChunk]
) -> list[dict[str, Any]]:
    """Detect services from monorepo-style directories (apps/, services/, etc.)."""
    services = []
    try:
        for subdir in sorted(marker_path.iterdir()):
            if not subdir.is_dir() or subdir.name.startswith((".", "_")):
                continue
            rel_path = str(subdir.relative_to(repo_path))
            svc_chunks = [c for c in chunks if c.file_path.startswith(rel_path)]
            if len(svc_chunks) < 3:
                continue
            services.append(
                {
                    "name": subdir.name,
                    "root_path": rel_path,
                    "description": "",
                    "entry_points": [],
                    "file_count": len({c.file_path for c in svc_chunks}),
                    "chunk_count": len(svc_chunks),
                }
            )
    except Exception:
        pass
    return services


def _detect_from_subdirectories(
    src_root: Path, repo_path: Path, chunks: list[CodeChunk], graph
) -> list[dict[str, Any]]:
    """Detect services from top-level source subdirectories."""
    services = []
    try:
        for subdir in sorted(src_root.iterdir()):
            if not subdir.is_dir() or subdir.name.startswith((".", "_")):
                continue
            rel_path = str(subdir.relative_to(repo_path))
            svc_chunks = [c for c in chunks if c.file_path.startswith(rel_path)]
            if len(svc_chunks) < 3:
                continue

            entry_points = _find_service_entry_points(rel_path, graph)
            services.append(
                {
                    "name": subdir.name,
                    "root_path": rel_path,
                    "description": "",
                    "entry_points": entry_points,
                    "file_count": len({c.file_path for c in svc_chunks}),
                    "chunk_count": len(svc_chunks),
                }
            )
    except Exception:
        pass
    return services


def _find_service_entry_points(rel_path: str, graph) -> list[str]:
    """Find entry points for a service by finding most-connected symbols in its path."""
    try:
        import networkx as nx

        # Find nodes in this service's path
        service_nodes = [
            node
            for node in graph.nodes()
            if graph.nodes[node].get("file_path", "").startswith(rel_path)
        ]
        if not service_nodes:
            return []

        subgraph = graph.subgraph(service_nodes)
        if subgraph.number_of_nodes() == 0:
            return []

        centrality = nx.degree_centrality(subgraph)
        top = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:3]
        return [graph.nodes[node_id].get("file_path", "") for node_id, _ in top]
    except Exception:
        return []


def _write_status(idx_dir: Path, status: str) -> None:
    """Write a temporary status file during indexing."""
    try:
        (idx_dir / ".status").write_text(status)
    except Exception:
        pass

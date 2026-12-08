# Hybrid RAG MCP server exposed over Streamable HTTP (port 8001, `/mcp`).
# Gives the LangGraph agent two tools: `search_documents` (dense + BM25 RRF fusion)
# and `list_indexed_documents` (aggregated from Qdrant payloads).

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

from dotenv import load_dotenv
from fastmcp import FastMCP
from pydantic import Field
from qdrant_client import AsyncQdrantClient

from backend.core.config import Settings
from backend.core.llm import Embedder, get_embedder
from backend.core.logging import get_logger, setup_logging
from backend.ingestion.indexer import (
    SparseEmbedder,
    get_sparse_embedder,
    hybrid_search,
)

logger = get_logger("mcp.rag_server")


@dataclass
class _RagDeps:
    qdrant: AsyncQdrantClient
    embedder: Embedder
    sparse_embedder: SparseEmbedder
    collection_name: str


_deps: _RagDeps | None = None


def set_rag_deps(
    *,
    qdrant: AsyncQdrantClient,
    embedder: Embedder,
    sparse_embedder: SparseEmbedder,
    collection_name: str,
) -> None:
    # Injecting custom/in-memory RAG dependencies for unit tests.
    global _deps
    _deps = _RagDeps(
        qdrant=qdrant,
        embedder=embedder,
        sparse_embedder=sparse_embedder,
        collection_name=collection_name,
    )


def clear_rag_deps() -> None:
    # Resetting injected RAG dependencies.
    global _deps
    _deps = None


def _get_deps() -> _RagDeps:
    if _deps is None:
        raise RuntimeError("RAG dependencies are not initialized.")
    return _deps


def _short_error(exc: Exception) -> str:
    msg = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return msg[:300]


async def run_search_documents(
    deps: _RagDeps,
    query: str,
    top_k: int = 5,
) -> dict[str, Any]:
    # Running hybrid search (dense + BM25 sparse + RRF) and format tool output.
    cleaned_query = query.strip()
    if not cleaned_query:
        return {"results": [], "ok": False, "error_type": "validation", "message": "Query must not be empty."}

    clamped_k = max(1, min(int(top_k), 10))
    try:
        exists = await deps.qdrant.collection_exists(deps.collection_name)
        if not exists:
            return {"results": []}
        hits = await hybrid_search(
            qdrant=deps.qdrant,
            collection_name=deps.collection_name,
            query=cleaned_query,
            embedder=deps.embedder,
            sparse_embedder=deps.sparse_embedder,
            top_k=clamped_k,
        )
        return {"results": hits}
    except Exception as exc:
        logger.warning("rag_search_failed", extra={"error": _short_error(exc)})
        return {"results": [], "ok": False, "error_type": "execution", "message": _short_error(exc)}


async def run_list_indexed_documents(deps: _RagDeps) -> dict[str, Any]:
    # Handling aggregate distinct documents, page counts, and chunk counts from Qdrant payloads.
    try:
        exists = await deps.qdrant.collection_exists(deps.collection_name)
        if not exists:
            return {"documents": []}

        # Walk through all points with lightweight payload projection (`doc_name`, `page`)
        stats: dict[str, dict[str, Any]] = {}
        offset: Any = None
        while True:
            points, next_offset = await deps.qdrant.scroll(
                collection_name=deps.collection_name,
                limit=256,
                offset=offset,
                with_payload=["doc_name", "page"],
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                doc_name = str(payload.get("doc_name", "")).strip()
                if not doc_name:
                    continue
                entry = stats.setdefault(doc_name, {"pages": set(), "chunks": 0})
                if payload.get("page") is not None:
                    entry["pages"].add(int(payload["page"]))
                entry["chunks"] += 1

            if next_offset is None:
                break
            offset = next_offset

        documents = [
            {
                "doc_name": doc_name,
                "pages": len(info["pages"]),
                "chunks": info["chunks"],
            }
            for doc_name, info in sorted(stats.items())
        ]
        return {"documents": documents}
    except Exception as exc:
        logger.warning("rag_list_docs_failed", extra={"error": _short_error(exc)})
        return {"documents": [], "ok": False, "error_type": "execution", "message": _short_error(exc)}


@asynccontextmanager
async def _lifespan(_server: FastMCP) -> AsyncIterator[None]:
    # Connecting to Qdrant and load embedders on server boot; close cleanly on shutdown.
    global _deps
    # If tests already injected an in-memory Qdrant client, keep it
    if _deps is not None:
        yield
        return

    load_dotenv()
    cfg = Settings()
    qdrant = AsyncQdrantClient(
        url=cfg.qdrant_url,
        api_key=cfg.qdrant_api_key or None,
    )
    _deps = _RagDeps(
        qdrant=qdrant,
        embedder=get_embedder(cfg),
        sparse_embedder=get_sparse_embedder(cfg),
        collection_name=cfg.qdrant_collection,
    )
    try:
        yield
    finally:
        await qdrant.close()
        _deps = None


mcp = FastMCP(
    name="rag-mcp",
    instructions=(
        "Hybrid document search server for enterprise policies and SOPs. "
        "Use `search_documents` for policy/SLA/warranty questions and "
        "`list_indexed_documents` to see available PDFs."
    ),
    lifespan=_lifespan,
)


@mcp.tool()
async def search_documents(
    query: Annotated[str, Field(min_length=1, description="Focused search query or policy keywords.")],
    top_k: Annotated[int, Field(default=5, ge=1, le=10, description="Number of chunks to return (1-10).")] = 5,
) -> dict[str, Any]:
    # Searching indexed company policy PDFs using dense + BM25 hybrid retrieval with RRF fusion.
    try:
        deps = _get_deps()
    except RuntimeError as exc:
        return {"results": [], "ok": False, "error_type": "execution", "message": str(exc)}
    return await run_search_documents(deps, query=query, top_k=top_k)


@mcp.tool()
async def list_indexed_documents() -> dict[str, Any]:
    # Listing all indexed PDF documents along with their page and chunk counts.
    try:
        deps = _get_deps()
    except RuntimeError as exc:
        return {"documents": [], "ok": False, "error_type": "execution", "message": str(exc)}
    return await run_list_indexed_documents(deps)


def main() -> None:
    # Starting the RAG MCP server over Streamable HTTP.
    load_dotenv()
    setup_logging(os.getenv("LOG_LEVEL", "INFO"))
    host = os.getenv("RAG_MCP_HOST", "0.0.0.0")
    port = int(os.getenv("RAG_MCP_PORT", "8001"))
    mcp.run(transport="streamable-http", host=host, port=port, path="/mcp")


if __name__ == "__main__":
    main()

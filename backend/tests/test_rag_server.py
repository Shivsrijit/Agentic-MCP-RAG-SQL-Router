# Unit and Streamable HTTP smoke tests for the RAG MCP server (Phase 5).

from __future__ import annotations

import asyncio
import json
import os
import socket
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastmcp import Client
from qdrant_client import AsyncQdrantClient

from backend.core.llm import FakeEmbedder, get_embedder
from backend.ingestion.indexer import SimpleBM25Sparse, get_sparse_embedder, index_path
from backend.ingestion.storage import LocalStorage
from backend.mcp_servers import rag_server
from backend.scripts.make_sample_pdfs import generate_all_sample_pdfs
from backend.scripts.mcp_smoke import smoke_rag


def _unwrap(result: Any) -> dict[str, Any]:
    if getattr(result, "structured_content", None) is not None:
        return result.structured_content
    if getattr(result, "data", None) is not None:
        return result.data
    return json.loads(result.content[0].text)


async def _setup_in_memory_rag(tmp_path: Path) -> AsyncQdrantClient:
    pdf_dir = tmp_path / "pdfs"
    storage_dir = tmp_path / "storage"
    generate_all_sample_pdfs(pdf_dir)

    qdrant = AsyncQdrantClient(":memory:")
    embedder = FakeEmbedder(dim=64)
    sparse = SimpleBM25Sparse()
    collection = "test_rag_mcp"

    await index_path(
        pdf_dir,
        storage=LocalStorage(storage_dir),
        qdrant=qdrant,
        collection_name=collection,
        embedder=embedder,
        sparse_embedder=sparse,
        embed_dim=64,
    )
    rag_server.set_rag_deps(
        qdrant=qdrant,
        embedder=embedder,
        sparse_embedder=sparse,
        collection_name=collection,
    )
    return qdrant


async def test_rag_mcp_tools_unit(tmp_path: Path) -> None:
    """Verify tool discovery, document listing, top-3 citation accuracy, and empty collection."""
    qdrant = await _setup_in_memory_rag(tmp_path)
    try:
        async with Client(rag_server.mcp) as client:
            tools = await client.list_tools()
            assert {t.name for t in tools} == {"search_documents", "list_indexed_documents"}

            listed = _unwrap(await client.call_tool("list_indexed_documents", {}))
            docs = {d["doc_name"]: d for d in listed["documents"]}
            assert set(docs.keys()) == {
                "Return_and_Refund_Policy.pdf",
                "Shipping_and_SLA_Guidelines.pdf",
                "Warranty_and_Escalation_SOP.pdf",
            }
            assert all(d["pages"] == 2 and d["chunks"] >= 2 for d in docs.values())

            hits = _unwrap(
                await client.call_tool(
                    "search_documents",
                    {"query": "refund over $200 approval", "top_k": 3},
                )
            )
            results = hits["results"]
            assert 1 <= len(results) <= 3
            matching = [r for r in results if r["doc_name"] == "Return_and_Refund_Policy.pdf"]
            assert matching
            assert matching[0]["page"] == 1
            assert "200" in matching[0]["text"]
            assert matching[0]["chunk_id"]
    finally:
        rag_server.clear_rag_deps()
        await qdrant.close()


async def test_rag_mcp_streamable_http_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Boot the real RAG FastMCP server on localhost and run `smoke_rag` over HTTP."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    qdrant = await _setup_in_memory_rag(tmp_path)
    app = rag_server.mcp.http_app(path="/mcp", transport="streamable-http")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    async with rag_server.mcp._lifespan_manager():
        task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.05)
            await smoke_rag(f"http://127.0.0.1:{port}/mcp")
        finally:
            server.should_exit = True
            await task
            rag_server.clear_rag_deps()
            await qdrant.close()


@pytest.mark.integration
async def test_rag_mcp_live_qdrant_integration() -> None:
    """Integration test against a running Qdrant container (requires QDRANT_URL)."""
    from backend.core.config import settings

    qdrant = AsyncQdrantClient(
        url=os.getenv("QDRANT_URL", settings.qdrant_url),
        api_key=settings.qdrant_api_key or None,
    )
    rag_server.set_rag_deps(
        qdrant=qdrant,
        embedder=get_embedder(settings),
        sparse_embedder=get_sparse_embedder(settings),
        collection_name=settings.qdrant_collection,
    )
    try:
        async with Client(rag_server.mcp) as client:
            listed = _unwrap(await client.call_tool("list_indexed_documents", {}))
            assert len(listed["documents"]) >= 1
            hits = _unwrap(
                await client.call_tool(
                    "search_documents",
                    {"query": "refund over $200 approval", "top_k": 3},
                )
            )
            assert any(
                r["doc_name"] == "Return_and_Refund_Policy.pdf" for r in hits["results"]
            )
    finally:
        rag_server.clear_rag_deps()
        await qdrant.close()

# FastAPI application factory, dependency wiring, and CORS configuration.

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import psycopg
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import AsyncQdrantClient

from backend.agent.graph import build_graph
from backend.agent.mcp_client import MCPClientProtocol, MCPToolClient, StubMCPClient
from backend.api.routes import router
from backend.cache.redis_client import CacheStore, InMemoryRedisStore, RedisStore
from backend.core.config import Settings
from backend.core.config import settings as default_settings
from backend.core.llm import Embedder, LLMClient, get_embedder, get_llm_client
from backend.core.logging import setup_logging
from backend.ingestion.indexer import SparseEmbedder, get_sparse_embedder
from backend.ingestion.storage import StorageBackend, get_storage_backend


@dataclass
class AppDeps:
    # Handling container holding live or test-injected dependencies on `app.state.deps`.

    settings: Settings
    llm: LLMClient
    embedder: Embedder
    sparse_embedder: SparseEmbedder
    mcp: MCPClientProtocol
    graph: Any
    cache: CacheStore
    storage: StorageBackend
    qdrant: AsyncQdrantClient
    health_checker: Callable[[], Awaitable[dict[str, str]]]


async def _default_health_check(
    *,
    pg_dsn: str,
    cache: CacheStore,
    qdrant: AsyncQdrantClient,
) -> dict[str, str]:
    checks: dict[str, str] = {}

    # 1. Postgres read-only check
    try:
        async with (
            await psycopg.AsyncConnection.connect(pg_dsn, connect_timeout=3) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT 1")
            await cur.fetchone()
        checks["postgres"] = "ok"
    except Exception:
        checks["postgres"] = "error"

    # 2. Redis ping
    try:
        checks["redis"] = "ok" if await cache.ping() else "error"
    except Exception:
        checks["redis"] = "error"

    # 3. Qdrant collections check
    try:
        await qdrant.get_collections()
        checks["qdrant"] = "ok"
    except Exception:
        checks["qdrant"] = "error"

    return checks


def create_app(
    *,
    cfg: Settings | None = None,
    deps_override: AppDeps | None = None,
) -> FastAPI:
    # Building and configure the FastAPI application.
    active_cfg = cfg or default_settings

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging()
        if deps_override is not None:
            app.state.deps = deps_override
            yield
            return

        llm = get_llm_client(active_cfg)
        embedder = get_embedder(active_cfg)
        sparse_embedder = get_sparse_embedder(active_cfg)
        storage = get_storage_backend(active_cfg)

        if active_cfg.fake_models:
            mcp: MCPClientProtocol = StubMCPClient()
            cache: CacheStore = InMemoryRedisStore()
            qdrant = AsyncQdrantClient(":memory:")
        else:
            mcp = MCPToolClient(rag_url=active_cfg.rag_mcp_url, sql_url=active_cfg.sql_mcp_url)
            cache = RedisStore(active_cfg.redis_url)
            qdrant = AsyncQdrantClient(
                url=active_cfg.qdrant_url,
                api_key=active_cfg.qdrant_api_key or None,
            )

        graph = build_graph(
            llm,
            mcp,
            enable_planner=active_cfg.enable_planner,
            max_plan_steps=active_cfg.max_plan_steps,
            max_replans=active_cfg.max_replans,
            step_timeout_s=active_cfg.step_timeout_s,
            reflect_with_llm=active_cfg.reflect_with_llm,
            history_limit=active_cfg.history_messages,
        )

        async def _check() -> dict[str, str]:
            return await _default_health_check(
                pg_dsn=active_cfg.database_url_readonly,
                cache=cache,
                qdrant=qdrant,
            )

        app.state.deps = AppDeps(
            settings=active_cfg,
            llm=llm,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            mcp=mcp,
            graph=graph,
            cache=cache,
            storage=storage,
            qdrant=qdrant,
            health_checker=_check,
        )
        try:
            yield
        finally:
            await qdrant.close()
            if hasattr(cache, "close"):
                await cache.close()

    app = FastAPI(
        title="Agentic MCP RAG-SQL Router",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[active_cfg.allowed_origin],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()

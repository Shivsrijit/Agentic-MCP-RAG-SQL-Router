# Offline tests for FastAPI routes, API key auth, rate limiting, CORS, upload, and SSE stream order.

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from backend.agent.graph import build_graph
from backend.agent.mcp_client import StubMCPClient
from backend.agent.state import RouterDecision
from backend.api.main import AppDeps, create_app
from backend.cache.redis_client import InMemoryRedisStore, normalize_query
from backend.core.config import Settings
from backend.core.llm import FakeEmbedder, FakeLLM
from backend.ingestion.indexer import SimpleBM25Sparse
from backend.ingestion.storage import LocalStorage


def _make_test_app(
    tmp_path: Path,
    *,
    llm: FakeLLM | None = None,
    mcp: StubMCPClient | None = None,
    health_result: dict[str, str] | None = None,
    rate_limit: int = 20,
) -> tuple[TestClient, InMemoryRedisStore, FakeLLM]:
    cfg = Settings(
        _env_file=None,
        fake_models=True,
        app_api_key="secret-test-key",
        allowed_origin="http://localhost:3000",
        rate_limit_per_min=rate_limit,
        local_docs_dir=str(tmp_path / "docs"),
    )
    active_llm = llm or FakeLLM(
        structured_responses=[RouterDecision(route="rag", reason="Policy question")],
        text_responses=["electronics return policy"],
        stream_responses=[["Returns ", "require ", "unopened packaging."]],
    )
    active_mcp = mcp or StubMCPClient()
    cache = InMemoryRedisStore()
    qdrant = AsyncQdrantClient(":memory:")
    graph = build_graph(active_llm, active_mcp, enable_planner=False)

    async def _health() -> dict[str, str]:
        return health_result or {"postgres": "ok", "redis": "ok", "qdrant": "ok"}

    deps = AppDeps(
        settings=cfg,
        llm=active_llm,
        embedder=FakeEmbedder(dim=cfg.resolved_embed_dim),
        sparse_embedder=SimpleBM25Sparse(),
        mcp=active_mcp,
        graph=graph,
        cache=cache,
        storage=LocalStorage(tmp_path / "docs"),
        qdrant=qdrant,
        health_checker=_health,
    )
    app = create_app(cfg=cfg, deps_override=deps)
    return TestClient(app), cache, active_llm


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip() or block.strip().startswith(":"):
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_health_ok_and_503_degraded(tmp_path: Path) -> None:
    """Health check returns 200 when all stores pass and 503 when any fails."""
    client_ok, _, _ = _make_test_app(tmp_path)
    with client_ok as c:
        res = c.get("/api/health")
        assert res.status_code == 200
        assert res.json() == {"status": "ok", "checks": {"postgres": "ok", "redis": "ok", "qdrant": "ok"}}

    client_bad, _, _ = _make_test_app(
        tmp_path, health_result={"postgres": "ok", "redis": "error", "qdrant": "ok"}
    )
    with client_bad as c:
        res = c.get("/api/health")
        assert res.status_code == 503
        assert res.json()["status"] == "degraded"


def test_auth_rate_limit_validation_and_cors(tmp_path: Path) -> None:
    """Missing/wrong API key -> 401; 22nd call -> 429; bad query -> 422; CORS header restricted."""
    client, _, _ = _make_test_app(tmp_path, rate_limit=20)
    headers = {"X-API-Key": "secret-test-key"}

    with client as c:
        assert c.post("/api/chat/stream", json={"query": "hi"}).status_code == 401
        assert c.post("/api/chat/stream", json={"query": "hi"}, headers={"X-API-Key": "wrong"}).status_code == 401

        # Blank or >2000 char queries -> 422
        assert c.post("/api/chat/stream", json={"query": "   "}, headers=headers).status_code == 422
        assert c.post("/api/chat/stream", json={"query": "x" * 2001}, headers=headers).status_code == 422

        # Non-PDF upload -> 415
        bad_up = c.post(
            "/api/documents/upload",
            files={"file": ("notes.txt", b"plain text", "text/plain")},
            headers=headers,
        )
        assert bad_up.status_code == 415

        # CORS preflight only allows configured ALLOWED_ORIGIN
        cors_ok = c.options(
            "/api/chat/stream",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert cors_ok.headers.get("access-control-allow-origin") == "http://localhost:3000"

        # Exceed rate limit (3 already used above -> burn through remaining and hit 429)
        statuses = [
            c.get("/api/documents/missing-id/status", headers=headers).status_code
            for _ in range(20)
        ]
        assert 429 in statuses


def test_sse_stream_order_and_cache_behavior(tmp_path: Path) -> None:
    """First-turn query streams events in order and caches; follow-up in session skips cache."""
    llm = FakeLLM(
        structured_responses=[
            RouterDecision(route="rag", reason="Policy lookup"),
            RouterDecision(route="direct", reason="Followup"),
        ],
        text_responses=["electronics return policy"],
        stream_responses=[
            ["Returns ", "require unopened box."],
            ["Followup answer."],
        ],
    )
    client, cache, _ = _make_test_app(tmp_path, llm=llm)
    headers = {"X-API-Key": "secret-test-key"}

    with client as c:
        # 1st identical query -> cache miss, runs graph, caches answer
        r1 = c.post("/api/chat/stream", json={"query": "What is the electronics return policy?"}, headers=headers)
        assert r1.status_code == 200
        ev1 = _parse_sse(r1.text)
        names1 = [name for name, _ in ev1]
        assert names1[0] == "trace" and ev1[0][1] == {"type": "cache", "hit": False}
        assert ev1[1] == ("trace", {"type": "route", "route": "rag", "reason": "Policy lookup"})
        assert "citation" in names1
        assert "token" in names1
        assert names1.index("citation") < names1.index("token")
        assert names1[-1] == "done"
        assert ev1[-1][1]["cache_hit"] is False
        session_id = ev1[-1][1]["session_id"]

        # 2nd identical first-turn query (normalized) -> cache hit!
        r2 = c.post(
            "/api/chat/stream",
            json={"query": "  what is the electronics   return policy  "},
            headers=headers,
        )
        ev2 = _parse_sse(r2.text)
        assert ev2[0] == ("trace", {"type": "cache", "hit": True})
        assert ev2[-1][0] == "done" and ev2[-1][1]["cache_hit"] is True

        # Follow-up in an existing session NEVER uses cache (even with identical query text)
        r3 = c.post(
            "/api/chat/stream",
            json={"query": "What is the electronics return policy?", "session_id": session_id},
            headers=headers,
        )
        ev3 = _parse_sse(r3.text)
        assert ev3[0] == ("trace", {"type": "cache", "hit": False})
        assert ev3[-1][1]["cache_hit"] is False

    assert normalize_query("  Hello   World?! ") == "hello world"
    assert cache.cache_version == 1


def test_pdf_upload_indexes_in_background_and_bumps_cache_version(tmp_path: Path) -> None:
    """Uploading a valid PDF queues indexing, updates status to indexed, and bumps cache_version."""
    from backend.scripts.make_sample_pdfs import generate_all_sample_pdfs

    pdf_dir = tmp_path / "sample_src"
    pdfs = generate_all_sample_pdfs(pdf_dir)
    pdf_bytes = pdfs[0].read_bytes()

    client, cache, _ = _make_test_app(tmp_path)
    headers = {"X-API-Key": "secret-test-key"}
    initial_version = cache.cache_version

    with client as c:
        up = c.post(
            "/api/documents/upload",
            files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert up.status_code == 202
        doc_id = up.json()["document_id"]

        # TestClient runs BackgroundTasks synchronously before returning from `post`
        st = c.get(f"/api/documents/{doc_id}/status", headers=headers)
        assert st.status_code == 200
        assert st.json()["status"] == "indexed"
        assert cache.cache_version == initial_version + 1

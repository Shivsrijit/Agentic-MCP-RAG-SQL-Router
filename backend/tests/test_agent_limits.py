# Offline unit tests for Phase 8 plan-and-execute loop, plan repair, caps, timeouts, and SSE events.

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from backend.agent.graph import build_graph
from backend.agent.mcp_client import StubMCPClient
from backend.agent.nodes.planner import validate_plan
from backend.agent.sql_generation import clear_schema_cache
from backend.agent.state import (
    Plan,
    PlanStep,
    ReflectDecision,
    RouterDecision,
    SQLQueryOutput,
)
from backend.api.main import AppDeps, create_app
from backend.cache.redis_client import InMemoryRedisStore
from backend.core.config import Settings
from backend.core.llm import FakeEmbedder, FakeLLM
from backend.ingestion.indexer import SimpleBM25Sparse
from backend.ingestion.storage import LocalStorage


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


async def test_three_step_plan_executes_in_dependency_order() -> None:
    """A 3-step plan (rag -> sql -> none) executes in dependency order and synthesizes."""
    clear_schema_cache()
    plan = Plan(
        steps=[
            PlanStep(id=1, goal="Look up electronics return policy", tool="rag", depends_on=[]),
            PlanStep(id=2, goal="Fetch refunds over $200 last month", tool="sql", depends_on=[1]),
            PlanStep(id=3, goal="Compare refunds against policy", tool="none", depends_on=[1, 2]),
        ]
    )
    llm = FakeLLM(
        structured_responses=[
            RouterDecision(route="complex", reason="Needs policy + SQL comparison"),
            plan,
            SQLQueryOutput(sql="SELECT customer_id, refund_amount FROM refunds WHERE refund_amount > 200 LIMIT 50"),
            ReflectDecision(sufficient=True, reason="Both policy and refund rows are present."),
        ],
        text_responses=[
            "electronics return policy $200 approval",
            "Customer 1 violated electronics policy (opened, no manager approval).",
        ],
        stream_responses=[["Customer 1 violated the electronics policy [Return_and_Refund_Policy.pdf, p. 1]."]],
    )
    mcp = StubMCPClient()
    graph = build_graph(llm, mcp, enable_planner=True, max_plan_steps=6, max_replans=2)

    res = await graph.ainvoke(
        {"query": "Which customers had refunds over $200 last month and violated policy?", "session_id": "p-3"},
        config={"configurable": {"thread_id": "p-3"}},
    )
    assert res["route"] == "complex"
    assert res["step_count"] == 3
    assert [s.status for s in res["plan"]] == ["done", "done", "done"]
    assert res["step_results"][3].tool == "none"
    assert len(res["citations"]) == 1
    assert "violated" in res["final_answer"]


async def test_invalid_plan_repairs_once_then_falls_back() -> None:
    """Invalid plans trigger one repair attempt; two invalid plans fall back to [rag, sql, none]."""
    clear_schema_cache()
    # Case 1: Forward dependency repaired on 2nd planner call
    bad_forward = Plan(
        steps=[
            PlanStep(id=1, goal="Step 1", tool="rag", depends_on=[2]),
            PlanStep(id=2, goal="Step 2", tool="sql", depends_on=[]),
        ]
    )
    repaired = Plan(
        steps=[
            PlanStep(id=1, goal="Fetch policy", tool="rag", depends_on=[]),
            PlanStep(id=2, goal="Fetch DB", tool="sql", depends_on=[1]),
        ]
    )
    llm_repair = FakeLLM(
        structured_responses=[
            RouterDecision(route="complex", reason="Hybrid"),
            bad_forward,
            repaired,
            SQLQueryOutput(sql="SELECT refund_id FROM refunds LIMIT 10"),
            ReflectDecision(sufficient=True, reason="Done"),
        ],
        text_responses=["policy"],
        stream_responses=[["Repaired plan succeeded."]],
    )
    graph_repair = build_graph(llm_repair, StubMCPClient(), enable_planner=True)
    res_repair = await graph_repair.ainvoke(
        {"query": "Hybrid question", "session_id": "p-repair"},
        config={"configurable": {"thread_id": "p-repair"}},
    )
    assert res_repair["step_count"] == 2
    assert res_repair["limitations"] == []

    # Case 2: Too many steps twice -> fallback 3-step plan + recorded limitation
    too_many = Plan(
        steps=[PlanStep(id=i, goal=f"Step {i}", tool="rag", depends_on=[]) for i in range(1, 8)]
    )
    bad_tool = Plan.model_construct(
        steps=[PlanStep.model_construct(id=1, goal="Bad", tool="bash", depends_on=[], status="pending")]
    )
    # Direct validate_plan check for unknown tool
    try:
        validate_plan(bad_tool, max_steps=6)
        raise AssertionError("Expected ValueError for unknown tool")
    except ValueError:
        pass

    llm_fallback = FakeLLM(
        structured_responses=[
            RouterDecision(route="complex", reason="Hybrid"),
            too_many,
            too_many,
            SQLQueryOutput(sql="SELECT refund_id FROM refunds LIMIT 10"),
            ReflectDecision(sufficient=True, reason="Done"),
        ],
        text_responses=["policy", "comparison complete"],
        stream_responses=[["Fallback succeeded."]],
    )
    graph_fb = build_graph(llm_fallback, StubMCPClient(), enable_planner=True, max_plan_steps=6)
    res_fb = await graph_fb.ainvoke(
        {"query": "Fallback question", "session_id": "p-fb"},
        config={"configurable": {"thread_id": "p-fb"}},
    )
    assert [s.tool for s in res_fb["plan"]] == ["rag", "sql", "none"]
    assert any("fell back to default plan" in lim for lim in res_fb["limitations"])


async def test_never_exceeds_step_or_replan_caps(tmp_path: Path) -> None:
    """Even if LLM keeps asking to replan, MAX_PLAN_STEPS and MAX_REPLANS are enforced and emitted."""
    clear_schema_cache()
    # Each plan has 2 steps; reflector always says sufficient=False -> hits max_replans=1
    plan_a = Plan(
        steps=[
            PlanStep(id=1, goal="Search policy", tool="rag"),
            PlanStep(id=2, goal="Query refunds", tool="sql", depends_on=[1]),
        ]
    )
    plan_b = Plan(
        steps=[
            PlanStep(id=3, goal="Compare", tool="none", depends_on=[1, 2]),
        ]
    )
    llm = FakeLLM(
        structured_responses=[
            RouterDecision(route="complex", reason="Hybrid"),
            plan_a,
            SQLQueryOutput(sql="SELECT refund_id FROM refunds LIMIT 5"),
            ReflectDecision(sufficient=False, reason="Need deeper check"),
            plan_b,
            ReflectDecision(sufficient=False, reason="Still not enough"),
        ],
        text_responses=["policy", "Comparison summary"],
        stream_responses=[["Best-effort answer with limitations."]],
    )
    mcp = StubMCPClient()
    graph = build_graph(llm, mcp, enable_planner=True, max_plan_steps=6, max_replans=1)

    cfg = Settings(_env_file=None, fake_models=True, app_api_key="k", local_docs_dir=str(tmp_path))
    deps = AppDeps(
        settings=cfg,
        llm=llm,
        embedder=FakeEmbedder(dim=cfg.resolved_embed_dim),
        sparse_embedder=SimpleBM25Sparse(),
        mcp=mcp,
        graph=graph,
        cache=InMemoryRedisStore(),
        storage=LocalStorage(tmp_path),
        qdrant=AsyncQdrantClient(":memory:"),
        health_checker=lambda: asyncio.sleep(0, result={"postgres": "ok", "redis": "ok", "qdrant": "ok"}),
    )
    app = create_app(cfg=cfg, deps_override=deps)

    with TestClient(app) as client:
        res = client.post(
            "/api/chat/stream",
            json={"query": "Keep replanning test"},
            headers={"X-API-Key": "k"},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)

    event_names = [n for n, _ in events]
    assert "plan" in event_names
    assert ("trace", {"type": "replan", "reason": "Need deeper check", "replans_used": 1}) in events
    assert ("trace", {"type": "limit_reached", "limit": "max_replans"}) in events
    assert any(n == "trace" and d.get("type") == "step_start" for n, d in events)
    assert any(n == "trace" and d.get("type") == "step_result" for n, d in events)
    assert event_names[-1] == "done"

    # Also verify MAX_PLAN_STEPS stops further replans/steps with limit_reached="max_steps"
    clear_schema_cache()
    two_step_plan = Plan(
        steps=[
            PlanStep(id=1, goal="Step 1", tool="rag"),
            PlanStep(id=2, goal="Step 2", tool="sql", depends_on=[1]),
        ]
    )
    llm_cap = FakeLLM(
        structured_responses=[
            RouterDecision(route="complex", reason="Hybrid"),
            two_step_plan,
            SQLQueryOutput(sql="SELECT refund_id FROM refunds LIMIT 5"),
            ReflectDecision(sufficient=False, reason="Would like an extra step"),
        ],
        text_responses=["policy"],
        stream_responses=[["Stopped at max steps."]],
    )
    graph_cap = build_graph(llm_cap, StubMCPClient(), enable_planner=True, max_plan_steps=2, max_replans=2)
    res_cap = await graph_cap.ainvoke(
        {"query": "Max steps cap test", "session_id": "p-max-steps"},
        config={"configurable": {"thread_id": "p-max-steps"}},
    )
    assert res_cap["step_count"] == 2
    assert res_cap["limit_reached"] == "max_steps"
    assert any("max_steps" in lim for lim in res_cap["limitations"])


async def test_empty_rag_replans_once_and_zero_sql_rows_does_not_replan() -> None:
    """Empty RAG triggers 1 replan; 0 SQL rows is accepted without replanning."""
    clear_schema_cache()
    plan_initial = Plan(
        steps=[
            PlanStep(id=1, goal="Search specific policy code", tool="rag"),
            PlanStep(id=2, goal="Query refunds", tool="sql", depends_on=[1]),
        ]
    )
    plan_broader = Plan(
        steps=[
            PlanStep(id=2, goal="Broaden policy search", tool="rag"),
            PlanStep(id=3, goal="Query refunds", tool="sql", depends_on=[2]),
        ]
    )
    llm = FakeLLM(
        structured_responses=[
            RouterDecision(route="complex", reason="Hybrid"),
            plan_initial,
            plan_broader,
            SQLQueryOutput(sql="SELECT refund_id FROM refunds WHERE refund_amount > 99999 LIMIT 10"),
            ReflectDecision(sufficient=True, reason="Zero rows is a valid answer."),
        ],
        text_responses=["rare term", "return policy"],
        stream_responses=[["Found policy, and 0 matching refunds."]],
    )
    mcp = StubMCPClient(
        rag_responses=[
            {"results": []},  # First search returns 0 -> triggers 1 replan
            {
                "results": [
                    {
                        "doc_name": "Return_and_Refund_Policy.pdf",
                        "page": 1,
                        "score": 0.75,
                        "text": "Refunds over $200 require manager approval.",
                        "chunk_id": "c1",
                    }
                ]
            },
        ],
        sql_responses=[
            {"ok": True, "executed_sql": "SELECT refund_id FROM refunds LIMIT 10", "columns": ["refund_id"], "rows": [], "row_count": 0, "truncated": False}
        ],
    )
    graph = build_graph(llm, mcp, enable_planner=True, max_plan_steps=6, max_replans=2)
    res = await graph.ainvoke(
        {"query": "Check policy and huge refunds", "session_id": "p-empty"},
        config={"configurable": {"thread_id": "p-empty"}},
    )
    assert res["replan_count"] == 1
    assert res["sql_result"].ok is True and res["sql_result"].row_count == 0
    assert res["limitations"] == []


async def test_step_timeout_handled_gracefully_without_crashing() -> None:
    """A slow MCP call exceeding STEP_TIMEOUT_S records a timeout limitation instead of crashing."""
    clear_schema_cache()

    class _SlowMCP(StubMCPClient):
        async def search_documents(self, query: str, top_k: int = 5) -> dict[str, Any]:
            await asyncio.sleep(2.0)
            return await super().search_documents(query, top_k)

    plan = Plan(steps=[PlanStep(id=1, goal="Slow doc lookup", tool="rag")])
    llm = FakeLLM(
        structured_responses=[RouterDecision(route="complex", reason="Hybrid"), plan],
        text_responses=["slow query"],
        stream_responses=[["Timed out searching documents; please retry."]],
    )
    # max_replans=0 so timeout immediately finishes cleanly with a limitation
    graph = build_graph(
        llm,
        _SlowMCP(),
        enable_planner=True,
        step_timeout_s=1,  # 1s timeout triggers cleanly against 2s sleep
        max_replans=0,
    )
    res = await graph.ainvoke(
        {"query": "Timeout test", "session_id": "p-timeout"},
        config={"configurable": {"thread_id": "p-timeout"}},
    )
    assert any("timed out" in lim.lower() for lim in res["limitations"])
    assert "Timed out" in res["final_answer"]

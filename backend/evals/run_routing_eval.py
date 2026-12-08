# Routing & plan-quality evaluation script.
# Run offline wiring check: `python -m backend.evals.run_routing_eval --fake`
# Run live comparison:     `python -m backend.evals.run_routing_eval --planner on|off`

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from backend.agent.graph import build_graph
from backend.agent.mcp_client import MCPClientProtocol, MCPToolClient, StubMCPClient
from backend.agent.state import Plan, PlanStep, ReflectDecision, RouterDecision, SQLQueryOutput
from backend.core.config import settings
from backend.core.llm import FakeLLM, LLMClient, get_llm_client

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
RESULTS_ROOT = Path(__file__).parent / "results"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _check_plan_quality(item: dict[str, Any], result: dict[str, Any], max_steps: int) -> bool:
    expected_tools = item.get("expected_tools") or []
    if not expected_tools:
        return True
    plan = result.get("plan") or []
    if plan:
        if len(plan) > max_steps:
            return False
        used_tools = {s.tool for s in plan}
        if not all(t in used_tools for t in expected_tools):
            return False
        # For hybrid queries, verify `none` comparison (if present) comes after tool calls
        if "rag" in used_tools and "sql" in used_tools and "none" in used_tools:
            max_tool_id = max(s.id for s in plan if s.tool in ("rag", "sql"))
            min_none_id = min(s.id for s in plan if s.tool == "none")
            return min_none_id > max_tool_id
        return True

    # Fast-path or planner-off fallback: verify expected tools appeared in tool_traces
    traces = {t.get("tool") for t in result.get("tool_traces", [])}
    needed_mcp = []
    if "rag" in expected_tools:
        needed_mcp.append("search_documents")
    if "sql" in expected_tools:
        needed_mcp.append("run_read_only_query")
    return all(t in traces for t in needed_mcp)


def _build_fake_llm_for_item(item: dict[str, Any], planner_on: bool) -> FakeLLM:
    route = item["expected_route"]
    structured: list[Any] = [RouterDecision(route=route, reason="Fake eval route")]
    texts: list[str] = []

    if route == "rag":
        texts.append(item["question"][:60])
    elif route == "sql":
        structured.append(SQLQueryOutput(sql="SELECT COUNT(*) FROM refunds LIMIT 50"))
    elif route == "complex":
        if planner_on:
            structured.append(
                Plan(
                    steps=[
                        PlanStep(id=1, goal="Lookup policy", tool="rag"),
                        PlanStep(id=2, goal="Query DB", tool="sql", depends_on=[1]),
                        PlanStep(id=3, goal="Compare", tool="none", depends_on=[1, 2]),
                    ]
                )
            )
            texts.extend(["policy query", "comparison complete"])
            structured.append(SQLQueryOutput(sql="SELECT refund_id FROM refunds LIMIT 50"))
            structured.append(ReflectDecision(sufficient=True, reason="Complete"))
        else:
            texts.append("policy query")
            structured.append(SQLQueryOutput(sql="SELECT refund_id FROM refunds LIMIT 50"))

    return FakeLLM(
        structured_responses=structured,
        text_responses=texts,
        stream_responses=[[item.get("reference_answer", "Fake answer.")]],
    )


async def run_eval(*, planner_on: bool, fake: bool) -> dict[str, Any]:
    # Evaluating routing accuracy, plan quality, step counts, replan rate, and latency.
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for item in dataset:
        llm: LLMClient = _build_fake_llm_for_item(item, planner_on) if fake else get_llm_client(settings)
        mcp: MCPClientProtocol = (
            StubMCPClient()
            if fake
            else MCPToolClient(rag_url=settings.rag_mcp_url, sql_url=settings.sql_mcp_url)
        )
        graph = build_graph(
            llm,
            mcp,
            enable_planner=planner_on,
            max_plan_steps=settings.max_plan_steps,
            max_replans=settings.max_replans,
            step_timeout_s=settings.step_timeout_s,
            reflect_with_llm=settings.reflect_with_llm,
            history_limit=settings.history_messages,
        )

        started = time.perf_counter()
        state_in: dict[str, Any] = {
            "query": item["question"],
            "session_id": f"eval-{item['id']}",
            "messages": item.get("history", []),
        }
        res = await graph.ainvoke(
            state_in,
            config={"configurable": {"thread_id": f"eval-{item['id']}"}},
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        latencies_ms.append(elapsed_ms)

        route_ok = res.get("route") == item["expected_route"]
        plan_ok = _check_plan_quality(item, res, settings.max_plan_steps)
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "expected_route": item["expected_route"],
                "actual_route": res.get("route"),
                "route_ok": route_ok,
                "plan_ok": plan_ok,
                "steps": int(res.get("step_count", 0)),
                "replans": int(res.get("replan_count", 0)),
                "latency_ms": elapsed_ms,
            }
        )

    total = len(rows) or 1
    summary = {
        "mode": "fake" if fake else "live",
        "planner": "on" if planner_on else "off",
        "total_items": len(rows),
        "routing_accuracy": round(sum(1 for r in rows if r["route_ok"]) / total, 4),
        "plan_quality_rate": round(sum(1 for r in rows if r["plan_ok"]) / total, 4),
        "avg_steps_per_query": round(sum(r["steps"] for r in rows) / total, 2),
        "replan_rate": round(sum(1 for r in rows if r["replans"] > 0) / total, 4),
        "p50_latency_ms": _percentile(latencies_ms, 50),
        "p95_latency_ms": _percentile(latencies_ms, 95),
        "items": rows,
    }
    return summary


def main() -> None:
    # Handling cLI entrypoint for routing & plan-quality evals.
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run routing & plan quality evaluation.")
    parser.add_argument("--planner", choices=["on", "off"], default="on")
    parser.add_argument("--fake", action="store_true", help="Run with FakeLLM/StubMCPClient.")
    args = parser.parse_args()

    summary = asyncio.run(run_eval(planner_on=args.planner == "on", fake=args.fake))
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RESULTS_ROOT / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"routing_eval_planner_{args.planner}.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("| Metric | Value |")
    print("|---|---|")
    for key in (
        "mode",
        "planner",
        "total_items",
        "routing_accuracy",
        "plan_quality_rate",
        "avg_steps_per_query",
        "replan_rate",
        "p50_latency_ms",
        "p95_latency_ms",
    ):
        print(f"| {key} | {summary[key]} |")
    print(f"\nSaved results to {out_file}")


if __name__ == "__main__":
    main()

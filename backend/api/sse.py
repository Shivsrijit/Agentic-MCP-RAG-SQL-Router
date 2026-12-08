# SSE stream adapter translating LangGraph `astream_events` v2 into our API event contract.
# Emits events in strict order:
#   trace(cache) -> trace(route) -> [plan / step traces] -> citation -> token* -> done

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from sse_starlette.sse import ServerSentEvent

from backend.agent.state import Citation, PlanStep, SQLResult
from backend.core.logging import get_logger
from backend.core.tracing import generate_trace_id

logger = get_logger("api.sse")


def format_sse(event_name: str, data: dict[str, Any]) -> ServerSentEvent:
    # Wrapping an event name and JSON-serializable dict as a Starlette SSE event.
    return ServerSentEvent(event=event_name, data=json.dumps(data, default=str))


def _serialize_citations(citations: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in citations:
        if isinstance(item, Citation):
            out.append(item.model_dump())
        elif isinstance(item, dict):
            out.append(item)
    return out


def _serialize_plan(steps: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for step in steps:
        if isinstance(step, PlanStep):
            out.append(step.model_dump())
        elif isinstance(step, dict):
            out.append(step)
    return out


async def stream_chat_sse(
    *,
    graph: Any,
    query: str,
    session_id: str,
    is_first_turn: bool,
    cache: Any,
    cache_ttl_s: int,
    callbacks: list[Any] | None = None,
    langfuse_metadata: dict[str, Any] | None = None,
    trace_id: str | None = None,
) -> AsyncIterator[ServerSentEvent]:
    # Streaming SSE events for a single chat query, using cache on eligible first turns.
    started = time.perf_counter()
    active_trace_id = trace_id or generate_trace_id()

    # 1. Only check cache when the session has no prior conversation turns
    if is_first_turn:
        try:
            cached = await cache.get_cached_response(query)
        except Exception as exc:
            logger.warning("cache_lookup_failed", extra={"error": str(exc)[:150]})
            cached = None

        if cached is not None:
            yield format_sse("trace", {"type": "cache", "hit": True})
            yield format_sse(
                "trace",
                {
                    "type": "route",
                    "route": cached.get("route", "direct"),
                    "reason": cached.get("route_reason", "cached"),
                },
            )
            cached_citations = cached.get("citations") or []
            if cached_citations:
                yield format_sse("citation", {"citations": cached_citations})
            answer = str(cached.get("final_answer", ""))
            if answer:
                # Replay answer in small chunks so client streaming logic stays identical
                words = answer.split(" ")
                for idx, word in enumerate(words):
                    piece = word + (" " if idx < len(words) - 1 else "")
                    yield format_sse("token", {"text": piece})
            latency_ms = int((time.perf_counter() - started) * 1000)
            yield format_sse(
                "done",
                {
                    "latency_ms": latency_ms,
                    "trace_id": active_trace_id,
                    "cache_hit": True,
                    "session_id": session_id,
                },
            )
            return

    yield format_sse("trace", {"type": "cache", "hit": False})

    config: dict[str, Any] = {"configurable": {"thread_id": session_id}}
    if callbacks:
        config["callbacks"] = callbacks
    if langfuse_metadata:
        config["metadata"] = langfuse_metadata

    accumulated_citations: list[dict[str, Any]] = []
    citations_emitted = False
    route = "direct"
    route_reason = ""
    final_answer = ""
    limitations: list[str] = []
    limit_reached: str | None = None
    had_error = False

    def _dedup_add_citations(new_items: list[Any]) -> None:
        seen = {(c["doc_name"], c["page"]) for c in accumulated_citations}
        for item in _serialize_citations(new_items):
            key = (item.get("doc_name"), item.get("page"))
            if key not in seen:
                seen.add(key)
                accumulated_citations.append(item)

    try:
        async for ev in graph.astream_events(
            {"query": query, "session_id": session_id},
            config=config,
            version="v2",
        ):
            kind = ev.get("event")
            node = (ev.get("metadata") or {}).get("langgraph_node")
            data = ev.get("data") or {}

            # Emit tokens ONLY from `synthesizer_node` so router/planner JSON never leaks
            if (
                kind == "on_custom_event"
                and ev.get("name") == "synthesizer_token"
                and node == "synthesizer_node"
            ):
                if not citations_emitted and accumulated_citations:
                    yield format_sse("citation", {"citations": accumulated_citations})
                    citations_emitted = True
                token_text = str(data.get("text", ""))
                if token_text:
                    yield format_sse("token", {"text": token_text})
                continue

            if kind != "on_chain_end" or not node:
                continue
            output = data.get("output")
            if not isinstance(output, dict):
                continue

            if node == "router_node" and "route" in output:
                route = str(output["route"])
                route_reason = str(output.get("route_reason", ""))
                yield format_sse("trace", {"type": "route", "route": route, "reason": route_reason})

            elif node == "planner_node" and "plan" in output:
                yield format_sse("plan", {"steps": _serialize_plan(output["plan"])})

            elif node in ("rag_node", "sql_node", "complex_fallback_node"):
                if output.get("citations"):
                    _dedup_add_citations(output["citations"])
                if output.get("rag_context") is not None and node in ("rag_node", "complex_fallback_node"):
                    rag_traces = [t for t in output.get("tool_traces", []) if t.get("tool") == "search_documents"]
                    latency = rag_traces[-1]["latency_ms"] if rag_traces else 0
                    yield format_sse(
                        "trace",
                        {
                            "type": "retrieval",
                            "step": 1,
                            "results": len(output.get("rag_context") or []),
                            "latency_ms": latency,
                        },
                    )
                if output.get("sql_result") is not None and node in ("sql_node", "complex_fallback_node"):
                    sr = output["sql_result"]
                    sql_traces = [t for t in output.get("tool_traces", []) if t.get("tool") == "run_read_only_query"]
                    latency = sql_traces[-1]["latency_ms"] if sql_traces else 0
                    if isinstance(sr, SQLResult):
                        yield format_sse(
                            "trace",
                            {
                                "type": "sql",
                                "step": 1 if node == "sql_node" else 2,
                                "sql": sr.executed_sql,
                                "row_count": sr.row_count,
                                "latency_ms": latency,
                            },
                        )
                if output.get("limitations"):
                    limitations = list(output["limitations"])

            elif node == "executor_node":
                if output.get("citations"):
                    _dedup_add_citations(output["citations"])
                if output.get("limitations"):
                    limitations = list(output["limitations"])

                step_id = output.get("current_step")
                step_results = output.get("step_results") or {}
                step_res = step_results.get(step_id) if step_id is not None else None
                if step_res is not None:
                    yield format_sse(
                        "trace",
                        {"type": "step_start", "step": step_res.step_id, "tool": step_res.tool},
                    )
                    traces = output.get("tool_traces") or []
                    last_latency = traces[-1]["latency_ms"] if traces else 0
                    if step_res.tool == "rag":
                        yield format_sse(
                            "trace",
                            {
                                "type": "retrieval",
                                "step": step_res.step_id,
                                "results": len(step_res.chunks),
                                "latency_ms": last_latency,
                            },
                        )
                    elif step_res.tool == "sql" and step_res.sql_result is not None:
                        yield format_sse(
                            "trace",
                            {
                                "type": "sql",
                                "step": step_res.step_id,
                                "sql": step_res.sql_result.executed_sql,
                                "row_count": step_res.sql_result.row_count,
                                "latency_ms": last_latency,
                            },
                        )
                    yield format_sse(
                        "trace",
                        {"type": "step_result", "step": step_res.step_id, "ok": step_res.ok},
                    )
                if output.get("plan"):
                    yield format_sse("plan", {"steps": _serialize_plan(output["plan"])})

            elif node == "reflector_node":
                if output.get("limitations"):
                    limitations = list(output["limitations"])
                if output.get("limit_reached"):
                    limit_reached = str(output["limit_reached"])
                    yield format_sse("trace", {"type": "limit_reached", "limit": limit_reached})
                if output.get("need_replan"):
                    yield format_sse(
                        "trace",
                        {
                            "type": "replan",
                            "reason": str(output.get("replan_reason", "")),
                            "replans_used": int(output.get("replan_count", 0)),
                        },
                    )

            elif node == "synthesizer_node":
                if not citations_emitted and accumulated_citations:
                    yield format_sse("citation", {"citations": accumulated_citations})
                    citations_emitted = True
                final_answer = str(output.get("final_answer", ""))

    except Exception as exc:
        had_error = True
        logger.exception("sse_stream_failed", extra={"error": str(exc)[:200]})
        yield format_sse(
            "error",
            {"message": "An internal error occurred while processing your request."},
        )

    # Save successful, un-limited first-turn answers to Redis cache
    if (
        not had_error
        and is_first_turn
        and final_answer
        and not limitations
        and limit_reached is None
    ):
        try:
            await cache.set_cached_response(
                query,
                {
                    "route": route,
                    "route_reason": route_reason,
                    "citations": accumulated_citations,
                    "final_answer": final_answer,
                },
                ttl_s=cache_ttl_s,
            )
        except Exception as exc:
            logger.warning("cache_store_failed", extra={"error": str(exc)[:150]})

    latency_ms = int((time.perf_counter() - started) * 1000)
    yield format_sse(
        "done",
        {
            "latency_ms": latency_ms,
            "trace_id": active_trace_id,
            "cache_hit": False,
            "session_id": session_id,
        },
    )

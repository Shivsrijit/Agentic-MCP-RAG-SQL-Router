# LangGraph StateGraph wiring for fast paths and the plan-and-execute loop.
# Compiles with MemorySaver (keyed by `thread_id = session_id`) so follow-up
# questions keep prior turns in memory automatically.

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from backend.agent.mcp_client import MCPClientProtocol
from backend.agent.nodes.executor import executor_node
from backend.agent.nodes.fast_paths import complex_fallback_node, rag_node, sql_node
from backend.agent.nodes.planner import planner_node
from backend.agent.nodes.reflector import reflector_node
from backend.agent.nodes.router import router_node
from backend.agent.nodes.synthesizer import synthesizer_node
from backend.agent.state import AgentState
from backend.core.llm import LLMClient


def _route_after_router(state: AgentState) -> str:
    route = state.get("route", "direct")
    if route in ("direct", "rag", "sql", "complex"):
        return route
    return "direct"


def _route_after_reflector(state: AgentState, *, max_plan_steps: int) -> str:
    if state.get("need_replan"):
        return "replan"
    if state.get("limit_reached"):
        return "finish"
    step_count = int(state.get("step_count", 0))
    plan = state.get("plan", [])
    done_ids = {s.id for s in plan if s.status == "done"}
    has_runnable = any(
        s.status == "pending" and all(dep in done_ids for dep in s.depends_on)
        for s in plan
    )
    if has_runnable and step_count < max_plan_steps:
        return "execute"
    return "finish"


def build_graph(
    llm: LLMClient,
    mcp: MCPClientProtocol,
    *,
    enable_planner: bool = True,
    max_plan_steps: int = 6,
    max_replans: int = 2,
    step_timeout_s: int = 30,
    reflect_with_llm: bool = True,
    history_limit: int = 6,
    checkpointer: Any | None = None,
) -> Any:
    # Building and compile the LangGraph StateGraph with MemorySaver checkpointer.
    builder = StateGraph(AgentState)

    async def _router(state: AgentState) -> dict[str, Any]:
        return await router_node(state, llm=llm, history_limit=history_limit)

    async def _rag(state: AgentState) -> dict[str, Any]:
        return await rag_node(state, llm=llm, mcp=mcp)

    async def _sql(state: AgentState) -> dict[str, Any]:
        return await sql_node(state, llm=llm, mcp=mcp, history_limit=history_limit)

    async def _complex_fallback(state: AgentState) -> dict[str, Any]:
        return await complex_fallback_node(state, llm=llm, mcp=mcp, history_limit=history_limit)

    async def _planner(state: AgentState) -> dict[str, Any]:
        return await planner_node(
            state,
            llm=llm,
            max_steps=max_plan_steps,
            history_limit=history_limit,
        )

    async def _executor(state: AgentState) -> dict[str, Any]:
        return await executor_node(
            state,
            llm=llm,
            mcp=mcp,
            step_timeout_s=step_timeout_s,
            history_limit=history_limit,
        )

    async def _reflector(state: AgentState) -> dict[str, Any]:
        return await reflector_node(
            state,
            llm=llm,
            max_plan_steps=max_plan_steps,
            max_replans=max_replans,
            reflect_with_llm=reflect_with_llm,
        )

    async def _synthesizer(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await synthesizer_node(state, config=config, llm=llm, history_limit=history_limit)

    builder.add_node("router_node", _router)
    builder.add_node("rag_node", _rag)
    builder.add_node("sql_node", _sql)
    builder.add_node("complex_fallback_node", _complex_fallback)
    builder.add_node("planner_node", _planner)
    builder.add_node("executor_node", _executor)
    builder.add_node("reflector_node", _reflector)
    builder.add_node("synthesizer_node", _synthesizer)

    builder.add_edge(START, "router_node")
    builder.add_conditional_edges(
        "router_node",
        _route_after_router,
        {
            "direct": "synthesizer_node",
            "rag": "rag_node",
            "sql": "sql_node",
            "complex": "planner_node" if enable_planner else "complex_fallback_node",
        },
    )
    builder.add_edge("rag_node", "synthesizer_node")
    builder.add_edge("sql_node", "synthesizer_node")
    builder.add_edge("complex_fallback_node", "synthesizer_node")

    # Plan-and-execute loop: planner -> executor -> reflector -> (executor | planner | synthesizer)
    builder.add_edge("planner_node", "executor_node")
    builder.add_edge("executor_node", "reflector_node")
    builder.add_conditional_edges(
        "reflector_node",
        lambda state: _route_after_reflector(state, max_plan_steps=max_plan_steps),
        {
            "execute": "executor_node",
            "replan": "planner_node",
            "finish": "synthesizer_node",
        },
    )
    builder.add_edge("synthesizer_node", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=active_checkpointer)

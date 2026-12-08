# LangGraph StateGraph wiring for the agentic router.
# Compiles with MemorySaver (keyed by `thread_id = session_id`) so follow-up
# questions automatically retain conversation history in memory.

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from backend.agent.mcp_client import MCPClientProtocol
from backend.agent.nodes.fast_paths import complex_fallback_node, rag_node, sql_node
from backend.agent.nodes.router import router_node
from backend.agent.nodes.synthesizer import synthesizer_node
from backend.agent.state import AgentState
from backend.core.llm import LLMClient


def _route_after_router(state: AgentState) -> str:
    route = state.get("route", "direct")
    if route in ("direct", "rag", "sql", "complex"):
        return route
    return "direct"


def build_graph(
    llm: LLMClient,
    mcp: MCPClientProtocol,
    *,
    enable_planner: bool = False,
    history_limit: int = 6,
    checkpointer: Any | None = None,
) -> Any:
    """Build and compile the LangGraph StateGraph with MemorySaver checkpointer."""
    builder = StateGraph(AgentState)

    async def _router(state: AgentState) -> dict[str, Any]:
        return await router_node(state, llm=llm, history_limit=history_limit)

    async def _rag(state: AgentState) -> dict[str, Any]:
        return await rag_node(state, llm=llm, mcp=mcp)

    async def _sql(state: AgentState) -> dict[str, Any]:
        return await sql_node(state, llm=llm, mcp=mcp, history_limit=history_limit)

    async def _complex_fallback(state: AgentState) -> dict[str, Any]:
        return await complex_fallback_node(state, llm=llm, mcp=mcp, history_limit=history_limit)

    async def _synthesizer(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await synthesizer_node(state, config=config, llm=llm, history_limit=history_limit)

    builder.add_node("router_node", _router)
    builder.add_node("rag_node", _rag)
    builder.add_node("sql_node", _sql)
    builder.add_node("complex_fallback_node", _complex_fallback)
    builder.add_node("synthesizer_node", _synthesizer)

    builder.add_edge(START, "router_node")
    builder.add_conditional_edges(
        "router_node",
        _route_after_router,
        {
            "direct": "synthesizer_node",
            "rag": "rag_node",
            "sql": "sql_node",
            "complex": "complex_fallback_node",
        },
    )
    builder.add_edge("rag_node", "synthesizer_node")
    builder.add_edge("sql_node", "synthesizer_node")
    builder.add_edge("complex_fallback_node", "synthesizer_node")
    builder.add_edge("synthesizer_node", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=active_checkpointer)

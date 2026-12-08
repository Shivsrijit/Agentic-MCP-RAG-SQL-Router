# Single-tool fast-path nodes (`rag_node`, `sql_node`) plus the sequential fallback
# (`complex_fallback_node`) used in Phase 6 and when `ENABLE_PLANNER=false`.

from __future__ import annotations

from typing import Any

from backend.agent.mcp_client import MCPClientProtocol
from backend.agent.prompts import SEARCH_QUERY_PROMPT
from backend.agent.sql_generation import generate_and_run_sql
from backend.agent.state import AgentState, Chunk, Citation
from backend.core.dates import today_iso
from backend.core.llm import LLMClient


def build_citations_from_chunks(chunks: list[Chunk]) -> list[Citation]:
    # Building deduplicated Citation cards from retrieved document chunks.
    seen: set[tuple[str, int]] = set()
    citations: list[Citation] = []
    for chunk in chunks:
        key = (chunk.doc_name, chunk.page)
        if key in seen:
            continue
        seen.add(key)
        snippet = chunk.text[:240].strip()
        citations.append(
            Citation(
                doc_name=chunk.doc_name,
                page=chunk.page,
                score=chunk.score,
                snippet=snippet,
            )
        )
    return citations


async def execute_rag_search(
    goal: str,
    *,
    llm: LLMClient,
    mcp: MCPClientProtocol,
    prior_results: str = "(none)",
    top_k: int = 5,
) -> tuple[list[Chunk], list[Citation], list[str]]:
    # Turning a goal into a focused search query and call `rag-mcp`.
    query_prompt = SEARCH_QUERY_PROMPT.format(
        today=today_iso(),
        prior_results=prior_results or "(none)",
        question=goal,
    )
    search_query = (await llm.text(query_prompt)).strip()
    if not search_query or search_query == "FakeLLM response.":
        # Fall back to the user goal directly when empty or running with unscripted FakeLLM
        search_query = goal

    raw = await mcp.search_documents(search_query, top_k=top_k)
    limitations: list[str] = []
    if raw.get("ok") is False:
        limitations.append(f"Document search failed: {raw.get('message', 'unknown error')}")
        return [], [], limitations

    chunks = [
        Chunk(
            doc_name=str(item.get("doc_name", "")),
            page=int(item.get("page", 1)),
            score=float(item.get("score", 0.0)),
            text=str(item.get("text", "")),
            chunk_id=str(item.get("chunk_id", "")),
        )
        for item in raw.get("results", [])
    ]
    if not chunks:
        limitations.append("No matching policy documents were found.")
    citations = build_citations_from_chunks(chunks)
    return chunks, citations, limitations


async def rag_node(
    state: AgentState,
    *,
    llm: LLMClient,
    mcp: MCPClientProtocol,
) -> dict[str, Any]:
    # Handling fast-path node that searches policy PDFs via `rag-mcp`.
    chunks, citations, limitations = await execute_rag_search(
        state.get("query", ""),
        llm=llm,
        mcp=mcp,
    )
    traces = list(state.get("tool_traces", []))
    if hasattr(mcp, "pop_traces"):
        traces.extend(mcp.pop_traces())

    return {
        "rag_context": chunks,
        "citations": citations,
        "limitations": [*state.get("limitations", []), *limitations],
        "tool_traces": traces,
    }


async def sql_node(
    state: AgentState,
    *,
    llm: LLMClient,
    mcp: MCPClientProtocol,
    history_limit: int = 6,
) -> dict[str, Any]:
    # Handling fast-path node that generates and runs one read-only SQL query via `sql-mcp`.
    sql_result, limitations = await generate_and_run_sql(
        state.get("query", ""),
        llm=llm,
        mcp=mcp,
        history=state.get("messages", []),
        history_limit=history_limit,
    )
    traces = list(state.get("tool_traces", []))
    if hasattr(mcp, "pop_traces"):
        traces.extend(mcp.pop_traces())

    return {
        "sql_result": sql_result,
        "limitations": [*state.get("limitations", []), *limitations],
        "tool_traces": traces,
    }


async def complex_fallback_node(
    state: AgentState,
    *,
    llm: LLMClient,
    mcp: MCPClientProtocol,
    history_limit: int = 6,
) -> dict[str, Any]:
    # Handling sequential rag + sql path used when `ENABLE_PLANNER=false`.
    rag_update = await rag_node(state, llm=llm, mcp=mcp)
    merged: AgentState = {**state, **rag_update}  # type: ignore[assignment]
    sql_update = await sql_node(merged, llm=llm, mcp=mcp, history_limit=history_limit)
    return {
        **rag_update,
        **sql_update,
    }

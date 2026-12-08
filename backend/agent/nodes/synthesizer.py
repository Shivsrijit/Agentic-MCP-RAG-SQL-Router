# Synthesizer node: streams the final grounded answer from gathered context.
# Every route (`direct`, `rag`, `sql`, `complex`) finishes here, and tokens are
# emitted via `adispatch_custom_event("synthesizer_token", ...)` so the FastAPI
# SSE layer only streams tokens produced by this node.

from __future__ import annotations

import contextlib
import json
from typing import Any

from langchain_core.callbacks import adispatch_custom_event
from langchain_core.runnables import RunnableConfig

from backend.agent.prompts import (
    DIRECT_PROMPT,
    DIRECT_SYSTEM,
    SYNTHESIZER_PROMPT,
    SYNTHESIZER_SYSTEM,
)
from backend.agent.sql_generation import format_history_lines
from backend.agent.state import AgentState
from backend.core.dates import today_iso
from backend.core.llm import LLMClient


def _format_rag_context(state: AgentState) -> str:
    chunks = state.get("rag_context", [])
    if not chunks:
        return "(none)"
    blocks = [
        f"[{c.doc_name}, p. {c.page}] (score={c.score:.2f}):\n{c.text}"
        for c in chunks
    ]
    return "\n\n---\n\n".join(blocks)


def _format_sql_result(state: AgentState) -> str:
    sql_res = state.get("sql_result")
    if sql_res is None:
        return "(none)"
    if not sql_res.ok:
        return f"SQL failed ({sql_res.error_type}): {sql_res.message}"
    return json.dumps(
        {
            "executed_sql": sql_res.executed_sql,
            "columns": sql_res.columns,
            "rows": sql_res.rows,
            "row_count": sql_res.row_count,
            "truncated": sql_res.truncated,
        },
        default=str,
    )


def _format_step_summaries(state: AgentState) -> str:
    step_results = state.get("step_results", {})
    if not step_results:
        return "(none)"
    lines = []
    for step_id in sorted(step_results):
        sr = step_results[step_id]
        lines.append(f"Step {step_id} ({sr.tool}, ok={sr.ok}): {sr.summary}")
    return "\n".join(lines)


async def synthesizer_node(
    state: AgentState,
    config: RunnableConfig | None = None,
    *,
    llm: LLMClient,
    history_limit: int = 6,
) -> dict[str, Any]:
    """Stream the final response tokens and update conversation `messages`."""
    query = state.get("query", "")
    history_text = format_history_lines(state.get("messages", []), limit=history_limit)
    today = today_iso()

    if state.get("route") == "direct":
        system = DIRECT_SYSTEM
        prompt = DIRECT_PROMPT.format(
            today=today,
            history=history_text,
            question=query,
        )
    else:
        limitations = state.get("limitations", [])
        limitations_text = "\n".join(f"- {item}" for item in limitations) if limitations else "(none)"
        system = SYNTHESIZER_SYSTEM
        prompt = SYNTHESIZER_PROMPT.format(
            today=today,
            question=query,
            history=history_text,
            rag_context=_format_rag_context(state),
            sql_result=_format_sql_result(state),
            step_summaries=_format_step_summaries(state),
            limitations=limitations_text,
        )

    parts: list[str] = []
    async for token in llm.stream_text(prompt, system=system):
        parts.append(token)
        # Only dispatch custom events when inside a LangGraph runnable context
        if config is not None:
            with contextlib.suppress(RuntimeError):
                await adispatch_custom_event("synthesizer_token", {"text": token}, config=config)

    answer = "".join(parts).strip()
    return {
        "final_answer": answer,
        "messages": [
            {"role": "user", "content": query},
            {"role": "assistant", "content": answer},
        ],
    }

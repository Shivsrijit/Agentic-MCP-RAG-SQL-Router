# Router node: classifies incoming queries into direct | rag | sql | complex.

from __future__ import annotations

from typing import Any

from backend.agent.prompts import ROUTER_PROMPT, ROUTER_SYSTEM
from backend.agent.sql_generation import format_history_lines
from backend.agent.state import AgentState, RouterDecision
from backend.core.dates import today_iso
from backend.core.llm import LLMClient


async def router_node(
    state: AgentState,
    *,
    llm: LLMClient,
    history_limit: int = 6,
) -> dict[str, Any]:
    """Classify the user question and reset per-turn agent working state."""
    question = state.get("query", "")
    history_text = format_history_lines(state.get("messages", []), limit=history_limit)
    prompt = ROUTER_PROMPT.format(
        today=today_iso(),
        history=history_text,
        question=question,
    )
    decision = await llm.structured(prompt, RouterDecision, system=ROUTER_SYSTEM)

    return {
        "route": decision.route,
        "route_reason": decision.reason,
        # Clear transient per-turn fields so multi-turn memory doesn't bleed across questions
        "plan": [],
        "current_step": None,
        "step_count": 0,
        "replan_count": 0,
        "replan_reason": "",
        "need_replan": False,
        "step_results": {},
        "rag_context": [],
        "sql_result": None,
        "tool_traces": [],
        "citations": [],
        "limitations": [],
        "limit_reached": None,
        "final_answer": "",
    }

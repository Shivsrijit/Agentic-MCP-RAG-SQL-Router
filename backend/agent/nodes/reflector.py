# Reflector node: enforces hard step/replan caps using deterministic rules first,
# with an optional single LLM sufficiency check only after multi-step plans finish.

from __future__ import annotations

from typing import Any

from backend.agent.nodes.executor import _format_prior_results
from backend.agent.prompts import REFLECTOR_PROMPT, REFLECTOR_SYSTEM
from backend.agent.state import AgentState, ReflectDecision
from backend.core.dates import today_iso
from backend.core.llm import LLMClient


async def reflector_node(
    state: AgentState,
    *,
    llm: LLMClient,
    max_plan_steps: int = 6,
    max_replans: int = 2,
    reflect_with_llm: bool = True,
) -> dict[str, Any]:
    # Deciding whether to continue executing, replan, or finish and synthesize.
    plan = state.get("plan", [])
    step_results = state.get("step_results", {})
    current_step_id = state.get("current_step")
    step_count = int(state.get("step_count", 0))
    replan_count = int(state.get("replan_count", 0))
    limitations = list(state.get("limitations", []))

    last_res = step_results.get(current_step_id) if current_step_id is not None else None
    has_pending = any(s.status == "pending" for s in plan)

    # Rule 1: Step failed after its own retry -> replan if budget remains, else finish
    if last_res is not None and not last_res.ok:
        if replan_count < max_replans and step_count < max_plan_steps:
            return {
                "need_replan": True,
                "replan_count": replan_count + 1,
                "replan_reason": f"Step {last_res.step_id} ({last_res.tool}) failed: {last_res.error}",
                "limit_reached": None,
            }
        limit_name = "max_replans" if replan_count >= max_replans else "max_steps"
        limitations.append(f"Stopped after step {last_res.step_id} failed ({limit_name} reached).")
        return {
            "need_replan": False,
            "limit_reached": limit_name,
            "limitations": limitations,
        }

    # Rule 2: `rag` step returned zero results -> replan ONCE to broaden query, else stop with limitation
    if last_res is not None and last_res.tool == "rag" and len(last_res.chunks) == 0:
        empty_rag_attempts = sum(
            1 for sr in step_results.values() if sr.tool == "rag" and sr.ok and len(sr.chunks) == 0
        )
        if empty_rag_attempts == 1 and replan_count < max_replans and step_count < max_plan_steps:
            return {
                "need_replan": True,
                "replan_count": replan_count + 1,
                "replan_reason": "Document search returned zero results; broaden search terms.",
                "limit_reached": None,
            }
        limitations.append("Document search returned no matching policy excerpts.")
        return {
            "need_replan": False,
            "limit_reached": None,
            "limitations": limitations,
        }

    # Rule 3: `sql` step returned zero rows -> valid answer! Never replan for 0 rows.
    # (Fall through to Rules 4-6.)

    # Rule 5 (checked alongside Rule 4): If we hit the hard step cap while steps remain, stop now
    if step_count >= max_plan_steps and has_pending:
        limitations.append(f"Reached MAX_PLAN_STEPS ({max_plan_steps}); some planned steps were skipped.")
        return {
            "need_replan": False,
            "limit_reached": "max_steps",
            "limitations": limitations,
        }

    # Rule 4: More runnable steps remain and we're still under MAX_PLAN_STEPS -> keep going
    done_ids = {s.id for s in plan if s.status == "done"}
    can_run_next = any(
        s.status == "pending" and all(dep in done_ids for dep in s.depends_on)
        for s in plan
    )
    if has_pending and can_run_next and step_count < max_plan_steps:
        return {"need_replan": False, "limit_reached": None}

    # Rule 6: All steps done; if >= 2 steps and REFLECT_WITH_LLM is enabled, do one sufficiency check
    if len(plan) >= 2 and reflect_with_llm:
        prompt = REFLECTOR_PROMPT.format(
            today=today_iso(),
            question=state.get("query", ""),
            prior_results=_format_prior_results(step_results),
        )
        verdict = await llm.structured(prompt, ReflectDecision, system=REFLECTOR_SYSTEM)
        if not verdict.sufficient:
            if replan_count < max_replans and step_count < max_plan_steps:
                return {
                    "need_replan": True,
                    "replan_count": replan_count + 1,
                    "replan_reason": verdict.reason,
                    "limit_reached": None,
                }
            limit_name = "max_replans" if replan_count >= max_replans else "max_steps"
            limitations.append(
                f"Evidence may be incomplete ({verdict.reason}), and {limit_name} was reached."
            )
            return {
                "need_replan": False,
                "limit_reached": limit_name,
                "limitations": limitations,
            }

    return {"need_replan": False, "limit_reached": None}

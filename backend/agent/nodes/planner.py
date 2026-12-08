# Planner node: breaks `complex` queries into a small dependency-ordered Plan.
# Validates step IDs, dependencies, tools, and step caps; asks the LLM once to
# repair invalid plans before falling back to a safe 3-step [rag, sql, none] plan.

from __future__ import annotations

from typing import Any

from backend.agent.prompts import PLANNER_PROMPT, PLANNER_SYSTEM
from backend.agent.sql_generation import format_history_lines
from backend.agent.state import AgentState, Plan, PlanStep
from backend.core.dates import today_iso
from backend.core.llm import LLMClient

_VALID_TOOLS = frozenset({"rag", "sql", "none"})


def validate_plan(
    plan: Plan,
    *,
    max_steps: int,
    prior_done_ids: set[int] | None = None,
) -> None:
    # Raising ValueError if step IDs, dependencies, tool names, or length violate rules.
    if not plan.steps:
        raise ValueError("Plan must contain at least 1 step.")
    if len(plan.steps) > max_steps:
        raise ValueError(f"Plan has {len(plan.steps)} steps, exceeding max_steps={max_steps}.")

    seen_ids: set[int] = set(prior_done_ids or ())
    prev_id = max(seen_ids, default=0)
    for step in plan.steps:
        if step.id <= prev_id:
            raise ValueError(f"Step IDs must be strictly ascending (got {step.id} after {prev_id}).")
        if step.id in seen_ids:
            raise ValueError(f"Duplicate step ID: {step.id}.")
        if step.tool not in _VALID_TOOLS:
            raise ValueError(f"Invalid tool {step.tool!r} on step {step.id}.")
        for dep in step.depends_on:
            if dep not in seen_ids:
                raise ValueError(
                    f"Step {step.id} depends_on={dep}, which is not an earlier step."
                )
        seen_ids.add(step.id)
        prev_id = step.id


def _fallback_plan(question: str, start_id: int = 1, done_ids: list[int] | None = None) -> list[PlanStep]:
    # Safe 3-step default: fetch policy -> fetch DB rows -> compare
    s1 = start_id
    s2 = start_id + 1
    s3 = start_id + 2
    deps_for_sql = list(done_ids or []) + [s1]
    return [
        PlanStep(
            id=s1,
            goal=f"Search company policies relevant to: {question}",
            tool="rag",
            depends_on=[],
        ),
        PlanStep(
            id=s2,
            goal=f"Query database records relevant to: {question}",
            tool="sql",
            depends_on=deps_for_sql,
        ),
        PlanStep(
            id=s3,
            goal=f"Compare database results against policy rules for: {question}",
            tool="none",
            depends_on=[s1, s2],
        ),
    ]


def _format_replan_context(state: AgentState) -> str:
    replan_reason = state.get("replan_reason", "")
    step_results = state.get("step_results", {})
    prior_plan = state.get("plan", [])
    if not replan_reason and not step_results:
        return ""

    completed_lines: list[str] = []
    for step in prior_plan:
        if step.status == "done" and step.id in step_results:
            sr = step_results[step.id]
            completed_lines.append(f"- Step {step.id} ({step.tool}): DONE — {sr.summary}")

    completed_block = "\n".join(completed_lines) if completed_lines else "(none)"
    return (
        f"\nREPLAN CONTEXT:\nPrevious plan needed adjustment because: {replan_reason}\n"
        f"Completed steps (keep their results, do NOT repeat them):\n{completed_block}\n"
        "Output ONLY the remaining steps needed, starting with IDs strictly greater than "
        "completed step IDs.\n"
    )


async def planner_node(
    state: AgentState,
    *,
    llm: LLMClient,
    max_steps: int = 6,
    history_limit: int = 6,
) -> dict[str, Any]:
    # Generating (or repair/replan) a validated execution Plan.
    question = state.get("query", "")
    history_text = format_history_lines(state.get("messages", []), limit=history_limit)
    prior_plan = state.get("plan", [])
    step_results = state.get("step_results", {})

    # Preserve completed steps and their results across replans
    kept_done_steps = [s for s in prior_plan if s.status == "done" and s.id in step_results]
    done_ids = [s.id for s in kept_done_steps]
    max_done_id = max(done_ids, default=0)
    remaining_budget = max(1, max_steps - len(kept_done_steps))

    replan_context = _format_replan_context(state)
    base_prompt = PLANNER_PROMPT.format(
        today=today_iso(),
        max_steps=remaining_budget,
        replan_context=replan_context,
        history=history_text,
        question=question,
    )

    limitations = list(state.get("limitations", []))
    new_steps: list[PlanStep] | None = None
    prompt = base_prompt

    # Attempt once, and if invalid ask the planner ONCE to repair before falling back
    for attempt in range(2):
        try:
            candidate = await llm.structured(prompt, Plan, system=PLANNER_SYSTEM)
            validate_plan(
                candidate,
                max_steps=remaining_budget,
                prior_done_ids=set(done_ids),
            )
            new_steps = [
                PlanStep(
                    id=s.id,
                    goal=s.goal,
                    tool=s.tool,
                    depends_on=list(s.depends_on),
                    status="pending",
                )
                for s in candidate.steps
            ]
            break
        except Exception as exc:
            if attempt == 0:
                prompt = (
                    f"{base_prompt}\n\n"
                    f"Your previous plan was invalid: {exc}\n"
                    "Fix the plan so step IDs are unique & ascending, depends_on only points "
                    "to earlier steps, tools are in {rag, sql, none}, and total steps <= "
                    f"{remaining_budget}."
                )
            else:
                limitations.append(
                    f"Planner returned invalid plan twice ({exc}); fell back to default plan."
                )
                fallback = _fallback_plan(
                    question,
                    start_id=max_done_id + 1,
                    done_ids=done_ids,
                )
                new_steps = fallback[:remaining_budget]

    assert new_steps is not None
    combined_plan = [*kept_done_steps, *new_steps]
    return {
        "plan": combined_plan,
        "need_replan": False,
        "limitations": limitations,
    }

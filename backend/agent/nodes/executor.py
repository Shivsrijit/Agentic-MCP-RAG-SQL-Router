# Executor node: runs the next runnable `pending` step in the plan under a timeout.
# Reuses `execute_rag_search` (Phase 6) and `generate_and_run_sql` (shared helper)
# so fast paths and planned steps behave identically.

from __future__ import annotations

import asyncio
import json
from typing import Any

from backend.agent.mcp_client import MCPClientProtocol
from backend.agent.nodes.fast_paths import build_citations_from_chunks, execute_rag_search
from backend.agent.prompts import REASONING_STEP_PROMPT, REASONING_STEP_SYSTEM
from backend.agent.sql_generation import generate_and_run_sql
from backend.agent.state import AgentState, PlanStep, StepResult
from backend.core.dates import today_iso
from backend.core.llm import LLMClient


def _format_prior_results(step_results: dict[int, StepResult]) -> str:
    if not step_results:
        return "(none)"
    blocks: list[str] = []
    for step_id in sorted(step_results):
        sr = step_results[step_id]
        detail = sr.summary
        if sr.chunks:
            excerpts = " | ".join(f"[{c.doc_name}, p.{c.page}] {c.text[:250]}" for c in sr.chunks[:4])
            detail = f"{detail}\nExcerpts: {excerpts}"
        if sr.sql_result is not None and sr.sql_result.ok:
            rows_json = json.dumps(sr.sql_result.rows[:20], default=str)
            detail = f"{detail}\nColumns: {sr.sql_result.columns}\nRows: {rows_json}"
        blocks.append(f"Step {step_id} ({sr.tool}, ok={sr.ok}): {detail}")
    return "\n\n".join(blocks)


def _find_next_runnable_step(plan: list[PlanStep]) -> PlanStep | None:
    done_ids = {s.id for s in plan if s.status == "done"}
    for step in plan:
        if step.status == "pending" and all(dep in done_ids for dep in step.depends_on):
            return step
    return None


async def executor_node(
    state: AgentState,
    *,
    llm: LLMClient,
    mcp: MCPClientProtocol,
    step_timeout_s: int = 30,
    history_limit: int = 6,
) -> dict[str, Any]:
    # Executing one runnable plan step with `asyncio.timeout` and record its StepResult.
    plan = [step.model_copy() for step in state.get("plan", [])]
    step_results = dict(state.get("step_results", {}))
    rag_context = list(state.get("rag_context", []))
    citations = list(state.get("citations", []))
    sql_result = state.get("sql_result")
    limitations = list(state.get("limitations", []))
    traces = list(state.get("tool_traces", []))
    step_count = int(state.get("step_count", 0))

    target = _find_next_runnable_step(plan)
    if target is None:
        # Mark any orphaned pending steps as skipped so the loop exits cleanly
        for s in plan:
            if s.status == "pending":
                s.status = "skipped"
        return {"plan": plan, "current_step": None}

    target.status = "running"
    step_count += 1
    prior_text = _format_prior_results(step_results)

    step_res: StepResult
    try:
        async with asyncio.timeout(step_timeout_s):
            if target.tool == "rag":
                chunks, new_cits, step_lims = await execute_rag_search(
                    target.goal,
                    llm=llm,
                    mcp=mcp,
                    prior_results=prior_text,
                )
                rag_context.extend(chunks)
                citations = build_citations_from_chunks(rag_context)
                if chunks:
                    summary = f"Retrieved {len(chunks)} document chunk(s)."
                    step_res = StepResult(
                        step_id=target.id,
                        tool="rag",
                        ok=True,
                        summary=summary,
                        chunks=chunks,
                    )
                else:
                    # Zero chunks or RAG error — `reflector_node` inspects chunks/ok to decide replan
                    err_msg = step_lims[0] if step_lims else "Zero chunks returned."
                    is_tool_err = any("failed" in lim.lower() for lim in step_lims)
                    step_res = StepResult(
                        step_id=target.id,
                        tool="rag",
                        ok=not is_tool_err,
                        summary="No matching policy chunks found.",
                        chunks=[],
                        error=err_msg if is_tool_err else None,
                    )
                    if is_tool_err:
                        limitations.extend(step_lims)

            elif target.tool == "sql":
                sr, step_lims = await generate_and_run_sql(
                    target.goal,
                    llm=llm,
                    mcp=mcp,
                    history=state.get("messages", []),
                    prior_results=prior_text,
                    history_limit=history_limit,
                )
                sql_result = sr
                if sr.ok:
                    step_res = StepResult(
                        step_id=target.id,
                        tool="sql",
                        ok=True,
                        summary=f"Query returned {sr.row_count} row(s).",
                        sql_result=sr,
                    )
                    limitations.extend(step_lims)
                else:
                    step_res = StepResult(
                        step_id=target.id,
                        tool="sql",
                        ok=False,
                        summary=f"SQL failed: {sr.message}",
                        sql_result=sr,
                        error=sr.message,
                    )
                    limitations.extend(step_lims)

            else:
                # `none` step: pure reasoning/comparison strictly over prior step results
                prompt = REASONING_STEP_PROMPT.format(
                    today=today_iso(),
                    goal=target.goal,
                    prior_results=prior_text,
                )
                analysis = (await llm.text(prompt, system=REASONING_STEP_SYSTEM)).strip()
                step_res = StepResult(
                    step_id=target.id,
                    tool="none",
                    ok=True,
                    summary=analysis,
                )
    except TimeoutError:
        msg = f"Step {target.id} ({target.tool}) timed out after {step_timeout_s}s."
        limitations.append(msg)
        step_res = StepResult(step_id=target.id, tool=target.tool, ok=False, summary=msg, error=msg)
    except Exception as exc:
        msg = f"Step {target.id} ({target.tool}) failed: {type(exc).__name__}"
        limitations.append(msg)
        step_res = StepResult(step_id=target.id, tool=target.tool, ok=False, summary=msg, error=msg)

    if hasattr(mcp, "pop_traces"):
        traces.extend(mcp.pop_traces())

    target.status = "done" if step_res.ok else "failed"
    step_results[target.id] = step_res

    return {
        "plan": plan,
        "current_step": target.id,
        "step_count": step_count,
        "step_results": step_results,
        "rag_context": rag_context,
        "citations": citations,
        "sql_result": sql_result,
        "limitations": limitations,
        "tool_traces": traces,
    }

# Shared LangGraph state and Pydantic schemas passed between agent nodes.

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field


def _merge_messages(left: list[dict[str, str]], right: list[dict[str, str]]) -> list[dict[str, str]]:
    # LangGraph reducer that appends new conversation turns without mutating prior ones
    return [*(left or []), *(right or [])]


class RouterDecision(BaseModel):
    # Handling structured output from `router_node` classifying the incoming query.

    route: Literal["direct", "rag", "sql", "complex"]
    reason: str


class PlanStep(BaseModel):
    # Handling one step in a multi-step execution plan.

    id: int = Field(ge=1)
    goal: str
    tool: Literal["rag", "sql", "none"]
    depends_on: list[int] = Field(default_factory=list)
    status: Literal["pending", "running", "done", "failed", "skipped"] = "pending"


class Plan(BaseModel):
    # Handling ordered list of execution steps produced by the planner.

    steps: list[PlanStep] = Field(min_length=1)


class ReflectDecision(BaseModel):
    # Handling structured output for the optional LLM sufficiency check in `reflector_node`.

    sufficient: bool
    reason: str


class SQLQueryOutput(BaseModel):
    # Handling structured SQL output when generating a single PostgreSQL SELECT.

    sql: str


class Chunk(BaseModel):
    # Handling retrieved document chunk returned by `rag-mcp`.

    doc_name: str
    page: int
    score: float
    text: str
    chunk_id: str = ""


class Citation(BaseModel):
    # Handling citation metadata emitted to the client and displayed alongside badges.

    doc_name: str
    page: int
    score: float
    snippet: str


class SQLResult(BaseModel):
    # Handling structured result from executing a read-only SQL query via `sql-mcp`.

    ok: bool
    executed_sql: str = ""
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    error_type: str | None = None
    message: str | None = None


class StepResult(BaseModel):
    # Handling captured outcome of a single plan step stored in `step_results[step_id]`.

    step_id: int
    tool: Literal["rag", "sql", "none"]
    ok: bool
    summary: str = ""
    chunks: list[Chunk] = Field(default_factory=list)
    sql_result: SQLResult | None = None
    error: str | None = None


class AgentState(TypedDict, total=False):
    # Handling state dictionary flowing through the compiled LangGraph workflow.

    messages: Annotated[list[dict[str, str]], _merge_messages]
    session_id: str
    query: str
    route: Literal["direct", "rag", "sql", "complex"]
    route_reason: str
    plan: list[PlanStep]
    current_step: int | None
    step_count: int
    replan_count: int
    replan_reason: str
    need_replan: bool
    step_results: dict[int, StepResult]
    rag_context: list[Chunk]
    sql_result: SQLResult | None
    tool_traces: list[dict[str, Any]]
    citations: list[Citation]
    limitations: list[str]
    limit_reached: str | None
    final_answer: str

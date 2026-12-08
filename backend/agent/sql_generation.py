# Shared SQL generation, schema caching, and single-retry execution helper.
# Used by both the fast-path `sql_node` (Phase 6) and the plan-and-execute
# `executor_node` (Phase 8) so SQL retry/formatting logic is never duplicated.

from __future__ import annotations

import re
import time
from typing import Any

from backend.agent.mcp_client import MCPClientProtocol
from backend.agent.prompts import SQL_GENERATION_PROMPT, SQL_GENERATION_SYSTEM
from backend.agent.state import SQLQueryOutput, SQLResult
from backend.core.dates import today_iso
from backend.core.llm import LLMClient

# In-process schema cache (5 minutes) so we don't hit `get_database_schema` on every turn
_SCHEMA_CACHE_TTL_S = 300.0
_schema_cache: tuple[float, str] | None = None


def clear_schema_cache() -> None:
    """Clear the cached database schema (handy in unit tests)."""
    global _schema_cache
    _schema_cache = None


def format_schema_for_prompt(schema_dict: dict[str, Any]) -> str:
    """Turn `get_database_schema` JSON into a compact, readable text block for the LLM."""
    tables = schema_dict.get("tables", [])
    if not tables:
        return "(no tables available)"
    lines: list[str] = []
    for tbl in tables:
        cols = []
        for col in tbl.get("columns", []):
            desc = f"{col['name']} {col['type']}"
            if not col.get("nullable", True):
                desc += " NOT NULL"
            if col.get("comment"):
                desc += f" /* {col['comment']} */"
            cols.append(desc)
        lines.append(f"- {tbl['name']}({', '.join(cols)})")
        for fk in tbl.get("foreign_keys", []):
            lines.append(f"  FK: {tbl['name']}.{fk['column']} -> {fk['references']}")
    return "\n".join(lines)


async def get_cached_schema_text(mcp: MCPClientProtocol) -> str:
    """Return formatted schema text, fetching via `sql-mcp` at most once every 5 minutes."""
    global _schema_cache
    now = time.monotonic()
    if _schema_cache is not None and (now - _schema_cache[0]) < _SCHEMA_CACHE_TTL_S:
        return _schema_cache[1]

    schema_dict = await mcp.get_schema()
    if schema_dict.get("ok") is False:
        return "(schema unavailable)"
    formatted = format_schema_for_prompt(schema_dict)
    _schema_cache = (now, formatted)
    return formatted


def _clean_sql(raw: str) -> str:
    # Strip markdown ```sql fences if an LLM accidentally wraps the query
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def format_history_lines(messages: list[dict[str, str]], limit: int = 6) -> str:
    """Format the last `limit` conversation turns for prompt context."""
    if not messages or limit <= 0:
        return "(none)"
    recent = messages[-limit:]
    return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in recent)


async def generate_and_run_sql(
    question: str,
    *,
    llm: LLMClient,
    mcp: MCPClientProtocol,
    history: list[dict[str, str]] | None = None,
    prior_results: str = "(none)",
    history_limit: int = 6,
) -> tuple[SQLResult, list[str]]:
    """Generate a single SELECT, run it via `sql-mcp`, and retry once if it fails."""
    schema_text = await get_cached_schema_text(mcp)
    history_text = format_history_lines(history or [], limit=history_limit)
    today = today_iso()
    limitations: list[str] = []

    error_feedback = ""
    last_result = SQLResult(ok=False, error_type="execution", message="No query attempted.")

    for attempt in range(2):
        prompt = SQL_GENERATION_PROMPT.format(
            today=today,
            schema=schema_text,
            prior_results=prior_results or "(none)",
            history=history_text,
            error_feedback=error_feedback,
            question=question,
        )
        generated = await llm.structured(prompt, SQLQueryOutput, system=SQL_GENERATION_SYSTEM)
        sql_text = _clean_sql(generated.sql)

        raw_res = await mcp.run_query(sql_text)
        last_result = SQLResult(
            ok=bool(raw_res.get("ok", False)),
            executed_sql=str(raw_res.get("executed_sql") or sql_text),
            columns=list(raw_res.get("columns") or []),
            rows=list(raw_res.get("rows") or []),
            row_count=int(raw_res.get("row_count") or 0),
            truncated=bool(raw_res.get("truncated", False)),
            error_type=raw_res.get("error_type"),
            message=raw_res.get("message"),
        )
        if last_result.ok:
            if last_result.truncated:
                limitations.append("SQL output was truncated to fit size limits.")
            return last_result, limitations

        # First failure -> feed the exact DB/validation error back for one self-correction attempt
        if attempt == 0:
            error_feedback = (
                f"\nYour previous SQL failed ({last_result.error_type}): {last_result.message}\n"
                f"Previous SQL: {sql_text}\n"
                "Fix the SQL while obeying all rules above."
            )

    limitations.append(
        f"SQL query failed after retry ({last_result.error_type}): {last_result.message}"
    )
    return last_result, limitations

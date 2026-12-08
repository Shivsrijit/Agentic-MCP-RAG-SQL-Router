# Thin async MCP client wrappers for our RAG and SQL Streamable HTTP servers.
# Every call times itself, appends an entry for `tool_traces`, and opens an
# optional Langfuse span so observability works uniformly across all nodes.

from __future__ import annotations

import json
import time
from typing import Any, Protocol

from fastmcp import Client

from backend.core.logging import get_logger
from backend.core.tracing import mcp_span

logger = get_logger("agent.mcp_client")


class MCPClientProtocol(Protocol):
    # Handling interface shared by live Streamable HTTP MCP client and offline test stubs.

    async def search_documents(self, query: str, top_k: int = 5) -> dict[str, Any]: ...

    async def get_schema(self) -> dict[str, Any]: ...

    async def run_query(self, sql: str) -> dict[str, Any]: ...


def _unwrap_mcp_result(result: Any) -> dict[str, Any]:
    if getattr(result, "structured_content", None) is not None:
        return dict(result.structured_content)
    if getattr(result, "data", None) is not None and isinstance(result.data, dict):
        return dict(result.data)
    content = getattr(result, "content", None) or []
    for item in content:
        text = getattr(item, "text", None)
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return {"ok": False, "error_type": "execution", "message": "Empty MCP tool response."}


class MCPToolClient:
    # Handling connects to rag-mcp and sql-mcp over Streamable HTTP with timing & tracing.

    def __init__(
        self,
        *,
        rag_url: str,
        sql_url: str,
        trace_ctx: Any | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.rag_url = rag_url
        self.sql_url = sql_url
        self.trace_ctx = trace_ctx
        self.timeout_s = timeout_s
        self.traces: list[dict[str, Any]] = []

    def pop_traces(self) -> list[dict[str, Any]]:
        # Draining and return tool trace entries recorded since the last pop.
        out = list(self.traces)
        self.traces.clear()
        return out

    async def _call(
        self,
        url: str,
        tool_name: str,
        args: dict[str, Any],
        args_summary: dict[str, Any],
    ) -> dict[str, Any]:
        started = time.perf_counter()
        ok = True
        try:
            with mcp_span(tool_name, args_summary=args_summary, trace_ctx=self.trace_ctx) as span:
                async with Client(url, timeout=self.timeout_s) as client:
                    raw = await client.call_tool(tool_name, args)
                    data = _unwrap_mcp_result(raw)
                # Both servers signal logical failures with `ok: false`
                if data.get("ok") is False:
                    ok = False
                span["ok"] = ok
                return data
        except Exception as exc:
            ok = False
            logger.warning(
                "mcp_call_failed",
                extra={"tool": tool_name, "error": str(exc)[:200]},
            )
            return {
                "ok": False,
                "error_type": "execution",
                "message": f"MCP call '{tool_name}' failed: {type(exc).__name__}",
            }
        finally:
            latency_ms = int((time.perf_counter() - started) * 1000)
            self.traces.append(
                {
                    "tool": tool_name,
                    "args": args_summary,
                    "latency_ms": latency_ms,
                    "ok": ok,
                }
            )

    async def search_documents(self, query: str, top_k: int = 5) -> dict[str, Any]:
        # Searching policy PDFs via `rag-mcp`.
        return await self._call(
            self.rag_url,
            "search_documents",
            {"query": query, "top_k": top_k},
            {"query": query[:120], "top_k": top_k},
        )

    async def get_schema(self) -> dict[str, Any]:
        # Fetching allowlisted PostgreSQL schema metadata via `sql-mcp`.
        return await self._call(
            self.sql_url,
            "get_database_schema",
            {},
            {},
        )

    async def run_query(self, sql: str) -> dict[str, Any]:
        # Executing a read-only SELECT query via `sql-mcp`.
        return await self._call(
            self.sql_url,
            "run_read_only_query",
            {"sql": sql},
            {"sql": sql[:200]},
        )


class StubMCPClient:
    # Handling in-memory stub MCP client for deterministic offline agent tests.

    def __init__(
        self,
        *,
        schema_response: dict[str, Any] | None = None,
        rag_responses: list[dict[str, Any]] | None = None,
        sql_responses: list[dict[str, Any]] | None = None,
    ) -> None:
        self.schema_response = schema_response or {
            "tables": [
                {
                    "name": "customers",
                    "columns": [
                        {"name": "customer_id", "type": "integer", "nullable": False},
                        {"name": "full_name", "type": "character varying", "nullable": False},
                        {"name": "tier", "type": "character varying", "nullable": True},
                    ],
                    "foreign_keys": [],
                },
                {
                    "name": "refunds",
                    "columns": [
                        {"name": "refund_id", "type": "integer", "nullable": False},
                        {"name": "order_id", "type": "integer", "nullable": True},
                        {"name": "refund_amount", "type": "numeric", "nullable": False},
                        {"name": "refund_date", "type": "date", "nullable": False},
                    ],
                    "foreign_keys": [{"column": "order_id", "references": "orders.order_id"}],
                },
            ]
        }
        self.rag_queue = list(rag_responses or [])
        self.sql_queue = list(sql_responses or [])
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.traces: list[dict[str, Any]] = []

    def pop_traces(self) -> list[dict[str, Any]]:
        # Draining recorded stub tool traces.
        out = list(self.traces)
        self.traces.clear()
        return out

    async def search_documents(self, query: str, top_k: int = 5) -> dict[str, Any]:
        # Returning next queued RAG response or a default empty hit list.
        self.calls.append(("search_documents", {"query": query, "top_k": top_k}))
        res = (
            self.rag_queue.pop(0)
            if self.rag_queue
            else {
                "results": [
                    {
                        "doc_name": "Return_and_Refund_Policy.pdf",
                        "page": 1,
                        "score": 0.91,
                        "text": "Electronics must be returned unopened within 14 days (Gold: 30 days). Refunds over $200 require manager approval.",
                        "chunk_id": "stub-chunk-1",
                    }
                ]
            }
        )
        ok = res.get("ok", True) is not False
        self.traces.append(
            {"tool": "search_documents", "args": {"query": query[:120], "top_k": top_k}, "latency_ms": 1, "ok": ok}
        )
        return res

    async def get_schema(self) -> dict[str, Any]:
        # Returning the configured stub database schema.
        self.calls.append(("get_database_schema", {}))
        self.traces.append({"tool": "get_database_schema", "args": {}, "latency_ms": 1, "ok": True})
        return self.schema_response

    async def run_query(self, sql: str) -> dict[str, Any]:
        # Returning next queued SQL response or a simple one-row stub.
        self.calls.append(("run_read_only_query", {"sql": sql}))
        res = (
            self.sql_queue.pop(0)
            if self.sql_queue
            else {
                "ok": True,
                "executed_sql": sql,
                "columns": ["count"],
                "rows": [[5]],
                "row_count": 1,
                "truncated": False,
            }
        )
        ok = bool(res.get("ok", True))
        self.traces.append(
            {"tool": "run_read_only_query", "args": {"sql": sql[:200]}, "latency_ms": 1, "ok": ok}
        )
        return res

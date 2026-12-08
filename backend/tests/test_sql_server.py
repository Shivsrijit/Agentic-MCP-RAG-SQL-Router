# Unit and integration tests for the SQL MCP server (tool calls, errors, Streamable HTTP).

from __future__ import annotations

import asyncio
import json
import os
import socket
from contextlib import asynccontextmanager
from datetime import date
from decimal import Decimal
from typing import Any

import psycopg
import pytest
import uvicorn
from fastmcp import Client

from backend.mcp_servers import sql_server
from backend.scripts.mcp_smoke import smoke_sql


class _ColumnDesc:
    """Minimal stand-in for psycopg's `Column` descriptor."""

    def __init__(self, name: str) -> None:
        self.name = name


class _FakeCursor:
    """In-memory async cursor simulating schema inspection, queries, and DB errors."""

    def __init__(self, handlers: dict[str, Any]) -> None:
        self._handlers = handlers
        self.description: list[_ColumnDesc] | None = None
        self._rows: list[tuple[Any, ...]] = []
        self.executed: list[str] = []

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, query: str, params: Any = None) -> None:
        self.executed.append(query)
        upper = query.strip().upper()
        if upper.startswith("SET "):
            self.description = None
            self._rows = []
            return
        if "FROM INFORMATION_SCHEMA.COLUMNS" in upper:
            self.description = [
                _ColumnDesc("table_name"),
                _ColumnDesc("column_name"),
                _ColumnDesc("data_type"),
                _ColumnDesc("is_nullable"),
                _ColumnDesc("column_comment"),
            ]
            self._rows = self._handlers.get("schema_cols", [])
            return
        if "FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS" in upper:
            self.description = [
                _ColumnDesc("table_name"),
                _ColumnDesc("column_name"),
                _ColumnDesc("foreign_table_name"),
                _ColumnDesc("foreign_column_name"),
            ]
            self._rows = self._handlers.get("schema_fks", [])
            return
        if "NONEXISTENT_COLUMN" in upper:
            raise psycopg.ProgrammingError('column "nonexistent_column" does not exist')
        if "error" in self._handlers:
            raise self._handlers["error"]
        self.description = [_ColumnDesc(c) for c in self._handlers.get("columns", [])]
        self._rows = self._handlers.get("rows", [])

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakeConn:
    def __init__(self, handlers: dict[str, Any]) -> None:
        self._handlers = handlers
        self.cursor_obj = _FakeCursor(handlers)

    @asynccontextmanager
    async def transaction(self) -> Any:
        yield

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj


class _FakePool:
    def __init__(self, handlers: dict[str, Any]) -> None:
        self._handlers = handlers
        self.conn = _FakeConn(handlers)

    @asynccontextmanager
    async def connection(self) -> Any:
        yield self.conn


def _unwrap(result: Any) -> dict[str, Any]:
    """Pull the JSON dict out of FastMCP's tool result wrapper."""
    if getattr(result, "structured_content", None) is not None:
        return result.structured_content
    if getattr(result, "data", None) is not None:
        return result.data
    return json.loads(result.content[0].text)


async def test_sql_mcp_tools_unit_success_and_validation() -> None:
    """Verify tool discovery, schema metadata, query serialization, and guardrail blocks."""
    handlers = {
        "schema_cols": [
            ("refunds", "refund_id", "integer", False, None),
            ("refunds", "refund_amount", "numeric", False, "Amount refunded"),
        ],
        "schema_fks": [("refunds", "order_id", "orders", "order_id")],
        "columns": ["refund_id", "refund_amount", "refund_date"],
        "rows": [(1, Decimal("299.00"), date(2026, 11, 10))],
    }
    fake_pool = _FakePool(handlers)
    sql_server.set_pool(fake_pool)
    try:
        async with Client(sql_server.mcp) as client:
            tools = await client.list_tools()
            names = {t.name for t in tools}
            assert names == {"get_database_schema", "run_read_only_query"}

            schema = _unwrap(await client.call_tool("get_database_schema", {}))
            assert schema["tables"][0]["name"] == "refunds"
            assert schema["tables"][0]["columns"][1]["comment"] == "Amount refunded"
            assert schema["tables"][0]["foreign_keys"][0]["references"] == "orders.order_id"

            res = _unwrap(
                await client.call_tool(
                    "run_read_only_query",
                    {"sql": "SELECT refund_id, refund_amount, refund_date FROM refunds"},
                )
            )
            assert res["ok"] is True
            assert res["row_count"] == 1
            assert res["rows"] == [[1, 299.0, "2026-11-10"]]
            assert "LIMIT 50" in res["executed_sql"].upper()
            assert any("SET TRANSACTION READ ONLY" in q for q in fake_pool.conn.cursor_obj.executed)

            bad_val = _unwrap(
                await client.call_tool("run_read_only_query", {"sql": "DROP TABLE orders"})
            )
            assert bad_val["ok"] is False
            assert bad_val["error_type"] == "validation"
    finally:
        sql_server.set_pool(None)


async def test_sql_mcp_execution_error_and_truncation() -> None:
    """DB errors return short `execution` errors (no tracebacks), and large payloads truncate."""
    err_pool = _FakePool({"error": psycopg.ProgrammingError('column "bad_col" does not exist')})
    res = await sql_server.execute_read_only_query(err_pool, "SELECT bad_col FROM orders")
    assert res["ok"] is False
    assert res["error_type"] == "execution"
    assert "bad_col" in res["message"]
    assert "Traceback" not in res["message"]

    many_rows = [(i, "x" * 100) for i in range(50)]
    big_pool = _FakePool({"columns": ["id", "txt"], "rows": many_rows})
    capped = await sql_server.execute_read_only_query(
        big_pool, "SELECT order_id, status FROM orders", max_output_bytes=500
    )
    assert capped["ok"] is True
    assert capped["truncated"] is True
    assert capped["row_count"] < 50


async def test_sql_mcp_streamable_http_and_smoke_script(monkeypatch: pytest.MonkeyPatch) -> None:
    """Boot the real FastMCP ASGI app on localhost and run `smoke_sql` over HTTP."""
    # Bypass any sandbox HTTP_PROXY for local loopback requests.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    handlers = {
        "schema_cols": [("refunds", "refund_id", "integer", False, None)],
        "schema_fks": [],
        "columns": ["cnt"],
        "rows": [(40,)],
    }
    sql_server.set_pool(_FakePool(handlers))
    app = sql_server.mcp.http_app(path="/mcp", transport="streamable-http")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    async with sql_server.mcp._lifespan_manager():
        task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.05)
            await smoke_sql(f"http://127.0.0.1:{port}/mcp")
        finally:
            server.should_exit = True
            await task
            sql_server.set_pool(None)


@pytest.mark.integration
async def test_sql_mcp_live_postgres_integration() -> None:
    """Integration test against live Docker PostgreSQL (requires DATABASE_URL_READONLY)."""
    dsn = os.getenv(
        "DATABASE_URL_READONLY",
        "postgresql://readonly_agent:change_me@localhost:5432/shop",
    )
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(conninfo=dsn, min_size=1, max_size=2, open=False)
    await pool.open()
    sql_server.set_pool(pool)
    try:
        async with Client(sql_server.mcp) as client:
            schema = _unwrap(await client.call_tool("get_database_schema", {}))
            table_names = {t["name"] for t in schema["tables"]}
            assert {"customers", "products", "orders", "refunds", "support_tickets"} <= table_names

            res = _unwrap(
                await client.call_tool(
                    "run_read_only_query", {"sql": "SELECT count(*) AS cnt FROM refunds"}
                )
            )
            assert res["ok"] is True
            assert res["rows"][0][0] >= 1

            drop_res = _unwrap(
                await client.call_tool("run_read_only_query", {"sql": "DROP TABLE orders"})
            )
            assert drop_res["ok"] is False
            assert drop_res["error_type"] == "validation"

            bad_sel = _unwrap(
                await client.call_tool(
                    "run_read_only_query", {"sql": "SELECT missing_col FROM orders"}
                )
            )
            assert bad_sel["ok"] is False
            assert bad_sel["error_type"] == "execution"
    finally:
        sql_server.set_pool(None)
        await pool.close()

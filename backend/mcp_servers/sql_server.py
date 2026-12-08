"""Read-only PostgreSQL MCP server exposed over streamable HTTP (port 8002, `/mcp`).

This process sits between the LangGraph agent and PostgreSQL. It exposes two
MCP tools—`get_database_schema` and `run_read_only_query`—and pairs AST
validation (`sql_guardrails.py`) with a read-only Postgres role and transaction.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import psycopg
from dotenv import load_dotenv
from fastmcp import FastMCP
from psycopg_pool import AsyncConnectionPool

from backend.core.logging import get_logger, setup_logging
from backend.mcp_servers.sql_guardrails import (
    ALLOWED_TABLES,
    SQLValidationError,
    validate_and_rewrite,
)

logger = get_logger("mcp.sql_server")

DEFAULT_STATEMENT_TIMEOUT_MS = 5000
DEFAULT_MAX_OUTPUT_BYTES = 65536


def _serialize_value(value: Any) -> Any:
    """Convert Postgres/Python types (Decimal, date, datetime) into JSON-safe values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _short_db_error(exc: Exception) -> str:
    """Extract a clean one-line error message without leaking stack traces."""
    msg = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return msg[:300]


def _cap_rows_by_bytes(
    columns: list[str],
    rows: list[list[Any]],
    max_bytes: int,
) -> tuple[list[list[Any]], bool]:
    """Drop trailing rows if the serialized JSON payload would exceed `max_bytes`."""
    kept: list[list[Any]] = []
    used = len(json.dumps({"columns": columns, "rows": []}).encode())
    for row in rows:
        encoded_row = json.dumps(row).encode()
        if used + len(encoded_row) + 2 > max_bytes:
            return kept, True
        kept.append(row)
        used += len(encoded_row) + 2
    return kept, False


async def fetch_database_schema(pool: Any) -> dict[str, Any]:
    """Read columns, types, comments, and foreign keys for allowlisted tables only."""
    allowed = sorted(ALLOWED_TABLES)
    columns_sql = """
        SELECT
            c.table_name,
            c.column_name,
            c.data_type,
            (c.is_nullable = 'YES') AS is_nullable,
            pg_catalog.col_description(cls.oid, c.ordinal_position) AS column_comment
        FROM information_schema.columns c
        JOIN pg_catalog.pg_class cls
          ON cls.relname = c.table_name
        JOIN pg_catalog.pg_namespace ns
          ON ns.oid = cls.relnamespace AND ns.nspname = c.table_schema
        WHERE c.table_schema = 'public'
          AND c.table_name = ANY(%s)
        ORDER BY c.table_name, c.ordinal_position;
    """
    fk_sql = """
        SELECT
            tc.table_name,
            kcu.column_name,
            ccu.table_name AS foreign_table_name,
            ccu.column_name AS foreign_column_name
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        JOIN information_schema.constraint_column_usage ccu
          ON ccu.constraint_name = tc.constraint_name
         AND ccu.table_schema = tc.table_schema
        WHERE tc.constraint_type = 'FOREIGN KEY'
          AND tc.table_schema = 'public'
          AND tc.table_name = ANY(%s)
        ORDER BY tc.table_name, kcu.ordinal_position;
    """
    try:
        async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute("SET TRANSACTION READ ONLY")
            await cur.execute(columns_sql, (allowed,))
            col_rows = await cur.fetchall()
            await cur.execute(fk_sql, (allowed,))
            fk_rows = await cur.fetchall()
    except (psycopg.Error, OSError, TimeoutError) as exc:
        logger.warning("schema_fetch_failed", extra={"error": _short_db_error(exc)})
        return {"ok": False, "error_type": "execution", "message": _short_db_error(exc)}

    tables_map: dict[str, dict[str, Any]] = {}
    for table_name, col_name, data_type, is_nullable, col_comment in col_rows:
        entry = tables_map.setdefault(
            table_name,
            {"name": table_name, "columns": [], "foreign_keys": []},
        )
        col_info: dict[str, Any] = {
            "name": col_name,
            "type": data_type,
            "nullable": bool(is_nullable),
        }
        if col_comment:
            col_info["comment"] = str(col_comment)
        entry["columns"].append(col_info)

    for table_name, col_name, foreign_table, foreign_col in fk_rows:
        if table_name in tables_map and foreign_table in ALLOWED_TABLES:
            tables_map[table_name]["foreign_keys"].append(
                {"column": col_name, "references": f"{foreign_table}.{foreign_col}"}
            )

    return {"tables": list(tables_map.values())}


async def execute_read_only_query(
    pool: Any,
    sql: str,
    *,
    statement_timeout_ms: int = DEFAULT_STATEMENT_TIMEOUT_MS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> dict[str, Any]:
    """Validate SQL through AST guardrails, then execute inside a read-only transaction."""
    # Step 1: Reject unsafe/non-SELECT SQL before ever touching the database.
    try:
        safe_sql = validate_and_rewrite(sql)
    except SQLValidationError as exc:
        return {"ok": False, "error_type": "validation", "message": str(exc)}

    # Step 2: Run inside an explicit read-only transaction with a hard timeout.
    try:
        async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute("SET TRANSACTION READ ONLY")
            await cur.execute(f"SET LOCAL statement_timeout = {int(statement_timeout_ms)}")
            await cur.execute(safe_sql)
            columns = [desc.name for desc in (cur.description or [])]
            raw_rows = await cur.fetchall() if cur.description else []
    except (psycopg.Error, OSError, TimeoutError) as exc:
        logger.warning("sql_execution_failed", extra={"error": _short_db_error(exc)})
        return {"ok": False, "error_type": "execution", "message": _short_db_error(exc)}

    # Step 3: Serialize values and cap response size so huge result sets don't blow context.
    serialized_rows = [[_serialize_value(cell) for cell in row] for row in raw_rows]
    capped_rows, truncated = _cap_rows_by_bytes(columns, serialized_rows, max_output_bytes)

    return {
        "ok": True,
        "executed_sql": safe_sql,
        "columns": columns,
        "rows": capped_rows,
        "row_count": len(capped_rows),
        "truncated": truncated,
    }


_pool: AsyncConnectionPool | None = None


def set_pool(pool: Any) -> None:
    """Inject a custom/mock connection pool (used by unit tests)."""
    global _pool
    _pool = pool


def get_pool() -> Any:
    """Return the active pool or raise if the server lifespan hasn't started."""
    if _pool is None:
        raise RuntimeError("SQL connection pool is not initialized.")
    return _pool


@asynccontextmanager
async def _lifespan(_server: FastMCP) -> AsyncIterator[None]:
    """Open the PostgreSQL pool on server startup and close it on shutdown."""
    global _pool
    # If a test already injected a fake pool, leave it untouched.
    if _pool is not None:
        yield
        return

    load_dotenv()
    dsn = os.getenv(
        "DATABASE_URL_READONLY",
        "postgresql://readonly_agent:change_me@localhost:5432/shop",
    )
    pool = AsyncConnectionPool(conninfo=dsn, min_size=1, max_size=5, open=False)
    await pool.open()
    _pool = pool
    try:
        yield
    finally:
        await pool.close()
        _pool = None


mcp = FastMCP(
    name="sql-mcp",
    instructions=(
        "Read-only PostgreSQL query server for E-Commerce Operations. "
        "Call get_database_schema first to inspect allowlisted tables and columns, "
        "then call run_read_only_query with a single SELECT statement."
    ),
    lifespan=_lifespan,
)


@mcp.tool()
async def get_database_schema() -> dict[str, Any]:
    """Return schema metadata (columns, types, nullability, foreign keys) for allowlisted tables."""
    try:
        pool = get_pool()
    except RuntimeError as exc:
        return {"ok": False, "error_type": "execution", "message": str(exc)}
    return await fetch_database_schema(pool)


@mcp.tool()
async def run_read_only_query(sql: str) -> dict[str, Any]:
    """Validate and execute a single read-only PostgreSQL SELECT query against allowlisted tables."""
    try:
        pool = get_pool()
    except RuntimeError as exc:
        return {"ok": False, "error_type": "execution", "message": str(exc)}
    timeout_ms = int(os.getenv("SQL_STATEMENT_TIMEOUT_MS", str(DEFAULT_STATEMENT_TIMEOUT_MS)))
    max_bytes = int(os.getenv("SQL_MAX_OUTPUT_BYTES", str(DEFAULT_MAX_OUTPUT_BYTES)))
    return await execute_read_only_query(
        pool,
        sql,
        statement_timeout_ms=timeout_ms,
        max_output_bytes=max_bytes,
    )


def main() -> None:
    """Start the SQL MCP server over streamable HTTP."""
    load_dotenv()
    setup_logging(os.getenv("LOG_LEVEL", "INFO"))
    host = os.getenv("SQL_MCP_HOST", "0.0.0.0")
    port = int(os.getenv("SQL_MCP_PORT", "8002"))
    mcp.run(transport="streamable-http", host=host, port=port, path="/mcp")


if __name__ == "__main__":
    main()

# TDD test suite for SQL AST guardrails (every unsafe pattern and safe query shape).

from __future__ import annotations

import pytest

from backend.mcp_servers.sql_guardrails import SQLValidationError, validate_and_rewrite

# Every dangerous, obfuscated, schema-qualified, or non-SELECT SQL pattern must be rejected.
REJECTED_QUERIES = [
    "DROP TABLE orders",
    "DELETE FROM refunds",
    "UPDATE orders SET status='x'",
    "INSERT INTO customers (full_name, tier, region) VALUES ('Eve', 'Gold', 'US')",
    "TRUNCATE orders",
    "ALTER TABLE orders ADD x int",
    "CREATE TABLE t(a int)",
    "SELECT 1; DROP TABLE orders",
    "SELECT * FROM orders; SELECT * FROM refunds",
    "WITH x AS (DELETE FROM refunds RETURNING *) SELECT * FROM x",
    "WITH x AS (UPDATE orders SET status='x' RETURNING *) SELECT * FROM x",
    "SELECT * INTO newt FROM orders",
    "SELECT * FROM pg_catalog.pg_tables",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM pg_shadow",
    "SELECT * FROM unknown_table",
    "SELECT * FROM public.orders",
    "SELECT pg_sleep(10)",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT pg_read_binary_file('/etc/passwd')",
    "SELECT pg_ls_dir('.')",
    "SELECT pg_stat_file('/etc/passwd')",
    "SELECT lo_import('/etc/passwd')",
    "SELECT lo_export(1, '/tmp/x')",
    "SELECT set_config('x','y',false)",
    "SELECT dblink('host=localhost', 'SELECT 1')",
    "SELECT dblink_exec('host=localhost', 'DROP TABLE orders')",
    "SELECT current_setting('is_superuser')",
    "SELECT pg_terminate_backend(1)",
    "SELECT pg_cancel_backend(1)",
    "SELECT pg_custom_func(1)",
    "SELECT lo_custom_func(1)",
    "SELECT * FROM orders FOR UPDATE",
    "SELECT * FROM orders FOR SHARE",
    "COPY orders TO '/tmp/x'",
    "",
    "   \n\t  ",
    "SEL/**/ECT * FROM orders",
    "/* */ DROP TABLE orders",
    "SELECT * FROM orders WHERE order_id = 1; --",
    "SELECT * FROM orders UNION SELECT * FROM unknown_table",
]


@pytest.mark.parametrize("sql", REJECTED_QUERIES)
def test_rejects_unsafe_or_disallowed_sql(sql: str) -> None:
    """All unsafe, DML, stacked, schema-qualified, or blocklisted queries must raise."""
    with pytest.raises(SQLValidationError):
        validate_and_rewrite(sql)


def test_rejects_query_exceeding_max_len() -> None:
    """Queries longer than `max_len` are rejected before parsing."""
    long_sql = "SELECT order_id FROM orders WHERE " + "1 = 1 AND " * 500 + "1 = 1"
    assert len(long_sql) > 4000
    with pytest.raises(SQLValidationError):
        validate_and_rewrite(long_sql, max_len=4000)


def test_accepts_simple_select_and_injects_default_limit() -> None:
    """Queries without a LIMIT receive `LIMIT 50` automatically."""
    out = validate_and_rewrite("SELECT order_id, total_amount FROM orders")
    assert "LIMIT 50" in out.upper()
    assert "orders" in out


def test_accepts_join_across_allowed_tables() -> None:
    """Joins across allowlisted tables are allowed."""
    sql = (
        "SELECT c.full_name, o.total_amount "
        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id"
    )
    out = validate_and_rewrite(sql)
    assert "JOIN" in out.upper()
    assert "LIMIT 50" in out.upper()


def test_accepts_aggregation_with_group_by() -> None:
    """Aggregations with GROUP BY pass validation."""
    sql = "SELECT category, COUNT(*) AS cnt FROM products GROUP BY category"
    out = validate_and_rewrite(sql)
    assert "GROUP BY" in out.upper()
    assert "LIMIT 50" in out.upper()


def test_accepts_select_only_cte() -> None:
    """Read-only CTEs are accepted and their aliases don't trip the table allowlist."""
    sql = "WITH recent AS (SELECT order_id, customer_id FROM orders) SELECT * FROM recent"
    out = validate_and_rewrite(sql)
    assert "WITH RECENT AS" in out.upper()
    assert "LIMIT 50" in out.upper()


def test_accepts_subquery() -> None:
    """Subqueries over allowlisted tables are allowed."""
    sql = (
        "SELECT full_name FROM customers "
        "WHERE customer_id IN (SELECT customer_id FROM orders)"
    )
    out = validate_and_rewrite(sql)
    assert "LIMIT 50" in out.upper()


def test_accepts_date_filters() -> None:
    """Standard Postgres date functions (`date_trunc`, `INTERVAL`) are allowed."""
    sql = (
        "SELECT refund_id, refund_amount FROM refunds "
        "WHERE refund_date >= date_trunc('month', CURRENT_DATE - INTERVAL '1 month')"
    )
    out = validate_and_rewrite(sql)
    assert "DATE_TRUNC" in out.upper()
    assert "LIMIT 50" in out.upper()


def test_keeps_existing_limit_within_max() -> None:
    """A query with `LIMIT 10` keeps its smaller limit."""
    out = validate_and_rewrite("SELECT order_id FROM orders LIMIT 10")
    assert "LIMIT 10" in out.upper()
    assert "LIMIT 50" not in out.upper()


def test_clamps_excessive_limit_to_max_limit() -> None:
    """A huge `LIMIT 100000` is clamped down to `max_limit` (200)."""
    out = validate_and_rewrite("SELECT order_id FROM orders LIMIT 100000", max_limit=200)
    assert "LIMIT 200" in out.upper()
    assert "100000" not in out


def test_accepts_union_of_valid_selects() -> None:
    """UNION of two valid SELECTs is allowed and bounded by LIMIT."""
    sql = "SELECT customer_id FROM customers UNION SELECT customer_id FROM orders"
    out = validate_and_rewrite(sql)
    assert "UNION" in out.upper()
    assert "LIMIT 50" in out.upper()


def test_accepts_semicolon_inside_string_literal() -> None:
    """Semicolons inside quoted literals should not be mistaken for stacked queries."""
    sql = "SELECT refund_id FROM refunds WHERE reason LIKE '%;%'"
    out = validate_and_rewrite(sql)
    assert "LIMIT 50" in out.upper()

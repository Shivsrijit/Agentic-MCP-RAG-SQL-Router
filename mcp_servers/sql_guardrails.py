"""AST-based SQL guardrails for read-only PostgreSQL execution."""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.dialects.postgres import Postgres
from sqlglot.errors import ParseError, TokenError
from sqlglot.tokens import TokenType

ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "customers",
        "products",
        "orders",
        "refunds",
        "support_tickets",
    }
)

BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "pg_sleep",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "lo_import",
        "lo_export",
        "set_config",
        "dblink",
        "dblink_exec",
        "current_setting",
        "pg_terminate_backend",
        "pg_cancel_backend",
    }
)

_DISALLOWED_NODE_NAMES: tuple[str, ...] = (
    "Insert",
    "Update",
    "Delete",
    "Merge",
    "Create",
    "Drop",
    "Alter",
    "Command",
    "Copy",
    "TruncateTable",
    "Into",
    "Lock",
    "LockingStatement",
    "Grant",
    "Revoke",
    "Transaction",
    "Commit",
    "Rollback",
    "Execute",
    "Explain",
    "Analyze",
    "Set",
)

_DISALLOWED_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    cls for name in _DISALLOWED_NODE_NAMES if (cls := getattr(exp, name, None)) is not None
)


class SQLValidationError(ValueError):
    """Raised when a SQL query violates read-only AST guardrails."""


def _check_single_statement_tokens(sql: str) -> None:
    """Reject stacked statements or trailing tokens/comments after a semicolon."""
    try:
        tokens = Postgres().tokenize(sql)
    except TokenError as exc:
        raise SQLValidationError(f"Invalid SQL syntax: {exc}") from exc

    semicolon_indices = [i for i, tok in enumerate(tokens) if tok.token_type == TokenType.SEMICOLON]
    if len(semicolon_indices) > 1:
        raise SQLValidationError("Multiple SQL statements are not allowed.")
    if semicolon_indices:
        idx = semicolon_indices[0]
        if idx < len(tokens) - 1 or sql[tokens[idx].end + 1 :].strip():
            raise SQLValidationError("Trailing SQL or comments after semicolon are not allowed.")


def _validate_root_query(node: exp.Expression) -> None:
    """Ensure the root AST node is Select or a Union of Select/Union branches."""
    if isinstance(node, exp.Select):
        return
    if isinstance(node, exp.Union):
        _validate_root_query(node.left)
        _validate_root_query(node.right)
        return
    raise SQLValidationError(f"Only SELECT statements are allowed (got {type(node).__name__}).")


def _collect_cte_names(tree: exp.Expression) -> set[str]:
    """Return lowercase CTE alias names defined in the query."""
    cte_names: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        alias = cte.alias_or_name
        if alias:
            cte_names.add(alias.lower())
    return cte_names


def _validate_nodes(tree: exp.Expression, cte_names: set[str]) -> None:
    """Walk every AST node and enforce DML, table, function, and lock restrictions."""
    for node in tree.walk():
        if isinstance(node, _DISALLOWED_NODE_TYPES):
            raise SQLValidationError(
                f"Disallowed SQL operation or clause: {type(node).__name__}."
            )

        if isinstance(node, exp.Table):
            if node.db or node.catalog:
                raise SQLValidationError(
                    f"Schema-qualified tables are not allowed: {node.sql(dialect='postgres')}."
                )
            table_name = node.name.lower()
            if not table_name:
                raise SQLValidationError("Empty table reference is not allowed.")
            if table_name not in ALLOWED_TABLES and table_name not in cte_names:
                raise SQLValidationError(f"Table '{node.name}' is not in the allowlist.")

        if isinstance(node, exp.Anonymous):
            func_name = (node.name or str(node.this or "")).lower()
            _validate_function_name(func_name)
        elif isinstance(node, exp.Func):
            sql_name = (node.sql_name() or "").lower()
            _validate_function_name(sql_name)


def _validate_function_name(func_name: str) -> None:
    """Reject dangerous PostgreSQL system/file/network functions."""
    if not func_name:
        return
    if (
        func_name in BLOCKED_FUNCTIONS
        or func_name.startswith("pg_")
        or func_name.startswith("lo_")
        or func_name.startswith("dblink")
    ):
        raise SQLValidationError(f"Function '{func_name}' is blocked.")


def _enforce_limit(tree: exp.Select | exp.Union, default_limit: int, max_limit: int) -> exp.Select | exp.Union:
    """Inject default_limit if missing, or clamp existing limit to max_limit."""
    limit_node = tree.args.get("limit")
    if limit_node is None:
        return tree.limit(default_limit)

    expr = limit_node.expression
    if isinstance(expr, exp.Literal) and not expr.is_string:
        try:
            limit_val = int(expr.this)
        except (TypeError, ValueError) as exc:
            raise SQLValidationError("LIMIT must be an integer literal.") from exc
        if limit_val <= 0:
            raise SQLValidationError("LIMIT must be positive.")
        if limit_val > max_limit:
            limit_node.set("expression", exp.Literal.number(max_limit))
        return tree

    # Non-integer LIMIT (e.g., LIMIT ALL or expression): clamp to max_limit
    limit_node.set("expression", exp.Literal.number(max_limit))
    return tree


def validate_and_rewrite(
    sql: str,
    *,
    max_len: int = 4000,
    default_limit: int = 50,
    max_limit: int = 200,
) -> str:
    """Return a safe, rewritten SELECT string or raise SQLValidationError."""
    if not isinstance(sql, str) or not sql.strip():
        raise SQLValidationError("SQL query must not be empty.")
    if len(sql) > max_len:
        raise SQLValidationError(f"SQL query exceeds max length of {max_len} characters.")

    stripped = sql.strip()
    _check_single_statement_tokens(stripped)

    try:
        statements = sqlglot.parse(stripped, read="postgres")
    except (ParseError, TokenError) as exc:
        raise SQLValidationError(f"Invalid SQL syntax: {exc}") from exc

    if len(statements) != 1 or statements[0] is None:
        raise SQLValidationError("Exactly one SQL statement is required.")

    tree = statements[0]
    _validate_root_query(tree)
    assert isinstance(tree, (exp.Select, exp.Union))

    cte_names = _collect_cte_names(tree)
    _validate_nodes(tree, cte_names)
    rewritten = _enforce_limit(tree, default_limit=default_limit, max_limit=max_limit)
    return rewritten.sql(dialect="postgres")

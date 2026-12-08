"""AST-based SQL guardrails for safe, read-only PostgreSQL execution.

Why not use simple regex/keyword checks?
Regexes are easy to bypass (e.g., DML hidden inside a `WITH ...` CTE or
comment obfuscation like `SEL/**/ECT`). Instead, we tokenize and parse the
query into a PostgreSQL AST with `sqlglot`, walk *every single node* in the tree,
and only rewrite/return queries that pass all structural rules.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.dialects.postgres import Postgres
from sqlglot.errors import ParseError, TokenError
from sqlglot.tokens import TokenType

# Only business tables are readable; system catalogs and unknown tables are blocked.
ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "customers",
        "products",
        "orders",
        "refunds",
        "support_tickets",
    }
)

# Dangerous built-ins (timing side-channels, local file access, config mutation, outbound DB links).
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

# AST node types that are never allowed anywhere in a read-only query (even nested in CTEs).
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
    """Raised whenever a SQL query breaks any read-only guardrail rule."""


def _check_single_statement_tokens(sql: str) -> None:
    """Reject stacked queries (multiple `;`) or trailing comments/SQL after `;`."""
    try:
        tokens = Postgres().tokenize(sql)
    except TokenError as exc:
        raise SQLValidationError(f"Invalid SQL syntax: {exc}") from exc

    semicolon_indices = [i for i, tok in enumerate(tokens) if tok.token_type == TokenType.SEMICOLON]
    if len(semicolon_indices) > 1:
        raise SQLValidationError("Multiple SQL statements are not allowed.")
    if semicolon_indices:
        idx = semicolon_indices[0]
        # Using `tokens[idx].end` avoids false positives on semicolons inside quoted strings,
        # while still catching trailing payloads like `SELECT ...; --`.
        if idx < len(tokens) - 1 or sql[tokens[idx].end + 1 :].strip():
            raise SQLValidationError("Trailing SQL or comments after semicolon are not allowed.")


def _validate_root_query(node: exp.Expression) -> None:
    """Allow only `SELECT`, or `UNION` whose branches are `SELECT`/`UNION`."""
    if isinstance(node, exp.Select):
        return
    if isinstance(node, exp.Union):
        _validate_root_query(node.left)
        _validate_root_query(node.right)
        return
    raise SQLValidationError(f"Only SELECT statements are allowed (got {type(node).__name__}).")


def _collect_cte_names(tree: exp.Expression) -> set[str]:
    """Collect CTE aliases (e.g., `WITH recent AS (...)`) so they aren't flagged as unknown tables."""
    cte_names: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        alias = cte.alias_or_name
        if alias:
            cte_names.add(alias.lower())
    return cte_names


def _validate_nodes(tree: exp.Expression, cte_names: set[str]) -> None:
    """Walk the entire AST and enforce DML, table allowlist, and function blocklist rules."""
    for node in tree.walk():
        if isinstance(node, _DISALLOWED_NODE_TYPES):
            raise SQLValidationError(
                f"Disallowed SQL operation or clause: {type(node).__name__}."
            )

        if isinstance(node, exp.Table):
            # Reject schema-qualified names like `pg_catalog.pg_tables` or `public.orders`.
            if node.db or node.catalog:
                raise SQLValidationError(
                    f"Schema-qualified tables are not allowed: {node.sql(dialect='postgres')}."
                )
            table_name = node.name.lower()
            if not table_name:
                raise SQLValidationError("Empty table reference is not allowed.")
            if table_name not in ALLOWED_TABLES and table_name not in cte_names:
                raise SQLValidationError(f"Table '{node.name}' is not in the allowlist.")

        # Check both known sqlglot functions (`exp.Func`) and unparsed Postgres functions (`exp.Anonymous`).
        if isinstance(node, exp.Anonymous):
            func_name = (node.name or str(node.this or "")).lower()
            _validate_function_name(func_name)
        elif isinstance(node, exp.Func):
            sql_name = (node.sql_name() or "").lower()
            _validate_function_name(sql_name)


def _validate_function_name(func_name: str) -> None:
    """Block dangerous built-ins and anything prefixed with `pg_`, `lo_`, or `dblink`."""
    if not func_name:
        return
    if (
        func_name in BLOCKED_FUNCTIONS
        or func_name.startswith("pg_")
        or func_name.startswith("lo_")
        or func_name.startswith("dblink")
    ):
        raise SQLValidationError(f"Function '{func_name}' is blocked.")


def _enforce_limit(
    tree: exp.Select | exp.Union,
    default_limit: int,
    max_limit: int,
) -> exp.Select | exp.Union:
    """Ensure every query has a bounded `LIMIT` (inject default or clamp high limits)."""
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

    # Clamp non-integer limits (such as `LIMIT ALL`) down to `max_limit`.
    limit_node.set("expression", exp.Literal.number(max_limit))
    return tree


def validate_and_rewrite(
    sql: str,
    *,
    max_len: int = 4000,
    default_limit: int = 50,
    max_limit: int = 200,
) -> str:
    """Validate a PostgreSQL query and return a safe, limit-bounded SELECT string.

    Raises:
        SQLValidationError: If the query is empty, too long, non-SELECT, uses
            disallowed tables/functions/locks, or attempts statement stacking.
    """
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

# End-to-end smoke client for testing our MCP servers over Streamable HTTP.
# Run via: `python -m backend.scripts.mcp_smoke`

from __future__ import annotations

import argparse
import asyncio
import json
import os
from typing import Any

from dotenv import load_dotenv
from fastmcp import Client


def _extract_payload(result: Any) -> Any:
    """Normalize FastMCP `CallToolResult` payloads into a plain Python dict/value."""
    if getattr(result, "structured_content", None) is not None:
        return result.structured_content
    if getattr(result, "data", None) is not None:
        return result.data
    content = getattr(result, "content", None) or []
    for item in content:
        text = getattr(item, "text", None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text
    return None


async def smoke_sql(sql_url: str) -> None:
    """Exercise `sql-mcp`: list tools, read schema, run valid/blocked/invalid SQL."""
    print(f"Connecting to sql-mcp at {sql_url} ...")
    async with Client(sql_url) as client:
        tools = await client.list_tools()
        tool_names = [t.name for t in tools]
        print("sql-mcp tools:", tool_names)
        assert "get_database_schema" in tool_names
        assert "run_read_only_query" in tool_names

        schema = _extract_payload(await client.call_tool("get_database_schema", {}))
        print("schema tables:", [t["name"] for t in schema.get("tables", [])])

        ok_res = _extract_payload(
            await client.call_tool(
                "run_read_only_query", {"sql": "SELECT count(*) AS cnt FROM refunds"}
            )
        )
        print("valid query result:", ok_res)

        # Destructive SQL should be blocked at the AST validation layer.
        drop_res = _extract_payload(
            await client.call_tool("run_read_only_query", {"sql": "DROP TABLE orders"})
        )
        print("DROP TABLE result:", drop_res)
        assert drop_res["ok"] is False and drop_res["error_type"] == "validation"

        # Syntactically valid SELECT referencing a bad column should return an execution error.
        bad_res = _extract_payload(
            await client.call_tool(
                "run_read_only_query", {"sql": "SELECT nonexistent_column FROM orders"}
            )
        )
        print("bad SELECT result:", bad_res)
        assert bad_res["ok"] is False and bad_res["error_type"] == "execution"


async def smoke_rag(rag_url: str) -> None:
    """Exercise `rag-mcp`: list tools, list indexed PDFs, and check hybrid search."""
    print(f"Connecting to rag-mcp at {rag_url} ...")
    async with Client(rag_url) as client:
        tools = await client.list_tools()
        tool_names = [t.name for t in tools]
        print("rag-mcp tools:", tool_names)
        assert "search_documents" in tool_names
        assert "list_indexed_documents" in tool_names

        docs = _extract_payload(await client.call_tool("list_indexed_documents", {}))
        print("indexed documents:", docs)
        assert len(docs.get("documents", [])) >= 1

        hits = _extract_payload(
            await client.call_tool(
                "search_documents", {"query": "refund over $200 approval", "top_k": 3}
            )
        )
        print("search results:", hits)
        results = hits.get("results", [])
        assert len(results) >= 1
        assert any(r["doc_name"] == "Return_and_Refund_Policy.pdf" for r in results)


async def _run(args: argparse.Namespace) -> None:
    if args.only in ("sql", "all"):
        await smoke_sql(args.sql_url)
    if args.only in ("rag", "all"):
        await smoke_rag(args.rag_url)


def main() -> None:
    """CLI entrypoint for MCP smoke verification."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Smoke-test MCP servers over streamable HTTP.")
    parser.add_argument(
        "--only",
        choices=["sql", "rag", "all"],
        default="all",
        help="Which server(s) to verify (default: all).",
    )
    parser.add_argument(
        "--sql-url",
        default=os.getenv("SQL_MCP_URL", "http://127.0.0.1:8002/mcp"),
        help="Streamable HTTP URL for sql-mcp.",
    )
    parser.add_argument(
        "--rag-url",
        default=os.getenv("RAG_MCP_URL", "http://127.0.0.1:8001/mcp"),
        help="Streamable HTTP URL for rag-mcp.",
    )
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()

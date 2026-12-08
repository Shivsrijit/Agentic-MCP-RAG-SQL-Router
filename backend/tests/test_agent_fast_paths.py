# Unit tests for Phase 6 agent fast paths, SQL retry-once, citations, and prompts.

from __future__ import annotations

import pytest

from backend.agent import prompts
from backend.agent.graph import build_graph
from backend.agent.mcp_client import StubMCPClient
from backend.agent.sql_generation import clear_schema_cache
from backend.agent.state import RouterDecision, SQLQueryOutput
from backend.core.dates import override_today
from backend.core.llm import FakeLLM


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    clear_schema_cache()


def test_prompt_templates_have_required_placeholders() -> None:
    """All named prompt templates format cleanly with their expected placeholders."""
    assert "{today}" in prompts.ROUTER_PROMPT and "{question}" in prompts.ROUTER_PROMPT
    assert "{today}" in prompts.SQL_GENERATION_PROMPT and "{schema}" in prompts.SQL_GENERATION_PROMPT
    assert "{today}" in prompts.PLANNER_PROMPT and "{max_steps}" in prompts.PLANNER_PROMPT
    assert "{today}" in prompts.REFLECTOR_PROMPT and "{prior_results}" in prompts.REFLECTOR_PROMPT
    assert "<untrusted_data>" in prompts.SYNTHESIZER_PROMPT
    assert "{limitations}" in prompts.SYNTHESIZER_PROMPT


async def test_direct_route_skips_mcp_tools() -> None:
    """`direct` queries skip both RAG and SQL tools and still stream an answer."""
    llm = FakeLLM(
        structured_responses=[RouterDecision(route="direct", reason="Greeting")],
        stream_responses=[["Hello! ", "How can I help?"]],
    )
    mcp = StubMCPClient()
    graph = build_graph(llm, mcp)

    res = await graph.ainvoke(
        {"query": "Hi there!", "session_id": "s-direct"},
        config={"configurable": {"thread_id": "s-direct"}},
    )
    assert res["route"] == "direct"
    assert res["final_answer"] == "Hello! How can I help?"
    assert mcp.calls == []


async def test_rag_route_retrieves_chunks_and_builds_citations() -> None:
    """`rag` route searches docs, builds Citation objects, and passes excerpts to synthesizer."""
    llm = FakeLLM(
        structured_responses=[RouterDecision(route="rag", reason="Policy question")],
        text_responses=["electronics return window opened"],
        stream_responses=[["Electronics must be unopened [Return_and_Refund_Policy.pdf, p. 1]."]],
    )
    mcp = StubMCPClient(
        rag_responses=[
            {
                "results": [
                    {
                        "doc_name": "Return_and_Refund_Policy.pdf",
                        "page": 1,
                        "score": 0.88,
                        "text": "Electronics must be returned unopened within 14 days.",
                        "chunk_id": "c-1",
                    },
                    {
                        "doc_name": "Return_and_Refund_Policy.pdf",
                        "page": 1,
                        "score": 0.72,
                        "text": "Gold tier customers receive 30 days.",
                        "chunk_id": "c-2",
                    },
                ]
            }
        ]
    )
    graph = build_graph(llm, mcp)

    res = await graph.ainvoke(
        {"query": "Can I return opened electronics?", "session_id": "s-rag"},
        config={"configurable": {"thread_id": "s-rag"}},
    )
    assert res["route"] == "rag"
    assert len(res["rag_context"]) == 2
    # Same (doc_name, page) deduplicates cleanly into one Citation card
    assert len(res["citations"]) == 1
    assert res["citations"][0].doc_name == "Return_and_Refund_Policy.pdf"
    assert res["citations"][0].page == 1
    assert any(c["method"] == "stream_text" and "unopened within 14 days" in c["prompt"] for c in llm.calls)


async def test_sql_route_retries_once_and_succeeds() -> None:
    """When the first SQL execution fails, sql_node feeds the error back and succeeds on retry."""
    llm = FakeLLM(
        structured_responses=[
            RouterDecision(route="sql", reason="Needs refund count"),
            SQLQueryOutput(sql="SELECT count(*) FROM wrong_col_table"),
            SQLQueryOutput(sql="SELECT count(*) AS cnt FROM refunds"),
        ],
        stream_responses=[["There were 12 refunds last month."]],
    )
    mcp = StubMCPClient(
        sql_responses=[
            {"ok": False, "error_type": "validation", "message": "Table 'wrong_col_table' not allowed"},
            {"ok": True, "executed_sql": "SELECT count(*) AS cnt FROM refunds LIMIT 50", "columns": ["cnt"], "rows": [[12]], "row_count": 1, "truncated": False},
        ]
    )
    graph = build_graph(llm, mcp)

    with override_today("2026-12-08"):
        res = await graph.ainvoke(
            {"query": "How many refunds last month?", "session_id": "s-sql-retry"},
            config={"configurable": {"thread_id": "s-sql-retry"}},
        )

    assert res["route"] == "sql"
    assert res["sql_result"].ok is True
    assert res["sql_result"].rows == [[12]]
    assert res["limitations"] == []
    # Check that today's date and the first error message reached the retry SQL prompt
    sql_calls = [c for c in llm.calls if c.get("schema") == "SQLQueryOutput"]
    assert len(sql_calls) == 2
    assert "2026-12-08" in sql_calls[0]["prompt"]
    assert "wrong_col_table" in sql_calls[1]["prompt"]


async def test_sql_route_records_limitation_when_both_attempts_fail() -> None:
    """If both SQL attempts fail, a clear limitation is recorded and synthesis still completes."""
    llm = FakeLLM(
        structured_responses=[
            RouterDecision(route="sql", reason="Needs DB"),
            SQLQueryOutput(sql="SELECT bad1 FROM refunds"),
            SQLQueryOutput(sql="SELECT bad2 FROM refunds"),
        ],
        stream_responses=[["I could not verify the database count due to a SQL error."]],
    )
    mcp = StubMCPClient(
        sql_responses=[
            {"ok": False, "error_type": "execution", "message": "column bad1 does not exist"},
            {"ok": False, "error_type": "execution", "message": "column bad2 does not exist"},
        ]
    )
    graph = build_graph(llm, mcp)

    res = await graph.ainvoke(
        {"query": "Bad query", "session_id": "s-sql-fail"},
        config={"configurable": {"thread_id": "s-sql-fail"}},
    )
    assert res["sql_result"].ok is False
    assert len(res["limitations"]) == 1
    assert "failed after retry" in res["limitations"][0]
    assert "could not verify" in res["final_answer"].lower()


async def test_complex_fallback_runs_rag_and_sql_and_keeps_session_memory() -> None:
    """Placeholder `complex` route calls both RAG and SQL and preserves thread memory."""
    llm = FakeLLM(
        structured_responses=[
            RouterDecision(route="complex", reason="Needs both"),
            SQLQueryOutput(sql="SELECT refund_id FROM refunds LIMIT 10"),
            RouterDecision(route="direct", reason="Followup"),
        ],
        text_responses=["refund policy over $200"],
        stream_responses=[
            ["Found 1 policy and 5 refunds."],
            ["Follow-up acknowledged."],
        ],
    )
    mcp = StubMCPClient()
    graph = build_graph(llm, mcp, enable_planner=False)
    cfg = {"configurable": {"thread_id": "s-mem"}}

    first = await graph.ainvoke({"query": "Check policy and refunds", "session_id": "s-mem"}, config=cfg)
    assert first["route"] == "complex"
    assert len(first["rag_context"]) >= 1
    assert first["sql_result"].ok is True

    second = await graph.ainvoke({"query": "Thanks!", "session_id": "s-mem"}, config=cfg)
    assert len(second["messages"]) == 4

# CLI helper to ask the agent a question and inspect route, tool calls, and answer.
# Run via: `python -m backend.scripts.ask "How many refunds were issued last month?"`

from __future__ import annotations

import argparse
import asyncio
import uuid

from dotenv import load_dotenv

from backend.agent.graph import build_graph
from backend.agent.mcp_client import MCPClientProtocol, MCPToolClient, StubMCPClient
from backend.core.config import settings
from backend.core.llm import get_llm_client


async def ask_question(
    question: str,
    *,
    session_id: str | None = None,
    use_stub_mcp: bool = False,
) -> dict:
    """Run one question through the compiled LangGraph agent and return final state."""
    llm = get_llm_client(settings)
    mcp: MCPClientProtocol
    if use_stub_mcp:
        mcp = StubMCPClient()
    else:
        mcp = MCPToolClient(rag_url=settings.rag_mcp_url, sql_url=settings.sql_mcp_url)

    graph = build_graph(
        llm,
        mcp,
        enable_planner=settings.enable_planner,
        max_plan_steps=settings.max_plan_steps,
        max_replans=settings.max_replans,
        step_timeout_s=settings.step_timeout_s,
        reflect_with_llm=settings.reflect_with_llm,
        history_limit=settings.history_messages,
    )
    sid = session_id or uuid.uuid4().hex
    result = await graph.ainvoke(
        {"query": question, "session_id": sid},
        config={"configurable": {"thread_id": sid}},
    )
    return dict(result)


def main() -> None:
    """CLI entrypoint for asking the agent a single question."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ask the Agentic MCP RAG-SQL Router.")
    parser.add_argument("question", help="Question to send to the agent.")
    parser.add_argument("--session-id", default=None, help="Optional session/thread ID.")
    parser.add_argument(
        "--stub-mcp",
        action="store_true",
        default=settings.fake_models,
        help="Use StubMCPClient instead of live MCP servers (defaults to FAKE_MODELS).",
    )
    args = parser.parse_args()

    res = asyncio.run(
        ask_question(args.question, session_id=args.session_id, use_stub_mcp=args.stub_mcp)
    )
    print(f"Route: {res.get('route')} ({res.get('route_reason')})")
    print("Tool calls:")
    for trace in res.get("tool_traces", []):
        print(f"  - {trace}")
    if res.get("citations"):
        print("Citations:")
        for cit in res["citations"]:
            print(f"  - [{cit.doc_name}, p. {cit.page}] (score={cit.score})")
    print("\nAnswer:\n" + res.get("final_answer", ""))


if __name__ == "__main__":
    main()

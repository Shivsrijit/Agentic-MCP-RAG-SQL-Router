# SQL execution accuracy evaluator: runs generated SQL vs `golden_sql` against PostgreSQL.
# Compares result sets order-insensitively unless `ORDER BY` appears in `golden_sql`.
# Run offline wiring check: `python -m backend.evals.run_sql_eval --fake`

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from backend.agent.mcp_client import MCPClientProtocol, MCPToolClient, StubMCPClient
from backend.agent.sql_generation import generate_and_run_sql
from backend.agent.state import SQLQueryOutput
from backend.core.config import settings
from backend.core.llm import FakeLLM, LLMClient, get_llm_client

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
RESULTS_ROOT = Path(__file__).parent / "results"


def _normalize_rows(rows: list[list[Any]], ordered: bool) -> Any:
    normalized = [tuple(str(cell) for cell in row) for row in rows]
    return normalized if ordered else sorted(normalized)


def compare_sql_results(
    golden_sql: str,
    golden_rows: list[list[Any]],
    candidate_rows: list[list[Any]],
) -> bool:
    # Comparing SQL result sets (order-sensitive only when `ORDER BY` is in `golden_sql`).
    ordered = "ORDER BY" in golden_sql.upper()
    return _normalize_rows(golden_rows, ordered) == _normalize_rows(candidate_rows, ordered)


async def run_eval(*, fake: bool) -> dict[str, Any]:
    # Evaluating SQL generation execution accuracy on all `sql` items with `golden_sql`.
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    sql_items = [d for d in dataset if d.get("type") == "sql" and d.get("golden_sql")]

    results: list[dict[str, Any]] = []
    for item in sql_items:
        golden_sql = item["golden_sql"]
        if fake:
            llm: LLMClient = FakeLLM(structured_responses=[SQLQueryOutput(sql=golden_sql)])
            stub_rows = [[42]]
            mcp: MCPClientProtocol = StubMCPClient(
                sql_responses=[
                    {"ok": True, "executed_sql": golden_sql, "columns": ["v"], "rows": stub_rows, "row_count": 1, "truncated": False},
                    {"ok": True, "executed_sql": golden_sql, "columns": ["v"], "rows": stub_rows, "row_count": 1, "truncated": False},
                ]
            )
            gen_res, _ = await generate_and_run_sql(item["question"], llm=llm, mcp=mcp)
            gold_raw = await mcp.run_query(golden_sql)
        else:
            llm = get_llm_client(settings)
            mcp = MCPToolClient(rag_url=settings.rag_mcp_url, sql_url=settings.sql_mcp_url)
            gen_res, _ = await generate_and_run_sql(item["question"], llm=llm, mcp=mcp)
            gold_raw = await mcp.run_query(golden_sql)

        gold_ok = bool(gold_raw.get("ok", False))
        match = bool(
            gen_res.ok
            and gold_ok
            and compare_sql_results(golden_sql, gold_raw.get("rows", []), gen_res.rows)
        )
        results.append(
            {
                "id": item["id"],
                "generated_ok": gen_res.ok,
                "golden_ok": gold_ok,
                "exact_match": match,
                "generated_sql": gen_res.executed_sql,
                "error": gen_res.message,
            }
        )

    total = len(results) or 1
    return {
        "mode": "fake" if fake else "live",
        "total_sql_items": len(results),
        "execution_accuracy": round(sum(1 for r in results if r["exact_match"]) / total, 4),
        "error_rate": round(sum(1 for r in results if not r["generated_ok"]) / total, 4),
        "items": results,
    }


def main() -> None:
    # Handling cLI entrypoint for SQL execution evaluation.
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run SQL execution accuracy evaluation.")
    parser.add_argument("--fake", action="store_true", help="Run with FakeLLM/StubMCPClient.")
    args = parser.parse_args()

    summary = asyncio.run(run_eval(fake=args.fake))
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RESULTS_ROOT / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "sql_eval.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("| Metric | Value |")
    print("|---|---|")
    for key in ("mode", "total_sql_items", "execution_accuracy", "error_rate"):
        print(f"| {key} | {summary[key]} |")
    print(f"\nSaved results to {out_file}")


if __name__ == "__main__":
    main()

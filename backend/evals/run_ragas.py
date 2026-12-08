# RAGAS evaluation harness (faithfulness, answer_relevancy, context_precision)
# over `rag` and `hybrid` golden items.
# In `--fake` mode, verifies wiring and dataset preparation without fabricating metrics.

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from backend.agent.graph import build_graph
from backend.agent.mcp_client import MCPClientProtocol, MCPToolClient, StubMCPClient
from backend.agent.state import Plan, PlanStep, ReflectDecision, RouterDecision, SQLQueryOutput
from backend.core.config import settings
from backend.core.llm import FakeLLM, get_llm_client

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
RESULTS_ROOT = Path(__file__).parent / "results"


async def _collect_rag_samples(items: list[dict[str, Any]], *, fake: bool) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for item in items:
        if fake:
            route = item["expected_route"]
            structured: list[Any] = [RouterDecision(route=route, reason="Fake RAGAS eval")]
            texts = [item["question"][:60]]
            if route == "complex":
                structured.append(
                    Plan(
                        steps=[
                            PlanStep(id=1, goal="Lookup policy", tool="rag"),
                            PlanStep(id=2, goal="Query DB", tool="sql", depends_on=[1]),
                        ]
                    )
                )
                structured.append(SQLQueryOutput(sql="SELECT refund_id FROM refunds LIMIT 10"))
                structured.append(ReflectDecision(sufficient=True, reason="OK"))
            llm = FakeLLM(
                structured_responses=structured,
                text_responses=texts,
                stream_responses=[[item["reference_answer"]]],
            )
            mcp: MCPClientProtocol = StubMCPClient()
        else:
            llm = get_llm_client(settings)
            mcp = MCPToolClient(rag_url=settings.rag_mcp_url, sql_url=settings.sql_mcp_url)

        graph = build_graph(llm, mcp, enable_planner=True)
        res = await graph.ainvoke(
            {"query": item["question"], "session_id": f"ragas-{item['id']}"},
            config={"configurable": {"thread_id": f"ragas-{item['id']}"}},
        )
        samples.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answer": res.get("final_answer", ""),
                "contexts": [c.text for c in res.get("rag_context", [])],
                "ground_truth": item["reference_answer"],
            }
        )
    return samples


async def run_eval(*, fake: bool, batch_size: int = 4) -> dict[str, Any]:
    # Collecting RAG/Hybrid responses and score them with RAGAS when live.
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    target_items = [d for d in dataset if d.get("type") in ("rag", "hybrid")]
    samples = await _collect_rag_samples(target_items, fake=fake)

    judge_model = os.getenv("RAGAS_JUDGE_MODEL") or settings.gemini_chat_model or "unset"

    if fake:
        # Never fabricate RAGAS numbers in fake mode — report wiring status explicitly
        return {
            "mode": "fake",
            "judge_model": judge_model,
            "evaluated_items": len(samples),
            "faithfulness": "TODO (live run required)",
            "answer_relevancy": "TODO (live run required)",
            "context_precision": "TODO (live run required)",
            "samples_collected": len(samples),
        }

    # Live RAGAS scoring in small batches with retry/backoff
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    batch_scores: list[dict[str, float]] = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        eval_ds = EvaluationDataset.from_list(
            [
                {
                    "user_input": s["question"],
                    "response": s["answer"],
                    "retrieved_contexts": s["contexts"],
                    "reference": s["ground_truth"],
                }
                for s in batch
            ]
        )
        for attempt in range(3):
            try:
                res = await asyncio.to_thread(
                    evaluate,
                    dataset=eval_ds,
                    metrics=[faithfulness, answer_relevancy, context_precision],
                )
                df = res.to_pandas()
                batch_scores.append(
                    {
                        "faithfulness": float(df["faithfulness"].mean()),
                        "answer_relevancy": float(df["answer_relevancy"].mean()),
                        "context_precision": float(df["context_precision"].mean()),
                    }
                )
                break
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(2.0 * (2**attempt))

    n = len(batch_scores) or 1
    return {
        "mode": "live",
        "judge_model": judge_model,
        "evaluated_items": len(samples),
        "faithfulness": round(sum(b["faithfulness"] for b in batch_scores) / n, 4),
        "answer_relevancy": round(sum(b["answer_relevancy"] for b in batch_scores) / n, 4),
        "context_precision": round(sum(b["context_precision"] for b in batch_scores) / n, 4),
    }


def main() -> None:
    # Handling cLI entrypoint for RAGAS evaluation.
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation on RAG & hybrid items.")
    parser.add_argument("--fake", action="store_true", help="Verify wiring without live LLM judge.")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    summary = asyncio.run(run_eval(fake=args.fake, batch_size=args.batch_size))
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RESULTS_ROOT / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "ragas_eval.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("| Metric | Value |")
    print("|---|---|")
    for k, v in summary.items():
        print(f"| {k} | {v} |")
    print(f"\nSaved results to {out_file}")


if __name__ == "__main__":
    main()

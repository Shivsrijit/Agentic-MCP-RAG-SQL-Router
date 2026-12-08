"use client";

// Right collapsible panel displaying live execution trace:
// route, cache HIT/MISS, plan checklist, SQL queries, retrieval hits, replans/limits, citations, and latency.

import React from "react";
import type { TraceState } from "../lib/types";

interface TracePanelProps {
  trace: TraceState;
  highlightedCitation: { docName: string; page: number } | null;
}

const STATUS_BADGES: Record<string, string> = {
  pending: "bg-neutral-200 text-neutral-700 dark:bg-neutral-800 dark:text-neutral-300",
  running: "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300",
  done: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  failed: "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300",
  skipped: "bg-neutral-100 text-neutral-500 dark:bg-neutral-900 dark:text-neutral-500",
};

export function TracePanel({ trace, highlightedCitation }: TracePanelProps) {
  const hasAnyTrace =
    trace.route !== null || trace.cacheHit !== null || trace.plan.length > 0;

  return (
    <aside className="flex h-full w-full flex-col gap-4 overflow-y-auto border-t border-neutral-200 bg-neutral-50 p-4 text-xs dark:border-neutral-800 dark:bg-neutral-900/60 lg:w-96 lg:border-l lg:border-t-0">
      <div className="flex items-center justify-between">
        <h2 className="font-semibold uppercase tracking-wider text-neutral-600 dark:text-neutral-300">
          Live Execution Trace
        </h2>
        {trace.latencyMs !== null && (
          <span className="rounded bg-neutral-200 px-2 py-0.5 text-[11px] font-medium text-neutral-800 dark:bg-neutral-800 dark:text-neutral-200">
            {trace.latencyMs} ms
          </span>
        )}
      </div>

      {!hasAnyTrace ? (
        <p className="text-neutral-500 dark:text-neutral-400">
          Send a question to inspect routing, plan steps, SQL queries, and RAG citations live.
        </p>
      ) : (
        <>
          {/* Cache + Route */}
          <div className="space-y-2 rounded-lg border border-neutral-200 bg-white p-3 dark:border-neutral-800 dark:bg-neutral-900">
            <div className="flex items-center justify-between">
              <span className="text-neutral-500">Cache</span>
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                  trace.cacheHit
                    ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300"
                    : "bg-neutral-100 text-neutral-700 dark:bg-neutral-800 dark:text-neutral-300"
                }`}
              >
                {trace.cacheHit === null ? "—" : trace.cacheHit ? "HIT" : "MISS"}
              </span>
            </div>
            {trace.route && (
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-neutral-500">Route</span>
                  <span className="rounded bg-neutral-900 px-2 py-0.5 text-[10px] font-semibold uppercase text-white dark:bg-neutral-100 dark:text-neutral-900">
                    {trace.route}
                  </span>
                </div>
                {trace.routeReason && (
                  <p className="mt-1 text-[11px] text-neutral-500 dark:text-neutral-400">
                    {trace.routeReason}
                  </p>
                )}
              </div>
            )}
          </div>

          {/* Plan checklist */}
          {trace.plan.length > 0 && (
            <div className="rounded-lg border border-neutral-200 bg-white p-3 dark:border-neutral-800 dark:bg-neutral-900">
              <div className="mb-2 font-medium text-neutral-700 dark:text-neutral-200">
                Execution Plan
              </div>
              <ol className="space-y-2">
                {trace.plan.map((step) => (
                  <li key={step.id} className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <span className="font-semibold text-neutral-800 dark:text-neutral-100">
                        {step.id}. [{step.tool}]
                      </span>{" "}
                      <span className="text-neutral-600 dark:text-neutral-300">{step.goal}</span>
                    </div>
                    <span
                      className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${
                        STATUS_BADGES[step.status] ?? STATUS_BADGES.pending
                      }`}
                    >
                      {step.status}
                    </span>
                  </li>
                ))}
              </ol>
            </div>
          )}

          {/* Tool calls (SQL & Retrieval) */}
          {trace.toolEvents.length > 0 && (
            <div className="space-y-2">
              <div className="font-medium text-neutral-700 dark:text-neutral-200">Tool Calls</div>
              {trace.toolEvents.map((ev, idx) => {
                if (ev.type === "sql") {
                  return (
                    <div
                      key={idx}
                      className="rounded-lg border border-neutral-200 bg-white p-2.5 dark:border-neutral-800 dark:bg-neutral-900"
                    >
                      <div className="mb-1 flex items-center justify-between text-[11px] text-neutral-500">
                        <span>SQL (step {ev.step})</span>
                        <span>
                          {ev.row_count} rows · {ev.latency_ms} ms
                        </span>
                      </div>
                      <pre className="overflow-x-auto rounded bg-neutral-950 p-2 font-mono text-[11px] text-neutral-100">
                        {ev.sql}
                      </pre>
                    </div>
                  );
                }
                if (ev.type === "retrieval") {
                  return (
                    <div
                      key={idx}
                      className="flex items-center justify-between rounded-lg border border-neutral-200 bg-white p-2.5 dark:border-neutral-800 dark:bg-neutral-900"
                    >
                      <span className="text-neutral-700 dark:text-neutral-200">
                        RAG search (step {ev.step})
                      </span>
                      <span className="text-[11px] text-neutral-500">
                        {ev.results} chunks · {ev.latency_ms} ms
                      </span>
                    </div>
                  );
                }
                return null;
              })}
            </div>
          )}

          {/* Replans & limit notices */}
          {trace.replans.map((rp, idx) => (
            <div
              key={idx}
              className="rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-amber-900 dark:border-amber-900 dark:bg-amber-950/60 dark:text-amber-200"
            >
              Replan #{rp.replans_used}: {rp.reason}
            </div>
          ))}
          {trace.limitReached && (
            <div className="rounded-lg border border-red-200 bg-red-50 p-2.5 text-red-800 dark:border-red-900 dark:bg-red-950/60 dark:text-red-200">
              Limit reached: <strong>{trace.limitReached}</strong>
            </div>
          )}

          {/* Citations */}
          {trace.citations.length > 0 && (
            <div className="space-y-2">
              <div className="font-medium text-neutral-700 dark:text-neutral-200">Citations</div>
              {trace.citations.map((cit, idx) => {
                const isSelected =
                  highlightedCitation?.docName === cit.doc_name &&
                  highlightedCitation?.page === cit.page;
                return (
                  <div
                    key={idx}
                    className={`rounded-lg border p-2.5 transition ${
                      isSelected
                        ? "border-blue-500 bg-blue-50/70 ring-1 ring-blue-400 dark:border-blue-400 dark:bg-blue-950/40"
                        : "border-neutral-200 bg-white dark:border-neutral-800 dark:bg-neutral-900"
                    }`}
                  >
                    <div className="flex items-center justify-between font-medium text-neutral-800 dark:text-neutral-100">
                      <span className="truncate">
                        {cit.doc_name} · p. {cit.page}
                      </span>
                      <span className="ml-2 shrink-0 text-[11px] text-neutral-500">
                        {cit.score.toFixed(2)}
                      </span>
                    </div>
                    <p className="mt-1 line-clamp-3 text-[11px] text-neutral-600 dark:text-neutral-400">
                      {cit.snippet}
                    </p>
                  </div>
                );
              })}
            </div>
          )}
        </>
      )}
    </aside>
  );
}

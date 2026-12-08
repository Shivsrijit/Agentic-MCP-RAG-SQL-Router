// Shared TypeScript contracts mirroring the backend SSE event stream.

export type RouteKind = "direct" | "rag" | "sql" | "complex";

export type StepStatus = "pending" | "running" | "done" | "failed" | "skipped";

export interface PlanStep {
  id: number;
  goal: string;
  tool: "rag" | "sql" | "none";
  depends_on: number[];
  status: StepStatus;
}

export interface Citation {
  doc_name: string;
  page: number;
  score: number;
  snippet: string;
}

export type TracePayload =
  | { type: "cache"; hit: boolean }
  | { type: "route"; route: RouteKind; reason: string }
  | { type: "step_start"; step: number; tool: string }
  | { type: "sql"; step: number; sql: string; row_count: number; latency_ms: number }
  | { type: "retrieval"; step: number; results: number; latency_ms: number }
  | { type: "step_result"; step: number; ok: boolean }
  | { type: "replan"; reason: string; replans_used: number }
  | { type: "limit_reached"; limit: string };

export type SSEEvent =
  | { event: "trace"; data: TracePayload }
  | { event: "plan"; data: { steps: PlanStep[] } }
  | { event: "citation"; data: { citations: Citation[] } }
  | { event: "token"; data: { text: string } }
  | {
      event: "done";
      data: { latency_ms: number; trace_id: string; cache_hit: boolean; session_id: string };
    }
  | { event: "error"; data: { message: string } };

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
}

export interface TraceState {
  cacheHit: boolean | null;
  route: RouteKind | null;
  routeReason: string;
  plan: PlanStep[];
  toolEvents: TracePayload[];
  citations: Citation[];
  replans: Array<{ reason: string; replans_used: number }>;
  limitReached: string | null;
  latencyMs: number | null;
  traceId: string | null;
}

export const EMPTY_TRACE_STATE: TraceState = {
  cacheHit: null,
  route: null,
  routeReason: "",
  plan: [],
  toolEvents: [],
  citations: [],
  replans: [],
  limitReached: null,
  latencyMs: null,
  traceId: null,
};

# Optional Langfuse v5 tracing helpers (clean no-op when keys are missing or FAKE_MODELS=1).
# Attaches the Langfuse LangChain CallbackHandler to graph runs with `session_id` + tags,
# and creates manual `tool` observations around every MCP call.

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


def generate_trace_id() -> str:
    # Returning a 32-char lowercase hex trace ID.
    return uuid.uuid4().hex


@dataclass
class TraceContextBundle:
    # Handling per-request tracing context passed into LangGraph config and MCP spans.

    trace_id: str
    callbacks: list[Any]
    client: Any | None = None
    enabled: bool = False


def build_trace_bundle(
    cfg: Any,
    *,
    session_id: str,
    tags: list[str] | None = None,
) -> tuple[TraceContextBundle, dict[str, Any]]:
    # Building Langfuse client + LangChain CallbackHandler when keys are set, else no-op.
    public_key = getattr(cfg, "langfuse_public_key", "").strip()
    secret_key = getattr(cfg, "langfuse_secret_key", "").strip()
    host = getattr(cfg, "langfuse_host", "").strip() or None
    fake_models = bool(getattr(cfg, "fake_models", False))

    if fake_models or not public_key or not secret_key:
        tid = generate_trace_id()
        return TraceContextBundle(trace_id=tid, callbacks=[], client=None, enabled=False), {}

    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
        trace_id = client.create_trace_id()
        handler = CallbackHandler(
            public_key=public_key,
            trace_context={"trace_id": trace_id},
        )
        metadata = {
            "langfuse_session_id": session_id,
            "langfuse_tags": tags or ["copilot"],
        }
        bundle = TraceContextBundle(
            trace_id=trace_id,
            callbacks=[handler],
            client=client,
            enabled=True,
        )
        return bundle, metadata
    except Exception:
        tid = generate_trace_id()
        return TraceContextBundle(trace_id=tid, callbacks=[], client=None, enabled=False), {}


@contextmanager
def mcp_span(
    tool_name: str,
    *,
    args_summary: dict[str, Any] | None = None,
    trace_ctx: Any | None = None,
) -> Iterator[dict[str, Any]]:
    # Wrapping an MCP call in a Langfuse tool span if enabled, otherwise no-op.
    span_info: dict[str, Any] = {
        "tool": tool_name,
        "args": args_summary or {},
        "ok": True,
    }

    # Support either TraceContextBundle (Langfuse v5) or custom test spy objects
    lf_client = getattr(trace_ctx, "client", None)
    lf_trace_id = getattr(trace_ctx, "trace_id", None)
    if lf_client is not None and lf_trace_id and hasattr(lf_client, "start_observation"):
        span = lf_client.start_observation(
            trace_context={"trace_id": lf_trace_id},
            name=f"mcp.{tool_name}",
            as_type="tool",
            input=args_summary or {},
        )
        try:
            yield span_info
        except Exception as exc:
            span_info["ok"] = False
            span_info["error"] = str(exc)[:200]
            span.update(output=span_info, level="ERROR")
            span.end()
            raise
        else:
            span.update(output=span_info, level="DEFAULT" if span_info.get("ok") else "WARNING")
            span.end()
        return

    if trace_ctx is not None and hasattr(trace_ctx, "span"):
        span = trace_ctx.span(name=f"mcp.{tool_name}", input=args_summary or {})
        try:
            yield span_info
        except Exception as exc:
            span_info["ok"] = False
            span_info["error"] = str(exc)[:200]
            if hasattr(span, "end"):
                span.end(output=span_info, level="ERROR")
            raise
        else:
            if hasattr(span, "end"):
                span.end(output=span_info)
        return

    yield span_info

# Optional Langfuse tracing helpers (graceful no-op when Langfuse keys aren't set).
# Phase 10 will plug in the live Langfuse callback handler and spans here; keeping
# the interface ready now lets `mcp_client.py` record spans cleanly from Phase 6 onward.

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def generate_trace_id() -> str:
    """Return a fresh trace ID string."""
    return uuid.uuid4().hex


@contextmanager
def mcp_span(
    tool_name: str,
    *,
    args_summary: dict[str, Any] | None = None,
    trace_ctx: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """Context manager wrapping an MCP tool call; no-ops if tracing is off."""
    span_info: dict[str, Any] = {
        "tool": tool_name,
        "args": args_summary or {},
        "ok": True,
    }
    if trace_ctx is not None and hasattr(trace_ctx, "span"):
        span = trace_ctx.span(name=f"mcp.{tool_name}", input=args_summary or {})
        try:
            yield span_info
        except Exception as exc:
            span_info["ok"] = False
            span_info["error"] = str(exc)
            if hasattr(span, "end"):
                span.end(output=span_info, level="ERROR")
            raise
        else:
            if hasattr(span, "end"):
                span.end(output=span_info)
        return

    yield span_info

# Unit tests for optional Langfuse observability (Phase 10).

from __future__ import annotations

from typing import Any

from backend.core.config import Settings
from backend.core.tracing import TraceContextBundle, build_trace_bundle, mcp_span


def test_build_trace_bundle_noop_without_keys() -> None:
    """When Langfuse keys are absent or FAKE_MODELS=1, returns a UUID trace_id and no callbacks."""
    cfg = Settings(_env_file=None, fake_models=True)
    bundle, metadata = build_trace_bundle(cfg, session_id="sess-1", tags=["planner:on"])
    assert bundle.enabled is False
    assert bundle.callbacks == []
    assert len(bundle.trace_id) == 32
    assert metadata == {}


def test_mcp_span_records_tool_observation_when_client_present() -> None:
    """`mcp_span` starts, updates, and ends a Langfuse tool observation cleanly."""
    recorded: list[dict[str, Any]] = []

    class _FakeSpan:
        def update(self, **kwargs: Any) -> None:
            recorded.append({"action": "update", **kwargs})

        def end(self) -> None:
            recorded.append({"action": "end"})

    class _FakeLangfuseClient:
        def start_observation(self, **kwargs: Any) -> _FakeSpan:
            recorded.append({"action": "start", **kwargs})
            return _FakeSpan()

    bundle = TraceContextBundle(
        trace_id="abc123",
        callbacks=[],
        client=_FakeLangfuseClient(),
        enabled=True,
    )
    with mcp_span("run_read_only_query", args_summary={"sql": "SELECT 1"}, trace_ctx=bundle) as s:
        s["ok"] = True

    assert recorded[0]["action"] == "start"
    assert recorded[0]["name"] == "mcp.run_read_only_query"
    assert recorded[0]["as_type"] == "tool"
    assert recorded[1]["action"] == "update"
    assert recorded[2]["action"] == "end"

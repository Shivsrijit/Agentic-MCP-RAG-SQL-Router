"""Unit tests for Phase 0 core modules."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from backend.core.config import Settings
from backend.core.dates import override_today, today_iso
from backend.core.llm import FakeEmbedder, FakeLLM
from backend.core.logging import redact_secrets


class _SampleSchema(BaseModel):
    route: str
    count: int


def test_settings_fails_fast_without_live_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings must raise ValueError when FAKE_MODELS=0 and required keys are absent."""
    monkeypatch.setenv("FAKE_MODELS", "0")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_EMBED_MODEL", raising=False)
    monkeypatch.delenv("EMBED_DIM", raising=False)
    monkeypatch.delenv("APP_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        Settings(_env_file=None)


def test_settings_succeeds_in_fake_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings loads cleanly with FAKE_MODELS=1 and no API keys."""
    monkeypatch.setenv("FAKE_MODELS", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("EMBED_DIM", "")

    cfg = Settings(_env_file=None)
    assert cfg.fake_models is True
    assert cfg.resolved_embed_dim == 768


async def test_fake_llm_and_embedder() -> None:
    """FakeLLM supports queued responses and defaults; FakeEmbedder is deterministic."""
    llm = FakeLLM(
        structured_responses=[_SampleSchema(route="sql", count=3)],
        text_responses=["hello world"],
        stream_responses=[["a", "b"]],
    )

    first = await llm.structured("q", _SampleSchema)
    assert first.route == "sql"
    assert first.count == 3

    default_obj = await llm.structured("q2", _SampleSchema)
    assert isinstance(default_obj, _SampleSchema)

    assert await llm.text("q3") == "hello world"
    chunks = [chunk async for chunk in llm.stream_text("q4")]
    assert chunks == ["a", "b"]

    embedder = FakeEmbedder(dim=16)
    v1 = await embedder.embed_query("returns")
    v2 = await embedder.embed_query("returns")
    assert len(v1) == 16
    assert v1 == v2


def test_today_override() -> None:
    """today_iso can be temporarily overridden for deterministic date tests."""
    with override_today("2025-05-15"):
        assert today_iso() == "2025-05-15"
    assert today_iso() != "2025-05-15"


def test_redact_secrets() -> None:
    """Secret patterns are masked before logging."""
    masked = redact_secrets("api_key=supersecret123 AIzaSyDummyKeyValue1234567890")
    assert "supersecret123" not in masked
    assert "AIzaSyDummyKeyValue" not in masked

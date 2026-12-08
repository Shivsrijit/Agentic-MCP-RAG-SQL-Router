"""Shared pytest fixtures for offline unit tests."""

from __future__ import annotations

import os

import pytest

# Ensure tests default to offline fake models unless explicitly overridden.
os.environ.setdefault("FAKE_MODELS", "1")
os.environ.setdefault("APP_API_KEY", "test-api-key")


@pytest.fixture(autouse=True)
def _reset_today_override() -> None:
    """Reset any today_iso override after each test."""
    from backend.core.dates import set_today_override

    yield
    set_today_override(None)

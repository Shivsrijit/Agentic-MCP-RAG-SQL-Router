# Shared pytest setup: force FAKE_MODELS=1 before any module imports Settings,
# so unit tests always run offline without needing `.env` or live API keys.

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

os.environ.setdefault("FAKE_MODELS", "1")
os.environ.setdefault("APP_API_KEY", "test-api-key")


@pytest.fixture(autouse=True)
def _reset_today_override() -> Iterator[None]:
    """Ensure any `today_iso()` override in one test never leaks into the next."""
    from backend.core.dates import set_today_override

    yield
    set_today_override(None)

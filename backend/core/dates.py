# Helper for getting today's date in prompts, with an easy test override.
# Prompts need a real date so questions like "refunds last month" work properly.
# Using a ContextVar lets async tests pin a fake date without stepping on each other.

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date

_today_override: ContextVar[str | None] = ContextVar("today_override", default=None)


def today_iso() -> str:
    # Returning today's date as YYYY-MM-DD (or the pinned test date).
    override = _today_override.get()
    if override is not None:
        return override
    return date.today().isoformat()


def set_today_override(iso_date: str | None) -> None:
    # Pinning today_iso() to a specific date string, or pass None to clear.
    _today_override.set(iso_date)


@contextmanager
def override_today(iso_date: str) -> Iterator[None]:
    # Handling temporarily freeze today_iso() inside a `with` block for tests.
    token = _today_override.set(iso_date)
    try:
        yield
    finally:
        _today_override.reset(token)

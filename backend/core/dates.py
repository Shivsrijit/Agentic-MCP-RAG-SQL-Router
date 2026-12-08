"""Date helpers with deterministic test override support.

Prompts (router, planner, SQL generation) need to know "today's date" so
relative questions like "refunds from last month" resolve accurately.
Using a ContextVar here lets async tests freeze the date without mutating
global state across concurrent test tasks.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date

_today_override: ContextVar[str | None] = ContextVar("today_override", default=None)


def today_iso() -> str:
    """Return today's date as `YYYY-MM-DD`, or the active test override."""
    override = _today_override.get()
    if override is not None:
        return override
    return date.today().isoformat()


def set_today_override(iso_date: str | None) -> None:
    """Pin `today_iso()` to a fixed date string, or pass `None` to clear it."""
    _today_override.set(iso_date)


@contextmanager
def override_today(iso_date: str) -> Iterator[None]:
    """Temporarily override `today_iso()` inside a `with` block."""
    token = _today_override.set(iso_date)
    try:
        yield
    finally:
        _today_override.reset(token)

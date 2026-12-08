"""Date helpers with deterministic test override support."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date

_today_override: ContextVar[str | None] = ContextVar("today_override", default=None)


def today_iso() -> str:
    """Return today's date as an ISO-8601 string (YYYY-MM-DD), or the test override."""
    override = _today_override.get()
    if override is not None:
        return override
    return date.today().isoformat()


def set_today_override(iso_date: str | None) -> None:
    """Set or clear a date override for tests."""
    _today_override.set(iso_date)


@contextmanager
def override_today(iso_date: str) -> Iterator[None]:
    """Context manager that temporarily overrides `today_iso()`."""
    token = _today_override.set(iso_date)
    try:
        yield
    finally:
        _today_override.reset(token)

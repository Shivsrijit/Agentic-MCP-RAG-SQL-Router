"""Structured JSON logging with automatic secret redaction.

Every service (API, MCP servers) emits single-line JSON logs so Docker and
cloud log collectors can filter by level, logger, or extra fields cleanly.
Before anything hits stdout/stderr, common API key and credential patterns
are scrubbed out so secrets never leak into logs.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

_SECRET_PATTERNS = [
    re.compile(r"(api[_-]?key|secret|token|password)\s*[=:]\s*\S+", re.IGNORECASE),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),  # Google / Gemini API keys
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),  # Generic secret keys (e.g. Langfuse)
]


def redact_secrets(text: str) -> str:
    """Replace recognized key/password patterns in a string with `[REDACTED]`."""
    result = text
    for pattern in _SECRET_PATTERNS:
        result = pattern.sub("[REDACTED]", result)
    return result


class JsonFormatter(logging.Formatter):
    """Formats standard Python LogRecords as single-line JSON objects."""

    # Standard LogRecord attributes we don't want duplicated as custom fields.
    _RESERVED_ATTRS = frozenset(
        {
            "args",
            "asctime",
            "created",
            "exc_info",
            "exc_text",
            "filename",
            "funcName",
            "levelname",
            "levelno",
            "lineno",
            "module",
            "msecs",
            "message",
            "msg",
            "name",
            "pathname",
            "process",
            "processName",
            "relativeCreated",
            "stack_info",
            "thread",
            "threadName",
            "taskName",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a LogRecord into a JSON line with redacted messages and extras."""
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        # Include any `extra={...}` fields passed by the caller.
        for key, value in record.__dict__.items():
            if key not in self._RESERVED_ATTRS and not key.startswith("_"):
                payload[key] = redact_secrets(value) if isinstance(value, str) else value

        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    """Replace root log handlers with our single-line JSON formatter."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.handlers.clear()
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger using the configured root setup."""
    return logging.getLogger(name)

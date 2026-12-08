# Single-line JSON logging setup with built-in secret scrubbing.
# Emitting JSON makes logs easy to search in Docker, and redacting keys/tokens
# upfront guarantees we never accidentally print a Gemini or Langfuse key.

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

# Catch common key/password shapes before they reach stdout/stderr
_SECRET_PATTERNS = [
    re.compile(r"(api[_-]?key|secret|token|password)\s*[=:]\s*\S+", re.IGNORECASE),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),  # Google / Gemini keys
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),  # Secret keys like Langfuse
]


def redact_secrets(text: str) -> str:
    """Mask any recognized API keys or credentials in a log string."""
    result = text
    for pattern in _SECRET_PATTERNS:
        result = pattern.sub("[REDACTED]", result)
    return result


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON."""

    # Skip built-in LogRecord internals when copying caller `extra={...}` fields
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
        """Convert a LogRecord into a redacted JSON line."""
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        # Attach any extra context fields passed via `logger.info(..., extra={...})`
        for key, value in record.__dict__.items():
            if key not in self._RESERVED_ATTRS and not key.startswith("_"):
                payload[key] = redact_secrets(value) if isinstance(value, str) else value

        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging to emit structured JSON lines."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.handlers.clear()
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)

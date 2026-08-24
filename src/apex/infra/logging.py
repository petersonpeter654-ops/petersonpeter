"""Structured logging.

Logs from a trading system are evidence. When a position sizes wrong or an
engine halts at 03:00, the log is the only record of what the system believed at
the time. That means every line needs machine-readable context — which engine,
which instrument, which signal — not prose with values interpolated into it.

So: ``structlog`` with key/value events. JSON in production for querying,
colourised console in development for reading.

Two guarantees enforced here:

**Secrets never reach a log sink.** A redaction processor scrubs known-sensitive
keys before rendering. Credentials leaking into logs was a real finding in the
previous system; a processor is the only place the fix cannot be forgotten.

**Timestamps are UTC ISO-8601.** Correlating a log line against a bar timestamp
or a broker fill report is impossible if the two disagree about timezone.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

__all__ = ["bind", "clear_context", "configure_logging", "get_logger"]

# Substrings that mark a value as sensitive. Matched case-insensitively against
# the *key*, so a key named "oanda_api_key" or "MT5_PASSWORD" is caught without
# needing an exhaustive list. Deliberately broad: a false positive costs one
# redacted debug line, a false negative leaks a live trading credential.
_SENSITIVE_KEY_MARKERS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "credential",
    "authorization",
    "auth_header",
    "private_key",
    "session_key",
    "refresh",
    "cookie",
)

_REDACTED = "***redacted***"


def _redact_sensitive(
    _logger: object,
    _method: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Replace values whose key looks sensitive.

    Runs before any renderer, so no sink — stdout, file, aggregator — ever sees
    the real value. Nested mappings are walked because adapters like to log a
    whole request payload in one go.
    """
    for key, value in list(event_dict.items()):
        lowered = key.lower()
        if any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS):
            event_dict[key] = _REDACTED
        elif isinstance(value, dict):
            event_dict[key] = _redact_mapping(value)
    return event_dict


def _redact_mapping(data: dict[str, Any], _depth: int = 0) -> dict[str, Any]:
    """Recursively redact a nested mapping.

    Depth is capped: deeply nested or self-referential structures should not
    turn a log call into a stack overflow.
    """
    if _depth > 4:
        return data
    result: dict[str, Any] = {}
    for key, value in data.items():
        lowered = str(key).lower()
        if any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS):
            result[key] = _REDACTED
        elif isinstance(value, dict):
            result[key] = _redact_mapping(value, _depth + 1)
        else:
            result[key] = value
    return result


def configure_logging(
    *,
    level: str = "INFO",
    json_output: bool = False,
    quiet_loggers: tuple[str, ...] = ("httpx", "httpcore", "asyncio", "aiosqlite"),
) -> None:
    """Configure structlog and the stdlib root logger.

    Call exactly once, at process start, before anything logs. Both entry points
    (``trader`` and ``web``) call it.

    Args:
        level: Minimum level name, e.g. ``"DEBUG"``, ``"INFO"``.
        json_output: Emit one JSON object per line. Use in production and in
            containers; the console renderer is for humans at a terminal.
        quiet_loggers: Third-party loggers pinned to WARNING. These are chatty
            at INFO and drown out our own events — httpx in particular logs
            every single request, and a data backfill makes thousands.
    """
    # getLevelNamesMapping() is the documented lookup (3.11+). Using getattr on
    # the logging module would happily resolve names like "logging.shutdown".
    level_names = logging.getLevelNamesMapping()
    try:
        numeric_level = level_names[level.upper()]
    except KeyError:
        known = ", ".join(sorted(level_names))
        raise ValueError(f"Invalid log level {level!r}; expected one of: {known}") from None

    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True, key="ts")

    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        timestamper,
        structlog.processors.StackInfoRenderer(),
        _redact_sensitive,
    ]

    renderer: structlog.typing.Processor
    if json_output:
        # format_exc_info turns exc_info into a string field. The console
        # renderer does its own prettier traceback formatting, so this is only
        # applied on the JSON path.
        shared_processors.append(structlog.processors.format_exc_info)
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Route stdlib logging (uvicorn, sqlalchemy, third-party libraries) through
    # the same processor chain, so every line in the output has one shape.
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(numeric_level)

    for name in quiet_loggers:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a logger bound to ``name``.

    Pass ``__name__`` from the calling module so the source is visible in every
    line without repeating it in the event.
    """
    return structlog.stdlib.get_logger(name)


def bind(**values: Any) -> None:
    """Bind context values onto every subsequent log line in this task.

    Context is stored in ``contextvars``, so it follows an ``await`` chain but
    does not leak between concurrently running engines — each engine task binds
    its own ``engine`` and ``mode`` once at startup and every line it emits
    thereafter carries them.
    """
    structlog.contextvars.bind_contextvars(**values)


def clear_context() -> None:
    """Drop all bound context values for the current task."""
    structlog.contextvars.clear_contextvars()

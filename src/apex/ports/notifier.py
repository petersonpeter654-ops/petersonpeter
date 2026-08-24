"""The notification contract.

Where the system tells a human something happened. For now the only
implementation writes to the database and the dashboard reads it; a Telegram or
email channel plugs in later without touching a caller, which is the reason this
is a port rather than a direct database write.

**Notifications must never block trading.** An implementation that raises on a
delivery failure can halt an engine over an unreachable message queue, which is
a strictly worse outcome than a missed notification. Implementations swallow
their own transport errors and log them; this contract's methods do not raise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Protocol, runtime_checkable

from apex.errors import DomainError
from apex.timeutil import ensure_utc

__all__ = ["Notification", "NotifierPort", "Severity"]


class Severity(StrEnum):
    """How much attention a notification demands.

    The distinction that matters is ``CRITICAL`` versus everything else:
    critical means trading has stopped or money is at risk right now, and it is
    the only level that should ever wake someone. Levels below it are read at
    leisure, and a system that marks routine events critical trains its operator
    to ignore the ones that are not.
    """

    INFO = "info"
    """Routine: a trade opened, a trade closed, an engine started."""
    WARNING = "warning"
    """Degraded but still trading: a stale feed, a rejected order, a retry."""
    CRITICAL = "critical"
    """Trading has halted, or state cannot be verified. Requires a human."""


@dataclass(frozen=True, slots=True)
class Notification:
    """A message for a human, with enough structure to be filtered and searched.

    Attributes:
        severity: How urgent.
        title: One line, scannable in a list.
        body: The detail.
        engine: Which engine produced it, if any. Lets the dashboard filter to
            one engine when three are running.
        symbol: Instrument concerned, if any.
        created_at: When it happened, from the injected clock.
        context: Structured extras for the dashboard — prices, quantities,
            identifiers. Values are stringified at the boundary, so this
            survives a JSON round trip without a custom encoder.
    """

    severity: Severity
    title: str
    body: str = ""
    engine: str = ""
    symbol: str = ""
    created_at: datetime | None = None
    context: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        title = str(self.title).strip()
        if not title:
            raise DomainError("notification needs a title")
        object.__setattr__(self, "title", title)
        if self.created_at is not None:
            object.__setattr__(
                self, "created_at", ensure_utc(self.created_at, field="created_at")
            )

    @property
    def requires_attention(self) -> bool:
        return self.severity is Severity.CRITICAL


@runtime_checkable
class NotifierPort(Protocol):
    """Delivers notifications to whatever channels are configured."""

    async def notify(self, notification: Notification) -> None:
        """Deliver one notification.

        Must not raise. A failed delivery is logged and dropped: an exception
        here would propagate into the engine loop and could halt trading over an
        unreachable message queue.
        """
        ...

    async def notify_many(self, notifications: list[Notification]) -> None:
        """Deliver a batch.

        Exists so an implementation can write a cycle's worth of events in one
        database round trip instead of one per event.
        """
        ...

    @property
    def name(self) -> str:
        """Short identifier for logs, e.g. ``"database"``."""
        ...

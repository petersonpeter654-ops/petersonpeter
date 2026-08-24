"""Event sources that need no network.

Two implementations, both deliberately simple.

:class:`StaticEventSource` holds a list loaded from configuration or a file. It
is what a backtest uses, and it is also a perfectly serviceable production
source for a system that trades a handful of instruments — the high-impact
calendar for a quarter is a few dozen rows, and typing them is faster than
integrating a vendor.

:class:`NoEvents` reports nothing, for markets that genuinely have no scheduled
releases. It exists as a named class rather than as ``None`` so that "crypto has
no economic calendar" is a stated decision in the wiring rather than a missing
argument nobody noticed.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from apex.domain.events import EconomicEvent
from apex.timeutil import ensure_utc

__all__ = ["NoEvents", "StaticEventSource"]


class StaticEventSource:
    """A fixed list of events, held in memory and searched directly."""

    name = "static"

    def __init__(self, events: Iterable[EconomicEvent] = ()) -> None:
        self._events = sorted(events, key=lambda event: event.at)

    def events_between(self, start: datetime, end: datetime) -> list[EconomicEvent]:
        first = ensure_utc(start, field="start")
        last = ensure_utc(end, field="end")
        return [event for event in self._events if first <= event.at < last]

    def __len__(self) -> int:
        return len(self._events)

    def __repr__(self) -> str:
        return f"StaticEventSource({len(self._events)} events)"


class NoEvents:
    """A source that reports nothing.

    For crypto, which trades continuously and has no scheduled releases in the
    sense this filter means. Named rather than implied: a system wired with
    ``None`` looks identical whether that was a decision or an oversight.
    """

    name = "none"

    def events_between(self, start: datetime, end: datetime) -> list[EconomicEvent]:
        del start, end
        return []

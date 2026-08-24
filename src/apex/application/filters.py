"""Pre-trade filters: reasons not to open, that are nothing to do with the setup.

The risk manager decides whether a trade fits the account. These decide whether
the *market* is somewhere a trade can be executed at all — which is a different
question, and one no amount of edge in the entry answers.

**Every filter here blocks opening and never blocks closing.** A blackout that
trapped a position through a news release would be the exact opposite of a
safeguard, and it is the sort of inversion that looks correct in a diff.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from apex.domain.events import EconomicEvent, EventImpact, EventWindow, affects
from apex.domain.instrument import Instrument
from apex.ports.events import EventSourcePort

__all__ = ["EventFilter", "FilterVerdict"]


@dataclass(frozen=True, slots=True)
class FilterVerdict:
    """Whether trading is allowed, and if not, why and until when.

    Carries ``clear_at`` so the dashboard can say "blocked for 40 more minutes"
    rather than "blocked", which is the difference between an operator waiting
    and an operator investigating.
    """

    allowed: bool
    reason: str = ""
    clear_at: datetime | None = None

    def __bool__(self) -> bool:
        return self.allowed

    def __str__(self) -> str:
        if self.allowed:
            return "allowed"
        if self.clear_at is not None:
            return f"blocked until {self.clear_at.isoformat()}: {self.reason}"
        return f"blocked: {self.reason}"


ALLOWED = FilterVerdict(allowed=True)


class EventFilter:
    """Blocks new positions around scheduled high-impact releases.

    Args:
        source: Where the calendar comes from.
        window: How long to stay out either side.
        minimum_impact: The level at and above which a release blocks trading.
            ``HIGH`` by default. Blocking on ``MEDIUM`` sounds prudent and in
            practice stops trading for most of a week — an economic calendar has
            dozens of medium-impact rows a day, and a filter that never lets
            anything through has the same effect as a broken engine.

    The lookahead window is bounded: the filter asks its source only for events
    near the moment in question, so a source backed by a vendor API makes small
    requests rather than pulling a quarter of history every cycle.
    """

    def __init__(
        self,
        source: EventSourcePort,
        *,
        window: EventWindow | None = None,
        minimum_impact: EventImpact = EventImpact.HIGH,
    ) -> None:
        self.source = source
        self.window = window or EventWindow()
        self.minimum_impact = minimum_impact

    def check(self, instrument: Instrument, moment: datetime) -> FilterVerdict:
        """Whether a new position may be opened in ``instrument`` at ``moment``."""
        blocking = self._blocking_event(instrument, moment)
        if blocking is None:
            return ALLOWED
        return FilterVerdict(
            allowed=False,
            reason=(
                f"{blocking.name} at {blocking.at.isoformat()} — spreads widen and "
                "stops do not fill where they are placed"
            ),
            clear_at=self.window.opens_at(blocking),
        )

    def _blocking_event(
        self, instrument: Instrument, moment: datetime
    ) -> EconomicEvent | None:
        # One search over a bounded span either side, rather than the whole
        # calendar. A vendor-backed source is charged per request.
        start = moment - self.window.after
        end = moment + self.window.before + timedelta(seconds=1)
        for event in self.source.events_between(start, end):
            if event.impact < self.minimum_impact:
                continue
            if not affects(event, instrument):
                continue
            if self.window.contains(moment, event):
                return event
        return None

    def next_clear_time(self, instrument: Instrument, moment: datetime) -> datetime | None:
        """When this instrument becomes tradable again, or ``None`` if it is now."""
        blocking = self._blocking_event(instrument, moment)
        return None if blocking is None else self.window.opens_at(blocking)

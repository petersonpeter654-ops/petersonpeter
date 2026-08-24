"""Scheduled events that move markets on a timetable.

A non-farm payrolls print, a rate decision, an earnings report: all known in
advance, all capable of moving a market several normal daily ranges in seconds.

**Why this is a hard filter rather than a scored component.** During a release
the spread widens by a multiple, the book empties, and a stop does not fill
where it was placed — it fills wherever there is size, which can be a long way
away. That is not extra risk to be weighed against a better setup; it is the
risk model being wrong. A position sized for a 30-pip stop that fills 90 pips
away has taken three times the intended loss, and no amount of edge in the
entry compensates for that.

The same logic makes the filter asymmetric: it blocks **opening**, never
closing. A blackout that trapped a position through a release would be the
opposite of a safeguard.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import IntEnum

from apex.domain.instrument import Instrument
from apex.errors import DomainError
from apex.timeutil import ensure_utc

__all__ = ["EconomicEvent", "EventImpact", "EventWindow", "affects"]


class EventImpact(IntEnum):
    """How much a release typically moves its market.

    An ``IntEnum`` so thresholds can be expressed as comparisons — a filter set
    to block ``HIGH`` and above is one ``>=``, and adding a level later does not
    require revisiting every comparison.
    """

    LOW = 1
    """Routine data. Rarely moves a major pair more than its usual bar."""
    MEDIUM = 2
    """Second-tier data. Can move a market on a surprise."""
    HIGH = 3
    """Payrolls, CPI, rate decisions. Moves a market several bars in seconds."""


@dataclass(frozen=True, slots=True)
class EconomicEvent:
    """One scheduled release.

    Args:
        name: What it is, as published.
        at: When it is due, in UTC. Scheduled times slip; a release that lands
            late still empties the book at its scheduled time, because everyone
            is waiting for it.
        impact: Expected market impact.
        currency: The currency affected, as a three-letter code. Empty means it
            affects everything — a broad risk event rather than one economy's
            data.
        symbols: Specific instruments affected, for events that are not currency
            wide. An earnings report affects one ticker; a rate decision affects
            every pair containing its currency.
    """

    name: str
    at: datetime
    impact: EventImpact = EventImpact.MEDIUM
    currency: str = ""
    symbols: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise DomainError("an economic event needs a name")
        object.__setattr__(self, "at", ensure_utc(self.at, field="event.at"))
        object.__setattr__(self, "currency", str(self.currency).strip().upper())
        object.__setattr__(
            self, "symbols", tuple(s.strip().upper() for s in self.symbols if s.strip())
        )

    def __str__(self) -> str:
        scope = self.currency or ",".join(self.symbols) or "global"
        return f"{self.name} ({scope}) at {self.at.isoformat()}"


@dataclass(frozen=True, slots=True)
class EventWindow:
    """How long to stay out around an event.

    Args:
        before: How early to stop opening. Liquidity thins ahead of a release as
            market makers step back, so the damage starts before the number
            does.
        after: How long to wait afterwards. Deliberately longer than ``before``
            by default: the first move is frequently reversed, and the spread
            takes minutes to come back rather than seconds.

    Raises:
        DomainError: if either side is negative.
    """

    before: timedelta = timedelta(minutes=30)
    after: timedelta = timedelta(minutes=60)

    def __post_init__(self) -> None:
        if self.before < timedelta(0) or self.after < timedelta(0):
            raise DomainError("event windows cannot extend backwards")

    def contains(self, moment: datetime, event: EconomicEvent) -> bool:
        """Whether ``moment`` falls inside the blackout around ``event``."""
        when = ensure_utc(moment, field="moment")
        return event.at - self.before <= when <= event.at + self.after

    def opens_at(self, event: EconomicEvent) -> datetime:
        """When trading may resume after ``event``."""
        return event.at + self.after


def affects(event: EconomicEvent, instrument: Instrument) -> bool:
    """Whether ``event`` is relevant to ``instrument``.

    Three ways an event can match, in order of specificity:

    * It names the symbol outright — an earnings report.
    * It names a currency the instrument is quoted in or denominated by. A US
      rate decision affects EUR_USD as surely as it affects USD_JPY, and a
      filter that only checked the base currency would let half of them through.
    * It names nothing, making it a broad risk event that affects everything.
    """
    if event.symbols:
        return instrument.symbol in event.symbols
    if not event.currency:
        return True
    return event.currency in (instrument.base_currency, instrument.quote_currency)

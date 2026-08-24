"""The trading calendar contract.

Answers "is this market open, and when does that change?" — for the FX week, the
NYSE session with its holidays and half-days, and crypto's absence of either.

**Why this is a port and not a utility.** Session boundaries are the difference
between a stop that protects a position and one that is unreachable for
fourteen hours. Getting NYSE right means a holiday table, half-days, DST
transitions on both sides of the Atlantic, and an early close the day after
Thanksgiving that is not derivable from any rule. That is data, it goes stale
annually, and it needs to be swappable and testable in isolation.

**Wall-clock time is legitimate here.** This is the one part of the system that
must reason in venue-local time: the NYSE opens at 09:30 America/New_York, which
is 14:30 UTC in January and 13:30 UTC in July. Implementations convert to UTC
before returning — every datetime crossing this boundary is UTC-normalised like
everywhere else.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from apex.domain.instrument import Instrument
from apex.errors import DomainError
from apex.timeutil import ensure_utc

__all__ = ["CalendarPort", "Session"]


@dataclass(frozen=True, slots=True)
class Session:
    """One continuous period during which an instrument trades.

    Attributes:
        opens_at: First tradeable instant, UTC.
        closes_at: Last tradeable instant, UTC. Exclusive.
        is_early_close: Whether this session ends before its usual time — the
            half-days around US holidays. Worth flagging separately because
            liquidity thins dramatically and a strategy sized for a full session
            is over-sized for this one.
    """

    opens_at: datetime
    closes_at: datetime
    is_early_close: bool = False

    def __post_init__(self) -> None:
        opens = ensure_utc(self.opens_at, field="opens_at")
        closes = ensure_utc(self.closes_at, field="closes_at")
        if closes <= opens:
            raise DomainError(
                f"session closes at {closes.isoformat()}, at or before it opens "
                f"at {opens.isoformat()}"
            )
        object.__setattr__(self, "opens_at", opens)
        object.__setattr__(self, "closes_at", closes)

    def contains(self, moment: datetime) -> bool:
        """Whether ``moment`` falls inside this session. Half-open interval."""
        instant = ensure_utc(moment, field="moment")
        return self.opens_at <= instant < self.closes_at

    @property
    def duration_seconds(self) -> float:
        return (self.closes_at - self.opens_at).total_seconds()


@runtime_checkable
class CalendarPort(Protocol):
    """Market hours for one asset class or venue."""

    def is_open(self, instrument: Instrument, moment: datetime) -> bool:
        """Whether ``instrument`` is tradeable at ``moment``.

        Checked before every order. Submitting into a closed market wastes the
        setup and, on venues that queue rather than reject, fills at the next
        open — a price with no relationship to the analysis that produced it.
        """
        ...

    def current_session(self, instrument: Instrument, moment: datetime) -> Session | None:
        """The session containing ``moment``, or ``None`` if the market is shut."""
        ...

    def next_open(self, instrument: Instrument, after: datetime) -> datetime | None:
        """When trading next begins, strictly after ``after``.

        ``None`` for an instrument that never closes. The engine sleeps until
        this rather than polling a closed market every fifteen seconds.
        """
        ...

    def next_close(self, instrument: Instrument, after: datetime) -> datetime | None:
        """When trading next ends, strictly after ``after``.

        ``None`` for an instrument that never closes. Drives the flat-by-close
        policy: a position that must not be held overnight needs to know how
        long it has, and needs to start closing before the last print rather
        than at it.
        """
        ...

    def seconds_until_close(self, instrument: Instrument, moment: datetime) -> float | None:
        """Seconds remaining in the current session.

        ``None`` when the market is closed or never closes. Entry filters use it
        to refuse setups too close to the bell — a trade with four minutes of
        session left cannot reach its target and can only be stopped out or
        flattened.
        """
        ...

    @property
    def name(self) -> str:
        """Short identifier, e.g. ``"nyse"``, ``"fx"``, ``"crypto"``."""
        ...

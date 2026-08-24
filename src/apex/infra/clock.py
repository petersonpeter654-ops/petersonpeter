"""Clock implementations: one for production, one for replay.

See :mod:`apex.ports.clock` for why every time-dependent component takes a clock
rather than reaching for the wall clock.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from apex.errors import DomainError
from apex.timeutil import ensure_utc

__all__ = ["LiveClock", "SimulatedClock"]


class LiveClock:
    """Wall-clock time and real waiting. Used in production.

    ``now()`` is monotonically non-decreasing even across an NTP step
    correction: the system clock can jump backwards, and a backwards jump would
    otherwise let a bar loop re-process a bar it has already handled, or make a
    freshness check pass on stale data. We clamp instead.
    """

    __slots__ = ("_last",)

    def __init__(self) -> None:
        self._last = datetime.now(UTC)

    def now(self) -> datetime:
        current = datetime.now(UTC)
        if current < self._last:
            # System clock stepped backwards. Hold the previous reading rather
            # than travelling back in time.
            return self._last
        self._last = current
        return current

    async def sleep(self, seconds: float) -> None:
        # asyncio.sleep(<=0) still yields to the loop, which is what we want:
        # a tight loop of zero-duration waits must not starve sibling tasks.
        await asyncio.sleep(max(0.0, seconds))

    async def sleep_until(self, when: datetime) -> None:
        when = ensure_utc(when, field="when")
        await self.sleep((when - self.now()).total_seconds())


class SimulatedClock:
    """Virtual time that advances only when told. Used in backtests.

    Time never passes on its own. :meth:`sleep` and :meth:`sleep_until` jump the
    clock forward and return immediately, so a replay of five years of bars runs
    at CPU speed while the code under test believes it waited.

    Both sleep methods yield to the event loop exactly once. Without that, an
    engine loop containing only simulated sleeps would never give sibling tasks
    (a progress reporter, a cancellation check) a chance to run, and a
    long backtest would become uninterruptible.
    """

    __slots__ = ("_now",)

    def __init__(self, start: datetime) -> None:
        """Create a clock positioned at ``start``.

        Args:
            start: Initial instant. Must be timezone-aware.

        Raises:
            DomainError: if ``start`` is timezone-naive.
        """
        self._now = ensure_utc(start, field="start")

    def now(self) -> datetime:
        return self._now

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self._now += timedelta(seconds=seconds)
        await asyncio.sleep(0)

    async def sleep_until(self, when: datetime) -> None:
        when = ensure_utc(when, field="when")
        if when > self._now:
            self._now = when
        await asyncio.sleep(0)

    # ── Backtest driver control surface ──────────────────────────────────
    # These are deliberately absent from the Clock protocol. Only the replay
    # driver advances time explicitly; strategy and engine code must never be
    # able to move the clock, or it could skip past its own deadlines.

    def advance_to(self, when: datetime) -> None:
        """Jump the clock forward to ``when``.

        Args:
            when: Target instant, timezone-aware.

        Raises:
            DomainError: if ``when`` precedes the current simulated time.
                Backwards movement means the replay is feeding bars out of
                order, which silently invalidates the run.
        """
        when = ensure_utc(when, field="when")
        if when < self._now:
            raise DomainError(
                f"SimulatedClock cannot move backwards: at {self._now.isoformat()}, "
                f"asked for {when.isoformat()}. Bars are being replayed out of order."
            )
        self._now = when

    def advance_by(self, delta: timedelta) -> None:
        """Move the clock forward by ``delta``.

        Raises:
            DomainError: if ``delta`` is negative.
        """
        if delta < timedelta(0):
            raise DomainError(f"SimulatedClock cannot move backwards: {delta!r}")
        self._now += delta

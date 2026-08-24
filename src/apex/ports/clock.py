"""The clock port.

Nothing in this system calls :func:`datetime.now` or :func:`asyncio.sleep`
directly. Everything that needs the time or needs to wait asks an injected
:class:`Clock`.

That single rule is what makes backtest/live parity achievable. In production a
:class:`~apex.infra.clock.LiveClock` returns wall-clock time and genuinely
sleeps; in a backtest a :class:`~apex.infra.clock.SimulatedClock` returns the
timestamp of the bar being replayed and "sleeps" by advancing instantly. The
engine, the strategies, the risk manager and the trade manager cannot tell the
difference, so the code that decides in a backtest is byte-for-byte the code
that decides with real money.

The moment one module reaches for the wall clock, that guarantee is gone and
every backtest result becomes untrustworthy — silently, because the backtest
will still run and still produce a number.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

__all__ = ["Clock"]


@runtime_checkable
class Clock(Protocol):
    """A source of time and of waiting.

    Implementations must guarantee:

    * :meth:`now` returns a timezone-aware datetime in UTC — always.
    * :meth:`now` is monotonically non-decreasing within a single process.
    * Waiting for a non-positive duration returns promptly rather than raising.
    """

    def now(self) -> datetime:
        """Return the current instant as an aware UTC datetime."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Wait for ``seconds``.

        Durations of zero or less return immediately. Implementations should
        still yield control to the event loop so a zero-duration sleep inside a
        loop cannot starve other tasks.
        """
        ...

    async def sleep_until(self, when: datetime) -> None:
        """Wait until ``when``.

        Returns immediately if ``when`` is already in the past. Prefer this over
        computing a duration yourself: it keeps the deadline authoritative, so
        repeated scheduling cannot accumulate drift.
        """
        ...

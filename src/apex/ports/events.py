"""The scheduled-events contract.

Where the calendar of releases comes from differs by deployment — a vendor API
in production, a checked-in file in a backtest, nothing at all for crypto. All
three satisfy this, so the filter above them does not change.

**Backtests need this more than production does.** A backtest run without an
event calendar systematically overstates results: it fills every stop at its
exact price, including the ones that in reality filled sixty pips away during a
payrolls print. That is not a small correction — it is concentrated in the worst
trades, which is where a strategy's real distribution lives.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from apex.domain.events import EconomicEvent

__all__ = ["EventSourcePort"]


@runtime_checkable
class EventSourcePort(Protocol):
    """Supplies scheduled economic and corporate events."""

    def events_between(self, start: datetime, end: datetime) -> list[EconomicEvent]:
        """Events scheduled in ``[start, end)``, in chronological order.

        Half-open so consecutive windows tile without double-counting a release
        on the boundary.

        Must not raise on an empty range — a quiet week is a normal answer, and
        a source that raises would halt trading on it.
        """
        ...

    @property
    def name(self) -> str:
        """Short identifier for logs, e.g. ``"static"``."""
        ...

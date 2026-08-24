"""The market data contract.

Two methods carry the whole design, and the split between them is the point.

:meth:`MarketDataPort.history` takes an explicit time range and is what a
backtest calls. :meth:`MarketDataPort.recent` takes a count and is what a live
engine calls. Both return the same :class:`~apex.domain.bar.BarSeries`, so the
code that consumes bars cannot tell which one produced them.

**Implementations must return only closed bars.** The forming bar is excluded,
always. Vendors are inconsistent here — several append a partial candle to the
end of the response — and a partial candle read as complete is lookahead of the
worst kind, because its high and low keep moving after the decision was made.
:class:`~apex.domain.market.MarketView` will reject one, but by then the adapter
has already lied and the error surfaces far from its cause.

**Requested and returned ranges will differ, legitimately.** Markets close.
Asking for 200 M5 bars on a Sunday returns Friday's. Callers must check what
they got via :meth:`~apex.domain.bar.BarSeries.require` rather than assuming
they got what they asked for.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from apex.domain.bar import BarSeries, Quote
from apex.domain.instrument import Instrument
from apex.domain.types import Timeframe

__all__ = ["MarketDataPort"]


@runtime_checkable
class MarketDataPort(Protocol):
    """Historical bars and current quotes for one venue."""

    async def recent(
        self,
        instrument: Instrument,
        timeframe: Timeframe,
        count: int,
    ) -> BarSeries:
        """The most recent ``count`` **closed** bars.

        The live engine's call. May return fewer than requested when the
        instrument is newly listed or the market has been closed; the caller
        decides whether that is enough.

        Raises:
            DataUnavailableError: on a transient fetch failure — retryable.
            StaleDataError: when the newest bar is too old to act on. Not
                retryable: the correct response is to stop trading the affected
                instrument, not to ask again immediately.
        """
        ...

    async def history(
        self,
        instrument: Instrument,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> BarSeries:
        """Closed bars whose open falls in ``[start, end)``.

        The backtest's call, and the one used to warm a live engine at startup.
        Half-open by convention so that consecutive ranges tile without
        overlapping — the alternative is a duplicated bar at every boundary,
        which :class:`~apex.domain.bar.BarSeries` will reject and which a naive
        merge would not.

        Implementations must page transparently. A year of M5 data is far more
        than any venue returns in one response, and paging logic in the caller
        would be duplicated three times over.
        """
        ...

    async def quote(self, instrument: Instrument) -> Quote:
        """The current two-sided price.

        Needed because bars say what happened and quotes say what is tradeable.
        Entry pricing and spread checks both depend on it.

        Raises:
            DataUnavailableError: if no quote is currently available, e.g. the
                market is closed. Callers must not substitute a bar close — a
                close carries no spread, and pricing an entry from it
                understates cost on every trade.
        """
        ...

    async def latest_bar_time(
        self, instrument: Instrument, timeframe: Timeframe
    ) -> datetime | None:
        """Open time of the newest closed bar, without fetching the bars.

        A cheap freshness probe for the health monitor, which needs to know
        whether a feed has stalled but does not need the prices. ``None`` when
        the instrument has no data at all.
        """
        ...

    @property
    def name(self) -> str:
        """Short identifier for logs, e.g. ``"oanda"``."""
        ...

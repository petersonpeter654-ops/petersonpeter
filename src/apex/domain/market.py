"""The point-in-time window a strategy is allowed to see.

**A strategy never receives a data source. It receives a
:class:`MarketView`, which physically cannot contain a bar that has not closed
yet.**

This is the difference between a backtest that means something and one that does
not. Lookahead bias — letting a decision at 10:00 depend on data from 10:05 — is
the defect that produces beautiful equity curves and losing accounts. It is also
extremely easy to introduce: one off-by-one index, one ``series[-1]`` that
happens to be the forming bar, one indicator computed over the whole history and
then sampled at a past date.

The usual defence is care. Care is not sufficient, because the failure is
silent: nothing crashes, no test fails, the number just becomes fiction.

So the defence here is construction. A ``MarketView`` is built for a specific
``as_of`` instant and validates on construction that every bar it holds closed at
or before that instant. A strategy given a view has no route to later data,
because later data is not in the object. The same view type is used in live
trading — where ``as_of`` is the clock's ``now`` — so the two paths run
identical code.

The invariant is checked, not assumed: :meth:`MarketView.at` truncates, and
:class:`MarketView` itself raises :class:`~apex.errors.LookaheadError` if handed
anything later.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
from decimal import Decimal
from types import MappingProxyType

from apex.domain.bar import Bar, BarSeries, Quote
from apex.domain.instrument import Instrument
from apex.domain.types import Timeframe
from apex.errors import InsufficientDataError, LookaheadError
from apex.timeutil import ensure_utc

__all__ = ["MarketView"]


class MarketView:
    """Everything a strategy may know about one instrument at one instant.

    Immutable. Constructed once per decision, per instrument, by the engine.

    Attributes:
        instrument: The instrument being evaluated.
        as_of: The decision instant. Nothing in this view postdates it.
        quote: The current tradeable two-sided price, when one is available.
            ``None`` during a bar-only backtest, where entries are modelled from
            bar prices plus an explicit spread assumption.
    """

    __slots__ = ("_series", "as_of", "instrument", "quote")

    def __init__(
        self,
        instrument: Instrument,
        as_of: datetime,
        series: Mapping[Timeframe, BarSeries],
        quote: Quote | None = None,
    ) -> None:
        self.instrument = instrument
        self.as_of = ensure_utc(as_of, field="as_of")

        validated: dict[Timeframe, BarSeries] = {}
        for timeframe, bars in series.items():
            if bars.timeframe is not timeframe:
                raise LookaheadError(
                    f"{instrument.symbol} view maps {timeframe} to a "
                    f"{bars.timeframe} series"
                )
            if bars.symbol != instrument.symbol:
                raise LookaheadError(
                    f"{instrument.symbol} view contains a series for {bars.symbol}"
                )
            if len(bars) and bars.last.end_time > self.as_of:
                # The forming bar. Its close has not happened yet, and a
                # strategy reading it is reading the future.
                raise LookaheadError(
                    f"{instrument.symbol} {timeframe} view as of "
                    f"{self.as_of.isoformat()} contains a bar closing at "
                    f"{bars.last.end_time.isoformat()}, which has not happened yet. "
                    "Every result produced from this view is invalid — fix the "
                    "caller to truncate with MarketView.at()."
                )
            validated[timeframe] = bars

        if quote is not None and quote.timestamp > self.as_of:
            raise LookaheadError(
                f"{instrument.symbol} quote is stamped {quote.timestamp.isoformat()}, "
                f"after the decision instant {self.as_of.isoformat()}"
            )
        if quote is not None and quote.symbol != instrument.symbol:
            raise LookaheadError(
                f"{instrument.symbol} view carries a quote for {quote.symbol}"
            )

        self.quote = quote
        self._series: Mapping[Timeframe, BarSeries] = MappingProxyType(validated)

    @classmethod
    def at(
        cls,
        instrument: Instrument,
        as_of: datetime,
        series: Mapping[Timeframe, BarSeries],
        quote: Quote | None = None,
    ) -> MarketView:
        """Build a view by truncating each series to what had closed by ``as_of``.

        The normal constructor for both backtest and live use. Pass full
        histories; this discards anything that had not finished. A bar closing
        exactly at ``as_of`` is *included* — at 10:05 the 10:00 M5 bar is
        complete and is legitimate input.

        A quote later than ``as_of`` is dropped rather than raising: quote and
        bar feeds arrive independently, and a slightly-ahead quote is a normal
        race, not a bug.
        """
        cutoff = ensure_utc(as_of, field="as_of")
        truncated = {tf: bars.until(cutoff, inclusive=True) for tf, bars in series.items()}
        usable_quote = quote if quote is not None and quote.timestamp <= cutoff else None
        return cls(instrument, cutoff, truncated, usable_quote)

    # ── Access ──────────────────────────────────────────────────────────────

    @property
    def symbol(self) -> str:
        return self.instrument.symbol

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        """Available timeframes, shortest first."""
        return tuple(sorted(self._series, key=lambda tf: tf.rank))

    def has(self, timeframe: Timeframe) -> bool:
        return timeframe in self._series and bool(self._series[timeframe])

    def bars(self, timeframe: Timeframe) -> BarSeries:
        """Closed bars for ``timeframe``.

        Raises:
            InsufficientDataError: if the engine did not load this timeframe.
                That is a configuration mismatch between what a strategy
                declares it needs and what was fetched, and it should surface
                loudly at warmup rather than as an empty result later.
        """
        bars = self._series.get(timeframe)
        if bars is None:
            available = ", ".join(tf.value for tf in self.timeframes) or "none"
            raise InsufficientDataError(
                f"{self.symbol} view has no {timeframe} data (available: {available}). "
                "Declare this timeframe in the strategy's requirements so the "
                "engine loads it."
            )
        return bars

    def require(self, timeframe: Timeframe, count: int) -> BarSeries:
        """The last ``count`` closed bars, or raise if there are not that many.

        The standard warmup guard. Returning a short series instead would let an
        indicator compute a value from too little history — a 200-period EMA
        seeded on 30 bars is not a 200-period EMA, and it is not marked as
        different anywhere downstream.
        """
        return self.bars(timeframe).require(count)

    def last_bar(self, timeframe: Timeframe) -> Bar:
        """The most recently *closed* bar on ``timeframe``."""
        return self.bars(timeframe).last

    def last_close(self, timeframe: Timeframe) -> Decimal:
        return self.last_bar(timeframe).close

    @property
    def reference_price(self) -> Decimal:
        """The best available estimate of current price.

        The live quote mid when there is one, otherwise the close of the
        shortest available timeframe. Used for staleness checks, exposure
        valuation and display.

        **Not for filling orders.** Executions trade a side of the book; see
        :meth:`Quote.price_for`. Sizing a fill from the mid understates cost by
        half the spread on every single trade.
        """
        if self.quote is not None:
            return self.quote.mid
        for timeframe in self.timeframes:
            bars = self._series[timeframe]
            if bars:
                return bars.last.close
        raise InsufficientDataError(f"{self.symbol} view has no price data at all")

    def age(self, timeframe: Timeframe) -> timedelta:
        """How long ago the last bar on ``timeframe`` closed.

        Zero when the bar closed exactly at ``as_of``. A value materially larger
        than one bar interval means the feed is behind, and acting on stale data
        is worse than not acting.
        """
        return self.as_of - self.last_bar(timeframe).end_time

    def is_stale(self, timeframe: Timeframe, *, max_intervals: float = 2.0) -> bool:
        """Whether the newest bar is older than ``max_intervals`` bar widths.

        Two intervals of slack by default: one bar can legitimately be absent
        because a thin instrument printed no ticks, but two consecutive misses
        is a feed problem.

        Note this measures *elapsed* time, so it reports stale across every
        weekend and holiday. Callers combine it with a trading calendar; it is
        deliberately not calendar-aware, because the domain has no calendar.
        """
        return self.age(timeframe) > timeframe.duration * max_intervals

    def __repr__(self) -> str:
        parts = ", ".join(f"{tf.value}:{len(self._series[tf])}" for tf in self.timeframes)
        return f"MarketView({self.symbol} @ {self.as_of.isoformat()} [{parts}])"

"""A market data feed that replays history against a simulated clock.

This is the single most dangerous adapter in the system, because it is the one
place where a backtest could see the future and nothing would complain. Its
whole job is to hold a complete history and hand back only the part that had
already happened.

The guard is not a convention. Every read goes through
:meth:`~apex.domain.bar.BarSeries.until`, which keeps a bar only if its *close*
is at or before the clock — an interval still in progress contains prices that
have not happened yet. That method is the same one
:meth:`~apex.domain.market.MarketView.at` uses, and it is tested independently.

The feed satisfies :class:`~apex.ports.market_data.MarketDataPort` exactly, so
the engine cannot tell it from a live feed. That is what makes the backtest
evidence about the live system rather than about a different program.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from decimal import Decimal

from apex.domain.bar import Bar, BarSeries, Quote
from apex.domain.instrument import Instrument
from apex.domain.types import Timeframe
from apex.errors import DataUnavailableError, DomainError
from apex.ports.clock import Clock

__all__ = ["ReplayFeed", "resample"]


def resample(series: BarSeries, target: Timeframe) -> BarSeries:
    """Aggregate bars up to a longer timeframe.

    Args:
        series: Source bars, oldest first.
        target: The timeframe to build. Must be longer than the source's.

    Returns:
        Aggregated bars, each stamped with the **open** time of its bucket, and
        each covering a complete bucket. Partial buckets at the end are dropped:
        an H4 bar built from three H1 bars is not an H4 bar, and a strategy
        reading it would be acting on an interval that has not closed.

    Raises:
        DomainError: if ``target`` is not longer than the source timeframe, or
            if the source does not divide evenly into it.

    Note:
        Bucketing uses :meth:`~apex.domain.types.Timeframe.floor`, so H4 buckets
        anchor to UTC midnight. Venues that anchor elsewhere — OANDA's H4
        defaults to 17:00 New York — produce a genuinely different set of bars
        under the same name. Resample from M1 or M5, or request the venue's own
        aligned candles; do not mix the two.
    """
    if target.seconds <= series.timeframe.seconds:
        raise DomainError(
            f"cannot resample {series.timeframe} into {target}; the target must be "
            "longer than the source"
        )
    if target.seconds % series.timeframe.seconds:
        raise DomainError(
            f"{series.timeframe} does not divide evenly into {target}; the "
            "resulting bars would cover inconsistent intervals"
        )

    buckets: dict[datetime, list[Bar]] = {}
    for bar in series:
        buckets.setdefault(target.floor(bar.timestamp), []).append(bar)

    # A bucket is judged by whether its INTERVAL has elapsed, not by how many
    # bars the venue published inside it. Requiring a full count instead meant
    # a D1 bar needed exactly 24 H1 bars, and almost nothing trades 24 hours:
    # gold breaks for an hour a day, equities trade six and a half. Every D1
    # bucket therefore failed the count, `resample` returned an EMPTY series,
    # and every strategy declaring a daily timeframe read nothing and found no
    # setups — indistinguishable, in a backtest report, from a strategy with no
    # edge. Only crypto escaped it, by trading around the clock.
    #
    # Two buckets are still dropped, for the reason the count was guarding:
    # the first if history begins part-way into it, and the last if it has not
    # finished. Both would misstate their range; a short session would not.
    ordered = sorted(buckets)
    last_seen = series.last.timestamp + series.timeframe.duration
    aggregated: list[Bar] = []
    for index, opens_at in enumerate(ordered):
        group = buckets[opens_at]
        if index == 0 and group[0].timestamp != opens_at:
            continue
        if opens_at + target.duration > last_seen:
            continue
        aggregated.append(
            Bar(
                timestamp=opens_at,
                timeframe=target,
                open=group[0].open,
                high=max(bar.high for bar in group),
                low=min(bar.low for bar in group),
                close=group[-1].close,
                volume=sum((bar.volume for bar in group), Decimal(0)),
            )
        )
    return BarSeries(series.symbol, target, aggregated)


class ReplayFeed:
    """Serves stored history, truncated to what the clock says has happened.

    Args:
        history: Bars per symbol per timeframe. The full range the backtest will
            cover, loaded once.
        clock: The simulated clock the runner advances. Shared with the engine
            and the broker so all three agree what time it is.
        spread: Half-width used to synthesise a quote from the last close, in
            price units. Backtests rarely have tick data; a synthetic quote is
            honest as long as it is not narrower than the fill model's spread.

    Raises:
        DomainError: if a series is filed under a symbol or timeframe it does
            not match. That mismatch would serve one instrument's bars as
            another's, which is undetectable downstream.
    """

    name = "replay"

    def __init__(
        self,
        history: Mapping[str, Mapping[Timeframe, BarSeries]],
        clock: Clock,
        *,
        spread: Decimal = Decimal(0),
    ) -> None:
        self._history: dict[str, dict[Timeframe, BarSeries]] = {}
        for symbol, by_timeframe in history.items():
            key = symbol.strip().upper()
            for timeframe, series in by_timeframe.items():
                if series.symbol != key:
                    raise DomainError(
                        f"series for {series.symbol} is filed under {key}; one "
                        "instrument's bars would be served as another's"
                    )
                if series.timeframe is not timeframe:
                    raise DomainError(
                        f"{key} series of {series.timeframe} is filed under {timeframe}"
                    )
            self._history[key] = dict(by_timeframe)
        self.clock = clock
        self.spread = spread
        # Built lazily per timeframe. A linear scan per step would make the
        # runner quadratic in bar count, which is invisible on a month of data
        # and unusable on a decade of it.
        self._index: dict[Timeframe, dict[datetime, dict[str, Bar]]] = {}

    # ── Port ────────────────────────────────────────────────────────────────

    async def recent(
        self, instrument: Instrument, timeframe: Timeframe, count: int
    ) -> BarSeries:
        return self._visible(instrument.symbol, timeframe).tail(count)

    async def history(
        self, instrument: Instrument, timeframe: Timeframe, start: datetime, end: datetime
    ) -> BarSeries:
        visible = self._visible(instrument.symbol, timeframe)
        kept = [bar for bar in visible if start <= bar.timestamp < end]
        return BarSeries(instrument.symbol, timeframe, kept)

    async def quote(self, instrument: Instrument) -> Quote:
        """A synthetic quote around the most recent close.

        Backtests almost never have tick data. Building the quote from the last
        *closed* bar keeps the point-in-time guarantee, and the resulting quote
        is stamped with that bar's close time rather than "now" — so anything
        checking staleness sees the truth.
        """
        series = self._shortest(instrument.symbol)
        if not series:
            raise DataUnavailableError(
                f"no visible bars for {instrument.symbol} at {self.clock.now().isoformat()}"
            )
        last = series.last
        half = self.spread / 2
        return Quote(
            symbol=instrument.symbol,
            timestamp=last.end_time,
            bid=last.close - half,
            ask=last.close + half,
        )

    async def latest_bar_time(
        self, instrument: Instrument, timeframe: Timeframe
    ) -> datetime | None:
        visible = self._visible(instrument.symbol, timeframe)
        return visible.last.timestamp if visible else None

    # ── Internals ───────────────────────────────────────────────────────────

    def _visible(self, symbol: str, timeframe: Timeframe) -> BarSeries:
        """Bars whose interval had closed by the current clock reading.

        The lookahead guard, and the only path to stored data in this class.
        """
        key = symbol.strip().upper()
        by_timeframe = self._history.get(key)
        if by_timeframe is None or timeframe not in by_timeframe:
            raise DataUnavailableError(
                f"no {timeframe} history loaded for {key}; a backtest cannot "
                "fabricate a timeframe it was not given"
            )
        return by_timeframe[timeframe].until(self.clock.now(), inclusive=True)

    def _shortest(self, symbol: str) -> BarSeries:
        by_timeframe = self._history.get(symbol.strip().upper(), {})
        if not by_timeframe:
            raise DataUnavailableError(f"no history loaded for {symbol}")
        timeframe = min(by_timeframe, key=lambda tf: tf.rank)
        return self._visible(symbol, timeframe)

    # ── Runner support ──────────────────────────────────────────────────────

    def timeline(self, timeframe: Timeframe) -> list[datetime]:
        """Every bar open time across all symbols at ``timeframe``, in order.

        The clock the runner steps through. Built from the union rather than one
        symbol's bars, because instruments do not share a trading calendar and
        driving off a single symbol would skip every bar that printed while it
        was closed.
        """
        moments: set[datetime] = set()
        for by_timeframe in self._history.values():
            series = by_timeframe.get(timeframe)
            if series is not None:
                moments.update(bar.timestamp for bar in series)
        return sorted(moments)

    def bars_at(self, moment: datetime, timeframe: Timeframe) -> dict[str, Bar]:
        """The bar opening exactly at ``moment``, per symbol.

        Reads stored history directly rather than going through the clock guard,
        because the runner uses this to *drive* the clock — it is the one caller
        that legitimately knows what happens next.
        """
        index = self._index.get(timeframe)
        if index is None:
            index = {}
            for symbol, by_timeframe in self._history.items():
                series = by_timeframe.get(timeframe)
                if series is None:
                    continue
                for bar in series:
                    index.setdefault(bar.timestamp, {})[symbol] = bar
            self._index[timeframe] = index
        return dict(index.get(moment, {}))

    def symbols(self) -> Iterable[str]:
        return self._history.keys()

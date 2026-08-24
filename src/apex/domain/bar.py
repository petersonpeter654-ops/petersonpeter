"""Price bars, quotes and bar series.

**A bar's timestamp is its open time, and a bar covers ``[open, open + duration)``.**

That sentence is the whole contract, and it is worth stating loudly because
vendors disagree about it. Some stamp candles with the close time. If a
close-stamped feed is read as open-stamped, every bar in the series is shifted
forward by one interval, and the resulting backtest is reading the future: the
"10:00 bar" it makes decisions on actually contains 10:00-10:05 price action.
The backtest still runs, still produces a plausible equity curve, and is
entirely fictional.

Two defences are built in. :class:`Bar` requires its timestamp to sit exactly on
a timeframe boundary, which catches close-stamping on any interval where close
times are not also open times. And :class:`BarSeries` refuses out-of-order or
duplicate timestamps, which catches a merge of two overlapping fetches — the
other common way a series quietly stops meaning what it says.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Final, overload

from apex.domain.money import to_decimal
from apex.domain.types import Direction, Timeframe
from apex.errors import DomainError, InsufficientDataError
from apex.timeutil import ensure_utc

__all__ = ["Bar", "BarSeries", "Quote"]

_THREE: Final = Decimal(3)
_FOUR: Final = Decimal(4)
_TWO: Final = Decimal(2)


@dataclass(frozen=True, slots=True)
class Bar:
    """One OHLCV candle.

    Attributes:
        timestamp: Bar **open** time, timezone-aware UTC, exactly on a
            ``timeframe`` boundary.
        timeframe: The interval this bar covers.
        open: First traded price in the interval.
        high: Highest traded price.
        low: Lowest traded price.
        close: Last traded price.
        volume: Units traded. For spot forex most feeds report tick count
            rather than notional volume — it is a proxy for activity, not for
            money, and volume-weighted logic should not be applied to it.
    """

    timestamp: datetime
    timeframe: Timeframe
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal = Decimal(0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", ensure_utc(self.timestamp, field="bar timestamp"))

        for name in ("open", "high", "low", "close"):
            value = to_decimal(getattr(self, name), field=f"bar.{name}")
            if value <= 0:
                raise DomainError(
                    f"bar.{name} must be positive, got {value} at "
                    f"{self.timestamp.isoformat()}. A non-positive price is a "
                    "feed error, not a market condition."
                )
            object.__setattr__(self, name, value)

        volume = to_decimal(self.volume, field="bar.volume")
        if volume < 0:
            raise DomainError(f"bar.volume must not be negative, got {volume}")
        object.__setattr__(self, "volume", volume)

        # An OHLC set that fails these is internally inconsistent, which means
        # the feed misaligned its fields or interpolated a missing bar. Either
        # way, indicators computed on it are meaningless.
        if self.high < self.low:
            raise DomainError(
                f"bar high ({self.high}) is below low ({self.low}) at "
                f"{self.timestamp.isoformat()}"
            )
        if not (self.low <= self.open <= self.high):
            raise DomainError(
                f"bar open ({self.open}) is outside [{self.low}, {self.high}] at "
                f"{self.timestamp.isoformat()}"
            )
        if not (self.low <= self.close <= self.high):
            raise DomainError(
                f"bar close ({self.close}) is outside [{self.low}, {self.high}] at "
                f"{self.timestamp.isoformat()}"
            )

        aligned = self.timeframe.floor(self.timestamp)
        if aligned != self.timestamp:
            raise DomainError(
                f"{self.timeframe} bar is stamped {self.timestamp.isoformat()} but the "
                f"interval opens at {aligned.isoformat()}. A feed that stamps bars with "
                "their close time shifts every bar forward by one interval; correct the "
                "adapter rather than relaxing this check."
            )

    @property
    def end_time(self) -> datetime:
        """The instant this bar closes. Exclusive: the bar covers up to, not including, this."""
        return self.timestamp + self.timeframe.duration

    @property
    def range(self) -> Decimal:
        """High minus low."""
        return self.high - self.low

    @property
    def body(self) -> Decimal:
        """Signed close minus open."""
        return self.close - self.open

    @property
    def body_size(self) -> Decimal:
        return abs(self.close - self.open)

    @property
    def upper_wick(self) -> Decimal:
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> Decimal:
        return min(self.open, self.close) - self.low

    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    @property
    def direction(self) -> Direction | None:
        """Direction of the bar's body, or ``None`` for a doji."""
        if self.close > self.open:
            return Direction.LONG
        if self.close < self.open:
            return Direction.SHORT
        return None

    @property
    def midpoint(self) -> Decimal:
        """``(high + low) / 2``."""
        return (self.high + self.low) / _TWO

    @property
    def typical_price(self) -> Decimal:
        """``(high + low + close) / 3``. The standard input to VWAP and CCI."""
        return (self.high + self.low + self.close) / _THREE

    @property
    def weighted_close(self) -> Decimal:
        """``(high + low + 2 * close) / 4``. Weights the close, which carries
        the most information about where the interval settled."""
        return (self.high + self.low + self.close + self.close) / _FOUR

    def true_range(self, previous: Bar | None = None) -> Decimal:
        """True range, the input to ATR.

        With no previous bar this is the plain high-low range. With one, it also
        accounts for a gap: a stock that closes at 100 and opens at 95 has a
        true range spanning the gap even though it never traded between the two.
        Ignoring that understates volatility exactly where volatility is
        largest, which produces stops far too tight for the instrument.
        """
        if previous is None:
            return self.range
        prior_close = previous.close
        return max(
            self.high - self.low,
            abs(self.high - prior_close),
            abs(self.low - prior_close),
        )

    def gap_from(self, previous: Bar) -> Decimal:
        """Signed difference between this bar's open and the previous close.

        Positive is a gap up. Non-zero means price moved while the market was
        closed, so any stop sitting inside the gap did not fill at its price.
        """
        return self.open - previous.close

    def contains(self, price: Decimal) -> bool:
        """Whether ``price`` traded within this bar.

        The fill test for a resting stop or limit during a backtest — with the
        caveat that a bar says price *visited* a level, not in what order. A bar
        that touches both a stop and a target is ambiguous, and the fill model
        must resolve it pessimistically rather than guessing.
        """
        return self.low <= price <= self.high

    def __str__(self) -> str:
        return (
            f"{self.timestamp.isoformat()} {self.timeframe} "
            f"O{self.open} H{self.high} L{self.low} C{self.close}"
        )


@dataclass(frozen=True, slots=True)
class Quote:
    """A two-sided price at an instant.

    Bars say what happened; quotes say what is tradeable now. Entry decisions
    need both — a signal derived from bar closes is priced at the current ask
    for a buy, and the difference between the two is the first cost the trade
    pays.
    """

    symbol: str
    timestamp: datetime
    bid: Decimal
    ask: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", str(self.symbol).strip().upper())
        object.__setattr__(self, "timestamp", ensure_utc(self.timestamp, field="quote timestamp"))
        bid = to_decimal(self.bid, field="quote.bid")
        ask = to_decimal(self.ask, field="quote.ask")
        if bid <= 0 or ask <= 0:
            raise DomainError(f"quote prices must be positive, got bid={bid} ask={ask}")
        if ask < bid:
            # Feeds do momentarily cross during news, but a crossed quote is not
            # tradeable, and sizing off a negative spread produces nonsense.
            # The adapter should wait for the next tick.
            raise DomainError(
                f"crossed quote for {self.symbol}: bid {bid} exceeds ask {ask}. "
                "This is not tradeable; skip the tick rather than acting on it."
            )
        object.__setattr__(self, "bid", bid)
        object.__setattr__(self, "ask", ask)

    @property
    def mid(self) -> Decimal:
        return (self.bid + self.ask) / _TWO

    @property
    def spread(self) -> Decimal:
        return self.ask - self.bid

    def price_for(self, direction: Direction, *, opening: bool) -> Decimal:
        """The side of the book this action actually trades against.

        Opening a long buys at the ask; closing it sells at the bid. Using the
        mid for both makes every backtest pay half the spread instead of all of
        it, which on a high-frequency strategy is the entire edge.
        """
        if opening:
            return self.ask if direction is Direction.LONG else self.bid
        return self.bid if direction is Direction.LONG else self.ask


class BarSeries:
    """An ordered, gapless-in-index run of bars for one instrument and timeframe.

    Immutable once constructed. Strictly ascending timestamps with no
    duplicates — a duplicate is the signature of two overlapping fetches merged
    without deduplication, which double-counts a bar in every indicator that
    reads the series.

    Missing intervals *are* allowed: markets close, and a series that spans a
    weekend legitimately has no bars in it. Indicators must therefore never
    infer elapsed time from index distance.

    Float projections (:attr:`close_floats` and friends) are computed once and
    cached. They exist because indicators are float arithmetic over thousands of
    bars, and converting per call dominates backtest runtime.
    """

    __slots__ = (
        "_bars",
        "_close_floats",
        "_high_floats",
        "_low_floats",
        "_open_floats",
        "_timeframe",
        "_timestamps",
        "_volume_floats",
        "symbol",
    )

    def __init__(self, symbol: str, timeframe: Timeframe, bars: Sequence[Bar]) -> None:
        self.symbol = str(symbol).strip().upper()
        self._timeframe = timeframe
        ordered = tuple(bars)

        previous: Bar | None = None
        for bar in ordered:
            if bar.timeframe is not timeframe:
                raise DomainError(
                    f"{self.symbol} series declared {timeframe} but contains a "
                    f"{bar.timeframe} bar at {bar.timestamp.isoformat()}"
                )
            if previous is not None:
                if bar.timestamp == previous.timestamp:
                    raise DomainError(
                        f"duplicate bar at {bar.timestamp.isoformat()} in {self.symbol} "
                        f"{timeframe}. Two fetches were merged without deduplication; "
                        "every indicator reading this series is double-counting it."
                    )
                if bar.timestamp < previous.timestamp:
                    raise DomainError(
                        f"{self.symbol} {timeframe} bars are out of order: "
                        f"{bar.timestamp.isoformat()} follows "
                        f"{previous.timestamp.isoformat()}"
                    )
            previous = bar

        self._bars: tuple[Bar, ...] = ordered
        self._timestamps: tuple[datetime, ...] = tuple(b.timestamp for b in ordered)
        self._open_floats: tuple[float, ...] | None = None
        self._high_floats: tuple[float, ...] | None = None
        self._low_floats: tuple[float, ...] | None = None
        self._close_floats: tuple[float, ...] | None = None
        self._volume_floats: tuple[float, ...] | None = None

    @classmethod
    def _prefix(
        cls,
        symbol: str,
        timeframe: Timeframe,
        bars: tuple[Bar, ...],
        timestamps: tuple[datetime, ...],
    ) -> BarSeries:
        """Build from a prefix of a series that has already been validated.

        A prefix of a strictly ascending, single-timeframe series is itself
        strictly ascending and single-timeframe, so re-running the ordering
        checks over it proves nothing and costs a pass over every bar. Private
        because that guarantee is the caller's to make, not this method's to
        check.
        """
        series = object.__new__(cls)
        series.symbol = symbol
        series._timeframe = timeframe
        series._bars = bars
        series._timestamps = timestamps
        series._open_floats = None
        series._high_floats = None
        series._low_floats = None
        series._close_floats = None
        series._volume_floats = None
        return series

    # ── Sequence protocol ───────────────────────────────────────────────────

    @property
    def timeframe(self) -> Timeframe:
        return self._timeframe

    @property
    def bars(self) -> tuple[Bar, ...]:
        return self._bars

    def __len__(self) -> int:
        return len(self._bars)

    @overload
    def __getitem__(self, index: int) -> Bar: ...

    @overload
    def __getitem__(self, index: slice) -> BarSeries: ...

    def __getitem__(self, index: int | slice) -> Bar | BarSeries:
        if isinstance(index, slice):
            return BarSeries(self.symbol, self._timeframe, self._bars[index])
        return self._bars[index]

    def __iter__(self) -> Iterator[Bar]:
        return iter(self._bars)

    def __bool__(self) -> bool:
        return bool(self._bars)

    # ── Access ──────────────────────────────────────────────────────────────

    @property
    def last(self) -> Bar:
        """The most recent bar.

        Raises:
            InsufficientDataError: if the series is empty. Empty is a normal
                warmup condition, so callers handle it rather than crashing.
        """
        if not self._bars:
            raise InsufficientDataError(
                f"no {self._timeframe} bars available for {self.symbol}"
            )
        return self._bars[-1]

    @property
    def first(self) -> Bar:
        if not self._bars:
            raise InsufficientDataError(
                f"no {self._timeframe} bars available for {self.symbol}"
            )
        return self._bars[0]

    def tail(self, count: int) -> BarSeries:
        """The most recent ``count`` bars.

        Returns fewer if fewer exist. Indicators check their own minimum and
        raise :class:`InsufficientDataError`; this does not pad or fabricate.
        """
        if count < 0:
            raise DomainError(f"count must be non-negative, got {count}")
        return BarSeries(self.symbol, self._timeframe, self._bars[-count:] if count else ())

    def require(self, count: int) -> BarSeries:
        """The most recent ``count`` bars, or raise if there are not enough.

        Args:
            count: The exact number of bars needed.

        Raises:
            InsufficientDataError: if the series is shorter than ``count``.
        """
        if len(self._bars) < count:
            raise InsufficientDataError(
                f"{self.symbol} {self._timeframe} has {len(self._bars)} bars, "
                f"needs {count}"
            )
        return self.tail(count)

    def until(self, moment: datetime, *, inclusive: bool = False) -> BarSeries:
        """Bars whose interval had closed by ``moment``.

        The primitive behind point-in-time access. A bar counts only if its
        *close* is at or before ``moment`` — an interval still in progress
        contains prices that have not happened yet.

        Args:
            moment: The cutoff instant.
            inclusive: When True, also include a bar closing exactly at
                ``moment``. Default False so that "as of 10:05" means the 10:00
                M5 bar is excluded until 10:05 has actually elapsed.
        """
        cutoff = ensure_utc(moment, field="moment")
        # Every bar here shares one timeframe and timestamps strictly ascend, so
        # ``end_time`` ascends with them and the bars that have closed are always
        # a prefix. That makes the cutoff a search for where the prefix ends
        # rather than a test applied to every bar: this is the primitive behind
        # point-in-time access, called once per cycle, and scanning made a
        # backtest quadratic in the length of its own history.
        threshold = cutoff - self._timeframe.duration
        locate = bisect_right if inclusive else bisect_left
        index = locate(self._timestamps, threshold)
        return BarSeries._prefix(
            self.symbol, self._timeframe, self._bars[:index], self._timestamps[:index]
        )

    # ── Column projections ──────────────────────────────────────────────────

    @property
    def timestamps(self) -> tuple[datetime, ...]:
        return tuple(b.timestamp for b in self._bars)

    @property
    def closes(self) -> tuple[Decimal, ...]:
        return tuple(b.close for b in self._bars)

    @property
    def highs(self) -> tuple[Decimal, ...]:
        return tuple(b.high for b in self._bars)

    @property
    def lows(self) -> tuple[Decimal, ...]:
        return tuple(b.low for b in self._bars)

    @property
    def opens(self) -> tuple[Decimal, ...]:
        return tuple(b.open for b in self._bars)

    @property
    def open_floats(self) -> tuple[float, ...]:
        if self._open_floats is None:
            self._open_floats = tuple(float(b.open) for b in self._bars)
        return self._open_floats

    @property
    def high_floats(self) -> tuple[float, ...]:
        if self._high_floats is None:
            self._high_floats = tuple(float(b.high) for b in self._bars)
        return self._high_floats

    @property
    def low_floats(self) -> tuple[float, ...]:
        if self._low_floats is None:
            self._low_floats = tuple(float(b.low) for b in self._bars)
        return self._low_floats

    @property
    def close_floats(self) -> tuple[float, ...]:
        """Closes as floats, for indicator arithmetic.

        Computed once. Indicators are statistics, and float is the right
        precision for a statistic; the conversion back to ``Decimal`` happens
        only where a number becomes a price. See :mod:`apex.domain.money`.
        """
        if self._close_floats is None:
            self._close_floats = tuple(float(b.close) for b in self._bars)
        return self._close_floats

    @property
    def volume_floats(self) -> tuple[float, ...]:
        if self._volume_floats is None:
            self._volume_floats = tuple(float(b.volume) for b in self._bars)
        return self._volume_floats

    def __repr__(self) -> str:
        if not self._bars:
            return f"BarSeries({self.symbol} {self._timeframe} empty)"
        return (
            f"BarSeries({self.symbol} {self._timeframe} "
            f"{len(self._bars)} bars "
            f"{self._bars[0].timestamp.isoformat()}..{self._bars[-1].timestamp.isoformat()})"
        )

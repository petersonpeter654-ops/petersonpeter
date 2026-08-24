"""Market structure: swings, trend classification, and Fibonacci levels.

This module handles prices rather than statistics, so it works in ``Decimal``
throughout. A swing high *is* a price — a strategy places a stop just beyond it,
a broker acts on that number — and rounding it through float would put stops on
prices that are not on the tick grid.

**The lookahead hazard lives here.** A swing high is not visible when it happens.
It is a bar whose high exceeds its neighbours on *both* sides, so it can only be
recognised ``strength`` bars later, once those neighbours exist. A backtest that
reads swing highs from the whole series and acts on them at their own timestamp
is trading on information from the future, and it will look excellent. Every
:class:`SwingPoint` therefore carries :attr:`~SwingPoint.confirmed_at` — the
instant the pattern became visible — and :func:`find_swings` returns only
confirmed swings unless explicitly asked otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType

from apex.domain.bar import BarSeries
from apex.domain.instrument import Instrument
from apex.domain.money import to_decimal
from apex.domain.types import Direction
from apex.errors import DomainError, InsufficientDataError

__all__ = [
    "EXTENSION_RATIOS",
    "RETRACEMENT_RATIOS",
    "FibonacciLevels",
    "MarketStructure",
    "StructureTrend",
    "SwingKind",
    "SwingPoint",
    "fibonacci_levels",
    "find_swings",
    "market_structure",
    "price_range",
]


class SwingKind(StrEnum):
    HIGH = "high"
    LOW = "low"


class StructureTrend(StrEnum):
    """What the sequence of swings says about direction."""

    UPTREND = "uptrend"
    """Higher highs and higher lows."""
    DOWNTREND = "downtrend"
    """Lower highs and lower lows."""
    RANGE = "range"
    """Anything else, including not enough swings to say."""


@dataclass(frozen=True, slots=True)
class SwingPoint:
    """A confirmed local extreme.

    Attributes:
        kind: High or low.
        index: Position in the series it was found in. Only meaningful together
            with that series.
        timestamp: Open time of the bar that made the extreme.
        price: The extreme itself — the bar's high for a swing high, its low for
            a swing low.
        confirmed_at: When this became visible: the close of the bar
            ``strength`` positions later. **Nothing may act on this swing before
            this instant.** It is normally later than :attr:`timestamp`, and the
            gap between them is exactly the lookahead a naive implementation
            would steal.
        strength: How many bars on each side it had to beat.
        is_provisional: True when the required bars have not all formed yet, so
            this may cease to be a swing once they do. Provisional swings never
            report themselves as visible — see :meth:`was_visible_at` — and
            exist only so a chart can draw the developing right edge.
    """

    kind: SwingKind
    index: int
    timestamp: datetime
    price: Decimal
    confirmed_at: datetime
    strength: int
    is_provisional: bool = False

    def __post_init__(self) -> None:
        price = to_decimal(self.price, field="swing price")
        if price <= 0:
            raise DomainError(f"swing price must be positive, got {price}")
        object.__setattr__(self, "price", price)
        if self.confirmed_at < self.timestamp:
            raise DomainError(
                f"swing at {self.timestamp.isoformat()} cannot be confirmed at "
                f"{self.confirmed_at.isoformat()}, which is earlier"
            )

    @property
    def is_high(self) -> bool:
        return self.kind is SwingKind.HIGH

    def was_visible_at(self, moment: datetime) -> bool:
        """Whether this swing could legitimately have been known at ``moment``.

        The guard for any code that walks a precomputed swing list while
        replaying bars. A provisional swing is never visible: it is not yet a
        swing, and treating it as one is exactly the lookahead this class
        exists to prevent.
        """
        return not self.is_provisional and moment >= self.confirmed_at


def find_swings(
    series: BarSeries, *, strength: int = 2, confirmed_only: bool = True
) -> tuple[SwingPoint, ...]:
    """Locate swing highs and lows by the fractal rule.

    A swing high is a bar whose high is greater than or equal to the highs of
    the ``strength`` bars before it and strictly greater than the highs of the
    ``strength`` bars after it. Swing lows mirror that.

    The asymmetry between the two sides is deliberate. On a flat top — three
    bars sharing the same high, which happens constantly on instruments with
    coarse ticks — a strictly-greater rule on both sides finds nothing, and a
    greater-or-equal rule on both sides finds three swings where there is one
    level. This rule resolves a plateau to a single point at its final bar.

    Args:
        series: Bars, oldest first.
        strength: Bars required on each side. Two is responsive and noisy; three
            to five gives the structural swings a trend strategy wants.
        confirmed_only: Keep True in anything that trades. Setting it False
            additionally returns *provisional* swings near the right edge —
            bars that lead their remaining neighbours but have not yet had
            ``strength`` bars form after them. Those are for drawing a chart,
            where the reader understands the last few points may move. Acting on
            one is lookahead: it may not be a swing at all once the next bars
            print.

    Returns:
        Swings in chronological order, highs and lows interleaved.

    Raises:
        DomainError: if ``strength`` is below 1.
        InsufficientDataError: if the series is shorter than ``2 * strength + 1``.
    """
    if isinstance(strength, bool) or not isinstance(strength, int) or strength < 1:
        raise DomainError(f"swing strength must be an int of at least 1, got {strength!r}")
    minimum = 2 * strength + 1
    if len(series) < minimum:
        raise InsufficientDataError(
            f"swing detection at strength {strength} needs {minimum} bars, got {len(series)}"
        )

    bars = series.bars
    highs = series.high_floats
    lows = series.low_floats
    count = len(bars)
    found: list[SwingPoint] = []

    for i in range(strength, count - (strength if confirmed_only else 0)):
        right_bound = min(i + strength, count - 1)
        if right_bound == i:
            continue
        left = range(i - strength, i)
        right = range(i + 1, right_bound + 1)

        provisional = i + strength > count - 1
        # For a provisional swing this is only a lower bound on when
        # confirmation could arrive; ``is_provisional`` is what callers must
        # check, not this timestamp.
        confirmed_at = bars[min(i + strength, count - 1)].end_time

        if all(highs[i] >= highs[j] for j in left) and all(highs[i] > highs[j] for j in right):
            found.append(
                SwingPoint(
                    kind=SwingKind.HIGH,
                    index=i,
                    timestamp=bars[i].timestamp,
                    price=bars[i].high,
                    confirmed_at=confirmed_at,
                    strength=strength,
                    is_provisional=provisional,
                )
            )
        if all(lows[i] <= lows[j] for j in left) and all(lows[i] < lows[j] for j in right):
            found.append(
                SwingPoint(
                    kind=SwingKind.LOW,
                    index=i,
                    timestamp=bars[i].timestamp,
                    price=bars[i].low,
                    confirmed_at=confirmed_at,
                    strength=strength,
                    is_provisional=provisional,
                )
            )

    found.sort(key=lambda s: (s.index, s.kind))
    return tuple(found)


@dataclass(frozen=True, slots=True)
class MarketStructure:
    """The trend read off a sequence of swings.

    Attributes:
        trend: The classification.
        swings: Every swing considered, chronological.
        highs: Just the swing highs.
        lows: Just the swing lows.
    """

    trend: StructureTrend
    swings: tuple[SwingPoint, ...]
    highs: tuple[SwingPoint, ...]
    lows: tuple[SwingPoint, ...]

    @property
    def is_established(self) -> bool:
        """Whether there were enough swings to classify at all.

        ``RANGE`` is returned both for a genuine range and for "not enough
        structure yet". They are different situations — the first is a tradable
        read, the second is warmup — and this tells them apart.
        """
        return len(self.highs) >= 2 and len(self.lows) >= 2

    @property
    def last_high(self) -> SwingPoint | None:
        return self.highs[-1] if self.highs else None

    @property
    def last_low(self) -> SwingPoint | None:
        return self.lows[-1] if self.lows else None

    @property
    def bias(self) -> Direction | None:
        """The direction this structure favours, or ``None`` in a range."""
        if self.trend is StructureTrend.UPTREND:
            return Direction.LONG
        if self.trend is StructureTrend.DOWNTREND:
            return Direction.SHORT
        return None

    def broke_below_structure(self, price: Decimal) -> bool:
        """Whether ``price`` has taken out the most recent swing low.

        In an uptrend this is the structural invalidation — the point where
        "higher lows" stops being true and the reason for the trade is gone.
        """
        low = self.last_low
        return low is not None and to_decimal(price, field="price") < low.price

    def broke_above_structure(self, price: Decimal) -> bool:
        """Whether ``price`` has taken out the most recent swing high."""
        high = self.last_high
        return high is not None and to_decimal(price, field="price") > high.price


def market_structure(
    series: BarSeries, *, strength: int = 3, as_of: datetime | None = None
) -> MarketStructure:
    """Classify trend from the sequence of confirmed swings.

    Higher high **and** higher low is an uptrend; lower high **and** lower low is
    a downtrend; everything else is a range. Requiring both legs matters: a
    higher high alone happens on the failed breakout that ends a trend, and
    calling that an uptrend buys the top.

    Args:
        series: Bars, oldest first.
        strength: Passed to :func:`find_swings`. Higher values ignore noise and
            classify the structure a swing trader would draw.
        as_of: Discard swings not yet confirmed at this instant. Belt and braces
            for callers holding a swing list computed over a longer series than
            the moment they are evaluating — the engine passes
            :attr:`~apex.domain.market.MarketView.as_of` here.

    Raises:
        InsufficientDataError: if the series is too short for swing detection.
    """
    swings = find_swings(series, strength=strength, confirmed_only=True)
    if as_of is not None:
        swings = tuple(s for s in swings if s.was_visible_at(as_of))
    highs = tuple(s for s in swings if s.kind is SwingKind.HIGH)
    lows = tuple(s for s in swings if s.kind is SwingKind.LOW)

    trend = StructureTrend.RANGE
    if len(highs) >= 2 and len(lows) >= 2:
        higher_high = highs[-1].price > highs[-2].price
        higher_low = lows[-1].price > lows[-2].price
        lower_high = highs[-1].price < highs[-2].price
        lower_low = lows[-1].price < lows[-2].price
        if higher_high and higher_low:
            trend = StructureTrend.UPTREND
        elif lower_high and lower_low:
            trend = StructureTrend.DOWNTREND

    return MarketStructure(trend=trend, swings=swings, highs=highs, lows=lows)


def price_range(series: BarSeries, lookback: int) -> tuple[Decimal, Decimal]:
    """The (low, high) extremes of the last ``lookback`` bars, exact.

    The levels a breakout strategy measures against. Returned as ``Decimal``
    because they are prices, not statistics.

    Raises:
        InsufficientDataError: if the series is shorter than ``lookback``.
    """
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 1:
        raise DomainError(f"lookback must be an int of at least 1, got {lookback!r}")
    window = series.require(lookback)
    return min(b.low for b in window.bars), max(b.high for b in window.bars)


# ── Fibonacci ───────────────────────────────────────────────────────────────

RETRACEMENT_RATIOS: tuple[Decimal, ...] = (
    Decimal("0.236"),
    Decimal("0.382"),
    Decimal("0.5"),
    Decimal("0.618"),
    Decimal("0.786"),
)
"""How far back into a move each level sits. ``0`` is the end of the move, ``1`` its origin."""

EXTENSION_RATIOS: tuple[Decimal, ...] = (
    Decimal("1.272"),
    Decimal("1.618"),
    Decimal("2.0"),
)
"""Projections beyond the end of the move, measured from its origin."""


@dataclass(frozen=True, slots=True)
class FibonacciLevels:
    """Retracement and extension prices for one measured move.

    Attributes:
        low: The low of the measured move.
        high: The high of the measured move.
        direction: Which way the move ran. ``LONG`` means it went low to high,
            so retracements sit *below* the high; ``SHORT`` means high to low,
            so they sit *above* the low. Getting this backwards produces levels
            that are all on the wrong side of price — the most common Fibonacci
            implementation error, and an obvious one on a chart but invisible in
            a scoring component.
        retracements: Ratio to price.
        extensions: Ratio to price, projected beyond the move.
    """

    low: Decimal
    high: Decimal
    direction: Direction
    retracements: Mapping[Decimal, Decimal]
    extensions: Mapping[Decimal, Decimal]

    @property
    def span(self) -> Decimal:
        return self.high - self.low

    @property
    def golden_zone(self) -> tuple[Decimal, Decimal]:
        """The 0.5 to 0.618 band, returned as (nearer, further) ordered by price.

        Where continuation entries are conventionally sought: deep enough that
        the pullback has flushed weak positions, shallow enough that the move is
        probably not over.
        """
        half = self.retracements[Decimal("0.5")]
        golden = self.retracements[Decimal("0.618")]
        return (min(half, golden), max(half, golden))

    def nearest(self, price: Decimal) -> tuple[Decimal, Decimal]:
        """The retracement level closest to ``price``, as ``(ratio, level)``."""
        target = to_decimal(price, field="price")
        ratio = min(self.retracements, key=lambda r: abs(self.retracements[r] - target))
        return ratio, self.retracements[ratio]

    def is_in_golden_zone(self, price: Decimal) -> bool:
        lower, upper = self.golden_zone
        target = to_decimal(price, field="price")
        return lower <= target <= upper


def fibonacci_levels(
    low: Decimal,
    high: Decimal,
    direction: Direction,
    *,
    instrument: Instrument | None = None,
) -> FibonacciLevels:
    """Fibonacci retracements and extensions for a measured move.

    Args:
        low: The low of the move. For a ``SHORT`` this is where it ended.
        high: The high of the move. For a ``LONG`` this is where it ended.
        direction: The direction the move ran in — see
            :attr:`FibonacciLevels.direction`.
        instrument: When given, every level is snapped to the tick grid, making
            them usable directly as limit or stop prices.

    Returns:
        A :class:`FibonacciLevels` whose retracements run from the end of the
        move back toward its origin, and whose extensions project past the end.

    Raises:
        DomainError: if ``high`` is not strictly above ``low``. A zero-span move
            makes every level the same price, which would silently collapse a
            confluence check into "everything agrees".
    """
    bottom = to_decimal(low, field="low")
    top = to_decimal(high, field="high")
    if top <= bottom:
        raise DomainError(
            f"fibonacci needs high ({top}) strictly above low ({bottom}); a "
            "zero or inverted span puts every level at one price"
        )
    span = top - bottom

    def snap(value: Decimal) -> Decimal:
        return instrument.round_price(value) if instrument is not None else value

    if direction is Direction.LONG:
        retracements = {r: snap(top - r * span) for r in RETRACEMENT_RATIOS}
        extensions = {r: snap(bottom + r * span) for r in EXTENSION_RATIOS}
    else:
        retracements = {r: snap(bottom + r * span) for r in RETRACEMENT_RATIOS}
        extensions = {r: snap(top - r * span) for r in EXTENSION_RATIOS}

    return FibonacciLevels(
        low=bottom,
        high=top,
        direction=direction,
        retracements=MappingProxyType(retracements),
        extensions=MappingProxyType(extensions),
    )

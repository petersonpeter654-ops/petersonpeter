"""Core enumerations shared across the domain.

These are the vocabulary the rest of the system speaks. Two distinctions here
are load-bearing and easy to get wrong:

**Direction is not Side.** :class:`Direction` describes what a *position* is —
long or short. :class:`OrderSide` describes what an *order* does — buy or sell.
Closing a long is a SELL, and a system that conflates the two eventually sends a
second SELL to close a short and doubles the position instead. They convert
explicitly, never implicitly.

**A timeframe is a duration and an alignment.** Two feeds can both call
something "H4" and disagree about where the 4-hour boundary falls, which
produces bars that look right and are shifted by hours. See :class:`Timeframe`.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Final

from apex.errors import DomainError
from apex.timeutil import floor_to

__all__ = [
    "AssetClass",
    "Direction",
    "ExitReason",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "SignalQuality",
    "TimeInForce",
    "Timeframe",
    "TradeOutcome",
]


class AssetClass(StrEnum):
    """What kind of thing is being traded.

    Drives behaviour that genuinely differs by class rather than by instrument:
    which calendar applies, whether positions can be held over a weekend,
    whether overnight gaps are possible, and whether short selling needs a
    locate.
    """

    FOREX = "forex"
    METAL = "metal"
    """Spot gold and silver. Quoted like FX but with distinct session hours and
    typically much wider spreads, so they earn their own class rather than
    being treated as exotic FX pairs."""
    STOCK = "stock"
    CRYPTO = "crypto"
    INDEX = "index"

    @property
    def trades_continuously(self) -> bool:
        """Whether the market has no daily close, and therefore no gap risk.

        Only crypto. Everything else closes, and anything that closes can
        reopen through a stop.
        """
        return self is AssetClass.CRYPTO

    @property
    def can_gap(self) -> bool:
        """Whether price can jump a stop without trading through it.

        True for anything with a session break. Stocks are the severe case —
        earnings released after the close routinely move a stock 10% before the
        next print — but forex gaps over the weekend too.
        """
        return not self.trades_continuously


class Direction(StrEnum):
    """The direction of a position or signal."""

    LONG = "long"
    SHORT = "short"

    @property
    def sign(self) -> int:
        """``+1`` for long, ``-1`` for short.

        Lets P&L, stop placement and target placement be written once instead of
        twice with an ``if`` — and the two branches of that ``if`` are exactly
        where sign errors hide.
        """
        return 1 if self is Direction.LONG else -1

    @property
    def opposite(self) -> Direction:
        return Direction.SHORT if self is Direction.LONG else Direction.LONG

    @property
    def entry_side(self) -> OrderSide:
        """The order side that *opens* this position."""
        return OrderSide.BUY if self is Direction.LONG else OrderSide.SELL

    @property
    def exit_side(self) -> OrderSide:
        """The order side that *closes* this position."""
        return OrderSide.SELL if self is Direction.LONG else OrderSide.BUY

    def is_favourable(self, entry: Decimal, current: Decimal) -> bool:
        """Whether ``current`` is in profit relative to ``entry``.

        Exists so the comparison is written once. ``current > entry`` is correct
        for a long and silently backwards for a short, and that inversion is the
        single most common sign error in position management.
        """
        if self is Direction.LONG:
            return current > entry
        return current < entry


class OrderSide(StrEnum):
    """What an order does to the account's exposure."""

    BUY = "buy"
    SELL = "sell"

    @property
    def sign(self) -> int:
        return 1 if self is OrderSide.BUY else -1

    @property
    def opposite(self) -> OrderSide:
        return OrderSide.SELL if self is OrderSide.BUY else OrderSide.BUY

    def as_opening_direction(self) -> Direction:
        """The position direction this side creates when opening.

        Named ``as_opening_direction`` rather than ``direction`` because the
        mapping is only valid for opening orders — a SELL that closes a long is
        not a short.
        """
        return Direction.LONG if self is OrderSide.BUY else Direction.SHORT


class OrderType(StrEnum):
    """How an order should be priced on submission."""

    MARKET = "market"
    """Fill now at whatever the book offers. Certain execution, uncertain price."""
    LIMIT = "limit"
    """Fill only at ``limit_price`` or better. Certain price, uncertain execution."""
    STOP = "stop"
    """Become a market order once price trades through ``stop_price``. Used for
    breakout entries, where the trigger *is* the thesis."""
    STOP_LIMIT = "stop_limit"
    """Become a limit order once triggered. Caps slippage on a breakout at the
    cost of possibly missing the move entirely."""


class TimeInForce(StrEnum):
    """How long an unfilled order stays alive."""

    GTC = "gtc"
    """Good till cancelled."""
    DAY = "day"
    """Expires at the venue's session close. The only sane default for equities:
    a GTC order left resting over an earnings gap fills at a price that had
    nothing to do with the setup that placed it."""
    IOC = "ioc"
    """Fill what you can immediately, cancel the rest."""
    FOK = "fok"
    """Fill entirely and immediately, or not at all."""


class OrderStatus(StrEnum):
    """Lifecycle state of a submitted order.

    ``PENDING`` exists specifically to cover the window between *we decided to
    send this* and *the broker acknowledged it*. Without a distinct state for
    that gap, a crash mid-submission is indistinguishable from an order that was
    never sent — and the recovery for those two cases is opposite.
    """

    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"

    @property
    def is_terminal(self) -> bool:
        """Whether no further transition is possible."""
        return self in _TERMINAL_ORDER_STATES

    @property
    def is_live(self) -> bool:
        """Whether the order can still consume buying power."""
        return not self.is_terminal


_TERMINAL_ORDER_STATES: Final = frozenset(
    {
        OrderStatus.FILLED,
        OrderStatus.CANCELLED,
        OrderStatus.REJECTED,
        OrderStatus.EXPIRED,
    }
)


class ExitReason(StrEnum):
    """Why a position was closed.

    Recorded on every trade, because the distribution of exit reasons is the
    fastest diagnostic available. A strategy whose trades are 80% ``STOP_LOSS``
    has a bad entry; one that is 80% ``TRAILING_STOP`` at small profits has a
    trail that is too tight; a non-zero ``GAP_THROUGH_STOP`` rate on equities is
    the true cost of holding overnight, and it never appears in a backtest that
    assumes stops fill at their price.
    """

    TAKE_PROFIT = "take_profit"
    STOP_LOSS = "stop_loss"
    TRAILING_STOP = "trailing_stop"
    BREAKEVEN_STOP = "breakeven_stop"
    GAP_THROUGH_STOP = "gap_through_stop"
    """Filled worse than the stop because the market reopened beyond it. The
    difference between this and ``STOP_LOSS`` is real money and must not be
    averaged away."""
    TIME_EXIT = "time_exit"
    SESSION_CLOSE = "session_close"
    """Flattened before the venue closed, by policy rather than by price."""
    OPPOSITE_SIGNAL = "opposite_signal"
    MANUAL = "manual"
    RISK_HALT = "risk_halt"
    """Closed because a circuit breaker fired, not because of this position."""
    RECONCILIATION = "reconciliation"
    """Closed to resolve a disagreement with broker state."""

    @property
    def is_adverse(self) -> bool:
        """Whether this exit represents the thesis failing."""
        return self in {
            ExitReason.STOP_LOSS,
            ExitReason.GAP_THROUGH_STOP,
            ExitReason.OPPOSITE_SIGNAL,
        }


class TradeOutcome(StrEnum):
    """Result of a closed trade, classified against costs.

    ``BREAKEVEN`` is a real category, not a rounding artefact: a trade that
    exits at entry still pays spread and commission, so counting it as a loss
    understates the strategy and counting it as a win overstates it. Statistics
    report all three.
    """

    WIN = "win"
    LOSS = "loss"
    BREAKEVEN = "breakeven"


class SignalQuality(StrEnum):
    """Coarse quality band derived from a signal's score.

    A label for humans reading the dashboard. Risk sizing keys off the numeric
    score, never off this band — bands are for reading, numbers are for
    deciding.
    """

    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"
    EXCEPTIONAL = "exceptional"


class Timeframe(StrEnum):
    """A bar interval, with a fixed duration and a defined alignment.

    Only intervals with a constant duration are represented. Months are
    deliberately absent: a "monthly bar" has no fixed length, so every
    arithmetic operation on it needs a calendar, and a fake fixed-length month
    is worse than not offering one.

    **Alignment is part of the contract.** Every timeframe here is anchored to
    the Unix epoch in UTC, so H4 boundaries fall at 00:00, 04:00, 08:00, 12:00,
    16:00 and 20:00 UTC. This matters because vendors disagree: OANDA's default
    H4 alignment is 17:00 New York, which is a *different set of bars* with the
    same name. Data adapters are responsible for requesting UTC-aligned candles
    or resampling to them; :meth:`floor` here is the definition they must match.
    """

    M1 = "M1"
    M5 = "M5"
    M15 = "M15"
    M30 = "M30"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"
    W1 = "W1"

    @property
    def duration(self) -> timedelta:
        """Wall-clock length of one bar."""
        return _TIMEFRAME_DURATIONS[self]

    @property
    def seconds(self) -> int:
        return int(self.duration.total_seconds())

    @property
    def rank(self) -> int:
        """Sort key, ascending by duration.

        ``StrEnum`` compares alphabetically, which would order M1 before M15
        before M5. Multi-timeframe logic must sort on this instead.
        """
        return self.seconds

    def floor(self, moment: datetime) -> datetime:
        """Return the open time of the bar containing ``moment``.

        A tick at 10:07:23 belongs to the 10:05 bar on M5.

        Weekly bars anchor to Monday 00:00 UTC. That is not where the FX week
        starts (Sunday 17:00 New York), so weekly FX bars from this alignment
        are not comparable to a broker's weekly candles. Use W1 for calendar
        analysis, not for execution.
        """
        origin = _WEEK_ORIGIN if self is Timeframe.W1 else _EPOCH_ORIGIN
        return floor_to(moment, self.duration, origin=origin)

    def bar_end(self, bar_open: datetime) -> datetime:
        """Return the instant a bar opening at ``bar_open`` closes.

        Exclusive: a bar covers ``[bar_open, bar_end)``. The bar is only
        complete — and therefore only usable for a decision — once the clock has
        reached ``bar_end``.
        """
        return self.floor(bar_open) + self.duration

    def bars_between(self, start: datetime, end: datetime) -> int:
        """Count whole bar intervals from ``start`` to ``end``.

        Counts *elapsed intervals*, not trading bars: a weekend contributes
        intervals that never printed. Use it for cache sizing and lookback
        windows, never for asserting how many bars a feed should have returned.
        """
        if end < start:
            raise DomainError(f"end {end.isoformat()} precedes start {start.isoformat()}")
        return int((end - start) // self.duration)

    def is_higher_than(self, other: Timeframe) -> bool:
        return self.rank > other.rank

    @classmethod
    def parse(cls, text: str) -> Timeframe:
        """Parse a timeframe name, accepting common vendor spellings.

        Vendors write the same interval as ``M15``, ``15m``, ``15min`` and
        ``15``. Normalising here keeps that mess at the boundary instead of
        letting three spellings of one timeframe reach config and cache keys.
        """
        raw = text.strip().upper().replace("_", "").replace("-", "")
        if raw in cls.__members__:
            return cls[raw]
        alias = _TIMEFRAME_ALIASES.get(raw)
        if alias is not None:
            return alias
        known = ", ".join(m.value for m in cls)
        raise DomainError(f"unknown timeframe {text!r}; expected one of: {known}")


_TIMEFRAME_DURATIONS: Final[dict[Timeframe, timedelta]] = {
    Timeframe.M1: timedelta(minutes=1),
    Timeframe.M5: timedelta(minutes=5),
    Timeframe.M15: timedelta(minutes=15),
    Timeframe.M30: timedelta(minutes=30),
    Timeframe.H1: timedelta(hours=1),
    Timeframe.H4: timedelta(hours=4),
    Timeframe.D1: timedelta(days=1),
    Timeframe.W1: timedelta(weeks=1),
}

# 1970-01-01 was a Thursday, so epoch alignment would place weekly bars on a
# Thursday boundary. 1970-01-05 is the first Monday.
_EPOCH_ORIGIN: Final = datetime.fromisoformat("1970-01-01T00:00:00+00:00")
_WEEK_ORIGIN: Final = datetime.fromisoformat("1970-01-05T00:00:00+00:00")

_TIMEFRAME_ALIASES: Final[dict[str, Timeframe]] = {
    "1M": Timeframe.M1,
    "1MIN": Timeframe.M1,
    "5M": Timeframe.M5,
    "5MIN": Timeframe.M5,
    "15M": Timeframe.M15,
    "15MIN": Timeframe.M15,
    "30M": Timeframe.M30,
    "30MIN": Timeframe.M30,
    "1H": Timeframe.H1,
    "60M": Timeframe.H1,
    "60MIN": Timeframe.H1,
    "4H": Timeframe.H4,
    "240M": Timeframe.H4,
    "240MIN": Timeframe.H4,
    "1D": Timeframe.D1,
    "DAY": Timeframe.D1,
    "DAILY": Timeframe.D1,
    "1W": Timeframe.W1,
    "WEEK": Timeframe.W1,
    "WEEKLY": Timeframe.W1,
}

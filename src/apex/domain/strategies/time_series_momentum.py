"""Twelve-month time-series momentum, and Donchian channel breakout.

Both come from outside this codebase's own book, which matters: every strategy
here so far was invented in-house and every one of them has failed
out-of-sample on metals and equities. These two are the most replicated results
in the trend-following literature, tested here on the venue's own daily bars.

**Time-series momentum** (Moskowitz, Ooi & Pedersen, *Journal of Financial
Economics* 2012): an instrument's own trailing 12-month excess return predicts
its next-month return, positive for every one of the 58 futures and forward
contracts they examined across 25 years, commodities included. It is not the
same rule as this book's ``regime_trend``, which compares price to an 800-hour
average — about 33 days. A year is an order of magnitude slower, and slowness is
the entire claim: the effect is documented to persist for roughly twelve months
and then partially reverse.

**Donchian breakout**: buy a new N-day high, leave on an M-day low. The oldest
published trend rule there is, and the one managed futures was built on. Kept
here because it fails differently from momentum — it enters on the event rather
than on the state, so the two disagree about when a trend starts.

Both are long-only. The short side of a metal is a different bet with a
different premise, and neither paper's commodity result is what justifies it.
Both trade daily bars: on H1 the lookbacks would be thousands of bars of warmup
for a rule whose whole content is that it is slow.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.indicators.volatility import atr
from apex.domain.market import MarketView
from apex.domain.scoring.evidence import (
    SetupContext,
    StructureAlignment,
    TrendAlignment,
    VolatilityRegime,
    VolumeConfirmation,
)
from apex.domain.scoring.scorecard import Scorecard
from apex.domain.signal import Signal
from apex.domain.types import Direction, Timeframe
from apex.errors import InsufficientDataError

__all__ = ["DonchianBreakout", "DonchianParams", "TimeSeriesMomentum", "TsMomParams"]


@dataclass(frozen=True, slots=True)
class TsMomParams:
    """Args:
    lookback_days: Trading days in the trailing return. 252 is twelve months,
        the horizon the paper's result is strongest at.
    entry_timeframe: Daily. The rule is a statement about months.
    stop_atr_multiple: The protective stop is a backstop only — the rule's own
        exit is the trailing return turning negative.
    atr_period: Bars in the volatility estimate the stop is placed from.
    """

    lookback_days: int = 252
    entry_timeframe: Timeframe = Timeframe.D1
    stop_atr_multiple: Decimal = Decimal(4)
    atr_period: int = 14


class TimeSeriesMomentum:
    """Long while the trailing twelve-month return is positive."""

    name = "tsmom"

    def __init__(self, params: TsMomParams | None = None) -> None:
        self.params = params or TsMomParams()
        self._scorecard = Scorecard.of(
            TrendAlignment(), StructureAlignment(), VolumeConfirmation(), VolatilityRegime()
        )

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe,)

    @property
    def warmup_bars(self) -> int:
        return self.params.lookback_days + 1

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def _trailing_return(self, view: MarketView) -> tuple[Decimal, Decimal] | None:
        """Latest close, and its return over the lookback."""
        params = self.params
        try:
            bars = view.bars(params.entry_timeframe)
        except InsufficientDataError:
            return None
        if len(bars) < params.lookback_days + 1:
            return None
        close = bars.last.close
        # The close `lookback_days` ago, not the oldest bar available: the
        # window has to be the same length on every call or the rule silently
        # changes horizon as history accumulates.
        past = bars.close_floats[-(params.lookback_days + 1)]
        if past <= 0:
            return None
        return close, (close - Decimal(str(past))) / Decimal(str(past))

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        state = self._trailing_return(view)
        if state is None:
            return None
        close, trailing = state
        if trailing <= 0:
            return None

        try:
            bars = view.bars(params.entry_timeframe)
            width = atr(bars, params.atr_period).last_or_none
        except InsufficientDataError:
            return None
        if width is None or width <= 0:
            return None

        stop = view.instrument.round_price(
            close - Decimal(str(width)) * params.stop_atr_multiple
        )
        if stop >= close:
            return None

        setup = SetupContext(
            view=view,
            direction=Direction.LONG,
            entry=close,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            context_timeframe=params.entry_timeframe,
        )
        return Signal(
            instrument=view.instrument,
            direction=Direction.LONG,
            strategy=self.name,
            timeframe=params.entry_timeframe,
            created_at=view.as_of,
            entry=close,
            stop_loss=stop,
            score=self._scorecard.assess(setup),
            rationale=(
                f"trailing {params.lookback_days}-day return is "
                f"{trailing * 100:.1f}%, so the trend is up",
                "exit is that return turning negative — the stop is a backstop",
                *self._scorecard.explain(setup),
            ),
        )

    def wants_exit(self, view: MarketView, direction: Direction) -> str | None:
        """Leave when the trailing twelve-month return turns negative."""
        if direction is not Direction.LONG:
            return None
        state = self._trailing_return(view)
        if state is None:
            return None
        _, trailing = state
        if trailing > 0:
            return None
        return (
            f"trailing {self.params.lookback_days}-day return fell to "
            f"{trailing * 100:.1f}%, which is the trend this was held for"
        )


@dataclass(frozen=True, slots=True)
class DonchianParams:
    """Args:
    entry_lookback: Days in the high that triggers entry. 55 is the slower of
        the two classic Turtle systems.
    exit_lookback: Days in the low that ends it. Deliberately shorter than the
        entry: a channel exit as slow as the entry gives back most of a move.
    """

    entry_lookback: int = 55
    exit_lookback: int = 20
    entry_timeframe: Timeframe = Timeframe.D1
    stop_atr_multiple: Decimal = Decimal(2)
    atr_period: int = 20


class DonchianBreakout:
    """Long on a new N-day high; out on an M-day low."""

    name = "donchian"

    def __init__(self, params: DonchianParams | None = None) -> None:
        self.params = params or DonchianParams()
        self._scorecard = Scorecard.of(
            TrendAlignment(), StructureAlignment(), VolumeConfirmation(), VolatilityRegime()
        )

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe,)

    @property
    def warmup_bars(self) -> int:
        return max(self.params.entry_lookback, self.params.atr_period) + 1

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            bars = view.bars(params.entry_timeframe)
        except InsufficientDataError:
            return None
        if len(bars) < params.entry_lookback + 1:
            return None

        # The channel EXCLUDES the current bar. Including it makes every bar its
        # own highest high and the rule fires constantly.
        window = bars.high_floats[-(params.entry_lookback + 1) : -1]
        if not window:
            return None
        close = bars.last.close
        if close <= Decimal(str(max(window))):
            return None

        width = atr(bars, params.atr_period).last_or_none
        if width is None or width <= 0:
            return None
        stop = view.instrument.round_price(
            close - Decimal(str(width)) * params.stop_atr_multiple
        )
        if stop >= close:
            return None

        setup = SetupContext(
            view=view,
            direction=Direction.LONG,
            entry=close,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            context_timeframe=params.entry_timeframe,
        )
        return Signal(
            instrument=view.instrument,
            direction=Direction.LONG,
            strategy=self.name,
            timeframe=params.entry_timeframe,
            created_at=view.as_of,
            entry=close,
            stop_loss=stop,
            score=self._scorecard.assess(setup),
            rationale=(
                f"close is a new {params.entry_lookback}-day high",
                f"exit is a {params.exit_lookback}-day low",
                *self._scorecard.explain(setup),
            ),
        )

    def wants_exit(self, view: MarketView, direction: Direction) -> str | None:
        """Leave on a new M-day low."""
        if direction is not Direction.LONG:
            return None
        params = self.params
        try:
            bars = view.bars(params.entry_timeframe)
        except InsufficientDataError:
            return None
        if len(bars) < params.exit_lookback + 1:
            return None
        window = bars.low_floats[-(params.exit_lookback + 1) : -1]
        if not window:
            return None
        if bars.last.close > Decimal(str(min(window))):
            return None
        return f"close made a new {params.exit_lookback}-day low"

"""Three rules shaped for currencies rather than for equities.

Everything else in this book is a trend rule, long only, and that shape comes
from crypto: an asset that drifts violently upward rewards holding and punishes
being flat. Currencies do neither. EUR/USD is roughly where it was seven years
ago, so there is no drift to harvest and no reason to prefer the long side —
which is why a book built for crypto has failed on FX at -0.089R across 48,779
trades.

These three are built from the opposite premise. Two are counter-trend, all
three trade both directions, and each has a stated reason to work on a market
that ranges:

**Bollinger reversion** — a close outside a band and back inside it is the
classic statement that a move has overshot. On a drifting asset this fights the
drift; on a ranging one it is the drift.

**MACD cross** — momentum confirmation, included as the control. If a currency
pair trends at all, this should find it, and if it fails alongside the two
reversion rules then FX is not merely the wrong shape for our book, it is
resistant to both shapes.

**ADX-filtered trend** — a moving-average cross that only fires while ADX says a
trend exists. The premise is not that trend works on FX but that it works
*sometimes*, and that the losses come from trading it the rest of the time.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from decimal import Decimal

from apex.domain.indicators.trend import adx, ema, macd, sma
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
from apex.domain.signal import Signal, TakeProfit
from apex.domain.types import Direction, Timeframe
from apex.errors import InsufficientDataError

__all__ = ["AdxTrend", "BollingerReversion", "MacdCross"]

_CARD = (TrendAlignment(), StructureAlignment(), VolumeConfirmation(), VolatilityRegime())


def _bracket(
    view: MarketView, direction: Direction, entry: Decimal, width: float,
    stop_mult: Decimal, target_mult: Decimal,
) -> tuple[Decimal, Decimal] | None:
    """Stop and target, snapped to the venue's grid and checked for sanity."""
    sign = Decimal(direction.sign)
    stop = view.instrument.round_price(entry - sign * Decimal(str(width)) * stop_mult)
    target = view.instrument.round_price(entry + sign * Decimal(str(width)) * target_mult)
    # A bracket that rounds onto the entry is not a bracket. On a pair quoted
    # near 1.15 that is one tick away, and it produced positions the domain
    # refused to construct at all.
    if sign * (entry - stop) <= 0 or sign * (target - entry) <= 0:
        return None
    return stop, target


@dataclass(frozen=True, slots=True)
class BollingerParams:
    period: int = 20
    deviations: float = 2.0
    entry_timeframe: Timeframe = Timeframe.H1
    atr_period: int = 14
    stop_atr: Decimal = Decimal(2)
    target_atr: Decimal = Decimal(2)


class BollingerReversion:
    """Buy a close back inside the lower band; sell one back inside the upper."""

    name = "bollinger"

    def __init__(self, params: BollingerParams | None = None) -> None:
        self.params = params or BollingerParams()
        self._scorecard = Scorecard.of(*_CARD)

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe,)

    @property
    def warmup_bars(self) -> int:
        return max(self.params.period, self.params.atr_period) * 3

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            bars = view.bars(params.entry_timeframe)
            width = atr(bars, params.atr_period).last_or_none
        except InsufficientDataError:
            return None
        closes = bars.close_floats
        if len(closes) < params.period + 2 or width is None or width <= 0:
            return None

        window = closes[-params.period :]
        middle = statistics.fmean(window)
        spread = statistics.pstdev(window)
        if spread <= 0:
            return None
        upper = middle + params.deviations * spread
        lower = middle - params.deviations * spread

        previous, latest = closes[-2], closes[-1]
        # The RE-ENTRY is the signal, not the excursion. A close outside a band
        # says a move is extended; a close back inside says it has stopped.
        if previous < lower <= latest:
            direction = Direction.LONG
        elif previous > upper >= latest:
            direction = Direction.SHORT
        else:
            return None

        entry = bars.last.close
        bracket = _bracket(view, direction, entry, width, params.stop_atr, params.target_atr)
        if bracket is None:
            return None
        stop, target = bracket
        setup = SetupContext(
            view=view, direction=direction, entry=entry, stop_loss=stop,
            entry_timeframe=params.entry_timeframe, context_timeframe=params.entry_timeframe,
        )
        return Signal(
            instrument=view.instrument, direction=direction, strategy=self.name,
            timeframe=params.entry_timeframe, created_at=view.as_of, entry=entry,
            stop_loss=stop, take_profits=(TakeProfit(price=target, fraction=Decimal(1)),),
            score=self._scorecard.assess(setup),
            rationale=(
                f"close re-entered the {params.deviations}-sigma band from "
                f"{'below' if direction is Direction.LONG else 'above'}",
                f"band {lower:.5f} / {upper:.5f} around {middle:.5f}",
                *self._scorecard.explain(setup),
            ),
        )


@dataclass(frozen=True, slots=True)
class MacdParams:
    fast: int = 12
    slow: int = 26
    signal: int = 9
    entry_timeframe: Timeframe = Timeframe.H1
    atr_period: int = 14
    stop_atr: Decimal = Decimal(2)
    target_atr: Decimal = Decimal(3)


class MacdCross:
    """Long when the MACD line crosses up through its signal, short when down."""

    name = "macd"

    def __init__(self, params: MacdParams | None = None) -> None:
        self.params = params or MacdParams()
        self._scorecard = Scorecard.of(*_CARD)

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe,)

    @property
    def warmup_bars(self) -> int:
        return (self.params.slow + self.params.signal) * 3

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            bars = view.bars(params.entry_timeframe)
            width = atr(bars, params.atr_period).last_or_none
        except InsufficientDataError:
            return None
        if width is None or width <= 0:
            return None
        try:
            lines = macd(bars.close_floats, params.fast, params.slow, params.signal)
        except InsufficientDataError:
            return None
        line, signal_line = lines.line.values, lines.signal.values
        if len(line) < 2 or len(signal_line) < 2:
            return None

        was, now = line[-2] - signal_line[-2], line[-1] - signal_line[-1]
        if was <= 0 < now:
            direction = Direction.LONG
        elif was >= 0 > now:
            direction = Direction.SHORT
        else:
            return None

        entry = bars.last.close
        bracket = _bracket(view, direction, entry, width, params.stop_atr, params.target_atr)
        if bracket is None:
            return None
        stop, target = bracket
        setup = SetupContext(
            view=view, direction=direction, entry=entry, stop_loss=stop,
            entry_timeframe=params.entry_timeframe, context_timeframe=params.entry_timeframe,
        )
        return Signal(
            instrument=view.instrument, direction=direction, strategy=self.name,
            timeframe=params.entry_timeframe, created_at=view.as_of, entry=entry,
            stop_loss=stop, take_profits=(TakeProfit(price=target, fraction=Decimal(1)),),
            score=self._scorecard.assess(setup),
            rationale=(
                f"MACD crossed {'above' if direction is Direction.LONG else 'below'} "
                "its signal line",
                *self._scorecard.explain(setup),
            ),
        )


@dataclass(frozen=True, slots=True)
class AdxTrendParams:
    fast: int = 20
    slow: int = 50
    adx_period: int = 14
    adx_floor: float = 25.0
    entry_timeframe: Timeframe = Timeframe.H1
    atr_period: int = 14
    stop_atr: Decimal = Decimal(2)
    target_atr: Decimal = Decimal(3)


class AdxTrend:
    """A moving-average cross, taken only while ADX says a trend exists."""

    name = "adx_trend"

    def __init__(self, params: AdxTrendParams | None = None) -> None:
        self.params = params or AdxTrendParams()
        self._scorecard = Scorecard.of(*_CARD)

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe,)

    @property
    def warmup_bars(self) -> int:
        return max(self.params.slow, self.params.adx_period * 4) * 3

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            bars = view.bars(params.entry_timeframe)
            width = atr(bars, params.atr_period).last_or_none
            strength = adx(bars, params.adx_period).adx.last_or_none
        except InsufficientDataError:
            return None
        if width is None or width <= 0 or strength is None:
            return None
        # The whole premise: trade the cross only while a trend is present, and
        # sit out the rest, which is where a trend rule bleeds on a ranging pair.
        if strength < params.adx_floor:
            return None

        closes = bars.close_floats
        fast_now = ema(closes, params.fast).last_or_none
        slow_now = sma(closes, params.slow).last_or_none
        if fast_now is None or slow_now is None or len(closes) < params.slow + 2:
            return None
        fast_prev = ema(closes[:-1], params.fast).last_or_none
        slow_prev = sma(closes[:-1], params.slow).last_or_none
        if fast_prev is None or slow_prev is None:
            return None

        if fast_prev <= slow_prev and fast_now > slow_now:
            direction = Direction.LONG
        elif fast_prev >= slow_prev and fast_now < slow_now:
            direction = Direction.SHORT
        else:
            return None

        entry = bars.last.close
        bracket = _bracket(view, direction, entry, width, params.stop_atr, params.target_atr)
        if bracket is None:
            return None
        stop, target = bracket
        setup = SetupContext(
            view=view, direction=direction, entry=entry, stop_loss=stop,
            entry_timeframe=params.entry_timeframe, context_timeframe=params.entry_timeframe,
        )
        return Signal(
            instrument=view.instrument, direction=direction, strategy=self.name,
            timeframe=params.entry_timeframe, created_at=view.as_of, entry=entry,
            stop_loss=stop, take_profits=(TakeProfit(price=target, fraction=Decimal(1)),),
            score=self._scorecard.assess(setup),
            rationale=(
                f"{params.fast}/{params.slow} cross with ADX {strength:.1f} "
                f"above {params.adx_floor}",
                *self._scorecard.explain(setup),
            ),
        )

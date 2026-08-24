"""RSI(2) pullback: buy the dip inside an established trend.

The Connors short-term-reversal design, and the clearest example in this book of
"small consistent wins": a trend filter decides direction, a very short RSI picks
the entry, and the target is close enough that the trade resolves in a handful of
bars. Its published character is a **high strike rate with a reward below one** —
it wins often and loses more per loss than it makes per win, which is the shape
this whole family shares.

That shape is why it is included as a test rather than as a hope. A system with a
70% strike rate and a 0.5 reward-to-risk breaks even at 66.7%; every basis point
of spread moves that breakeven, and the margin between "profitable" and "a busy
way to pay the broker" is thinner than the modelling error in most backtests.
**This strategy is the one most sensitive to the spread assumption in the whole
book, and should never be judged on an optimistic one.**

Three parts, all conventional and deliberately so:

1. **Trend filter** — price above a long moving average for longs. Connors uses
   200 periods; mean reversion against a trend is a different trade with a much
   fatter left tail.
2. **The stretch** — RSI over two periods below a low threshold. Two periods is
   almost a raw price comparison, which is the point: it marks a sharp dislocation
   rather than a slow drift.
3. **The exit** — a target roughly one ATR away, with a wider stop. Connors exits
   on a short moving average rather than a fixed target, which this framework
   cannot express at signal time; an ATR target is the honest approximation and
   is stated as such rather than presented as the original system.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.indicators.momentum import rsi
from apex.domain.indicators.trend import sma
from apex.domain.indicators.volatility import atr
from apex.domain.market import MarketView
from apex.domain.scoring.evidence import (
    MomentumPosture,
    RewardQuality,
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

__all__ = ["Rsi2Params", "Rsi2Pullback"]


@dataclass(frozen=True, slots=True)
class Rsi2Params:
    """Configuration for :class:`Rsi2Pullback`.

    Args:
        trend_period: Moving average defining the side to trade. Long only above
            it, short only below.
        rsi_period: Two, as published. Longer periods smooth away the very
            dislocation being traded.
        oversold: RSI below this is the long trigger; ``100 - oversold`` mirrors
            it for shorts.
        target_atr: Distance to the target, in ATRs. Small by design.
        stop_atr: Distance to the stop. Wider than the target — that is the
            trade-off this family makes, and pretending otherwise by using a
            tight stop turns a high strike rate into a low one.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    trend_period: int = 200
    rsi_period: int = 2
    oversold: float = 10.0
    atr_period: int = 14
    target_atr: Decimal = Decimal("1.0")
    stop_atr: Decimal = Decimal("2.0")


class Rsi2Pullback:
    """Short-term reversals in the direction of a long trend."""

    def __init__(self, params: Rsi2Params | None = None) -> None:
        self.params = params or Rsi2Params()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            MomentumPosture(favour_extremes=True),
            VolatilityRegime(),
            RewardQuality(),
        )

    name = "rsi2_pullback"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe, self.params.context_timeframe)

    @property
    def warmup_bars(self) -> int:
        # The long average never fully forgets its seed, so give it room.
        return max(self.params.trend_period * 3, self.params.atr_period * 20)

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        needed = params.trend_period + params.atr_period + 5
        try:
            bars = view.require(params.entry_timeframe, needed)
            view.require(params.context_timeframe, params.atr_period)
        except InsufficientDataError:
            return None

        closes = bars.close_floats
        trend = sma(closes, params.trend_period).last
        stretch = rsi(closes, params.rsi_period).last
        band = atr(bars, params.atr_period).last
        if band <= 0:
            return None

        close = bars.last.close
        price = float(close)
        if price > trend and stretch < params.oversold:
            direction = Direction.LONG
        elif price < trend and stretch > 100.0 - params.oversold:
            direction = Direction.SHORT
        else:
            return None

        target_distance = view.instrument.to_price(band * float(params.target_atr))
        stop_distance = view.instrument.to_price(band * float(params.stop_atr))
        stop = view.instrument.round_price(close - stop_distance * direction.sign)
        target = view.instrument.round_price(close + target_distance * direction.sign)
        if abs(close - stop) <= 0:
            return None

        targets = (TakeProfit(price=target, fraction=Decimal(1), label="1 ATR"),)
        setup = SetupContext(
            view=view,
            direction=direction,
            entry=close,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            context_timeframe=params.context_timeframe,
            take_profits=targets,
        )
        score = self._scorecard.assess(setup)

        return Signal(
            instrument=view.instrument,
            direction=direction,
            strategy=self.name,
            timeframe=params.entry_timeframe,
            created_at=view.as_of,
            entry=close,
            stop_loss=stop,
            score=score,
            take_profits=targets,
            rationale=(
                f"RSI({params.rsi_period}) at {stretch:.1f} against a "
                f"{params.trend_period}-period trend",
                *self._scorecard.explain(setup),
            ),
        )

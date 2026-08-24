"""The continuation patterns, which the first version left out.

:mod:`~apex.domain.strategies.chart_patterns` covers the reversal shapes —
double tops and bottoms, head and shoulders. Those are half the textbook. The
other half are *continuation* patterns, and they are a different claim: not that
the trend is ending, but that it paused, and that the pause has a measurable
shape and a measurable objective.

Four are implemented, all defined from confirmed swings so none can be
recognised before the bars forming it have closed:

* **Ascending / descending triangle.** A flat edge that price keeps testing and
  a sloping edge that keeps cutting into it. The flat edge is the trigger; the
  slope is what says pressure is building against it.
* **Symmetrical triangle / wedge.** Both edges converging. Direction is taken
  from the prevailing trend rather than guessed, because a symmetrical shape is
  by construction directionless until it breaks.
* **Rectangle.** A range with parallel edges, traded on the break of either.
* **Flag.** A sharp move — the pole — followed by a shallow counter-drift, taken
  on resumption. The pole must be genuinely steep, or every ordinary pullback
  qualifies and the pattern means nothing.

**Two rules applied to all of them**, and they are what separates this from
drawing lines on a chart:

1. **The break must close through the edge**, not merely touch it. An intrabar
   poke that closes back inside is the pattern holding, not breaking.
2. **The objective is the measured move** — the pattern's own height projected
   from the break — and the reward-to-risk floor is applied to it. A pattern
   whose measured move does not pay for its own stop is refused rather than
   given a target that suits the trade.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.bar import BarSeries
from apex.domain.indicators.structure import (
    StructureTrend,
    SwingKind,
    find_swings,
    market_structure,
)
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

__all__ = ["ChartPatternsV2", "ChartPatternsV2Params"]


@dataclass(frozen=True, slots=True)
class ChartPatternsV2Params:
    """Settings.

    Attributes:
        entry_timeframe: Where patterns are read.
        swing_strength: Bars either side of a confirmed swing.
        lookback: Bars scanned.
        flat_tolerance_atr: How level two swings must be to count as a flat edge.
        pole_atr: How far a flag's pole must travel, in ATR, before the drift
            after it is a flag rather than an ordinary pullback.
        stop_atr: Padding beyond the pattern's invalidation point.
        min_reward: Reward-to-risk floor, applied to the measured move.
        atr_period: ATR lookback.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    swing_strength: int = 3
    lookback: int = 300
    flat_tolerance_atr: Decimal = Decimal("0.4")
    pole_atr: Decimal = Decimal("3.0")
    stop_atr: Decimal = Decimal("0.5")
    min_reward: Decimal = Decimal("1.5")
    atr_period: int = 14


class ChartPatternsV2:
    """Triangles, wedges, rectangles and flags, on a confirmed close through the edge."""

    def __init__(self, params: ChartPatternsV2Params | None = None) -> None:
        self.params = params or ChartPatternsV2Params()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            VolatilityRegime(),
        )

    name = "chart_patterns_v2"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe,)

    @property
    def warmup_bars(self) -> int:
        return max(
            self.params.lookback + self.params.swing_strength * 2,
            self.params.atr_period * 20,
        )

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def _shape(
        self, bars: BarSeries, width: Decimal, trend: StructureTrend
    ) -> tuple[str, Direction, Decimal, Decimal, Decimal] | None:
        """Identify a pattern that has just broken.

        Returns ``(name, direction, edge, height, invalidation)``.
        """
        params = self.params
        try:
            swings = find_swings(bars, strength=params.swing_strength, confirmed_only=True)
        except InsufficientDataError:
            return None
        highs = [s for s in swings if s.kind is SwingKind.HIGH][-3:]
        lows = [s for s in swings if s.kind is SwingKind.LOW][-3:]
        if len(highs) < 2 or len(lows) < 2:
            return None

        flat = width * params.flat_tolerance_atr
        close = bars.last.close
        prior = bars[-2].close
        top, bottom = highs[-1].price, lows[-1].price
        height = max(h.price for h in highs) - min(low.price for low in lows)
        if height <= 0:
            return None

        highs_flat = abs(highs[-1].price - highs[-2].price) <= flat
        lows_flat = abs(lows[-1].price - lows[-2].price) <= flat
        highs_falling = highs[-1].price < highs[-2].price - flat
        lows_rising = lows[-1].price > lows[-2].price + flat

        # A break is a close through the edge, having been inside on the bar before.
        broke_up = close > top and prior <= top
        broke_down = close < bottom and prior >= bottom

        if highs_flat and lows_rising and broke_up:
            return "ascending triangle", Direction.LONG, top, height, lows[-1].price
        if lows_flat and highs_falling and broke_down:
            return "descending triangle", Direction.SHORT, bottom, height, highs[-1].price
        if highs_flat and lows_flat:
            if broke_up:
                return "rectangle", Direction.LONG, top, height, lows[-1].price
            if broke_down:
                return "rectangle", Direction.SHORT, bottom, height, highs[-1].price
        if highs_falling and lows_rising:
            # Converging and directionless by construction: the prevailing trend
            # decides which break is the one worth taking.
            if broke_up and trend is not StructureTrend.DOWNTREND:
                return "symmetrical triangle", Direction.LONG, top, height, lows[-1].price
            if broke_down and trend is not StructureTrend.UPTREND:
                return "symmetrical triangle", Direction.SHORT, bottom, height, highs[-1].price

        # Flag: a steep pole, then a shallow drift, then resumption.
        pole = width * params.pole_atr
        window = list(bars.bars)[-40:]
        if len(window) >= 20:
            leg_up = window[-10].close - min(c.low for c in window[:-10])
            leg_down = max(c.high for c in window[:-10]) - window[-10].close
            if leg_up >= pole and broke_up and trend is not StructureTrend.DOWNTREND:
                return "bull flag", Direction.LONG, top, leg_up, lows[-1].price
            if leg_down >= pole and broke_down and trend is not StructureTrend.UPTREND:
                return "bear flag", Direction.SHORT, bottom, leg_down, highs[-1].price
        return None

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            full = view.bars(params.entry_timeframe)
        except InsufficientDataError:
            return None
        if len(full) < params.lookback + params.swing_strength * 2 + 4:
            return None

        bars = full.tail(params.lookback)
        width = atr(bars, params.atr_period).last_or_none
        if width is None or width <= 0:
            return None
        width = Decimal(str(width))

        structure = market_structure(bars, strength=params.swing_strength)
        found = self._shape(bars, width, structure.trend)
        if found is None:
            return None
        name, direction, edge, height, invalidation = found

        instrument = view.instrument
        entry = bars.last.close
        pad = width * params.stop_atr
        if direction is Direction.LONG:
            stop = instrument.round_price(invalidation - pad)
            target = instrument.round_price(edge + height)
        else:
            stop = instrument.round_price(invalidation + pad)
            target = instrument.round_price(edge - height)
        if (direction is Direction.LONG and stop >= entry) or (
            direction is Direction.SHORT and stop <= entry
        ):
            return None
        risk = abs(entry - stop)
        if risk <= 0 or abs(target - entry) < risk * params.min_reward:
            return None

        targets = (TakeProfit(price=target, fraction=Decimal(1)),)
        setup = SetupContext(
            view=view,
            direction=direction,
            entry=entry,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            context_timeframe=params.entry_timeframe,
            take_profits=targets,
        )
        return Signal(
            instrument=instrument,
            direction=direction,
            strategy=self.name,
            timeframe=params.entry_timeframe,
            created_at=view.as_of,
            entry=entry,
            stop_loss=stop,
            score=self._scorecard.assess(setup),
            take_profits=targets,
            rationale=(
                f"{name}: closed through the edge at {edge}",
                f"measured move of {height} projected to {target}",
                *self._scorecard.explain(setup),
            ),
        )

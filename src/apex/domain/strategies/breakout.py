"""Breakout: enter when a range gives way.

**The problem with breakouts is that most of them fail**, and the ones that fail
look identical to the ones that work at the moment of the break. What separates
them is what came *before*: a break out of a genuine compression — a range that
has narrowed, with volatility contracting — resolves far more often than a break
of a level price has been wandering across.

So the compression is the gate, not the break. A break with no compression
behind it is not a setup here, however clean it looks.

**Where the stop goes.** Back inside the range. That is what invalidation means
for a breakout: price returning to where it came from says the break was noise.
A stop placed at an ATR multiple below entry has no such meaning and gets hit by
the retest that most successful breakouts make.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise

from apex.domain.bar import BarSeries
from apex.domain.indicators.structure import price_range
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

__all__ = ["Breakout", "BreakoutParams"]


@dataclass(frozen=True, slots=True)
class BreakoutParams:
    """Configuration for :class:`Breakout`.

    Args:
        range_lookback: Bars defining the range being broken.
        max_efficiency: The compression gate. Kaufman's efficiency ratio over
            ``range_lookback`` bars: net movement divided by the distance
            actually travelled. A steady trend scores 1.0 — it went straight
            there — while a market chopping inside a range scores near zero.
            ``0.35`` admits genuine consolidations and rejects trends.
        stop_inside_range: How far back inside the range to place the stop, as a
            fraction of the range's height. Placing it exactly at the boundary
            gets hit by the retest that most real breakouts make.
        min_break_atr: How far beyond the range price must close, in ATRs, for
            the break to count. A close one tick past the high is not a break.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    range_lookback: int = 20
    max_efficiency: float = 0.35
    atr_period: int = 14
    stop_inside_range: Decimal = Decimal("0.25")
    min_break_atr: Decimal = Decimal("0.25")
    targets: tuple[tuple[Decimal, Decimal], ...] = (
        (Decimal(2), Decimal("0.5")),
        (Decimal(3), Decimal("0.5")),
    )


class Breakout:
    """Trades expansions out of compressed ranges."""

    def __init__(self, params: BreakoutParams | None = None) -> None:
        self.params = params or BreakoutParams()
        # No TrendStrength here. A breakout out of a compression happens with
        # ADX low by construction, so scoring it would award near-zero every
        # time — a constant, and the mirror image of the defect that scoring a
        # gate produces.
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            MomentumPosture(favour_extremes=False),
            VolatilityRegime(),
            RewardQuality(),
        )

    name = "breakout"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe, self.params.context_timeframe)

    @property
    def warmup_bars(self) -> int:
        return max(self.params.range_lookback * 5, self.params.atr_period * 20)

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        needed = params.range_lookback + params.atr_period + 2
        try:
            bars = view.require(params.entry_timeframe, needed)
            view.require(params.context_timeframe, params.range_lookback)
        except InsufficientDataError:
            return None

        if not self._is_compressed(bars):
            return None

        band = atr(bars, params.atr_period).last
        margin = view.instrument.to_price(band * float(params.min_break_atr))

        # The range excludes the breaking bar. Including it would measure a range
        # that contains its own break, and nothing would ever look like a
        # breakout.
        low, high = price_range(bars[:-1], params.range_lookback)
        close = bars.last.close

        if close > high + margin:
            direction = Direction.LONG
        elif close < low - margin:
            direction = Direction.SHORT
        else:
            return None

        height = high - low
        if height <= 0:
            return None

        stop = self._stop_price(direction, low, high, height, view)
        risk = abs(close - stop)
        if risk <= 0:
            return None

        targets = tuple(
            TakeProfit(
                price=view.instrument.round_price(close + risk * multiple * direction.sign),
                fraction=fraction,
                label=f"{multiple}R",
            )
            for multiple, fraction in params.targets
        )

        context = SetupContext(
            view=view,
            direction=direction,
            entry=close,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            context_timeframe=params.context_timeframe,
            take_profits=targets,
        )
        score = self._scorecard.assess(context)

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
                f"broke a {params.range_lookback}-bar range of {low} to {high}",
                *self._scorecard.explain(context),
            ),
        )

    def _is_compressed(self, bars: BarSeries) -> bool:
        """Has price been going nowhere? The gate.

        Kaufman's efficiency ratio: how far price ended from where it started,
        divided by how far it actually travelled to get there. A market that
        climbed steadily scores 1.0 — every step went the same way. A market
        chopping inside a range scores near zero, because the travelling
        cancelled out.

        This replaced a Bollinger-bandwidth percentile, which looked reasonable
        and was wrong in a specific and expensive way: bandwidth is normalised by
        the middle band, so in a steady uptrend the denominator grows while
        realised deviation does not, and the reading *narrows* monotonically. A
        percentile test on it therefore called every bar of a runaway trend a
        compression — precisely inverting the gate's purpose.
        """
        window = bars.tail(self.params.range_lookback + 1)
        if len(window) < self.params.range_lookback + 1:
            return False
        closes = window.close_floats
        net = abs(closes[-1] - closes[0])
        travelled = sum(
            abs(later - earlier) for earlier, later in pairwise(closes)
        )
        if travelled <= 0:
            # Price did not move at all. Not a compression to break out of — a
            # halt, or a synthetic series.
            return False
        return net / travelled <= self.params.max_efficiency

    def _stop_price(
        self,
        direction: Direction,
        low: Decimal,
        high: Decimal,
        height: Decimal,
        view: MarketView,
    ) -> Decimal:
        """Back inside the range, by a fraction of its height.

        Invalidation for a breakout is price returning to where it came from. An
        ATR-based stop below entry carries no such meaning and sits exactly
        where the retest goes.
        """
        depth = height * self.params.stop_inside_range
        if direction is Direction.LONG:
            return view.instrument.round_price(high - depth)
        return view.instrument.round_price(low + depth)

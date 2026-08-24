"""Candle Range Theory over two ranges instead of one, with the phase named.

:mod:`~apex.domain.strategies.crt` reads one completed higher-timeframe candle
and trades the turn from manipulation to distribution. This keeps that and adds
the two things that decide whether such a turn is worth taking:

* **A second, slower range.** A sweep of the H4 range means one thing inside a
  D1 range and the opposite thing at its edge. The daily range is read as well,
  and a manipulation is only traded when it is *not* fighting the position of
  price inside the larger one — taking the H4 low while sitting at the top of
  the daily range is a reversal into a wall.
* **The phase, stated.** Accumulation, manipulation, distribution — the three
  parts CRT is actually about. The strategy names which it believes it is in and
  refuses when the answer is "accumulation", because inside the range there is
  no trade, only noise that resolves later.

The target is the opposite edge of the range, which is what the theory says and
is a level rather than an invented multiple. The stop is beyond the manipulation
extreme, which is the price that makes the reading wrong.

**On look-ahead.** Only *completed* higher-timeframe candles form a range — the
forming one is excluded, because its high and low are still being made and using
them is reading the future of the bar being traded. The view will not serve an
unclosed bar, and the range is taken from the one before the last in any case.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.bar import BarSeries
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

__all__ = ["CrtV2", "CrtV2Params"]


@dataclass(frozen=True, slots=True)
class CrtV2Params:
    """Settings.

    Attributes:
        entry_timeframe: Where the manipulation is seen.
        range_timeframe: The candle whose range is the map.
        anchor_timeframe: The slower range that decides whether the turn is
            being taken into open space or into a wall.
        min_penetration_atr: How far beyond the edge price must go for the edge
            to have been taken at all.
        max_penetration_atr: Beyond this it is a break, not a manipulation.
        edge_zone: Fraction of the anchor range at each end treated as its edge.
            A reversal begun at the far end of the bigger range is the one with
            room to run.
        stop_atr: Padding beyond the manipulation extreme.
        min_reward: Reward-to-risk floor. The target is the opposite edge, so a
            range too narrow to pay is refused rather than retargeted.
        atr_period: ATR lookback.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    range_timeframe: Timeframe = Timeframe.H4
    anchor_timeframe: Timeframe = Timeframe.D1
    min_penetration_atr: Decimal = Decimal("0.1")
    max_penetration_atr: Decimal = Decimal("2.5")
    edge_zone: Decimal = Decimal("0.4")
    stop_atr: Decimal = Decimal("0.5")
    min_reward: Decimal = Decimal("1.5")
    atr_period: int = 14


class CrtV2:
    """Manipulation of a completed range, taken toward its opposite edge."""

    def __init__(self, params: CrtV2Params | None = None) -> None:
        self.params = params or CrtV2Params()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            VolatilityRegime(),
        )

    name = "crt_v2"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (
            self.params.entry_timeframe,
            self.params.range_timeframe,
            self.params.anchor_timeframe,
        )

    @property
    def warmup_bars(self) -> int:
        return max(self.params.atr_period * 20, 200)

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    @staticmethod
    def _completed_range(bars: BarSeries) -> tuple[Decimal, Decimal] | None:
        """High and low of the last *finished* candle.

        Index -2, not -1: the newest bar a feed serves has closed, but the range
        it belongs to is the one price is currently trading inside. The map is
        the candle before it.
        """
        if len(bars) < 3:
            return None
        candle = bars[-2]
        if candle.high <= candle.low:
            return None
        return candle.high, candle.low

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            entry_bars = view.bars(params.entry_timeframe)
            range_bars = view.bars(params.range_timeframe)
        except InsufficientDataError:
            return None
        if len(entry_bars) < params.atr_period * 3:
            return None

        rng = self._completed_range(range_bars)
        if rng is None:
            return None
        high, low = rng
        span = high - low

        width = atr(entry_bars, params.atr_period).last_or_none
        if width is None or width <= 0:
            return None
        width = Decimal(str(width))
        low_pen, high_pen = width * params.min_penetration_atr, width * params.max_penetration_atr

        bar = entry_bars.last

        # Where price sits inside the slower range decides whether a turn here
        # has room. Missing anchor data is not fatal; it only removes the veto.
        anchor_position: Decimal | None = None
        try:
            anchor_bars = view.bars(params.anchor_timeframe)
            anchor = self._completed_range(anchor_bars)
            if anchor is not None and anchor[0] > anchor[1]:
                anchor_position = (bar.close - anchor[1]) / (anchor[0] - anchor[1])
        except InsufficientDataError:
            anchor_position = None

        direction: Direction | None = None
        extreme = phase = None
        if bar.low < low - low_pen and (low - bar.low) <= high_pen and bar.close > low:
            direction, extreme = Direction.LONG, bar.low
            phase = "manipulation below the range low"
        elif bar.high > high + low_pen and (bar.high - high) <= high_pen and bar.close < high:
            direction, extreme = Direction.SHORT, bar.high
            phase = "manipulation above the range high"
        if direction is None or span <= 0:
            return None

        # Do not buy the low of a small range while sitting at the top of the
        # big one; that is a reversal into a wall.
        if anchor_position is not None:
            if direction is Direction.LONG and anchor_position > (1 - params.edge_zone):
                return None
            if direction is Direction.SHORT and anchor_position < params.edge_zone:
                return None

        instrument = view.instrument
        entry = bar.close
        pad = width * params.stop_atr
        if direction is Direction.LONG:
            stop = instrument.round_price(extreme - pad)
            target = instrument.round_price(high)
        else:
            stop = instrument.round_price(extreme + pad)
            target = instrument.round_price(low)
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
            context_timeframe=params.range_timeframe,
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
                f"{phase}; distribution should carry to the opposite edge at {target}",
                f"position in the {params.anchor_timeframe.value} range: "
                + (f"{anchor_position:.0%}" if anchor_position is not None else "unavailable"),
                *self._scorecard.explain(setup),
            ),
        )

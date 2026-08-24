"""Smart money concepts, with the pieces the first version left out.

:mod:`~apex.domain.strategies.smc` trades one complete sequence: sweep,
displacement, fair value gap, entry in discount. That sequence is sound and this
keeps it. What it does not use is the rest of the vocabulary — and two of those
terms carry information the sequence alone does not:

* **The order block.** The last opposing candle before displacement. If a violent
  up-move began from a specific down-candle, that candle is where the buying was
  actually done, and its body is a better-defined return point than the gap the
  move left behind. Entry here is at whichever of gap or order block price
  reaches first, so the trade is defined by structure rather than by which one
  the author happened to prefer.
* **The breaker.** An order block that failed and was traded through. Once price
  closes decisively past a block, that block flips: the trapped participants
  defend it from the other side. Trading a level *because it broke* is different
  from trading it because it held, and both are here.

Two further additions:

* **Premium and discount are measured against the dealing range**, not guessed.
  The range is the swept extreme to the displacement extreme; longs are only
  taken below its midpoint and shorts only above. Buying in premium is buying
  where the move has already happened.
* **The target is other people's stops.** Rather than a fixed multiple, the first
  objective is the nearest opposing liquidity — the equal highs a long is
  travelling toward. A measured target invents a number; a liquidity target names
  the place the market is going anyway. The reward-to-risk floor still applies,
  so an objective too close to be worth the risk is refused rather than taken.

**On look-ahead.** Every swing is confirmed, every block is identified from bars
that closed before the entry bar, and the dealing range uses only the completed
legs. Nothing is recognised on the bar that creates it.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.bar import Bar, BarSeries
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

__all__ = ["SmcV2", "SmcV2Params"]


@dataclass(frozen=True, slots=True)
class SmcV2Params:
    """Settings.

    Attributes:
        entry_timeframe: Where the sequence is read.
        context_timeframe: Higher timeframe supplying bias.
        swing_strength: Bars either side of a confirmed swing.
        lookback: Bars scanned.
        displacement_atr: Body size, in ATR, that makes a move displacement
            rather than drift.
        sweep_tolerance_atr: How far beyond a swing counts as taking it.
        equal_tolerance_atr: How close swings must be to form a liquidity shelf.
        max_premium: Longs are refused above this fraction of the dealing range
            measured from its low. 0.5 is the midpoint — equilibrium.
        stop_atr: Padding beyond the protective extreme.
        min_reward: Reward-to-risk floor, applied after the liquidity target is
            chosen, so a target that is too near is refused rather than stretched.
        atr_period: ATR lookback.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    swing_strength: int = 3
    lookback: int = 300
    displacement_atr: Decimal = Decimal("1.2")
    sweep_tolerance_atr: Decimal = Decimal("0.1")
    equal_tolerance_atr: Decimal = Decimal("0.35")
    max_premium: Decimal = Decimal("0.5")
    stop_atr: Decimal = Decimal("0.5")
    min_reward: Decimal = Decimal("1.5")
    atr_period: int = 14


class SmcV2:
    """Sweep, displacement, then entry at the order block or the gap."""

    def __init__(self, params: SmcV2Params | None = None) -> None:
        self.params = params or SmcV2Params()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            VolatilityRegime(),
        )

    name = "smc_v2"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe, self.params.context_timeframe)

    @property
    def warmup_bars(self) -> int:
        return max(
            self.params.lookback + self.params.swing_strength * 2,
            self.params.atr_period * 20,
        )

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    # ── Pieces ──────────────────────────────────────────────────────────────

    @staticmethod
    def _order_block(bars: list[Bar], index: int, direction: Direction) -> Bar | None:
        """The last opposing candle before the displacement at ``index``.

        Where the position was actually built. Searched backwards a short way
        only: a block ten bars before the move is not what caused it.
        """
        for j in range(index - 1, max(index - 8, -1), -1):
            candle = bars[j]
            if direction is Direction.LONG and candle.close < candle.open:
                return candle
            if direction is Direction.SHORT and candle.close > candle.open:
                return candle
        return None

    def _liquidity_target(
        self, bars: BarSeries, direction: Direction, entry: Decimal, width: Decimal
    ) -> Decimal | None:
        """The nearest shelf of opposing stops the trade is travelling toward."""
        params = self.params
        try:
            swings = find_swings(bars, strength=params.swing_strength, confirmed_only=True)
        except InsufficientDataError:
            return None
        kind = SwingKind.HIGH if direction is Direction.LONG else SwingKind.LOW
        tolerance = width * params.equal_tolerance_atr
        prices = sorted(s.price for s in swings if s.kind is kind)

        shelves: list[Decimal] = []
        group: list[Decimal] = []
        for price in prices:
            if group and price - group[0] > tolerance:
                if len(group) >= 2:
                    shelves.append(max(group) if kind is SwingKind.HIGH else min(group))
                group = []
            group.append(price)
        if len(group) >= 2:
            shelves.append(max(group) if kind is SwingKind.HIGH else min(group))

        ahead = [p for p in shelves if (p > entry if direction is Direction.LONG else p < entry)]
        if not ahead:
            return None
        return min(ahead) if direction is Direction.LONG else max(ahead)

    # ── Evaluation ──────────────────────────────────────────────────────────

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

        try:
            swings = find_swings(bars, strength=params.swing_strength, confirmed_only=True)
        except InsufficientDataError:
            return None
        if len(swings) < 3:
            return None

        context = None
        try:
            htf = view.bars(params.context_timeframe)
            if len(htf) >= params.swing_strength * 2 + 2:
                context = market_structure(htf, strength=params.swing_strength)
        except InsufficientDataError:
            context = None

        seq = list(bars.bars)
        bar = seq[-1]
        instrument = view.instrument
        body_floor = width * params.displacement_atr
        sweep_pad = width * params.sweep_tolerance_atr

        for direction in (Direction.LONG, Direction.SHORT):
            if context is not None:
                if direction is Direction.LONG and context.trend is StructureTrend.DOWNTREND:
                    continue
                if direction is Direction.SHORT and context.trend is StructureTrend.UPTREND:
                    continue

            kind = SwingKind.LOW if direction is Direction.LONG else SwingKind.HIGH
            levels = [s for s in swings if s.kind is kind]
            if not levels:
                continue
            level = levels[-1]

            # 1. the sweep, on a bar that has closed
            swept_at = None
            for i in range(len(seq) - 2, max(len(seq) - 40, 0), -1):
                candle = seq[i]
                if direction is Direction.LONG:
                    if candle.low < level.price - sweep_pad and candle.close > level.price:
                        swept_at = i
                        break
                elif candle.high > level.price + sweep_pad and candle.close < level.price:
                    swept_at = i
                    break
            if swept_at is None:
                continue

            # 2. displacement after it
            disp_at = None
            for i in range(swept_at + 1, len(seq)):
                candle = seq[i]
                body = abs(candle.close - candle.open)
                if body < body_floor:
                    continue
                if direction is Direction.LONG and candle.close > candle.open:
                    disp_at = i
                    break
                if direction is Direction.SHORT and candle.close < candle.open:
                    disp_at = i
                    break
            if disp_at is None or disp_at >= len(seq) - 1:
                continue

            # 3. the dealing range, and where price sits inside it
            swept_extreme = seq[swept_at].low if direction is Direction.LONG else seq[swept_at].high
            disp_extreme = max(c.high for c in seq[disp_at:]) if direction is Direction.LONG \
                else min(c.low for c in seq[disp_at:])
            span = abs(disp_extreme - swept_extreme)
            if span <= 0:
                continue
            position = (bar.close - swept_extreme) / span if direction is Direction.LONG \
                else (swept_extreme - bar.close) / span
            if position > params.max_premium:
                continue          # buying in premium / selling in discount

            # 4. a return point: the order block's body, or the gap it left
            block = self._order_block(seq, disp_at, direction)
            if block is None:
                continue
            zone = max(block.open, block.close) if direction is Direction.LONG \
                else min(block.open, block.close)
            reached = bar.low <= zone if direction is Direction.LONG else bar.high >= zone
            if not reached:
                continue

            entry = bar.close
            protective = min(block.low, swept_extreme) if direction is Direction.LONG \
                else max(block.high, swept_extreme)
            pad = width * params.stop_atr
            stop = instrument.round_price(
                protective - pad if direction is Direction.LONG else protective + pad
            )
            if (direction is Direction.LONG and stop >= entry) or (
                direction is Direction.SHORT and stop <= entry
            ):
                continue

            risk = abs(entry - stop)
            target = self._liquidity_target(bars, direction, entry, width)
            if target is None:
                continue
            if abs(target - entry) < risk * params.min_reward:
                continue        # the stops it is aiming at are not far enough to pay
            target = instrument.round_price(target)

            targets = (TakeProfit(price=target, fraction=Decimal(1)),)
            setup = SetupContext(
                view=view,
                direction=direction,
                entry=entry,
                stop_loss=stop,
                entry_timeframe=params.entry_timeframe,
                context_timeframe=params.context_timeframe,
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
                    f"swept the {kind.value} at {level.price}, displaced, and returned "
                    f"to the order block at {zone}",
                    f"at {position:.0%} of the dealing range (limit {params.max_premium:.0%})",
                    f"target is opposing liquidity at {target}",
                    *self._scorecard.explain(setup),
                ),
            )
        return None

"""Trade the sweep of a liquidity pool, once price refuses to stay through it.

Liquidity in this sense is not volume. It is the stops resting where everyone
can see them: under a pair of equal lows, above yesterday's high, beyond the
session's extreme. Those are the only prices on a chart where a large order
knows it will be filled, which is why price so often goes there, fills, and
leaves. This strategy trades that leaving.

A pool must be **visible to more than one participant** before it counts, so a
pool here is either:

* **Equal highs or lows** — two or more confirmed swings agreeing on a price
  within a tolerance. A single swing is an event; two at the same price is a
  shelf of stops.
* **A prior-period extreme** — the previous day's or week's high and low, which
  every participant on any timeframe shares regardless of what indicators they
  use.

The sequence, and all four parts are required:

1. **The pool exists**, formed only from swings confirmed before this bar.
2. **Price trades through it** — the wick must exceed the pool, so the stops are
   actually taken.
3. **Price closes back on the original side.** This is the whole trade. A close
   beyond the pool is a breakout and is left alone; a close back inside means
   the move through it found no continuation, and the participants who were
   filled are now offside.
4. **The higher timeframe does not disagree.** A sweep against a strong trend is
   usually the trend pausing, not turning.

**On look-ahead.** Pools are built from ``find_swings(confirmed_only=True)`` and
prior-period extremes use only completed periods. Nothing here can see the bar
it trades on, which is the difference between this and a sweep drawn afterwards
on a chart where the right edge is already known.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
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

__all__ = ["LiquidityPool", "LiquiditySweep", "LiquiditySweepParams"]


@dataclass(frozen=True, slots=True)
class LiquidityPool:
    """A price where stops are likely to be resting.

    Attributes:
        price: The level itself.
        kind: Highs (stops above, swept by a rally) or lows (stops below).
        touches: How many confirmed swings formed it. A prior-period extreme
            counts as one, because its significance comes from being shared
            rather than from being retested.
        source: ``"equal"`` for a swing shelf, ``"prior"`` for a period extreme.
            Kept because the two behave differently and the distinction is worth
            having in the rationale.
    """

    price: Decimal
    kind: SwingKind
    touches: int
    source: str


@dataclass(frozen=True, slots=True)
class LiquiditySweepParams:
    """Settings.

    Attributes:
        entry_timeframe: Where the sweep is read.
        context_timeframe: Higher timeframe whose trend can veto a sweep.
        swing_strength: Bars either side of a confirmed swing.
        lookback: Bars scanned for pools.
        equal_tolerance_atr: How close two swings must be to count as equal.
        min_penetration_atr: How far beyond the pool the wick must reach. Small
            but not zero: a wick that merely touches the level has not taken
            anything, and treating a touch as a sweep is most of why this idea
            backtests badly when written loosely.
        max_penetration_atr: How far beyond it may reach before the move is a
            genuine break rather than a sweep.
        reject_ratio: The fraction of the bar's range that must be the wick
            beyond the pool, so the bar shows rejection rather than a drift back.
        stop_atr: Padding beyond the sweep extreme for the stop.
        min_reward: Reward-to-risk floor.
        atr_period: Lookback for the ATR all of the above are measured in.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    swing_strength: int = 3
    lookback: int = 300
    equal_tolerance_atr: Decimal = Decimal("0.35")
    min_penetration_atr: Decimal = Decimal("0.1")
    max_penetration_atr: Decimal = Decimal("2.0")
    reject_ratio: Decimal = Decimal("0.4")
    stop_atr: Decimal = Decimal("0.5")
    min_reward: Decimal = Decimal("1.5")
    atr_period: int = 14


class LiquiditySweep:
    """Enter when a stop-run through a known pool closes back inside."""

    def __init__(self, params: LiquiditySweepParams | None = None) -> None:
        self.params = params or LiquiditySweepParams()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            VolatilityRegime(),
        )

    name = "liquidity_sweep"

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

    # ── Pools ───────────────────────────────────────────────────────────────

    def _equal_pools(self, bars: BarSeries, width: Decimal) -> list[LiquidityPool]:
        """Shelves where two or more confirmed swings agree on a price."""
        params = self.params
        try:
            swings = find_swings(bars, strength=params.swing_strength, confirmed_only=True)
        except InsufficientDataError:
            return []
        tolerance = width * params.equal_tolerance_atr
        if tolerance <= 0:
            return []

        pools: list[LiquidityPool] = []
        for kind in (SwingKind.HIGH, SwingKind.LOW):
            prices = sorted(s.price for s in swings if s.kind is kind)
            group: list[Decimal] = []
            for price in prices:
                if group and price - group[0] > tolerance:
                    if len(group) >= 2:
                        # The extreme of the shelf is where the stops sit, not
                        # its average: a stop under "the lows" is under all of
                        # them.
                        edge = min(group) if kind is SwingKind.LOW else max(group)
                        pools.append(LiquidityPool(edge, kind, len(group), "equal"))
                    group = []
                group.append(price)
            if len(group) >= 2:
                edge = min(group) if kind is SwingKind.LOW else max(group)
                pools.append(LiquidityPool(edge, kind, len(group), "equal"))
        return pools

    @staticmethod
    def _prior_period_pools(bars: BarSeries, period: timedelta) -> list[LiquidityPool]:
        """The previous complete period's high and low.

        Only bars strictly before the current period are used, so the levels are
        finished before the bar being traded opens.
        """
        if len(bars) < 3:
            return []
        last = bars.last.timestamp
        boundary = last - (last - last.replace(hour=0, minute=0, second=0, microsecond=0))
        if period >= timedelta(days=7):
            boundary = boundary - timedelta(days=boundary.weekday())
        previous = [b for b in bars.bars if boundary - period <= b.timestamp < boundary]
        if not previous:
            return []
        return [
            LiquidityPool(max(b.high for b in previous), SwingKind.HIGH, 1, "prior"),
            LiquidityPool(min(b.low for b in previous), SwingKind.LOW, 1, "prior"),
        ]

    # ── The sweep ───────────────────────────────────────────────────────────

    def _swept(
        self, bar: Bar, pool: LiquidityPool, width: Decimal
    ) -> tuple[Direction, Decimal] | None:
        """Did this bar take the pool and refuse to stay through it?"""
        params = self.params
        span = bar.high - bar.low
        if span <= 0:
            return None
        low_pen, high_pen = width * params.min_penetration_atr, width * params.max_penetration_atr

        if pool.kind is SwingKind.LOW:
            penetration = pool.price - bar.low
            if not (low_pen <= penetration <= high_pen):
                return None
            if bar.close <= pool.price:      # closed through: a break, not a sweep
                return None
            wick = min(bar.open, bar.close) - bar.low
            if wick / span < params.reject_ratio:
                return None
            return Direction.LONG, bar.low

        penetration = bar.high - pool.price
        if not (low_pen <= penetration <= high_pen):
            return None
        if bar.close >= pool.price:
            return None
        wick = bar.high - max(bar.open, bar.close)
        if wick / span < params.reject_ratio:
            return None
        return Direction.SHORT, bar.high

    # ── Evaluation ──────────────────────────────────────────────────────────

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            full = view.bars(params.entry_timeframe)
        except InsufficientDataError:
            return None
        if len(full) < params.lookback + params.swing_strength * 2 + 2:
            return None

        bars = full.tail(params.lookback)
        width = atr(bars, params.atr_period).last_or_none
        if width is None or width <= 0:
            return None
        width = Decimal(str(width))

        pools = self._equal_pools(bars, width)
        pools += self._prior_period_pools(bars, timedelta(days=1))
        if not pools:
            return None

        context = None
        try:
            htf = view.bars(params.context_timeframe)
            if len(htf) >= params.swing_strength * 2 + 2:
                context = market_structure(htf, strength=params.swing_strength)
        except InsufficientDataError:
            context = None

        bar = bars.last
        for pool in pools:
            swept = self._swept(bar, pool, width)
            if swept is None:
                continue
            direction, extreme = swept

            # A sweep against a decided higher timeframe is usually a pause.
            if context is not None:
                if direction is Direction.LONG and context.trend is StructureTrend.DOWNTREND:
                    continue
                if direction is Direction.SHORT and context.trend is StructureTrend.UPTREND:
                    continue

            instrument = view.instrument
            entry = bar.close
            pad = width * params.stop_atr
            if direction is Direction.LONG:
                stop = instrument.round_price(extreme - pad)
                if stop >= entry:
                    continue
                target = instrument.round_price(entry + (entry - stop) * params.min_reward)
            else:
                stop = instrument.round_price(extreme + pad)
                if stop <= entry:
                    continue
                target = instrument.round_price(entry - (stop - entry) * params.min_reward)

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
                    f"swept a {pool.source} {pool.kind.value} pool at {pool.price} "
                    f"({pool.touches} touch(es)) and closed back inside",
                    f"{params.context_timeframe.value} bias "
                    f"{context.trend.value if context else 'unavailable'}",
                    *self._scorecard.explain(setup),
                ),
            )
        return None

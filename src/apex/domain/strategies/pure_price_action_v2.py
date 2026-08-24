"""Price action with a location, a trigger, and a reason to be there.

A rebuild. The strategy this replaces lost more than any other in the 128-cell
matrix (-130.2R over 16 cells), and its predecessor in V6 was where look-ahead
bias showed up most clearly. Both failures came from the same place: it traded
*patterns* wherever it found them, and it found them by looking at bars that had
not closed yet.

So this one requires three things to agree before it will act, and refuses if
any is missing:

1. **Location** — price must be at a support or resistance level that the market
   has actually respected. Levels are built by clustering confirmed swing points
   and are only levels at all once **two or more** swings agree on them; a line
   drawn through a single wick is a line drawn through noise.
2. **Confirmation** — the candle at that level must do something. A rejection
   (long wick into the level, close back out of it) or an engulfing close through
   the prior bar. Touching a level is not a signal; being *rejected* by one is.
3. **Context, top down** — the higher timeframe sets the bias and the lower one
   only gets to time the entry. H4 structure decides which direction is
   permitted; H4 levels are carried down and treated as the strongest locations,
   because a level the 4-hour chart has respected is one more traders can see
   than a level visible only on the hour. When H4 is ranging it expresses no
   bias and both directions stay open. The entry timeframe never overrules it.

**On look-ahead.** Every swing here comes from ``find_swings(confirmed_only=True)``
and every candle test reads only closed bars. This matters twice over for the
top-down part: reading a higher timeframe is where V6 leaked, because an H4 bar
that has not closed contains prices from the future of the H1 bar being traded.
The view refuses to serve an unclosed bar on any timeframe, so the H4 context
here is always at least one closed H4 bar behind — which is the cost of it being
honest. A swing is not visible until
``strength`` bars have printed after it, so a level cannot be drawn from a
high the market has not yet made. That is the specific bug that contaminated the
V6 version, and it is the reason the level set here lags rather than hugs price.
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

__all__ = ["Level", "PurePriceActionV2", "PurePriceActionV2Params"]


@dataclass(frozen=True, slots=True)
class Level:
    """A price the market has turned at more than once.

    Attributes:
        price: The level, averaged over the swings that formed it.
        touches: How many confirmed swings cluster here. One is not a level.
        kind: Whether the swings forming it were highs or lows. A level formed
            by highs is resistance until price closes above it, at which point
            it becomes support — the flip that gives a retest its meaning.
    """

    price: Decimal
    touches: int
    kind: SwingKind


@dataclass(frozen=True, slots=True)
class PurePriceActionV2Params:
    """Settings.

    Attributes:
        entry_timeframe: Where the trigger is read.
        context_timeframe: The higher timeframe that sets the bias. Nothing is
            traded against its trend.
        swing_strength: Bars required either side of a swing. Higher is slower
            and structural; this also sets how long a level takes to appear,
            because a swing is invisible until this many bars close after it.
        lookback: Bars of history scanned for levels.
        min_touches: Confirmed swings that must agree before a price is a level.
            Two, because one swing is an event and two is a level.
        cluster_atr: How close two swings must be to count as the same level,
            in ATR. Fixed percentages misjudge this across instruments.
        proximity_atr: How near price must be to a level to be "at" it.
        wick_ratio: For a rejection candle, the fraction of the bar's range that
            must be the wick into the level.
        min_reward: Refuse anything whose target is not at least this many times
            its stop distance.
        atr_period: Lookback for the ATR everything above is measured in.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    context_lookback: int = 200
    swing_strength: int = 3
    lookback: int = 300
    min_touches: int = 2
    cluster_atr: Decimal = Decimal("0.5")
    proximity_atr: Decimal = Decimal("0.6")
    wick_ratio: Decimal = Decimal("0.5")
    min_reward: Decimal = Decimal("1.5")
    atr_period: int = 14


class PurePriceActionV2:
    """Rejection and engulfing triggers at multi-touch levels, with the trend."""

    def __init__(self, params: PurePriceActionV2Params | None = None) -> None:
        self.params = params or PurePriceActionV2Params()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            VolatilityRegime(),
        )

    name = "pure_price_action_v2"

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

    # ── Levels ──────────────────────────────────────────────────────────────

    def _levels(self, bars: BarSeries, width: Decimal) -> list[Level]:
        """Cluster confirmed swings into levels the market has respected twice.

        Only confirmed swings are used, so nothing here can be drawn from a
        high the market has not finished making.
        """
        params = self.params
        try:
            swings = find_swings(bars, strength=params.swing_strength, confirmed_only=True)
        except (InsufficientDataError, Exception):
            return []
        tolerance = width * params.cluster_atr
        if tolerance <= 0:
            return []

        levels: list[Level] = []
        for kind in (SwingKind.HIGH, SwingKind.LOW):
            prices = sorted(s.price for s in swings if s.kind is kind)
            group: list[Decimal] = []
            for price in prices:
                if group and price - group[0] > tolerance:
                    if len(group) >= params.min_touches:
                        levels.append(
                            Level(sum(group) / len(group), len(group), kind)
                        )
                    group = []
                group.append(price)
            if len(group) >= params.min_touches:
                levels.append(Level(sum(group) / len(group), len(group), kind))
        return levels

    # ── Confirmation candles ────────────────────────────────────────────────

    @staticmethod
    def _rejection(bar: Bar, direction: Direction, wick_ratio: Decimal) -> bool:
        """A long wick into the level with the close pushed back out of it."""
        span = bar.high - bar.low
        if span <= 0:
            return False
        if direction is Direction.LONG:
            wick = min(bar.open, bar.close) - bar.low
            return wick / span >= wick_ratio and bar.close > bar.open
        wick = bar.high - max(bar.open, bar.close)
        return wick / span >= wick_ratio and bar.close < bar.open

    @staticmethod
    def _engulfing(bar: Bar, prior: Bar, direction: Direction) -> bool:
        """A close through the whole of the previous bar's body."""
        if direction is Direction.LONG:
            return (
                bar.close > bar.open
                and prior.close < prior.open
                and bar.close > prior.open
                and bar.open <= prior.close
            )
        return (
            bar.close < bar.open
            and prior.close > prior.open
            and bar.close < prior.open
            and bar.open >= prior.close
        )

    # ── Evaluation ──────────────────────────────────────────────────────────

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            full = view.bars(params.entry_timeframe)
        except InsufficientDataError:
            return None
        needed = params.lookback + params.swing_strength * 2 + 2
        if len(full) < needed:
            return None

        bars = full.tail(params.lookback)
        width_series = atr(bars, params.atr_period)
        width = width_series.last_or_none
        if width is None or width <= 0:
            return None
        width = Decimal(str(width))

        bar, prior = bars[-1], bars[-2]
        levels = self._levels(bars, width)
        if not levels:
            return None

        structure = market_structure(bars, strength=params.swing_strength)

        # Top down. The higher timeframe is read first and decides what is
        # allowed; the entry timeframe only times it.
        context = None
        context_levels: list[Level] = []
        try:
            htf = view.bars(params.context_timeframe)
        except InsufficientDataError:
            htf = None
        if htf is not None and len(htf) >= params.swing_strength * 2 + 2:
            htf = htf.tail(params.context_lookback)
            context = market_structure(htf, strength=params.swing_strength)
            htf_width = atr(htf, params.atr_period).last_or_none
            if htf_width is not None and htf_width > 0:
                context_levels = self._levels(htf, Decimal(str(htf_width)))

        # An H4 level outranks an H1 one at the same price, so it is offered
        # first and the nearest-level search below settles ties in its favour.
        levels = context_levels + levels
        proximity = width * params.proximity_atr

        for direction in (Direction.LONG, Direction.SHORT):
            # Context, higher timeframe first: its trend is a veto, not a vote.
            # A ranging H4 expresses no bias and vetoes nothing.
            if context is not None:
                if direction is Direction.LONG and context.trend is StructureTrend.DOWNTREND:
                    continue
                if direction is Direction.SHORT and context.trend is StructureTrend.UPTREND:
                    continue
            # Then the entry timeframe's own structure, on the same rule.
            if direction is Direction.LONG and structure.trend is StructureTrend.DOWNTREND:
                continue
            if direction is Direction.SHORT and structure.trend is StructureTrend.UPTREND:
                continue

            # Location: at a level, on the correct side of it.
            reference = bar.low if direction is Direction.LONG else bar.high
            near = [lv for lv in levels if abs(reference - lv.price) <= proximity]
            if not near:
                continue
            level = min(near, key=lambda lv: abs(reference - lv.price))

            # Confirmation: the candle has to do something at that level.
            trigger: str | None = None
            if self._rejection(bar, direction, params.wick_ratio):
                trigger = "rejection"
            elif self._engulfing(bar, prior, direction):
                trigger = "engulfing"
            if trigger is None:
                continue

            entry = bar.close
            if direction is Direction.LONG:
                stop = min(bar.low, level.price) - width * Decimal("0.5")
                if stop >= entry:
                    continue
                risk = entry - stop
                target = entry + risk * params.min_reward
            else:
                stop = max(bar.high, level.price) + width * Decimal("0.5")
                if stop <= entry:
                    continue
                risk = stop - entry
                target = entry - risk * params.min_reward

            instrument = view.instrument
            stop = instrument.round_price(stop)
            target = instrument.round_price(target)
            if (direction is Direction.LONG and stop >= entry) or (
                direction is Direction.SHORT and stop <= entry
            ):
                continue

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
                    f"{trigger} at a {level.kind.value} level held {level.touches} times",
                    f"{params.context_timeframe.value} bias is "
                    f"{context.trend.value if context else 'unavailable'}, "
                    f"{params.entry_timeframe.value} structure is {structure.trend.value}",
                    *self._scorecard.explain(setup),
                ),
            )
        return None

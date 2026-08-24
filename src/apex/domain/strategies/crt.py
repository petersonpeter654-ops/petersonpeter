"""Candle Range Theory: one higher-timeframe candle is the whole map.

CRT reads a completed higher-timeframe candle as three phases rather than one
price. Its range — high to low — is **accumulation**, the band inside which
positions were built. What happens next is either **manipulation**, a push
beyond one edge that fails and returns inside, or **distribution**, the leg that
carries to the other edge.

The trade is the turn between the second and the third:

1. Take the range of the last completed context candle.
2. Wait for price on the entry timeframe to trade **beyond one edge** of it.
3. Require it to **close back inside** the range. That is what makes the push
   manipulation rather than a breakout — the edge was taken, and did not hold.
4. Enter toward the **opposite edge**, which is where the range says the move is
   going, and which gives the trade a target that is a level rather than a
   multiple.

**Why the opposite edge is the target.** It is the only objective in this
strategy that price itself defined. An R-multiple target is a statement about
the account; the far side of the range is a statement about the market, and CRT
is entirely a claim about where the range resolves.

**Where this is known to fail.** A predecessor system found CRT bleeding badly
when it ran on strongly trending instruments, and the reason is structural
rather than incidental: in a trend, an edge that gets taken *keeps going*, so
what this strategy labels manipulation is the trend continuing and the entry is
counter-trend at the worst possible price. The trend filter below is not
decoration — it is the fence around the known failure, and the strategy trades
the range resolution only when the higher timeframe is not committed to a
direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.bar import Bar, BarSeries
from apex.domain.indicators.structure import StructureTrend, market_structure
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

__all__ = ["CandleRangeTheory", "CrtParams"]


@dataclass(frozen=True, slots=True)
class CrtParams:
    """Configuration for :class:`CandleRangeTheory`.

    Args:
        sweep_window: Entry-timeframe bars since the context candle closed
            within which the sweep and the return must happen. A range swept
            two days later is not that range's manipulation.
        min_penetration_atr: How far beyond the edge price must actually trade
            for the sweep to count, in ATRs of the entry timeframe. A single
            tick through is a quote, not a raid.
        max_range_atr: Reject a context candle whose range is enormous relative
            to normal volatility. The opposite edge of a range four times the
            usual size is not a target, it is a hope, and the stop needed to
            hold it is priced accordingly.
        require_range_regime: Trade only when the context structure is not a
            trend. The fence around the documented failure mode.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    entry_window: int = 60
    context_window: int = 120
    context_swing_strength: int = 3
    atr_period: int = 14
    sweep_window: int = 8
    min_penetration_atr: Decimal = Decimal("0.2")
    max_range_atr: Decimal = Decimal("4.0")
    stop_buffer_atr: Decimal = Decimal("0.25")
    min_reward: Decimal = Decimal("1.0")
    require_range_regime: bool = True


class CandleRangeTheory:
    """Trades the resolution of a higher-timeframe candle's range."""

    def __init__(self, params: CrtParams | None = None) -> None:
        self.params = params or CrtParams()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            MomentumPosture(favour_extremes=True),
            VolatilityRegime(),
            RewardQuality(),
        )

    name = "crt"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe, self.params.context_timeframe)

    @property
    def warmup_bars(self) -> int:
        return max(
            self.params.entry_window,
            self.params.context_window * 4,
            self.params.atr_period * 20,
        )

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            bars = view.require(params.entry_timeframe, params.entry_window)
            context = view.require(params.context_timeframe, params.context_window)
        except InsufficientDataError:
            return None

        if params.require_range_regime:
            structure = market_structure(
                context, strength=params.context_swing_strength, as_of=view.as_of
            )
            if structure.trend is not StructureTrend.RANGE:
                return None

        # The last *completed* context candle. The one still forming has no range
        # yet — its high and low are whatever has happened so far, and building a
        # target on them is reading a bar that has not closed.
        candle = context.last
        band = atr(bars, params.atr_period).last
        if band <= 0:
            return None
        if candle.range > view.instrument.to_price(band * float(params.max_range_atr)):
            return None

        direction = self._resolution(bars, candle, band, view)
        if direction is None:
            return None

        entry = bars.last.close
        target = candle.high if direction is Direction.LONG else candle.low
        buffer = view.instrument.to_price(band * float(params.stop_buffer_atr))
        swept = self._sweep_extreme(bars, candle, direction)
        stop = view.instrument.round_price(
            swept - buffer if direction is Direction.LONG else swept + buffer
        )

        risk = abs(entry - stop)
        reward = abs(target - entry)
        if risk <= 0 or reward / risk < params.min_reward:
            return None

        targets = (
            TakeProfit(
                price=view.instrument.round_price(target),
                fraction=Decimal(1),
                label="opposite edge",
            ),
        )
        setup = SetupContext(
            view=view,
            direction=direction,
            entry=entry,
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
            entry=entry,
            stop_loss=stop,
            score=score,
            take_profits=targets,
            rationale=(
                f"swept the {candle.timestamp:%Y-%m-%d %H:%M} range "
                f"({candle.low} to {candle.high}) and closed back inside; "
                f"targeting the opposite edge at {target}",
                *self._scorecard.explain(setup),
            ),
        )

    # ── Phases ──────────────────────────────────────────────────────────────

    def _resolution(
        self, bars: BarSeries, candle: Bar, band: float, view: MarketView
    ) -> Direction | None:
        """Which way the range is resolving, if it is.

        A sweep of the low that closes back inside argues for the high, and the
        reverse. Both edges swept within the window is not a signal in either
        direction — that is a range being fought over, and taking a side because
        one sweep happened to be more recent is a coin toss with a stop attached.
        """
        params = self.params
        window = bars.tail(params.sweep_window)
        if not len(window):
            return None
        penetration = view.instrument.to_price(band * float(params.min_penetration_atr))

        swept_low = any(bar.low < candle.low - penetration for bar in window)
        swept_high = any(bar.high > candle.high + penetration for bar in window)
        if swept_low == swept_high:
            return None

        close = bars.last.close
        # And price must be back inside the range now. A close still beyond the
        # edge is an unresolved break, which is the strategy's failure mode
        # rather than its setup.
        if not (candle.low < close < candle.high):
            return None
        return Direction.LONG if swept_low else Direction.SHORT

    def _sweep_extreme(
        self, bars: BarSeries, candle: Bar, direction: Direction
    ) -> Decimal:
        """The furthest point the raid reached — where invalidation sits.

        Beyond it the sweep was not a sweep. This is a level price actually
        traded to, which is the only reason it is worth putting a stop behind.
        """
        window = bars.tail(self.params.sweep_window)
        if direction is Direction.LONG:
            return min((bar.low for bar in window), default=candle.low)
        return max((bar.high for bar in window), default=candle.high)

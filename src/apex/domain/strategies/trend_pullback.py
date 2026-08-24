"""Trend pullback: join an established trend after it pauses.

The oldest idea in discretionary trading and still the one with the clearest
mechanical edge, because it has a natural stop: the swing the pullback made.
That matters more than the entry — a setup whose invalidation is obvious can be
sized honestly, and one whose invalidation is a round number cannot.

**Shape of the setup.** A higher timeframe establishes direction. Price then
retraces into a zone defined by the recent swing — the 0.5 to 0.618 band — and
turns back. Entry is on that turn; the stop sits beyond the swing that formed
the pullback.

**What is a gate and what is scored.** The trend's *existence* is a gate: no
trend, no setup. The trend's *quality* is scored. Keeping those apart is what
stops the score becoming a constant — see
:mod:`apex.domain.scoring.evidence`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.indicators.structure import (
    MarketStructure,
    fibonacci_levels,
    market_structure,
)
from apex.domain.indicators.trend import ema
from apex.domain.indicators.volatility import atr
from apex.domain.market import MarketView
from apex.domain.scoring.evidence import (
    MomentumPosture,
    RewardQuality,
    SetupContext,
    StructureAlignment,
    TrendAlignment,
    TrendStrength,
    VolatilityRegime,
)
from apex.domain.scoring.scorecard import Scorecard
from apex.domain.signal import Signal, TakeProfit
from apex.domain.types import Direction, Timeframe
from apex.errors import InsufficientDataError

__all__ = ["TrendPullback", "TrendPullbackParams"]


@dataclass(frozen=True, slots=True)
class TrendPullbackParams:
    """Configuration for :class:`TrendPullback`.

    Args:
        entry_timeframe: Where the entry is timed.
        context_timeframe: Where direction is established. Must be longer.
        fast_ema / slow_ema: The trend definition on the context timeframe.
        swing_strength: Bars either side required to confirm a swing. Higher
            values find the structural swings a trend trader would draw.
        stop_atr_buffer: How far beyond the swing to place the stop, in ATRs.
            Placing it exactly at the swing puts it where everyone else's is,
            which is where the liquidity to fill them is hunted.
        targets: Reward multiples and the fraction of the position taken at each.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    fast_ema: int = 21
    slow_ema: int = 50
    swing_strength: int = 3
    atr_period: int = 14
    stop_atr_buffer: Decimal = Decimal("0.5")
    targets: tuple[tuple[Decimal, Decimal], ...] = (
        (Decimal(2), Decimal("0.5")),
        (Decimal(4), Decimal("0.5")),
    )


class TrendPullback:
    """Buys pullbacks in uptrends and sells rallies in downtrends."""

    def __init__(self, params: TrendPullbackParams | None = None) -> None:
        self.params = params or TrendPullbackParams()
        self._scorecard = Scorecard.of(
            # Trend *quality*, not its existence — existence is the gate below.
            TrendAlignment(fast=self.params.fast_ema, slow=self.params.slow_ema),
            TrendStrength(),
            StructureAlignment(strength=self.params.swing_strength),
            MomentumPosture(favour_extremes=False),
            VolatilityRegime(),
            RewardQuality(),
        )

    name = "trend_pullback"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe, self.params.context_timeframe)

    @property
    def warmup_bars(self) -> int:
        """Enough for the slow EMA to forget its seed.

        Ten times the period rather than the period itself: an EMA computed over
        50 bars and the same EMA over 500 give different numbers at the same
        instant, and that difference is a live/backtest divergence rather than a
        rounding detail.
        """
        return max(self.params.slow_ema * 10, self.params.atr_period * 20)

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            context_bars = view.require(params.context_timeframe, params.slow_ema)
            entry_bars = view.require(params.entry_timeframe, params.atr_period + 1)
        except InsufficientDataError:
            return None

        direction = self._trend_direction(view)
        if direction is None:
            return None

        structure = market_structure(
            context_bars, strength=params.swing_strength, as_of=view.as_of
        )
        leg = self._measured_move(structure, direction)
        if leg is None:
            return None
        low, high = leg

        price = view.last_close(params.entry_timeframe)
        levels = fibonacci_levels(low, high, direction, instrument=view.instrument)
        if not levels.is_in_golden_zone(price):
            # Not deep enough to be a pullback, or too deep to still be one.
            return None

        if not self._turning_back(view, direction):
            # In the zone but still falling. Entering here is catching the knife
            # rather than joining the trend.
            return None

        band = atr(entry_bars, params.atr_period).last
        buffer_amount = view.instrument.to_price(band * float(params.stop_atr_buffer))
        stop = self._stop_price(direction, low, high, buffer_amount, view)
        if stop is None:
            return None

        risk = abs(price - stop)
        if risk <= 0:
            return None

        targets = tuple(
            TakeProfit(
                price=view.instrument.round_price(price + risk * multiple * direction.sign),
                fraction=fraction,
                label=f"{multiple}R",
            )
            for multiple, fraction in params.targets
        )

        context = SetupContext(
            view=view,
            direction=direction,
            entry=price,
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
            entry=price,
            stop_loss=stop,
            score=score,
            take_profits=targets,
            rationale=tuple(self._scorecard.explain(context)),
        )

    # ── Gates ───────────────────────────────────────────────────────────────

    def _trend_direction(self, view: MarketView) -> Direction | None:
        """Which way the context timeframe is pointing, or ``None`` for neither.

        A gate, not a score. The strategy has nothing to do in a market with no
        direction, and returning ``None`` here is the normal answer most of the
        time.
        """
        params = self.params
        try:
            closes = view.bars(params.context_timeframe).close_floats
            quick = ema(closes, params.fast_ema).last
            slow = ema(closes, params.slow_ema).last
        except InsufficientDataError:
            return None
        if quick > slow:
            return Direction.LONG
        if quick < slow:
            return Direction.SHORT
        return None

    @staticmethod
    def _measured_move(
        structure: MarketStructure, direction: Direction
    ) -> tuple[Decimal, Decimal] | None:
        """The swing leg the pullback is retracing, as ``(low, high)``.

        Taken from confirmed swings only. Using the running high would measure a
        move that has not finished, and the retracement levels drawn from it
        would move under the strategy's feet every bar.
        """
        highs = structure.highs
        lows = structure.lows
        if not highs or not lows:
            return None
        last_high = highs[-1]
        last_low = lows[-1]
        if direction is Direction.LONG:
            # The impulse must run low then high for a pullback to retrace it.
            if last_low.index >= last_high.index:
                return None
        elif last_high.index >= last_low.index:
            return None
        if last_high.price <= last_low.price:
            return None
        return last_low.price, last_high.price

    def _turning_back(self, view: MarketView, direction: Direction) -> bool:
        """Has the pullback started to resolve in the trend's favour?

        One closed bar in the trend's direction. Deliberately weak evidence: a
        stronger confirmation requirement means entering later and further from
        the stop, which costs more in position size than it buys in accuracy.
        """
        bars = view.bars(self.params.entry_timeframe)
        if len(bars) < 2:
            return False
        latest = bars.bars[-1]
        return (latest.close - latest.open) * direction.sign > 0

    @staticmethod
    def _stop_price(
        direction: Direction,
        low: Decimal,
        high: Decimal,
        buffer_amount: Decimal,
        view: MarketView,
    ) -> Decimal | None:
        """Beyond the swing that anchors the move, plus a buffer.

        The buffer matters. A stop exactly at the swing sits where every other
        stop sits, and that cluster is precisely the liquidity a move through
        the level goes looking for.
        """
        if direction is Direction.LONG:
            stop = view.instrument.round_price(low - buffer_amount)
        else:
            stop = view.instrument.round_price(high + buffer_amount)
        return stop if stop > 0 else None

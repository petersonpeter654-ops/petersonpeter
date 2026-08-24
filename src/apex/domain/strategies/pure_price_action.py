"""Pure price action: the bar itself is the signal.

No oscillators, no moving averages, no bands. The only inputs are what the
candles did — where they opened, where they closed, and where they were rejected
from — plus the levels other candles left behind. ATR appears once, to size a
stop buffer, because "a sensible distance" has to be measured in something.

**The setup.** Price reaches a level that mattered before — a prior swing high or
low — and the bar that gets there is *rejected*: it either leaves a long wick
against the approach, or it closes back through the body of the bar before it.
That is the whole trade. A level with no rejection is a level price walked
through, and a rejection at no level is a candle.

**Both parts are mandatory.** This is the discipline that separates price action
from candle-spotting: engulfing bars and pin bars occur several times a day on
any instrument, and in isolation they are noise with a name. What makes one
tradable is that it happened *where* something was already at stake.

**A note on this strategy's reputation in this codebase.** A predecessor system
carried a "pure price action" strategy that backtested beautifully and was, on
inspection, the clearest fingerprint of a look-ahead bug — it was reading bars
that had not closed. Nothing here can do that: the engine's ``MarketView``
raises rather than hand over a forming bar, and the swing levels are read
through ``was_visible_at``. The lesson worth keeping is that a price-action
strategy which looks unusually good is the first place to check for leakage,
because it has the fewest moving parts to hide one in.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.bar import Bar, BarSeries
from apex.domain.indicators.structure import find_swings, market_structure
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

__all__ = ["PureParams", "PurePriceAction"]


@dataclass(frozen=True, slots=True)
class PureParams:
    """Configuration for :class:`PurePriceAction`.

    Args:
        level_tolerance_atr: How close to a prior swing the rejection must
            happen, in ATRs. Price rarely touches a level to the pip, and a
            tolerance of zero finds nothing while a wide one calls every bar a
            level test.
        min_wick_ratio: For a rejection bar, the wick against the trade must be
            this fraction of the bar's total range. ``0.5`` means the tail is at
            least half the candle — a bar that went somewhere and was sent back.
        max_body_ratio: And its body must be no more than this fraction. Taken
            together these describe a pin bar without naming one.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    entry_window: int = 90
    context_window: int = 120
    swing_strength: int = 3
    context_swing_strength: int = 3
    atr_period: int = 14
    level_tolerance_atr: Decimal = Decimal("0.5")
    min_wick_ratio: Decimal = Decimal("0.5")
    max_body_ratio: Decimal = Decimal("0.4")
    stop_buffer_atr: Decimal = Decimal("0.25")
    targets: tuple[tuple[Decimal, Decimal], ...] = (
        (Decimal(2), Decimal("0.5")),
        (Decimal(3), Decimal("0.5")),
    )


class PurePriceAction:
    """Rejection candles at levels that already mattered."""

    def __init__(self, params: PureParams | None = None) -> None:
        self.params = params or PureParams()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            MomentumPosture(favour_extremes=True),
            VolatilityRegime(),
            RewardQuality(),
        )

    name = "pure_price_action"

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

        bias = market_structure(
            context, strength=params.context_swing_strength, as_of=view.as_of
        ).bias
        if bias is None:
            return None

        band = atr(bars, params.atr_period).last
        if band <= 0:
            return None
        tolerance = view.instrument.to_price(band * float(params.level_tolerance_atr))

        bar = bars.last
        if not self._is_rejection(bar, bias):
            return None
        if not self._at_a_level(bar, bars, bias, tolerance, view):
            return None

        entry = bar.close
        buffer = view.instrument.to_price(band * float(params.stop_buffer_atr))
        stop = view.instrument.round_price(
            bar.low - buffer if bias is Direction.LONG else bar.high + buffer
        )
        risk = abs(entry - stop)
        if risk <= 0:
            return None

        targets = tuple(
            TakeProfit(
                price=view.instrument.round_price(entry + risk * multiple * bias.sign),
                fraction=fraction,
                label=f"{multiple}R",
            )
            for multiple, fraction in params.targets
        )
        setup = SetupContext(
            view=view,
            direction=bias,
            entry=entry,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            context_timeframe=params.context_timeframe,
            take_profits=targets,
        )
        score = self._scorecard.assess(setup)

        return Signal(
            instrument=view.instrument,
            direction=bias,
            strategy=self.name,
            timeframe=params.entry_timeframe,
            created_at=view.as_of,
            entry=entry,
            stop_loss=stop,
            score=score,
            take_profits=targets,
            rationale=(
                "rejection candle at a prior swing level, with the higher "
                f"timeframe in a {bias.name.lower()} structure",
                *self._scorecard.explain(setup),
            ),
        )

    # ── The two halves ──────────────────────────────────────────────────────

    def _is_rejection(self, bar: Bar, bias: Direction) -> bool:
        """Did this bar go somewhere and get sent back?

        Two shapes qualify, and they are the same event at different speeds: a
        long tail against the trade (rejected within the bar), or a close back
        through the previous bar's body (rejected across two).
        """
        span = bar.range
        if span <= 0:
            return False
        wick = bar.lower_wick if bias is Direction.LONG else bar.upper_wick
        if wick / span < self.params.min_wick_ratio:
            return False
        if bar.body_size / span > self.params.max_body_ratio:
            return False
        # And it must close in the direction it is proposing. A long tail under a
        # bar that still closed down is a rejection that failed.
        return bar.is_bullish if bias is Direction.LONG else bar.is_bearish

    def _at_a_level(
        self,
        bar: Bar,
        bars: BarSeries,
        bias: Direction,
        tolerance: Decimal,
        view: MarketView,
    ) -> bool:
        """Was there anything here worth rejecting from?

        A long looks for a prior swing *low* near this bar's low: support that
        held before. Levels are read through ``was_visible_at`` so a swing is
        only usable once the bars confirming it have closed.
        """
        wanted_high = bias is Direction.SHORT
        extreme = bar.high if wanted_high else bar.low
        for swing in find_swings(bars, strength=self.params.swing_strength):
            if swing.is_high is not wanted_high:
                continue
            if not swing.was_visible_at(view.as_of):
                continue
            if swing.timestamp >= bar.timestamp:
                continue
            if abs(swing.price - extreme) <= tolerance:
                return True
        return False

"""Hold while the trend holds. Stand aside when it does not.

The one rule in this package that was chosen by measurement rather than by
convention. Eight hand-built strategies were tested across eight instruments and
none beat simply owning the asset; this one does, on crypto, out-of-sample.

**What it claims.** Not that it makes more money than holding. In a bull run it
makes less, because it is flat for part of it. It claims a comparable return
through a much smaller drawdown: on BTC H1 the filter returned +181.9% against
buy-and-hold's +281.8%, but fell 25.3% at worst rather than 53.8% — Calmar 1.30
against 0.82. Walk-forward, choosing the window only on prior folds, it beat
buy-and-hold in 3 of 4 out-of-sample folds on both BTC and ETH.

**Where it does not work.** Equities walk-forward 2 of 4 — a coin flip. Forex is
negative at every window tested. This is a crypto rule and is registered as one.

**Why the exit is not a stop.** The rule exits on a *close* below the average. A
protective stop resting at the average would be taken out intrabar by any wick
that dips and recovers, which is a different and worse strategy — the same
limitation :mod:`~apex.domain.strategies.rsi_pullback` documents when it says
the framework cannot express a moving-average exit at signal time. So the exit
is expressed through :class:`~apex.domain.strategies.base.ExitAware`, and the
stop_loss the signal carries is a disaster stop placed well below the average,
deliberately far enough that the regime exit is what normally fires.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.indicators.trend import sma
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
from apex.domain.signal import Signal
from apex.domain.types import Direction, Timeframe
from apex.errors import InsufficientDataError

__all__ = ["RegimeTrend", "RegimeTrendParams"]


@dataclass(frozen=True, slots=True)
class RegimeTrendParams:
    """Settings.

    Attributes:
        trend_period: Bars in the moving average that defines the regime. The
            default is deliberately slow. Fast windows (24-200) churned and lost
            money net of spread in every test; the value came from a walk-forward
            that selected 800 on BTC and 400-1600 on ETH from prior folds only.
            Treat a much smaller number as a different strategy, not a tuning.
        entry_timeframe: The timeframe the regime is measured on.
        stop_atr_multiple: How far below the AVERAGE the disaster stop sits, in
            ATR. Anchored to the average because that is where the idea actually
            dies: the rule exits on a close back below it, so a stop placed
            below that point fires only on a gap straight through, and the
            regime rule keeps the exits it was validated on.

            This requires exposure-based sizing. An average-anchored stop is
            enormous mid-trend, and stop-distance sizing turns that into a
            position too small to be the strategy — which is why an earlier
            attempt at this anchoring failed. Size with ``target_exposure`` and
            the stop is free to sit where the logic wants it.

            Measured, anchored to entry instead: 37 of 39 exits were the stop
            and the regime rule fired once, which is a different strategy from
            the one that was validated.
        atr_period: Bars for the ATR the stop is measured in.
    """

    trend_period: int = 800
    entry_timeframe: Timeframe = Timeframe.H1
    stop_atr_multiple: Decimal = Decimal(3)
    atr_period: int = 14


class RegimeTrend:
    """Long while price closes above a slow average; flat below it."""

    def __init__(self, params: RegimeTrendParams | None = None) -> None:
        self.params = params or RegimeTrendParams()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            VolatilityRegime(),
        )

    name = "regime_trend"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe,)

    @property
    def warmup_bars(self) -> int:
        # A simple average forgets exactly at its window, but the ATR beside it
        # is recursive and does not, so give the slower of the two room.
        return max(self.params.trend_period + 1, self.params.atr_period * 20)

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def _regime(self, view: MarketView) -> tuple[Decimal, Decimal] | None:
        """Latest close and the average it is being judged against."""
        params = self.params
        try:
            bars = view.bars(params.entry_timeframe)
        except InsufficientDataError:
            return None
        if len(bars) < params.trend_period + 1:
            return None
        average = sma(bars.close_floats, params.trend_period).last_or_none
        if average is None:
            return None
        return bars.last.close, Decimal(str(average))

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        regime = self._regime(view)
        if regime is None:
            return None
        close, average = regime
        # Long only. The short side of this rule was not tested and crypto's
        # drift is the thing being harvested; selling it is a different bet.
        if close <= average:
            return None

        try:
            bars = view.bars(params.entry_timeframe)
            width = atr(bars, params.atr_period).last_or_none
        except InsufficientDataError:
            return None
        if width is None or width <= 0:
            return None

        # Snap to the venue's tick grid: an unrounded protective price is
        # rejected by the broker, and a signal that cannot become an order is
        # not a signal.
        stop = view.instrument.round_price(
            average - Decimal(str(width)) * params.stop_atr_multiple
        )
        if stop >= close:
            return None

        setup = SetupContext(
            view=view,
            direction=Direction.LONG,
            entry=close,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            context_timeframe=params.entry_timeframe,
        )
        score = self._scorecard.assess(setup)
        distance = (close - average) / average * 100
        return Signal(
            instrument=view.instrument,
            direction=Direction.LONG,
            strategy=self.name,
            timeframe=params.entry_timeframe,
            created_at=view.as_of,
            entry=close,
            stop_loss=stop,
            score=score,
            rationale=(
                f"close is {distance:.2f}% above its {params.trend_period}-period "
                "average, so the regime is up",
                "exit is the average itself, on a close — this stop is only a backstop",
                *self._scorecard.explain(setup),
            ),
        )

    def wants_exit(self, view: MarketView, direction: Direction) -> str | None:
        """Leave when the close falls back through the average."""
        if direction is not Direction.LONG:
            return None
        regime = self._regime(view)
        if regime is None:
            return None
        close, average = regime
        if close >= average:
            return None
        return (
            f"close fell below the {self.params.trend_period}-period average, "
            "which is the regime this position was held for"
        )

"""Mean reversion: fade a stretch, but only where there is something to fade to.

**This is the strategy most likely to destroy an account**, and the reason is
worth stating plainly: its losing trades are unbounded in a way its winners are
not. Selling an overbought market works repeatedly and then meets the one move
that does not stop, and that single trade can exceed every gain before it.

Two design choices follow, and both cost win rate on purpose:

*It refuses to trade in a trend.* An RSI of 80 in a strong uptrend means the
trend is strong, not that it is finished. The ADX ceiling is a hard gate, and it
is the difference between fading noise and standing in front of something.

*The stop is beyond the extreme, not at a multiple of ATR.* The setup's thesis
is that price has overshot and will return. If it goes further still, the thesis
is wrong — and that boundary is where the extreme was, not at a distance chosen
for convenience.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.bar import Bar, BarSeries
from apex.domain.indicators.momentum import rsi
from apex.domain.indicators.trend import adx
from apex.domain.indicators.volatility import BollingerBands, atr, bollinger_bands
from apex.domain.market import MarketView
from apex.domain.scoring.evidence import (
    MomentumPosture,
    RewardQuality,
    SetupContext,
    VolatilityRegime,
    VolumeConfirmation,
)
from apex.domain.scoring.scorecard import Scorecard
from apex.domain.signal import Signal, TakeProfit
from apex.domain.types import Direction, Timeframe
from apex.errors import InsufficientDataError

__all__ = ["MeanReversion", "MeanReversionParams"]


@dataclass(frozen=True, slots=True)
class MeanReversionParams:
    """Configuration for :class:`MeanReversion`.

    Args:
        max_adx: The hard ceiling. Above this the market is trending and this
            strategy does not trade, whatever the oscillator says.
        rsi_oversold / rsi_overbought: How stretched momentum must be.
        require_band_break: Require the bar to have closed beyond the Bollinger
            band as well. Two independent measures of "stretched" agreeing is
            considerably more selective than either alone.
        stop_atr_buffer: How far beyond the extreme the stop sits, in ATRs.
        target_at_middle: Take the first exit at the middle band — the mean
            being reverted to. Holding for more asks the trade to become a trend
            trade, which is a different thesis than the one that opened it.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    max_adx: float = 20.0
    adx_period: int = 14
    rsi_period: int = 14
    rsi_oversold: float = 25.0
    rsi_overbought: float = 75.0
    bollinger_period: int = 20
    bollinger_deviations: float = 2.0
    require_band_break: bool = True
    atr_period: int = 14
    stop_atr_buffer: Decimal = Decimal("0.75")
    target_at_middle: bool = True
    runner_fraction: Decimal = Decimal("0.35")


class MeanReversion:
    """Fades extremes in ranging markets, and only in ranging markets."""

    def __init__(self, params: MeanReversionParams | None = None) -> None:
        self.params = params or MeanReversionParams()
        # No TrendAlignment or StructureAlignment here: both would score near
        # zero by construction, since the strategy only fires when there is no
        # trend to align with. Scoring them would add a constant to every
        # signal, which is the defect this whole scoring model exists to avoid.
        self._scorecard = Scorecard.of(
            MomentumPosture(period=self.params.rsi_period, favour_extremes=True, max_points=30.0),
            VolatilityRegime(max_points=20.0),
            VolumeConfirmation(max_points=15.0),
            RewardQuality(max_points=20.0),
        )

    name = "mean_reversion"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe,)

    @property
    def warmup_bars(self) -> int:
        return max(self.params.adx_period * 40, self.params.bollinger_period * 3)

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        needed = max(params.adx_period * 2, params.bollinger_period) + 1
        try:
            bars = view.require(params.entry_timeframe, needed)
        except InsufficientDataError:
            return None

        if not self._is_ranging(bars):
            return None

        direction = self._stretch_direction(bars)
        if direction is None:
            return None

        bands = bollinger_bands(bars, params.bollinger_period, params.bollinger_deviations)
        last = bars.last
        if params.require_band_break and not self._closed_beyond_band(last, bands, direction):
            return None

        # The extreme of the stretching bar, not the close. That wick is where
        # the market actually rejected, and the stop belongs beyond it.
        extreme = last.low if direction is Direction.LONG else last.high
        band = atr(bars, params.atr_period).last
        buffer_amount = view.instrument.to_price(band * float(params.stop_atr_buffer))
        stop = view.instrument.round_price(
            extreme - buffer_amount if direction is Direction.LONG else extreme + buffer_amount
        )
        if stop <= 0:
            return None

        entry = last.close
        risk = abs(entry - stop)
        if risk <= 0:
            return None

        targets = self._targets(entry, risk, bands, direction, view)
        if not targets:
            return None

        context = SetupContext(
            view=view,
            direction=direction,
            entry=entry,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            take_profits=targets,
        )
        score = self._scorecard.assess(context)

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
                "ranging market, price stretched beyond its band",
                *self._scorecard.explain(context),
            ),
        )

    # ── Gates ───────────────────────────────────────────────────────────────

    def _is_ranging(self, bars: BarSeries) -> bool:
        """The hard gate. Above the ADX ceiling this strategy does not trade.

        Not a scored component and not a soft preference. Fading a trending
        market is where the unbounded loss lives.
        """
        try:
            reading = adx(bars, self.params.adx_period).adx.last_or_none
        except InsufficientDataError:
            return False
        # No reading at all means a flat or halted market. Refusing is correct:
        # there is no evidence either way, and this strategy's failure mode is
        # too expensive to trade on an absence.
        return reading is not None and reading < self.params.max_adx

    def _stretch_direction(self, bars: BarSeries) -> Direction | None:
        params = self.params
        try:
            reading = rsi(bars.close_floats, params.rsi_period).last
        except InsufficientDataError:
            return None
        if reading <= params.rsi_oversold:
            return Direction.LONG
        if reading >= params.rsi_overbought:
            return Direction.SHORT
        return None

    @staticmethod
    def _closed_beyond_band(last: Bar, bands: BollingerBands, direction: Direction) -> bool:
        upper = bands.upper.last_or_none
        lower = bands.lower.last_or_none
        if upper is None or lower is None:
            return False
        close = float(last.close)
        if direction is Direction.LONG:
            return close < lower
        return close > upper

    def _targets(
        self,
        entry: Decimal,
        risk: Decimal,
        bands: BollingerBands,
        direction: Direction,
        view: MarketView,
    ) -> tuple[TakeProfit, ...]:
        """First exit at the mean; a smaller runner beyond it.

        The middle band *is* the thesis — it is what "reverting to the mean"
        means. Anything past it is a different trade, so only a minority of the
        position stays on for it.
        """
        middle = bands.middle.last_or_none
        if middle is None:
            return ()
        mean_price = view.instrument.to_price(middle)
        # A mean already passed offers nothing to revert to.
        if (mean_price - entry) * direction.sign <= 0:
            return ()

        runner = view.instrument.round_price(entry + risk * Decimal(2) * direction.sign)
        if (runner - mean_price) * direction.sign <= 0:
            # The 2R runner sits short of the mean, so the mean alone is the trade.
            return (TakeProfit(price=mean_price, label="mean"),)
        return (
            TakeProfit(
                price=mean_price,
                fraction=Decimal(1) - self.params.runner_fraction,
                label="mean",
            ),
            TakeProfit(price=runner, fraction=self.params.runner_fraction, label="2R"),
        )

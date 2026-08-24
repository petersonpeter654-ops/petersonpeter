"""Momentum: how fast price is moving and how stretched it has become.

Every oscillator here is bounded or centred, which makes them tempting to read
as standalone signals. They are not. An RSI of 80 in a strong uptrend means the
trend is strong, not that it is about to reverse — selling it is the single most
reliable way to lose money with an oscillator. Momentum belongs in a scoring
component alongside a trend filter, never on its own.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from apex.domain.bar import BarSeries
from apex.domain.indicators.base import (
    IndicatorSeries,
    check_period,
    require_length,
    rolling_mean,
    wilder_smooth,
)

__all__ = ["Stochastic", "rate_of_change", "rsi", "stochastic"]


def rsi(values: Sequence[float], period: int = 14) -> IndicatorSeries:
    """Relative Strength Index, Wilder-smoothed. Bounded [0, 100].

    Args:
        values: Closing prices, oldest first.
        period: Wilder's original is 14.

    Returns:
        One entry per input value. The first is at index ``period``: price
        changes only exist from index 1, and ``period`` of them are needed to
        seed the averages.

    Raises:
        InsufficientDataError: if there are fewer than ``period + 1`` values.

    Note:
        Three degenerate cases are handled explicitly rather than left to the
        formula. With no losses in the window RSI is 100, and with no gains it is
        0 — both correct. But with *neither* — a perfectly flat window, which
        happens on an illiquid instrument, a halted one, or a synthetic test
        series — the formula is ``0/0``. This returns **50**, the neutral
        midpoint. The naive reading of the standard formula gives 100 there, and
        100 on a dead instrument invites a mean-reversion strategy to short
        something that is not moving at all.
    """
    check_period(period, name="rsi", minimum=1)
    require_length(values, period + 1, name=f"rsi({period})")

    gains: list[float] = []
    losses: list[float] = []
    for i in range(1, len(values)):
        change = values[i] - values[i - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    average_gain = wilder_smooth(gains, period)
    average_loss = wilder_smooth(losses, period)

    out: list[float | None] = [None] * len(values)
    for i, (up, down) in enumerate(zip(average_gain, average_loss, strict=True)):
        if up is None or down is None:
            continue
        if down == 0 and up == 0:
            value = 50.0
        elif down == 0:
            value = 100.0
        elif up == 0:
            value = 0.0
        else:
            value = 100.0 - 100.0 / (1.0 + up / down)
        # Changes are offset by one from prices: change[j] describes the move
        # into price[j + 1].
        out[i + 1] = value
    return IndicatorSeries(f"rsi({period})", tuple(out))


@dataclass(frozen=True, slots=True)
class Stochastic:
    """%K and its smoothed %D, both bounded [0, 100]."""

    k: IndicatorSeries
    d: IndicatorSeries

    @property
    def is_overbought(self) -> bool:
        latest = self.k.last_or_none
        return latest is not None and latest > 80

    @property
    def is_oversold(self) -> bool:
        latest = self.k.last_or_none
        return latest is not None and latest < 20


def stochastic(
    series: BarSeries, period: int = 14, smooth_k: int = 3, smooth_d: int = 3
) -> Stochastic:
    """Stochastic oscillator: where the close sits inside the recent range.

    Args:
        series: Bars, oldest first.
        period: Lookback for the high/low range.
        smooth_k: Simple smoothing applied to raw %K. The conventional "slow"
            stochastic uses 3; pass 1 for the raw fast version.
        smooth_d: Simple smoothing of %K to produce %D.

    Raises:
        InsufficientDataError: if fewer than ``period`` bars are supplied.

    Note:
        When the highest high equals the lowest low across the whole window,
        price has not moved and %K is undefined rather than 50 or 100. That is
        an inside-a-halt condition, and reporting a number for it would put a
        real value on the chart where there is none.
    """
    check_period(period, name="stochastic", minimum=1)
    check_period(smooth_k, name="stochastic smooth_k", minimum=1)
    check_period(smooth_d, name="stochastic smooth_d", minimum=1)
    require_length(series.bars, period, name=f"stochastic({period})")

    highs = series.high_floats
    lows = series.low_floats
    closes = series.close_floats
    count = len(closes)

    raw: list[float | None] = [None] * count
    for i in range(period - 1, count):
        window_high = max(highs[i - period + 1 : i + 1])
        window_low = min(lows[i - period + 1 : i + 1])
        span = window_high - window_low
        if span > 0:
            raw[i] = 100.0 * (closes[i] - window_low) / span

    k_values = _smooth_optional(raw, smooth_k)
    d_values = _smooth_optional(k_values, smooth_d)
    tag = f"{period},{smooth_k},{smooth_d}"
    return Stochastic(
        k=IndicatorSeries(f"stoch_k({tag})", tuple(k_values)),
        d=IndicatorSeries(f"stoch_d({tag})", tuple(d_values)),
    )


def _smooth_optional(values: Sequence[float | None], period: int) -> list[float | None]:
    """Simple moving average over a series that has warmup gaps at the front.

    Smooths only the defined tail and writes the results back at their original
    positions, so alignment survives. Undefined values are not treated as zero,
    which would drag the first few smoothed values toward the floor.
    """
    if period == 1:
        return list(values)
    defined = [v for v in values if v is not None]
    out: list[float | None] = [None] * len(values)
    if len(defined) < period:
        return out
    offset = len(values) - len(defined)
    for i, value in enumerate(rolling_mean(defined, period)):
        if value is not None:
            out[offset + i] = value
    return out


def rate_of_change(values: Sequence[float], period: int = 10) -> IndicatorSeries:
    """Percentage change over ``period`` bars.

    Returned as a percentage, so 2.5 means 2.5%. Undefined where the reference
    price was zero or negative.
    """
    check_period(period, name="rate_of_change", minimum=1)
    require_length(values, period + 1, name=f"roc({period})")
    out: list[float | None] = [None] * len(values)
    for i in range(period, len(values)):
        reference = values[i - period]
        if reference > 0 and math.isfinite(reference):
            out[i] = 100.0 * (values[i] - reference) / reference
    return IndicatorSeries(f"roc({period})", tuple(out))

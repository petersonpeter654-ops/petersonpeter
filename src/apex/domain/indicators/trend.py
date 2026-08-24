"""Trend and direction: moving averages, MACD, ADX.

These answer "is there a trend, and which way". Nothing here measures how far
price has come — that is momentum — and nothing here should be read as a signal
on its own. A moving average crossover on a range-bound instrument fires
constantly and loses constantly; ADX exists precisely to tell you when not to
believe the crossover.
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
from apex.domain.indicators.volatility import true_ranges
from apex.errors import DomainError

__all__ = [
    "MACD",
    "DirectionalIndex",
    "adx",
    "ema",
    "macd",
    "sma",
    "wma",
]


def sma(values: Sequence[float], period: int) -> IndicatorSeries:
    """Simple moving average.

    Exact: the value depends only on the last ``period`` inputs, so it is
    identical however much history preceded it. That is not true of :func:`ema`,
    which is why this one has no parity caveat.
    """
    check_period(period, name="sma")
    require_length(values, period, name=f"sma({period})")
    return IndicatorSeries(f"sma({period})", tuple(rolling_mean(values, period)))


def ema(values: Sequence[float], period: int) -> IndicatorSeries:
    """Exponential moving average, seeded with the simple mean of the first window.

    ``ema[i] = value[i] * k + ema[i-1] * (1 - k)`` where ``k = 2 / (period + 1)``.

    The seed matters. This implementation seeds with ``sma(values[:period])`` and
    places the first value at index ``period - 1``, matching TA-Lib and the
    common charting default. An implementation that seeds with the first value
    alone produces different numbers early on.

    Because the recursion never fully forgets its seed, the EMA at a given
    timestamp depends on where the series started. Two callers computing over
    different history lengths get slightly different numbers for the same bar —
    a backtest/live parity hazard rather than a cosmetic one. Fetch
    :func:`~apex.domain.indicators.base.warmup_bars(period,
    smoothing="exponential")` on both sides and the difference vanishes below
    float precision.
    """
    check_period(period, name="ema")
    require_length(values, period, name=f"ema({period})")
    count = len(values)
    out: list[float | None] = [None] * count
    k = 2.0 / (period + 1)
    current = math.fsum(values[:period]) / period
    out[period - 1] = current
    for i in range(period, count):
        current = values[i] * k + current * (1 - k)
        out[i] = current
    return IndicatorSeries(f"ema({period})", tuple(out))


def wma(values: Sequence[float], period: int) -> IndicatorSeries:
    """Linearly weighted moving average — weight ``period`` on the newest bar, 1 on the oldest.

    More responsive than :func:`sma` at the same period and, unlike :func:`ema`,
    still exact: it reads a fixed window, so history length does not change it.
    """
    check_period(period, name="wma")
    require_length(values, period, name=f"wma({period})")
    count = len(values)
    out: list[float | None] = [None] * count
    divisor = period * (period + 1) / 2
    for i in range(period - 1, count):
        window = values[i - period + 1 : i + 1]
        out[i] = math.fsum(v * (j + 1) for j, v in enumerate(window)) / divisor
    return IndicatorSeries(f"wma({period})", tuple(out))


@dataclass(frozen=True, slots=True)
class MACD:
    """MACD line, its signal line, and the histogram between them."""

    line: IndicatorSeries
    signal: IndicatorSeries
    histogram: IndicatorSeries

    @property
    def is_bullish(self) -> bool:
        """True when the MACD line sits above its signal line on the last bar.

        A state, not an event. :meth:`~IndicatorSeries.crossed_above` on
        :attr:`line` against :attr:`signal` gives the event.

        Compares the two lines rather than the sign of the histogram. On a
        steady trend the histogram converges to zero, and its sign there is
        float rounding noise — which would flip this property at random on
        exactly the trends worth holding.
        """
        line = self.line.last_or_none
        signal = self.signal.last_or_none
        return line is not None and signal is not None and line > signal


def macd(
    values: Sequence[float], fast: int = 12, slow: int = 26, signal: int = 9
) -> MACD:
    """Moving Average Convergence Divergence.

    Args:
        values: Closing prices, oldest first.
        fast: Short EMA period.
        slow: Long EMA period. Must exceed ``fast``.
        signal: EMA period applied to the MACD line.

    Raises:
        DomainError: if ``fast`` is not shorter than ``slow``. Reversed periods
            invert the histogram, turning every buy signal into a sell.
        InsufficientDataError: if there are fewer than ``slow`` values.

    Note:
        The signal line is an EMA of the MACD line, which is itself defined only
        from index ``slow - 1``. It is seeded from the MACD line's first
        ``signal`` defined values, so the histogram begins at index
        ``slow + signal - 2``.
    """
    check_period(fast, name="macd fast", minimum=1)
    check_period(slow, name="macd slow", minimum=2)
    check_period(signal, name="macd signal", minimum=1)
    if fast >= slow:
        raise DomainError(
            f"macd fast period ({fast}) must be shorter than slow ({slow}); "
            "reversed periods invert the histogram and flip every signal"
        )
    require_length(values, slow, name=f"macd({fast},{slow},{signal})")

    fast_line = ema(values, fast).values
    slow_line = ema(values, slow).values
    line: list[float | None] = [
        None if f is None or s is None else f - s
        for f, s in zip(fast_line, slow_line, strict=True)
    ]

    defined = [v for v in line if v is not None]
    offset = len(line) - len(defined)
    signal_values: list[float | None] = [None] * len(line)
    histogram: list[float | None] = [None] * len(line)
    if len(defined) >= signal:
        smoothed = ema(defined, signal).values
        for i, value in enumerate(smoothed):
            if value is None:
                continue
            position = offset + i
            signal_values[position] = value
            current = line[position]
            if current is not None:
                histogram[position] = current - value

    tag = f"{fast},{slow},{signal}"
    return MACD(
        line=IndicatorSeries(f"macd({tag})", tuple(line)),
        signal=IndicatorSeries(f"macd_signal({tag})", tuple(signal_values)),
        histogram=IndicatorSeries(f"macd_hist({tag})", tuple(histogram)),
    )


@dataclass(frozen=True, slots=True)
class DirectionalIndex:
    """ADX with its two directional components.

    ADX measures trend *strength* and is always positive; it says nothing about
    direction. Direction comes from which of :attr:`plus_di` and
    :attr:`minus_di` is larger. Reading a rising ADX as bullish is a common and
    expensive misreading — ADX rises just as decisively in a crash.
    """

    adx: IndicatorSeries
    plus_di: IndicatorSeries
    minus_di: IndicatorSeries

    def is_trending(self, threshold: float = 25.0) -> bool:
        """True when ADX is above ``threshold`` on the last bar.

        Wilder's 25 is the usual line between trending and ranging. Below it,
        breakout and crossover strategies degrade sharply and mean-reversion
        becomes the better read of the same chart.
        """
        latest = self.adx.last_or_none
        return latest is not None and latest > threshold

    @property
    def bias_is_long(self) -> bool | None:
        """Which side the directional movement favours, or ``None`` during warmup."""
        plus = self.plus_di.last_or_none
        minus = self.minus_di.last_or_none
        if plus is None or minus is None or plus == minus:
            return None
        return plus > minus


def adx(series: BarSeries, period: int = 14) -> DirectionalIndex:
    """Average Directional Index with +DI and -DI, per Wilder.

    Args:
        series: Bars, oldest first.
        period: Wilder's original is 14.

    Returns:
        A :class:`DirectionalIndex`. The DI lines are defined from index
        ``period - 1`` and ADX only from ``2 * period - 2``, since ADX is a
        Wilder average of DX, which is itself built from Wilder averages. That
        is a long warmup — ADX(14) produces nothing before bar 26 and is not
        stable for a good while after. See
        :func:`~apex.domain.indicators.base.warmup_bars`.

    Raises:
        InsufficientDataError: if fewer than ``2 * period`` bars are supplied.

    Note:
        Only one of +DM and -DM can be non-zero on any bar. When both the high
        and the low extend beyond the previous bar's — an outside bar — the
        larger move wins and the other is set to zero. Summing both would count
        an indecisive bar as strong movement in both directions.
    """
    check_period(period, name="adx", minimum=1)
    require_length(series.bars, 2 * period, name=f"adx({period})")

    highs = series.high_floats
    lows = series.low_floats
    count = len(highs)

    plus_dm = [0.0] * count
    minus_dm = [0.0] * count
    for i in range(1, count):
        up_move = highs[i] - highs[i - 1]
        down_move = lows[i - 1] - lows[i]
        if up_move > down_move and up_move > 0:
            plus_dm[i] = up_move
        if down_move > up_move and down_move > 0:
            minus_dm[i] = down_move

    smoothed_tr = wilder_smooth(true_ranges(series), period)
    smoothed_plus = wilder_smooth(plus_dm, period)
    smoothed_minus = wilder_smooth(minus_dm, period)

    plus_di: list[float | None] = [None] * count
    minus_di: list[float | None] = [None] * count
    dx: list[float | None] = [None] * count
    for i in range(count):
        tr = smoothed_tr[i]
        up = smoothed_plus[i]
        down = smoothed_minus[i]
        if tr is None or up is None or down is None or tr == 0:
            # A zero true range over the whole window means the instrument did
            # not move at all — a halt, or a synthetic series. There is no
            # direction to report and no defensible value to invent.
            continue
        plus_value = 100.0 * up / tr
        minus_value = 100.0 * down / tr
        plus_di[i] = plus_value
        minus_di[i] = minus_value
        total = plus_value + minus_value
        dx[i] = 0.0 if total == 0 else 100.0 * abs(plus_value - minus_value) / total

    dx_defined = [v for v in dx if v is not None]
    offset = len(dx) - len(dx_defined)
    adx_values: list[float | None] = [None] * count
    if len(dx_defined) >= period:
        for i, value in enumerate(wilder_smooth(dx_defined, period)):
            if value is not None:
                adx_values[offset + i] = value

    return DirectionalIndex(
        adx=IndicatorSeries(f"adx({period})", tuple(adx_values)),
        plus_di=IndicatorSeries(f"plus_di({period})", tuple(plus_di)),
        minus_di=IndicatorSeries(f"minus_di({period})", tuple(minus_di)),
    )

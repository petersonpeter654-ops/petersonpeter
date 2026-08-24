"""Volatility measures.

ATR is the load-bearing one. Every stop this system places is a multiple of it,
so position size is a function of it, so an ATR that is wrong by a factor
mis-sizes every trade in the same direction at once. It is computed here in one
place, with one definition, for that reason.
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
from apex.errors import DomainError

__all__ = [
    "BollingerBands",
    "KeltnerChannels",
    "atr",
    "atr_percent",
    "bollinger_bands",
    "keltner_channels",
    "stdev",
    "true_ranges",
]


def true_ranges(series: BarSeries) -> tuple[float, ...]:
    """True range per bar, one entry per bar.

    ``max(high - low, |high - previous close|, |low - previous close|)``.

    The last two terms are what make it *true* range rather than bar range: they
    capture the gap. An instrument that opens far from its previous close and
    then trades in a narrow band had a violent bar, and plain high-minus-low
    calls it quiet — which would size a position as though the risk were small
    on exactly the bars where it is largest.

    The first bar has no previous close, so its true range is its own range.
    That understates it slightly and biases the ATR seed low; the effect decays
    out of a Wilder average within a few periods and is the reason
    :func:`~apex.domain.indicators.base.warmup_bars` asks for extra history.
    """
    highs = series.high_floats
    lows = series.low_floats
    closes = series.close_floats
    if not highs:
        return ()
    out = [highs[0] - lows[0]]
    for i in range(1, len(highs)):
        previous_close = closes[i - 1]
        out.append(
            max(
                highs[i] - lows[i],
                abs(highs[i] - previous_close),
                abs(lows[i] - previous_close),
            )
        )
    return tuple(out)


def atr(series: BarSeries, period: int = 14) -> IndicatorSeries:
    """Average True Range, Wilder-smoothed.

    Args:
        series: Bars, oldest first.
        period: Wilder's original is 14.

    Returns:
        One entry per bar, in the instrument's price units. Divide by price for
        a comparable figure across instruments — see :func:`atr_percent`.

    Raises:
        InsufficientDataError: if fewer than ``period`` bars are supplied.

    Note:
        Wilder smoothing, not an EMA. Charting platforms that offer a choice
        default to Wilder ("RMA"); one configured to EMA will show a visibly
        different line for the same period.
    """
    check_period(period, name="atr", minimum=1)
    require_length(series.bars, period, name=f"atr({period})")
    return IndicatorSeries(f"atr({period})", tuple(wilder_smooth(true_ranges(series), period)))


def atr_percent(series: BarSeries, period: int = 14) -> IndicatorSeries:
    """ATR as a fraction of closing price.

    The comparable form. A raw ATR of 0.0008 on EUR_USD and 900 on BTC_USD say
    nothing about which is more volatile; 0.0007 and 0.009 do. Any threshold in
    configuration that applies across asset classes must be expressed this way.
    """
    raw = atr(series, period)
    closes = series.close_floats
    values: list[float | None] = []
    for value, close in zip(raw.values, closes, strict=True):
        values.append(None if value is None or close <= 0 else value / close)
    return IndicatorSeries(f"atr_percent({period})", tuple(values))


def _rolling_stdev(values: Sequence[float], period: int) -> list[float | None]:
    """Population standard deviation over a rolling window.

    Each window is summed independently with :func:`math.fsum` rather than
    carried as a running sum of squares. The running form loses catastrophic
    precision on high-priced instruments — squaring values around 100,000 and
    subtracting leaves the variance in the noise of the sum.
    """
    count = len(values)
    out: list[float | None] = [None] * count
    if count < period:
        return out
    for i in range(period - 1, count):
        window = values[i - period + 1 : i + 1]
        mean = math.fsum(window) / period
        variance = math.fsum((v - mean) ** 2 for v in window) / period
        out[i] = math.sqrt(variance)
    return out


def stdev(values: Sequence[float], period: int = 20) -> IndicatorSeries:
    """Rolling population standard deviation.

    Population, not sample: the divisor is ``period``, matching every charting
    platform's Bollinger implementation. Using the sample divisor would widen
    every band by ``sqrt(n/(n-1))`` and quietly shift every band-touch signal.
    """
    check_period(period, name="stdev", minimum=2)
    require_length(values, period, name=f"stdev({period})")
    return IndicatorSeries(f"stdev({period})", tuple(_rolling_stdev(values, period)))


@dataclass(frozen=True, slots=True)
class BollingerBands:
    """The three Bollinger lines, all index-aligned to the input bars."""

    upper: IndicatorSeries
    middle: IndicatorSeries
    lower: IndicatorSeries

    def bandwidth(self) -> IndicatorSeries:
        """``(upper - lower) / middle`` — the squeeze measure.

        Normalised by the middle band so it is comparable across instruments and
        across time. A bandwidth at a multi-month low is the volatility
        compression that precedes expansion.
        """
        values: list[float | None] = []
        for up, mid, low in zip(
            self.upper.values, self.middle.values, self.lower.values, strict=True
        ):
            if up is None or mid is None or low is None or mid == 0:
                values.append(None)
            else:
                values.append((up - low) / mid)
        return IndicatorSeries("bollinger_bandwidth", tuple(values))

    def percent_b(self, closes: Sequence[float]) -> IndicatorSeries:
        """Where price sits within the bands: 0 at the lower, 1 at the upper.

        Outside [0, 1] means price closed beyond a band. Undefined when the
        bands have collapsed to zero width, which happens on a synthetic or
        halted series where every close in the window is identical.
        """
        if len(closes) != len(self.upper):
            raise DomainError(
                f"percent_b needs one close per band value: got {len(closes)} "
                f"closes and {len(self.upper)} band values"
            )
        values: list[float | None] = []
        for close, up, low in zip(closes, self.upper.values, self.lower.values, strict=True):
            if up is None or low is None or up == low:
                values.append(None)
            else:
                values.append((close - low) / (up - low))
        return IndicatorSeries("percent_b", tuple(values))


def bollinger_bands(
    series: BarSeries, period: int = 20, deviations: float = 2.0
) -> BollingerBands:
    """Bollinger Bands on closing prices.

    Args:
        series: Bars, oldest first.
        period: Lookback for the middle simple moving average.
        deviations: Band width in standard deviations. Two is conventional.

    Raises:
        DomainError: if ``deviations`` is not positive.
        InsufficientDataError: if fewer than ``period`` bars are supplied.
    """
    check_period(period, name="bollinger", minimum=2)
    if not math.isfinite(deviations) or deviations <= 0:
        raise DomainError(f"bollinger deviations must be positive, got {deviations}")
    closes = series.close_floats
    require_length(closes, period, name=f"bollinger({period})")

    middle = rolling_mean(closes, period)
    spread = _rolling_stdev(closes, period)
    upper: list[float | None] = []
    lower: list[float | None] = []
    for mid, sd in zip(middle, spread, strict=True):
        if mid is None or sd is None:
            upper.append(None)
            lower.append(None)
        else:
            upper.append(mid + deviations * sd)
            lower.append(mid - deviations * sd)
    tag = f"{period},{deviations:g}"
    return BollingerBands(
        upper=IndicatorSeries(f"bb_upper({tag})", tuple(upper)),
        middle=IndicatorSeries(f"bb_middle({tag})", tuple(middle)),
        lower=IndicatorSeries(f"bb_lower({tag})", tuple(lower)),
    )


@dataclass(frozen=True, slots=True)
class KeltnerChannels:
    """ATR-based envelope around an EMA."""

    upper: IndicatorSeries
    middle: IndicatorSeries
    lower: IndicatorSeries


def keltner_channels(
    series: BarSeries, period: int = 20, atr_period: int = 10, multiplier: float = 2.0
) -> KeltnerChannels:
    """Keltner Channels: EMA centre, ATR-scaled width.

    Paired with :func:`bollinger_bands` this detects the squeeze — Bollinger
    Bands sitting entirely inside the Keltner Channels means realised deviation
    has fallen below true range, a compression that typically resolves in a
    directional move.

    Raises:
        DomainError: if ``multiplier`` is not positive.
        InsufficientDataError: if there are too few bars for either lookback.
    """
    from apex.domain.indicators.trend import ema

    check_period(period, name="keltner", minimum=2)
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise DomainError(f"keltner multiplier must be positive, got {multiplier}")

    centre = ema(series.close_floats, period)
    width = atr(series, atr_period)
    upper: list[float | None] = []
    lower: list[float | None] = []
    for mid, band in zip(centre.values, width.values, strict=True):
        if mid is None or band is None:
            upper.append(None)
            lower.append(None)
        else:
            upper.append(mid + multiplier * band)
            lower.append(mid - multiplier * band)
    tag = f"{period},{atr_period},{multiplier:g}"
    return KeltnerChannels(
        upper=IndicatorSeries(f"kc_upper({tag})", tuple(upper)),
        middle=IndicatorSeries(f"kc_middle({tag})", centre.values),
        lower=IndicatorSeries(f"kc_lower({tag})", tuple(lower)),
    )

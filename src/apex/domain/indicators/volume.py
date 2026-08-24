"""Volume-derived measures.

A warning that applies to this whole module: **spot forex has no real volume.**
OANDA and MT5 report tick counts — how many quote updates arrived — not
contracts traded. Tick count correlates with activity well enough to be useful
as a relative measure, but it is not comparable across brokers, and any
indicator that treats it as size is measuring quote-feed chattiness.

Equities and futures have genuine volume. Crypto exchange volume is real for the
venue reporting it and notoriously inflated across aggregators.

Every function here returns ``None`` rather than a substitute when volume is
absent or zero for a window. A VWAP computed as a plain price average because
volume was zero is not a VWAP, and nothing downstream would be able to tell.
"""

from __future__ import annotations

from dataclasses import dataclass

from apex.domain.bar import BarSeries
from apex.domain.indicators.base import (
    IndicatorSeries,
    check_period,
    require_length,
    rolling_mean,
)
from apex.domain.types import Timeframe
from apex.errors import DomainError

__all__ = [
    "AnchoredVWAP",
    "on_balance_volume",
    "relative_volume",
    "typical_prices",
    "vwap",
]


def typical_prices(series: BarSeries) -> tuple[float, ...]:
    """``(high + low + close) / 3`` per bar — the price VWAP weights."""
    return tuple(
        (h + low + c) / 3.0
        for h, low, c in zip(
            series.high_floats, series.low_floats, series.close_floats, strict=True
        )
    )


@dataclass(frozen=True, slots=True)
class AnchoredVWAP:
    """VWAP together with the anchor each bar belongs to.

    :attr:`anchor_index` records which session each value was accumulated
    within, so a caller can tell "first bar of a new session, VWAP is just this
    bar's price" from "a mature session VWAP" — a distinction that matters,
    because an opening-bar VWAP carries no information and a strategy treating
    it as support is trading noise.
    """

    values: IndicatorSeries
    anchor_index: tuple[int, ...]

    def bars_into_session(self) -> int:
        """How many bars have accumulated into the current anchor."""
        if not self.anchor_index:
            return 0
        current = self.anchor_index[-1]
        return sum(1 for a in self.anchor_index if a == current)


def vwap(series: BarSeries, *, anchor: Timeframe | None = Timeframe.D1) -> AnchoredVWAP:
    """Volume-weighted average price, reset at each anchor boundary.

    Args:
        series: Bars, oldest first.
        anchor: The timeframe whose boundaries reset the accumulation — ``D1``
            for a daily session VWAP, ``W1`` for weekly. Pass ``None`` to
            accumulate from the first bar of the series, which is how an
            *anchored* VWAP from a chosen swing point is built: slice the series
            at that point and pass ``None``.

    Returns:
        An :class:`AnchoredVWAP`, index-aligned to the bars.

    Raises:
        DomainError: if ``anchor`` is not longer than the series' own timeframe.
            Anchoring H1 bars to an H1 boundary resets on every bar, making VWAP
            identical to the typical price — a silently useless result.

    Note:
        A continuously accumulating VWAP with no reset is not a meaningful
        level. Its whole interpretation — the average price everyone in this
        session paid — depends on the session boundary. That is why ``anchor``
        has a default rather than being optional in the "leave it out" sense.
    """
    if anchor is not None and anchor.seconds <= series.timeframe.seconds:
        raise DomainError(
            f"vwap anchor {anchor} must be longer than the series timeframe "
            f"{series.timeframe}; an anchor at or below the bar size resets "
            "every bar and returns the typical price"
        )

    prices = typical_prices(series)
    volumes = series.volume_floats
    values: list[float | None] = []
    anchors: list[int] = []

    cumulative_pv = 0.0
    cumulative_volume = 0.0
    current_bucket: object = None
    bucket_number = -1

    for bar, price, volume in zip(series.bars, prices, volumes, strict=True):
        bucket = anchor.floor(bar.timestamp) if anchor is not None else None
        if bucket != current_bucket or bucket_number < 0:
            current_bucket = bucket
            bucket_number += 1
            cumulative_pv = 0.0
            cumulative_volume = 0.0
        cumulative_pv += price * volume
        cumulative_volume += volume
        anchors.append(bucket_number)
        # Zero volume for the whole session so far: the feed reports no volume
        # for this instrument (common on spot FX) or the market is halted.
        # There is no weighted average to report.
        values.append(cumulative_pv / cumulative_volume if cumulative_volume > 0 else None)

    label = f"vwap({anchor})" if anchor is not None else "vwap(anchored)"
    return AnchoredVWAP(IndicatorSeries(label, tuple(values)), tuple(anchors))


def on_balance_volume(series: BarSeries) -> IndicatorSeries:
    """Cumulative volume, signed by the direction of each close.

    Only the *shape* is meaningful — the absolute level depends on where the
    series happens to start. Divergence between a rising price and a falling OBV
    is the classic reading.

    Defined from the second bar, since the first has no prior close to compare
    against.
    """
    closes = series.close_floats
    volumes = series.volume_floats
    out: list[float | None] = [None] * len(closes)
    if not closes:
        return IndicatorSeries("obv", ())
    total = 0.0
    out[0] = 0.0
    for i in range(1, len(closes)):
        if closes[i] > closes[i - 1]:
            total += volumes[i]
        elif closes[i] < closes[i - 1]:
            total -= volumes[i]
        out[i] = total
    return IndicatorSeries("obv", tuple(out))


def relative_volume(series: BarSeries, period: int = 20) -> IndicatorSeries:
    """Each bar's volume as a multiple of the recent average.

    ``1.0`` is a typical bar; ``3.0`` is three times normal participation. This
    is the form a breakout filter should use — an absolute volume threshold
    means something different for every instrument and drifts as the instrument's
    liquidity changes.

    The average deliberately *excludes* the current bar. Including it damps the
    very spike being measured, and the damping is worst exactly when the spike is
    largest.

    Undefined where the reference average is zero — an instrument whose feed
    reports no volume, which must not silently read as "no unusual activity".
    """
    check_period(period, name="relative_volume", minimum=1)
    volumes = series.volume_floats
    require_length(volumes, period + 1, name=f"relative_volume({period})")
    averages = rolling_mean(volumes, period)
    out: list[float | None] = [None] * len(volumes)
    for i in range(1, len(volumes)):
        reference = averages[i - 1]
        if reference is not None and reference > 0:
            out[i] = volumes[i] / reference
    return IndicatorSeries(f"relative_volume({period})", tuple(out))

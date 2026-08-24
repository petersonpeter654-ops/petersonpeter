"""Shared machinery for indicators.

Two conventions govern every indicator in this package, and both exist to
eliminate a specific bug class.

**Indicator output is index-aligned to its input.** An :class:`IndicatorSeries`
always has exactly one entry per input bar. Entry ``i`` was computed from bars
``0..i`` and describes bar ``i``. Nothing is ever trimmed off the front, so
``rsi[i]``, ``atr[i]`` and ``bars[i]`` all refer to the same instant no matter
how different their lookbacks are. The alternative — returning a shorter tuple
and leaving the caller to work out the offset — produces silent off-by-one
comparisons between two indicators with different warmups, which look like a
strategy that mysteriously underperforms rather than like a bug.

**Warmup positions hold ``None``, never a substitute.** A value that could not
be computed is absent. It is not zero, not the previous close, and not NaN. NaN
was rejected deliberately: every comparison against NaN is ``False``, so
``if atr > threshold`` silently takes the wrong branch and nothing is raised.
``None`` raises a ``TypeError`` the moment it reaches arithmetic, which is the
correct outcome for reading an indicator before it exists.

Indicators are statistics and compute in ``float``. Any value that becomes a
price — a stop derived from ATR, a Bollinger band drawn on a chart — crosses
back through :meth:`apex.domain.instrument.Instrument.to_price`, which is the
one sanctioned conversion. See :mod:`apex.domain.money` for why that boundary is
policed.

Length policy: an indicator raises :class:`~apex.errors.InsufficientDataError`
when the input is too short to produce even one value, and returns ``None``
entries for positions before its warmup completes. Warmup is a normal condition
during startup, so callers are expected to handle it; the engine guards it up
front with :meth:`apex.domain.market.MarketView.require`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from apex.errors import DomainError, InsufficientDataError

__all__ = [
    "IndicatorSeries",
    "Smoothing",
    "check_period",
    "require_length",
    "rolling_mean",
    "warmup_bars",
    "wilder_smooth",
]

Smoothing = Literal["simple", "exponential", "wilder"]

_RESYNC_INTERVAL = 4096
"""How often a rolling sum is recomputed exactly, to bound float drift.

A running sum that only adds and subtracts accumulates rounding error without
limit. Over a full-history pass that error is small but unbounded, and it is
invisible — the moving average simply stops matching the chart. Recomputing
exactly at a fixed interval bounds the error at negligible cost.
"""


@dataclass(frozen=True, slots=True)
class IndicatorSeries:
    """One indicator's values, one entry per input bar.

    Attributes:
        name: What this is, for error messages and the dashboard, e.g. ``"ema(50)"``.
        values: One entry per input bar. ``None`` where the value is not yet
            defined. Never NaN — see the module docstring.

    The index alignment is the point. Two series computed from the same bars can
    be compared position by position without either caller reasoning about
    lookback lengths, and :meth:`crossed_above` refuses to compare series of
    different lengths rather than producing an answer from misaligned data.
    """

    name: str
    values: tuple[float | None, ...]

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise DomainError("indicator series needs a name")

    # ── Access ──────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> float | None:
        return self.values[index]

    def __iter__(self) -> Iterator[float | None]:
        return iter(self.values)

    def __bool__(self) -> bool:
        return bool(self.values)

    @property
    def last(self) -> float:
        """The most recent value.

        Raises:
            InsufficientDataError: if the series is empty or still warming up.
                Deliberately loud: a strategy reading an indicator that does not
                exist yet must not receive a number.
        """
        if not self.values:
            raise InsufficientDataError(f"{self.name} has no values")
        latest = self.values[-1]
        if latest is None:
            raise InsufficientDataError(
                f"{self.name} is still warming up; {self.defined_count} of "
                f"{len(self.values)} positions are defined"
            )
        return latest

    @property
    def last_or_none(self) -> float | None:
        """The most recent value, or ``None`` during warmup.

        For callers that treat a missing indicator as a reason to skip rather
        than as an error — a filter deciding not to vote, for instance.
        """
        return self.values[-1] if self.values else None

    def at(self, index: int) -> float | None:
        """Value at ``index``, or ``None`` if undefined. Negative indices work."""
        if not -len(self.values) <= index < len(self.values):
            return None
        return self.values[index]

    @property
    def is_ready(self) -> bool:
        """True when the most recent value exists."""
        return bool(self.values) and self.values[-1] is not None

    @property
    def defined_count(self) -> int:
        return sum(1 for v in self.values if v is not None)

    @property
    def first_defined_index(self) -> int | None:
        """Where warmup ended. ``None`` if no value was ever produced."""
        for i, value in enumerate(self.values):
            if value is not None:
                return i
        return None

    def defined(self) -> tuple[float, ...]:
        """Only the values that exist, warmup dropped.

        Alignment to bars is lost here, so this is for aggregate statistics —
        a mean, a percentile — never for comparing against a specific bar.
        """
        return tuple(v for v in self.values if v is not None)

    def tail(self, count: int) -> tuple[float, ...]:
        """The last ``count`` values, all of which must be defined.

        Raises:
            InsufficientDataError: if fewer than ``count`` values exist, or if
                any of them falls inside warmup.
        """
        if count <= 0:
            raise DomainError(f"count must be positive, got {count}")
        if len(self.values) < count:
            raise InsufficientDataError(
                f"{self.name} has {len(self.values)} values, needs {count}"
            )
        window = self.values[-count:]
        if any(v is None for v in window):
            raise InsufficientDataError(
                f"{self.name} is still warming up over the last {count} positions"
            )
        return tuple(v for v in window if v is not None)

    # ── Shape ───────────────────────────────────────────────────────────────

    def change(self, lookback: int = 1) -> float:
        """Absolute change over ``lookback`` positions.

        Raises:
            InsufficientDataError: if either endpoint is missing.
        """
        window = self.tail(lookback + 1)
        return window[-1] - window[0]

    def slope(self, lookback: int = 1) -> float:
        """Average change per bar over ``lookback`` positions.

        Units are the indicator's own, per bar. Comparing this across
        instruments requires normalising — a slope of 0.0001 is steep on EUR_USD
        and flat on BTC_USD.
        """
        return self.change(lookback) / lookback

    def is_rising(self, lookback: int = 1) -> bool:
        return self.change(lookback) > 0

    def is_falling(self, lookback: int = 1) -> bool:
        return self.change(lookback) < 0

    def crossed_above(self, other: IndicatorSeries) -> bool:
        """True if this series crossed above ``other`` on the last bar.

        A cross needs both series defined at the last two positions; during
        warmup the answer is ``False``, not an exception, because "no cross
        happened" is the correct reading of "we cannot see one".

        Raises:
            DomainError: if the two series have different lengths. That means
                they were computed from different bars, and any answer would be
                comparing two different instants.
        """
        return self._cross(other, upward=True)

    def crossed_below(self, other: IndicatorSeries) -> bool:
        """True if this series crossed below ``other`` on the last bar."""
        return self._cross(other, upward=False)

    def _cross(self, other: IndicatorSeries, *, upward: bool) -> bool:
        if len(self) != len(other):
            raise DomainError(
                f"cannot compare {self.name} ({len(self)} values) with "
                f"{other.name} ({len(other)} values): they were computed from "
                "different bars, so positions do not line up"
            )
        if len(self) < 2:
            return False
        now = self.values[-1]
        before = self.values[-2]
        other_now = other.values[-1]
        other_before = other.values[-2]
        if now is None or before is None or other_now is None or other_before is None:
            return False
        if upward:
            return before <= other_before and now > other_now
        return before >= other_before and now < other_now

    def __repr__(self) -> str:
        latest = self.values[-1] if self.values else None
        shown = "warming up" if latest is None else f"{latest:.6g}"
        return f"IndicatorSeries({self.name}, {len(self.values)} bars, last={shown})"


# ── Computation helpers ─────────────────────────────────────────────────────


def check_period(period: int, *, name: str, minimum: int = 1) -> int:
    """Validate a lookback length.

    Raises:
        DomainError: if the period is not an int at or above ``minimum``. A
            period of zero or one silently degenerates most indicators into the
            raw price, which is a configuration mistake worth catching loudly.
    """
    if isinstance(period, bool) or not isinstance(period, int):
        raise DomainError(f"{name} period must be an int, got {period!r}")
    if period < minimum:
        raise DomainError(f"{name} period must be at least {minimum}, got {period}")
    return period


def require_length(values: Sequence[object], needed: int, *, name: str) -> None:
    """Raise if there is not enough input to produce a single value.

    Raises:
        InsufficientDataError: with both the available and required counts, so
            the log says how much more history to fetch.
    """
    if len(values) < needed:
        raise InsufficientDataError(
            f"{name} needs {needed} bars, got {len(values)}"
        )


def rolling_mean(values: Sequence[float], period: int) -> list[float | None]:
    """Simple moving average, index-aligned, ``None`` before position ``period-1``."""
    count = len(values)
    out: list[float | None] = [None] * count
    if count < period:
        return out
    total = math.fsum(values[:period])
    out[period - 1] = total / period
    for i in range(period, count):
        if (i - period) % _RESYNC_INTERVAL == 0:
            total = math.fsum(values[i - period + 1 : i + 1])
        else:
            total += values[i] - values[i - period]
        out[i] = total / period
    return out


def wilder_smooth(values: Sequence[float], period: int) -> list[float | None]:
    """Wilder's smoothing (RMA), index-aligned.

    ``rma[i] = (rma[i-1] * (period - 1) + values[i]) / period``, seeded with the
    simple mean of the first ``period`` values.

    This is the smoothing Wilder specified for RSI, ATR and ADX, and it is *not*
    an EMA: its effective decay is ``1/period`` where an EMA of the same period
    uses ``2/(period+1)``. Substituting one for the other yields values that
    look plausible and match no chart anywhere, which is a hard discrepancy to
    diagnose from a live signal.
    """
    count = len(values)
    out: list[float | None] = [None] * count
    if count < period:
        return out
    current = math.fsum(values[:period]) / period
    out[period - 1] = current
    for i in range(period, count):
        current = (current * (period - 1) + values[i]) / period
        out[i] = current
    return out


def warmup_bars(period: int, *, smoothing: Smoothing = "simple") -> int:
    """How much history to fetch so an indicator's latest value is trustworthy.

    A simple moving average needs exactly ``period`` bars and is then exact.
    Recursive averages — EMA and Wilder — never fully forget their seed, so
    their value at a given timestamp depends on how far back the series began.
    Computing EMA(50) over 200 bars and over 5,000 bars gives *different numbers
    at the same instant*.

    That matters here more than it does on a chart: it is a backtest/live parity
    hazard. A backtest that computes over years of history and a live engine
    that fetches 200 bars will disagree about the same moment, and the
    difference will be blamed on slippage. Fetching ``warmup_bars(period,
    smoothing=...)`` on both sides drives the seed's residual influence below
    float precision, so the two agree.

    Note:
        Indicators that smooth twice need more. ADX applies a Wilder average to
        DX, which is itself built from Wilder averages, so it wants
        ``warmup_bars(2 * period, smoothing="wilder")``.

    Returns:
        The minimum bar count to request, including the bars the indicator
        consumes before producing its first value.
    """
    check_period(period, name="warmup")
    if smoothing == "simple":
        return period
    # Derived rather than guessed. The seed's weight decays by roughly
    # exp(-k) per bar, where k is the smoothing factor: 2/(period+1) for an EMA
    # and 1/period for a Wilder average. Wilder therefore decays half as fast
    # per bar and needs twice the history for the same residual. Both multiples
    # below leave the seed weighted around exp(-20) — vanishing next to a tick
    # for any price this system trades, and cheap: fetching 280 bars instead of
    # 70 costs one request either way.
    if smoothing == "wilder":
        return period * 20
    return period * 10

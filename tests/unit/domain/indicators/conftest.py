"""Fixtures for indicator tests.

Indicator tests need bars with *specific* OHLC values, not plausible ones, so
these factories take the numbers explicitly and default nothing that a test
might be asserting against.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from apex.domain.bar import Bar, BarSeries
from apex.domain.types import Timeframe

OHLCFactory = Callable[..., BarSeries]
CloseFactory = Callable[..., BarSeries]

START = datetime(2026, 1, 15, 0, 0, tzinfo=UTC)
"""A Thursday midnight — aligned to every timeframe this package uses."""


def _d(value: float | int | str) -> Decimal:
    return Decimal(str(value))


@pytest.fixture
def ohlc() -> OHLCFactory:
    """Build a series from explicit ``(open, high, low, close[, volume])`` rows."""

    def _make(
        rows: Sequence[Sequence[float | int | str]],
        *,
        symbol: str = "TEST_USD",
        timeframe: Timeframe = Timeframe.H1,
        start: datetime = START,
    ) -> BarSeries:
        bars = [
            Bar(
                timestamp=start + timeframe.duration * i,
                timeframe=timeframe,
                open=_d(row[0]),
                high=_d(row[1]),
                low=_d(row[2]),
                close=_d(row[3]),
                volume=_d(row[4]) if len(row) > 4 else Decimal(0),
            )
            for i, row in enumerate(rows)
        ]
        return BarSeries(symbol, timeframe, bars)

    return _make


@pytest.fixture
def from_closes(ohlc: OHLCFactory) -> CloseFactory:
    """Build a series from closes alone, with a fixed range around each close.

    ``spread`` sets how far the high and low sit from the close, so true range
    is predictable: with no gaps it is exactly ``2 * spread``.
    """

    def _make(
        closes: Sequence[float | int | str],
        *,
        spread: float | int | str = 1,
        volume: float | int | str = 1000,
        symbol: str = "TEST_USD",
        timeframe: Timeframe = Timeframe.H1,
        start: datetime = START,
    ) -> BarSeries:
        gap = _d(spread)
        rows = [
            (
                _d(close),
                _d(close) + gap,
                _d(close) - gap,
                _d(close),
                _d(volume),
            )
            for close in closes
        ]
        return ohlc(rows, symbol=symbol, timeframe=timeframe, start=start)

    return _make

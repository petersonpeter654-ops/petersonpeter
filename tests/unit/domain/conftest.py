"""Shared fixtures for domain tests.

Deliberately tiny. The domain has no I/O, so its tests need no container, no
network and no clock — only values. Anything more elaborate here would be a
signal that the layer had acquired a dependency it should not have.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.domain.bar import Bar, BarSeries
from apex.domain.instrument import Instrument, InstrumentRegistry, default_registry, equity
from apex.domain.signal import Score, ScoreComponent
from apex.domain.types import Timeframe

BarFactory = Callable[..., Bar]
SeriesFactory = Callable[..., BarSeries]


@pytest.fixture
def registry() -> InstrumentRegistry:
    return default_registry()


@pytest.fixture
def eurusd(registry: InstrumentRegistry) -> Instrument:
    """A five-decimal FX pair: the common case."""
    return registry.get("EUR_USD")


@pytest.fixture
def usdjpy(registry: InstrumentRegistry) -> Instrument:
    """A three-decimal FX pair: the standing exception, and where sizing bugs live."""
    return registry.get("USD_JPY")


@pytest.fixture
def btc(registry: InstrumentRegistry) -> Instrument:
    """Fractional quantities, so anything assuming whole units breaks here."""
    return registry.get("BTC_USD")


@pytest.fixture
def aapl() -> Instrument:
    """An equity: whole shares, no pip convention, can gap."""
    return equity("AAPL", description="Apple Inc.")


@pytest.fixture
def base_time() -> datetime:
    """A Thursday, mid-session, aligned to every timeframe up to H4."""
    return datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


@pytest.fixture
def make_bar() -> BarFactory:
    """Build a bar, defaulting everything not under test."""

    def _make(
        timestamp: datetime,
        *,
        timeframe: Timeframe = Timeframe.M5,
        open: str | Decimal = "1.10000",
        high: str | Decimal | None = None,
        low: str | Decimal | None = None,
        close: str | Decimal | None = None,
        volume: str | Decimal = "1000",
    ) -> Bar:
        open_price = Decimal(str(open))
        close_price = Decimal(str(close)) if close is not None else open_price
        high_price = (
            Decimal(str(high))
            if high is not None
            else max(open_price, close_price) + Decimal("0.00050")
        )
        low_price = (
            Decimal(str(low))
            if low is not None
            else min(open_price, close_price) - Decimal("0.00050")
        )
        return Bar(
            timestamp=timestamp,
            timeframe=timeframe,
            open=open_price,
            high=high_price,
            low=low_price,
            close=close_price,
            volume=Decimal(str(volume)),
        )

    return _make


@pytest.fixture
def make_series(make_bar: BarFactory) -> SeriesFactory:
    """Build a contiguous ascending series ending at ``end`` (exclusive)."""

    def _make(
        symbol: str = "EUR_USD",
        *,
        timeframe: Timeframe = Timeframe.M5,
        count: int = 10,
        first_open: datetime | None = None,
        closes: Sequence[str] | None = None,
    ) -> BarSeries:
        start = first_open or datetime(2026, 1, 15, 10, 0, tzinfo=UTC)
        step: timedelta = timeframe.duration
        bars = [
            make_bar(
                start + step * i,
                timeframe=timeframe,
                open="1.10000",
                close=closes[i] if closes is not None else "1.10000",
            )
            for i in range(count)
        ]
        return BarSeries(symbol, timeframe, bars)

    return _make


@pytest.fixture
def perfect_score() -> Score:
    return Score.of(ScoreComponent("trend", 40.0, 40.0), ScoreComponent("momentum", 60.0, 60.0))


@pytest.fixture
def half_score() -> Score:
    return Score.of(ScoreComponent("trend", 20.0, 40.0), ScoreComponent("momentum", 30.0, 60.0))

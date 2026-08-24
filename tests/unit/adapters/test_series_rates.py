"""A JPY-quoted instrument converts through its own price.

The bug these cover: ``FixedRates`` knows no JPY, so every USD/JPY signal in a
backtest was refused with ``missing_rate`` and the pair reported zero trades
across every strategy — which reads as "no setups" rather than "never asked".
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.adapters.rates import SeriesRates
from apex.domain.bar import Bar, BarSeries
from apex.domain.types import Timeframe
from apex.errors import DomainError

START = datetime(2026, 1, 5, tzinfo=UTC)


def series(*closes: str) -> BarSeries:
    bars = [
        Bar(
            timestamp=START + timedelta(hours=index),
            timeframe=Timeframe.H1,
            open=Decimal(close),
            high=Decimal(close),
            low=Decimal(close),
            close=Decimal(close),
        )
        for index, close in enumerate(closes)
    ]
    return BarSeries("USD_JPY", Timeframe.H1, bars)


class TestSeriesRates:
    def test_the_quote_currency_converts_through_the_close(self) -> None:
        rates = SeriesRates("USD", "JPY", series("150"))
        at = START + timedelta(hours=1)

        assert rates.rate("USD", "JPY", at) == Decimal(150)
        assert rates.rate("JPY", "USD", at) == Decimal(1) / Decimal(150)

    def test_the_rate_moves_with_the_series(self) -> None:
        """A constant would be wrong by however far the yen travelled."""
        rates = SeriesRates("USD", "JPY", series("100", "160"))

        early = rates.rate("USD", "JPY", START + timedelta(hours=1))
        late = rates.rate("USD", "JPY", START + timedelta(hours=2))

        assert early == Decimal(100)
        assert late == Decimal(160)

    def test_it_reads_only_bars_that_have_closed(self) -> None:
        """The second bar closes at +2h, so at +1h its price is not knowable."""
        rates = SeriesRates("USD", "JPY", series("100", "160"))

        assert rates.rate("USD", "JPY", START + timedelta(hours=1, minutes=59)) == Decimal(100)

    def test_same_currency_is_one_without_consulting_the_series(self) -> None:
        rates = SeriesRates("USD", "JPY", series("150"))

        assert rates.rate("USD", "USD", START) == Decimal(1)

    def test_an_unrelated_pair_raises_rather_than_guessing(self) -> None:
        rates = SeriesRates("USD", "JPY", series("150"))

        with pytest.raises(DomainError, match="no rate available"):
            rates.rate("EUR", "CHF", START + timedelta(hours=1))

    def test_before_the_series_begins_raises(self) -> None:
        """Extrapolating backwards would silently price the warmup."""
        rates = SeriesRates("USD", "JPY", series("150"))

        with pytest.raises(DomainError, match="no rate exists yet"):
            rates.rate("JPY", "USD", START - timedelta(hours=1))

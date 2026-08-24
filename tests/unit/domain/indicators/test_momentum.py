"""Tests for RSI, the stochastic oscillator and rate of change.

The degenerate cases carry the weight here. A bounded oscillator always returns
a plausible number, so a wrong one is invisible — it looks like a signal.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from apex.domain.bar import BarSeries
from apex.domain.indicators.momentum import rate_of_change, rsi, stochastic
from apex.errors import InsufficientDataError

# Mirrors the fixture signatures in conftest.py. Declared locally rather than
# imported so the test tree stays a plain directory of modules with no package
# machinery of its own.
CloseFactory = Callable[..., BarSeries]
OHLCFactory = Callable[..., BarSeries]


class TestRSI:
    def test_an_unbroken_advance_pins_it_to_one_hundred(self) -> None:
        assert rsi([float(100 + i) for i in range(30)], 14).last == pytest.approx(100.0)

    def test_an_unbroken_decline_pins_it_to_zero(self) -> None:
        assert rsi([float(200 - i) for i in range(30)], 14).last == pytest.approx(0.0)

    def test_a_flat_market_reads_neutral_rather_than_overbought(self) -> None:
        """The formula gives 0/0 here. The naive reading returns 100, which invites
        a mean-reversion strategy to short an instrument that is not moving —
        an illiquid or halted one, exactly where a fill is worst."""
        assert rsi([100.0] * 30, 14).last == pytest.approx(50.0)

    def test_balanced_moves_sit_near_the_midpoint(self) -> None:
        alternating = [100.0 + (i % 2) for i in range(40)]
        assert 40.0 < rsi(alternating, 14).last < 60.0

    def test_stays_within_its_bounds_on_noisy_input(self) -> None:
        noisy = [100.0 + ((i * 37) % 23) for i in range(200)]
        for value in rsi(noisy, 14).defined():
            assert 0.0 <= value <= 100.0

    def test_is_index_aligned_to_the_prices_not_to_the_changes(self) -> None:
        """Changes are offset by one from prices. Writing RSI at the change index
        shifts the whole series back a bar, which reads as prescience."""
        values = [float(100 + i) for i in range(30)]
        result = rsi(values, 14)
        assert len(result) == 30
        assert result.first_defined_index == 14

    def test_raises_when_there_are_too_few_prices_to_form_the_changes(self) -> None:
        with pytest.raises(InsufficientDataError, match="needs 15 bars, got 10"):
            rsi([100.0] * 10, 14)

    def test_a_strong_uptrend_stays_overbought_which_is_not_a_sell(self) -> None:
        """Documenting the trap: 80 in an uptrend means the trend is strong."""
        trending = [100.0 + i * 1.5 for i in range(60)]
        assert rsi(trending, 14).last > 80.0


class TestStochastic:
    def test_a_close_at_the_top_of_the_range_reads_one_hundred(
        self, ohlc: OHLCFactory
    ) -> None:
        rows = [(100, 110, 90, 100)] * 13 + [(100, 110, 90, 110)]
        series = ohlc([list(map(float, r)) for r in rows])
        assert stochastic(series, 14, smooth_k=1, smooth_d=1).k.last == pytest.approx(100.0)

    def test_a_close_at_the_bottom_reads_zero(self, ohlc: OHLCFactory) -> None:
        rows = [(100, 110, 90, 100)] * 13 + [(100, 110, 90, 90)]
        series = ohlc([list(map(float, r)) for r in rows])
        assert stochastic(series, 14, smooth_k=1, smooth_d=1).k.last == pytest.approx(0.0)

    def test_a_midpoint_close_reads_fifty(self, ohlc: OHLCFactory) -> None:
        rows = [(100, 110, 90, 100)] * 14
        series = ohlc([list(map(float, r)) for r in rows])
        assert stochastic(series, 14, smooth_k=1, smooth_d=1).k.last == pytest.approx(50.0)

    def test_a_zero_width_range_is_undefined_not_fifty(self, from_closes: CloseFactory) -> None:
        """Inside a halt there is no position within the range to report."""
        series = from_closes([100.0] * 30, spread=0)
        assert stochastic(series, 14).k.last_or_none is None

    def test_smoothing_lags_the_raw_line(self, ohlc: OHLCFactory) -> None:
        rows = [(100, 110, 90, 90)] * 20 + [(100, 110, 90, 110)]
        series = ohlc([list(map(float, r)) for r in rows])
        fast = stochastic(series, 14, smooth_k=1, smooth_d=1)
        slow = stochastic(series, 14, smooth_k=3, smooth_d=3)
        assert fast.k.last > slow.k.last

    def test_d_lags_k(self, ohlc: OHLCFactory) -> None:
        rows = [(100, 110, 90, 90)] * 20 + [(100, 110, 90, 110)]
        series = ohlc([list(map(float, r)) for r in rows])
        result = stochastic(series, 14, smooth_k=1, smooth_d=3)
        assert result.k.last > result.d.last

    def test_smoothing_does_not_treat_warmup_as_zero(self, ohlc: OHLCFactory) -> None:
        """Averaging None as zero would drag the first smoothed values to the floor
        and manufacture an oversold reading out of warmup."""
        rows = [(100, 110, 90, 105)] * 20
        series = ohlc([list(map(float, r)) for r in rows])
        result = stochastic(series, 14, smooth_k=3, smooth_d=1)
        assert result.k.last == pytest.approx(75.0)

    def test_overbought_and_oversold_read_the_conventional_bands(
        self, ohlc: OHLCFactory
    ) -> None:
        high_rows = [(100, 110, 90, 100)] * 13 + [(100, 110, 90, 110)]
        low_rows = [(100, 110, 90, 100)] * 13 + [(100, 110, 90, 90)]
        assert stochastic(
            ohlc([list(map(float, r)) for r in high_rows]), 14, 1, 1
        ).is_overbought
        assert stochastic(ohlc([list(map(float, r)) for r in low_rows]), 14, 1, 1).is_oversold

    def test_stays_aligned_to_the_bars(self, from_closes: CloseFactory) -> None:
        series = from_closes([100.0 + (i % 9) for i in range(40)])
        result = stochastic(series, 14)
        assert len(result.k) == 40
        assert len(result.d) == 40


class TestRateOfChange:
    def test_is_a_percentage(self) -> None:
        values = [100.0] * 10 + [110.0]
        assert rate_of_change(values, 10).last == pytest.approx(10.0)

    def test_reports_a_decline_as_negative(self) -> None:
        values = [100.0] * 10 + [80.0]
        assert rate_of_change(values, 10).last == pytest.approx(-20.0)

    def test_a_flat_series_has_no_momentum(self) -> None:
        assert rate_of_change([50.0] * 20, 10).last == pytest.approx(0.0)

    def test_is_undefined_where_the_reference_price_was_zero(self) -> None:
        values = [0.0] + [100.0] * 10
        assert rate_of_change(values, 10).last_or_none is None

    def test_raises_on_a_series_shorter_than_the_lookback(self) -> None:
        with pytest.raises(InsufficientDataError, match="needs 11 bars"):
            rate_of_change([100.0] * 5, 10)

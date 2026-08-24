"""Tests for moving averages, MACD and ADX.

Reference values are hand-computed from the published formulas rather than
copied from another library, so a shared misreading of a formula cannot pass.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from apex.domain.bar import BarSeries
from apex.domain.indicators.base import IndicatorSeries, warmup_bars
from apex.domain.indicators.trend import adx, ema, macd, sma, wma
from apex.errors import DomainError, InsufficientDataError

# Mirrors the fixture signatures in conftest.py. Declared locally rather than
# imported so the test tree stays a plain directory of modules with no package
# machinery of its own.
CloseFactory = Callable[..., BarSeries]
OHLCFactory = Callable[..., BarSeries]


class TestSMA:
    def test_matches_the_hand_computed_average(self) -> None:
        result = sma([1, 2, 3, 4, 5], 3)
        assert result.values == (None, None, 2.0, 3.0, 4.0)

    def test_is_index_aligned_to_its_input(self) -> None:
        assert len(sma([1, 2, 3, 4, 5], 3)) == 5

    def test_does_not_depend_on_how_much_history_preceded_it(self) -> None:
        """The property that makes SMA free of the EMA parity hazard."""
        long_history = sma(list(range(100)), 10).last
        short_history = sma(list(range(90, 100)), 10).last
        assert long_history == pytest.approx(short_history)

    def test_raises_when_there_are_fewer_bars_than_the_period(self) -> None:
        with pytest.raises(InsufficientDataError, match="needs 5 bars, got 3"):
            sma([1, 2, 3], 5)


class TestEMA:
    def test_seeds_with_the_simple_mean_and_then_applies_the_smoothing_factor(self) -> None:
        """With period 3 the factor is 2/(3+1) = 0.5 and the seed is mean(1,2,3) = 2."""
        result = ema([1, 2, 3, 4, 5], 3)
        assert result.values[:2] == (None, None)
        assert result.values[2] == pytest.approx(2.0)
        assert result.values[3] == pytest.approx(3.0)
        assert result.values[4] == pytest.approx(4.0)

    def test_weights_recent_bars_more_heavily_than_an_sma(self) -> None:
        values = [10.0] * 20 + [20.0] * 3
        assert ema(values, 10).last > sma(values, 10).last

    def test_a_linear_trend_is_the_one_case_that_converges_instantly(self) -> None:
        """Worth knowing before reading the next two tests. Seeding with the mean
        of the first window lands exactly on an EMA's steady-state lag when price
        moves linearly, so a ramp hides the seed dependence completely."""
        ramp = [float(v) for v in range(200)]
        assert ema(ramp[-30:], 20).last == pytest.approx(ema(ramp, 20).last)

    def test_history_length_changes_the_value_which_is_the_parity_hazard(self) -> None:
        """Documented, not fixed — the fix is fetching warmup_bars() on both sides.
        A backtest computing over years and a live engine fetching 200 bars
        disagree about the same instant, and the gap gets blamed on slippage."""
        values = [100.0 + 30.0 * math.sin(i / 3.0) for i in range(200)]
        short = ema(values[-25:], 20).last
        full = ema(values, 20).last
        assert abs(short - full) > 0.01

    def test_enough_warmup_drives_the_disagreement_below_a_tick(self) -> None:
        values = [100.0 + 30.0 * math.sin(i / 3.0) for i in range(400)]
        needed = warmup_bars(20, smoothing="exponential")
        short = ema(values[-needed:], 20).last
        full = ema(values, 20).last
        # Prices here sit around 100, so a cent is the coarsest tick that
        # matters; the residual is orders of magnitude below it.
        assert abs(short - full) < 1e-5


class TestWMA:
    def test_matches_the_hand_computed_weighting(self) -> None:
        """Weights 1, 2 and 3 over values 1, 2 and 3, divided by their sum of 6."""
        result = wma([1, 2, 3, 4, 5], 3)
        assert result.values[2] == pytest.approx(14 / 6)
        assert result.values[4] == pytest.approx(26 / 6)


class TestMACD:
    def test_rejects_reversed_periods_that_would_flip_every_signal(self) -> None:
        with pytest.raises(DomainError, match="must be shorter than slow"):
            macd([float(i) for i in range(50)], fast=26, slow=12)

    def test_line_is_positive_while_the_fast_average_leads(self) -> None:
        rising = [float(i) for i in range(60)]
        assert macd(rising).line.last > 0

    def test_line_is_negative_in_a_downtrend(self) -> None:
        falling = [float(100 - i) for i in range(60)]
        assert macd(falling).line.last < 0

    def test_a_steady_linear_trend_flattens_the_histogram(self) -> None:
        """The histogram measures acceleration, not direction. On a trend moving
        at a constant rate it converges to zero even though the trend is intact,
        so its sign there is float noise — which is why is_bullish compares the
        two lines instead."""
        steady = [float(i) for i in range(120)]
        result = macd(steady)
        assert result.line.last > 0
        assert result.histogram.last == pytest.approx(0.0, abs=1e-9)

    def test_is_bullish_tracks_the_line_against_its_signal(self) -> None:
        accelerating = [100.0 + (i**2) / 50.0 for i in range(80)]
        assert macd(accelerating).is_bullish
        decelerating = [100.0 - (i**2) / 50.0 for i in range(80)]
        assert not macd(decelerating).is_bullish

    def test_all_three_series_stay_aligned_to_the_input(self) -> None:
        """The signal line warms up later than the MACD line; both must still index alike."""
        values = [float(i % 9) for i in range(80)]
        result = macd(values)
        assert len(result.line) == len(values)
        assert len(result.signal) == len(values)
        assert len(result.histogram) == len(values)

    def test_the_histogram_begins_only_once_the_signal_line_exists(self) -> None:
        values = [float(i % 9) for i in range(80)]
        result = macd(values, fast=12, slow=26, signal=9)
        assert result.histogram.first_defined_index == 26 + 9 - 2
        assert result.line.first_defined_index == 25

    def test_histogram_is_the_gap_between_line_and_signal(self) -> None:
        values = [float(i % 11) for i in range(80)]
        result = macd(values)
        assert result.histogram.last == pytest.approx(result.line.last - result.signal.last)

    def test_a_flat_market_produces_no_histogram(self) -> None:
        result = macd([50.0] * 80)
        assert result.line.last == pytest.approx(0.0)
        assert result.histogram.last == pytest.approx(0.0)
        assert not result.is_bullish


class TestADX:
    def test_requires_double_the_period_because_it_smooths_twice(
        self, from_closes: CloseFactory
    ) -> None:
        with pytest.raises(InsufficientDataError, match="needs 28 bars"):
            adx(from_closes([float(100 + i) for i in range(20)]), 14)

    def test_a_relentless_uptrend_pins_directional_movement_to_the_upside(
        self, from_closes: CloseFactory
    ) -> None:
        series = from_closes([float(100 + i) for i in range(60)], spread=0.4)
        result = adx(series, 14)
        assert result.plus_di.last > result.minus_di.last
        assert result.minus_di.last == pytest.approx(0.0)
        assert result.bias_is_long is True
        assert result.is_trending()

    def test_a_relentless_downtrend_pins_it_to_the_downside(
        self, from_closes: CloseFactory
    ) -> None:
        series = from_closes([float(200 - i) for i in range(60)], spread=0.4)
        result = adx(series, 14)
        assert result.minus_di.last > result.plus_di.last
        assert result.bias_is_long is False

    def test_adx_is_high_in_a_crash_too_because_it_ignores_direction(
        self, from_closes: CloseFactory
    ) -> None:
        """The misreading that costs money: a rising ADX is not bullish."""
        crash = from_closes([float(200 - i) for i in range(60)], spread=0.4)
        result = adx(crash, 14)
        assert result.is_trending()
        assert result.bias_is_long is False

    def test_a_choppy_market_does_not_register_as_trending(
        self, from_closes: CloseFactory
    ) -> None:
        chop = from_closes([100.0 + (i % 2) for i in range(60)], spread=0.2)
        result = adx(chop, 14)
        assert not result.is_trending()

    def test_warms_up_at_twice_the_period_less_one(self, from_closes: CloseFactory) -> None:
        series = from_closes([float(100 + (i % 13)) for i in range(80)], spread=0.5)
        result = adx(series, 14)
        assert result.adx.first_defined_index == 2 * 14 - 2
        assert result.plus_di.first_defined_index == 14 - 1

    def test_an_outside_bar_counts_movement_in_one_direction_only(
        self, ohlc: OHLCFactory
    ) -> None:
        """Both extremes extend; the larger wins and the other is zeroed. Counting
        both would read an indecisive bar as strong movement each way."""
        rows = [(100, 101, 99, 100)] * 20 + [(100, 110, 80, 95)]
        series = ohlc([list(map(float, r)) for r in rows])
        result = adx(series, 5)
        plus = result.plus_di.last
        minus = result.minus_di.last
        # Down move (99 - 80 = 19) exceeds up move (110 - 101 = 9).
        assert minus > plus

    def test_a_completely_flat_series_has_no_direction_to_report(
        self, from_closes: CloseFactory
    ) -> None:
        """Zero true range across the window: a halt. No defensible value exists."""
        flat = from_closes([100.0] * 60, spread=0)
        result = adx(flat, 14)
        assert result.adx.last_or_none is None
        assert result.bias_is_long is None

    def test_series_stay_aligned_to_the_bars(self, from_closes: CloseFactory) -> None:
        series = from_closes([float(100 + (i % 7)) for i in range(60)], spread=0.5)
        result = adx(series, 14)
        assert len(result.adx) == len(series)
        assert len(result.plus_di) == len(series)


class TestCrossoversBetweenAverages:
    def test_a_fast_average_crossing_a_slow_one_is_detectable(self) -> None:
        values = [100.0] * 30 + [100.0 + i for i in range(1, 12)]
        fast: IndicatorSeries = ema(values, 5)
        slow: IndicatorSeries = ema(values, 20)
        assert fast.last > slow.last

    def test_comparing_averages_of_different_periods_stays_aligned(self) -> None:
        """Both are full length despite different warmups, so no offset arithmetic."""
        values = [float(i % 17) for i in range(100)]
        assert len(ema(values, 5)) == len(ema(values, 50))

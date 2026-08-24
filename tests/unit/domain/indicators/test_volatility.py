"""Tests for ATR, Bollinger Bands and Keltner Channels.

ATR gets the most attention here because position size is derived from it. An
ATR wrong by a factor mis-sizes every trade at once, in the same direction, and
nothing downstream would flag it — the orders are all valid.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from apex.domain.bar import BarSeries
from apex.domain.indicators.volatility import (
    atr,
    atr_percent,
    bollinger_bands,
    keltner_channels,
    stdev,
    true_ranges,
)
from apex.errors import DomainError, InsufficientDataError

# Mirrors the fixture signatures in conftest.py. Declared locally rather than
# imported so the test tree stays a plain directory of modules with no package
# machinery of its own.
CloseFactory = Callable[..., BarSeries]
OHLCFactory = Callable[..., BarSeries]


class TestTrueRange:
    def test_is_the_bar_range_when_there_is_no_gap(self, ohlc: OHLCFactory) -> None:
        series = ohlc([(100, 102, 98, 100), (100, 103, 99, 101)])
        assert true_ranges(series)[1] == pytest.approx(4.0)

    def test_a_gap_up_makes_true_range_exceed_the_bar_range(self, ohlc: OHLCFactory) -> None:
        """The reason it is called *true* range. A quiet-looking bar that opened
        far from the previous close was a violent bar, and plain high-minus-low
        would size a position as though the risk were small."""
        series = ohlc([(100, 101, 99, 100), (120, 121, 119, 120)])
        ranges = true_ranges(series)
        assert ranges[1] == pytest.approx(21.0)  # 121 - 100, not 121 - 119

    def test_a_gap_down_is_measured_the_same_way(self, ohlc: OHLCFactory) -> None:
        series = ohlc([(100, 101, 99, 100), (80, 81, 79, 80)])
        assert true_ranges(series)[1] == pytest.approx(21.0)

    def test_the_first_bar_falls_back_to_its_own_range(self, ohlc: OHLCFactory) -> None:
        series = ohlc([(100, 102, 98, 100)])
        assert true_ranges(series)[0] == pytest.approx(4.0)

    def test_an_empty_series_yields_nothing(self, ohlc: OHLCFactory) -> None:
        assert true_ranges(ohlc([])) == ()


class TestATR:
    def test_constant_ranges_give_that_range_back(self, from_closes: CloseFactory) -> None:
        series = from_closes([100.0] * 30, spread=1)
        assert atr(series, 14).last == pytest.approx(2.0)

    def test_is_wilder_smoothed_not_an_ema(self, ohlc: OHLCFactory) -> None:
        """A chart configured to EMA shows a visibly different line for the same
        period, and the discrepancy is hard to diagnose from a live signal."""
        rows = [(100, 101, 99, 100)] * 5 + [(100, 110, 90, 100)]
        series = ohlc([list(map(float, r)) for r in rows])
        # Wilder seeds at mean(2,2,2,2,2) = 2, then smooths to (2*4 + 20)/5 = 5.6.
        assert atr(series, 5).last == pytest.approx(5.6)

    def test_expands_when_volatility_expands(self, ohlc: OHLCFactory) -> None:
        calm = [(100, 101, 99, 100)] * 40
        storm = [(100, 110, 90, 100)] * 10
        series = ohlc([list(map(float, r)) for r in calm + storm])
        assert atr(series, 14).last > 5.0

    def test_is_index_aligned_to_the_bars(self, from_closes: CloseFactory) -> None:
        series = from_closes([100.0] * 30)
        assert len(atr(series, 14)) == 30

    def test_first_value_lands_at_the_end_of_the_seed_window(
        self, from_closes: CloseFactory
    ) -> None:
        series = from_closes([100.0] * 30)
        assert atr(series, 14).first_defined_index == 13

    def test_raises_rather_than_guessing_on_a_short_series(
        self, from_closes: CloseFactory
    ) -> None:
        with pytest.raises(InsufficientDataError, match="needs 14 bars, got 5"):
            atr(from_closes([100.0] * 5), 14)

    def test_a_halted_instrument_has_zero_range_not_a_missing_one(
        self, from_closes: CloseFactory
    ) -> None:
        """Zero is the honest answer here — the price genuinely did not move.
        Callers sizing off ATR must guard the division themselves."""
        series = from_closes([100.0] * 30, spread=0)
        assert atr(series, 14).last == pytest.approx(0.0)


class TestATRPercent:
    def test_normalises_across_wildly_different_price_scales(
        self, from_closes: CloseFactory
    ) -> None:
        """The comparable form. A threshold shared across asset classes must use
        this: 0.0008 on EUR_USD and 900 on BTC_USD say nothing on their own."""
        cheap = from_closes([1.1] * 30, spread=0.0005)
        dear = from_closes([100_000.0] * 30, spread=45.4545)
        assert cheap.close_floats[-1] != dear.close_floats[-1]
        assert atr_percent(cheap, 14).last == pytest.approx(
            atr_percent(dear, 14).last, rel=1e-4
        )

    def test_is_a_fraction_not_a_percentage(self, from_closes: CloseFactory) -> None:
        series = from_closes([100.0] * 30, spread=1.0)
        assert atr_percent(series, 14).last == pytest.approx(0.02)


class TestStdev:
    def test_a_flat_series_has_no_deviation(self) -> None:
        assert stdev([5.0] * 20, 10).last == pytest.approx(0.0)

    def test_uses_the_population_divisor_matching_every_charting_platform(self) -> None:
        """The sample divisor would widen every band by sqrt(n/(n-1)) and shift
        every band-touch signal."""
        values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        assert stdev(values, 8).last == pytest.approx(2.0)

    def test_stays_precise_on_high_priced_instruments(self) -> None:
        """A running sum of squares loses the variance in the noise of the sum
        when prices are around 100,000."""
        values = [100_000.0 + (i % 2) * 0.5 for i in range(40)]
        assert stdev(values, 20).last == pytest.approx(0.25, abs=1e-9)


class TestBollingerBands:
    def test_bands_sit_symmetrically_around_the_middle(self, from_closes: CloseFactory) -> None:
        series = from_closes([100.0 + (i % 5) for i in range(40)])
        bands = bollinger_bands(series, 20, 2.0)
        assert bands.upper.last - bands.middle.last == pytest.approx(
            bands.middle.last - bands.lower.last
        )

    def test_a_flat_market_collapses_the_bands_onto_the_average(
        self, from_closes: CloseFactory
    ) -> None:
        series = from_closes([100.0] * 40)
        bands = bollinger_bands(series, 20)
        assert bands.upper.last == pytest.approx(100.0)
        assert bands.lower.last == pytest.approx(100.0)

    def test_percent_b_is_undefined_when_the_bands_have_collapsed(
        self, from_closes: CloseFactory
    ) -> None:
        """Zero width means no position within the bands exists. Reporting 0.5
        would put a real reading where there is none."""
        series = from_closes([100.0] * 40)
        bands = bollinger_bands(series, 20)
        assert bands.percent_b(series.close_floats).last_or_none is None

    def test_percent_b_is_zero_at_the_lower_band_and_one_at_the_upper(
        self, from_closes: CloseFactory
    ) -> None:
        series = from_closes([100.0 + (i % 7) for i in range(40)])
        bands = bollinger_bands(series, 20)
        percent = bands.percent_b(series.close_floats).last
        rebuilt = (
            series.close_floats[-1] - bands.lower.last
        ) / (bands.upper.last - bands.lower.last)
        assert percent == pytest.approx(rebuilt)

    def test_percent_b_refuses_a_mismatched_close_series(
        self, from_closes: CloseFactory
    ) -> None:
        series = from_closes([100.0 + (i % 7) for i in range(40)])
        bands = bollinger_bands(series, 20)
        with pytest.raises(DomainError, match="one close per band value"):
            bands.percent_b(series.close_floats[:10])

    def test_bandwidth_falls_as_volatility_compresses(self, ohlc: OHLCFactory) -> None:
        wide = [(100, 110, 90, 100 + (i % 2) * 10) for i in range(30)]
        tight = [(100, 101, 99, 100) for _ in range(30)]
        series = ohlc([list(map(float, r)) for r in wide + tight])
        bandwidth = bollinger_bands(series, 20).bandwidth()
        assert bandwidth.last < 0.01

    def test_rejects_a_non_positive_deviation(self, from_closes: CloseFactory) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            bollinger_bands(from_closes([100.0] * 40), 20, 0.0)


class TestKeltnerChannels:
    def test_width_follows_true_range_rather_than_deviation(
        self, from_closes: CloseFactory
    ) -> None:
        series = from_closes([100.0] * 40, spread=1.0)
        channels = keltner_channels(series, 20, 10, 2.0)
        # ATR is 2.0 throughout, so the band sits 4.0 either side.
        assert channels.upper.last - channels.middle.last == pytest.approx(4.0)

    def test_a_squeeze_puts_bollinger_inside_keltner(self, from_closes: CloseFactory) -> None:
        """Realised deviation below true range: the compression that precedes
        expansion. Detecting it needs both indicators to agree on alignment."""
        series = from_closes([100.0] * 40, spread=1.0)
        bands = bollinger_bands(series, 20)
        channels = keltner_channels(series, 20, 10, 2.0)
        assert bands.upper.last < channels.upper.last
        assert bands.lower.last > channels.lower.last

    def test_rejects_a_non_positive_multiplier(self, from_closes: CloseFactory) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            keltner_channels(from_closes([100.0] * 40), 20, 10, -1.0)

"""Tests for VWAP, OBV and relative volume.

The recurring theme: spot forex reports tick counts, and some feeds report
nothing at all. Every function here must say "undefined" rather than produce a
number that looks like a volume-weighted result but is not one.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from apex.domain.bar import BarSeries
from apex.domain.indicators.volume import (
    on_balance_volume,
    relative_volume,
    typical_prices,
    vwap,
)
from apex.domain.types import Timeframe
from apex.errors import DomainError, InsufficientDataError

# Mirrors the fixture signatures in conftest.py. Declared locally rather than
# imported so the test tree stays a plain directory of modules with no package
# machinery of its own.
CloseFactory = Callable[..., BarSeries]
OHLCFactory = Callable[..., BarSeries]


class TestTypicalPrices:
    def test_is_the_mean_of_high_low_and_close(self, ohlc: OHLCFactory) -> None:
        series = ohlc([(100, 120, 90, 105)])
        assert typical_prices(series)[0] == pytest.approx(105.0)


class TestVWAP:
    def test_weights_by_volume_not_by_bar_count(self, ohlc: OHLCFactory) -> None:
        """The whole point. A plain average of the two closes would be 15."""
        series = ohlc([(10, 10, 10, 10, 1), (20, 20, 20, 20, 3)])
        assert vwap(series, anchor=None).values.last == pytest.approx(17.5)

    def test_resets_at_each_session_boundary(self, ohlc: OHLCFactory) -> None:
        """Yesterday's flows do not price today's session. A VWAP that never
        resets is not a level anyone is trading against."""
        rows = [(10, 10, 10, 10, 1)] * 24 + [(20, 20, 20, 20, 1)] * 2
        series = ohlc([list(map(float, r)) for r in rows])
        result = vwap(series, anchor=Timeframe.D1)
        assert result.values.last == pytest.approx(20.0)

    def test_the_anchor_index_marks_which_session_each_bar_belongs_to(
        self, ohlc: OHLCFactory
    ) -> None:
        rows = [(10, 10, 10, 10, 1)] * 26
        series = ohlc([list(map(float, r)) for r in rows])
        result = vwap(series, anchor=Timeframe.D1)
        assert result.anchor_index[23] == 0
        assert result.anchor_index[24] == 1
        assert result.bars_into_session() == 2

    def test_an_unanchored_vwap_accumulates_from_the_first_bar(
        self, ohlc: OHLCFactory
    ) -> None:
        """How an anchored VWAP from a swing point is built: slice, then pass None."""
        rows = [(10, 10, 10, 10, 1)] * 24 + [(20, 20, 20, 20, 1)] * 2
        series = ohlc([list(map(float, r)) for r in rows])
        result = vwap(series, anchor=None)
        assert result.values.last == pytest.approx((24 * 10 + 2 * 20) / 26)

    def test_is_undefined_when_the_feed_reports_no_volume(
        self, from_closes: CloseFactory
    ) -> None:
        """Spot forex on some feeds. Falling back to a price average would produce
        a plausible line that is not a VWAP, and nothing downstream could tell."""
        series = from_closes([100.0] * 30, volume=0)
        assert vwap(series, anchor=Timeframe.D1).values.last_or_none is None

    def test_refuses_an_anchor_at_or_below_the_bar_size(
        self, from_closes: CloseFactory
    ) -> None:
        """Resetting every bar makes VWAP identical to the typical price."""
        series = from_closes([100.0] * 10, timeframe=Timeframe.H1)
        with pytest.raises(DomainError, match="must be longer than the series timeframe"):
            vwap(series, anchor=Timeframe.H1)

    def test_a_weekly_anchor_survives_a_gap_in_the_bars(self, ohlc: OHLCFactory) -> None:
        """Missing intervals are normal — markets close. The anchor is read from
        each bar's own timestamp, never inferred from index distance."""
        monday = datetime(2026, 1, 12, tzinfo=UTC)
        first = ohlc([(10, 10, 10, 10, 1)], timeframe=Timeframe.D1, start=monday)
        later = ohlc(
            [(20, 20, 20, 20, 1)],
            timeframe=Timeframe.D1,
            start=datetime(2026, 1, 15, tzinfo=UTC),
        )
        series = BarSeries("TEST_USD", Timeframe.D1, [*first.bars, *later.bars])
        result = vwap(series, anchor=Timeframe.W1)
        assert result.anchor_index == (0, 0)
        assert result.values.last == pytest.approx(15.0)

    def test_stays_aligned_to_the_bars(self, from_closes: CloseFactory) -> None:
        series = from_closes([100.0] * 30)
        result = vwap(series, anchor=Timeframe.D1)
        assert len(result.values) == 30
        assert len(result.anchor_index) == 30


class TestOnBalanceVolume:
    def test_adds_volume_on_an_up_close_and_subtracts_on_a_down_close(
        self, ohlc: OHLCFactory
    ) -> None:
        rows = [(10, 10, 10, 10, 100), (11, 11, 11, 11, 50), (9, 9, 9, 9, 30)]
        series = ohlc([list(map(float, r)) for r in rows])
        assert on_balance_volume(series).values == (0.0, 50.0, 20.0)

    def test_an_unchanged_close_moves_nothing(self, ohlc: OHLCFactory) -> None:
        rows = [(10, 10, 10, 10, 100), (10, 10, 10, 10, 999)]
        series = ohlc([list(map(float, r)) for r in rows])
        assert on_balance_volume(series).last == pytest.approx(0.0)

    def test_falls_while_price_rises_which_is_the_divergence_reading(
        self, ohlc: OHLCFactory
    ) -> None:
        rows = [
            (10, 10, 10, 10, 100),
            (11, 11, 11, 11, 10),
            (10, 10, 10, 10, 200),
            (12, 12, 12, 12, 10),
        ]
        series = ohlc([list(map(float, r)) for r in rows])
        result = on_balance_volume(series)
        assert series.close_floats[-1] > series.close_floats[0]
        assert result.last < 0

    def test_handles_an_empty_series(self, ohlc: OHLCFactory) -> None:
        assert on_balance_volume(ohlc([])).values == ()


class TestRelativeVolume:
    def test_a_typical_bar_reads_about_one(self, from_closes: CloseFactory) -> None:
        series = from_closes([100.0] * 30, volume=1000)
        assert relative_volume(series, 20).last == pytest.approx(1.0)

    def test_a_spike_reads_as_its_multiple(self, ohlc: OHLCFactory) -> None:
        rows = [(10, 10, 10, 10, 100)] * 20 + [(10, 10, 10, 10, 300)]
        series = ohlc([list(map(float, r)) for r in rows])
        assert relative_volume(series, 20).last == pytest.approx(3.0)

    def test_the_reference_average_excludes_the_current_bar(
        self, ohlc: OHLCFactory
    ) -> None:
        """Including it damps the very spike being measured, worst when the spike
        is largest — precisely the bars a breakout filter cares about."""
        rows = [(10, 10, 10, 10, 100)] * 4 + [(10, 10, 10, 10, 500)]
        series = ohlc([list(map(float, r)) for r in rows])
        # Average of the prior four bars is 100, so 500 reads as 5.0. Including
        # the current bar would give an average of 180 and a reading of 2.8.
        assert relative_volume(series, 4).last == pytest.approx(5.0)

    def test_is_undefined_where_the_feed_reports_no_volume(
        self, from_closes: CloseFactory
    ) -> None:
        """Must not read as 'no unusual activity' — there is no information at all."""
        series = from_closes([100.0] * 30, volume=0)
        assert relative_volume(series, 20).last_or_none is None

    def test_raises_on_a_series_shorter_than_the_lookback(
        self, from_closes: CloseFactory
    ) -> None:
        with pytest.raises(InsufficientDataError, match="needs 21 bars"):
            relative_volume(from_closes([100.0] * 10), 20)

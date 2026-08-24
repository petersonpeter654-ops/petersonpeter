"""Tests for the indicator container and its shared helpers.

The alignment guarantee is the subject. If :class:`IndicatorSeries` lets two
misaligned series be compared, or lets a warmup value read as a number, every
indicator built on it inherits the bug.
"""

from __future__ import annotations

import math

import pytest

from apex.domain.indicators.base import (
    IndicatorSeries,
    check_period,
    require_length,
    rolling_mean,
    warmup_bars,
    wilder_smooth,
)
from apex.errors import DomainError, InsufficientDataError


def series(*values: float | None, name: str = "test") -> IndicatorSeries:
    return IndicatorSeries(name, tuple(values))


class TestConstruction:
    def test_requires_a_name_for_error_messages(self) -> None:
        with pytest.raises(DomainError, match="needs a name"):
            IndicatorSeries("  ", (1.0,))

    def test_an_empty_series_is_falsy(self) -> None:
        assert not series()
        assert series(1.0)


class TestReadingValues:
    def test_last_returns_the_most_recent_value(self) -> None:
        assert series(1.0, 2.0, 3.0).last == 3.0

    def test_last_raises_during_warmup_rather_than_returning_a_number(self) -> None:
        """The whole point. A strategy must never receive a value that does not exist."""
        with pytest.raises(InsufficientDataError, match="still warming up"):
            _ = series(None, None).last

    def test_last_raises_on_an_empty_series(self) -> None:
        with pytest.raises(InsufficientDataError, match="has no values"):
            _ = series().last

    def test_last_or_none_is_the_soft_form_for_optional_filters(self) -> None:
        assert series(None).last_or_none is None
        assert series(4.0).last_or_none == 4.0

    def test_at_returns_none_out_of_range_instead_of_raising(self) -> None:
        indicator = series(1.0, 2.0)
        assert indicator.at(-1) == 2.0
        assert indicator.at(99) is None
        assert indicator.at(-99) is None

    def test_is_ready_reports_whether_the_latest_value_exists(self) -> None:
        assert series(None, 1.0).is_ready
        assert not series(1.0, None).is_ready
        assert not series().is_ready

    def test_first_defined_index_marks_the_end_of_warmup(self) -> None:
        assert series(None, None, 5.0).first_defined_index == 2
        assert series(None, None).first_defined_index is None

    def test_defined_drops_warmup_for_aggregate_statistics(self) -> None:
        assert series(None, 1.0, 2.0).defined() == (1.0, 2.0)


class TestTail:
    def test_returns_the_last_n_values(self) -> None:
        assert series(1.0, 2.0, 3.0).tail(2) == (2.0, 3.0)

    def test_raises_when_the_window_reaches_into_warmup(self) -> None:
        """Silently returning two values for a request of three would shift every window."""
        with pytest.raises(InsufficientDataError, match="still warming up"):
            series(None, 2.0, 3.0).tail(3)

    def test_raises_when_there_are_not_enough_positions(self) -> None:
        with pytest.raises(InsufficientDataError, match="needs 5"):
            series(1.0, 2.0).tail(5)

    def test_rejects_a_non_positive_count(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            series(1.0).tail(0)


class TestShape:
    def test_change_measures_across_the_lookback(self) -> None:
        assert series(10.0, 12.0, 15.0).change(2) == 5.0

    def test_slope_is_change_per_bar(self) -> None:
        assert series(10.0, 12.0, 15.0).slope(2) == pytest.approx(2.5)

    def test_rising_and_falling_are_strict(self) -> None:
        flat = series(5.0, 5.0)
        assert not flat.is_rising()
        assert not flat.is_falling()
        assert series(5.0, 6.0).is_rising()
        assert series(6.0, 5.0).is_falling()


class TestCrossovers:
    def test_detects_a_cross_on_the_last_bar(self) -> None:
        fast = series(1.0, 3.0, name="fast")
        slow = series(2.0, 2.0, name="slow")
        assert fast.crossed_above(slow)
        assert not fast.crossed_below(slow)

    def test_a_touch_then_break_counts_as_a_cross(self) -> None:
        """Equal on the prior bar then above: the standard reading, and the one
        that fires on a moving average that flattens before turning."""
        fast = series(2.0, 3.0, name="fast")
        slow = series(2.0, 2.0, name="slow")
        assert fast.crossed_above(slow)

    def test_staying_above_is_not_a_cross(self) -> None:
        fast = series(3.0, 4.0, name="fast")
        slow = series(2.0, 2.0, name="slow")
        assert not fast.crossed_above(slow)

    def test_downward_cross(self) -> None:
        fast = series(3.0, 1.0, name="fast")
        slow = series(2.0, 2.0, name="slow")
        assert fast.crossed_below(slow)

    def test_warmup_reports_no_cross_rather_than_raising(self) -> None:
        fast = series(None, 3.0, name="fast")
        slow = series(2.0, 2.0, name="slow")
        assert not fast.crossed_above(slow)

    def test_refuses_to_compare_series_of_different_lengths(self) -> None:
        """Different lengths mean different bars; any answer would compare two instants."""
        with pytest.raises(DomainError, match="do not line up"):
            series(1.0, 2.0, name="fast").crossed_above(series(1.0, name="slow"))

    def test_a_single_bar_cannot_show_a_cross(self) -> None:
        assert not series(5.0, name="a").crossed_above(series(1.0, name="b"))


class TestCheckPeriod:
    def test_rejects_a_period_below_the_minimum(self) -> None:
        with pytest.raises(DomainError, match="at least 2"):
            check_period(1, name="x", minimum=2)

    def test_rejects_a_bool_masquerading_as_an_int(self) -> None:
        """``True`` is an int in Python; a period of True is a config error."""
        with pytest.raises(DomainError, match="must be an int"):
            check_period(True, name="x")

    def test_returns_the_period_for_chaining(self) -> None:
        assert check_period(14, name="x") == 14


class TestRequireLength:
    def test_names_both_counts_so_the_log_says_how_much_more_to_fetch(self) -> None:
        with pytest.raises(InsufficientDataError, match="needs 20 bars, got 5"):
            require_length([0] * 5, 20, name="ema(20)")


class TestRollingMean:
    def test_is_index_aligned_with_none_before_the_first_window(self) -> None:
        assert rolling_mean([1, 2, 3, 4, 5], 3) == [None, None, 2.0, 3.0, 4.0]

    def test_returns_all_none_when_the_input_is_too_short(self) -> None:
        assert rolling_mean([1, 2], 3) == [None, None]

    def test_stays_accurate_over_a_long_series(self) -> None:
        """Guards the running-sum optimisation against accumulated float drift."""
        values = [1.0 + (i % 7) * 0.1 for i in range(20_000)]
        result = rolling_mean(values, 50)
        expected = math.fsum(values[-50:]) / 50
        assert result[-1] == pytest.approx(expected, abs=1e-12)


class TestWilderSmoothing:
    def test_seeds_with_the_simple_mean_of_the_first_window(self) -> None:
        result = wilder_smooth([2.0, 4.0, 6.0], 3)
        assert result[:2] == [None, None]
        assert result[2] == pytest.approx(4.0)

    def test_recursion_matches_wilders_formula(self) -> None:
        """Seeded at 4, the next value is (4 * 2 + 10) / 3 = 6."""
        result = wilder_smooth([2.0, 4.0, 6.0, 10.0], 3)
        assert result[3] == pytest.approx(6.0)

    def test_is_not_an_ema_of_the_same_period(self) -> None:
        """Substituting one for the other yields plausible values that match no chart."""
        values = [1.0, 5.0, 2.0, 8.0, 3.0, 9.0, 4.0]
        wilder = wilder_smooth(values, 3)[-1]
        k = 2 / (3 + 1)
        ema_value = sum(values[:3]) / 3
        for value in values[3:]:
            ema_value = value * k + ema_value * (1 - k)
        assert wilder is not None
        assert wilder != pytest.approx(ema_value)


class TestWarmupBars:
    def test_a_simple_average_needs_exactly_its_period(self) -> None:
        assert warmup_bars(50, smoothing="simple") == 50

    def test_recursive_averages_need_more_so_backtest_and_live_agree(self) -> None:
        """The parity hazard: the same EMA over different history lengths differs."""
        assert warmup_bars(50, smoothing="exponential") == 500
        # Wilder decays at 1/period against an EMA's 2/(period+1), so it needs
        # twice the history to reach the same residual.
        assert warmup_bars(14, smoothing="wilder") == 280

    def test_rejects_a_nonsense_period(self) -> None:
        with pytest.raises(DomainError):
            warmup_bars(0)

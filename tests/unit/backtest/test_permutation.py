"""Tests for the permutation null.

Two things have to be true for this module to be worth anything, and they pull
against each other. The permuted series must be *statistically the same* as the
original — same returns, same volatility, same candle shapes — or the null is
easier than reality and every strategy clears it. And it must be *sequentially
different*, or the null is the strategy's own data and nothing clears it.

Most of the tests below check one or the other. The p-value tests are
arithmetic, and exist because an off-by-one there is the difference between
"one run in twenty" and "impossible".
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import pairwise
from random import Random

import pytest

from apex.backtest import MINIMUM_PERMUTATIONS, permutation_test, permute
from apex.domain.bar import Bar, BarSeries
from apex.domain.types import Timeframe
from apex.errors import DomainError


def _trending(count: int = 400, *, seed: int = 1) -> BarSeries:
    """A series with drift and volatility clustering, so there is order to destroy.

    Independent gaussian returns would not do: they have no sequential
    structure, so a permutation could not remove any and the tests below would
    pass against a function that returned its input. The variance here depends
    on the size of the previous move, which is the clustering real markets show
    and the thing the shuffle is supposed to break.
    """
    rng = Random(seed)
    start = datetime(2024, 1, 1, tzinfo=UTC)
    price = 100.0
    shock = 0.01
    bars: list[Bar] = []
    for index in range(count):
        opened = price
        shock = 0.002 + 0.90 * abs(shock)
        shock = rng.gauss(0, shock)
        price *= 1.0 + 0.001 + shock
        # Built around both ends, because Bar requires the open and the close
        # to sit inside the range — a wick is not optional.
        high = max(opened, price) * (1 + abs(rng.gauss(0, 0.004)))
        low = min(opened, price) * (1 - abs(rng.gauss(0, 0.004)))
        bars.append(
            Bar(
                timestamp=start + timedelta(hours=index),
                timeframe=Timeframe.H1,
                open=Decimal(str(round(opened, 6))),
                high=Decimal(str(round(high, 6))),
                low=Decimal(str(round(low, 6))),
                close=Decimal(str(round(price, 6))),
                volume=Decimal(index + 1),
            )
        )
    return BarSeries("BTC_USD", Timeframe.H1, bars)


def _log_returns(series: BarSeries) -> list[float]:
    closes = [float(bar.close) for bar in series]
    return [math.log(b / a) for a, b in pairwise(closes)]


class TestThePermutedSeriesIsStillTheSameMarket:
    def test_it_keeps_every_timestamp(self) -> None:
        series = _trending()
        shuffled = permute(series, Random(0))
        assert [bar.timestamp for bar in shuffled] == [bar.timestamp for bar in series]

    def test_it_keeps_the_symbol_and_timeframe(self) -> None:
        shuffled = permute(_trending(), Random(0))
        assert shuffled.symbol == "BTC_USD"
        assert shuffled.timeframe is Timeframe.H1

    def test_it_keeps_the_multiset_of_returns(self) -> None:
        """Same moves in a different order — so the total drift is unchanged."""
        series = _trending()
        shuffled = permute(series, Random(0))
        assert sum(_log_returns(shuffled)) == pytest.approx(
            sum(_log_returns(series)), abs=1e-9
        )

    def test_it_keeps_the_volatility(self) -> None:
        series = _trending()
        shuffled = permute(series, Random(0))
        original, permuted = _log_returns(series), _log_returns(shuffled)
        assert _stdev(permuted) == pytest.approx(_stdev(original), rel=1e-9)

    def test_every_permuted_bar_is_internally_consistent(self) -> None:
        """The reason the four log offsets travel together.

        Shuffling them independently would put a high below a close, which is
        not a bar any venue printed and which ``Bar`` would reject outright.
        """
        for seed in range(10):
            for bar in permute(_trending(), Random(seed)):
                assert bar.high >= max(bar.open, bar.close)
                assert bar.low <= min(bar.open, bar.close)
                assert bar.high >= bar.low

    def test_it_starts_where_the_original_started(self) -> None:
        series = _trending()
        assert permute(series, Random(0)).first == series.first


class TestThePermutedSeriesHasLostItsOrder:
    def test_the_sequence_actually_changes(self) -> None:
        series = _trending()
        shuffled = permute(series, Random(0))
        assert [b.close for b in shuffled] != [b.close for b in series]

    def test_it_destroys_volatility_clustering(self) -> None:
        """The signature of real markets, and of nothing a shuffle produces."""
        series = _trending(count=3000)
        before = _autocorrelation([abs(r) for r in _log_returns(series)])
        after = _autocorrelation([abs(r) for r in _log_returns(permute(series, Random(4)))])
        assert before > 0.05
        assert abs(after) < 0.05


class TestReproducibility:
    def test_the_same_seed_gives_the_same_series(self) -> None:
        series = _trending()
        assert [b.close for b in permute(series, Random(11))] == [
            b.close for b in permute(series, Random(11))
        ]

    def test_a_different_seed_gives_a_different_series(self) -> None:
        series = _trending()
        assert [b.close for b in permute(series, Random(11))] != [
            b.close for b in permute(series, Random(12))
        ]


class TestItRefusesWhatItCannotDo:
    def test_a_series_too_short_to_shuffle_raises(self) -> None:
        series = _trending(count=2)
        with pytest.raises(DomainError, match="at least 3"):
            permute(series, Random(0))

    def test_too_few_permutations_raises_rather_than_reporting_a_coarse_p(self) -> None:
        with pytest.raises(DomainError, match="cannot express"):
            permutation_test(Decimal("0.5"), [Decimal(0)] * (MINIMUM_PERMUTATIONS - 1))


class TestTheStatistic:
    def test_nineteen_permutations_can_never_reach_significance(self) -> None:
        """Which is why the minimum is 20: 1/20 is 0.05, and the test is strict."""
        assert 1 / (MINIMUM_PERMUTATIONS - 1 + 1) == 0.05
        assert not permutation_test(Decimal(10), [Decimal(0)] * 20).p_value >= 0.05

    def test_a_result_no_permutation_beats_gets_the_floor_not_zero(self) -> None:
        """A p-value of zero would claim more than a finite sample can."""
        outcome = permutation_test(Decimal(10), [Decimal(0)] * 20)
        assert outcome.p_value == pytest.approx(1 / 21)
        assert outcome.is_significant

    def test_a_result_the_null_matches_is_not_significant(self) -> None:
        outcome = permutation_test(Decimal(0), [Decimal(0)] * 20)
        assert outcome.p_value == pytest.approx(1.0)
        assert not outcome.is_significant

    def test_ties_count_against_the_result(self) -> None:
        """``>=``, not ``>``. A permutation that merely equalled the run is not
        evidence the run was better than it."""
        null = [Decimal(1)] * 5 + [Decimal(0)] * 15
        assert permutation_test(Decimal(1), null).p_value == pytest.approx(6 / 21)
        assert permutation_test(Decimal(2), null).p_value == pytest.approx(1 / 21)

    def test_null_mean_and_best_describe_the_bar_that_was_cleared(self) -> None:
        null = [Decimal(-1)] * 10 + [Decimal(3)] * 10
        outcome = permutation_test(Decimal(5), null)
        assert outcome.null_mean == Decimal(1)
        assert outcome.null_best == Decimal(3)

    def test_the_null_is_reported_in_ascending_order(self) -> None:
        outcome = permutation_test(Decimal(9), [Decimal(3), Decimal(-1), Decimal(2)] * 7)
        assert list(outcome.null) == sorted(outcome.null)

    def test_the_summary_says_which_way_it_went(self) -> None:
        assert "beats its null" in permutation_test(Decimal(10), [Decimal(0)] * 20).summary()
        assert "NOT distinguishable" in permutation_test(
            Decimal(0), [Decimal(0)] * 20
        ).summary()


def _stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def _autocorrelation(values: list[float], lag: int = 1) -> float:
    mean = sum(values) / len(values)
    numerator = sum(
        (values[i] - mean) * (values[i + lag] - mean) for i in range(len(values) - lag)
    )
    return numerator / sum((v - mean) ** 2 for v in values)

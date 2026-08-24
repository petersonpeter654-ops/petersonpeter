"""Tests for swing detection, trend structure and Fibonacci levels.

The lookahead tests are the reason this module is the longest. A swing high is
recognisable only after the bars that confirm it exist, and a backtest that
ignores that gap produces beautiful equity curves and loses money live. Every
guard against it is asserted here.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from decimal import Decimal

import pytest

from apex.domain.bar import BarSeries
from apex.domain.indicators.structure import (
    StructureTrend,
    SwingKind,
    fibonacci_levels,
    find_swings,
    market_structure,
    price_range,
)
from apex.domain.instrument import Instrument
from apex.domain.types import Direction
from apex.errors import DomainError, InsufficientDataError

# Mirrors the fixture signatures in conftest.py. Declared locally rather than
# imported so the test tree stays a plain directory of modules with no package
# machinery of its own.
CloseFactory = Callable[..., BarSeries]
OHLCFactory = Callable[..., BarSeries]


def _peak(highs: list[float]) -> list[list[float]]:
    """Rows whose highs follow ``highs`` and whose lows mirror them."""
    return [[h - 1, h, h - 2, h - 1] for h in highs]


def _valley(lows: list[float]) -> list[list[float]]:
    return [[low + 1, low + 2, low, low + 1] for low in lows]


class TestFindSwings:
    def test_finds_a_high_that_leads_its_neighbours_on_both_sides(
        self, ohlc: OHLCFactory
    ) -> None:
        series = ohlc(_peak([100, 101, 105, 101, 100]))
        swings = find_swings(series, strength=2)
        highs = [s for s in swings if s.kind is SwingKind.HIGH]
        assert len(highs) == 1
        assert highs[0].index == 2
        assert highs[0].price == Decimal("105")

    def test_finds_a_low_the_same_way(self, ohlc: OHLCFactory) -> None:
        series = ohlc(_valley([100, 99, 95, 99, 100]))
        lows = [s for s in find_swings(series, strength=2) if s.kind is SwingKind.LOW]
        assert len(lows) == 1
        assert lows[0].price == Decimal("95")

    def test_a_flat_top_resolves_to_one_swing_at_its_final_bar(
        self, ohlc: OHLCFactory
    ) -> None:
        """Coarse ticks produce plateaus constantly. Strictly-greater on both sides
        finds nothing here; greater-or-equal on both sides finds three swings where
        there is one level."""
        series = ohlc(_peak([100, 105, 105, 105, 100, 99, 98]))
        highs = [s for s in find_swings(series, strength=2) if s.kind is SwingKind.HIGH]
        assert [h.index for h in highs] == [3]

    def test_higher_strength_ignores_minor_noise(self, ohlc: OHLCFactory) -> None:
        highs = [100, 102, 101, 103, 101, 102, 100, 99, 98]
        series = ohlc(_peak([float(h) for h in highs]))
        loose = find_swings(series, strength=1)
        tight = find_swings(series, strength=3)
        assert len(loose) > len(tight)

    def test_rejects_a_strength_below_one(self, ohlc: OHLCFactory) -> None:
        series = ohlc(_peak([100, 101, 105, 101, 100]))
        with pytest.raises(DomainError, match="at least 1"):
            find_swings(series, strength=0)

    def test_raises_on_a_series_too_short_to_hold_a_swing(self, ohlc: OHLCFactory) -> None:
        series = ohlc(_peak([100, 105, 100]))
        with pytest.raises(InsufficientDataError, match="needs 5 bars, got 3"):
            find_swings(series, strength=2)

    def test_swings_come_back_in_chronological_order(self, ohlc: OHLCFactory) -> None:
        series = ohlc(_peak([100, 105, 100, 95, 100, 106, 100, 94, 100]))
        swings = find_swings(series, strength=1)
        assert [s.index for s in swings] == sorted(s.index for s in swings)


class TestLookahead:
    def test_a_swing_is_confirmed_only_after_its_right_hand_bars_close(
        self, ohlc: OHLCFactory
    ) -> None:
        """The gap between when a swing happened and when it became visible is
        exactly the lookahead a naive implementation steals."""
        series = ohlc(_peak([100, 101, 105, 101, 100]))
        swing = next(s for s in find_swings(series, strength=2) if s.kind is SwingKind.HIGH)
        assert swing.confirmed_at > swing.timestamp
        assert swing.confirmed_at == series.bars[4].end_time

    def test_was_visible_at_refuses_the_moment_the_swing_formed(
        self, ohlc: OHLCFactory
    ) -> None:
        series = ohlc(_peak([100, 101, 105, 101, 100]))
        swing = next(s for s in find_swings(series, strength=2) if s.kind is SwingKind.HIGH)
        assert not swing.was_visible_at(swing.timestamp)
        assert not swing.was_visible_at(swing.confirmed_at - timedelta(seconds=1))
        assert swing.was_visible_at(swing.confirmed_at)

    def test_confirmed_only_hides_the_developing_right_edge(
        self, ohlc: OHLCFactory
    ) -> None:
        """The last bars may still become a swing or stop being one. Acting on
        them is trading a pattern that has not formed."""
        series = ohlc(_peak([100, 101, 105, 101, 100, 99, 104]))
        confirmed = find_swings(series, strength=2, confirmed_only=True)
        provisional = find_swings(series, strength=2, confirmed_only=False)
        assert len(provisional) > len(confirmed)
        assert all(not s.is_provisional for s in confirmed)

    def test_a_provisional_swing_never_claims_to_be_visible(
        self, ohlc: OHLCFactory
    ) -> None:
        series = ohlc(_peak([100, 101, 105, 101, 100, 99, 104]))
        provisional = [
            s for s in find_swings(series, strength=2, confirmed_only=False) if s.is_provisional
        ]
        assert provisional
        far_future = series.bars[-1].end_time + timedelta(days=365)
        assert all(not s.was_visible_at(far_future) for s in provisional)

    def test_market_structure_drops_swings_not_yet_visible_at_the_evaluation_time(
        self, ohlc: OHLCFactory
    ) -> None:
        """Belt and braces for a caller holding swings computed over a longer
        series than the moment being evaluated."""
        series = ohlc(_peak([100, 105, 100, 95, 100, 106, 100, 94, 100, 107, 100]))
        early = series.bars[3].end_time
        structure = market_structure(series, strength=1, as_of=early)
        assert all(s.confirmed_at <= early for s in structure.swings)
        assert len(structure.swings) < len(market_structure(series, strength=1).swings)


class TestMarketStructure:
    def test_higher_highs_and_higher_lows_are_an_uptrend(self, ohlc: OHLCFactory) -> None:
        rows = [
            [100, 102, 98, 100],
            [100, 106, 99, 105],  # swing high 106
            [105, 106, 101, 102],
            [102, 104, 100, 101],  # swing low 100
            [101, 112, 101, 110],  # swing high 112
            [110, 111, 105, 106],
            [106, 108, 104, 105],  # swing low 104
            [105, 118, 105, 116],  # swing high 118
            [116, 117, 110, 111],
        ]
        structure = market_structure(ohlc([[float(v) for v in r] for r in rows]), strength=1)
        assert structure.trend is StructureTrend.UPTREND
        assert structure.bias is Direction.LONG
        assert structure.is_established

    def test_lower_highs_and_lower_lows_are_a_downtrend(self, ohlc: OHLCFactory) -> None:
        rows = [
            [116, 117, 110, 111],
            [111, 118, 110, 116],  # swing high 118
            [116, 117, 105, 106],
            [106, 108, 104, 105],  # swing low 104
            [105, 112, 105, 110],  # swing high 112
            [110, 111, 101, 102],
            [102, 104, 100, 101],  # swing low 100
            [103, 106, 102, 105],  # swing high 106
            [99, 101, 96, 97],
        ]
        structure = market_structure(ohlc([[float(v) for v in r] for r in rows]), strength=1)
        assert structure.trend is StructureTrend.DOWNTREND
        assert structure.bias is Direction.SHORT

    def test_a_higher_high_without_a_higher_low_is_not_an_uptrend(
        self, ohlc: OHLCFactory
    ) -> None:
        """The failed breakout that ends a trend makes a higher high. Calling that
        an uptrend buys the top."""
        rows = [
            [100, 102, 98, 100],
            [100, 106, 99, 105],  # swing high 106
            [105, 106, 101, 102],
            [102, 104, 95, 96],  # swing low 95
            [96, 112, 96, 110],  # swing high 112 — higher
            [110, 111, 105, 106],
            [106, 108, 90, 91],  # swing low 90 — lower
            [91, 100, 91, 99],
            [99, 100, 92, 93],
        ]
        structure = market_structure(ohlc([[float(v) for v in r] for r in rows]), strength=1)
        assert structure.trend is StructureTrend.RANGE
        assert structure.bias is None

    def test_too_few_swings_is_distinguishable_from_a_genuine_range(
        self, from_closes: CloseFactory
    ) -> None:
        """Both classify as RANGE, but one is warmup and one is a tradable read."""
        flat = from_closes([100.0] * 20)
        structure = market_structure(flat, strength=3)
        assert structure.trend is StructureTrend.RANGE
        assert not structure.is_established

    def test_structure_break_below_invalidates_an_uptrend(self, ohlc: OHLCFactory) -> None:
        rows = _peak([100.0, 105.0, 100.0, 95.0, 100.0])
        structure = market_structure(ohlc(rows), strength=1)
        low = structure.last_low
        assert low is not None
        assert structure.broke_below_structure(low.price - Decimal(1))
        assert not structure.broke_below_structure(low.price + Decimal(1))

    def test_structure_break_above_is_the_mirror(self, ohlc: OHLCFactory) -> None:
        rows = _peak([100.0, 105.0, 100.0, 95.0, 100.0])
        structure = market_structure(ohlc(rows), strength=1)
        high = structure.last_high
        assert high is not None
        assert structure.broke_above_structure(high.price + Decimal(1))

    def test_reports_no_break_when_there_are_no_swings_yet(
        self, from_closes: CloseFactory
    ) -> None:
        structure = market_structure(from_closes([100.0] * 20), strength=3)
        assert structure.last_high is None
        assert not structure.broke_above_structure(Decimal(999))


class TestPriceRange:
    def test_returns_the_exact_extremes_as_decimals(self, ohlc: OHLCFactory) -> None:
        series = ohlc([(100, 110, 90, 100), (100, 120, 95, 100), (100, 105, 80, 100)])
        low, high = price_range(series, 3)
        assert (low, high) == (Decimal("80"), Decimal("120"))
        assert isinstance(low, Decimal)

    def test_only_looks_back_as_far_as_asked(self, ohlc: OHLCFactory) -> None:
        series = ohlc([(100, 200, 10, 100), (100, 110, 90, 100), (100, 105, 95, 100)])
        assert price_range(series, 2) == (Decimal("90"), Decimal("110"))

    def test_raises_when_the_lookback_exceeds_the_history(self, ohlc: OHLCFactory) -> None:
        series = ohlc([(100, 110, 90, 100)])
        with pytest.raises(InsufficientDataError):
            price_range(series, 50)

    def test_rejects_a_nonsense_lookback(self, ohlc: OHLCFactory) -> None:
        series = ohlc([(100, 110, 90, 100)])
        with pytest.raises(DomainError, match="at least 1"):
            price_range(series, 0)


class TestFibonacci:
    def test_long_retracements_sit_below_the_high(self) -> None:
        levels = fibonacci_levels(Decimal(100), Decimal(200), Direction.LONG)
        assert levels.retracements[Decimal("0.5")] == Decimal(150)
        assert levels.retracements[Decimal("0.618")] == Decimal("138.200")
        assert all(price < Decimal(200) for price in levels.retracements.values())

    def test_short_retracements_sit_above_the_low(self) -> None:
        """Getting the direction backwards puts every level on the wrong side of
        price — obvious on a chart, invisible inside a scoring component."""
        levels = fibonacci_levels(Decimal(100), Decimal(200), Direction.SHORT)
        assert levels.retracements[Decimal("0.618")] == Decimal("161.800")
        assert all(price > Decimal(100) for price in levels.retracements.values())

    def test_long_extensions_project_beyond_the_high(self) -> None:
        levels = fibonacci_levels(Decimal(100), Decimal(200), Direction.LONG)
        assert levels.extensions[Decimal("1.618")] == Decimal("261.800")

    def test_short_extensions_project_below_the_low(self) -> None:
        levels = fibonacci_levels(Decimal(100), Decimal(200), Direction.SHORT)
        assert levels.extensions[Decimal("1.618")] == Decimal("38.200")

    def test_rejects_a_zero_span_that_would_collapse_every_level_together(self) -> None:
        """Otherwise a confluence check silently becomes 'everything agrees'."""
        with pytest.raises(DomainError, match="strictly above"):
            fibonacci_levels(Decimal(100), Decimal(100), Direction.LONG)

    def test_rejects_an_inverted_span(self) -> None:
        with pytest.raises(DomainError, match="strictly above"):
            fibonacci_levels(Decimal(200), Decimal(100), Direction.LONG)

    def test_golden_zone_is_ordered_by_price_in_both_directions(self) -> None:
        for direction in (Direction.LONG, Direction.SHORT):
            lower, upper = fibonacci_levels(
                Decimal(100), Decimal(200), direction
            ).golden_zone
            assert lower < upper

    def test_reports_whether_price_is_in_the_golden_zone(self) -> None:
        levels = fibonacci_levels(Decimal(100), Decimal(200), Direction.LONG)
        assert levels.is_in_golden_zone(Decimal("145"))
        assert not levels.is_in_golden_zone(Decimal("195"))

    def test_finds_the_nearest_level_to_a_price(self) -> None:
        levels = fibonacci_levels(Decimal(100), Decimal(200), Direction.LONG)
        ratio, price = levels.nearest(Decimal("139"))
        assert ratio == Decimal("0.618")
        assert price == Decimal("138.200")

    def test_snaps_to_the_tick_grid_when_given_an_instrument(
        self, eurusd: Instrument
    ) -> None:
        """So a level is usable directly as a limit price instead of being rejected."""
        levels = fibonacci_levels(
            Decimal("1.10000"), Decimal("1.12345"), Direction.LONG, instrument=eurusd
        )
        for price in levels.retracements.values():
            assert eurusd.is_valid_price(price)

    def test_levels_are_decimals_because_they_are_prices(self) -> None:
        levels = fibonacci_levels(Decimal(100), Decimal(200), Direction.LONG)
        assert all(isinstance(p, Decimal) for p in levels.retracements.values())

    def test_the_level_mapping_cannot_be_mutated_by_a_caller(self) -> None:
        levels = fibonacci_levels(Decimal(100), Decimal(200), Direction.LONG)
        with pytest.raises(TypeError):
            levels.retracements[Decimal("0.5")] = Decimal(0)  # type: ignore[index]

    def test_span_is_the_measured_move(self) -> None:
        assert fibonacci_levels(Decimal(100), Decimal(250), Direction.LONG).span == Decimal(150)

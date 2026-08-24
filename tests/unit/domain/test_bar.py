"""Tests for bars, quotes and bar series."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from apex.domain.bar import Bar, BarSeries, Quote
from apex.domain.types import Direction, Timeframe
from apex.errors import DomainError, InsufficientDataError

# Mirrors the fixture signatures in conftest.py. Declared locally rather than
# imported so the test tree stays a plain directory of modules with no package
# machinery of its own.
BarFactory = Callable[..., Bar]
SeriesFactory = Callable[..., BarSeries]

M5_OPEN = datetime(2026, 1, 15, 10, 5, tzinfo=UTC)


def _bar(**overrides: object) -> Bar:
    defaults: dict[str, object] = {
        "timestamp": M5_OPEN,
        "timeframe": Timeframe.M5,
        "open": Decimal("1.10000"),
        "high": Decimal("1.10100"),
        "low": Decimal("1.09900"),
        "close": Decimal("1.10050"),
        "volume": Decimal(500),
    }
    defaults.update(overrides)
    return Bar(**defaults)  # type: ignore[arg-type]


class TestBarValidation:
    def test_rejects_a_close_stamped_bar(self) -> None:
        """The defect this catches shifts every bar forward one interval, silently.

        A feed that stamps the 10:05-10:10 candle as "10:10" makes a backtest
        decide at 10:05 using price action from 10:05-10:10 — reading the future
        while producing a plausible equity curve.
        """
        with pytest.raises(DomainError, match="stamps bars with"):
            _bar(timestamp=datetime(2026, 1, 15, 10, 7, tzinfo=UTC))

    def test_rejects_a_naive_timestamp(self) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            _bar(timestamp=datetime(2026, 1, 15, 10, 5))

    def test_normalises_a_non_utc_timestamp(self) -> None:
        """Same instant, expressed in UTC — 05:05 New York is 10:05 UTC in January."""
        from apex.timeutil import tz

        bar = _bar(timestamp=datetime(2026, 1, 15, 5, 5, tzinfo=tz("America/New_York")))
        assert bar.timestamp == M5_OPEN

    def test_rejects_high_below_low(self) -> None:
        with pytest.raises(DomainError, match="is below low"):
            _bar(high=Decimal("1.09000"), low=Decimal("1.10000"))

    def test_rejects_an_open_outside_the_range(self) -> None:
        """Means the feed misaligned its fields; every indicator on it is meaningless."""
        with pytest.raises(DomainError, match=r"open .* is outside"):
            _bar(open=Decimal("1.20000"))

    def test_rejects_a_close_outside_the_range(self) -> None:
        with pytest.raises(DomainError, match=r"close .* is outside"):
            _bar(close=Decimal("1.00000"))

    @pytest.mark.parametrize("price", [Decimal(0), Decimal("-1.5")])
    def test_rejects_a_non_positive_price(self, price: Decimal) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            _bar(open=price, high=price, low=price, close=price)

    def test_rejects_negative_volume(self) -> None:
        with pytest.raises(DomainError, match="volume must not be negative"):
            _bar(volume=Decimal(-1))

    def test_accepts_a_flat_bar(self) -> None:
        flat = Decimal("1.10000")
        bar = _bar(open=flat, high=flat, low=flat, close=flat)
        assert bar.range == 0

    def test_is_hashable(self) -> None:
        assert len({_bar(), _bar()}) == 1


class TestBarGeometry:
    def test_end_time_is_the_open_plus_one_interval(self) -> None:
        assert _bar().end_time == datetime(2026, 1, 15, 10, 10, tzinfo=UTC)

    def test_range_body_and_wicks(self) -> None:
        bar = _bar(
            open=Decimal("1.10000"),
            high=Decimal("1.10100"),
            low=Decimal("1.09900"),
            close=Decimal("1.10050"),
        )
        assert bar.range == Decimal("0.00200")
        assert bar.body == Decimal("0.00050")
        assert bar.upper_wick == Decimal("0.00050")
        assert bar.lower_wick == Decimal("0.00100")

    def test_body_size_is_unsigned(self) -> None:
        assert _bar(close=Decimal("1.09950")).body_size == Decimal("0.00050")

    def test_direction_of_a_doji_is_none(self) -> None:
        assert _bar(close=Decimal("1.10000")).direction is None

    def test_direction_follows_the_body(self) -> None:
        assert _bar(close=Decimal("1.10050")).direction is Direction.LONG
        assert _bar(close=Decimal("1.09950")).direction is Direction.SHORT

    def test_typical_price(self) -> None:
        bar = _bar(open=Decimal(100), high=Decimal(110), low=Decimal(94), close=Decimal(105))
        assert bar.typical_price == Decimal(103)

    def test_weighted_close_favours_the_close(self) -> None:
        bar = _bar(open=Decimal(100), high=Decimal(110), low=Decimal(90), close=Decimal(100))
        assert bar.weighted_close == Decimal(100)

    def test_contains_reports_whether_a_level_traded(self) -> None:
        bar = _bar()
        assert bar.contains(Decimal("1.10000"))
        assert not bar.contains(Decimal("1.20000"))


class TestTrueRange:
    def test_without_a_previous_bar_it_is_the_plain_range(self) -> None:
        assert _bar().true_range() == _bar().range

    def test_spans_a_gap_that_price_never_traded_through(self) -> None:
        """A stock closing at 100 and opening at 95 was volatile; the raw range hides it."""
        previous = _bar(
            timestamp=datetime(2026, 1, 15, 10, 0, tzinfo=UTC),
            open=Decimal(100),
            high=Decimal(101),
            low=Decimal(99),
            close=Decimal(100),
        )
        gapped = _bar(open=Decimal(95), high=Decimal(96), low=Decimal(94), close=Decimal(95))
        assert gapped.range == Decimal(2)
        assert gapped.true_range(previous) == Decimal(6)

    def test_gap_from_is_signed(self) -> None:
        previous = _bar(
            timestamp=datetime(2026, 1, 15, 10, 0, tzinfo=UTC),
            open=Decimal(100),
            high=Decimal(101),
            low=Decimal(99),
            close=Decimal(100),
        )
        down = _bar(open=Decimal(95), high=Decimal(96), low=Decimal(94), close=Decimal(95))
        assert down.gap_from(previous) == Decimal(-5)


class TestQuote:
    def test_rejects_a_crossed_quote(self) -> None:
        """Feeds do cross during news, but a crossed quote is not tradeable."""
        with pytest.raises(DomainError, match="crossed quote"):
            Quote("EUR_USD", M5_OPEN, bid=Decimal("1.10010"), ask=Decimal("1.10000"))

    def test_rejects_a_non_positive_price(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            Quote("EUR_USD", M5_OPEN, bid=Decimal(0), ask=Decimal("1.10000"))

    def test_allows_a_locked_market(self) -> None:
        """Bid equal to ask is unusual but real, and it is tradeable."""
        locked = Quote("EUR_USD", M5_OPEN, bid=Decimal("1.10000"), ask=Decimal("1.10000"))
        assert locked.spread == 0

    def test_mid_and_spread(self) -> None:
        quote = Quote("EUR_USD", M5_OPEN, bid=Decimal("1.10000"), ask=Decimal("1.10020"))
        assert quote.mid == Decimal("1.10010")
        assert quote.spread == Decimal("0.00020")

    def test_opening_a_long_pays_the_ask_and_closing_it_hits_the_bid(self) -> None:
        """Pricing both sides at the mid pays half the spread instead of all of it."""
        quote = Quote("EUR_USD", M5_OPEN, bid=Decimal("1.10000"), ask=Decimal("1.10020"))
        assert quote.price_for(Direction.LONG, opening=True) == quote.ask
        assert quote.price_for(Direction.LONG, opening=False) == quote.bid

    def test_opening_a_short_hits_the_bid_and_closing_it_pays_the_ask(self) -> None:
        quote = Quote("EUR_USD", M5_OPEN, bid=Decimal("1.10000"), ask=Decimal("1.10020"))
        assert quote.price_for(Direction.SHORT, opening=True) == quote.bid
        assert quote.price_for(Direction.SHORT, opening=False) == quote.ask


class TestBarSeriesValidation:
    def test_rejects_duplicate_timestamps(self, make_bar: BarFactory) -> None:
        """The signature of two overlapping fetches merged without deduplication."""
        bar = make_bar(M5_OPEN)
        with pytest.raises(DomainError, match="double-counting"):
            BarSeries("EUR_USD", Timeframe.M5, [bar, bar])

    def test_rejects_out_of_order_bars(self, make_bar: BarFactory) -> None:
        later = make_bar(datetime(2026, 1, 15, 10, 10, tzinfo=UTC))
        earlier = make_bar(M5_OPEN)
        with pytest.raises(DomainError, match="out of order"):
            BarSeries("EUR_USD", Timeframe.M5, [later, earlier])

    def test_rejects_a_bar_of_the_wrong_timeframe(self, make_bar: BarFactory) -> None:
        h1 = make_bar(datetime(2026, 1, 15, 10, 0, tzinfo=UTC), timeframe=Timeframe.H1)
        with pytest.raises(DomainError, match="declared M5 but contains a H1"):
            BarSeries("EUR_USD", Timeframe.M5, [h1])

    def test_allows_a_weekend_gap(self, make_bar: BarFactory) -> None:
        """Markets close. Index distance must never be read as elapsed time."""
        friday = make_bar(datetime(2026, 1, 16, 20, 0, tzinfo=UTC), timeframe=Timeframe.H1)
        monday = make_bar(datetime(2026, 1, 19, 8, 0, tzinfo=UTC), timeframe=Timeframe.H1)
        assert len(BarSeries("EUR_USD", Timeframe.H1, [friday, monday])) == 2

    def test_an_empty_series_is_valid_but_falsy(self) -> None:
        series = BarSeries("EUR_USD", Timeframe.M5, [])
        assert not series
        assert len(series) == 0


class TestBarSeriesAccess:
    def test_last_on_an_empty_series_is_a_warmup_condition_not_a_crash(self) -> None:
        with pytest.raises(InsufficientDataError, match="no M5 bars"):
            _ = BarSeries("EUR_USD", Timeframe.M5, []).last

    def test_tail_returns_the_most_recent_bars(self, make_series: SeriesFactory) -> None:
        series = make_series(count=10)
        assert len(series.tail(3)) == 3
        assert series.tail(3).last == series.last

    def test_tail_returns_fewer_rather_than_padding(self, make_series: SeriesFactory) -> None:
        assert len(make_series(count=2).tail(10)) == 2

    def test_require_refuses_to_compute_on_too_little_history(
        self, make_series: SeriesFactory
    ) -> None:
        """A 200-period EMA seeded on 30 bars is not one, and nothing downstream knows."""
        with pytest.raises(InsufficientDataError, match="has 5 bars, needs 200"):
            make_series(count=5).require(200)

    def test_require_returns_exactly_the_requested_count(
        self, make_series: SeriesFactory
    ) -> None:
        assert len(make_series(count=50).require(20)) == 20

    def test_slicing_yields_a_series(self, make_series: SeriesFactory) -> None:
        sliced = make_series(count=10)[2:5]
        assert isinstance(sliced, BarSeries)
        assert len(sliced) == 3

    def test_indexing_yields_a_bar(self, make_series: SeriesFactory) -> None:
        assert isinstance(make_series(count=3)[0], Bar)

    def test_iteration_is_chronological(self, make_series: SeriesFactory) -> None:
        stamps = [bar.timestamp for bar in make_series(count=5)]
        assert stamps == sorted(stamps)


class TestBarSeriesUntil:
    def test_excludes_a_bar_still_forming(self, make_series: SeriesFactory) -> None:
        """The 10:05 bar is not usable at 10:07; its close has not happened."""
        series = make_series(count=3)  # 10:00, 10:05, 10:10
        cutoff = datetime(2026, 1, 15, 10, 7, tzinfo=UTC)
        assert len(series.until(cutoff)) == 1

    def test_a_bar_closing_exactly_at_the_cutoff_is_included_when_inclusive(
        self, make_series: SeriesFactory
    ) -> None:
        """At 10:05 the 10:00 bar is complete and is legitimate input."""
        series = make_series(count=3)
        cutoff = datetime(2026, 1, 15, 10, 5, tzinfo=UTC)
        assert len(series.until(cutoff, inclusive=True)) == 1
        assert len(series.until(cutoff)) == 0

    def test_a_cutoff_before_all_data_yields_nothing(self, make_series: SeriesFactory) -> None:
        early = datetime(2026, 1, 15, 9, 0, tzinfo=UTC)
        assert len(make_series(count=5).until(early)) == 0

    def test_rejects_a_naive_cutoff(self, make_series: SeriesFactory) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            make_series(count=5).until(datetime(2026, 1, 15, 10, 7))


class TestColumnProjections:
    def test_float_projections_are_computed_once(self, make_series: SeriesFactory) -> None:
        """Conversion per call would dominate backtest runtime over thousands of bars."""
        series = make_series(count=5)
        assert series.close_floats is series.close_floats

    def test_float_projection_matches_the_decimal_column(
        self, make_series: SeriesFactory
    ) -> None:
        series = make_series(count=5)
        assert series.close_floats == tuple(float(c) for c in series.closes)

    def test_projections_are_in_bar_order(self, make_series: SeriesFactory) -> None:
        closes = [f"1.100{i:02d}" for i in range(5)]
        series = make_series(count=5, closes=closes)
        assert series.closes == tuple(Decimal(c) for c in closes)

    def test_timestamps_are_ascending(self, make_series: SeriesFactory) -> None:
        stamps = make_series(count=5).timestamps
        assert list(stamps) == sorted(stamps)

    def test_repr_names_the_range(self, make_series: SeriesFactory) -> None:
        assert "EUR_USD M5 5 bars" in repr(make_series(count=5))

    def test_repr_of_an_empty_series(self) -> None:
        assert "empty" in repr(BarSeries("EUR_USD", Timeframe.M5, []))

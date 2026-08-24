"""Tests for the point-in-time guarantee.

These are the most important tests in the domain layer. Lookahead bias produces
results that are wrong and *look right*: no crash, no failing test, just an
equity curve that cannot be reproduced with real money. Nothing else here has
that property, so nothing else is defended this hard.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.domain.bar import Bar, BarSeries, Quote
from apex.domain.instrument import Instrument
from apex.domain.market import MarketView
from apex.domain.types import Timeframe
from apex.errors import InsufficientDataError, LookaheadError

BarFactory = Callable[..., Bar]
SeriesFactory = Callable[..., BarSeries]

# Series built by make_series start at 10:00 and step by the timeframe, so a
# 10-bar M5 series covers 10:00 through 10:45 and the last bar closes at 10:50.
SERIES_START = datetime(2026, 1, 15, 10, 0, tzinfo=UTC)


def _at(hour: int, minute: int) -> datetime:
    return datetime(2026, 1, 15, hour, minute, tzinfo=UTC)


class TestLookaheadRejection:
    def test_refuses_a_bar_that_has_not_closed_yet(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        """The forming bar. A strategy reading it is reading the future.

        Constructed directly rather than via .at() to prove the constructor
        itself is the guard — a caller that assembles a view by hand cannot
        route around it.
        """
        series = make_series(count=3)  # 10:00, 10:05, 10:10; last closes 10:15
        with pytest.raises(LookaheadError, match="has not happened yet"):
            MarketView(eurusd, _at(10, 12), {Timeframe.M5: series})

    def test_the_error_says_every_result_from_this_view_is_invalid(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        with pytest.raises(LookaheadError, match="invalid"):
            MarketView(eurusd, _at(10, 12), {Timeframe.M5: make_series(count=3)})

    def test_refuses_a_quote_stamped_after_the_decision_instant(
        self, eurusd: Instrument
    ) -> None:
        quote = Quote("EUR_USD", _at(10, 30), bid=Decimal("1.10000"), ask=Decimal("1.10020"))
        with pytest.raises(LookaheadError, match="after the decision instant"):
            MarketView(eurusd, _at(10, 15), {}, quote)

    def test_refuses_a_series_for_a_different_instrument(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        """Cross-wiring two instruments' data is silent and catastrophic."""
        other = make_series(symbol="GBP_USD", count=2)
        with pytest.raises(LookaheadError, match="contains a series for GBP_USD"):
            MarketView(eurusd, _at(11, 0), {Timeframe.M5: other})

    def test_refuses_a_quote_for_a_different_instrument(self, eurusd: Instrument) -> None:
        quote = Quote("GBP_USD", _at(10, 0), bid=Decimal("1.30000"), ask=Decimal("1.30020"))
        with pytest.raises(LookaheadError, match="quote for GBP_USD"):
            MarketView(eurusd, _at(10, 15), {}, quote)

    def test_refuses_a_series_filed_under_the_wrong_timeframe_key(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        h1 = make_series(count=2, timeframe=Timeframe.H1)
        with pytest.raises(LookaheadError, match="maps M5 to a H1 series"):
            MarketView(eurusd, _at(15, 0), {Timeframe.M5: h1})


class TestMarketViewAt:
    def test_truncates_a_full_history_to_what_had_closed(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        """The normal constructor: hand it everything, it discards the future."""
        series = make_series(count=10)  # 10:00 .. 10:45
        view = MarketView.at(eurusd, _at(10, 20), {Timeframe.M5: series})
        assert len(view.bars(Timeframe.M5)) == 4  # 10:00, 10:05, 10:10, 10:15
        assert view.last_bar(Timeframe.M5).timestamp == _at(10, 15)

    def test_a_bar_closing_exactly_at_the_decision_instant_is_usable(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        """At 10:05 the 10:00 bar is complete. Excluding it would waste real information."""
        view = MarketView.at(eurusd, _at(10, 5), {Timeframe.M5: make_series(count=10)})
        assert len(view.bars(Timeframe.M5)) == 1
        assert view.last_bar(Timeframe.M5).timestamp == SERIES_START

    def test_one_second_before_the_close_the_bar_is_not_usable(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        view = MarketView.at(
            eurusd,
            _at(10, 4) + timedelta(seconds=59),
            {Timeframe.M5: make_series(count=10)},
        )
        assert len(view.bars(Timeframe.M5)) == 0

    def test_drops_a_slightly_ahead_quote_rather_than_raising(
        self, eurusd: Instrument
    ) -> None:
        """Quote and bar feeds arrive independently; a race is normal, not a bug."""
        quote = Quote("EUR_USD", _at(10, 30), bid=Decimal("1.10000"), ask=Decimal("1.10020"))
        view = MarketView.at(eurusd, _at(10, 15), {}, quote)
        assert view.quote is None

    def test_keeps_a_quote_at_or_before_the_decision_instant(
        self, eurusd: Instrument
    ) -> None:
        quote = Quote("EUR_USD", _at(10, 15), bid=Decimal("1.10000"), ask=Decimal("1.10020"))
        view = MarketView.at(eurusd, _at(10, 15), {}, quote)
        assert view.quote is quote

    def test_truncates_every_timeframe_independently(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        """Multi-timeframe is where lookahead usually enters: the H1 bar is still forming."""
        view = MarketView.at(
            eurusd,
            _at(11, 30),
            {
                Timeframe.M5: make_series(count=30),
                Timeframe.H1: make_series(count=5, timeframe=Timeframe.H1),
            },
        )
        assert view.last_bar(Timeframe.M5).end_time <= _at(11, 30)
        assert view.last_bar(Timeframe.H1).timestamp == _at(10, 0)

    def test_rejects_a_naive_decision_instant(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        from apex.errors import DomainError

        with pytest.raises(DomainError, match="timezone-naive"):
            MarketView.at(
                eurusd,
                datetime(2026, 1, 15, 10, 20),
                {Timeframe.M5: make_series(count=3)},
            )


class TestAccess:
    def test_missing_timeframe_names_what_is_available(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        """A mismatch between what a strategy declares and what was loaded must be loud."""
        view = MarketView.at(eurusd, _at(11, 0), {Timeframe.M5: make_series(count=5)})
        with pytest.raises(InsufficientDataError, match="no H4 data \\(available: M5\\)"):
            view.bars(Timeframe.H4)

    def test_require_refuses_to_run_on_too_little_warmup(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        view = MarketView.at(eurusd, _at(11, 0), {Timeframe.M5: make_series(count=5)})
        with pytest.raises(InsufficientDataError, match="needs 200"):
            view.require(Timeframe.M5, 200)

    def test_timeframes_are_listed_shortest_first(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        view = MarketView.at(
            eurusd,
            _at(20, 0),
            {
                Timeframe.H1: make_series(count=3, timeframe=Timeframe.H1),
                Timeframe.M15: make_series(count=3, timeframe=Timeframe.M15),
                Timeframe.M5: make_series(count=3),
            },
        )
        assert view.timeframes == (Timeframe.M5, Timeframe.M15, Timeframe.H1)

    def test_has_reports_false_for_an_empty_series(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        view = MarketView.at(eurusd, _at(9, 0), {Timeframe.M5: make_series(count=5)})
        assert not view.has(Timeframe.M5)

    def test_last_close_reads_the_newest_closed_bar(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        closes = [f"1.100{i:02d}" for i in range(5)]
        view = MarketView.at(
            eurusd, _at(10, 25), {Timeframe.M5: make_series(count=5, closes=closes)}
        )
        assert view.last_close(Timeframe.M5) == Decimal("1.10004")


class TestReferencePrice:
    def test_prefers_the_live_quote_mid(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        quote = Quote("EUR_USD", _at(10, 20), bid=Decimal("1.20000"), ask=Decimal("1.20020"))
        view = MarketView.at(
            eurusd, _at(10, 25), {Timeframe.M5: make_series(count=5)}, quote
        )
        assert view.reference_price == Decimal("1.20010")

    def test_falls_back_to_the_shortest_timeframe_close(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        view = MarketView.at(
            eurusd,
            _at(20, 0),
            {
                Timeframe.H1: make_series(count=3, timeframe=Timeframe.H1),
                Timeframe.M5: make_series(count=3, closes=["1.1", "1.2", "1.30000"]),
            },
        )
        assert view.reference_price == Decimal("1.30000")

    def test_raises_when_there_is_no_price_at_all(self, eurusd: Instrument) -> None:
        with pytest.raises(InsufficientDataError, match="no price data"):
            _ = MarketView(eurusd, _at(10, 0), {}).reference_price


class TestStaleness:
    def test_age_is_zero_when_the_bar_closed_exactly_now(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        view = MarketView.at(eurusd, _at(10, 5), {Timeframe.M5: make_series(count=5)})
        assert view.age(Timeframe.M5) == timedelta(0)

    def test_a_fresh_feed_is_not_stale(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        view = MarketView.at(eurusd, _at(10, 25), {Timeframe.M5: make_series(count=5)})
        assert not view.is_stale(Timeframe.M5)

    def test_two_consecutive_missed_bars_is_a_feed_problem(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        """One absent bar can be a thin instrument; two in a row is the feed."""
        view = MarketView.at(eurusd, _at(10, 40), {Timeframe.M5: make_series(count=5)})
        assert view.is_stale(Timeframe.M5)

    def test_staleness_tolerance_is_adjustable(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        view = MarketView.at(eurusd, _at(10, 40), {Timeframe.M5: make_series(count=5)})
        assert not view.is_stale(Timeframe.M5, max_intervals=10)


class TestImmutability:
    def test_the_series_mapping_cannot_be_mutated_after_construction(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        """A view handed to a strategy must not be a channel back into engine state."""
        view = MarketView.at(eurusd, _at(11, 0), {Timeframe.M5: make_series(count=5)})
        with pytest.raises(TypeError):
            view._series[Timeframe.H1] = make_series(count=1)  # type: ignore[index]

    def test_mutating_the_caller_s_dict_afterwards_does_not_affect_the_view(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        source = {Timeframe.M5: make_series(count=5)}
        view = MarketView.at(eurusd, _at(11, 0), source)
        source[Timeframe.H1] = make_series(count=3, timeframe=Timeframe.H1)
        assert view.timeframes == (Timeframe.M5,)

    def test_repr_names_the_instant_and_bar_counts(
        self, eurusd: Instrument, make_series: SeriesFactory
    ) -> None:
        view = MarketView.at(eurusd, _at(10, 25), {Timeframe.M5: make_series(count=10)})
        assert "EUR_USD" in repr(view)
        assert "M5:5" in repr(view)

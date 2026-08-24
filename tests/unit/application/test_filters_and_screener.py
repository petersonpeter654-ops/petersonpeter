"""Tests for event blackouts and the equity screener.

Both are filters that say *no*, and both have the same failure mode: a filter
that never fires is indistinguishable from no filter at all, right up until the
day it was supposed to.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.adapters.events import NoEvents, StaticEventSource
from apex.application.filters import EventFilter
from apex.application.screener import ScreeningCriteria, UniverseScreener
from apex.domain.bar import Bar, BarSeries
from apex.domain.events import EconomicEvent, EventImpact, EventWindow, affects
from apex.domain.instrument import Instrument, default_registry, equity
from apex.domain.types import Timeframe
from apex.errors import DomainError
from apex.ports.events import EventSourcePort

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
USDJPY = REGISTRY.get("USD_JPY")
EURGBP = REGISTRY.get("EUR_GBP")
BTC = REGISTRY.get("BTC_USD")

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


def payrolls(at: datetime = NOW, impact: EventImpact = EventImpact.HIGH) -> EconomicEvent:
    return EconomicEvent("Non-Farm Payrolls", at, impact=impact, currency="USD")


class TestEventRelevance:
    def test_a_currency_event_affects_both_sides_of_a_pair(self) -> None:
        """A US rate decision moves EUR_USD as surely as USD_JPY. A filter
        checking only the base currency lets half of them through."""
        assert affects(payrolls(), EURUSD)   # USD is the quote
        assert affects(payrolls(), USDJPY)   # USD is the base
        assert not affects(payrolls(), EURGBP)  # no USD leg at all

    def test_an_event_naming_no_scope_affects_everything(self) -> None:
        broad = EconomicEvent("Emergency central bank statement", NOW)
        assert affects(broad, EURUSD)
        assert affects(broad, BTC)

    def test_a_symbol_event_affects_only_that_symbol(self) -> None:
        earnings = EconomicEvent("AAPL earnings", NOW, symbols=("AAPL",))
        assert affects(earnings, equity("AAPL"))
        assert not affects(earnings, equity("MSFT"))

    def test_an_event_needs_a_name(self) -> None:
        with pytest.raises(DomainError, match="needs a name"):
            EconomicEvent("  ", NOW)

    def test_a_naive_event_time_is_refused(self) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            EconomicEvent("CPI", datetime(2026, 1, 15, 12, 0))


class TestEventWindow:
    def test_the_blackout_starts_before_the_release(self) -> None:
        """Liquidity thins ahead of a release as market makers step back, so the
        damage starts before the number does."""
        window = EventWindow(before=timedelta(minutes=30), after=timedelta(minutes=60))
        assert window.contains(NOW - timedelta(minutes=20), payrolls())
        assert not window.contains(NOW - timedelta(minutes=40), payrolls())

    def test_the_blackout_runs_longer_afterwards_than_before(self) -> None:
        """The first move is frequently reversed and the spread takes minutes to
        come back rather than seconds."""
        window = EventWindow()
        assert window.after > window.before

    def test_a_negative_window_is_refused(self) -> None:
        with pytest.raises(DomainError, match="cannot extend backwards"):
            EventWindow(before=timedelta(minutes=-5))


class TestEventFilter:
    def setup_method(self) -> None:
        self.source = StaticEventSource([payrolls()])
        self.filter = EventFilter(self.source)

    def test_it_blocks_inside_the_window(self) -> None:
        verdict = self.filter.check(EURUSD, NOW - timedelta(minutes=10))
        assert not verdict
        assert "stops do not fill where they are placed" in verdict.reason

    def test_it_allows_well_outside_the_window(self) -> None:
        assert self.filter.check(EURUSD, NOW - timedelta(hours=5))
        assert self.filter.check(EURUSD, NOW + timedelta(hours=5))

    def test_it_reports_when_trading_resumes(self) -> None:
        """So the dashboard says 'blocked for 40 more minutes' rather than
        'blocked', which is the difference between waiting and investigating."""
        verdict = self.filter.check(EURUSD, NOW)
        assert verdict.clear_at == NOW + timedelta(minutes=60)
        assert self.filter.next_clear_time(EURUSD, NOW) == NOW + timedelta(minutes=60)
        assert self.filter.next_clear_time(EURUSD, NOW + timedelta(hours=5)) is None

    def test_an_unrelated_instrument_is_not_blocked(self) -> None:
        assert self.filter.check(EURGBP, NOW)

    def test_low_impact_events_do_not_block_by_default(self) -> None:
        """Blocking on medium sounds prudent and stops trading for most of a
        week — a calendar has dozens of medium rows a day."""
        quiet = EventFilter(StaticEventSource([payrolls(impact=EventImpact.MEDIUM)]))
        assert quiet.check(EURUSD, NOW)

    def test_the_impact_threshold_is_configurable(self) -> None:
        strict = EventFilter(
            StaticEventSource([payrolls(impact=EventImpact.MEDIUM)]),
            minimum_impact=EventImpact.MEDIUM,
        )
        assert not strict.check(EURUSD, NOW)

    def test_a_market_with_no_calendar_is_never_blocked(self) -> None:
        assert EventFilter(NoEvents()).check(BTC, NOW)

    def test_the_source_satisfies_its_port(self) -> None:
        assert isinstance(StaticEventSource(), EventSourcePort)
        assert isinstance(NoEvents(), EventSourcePort)

    def test_it_queries_only_a_bounded_span(self) -> None:
        """A vendor-backed source is charged per request, so the filter must not
        pull the whole calendar every cycle."""

        class Recording:
            name = "recording"

            def __init__(self) -> None:
                self.spans: list[tuple[datetime, datetime]] = []

            def events_between(self, start: datetime, end: datetime) -> list[EconomicEvent]:
                self.spans.append((start, end))
                return []

        recorder = Recording()
        EventFilter(recorder).check(EURUSD, NOW)
        start, end = recorder.spans[0]
        assert end - start < timedelta(hours=3)

    def test_events_between_is_half_open(self) -> None:
        """So consecutive windows tile without double-counting a boundary release."""
        source = StaticEventSource([payrolls()])
        assert len(source.events_between(NOW, NOW + timedelta(hours=1))) == 1
        assert len(source.events_between(NOW - timedelta(hours=1), NOW)) == 0


def daily(
    closes: Sequence[str], *, volume: str = "1000000", symbol: str = "AAPL"
) -> BarSeries:
    start = datetime(2026, 1, 2, 0, 0, tzinfo=UTC)
    bars = [
        Bar(
            timestamp=start + Timeframe.D1.duration * i,
            timeframe=Timeframe.D1,
            open=Decimal(close),
            high=Decimal(close) * Decimal("1.02"),
            low=Decimal(close) * Decimal("0.98"),
            close=Decimal(close),
            volume=Decimal(volume),
        )
        for i, close in enumerate(closes)
    ]
    return BarSeries(symbol, Timeframe.D1, bars)


def steady(price: str, count: int = 30) -> list[str]:
    return [price] * count


class TestScreeningCriteria:
    def test_an_inverted_price_band_is_refused(self) -> None:
        with pytest.raises(DomainError, match="price band must be increasing"):
            ScreeningCriteria(min_price=Decimal(100), max_price=Decimal(10))

    def test_an_inverted_volatility_band_is_refused(self) -> None:
        with pytest.raises(DomainError, match="volatility band must be increasing"):
            ScreeningCriteria(min_atr_percent=0.5, max_atr_percent=0.1)


class TestScreener:
    def setup_method(self) -> None:
        self.screener = UniverseScreener(
            ScreeningCriteria(min_dollar_volume=Decimal(10_000_000))
        )

    def test_a_liquid_mid_priced_stock_passes(self) -> None:
        result = self.screener.assess(equity("AAPL"), daily(steady("200")))
        assert result.accepted, result.reason

    def test_a_penny_stock_is_rejected_on_price(self) -> None:
        """A one-cent spread on a $2 stock is 50 basis points before anything
        else goes wrong."""
        result = self.screener.assess(equity("PENNY"), daily(steady("2")))
        assert result.reason == "price_too_low"

    def test_a_very_expensive_stock_is_rejected(self) -> None:
        """Position size quantises in share-price steps, so a 1% risk budget on
        a small account cannot buy a sensible number."""
        result = self.screener.assess(equity("BRK"), daily(steady("5000")))
        assert result.reason == "price_too_high"

    def test_an_illiquid_stock_is_rejected_on_turnover(self) -> None:
        """Not a trade — a position that cannot be exited."""
        result = self.screener.assess(
            equity("THIN"), daily(steady("200"), volume="1000")
        )
        assert result.reason == "turnover_too_low"

    def test_turnover_is_computed_per_bar_not_after_averaging(self) -> None:
        """A stock that has halved has half the turnover it appears to have if
        volume and price are averaged separately — and the halved ones are
        exactly what needs screening out."""
        collapsing = [str(Decimal(400) - Decimal(10) * i) for i in range(30)]
        result = self.screener.assess(equity("FALL"), daily(collapsing, volume="60000"))
        assert result.dollar_volume is not None
        naive = Decimal(60000) * Decimal(collapsing[-1])
        assert result.dollar_volume > naive

    def test_a_feed_reporting_no_volume_is_distinguished_from_low_turnover(self) -> None:
        """One is missing data and the other is a fact about the stock."""
        result = self.screener.assess(equity("NOVOL"), daily(steady("200"), volume="0"))
        assert result.reason == "no_volume_reported"

    def test_a_stock_that_barely_moves_is_rejected(self) -> None:
        """A reward target is unreachable before the stop is hit by noise."""
        screener = UniverseScreener(
            ScreeningCriteria(min_dollar_volume=Decimal(1), min_atr_percent=0.05)
        )
        result = screener.assess(equity("QUIET"), daily(steady("200")))
        assert result.reason == "too_quiet"

    def test_a_wildly_volatile_stock_is_rejected(self) -> None:
        """A biotech that gaps 40% on a trial result cannot be risk-managed with
        a stop."""
        screener = UniverseScreener(
            ScreeningCriteria(
                min_dollar_volume=Decimal(1),
                min_atr_percent=0.001,
                max_atr_percent=0.02,
            )
        )
        result = screener.assess(equity("WILD"), daily(steady("200")))
        assert result.reason == "too_volatile"

    def test_too_little_history_is_rejected_rather_than_guessed(self) -> None:
        result = self.screener.assess(equity("NEW"), daily(steady("200", count=3)))
        assert result.reason == "insufficient_history"

    def test_the_most_fundamental_rejection_is_the_one_reported(self) -> None:
        """A ticker that is both too cheap and too illiquid reports price, which
        is the thing to look at."""
        result = self.screener.assess(equity("BAD"), daily(steady("1"), volume="10"))
        assert result.reason == "price_too_low"

    def test_a_screen_reports_why_each_ticker_failed(self) -> None:
        """'The screener returned 40 names' says nothing; the rejection counts
        say whether the criteria are calibrated."""
        candidates: dict[Instrument, BarSeries] = {
            equity("GOOD"): daily(steady("200"), symbol="GOOD"),
            equity("CHEAP"): daily(steady("2"), symbol="CHEAP"),
            equity("THIN"): daily(steady("200"), volume="100", symbol="THIN"),
        }
        universe = self.screener.screen(candidates)
        assert universe.symbols == ("GOOD",)
        assert universe.rejection_counts() == {"price_too_low": 1, "turnover_too_low": 1}
        assert "1 accepted, 2 rejected" in universe.summary()

    def test_the_accepted_universe_is_ordered(self) -> None:
        """So a screen produces the same universe every run, which a backtest
        depends on."""
        candidates: dict[Instrument, BarSeries] = {
            equity("ZZZ"): daily(steady("200"), symbol="ZZZ"),
            equity("AAA"): daily(steady("200"), symbol="AAA"),
        }
        assert UniverseScreener(
            ScreeningCriteria(min_dollar_volume=Decimal(1))
        ).screen(candidates).symbols == ("AAA", "ZZZ")

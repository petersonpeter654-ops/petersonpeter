"""Tests for the market data adapters.

Pagination is the subject. A backfill that loses bars does not fail — it
succeeds with a hole in it, and the hole surfaces months later as an indicator
that disagrees with a chart. Every test here is about a way that happens.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from apex.adapters.data.oanda import (
    MAX_CANDLES_PER_REQUEST,
    OandaData,
    default_backfill_start,
)
from apex.domain.instrument import default_registry
from apex.domain.types import Timeframe
from apex.errors import BrokerAuthError, BrokerConnectionError, DomainError
from apex.ports.market_data import MarketDataPort

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
START = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)


def candle(at: datetime, *, complete: bool = True, price: str = "1.10000") -> dict[str, Any]:
    return {
        "time": at.isoformat().replace("+00:00", ".000000000Z"),
        "complete": complete,
        "volume": 100,
        "mid": {
            "o": price,
            "h": str(Decimal(price) + Decimal("0.00100")),
            "l": str(Decimal(price) - Decimal("0.00100")),
            "c": price,
        },
    }


class PagingClient:
    """Serves candles from a fixed timeline, honouring ``from`` and ``count``.

    Behaves the way OANDA does: a request returns at most ``count`` candles
    starting at or after ``from``, and the caller has to work out where to go
    next. That is the part worth testing.
    """

    def __init__(self, timeline: list[datetime], *, page_size: int = 3) -> None:
        self.timeline = timeline
        self.page_size = page_size
        self.calls: list[dict[str, Any]] = []

    def request(self, endpoint: Any) -> dict[str, Any]:
        params = endpoint.params
        self.calls.append(dict(params))
        start = params.get("from")
        moments = self.timeline
        if start:
            cutoff = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
            moments = [m for m in moments if m >= cutoff]
        limit = min(int(params.get("count", self.page_size)), self.page_size)
        return {"candles": [candle(m) for m in moments[:limit]]}


def hourly(count: int, *, start: datetime = START) -> list[datetime]:
    return [start + timedelta(hours=i) for i in range(count)]


def feed(client: Any) -> OandaData:
    return OandaData(access_token="never-logged", client=client)


class TestConformance:
    def test_it_satisfies_the_market_data_port(self) -> None:
        assert isinstance(feed(PagingClient([])), MarketDataPort)

    def test_the_request_cap_matches_the_vendors(self) -> None:
        """Asking for more silently returns this many, so a loop that assumes
        otherwise stops early and calls it the end of history."""
        assert MAX_CANDLES_PER_REQUEST == 5000


class TestPagination:
    async def test_it_walks_past_the_page_limit(self) -> None:
        """The whole point. A single request cannot return a year of H1 candles."""
        client = PagingClient(hourly(10), page_size=3)
        series = await feed(client).history(
            EURUSD, Timeframe.H1, START, START + timedelta(hours=10)
        )
        assert len(series) == 10
        assert len(client.calls) > 1

    async def test_no_bar_is_fetched_twice(self) -> None:
        """Advancing the cursor to the last candle's *open* would re-request it
        on every page — a loop that never ends and never progresses."""
        client = PagingClient(hourly(12), page_size=4)
        series = await feed(client).history(
            EURUSD, Timeframe.H1, START, START + timedelta(hours=12)
        )
        timestamps = [bar.timestamp for bar in series]
        assert len(timestamps) == len(set(timestamps))

    async def test_no_bar_is_skipped_at_a_page_boundary(self) -> None:
        """The other failure: advancing past the last candle by a guessed step
        drops whichever bar a weekend displaced."""
        expected = hourly(9)
        client = PagingClient(expected, page_size=4)
        series = await feed(client).history(
            EURUSD, Timeframe.H1, START, START + timedelta(hours=9)
        )
        assert [bar.timestamp for bar in series] == expected

    async def test_a_gap_in_the_timeline_is_crossed_not_treated_as_the_end(self) -> None:
        """Spot forex prints nothing over a weekend. A loop that stops at the
        first empty stretch backfills one week and reports success."""
        timeline = hourly(4) + [START + timedelta(days=3, hours=i) for i in range(4)]
        client = PagingClient(timeline, page_size=4)
        series = await feed(client).history(
            EURUSD, Timeframe.H1, START, START + timedelta(days=5)
        )
        assert len(series) == 8

    async def test_it_stops_at_the_requested_end(self) -> None:
        client = PagingClient(hourly(20), page_size=5)
        series = await feed(client).history(
            EURUSD, Timeframe.H1, START, START + timedelta(hours=6)
        )
        assert len(series) == 6
        assert series.last.timestamp == START + timedelta(hours=5)

    async def test_an_empty_range_makes_no_requests(self) -> None:
        client = PagingClient(hourly(10))
        series = await feed(client).history(EURUSD, Timeframe.H1, START, START)
        assert len(series) == 0
        assert client.calls == []

    async def test_a_stalled_cursor_bails_out_rather_than_looping(self) -> None:
        """A silent infinite fetch against a rate-limited API is worse than an
        incomplete backfill that says where it stopped."""

        class Stuck:
            calls = 0

            def request(self, endpoint: Any) -> dict[str, Any]:
                del endpoint
                Stuck.calls += 1
                return {"candles": [candle(START)]}

        series = await feed(Stuck()).history(
            EURUSD, Timeframe.H1, START, START + timedelta(days=30)
        )
        assert len(series) == 1
        assert Stuck.calls < 5

    async def test_pages_are_yielded_as_they_arrive(self) -> None:
        """So a multi-year backfill writes to the database incrementally rather
        than holding a decade of candles to write once at the end."""
        client = PagingClient(hourly(9), page_size=3)
        pages = [
            page
            async for page in feed(client).pages(
                EURUSD, Timeframe.H1, START, START + timedelta(hours=9)
            )
        ]
        assert len(pages) == 3
        assert all(len(page) == 3 for page in pages)


class TestCompletenessAndAlignment:
    async def test_the_forming_candle_is_never_returned(self) -> None:
        """Stored once, it looks finished forever, and every indicator reads a
        bar whose high never happened."""

        class WithForming:
            def request(self, endpoint: Any) -> dict[str, Any]:
                del endpoint
                return {
                    "candles": [
                        candle(START),
                        candle(START + timedelta(hours=1), complete=False),
                    ]
                }

        series = await feed(WithForming()).recent(EURUSD, Timeframe.H1, 10)
        assert len(series) == 1
        assert series.last.timestamp == START

    async def test_candles_are_requested_on_the_utc_grid(self) -> None:
        """Without this, H4 arrives on a 17:00 New York grid and Bar rejects it."""
        client = PagingClient([START, START + timedelta(hours=4)])
        await feed(client).recent(EURUSD, Timeframe.H4, 2)
        assert client.calls[0]["alignmentTimezone"] == "UTC"
        assert client.calls[0]["dailyAlignment"] == 0

    async def test_a_misaligned_candle_is_rejected_by_the_domain(self) -> None:
        """The safety net. A backfill that stored off-grid bars would poison the
        database permanently."""

        class Misaligned:
            def request(self, endpoint: Any) -> dict[str, Any]:
                del endpoint
                return {"candles": [candle(datetime(2026, 1, 5, 10, 17, tzinfo=UTC))]}

        with pytest.raises(DomainError, match="interval opens at"):
            await feed(Misaligned()).recent(EURUSD, Timeframe.H1, 5)

    async def test_mid_prices_are_used_by_default(self) -> None:
        """The fill model applies the spread itself. Storing bid candles and then
        subtracting half a spread again charges it twice."""
        client = PagingClient(hourly(1))
        await feed(client).recent(EURUSD, Timeframe.H1, 1)
        assert client.calls[0]["price"] == "M"

    async def test_prices_survive_as_exact_decimals(self) -> None:
        class Precise:
            def request(self, endpoint: Any) -> dict[str, Any]:
                del endpoint
                return {"candles": [candle(START, price="1.10005")]}

        series = await feed(Precise()).recent(EURUSD, Timeframe.H1, 1)
        assert series.last.close == Decimal("1.10005")


class TestErrorTranslation:
    def _error(self, status: int) -> Exception:
        failure = Exception("boom")
        failure.code = status  # type: ignore[attr-defined]
        return failure

    async def test_a_bad_token_becomes_an_auth_error(self) -> None:
        class Refusing:
            def request(self, endpoint: Any) -> dict[str, Any]:
                del endpoint
                failure = Exception("token=secret-value rejected")
                failure.code = 401  # type: ignore[attr-defined]
                raise failure

        with pytest.raises(BrokerAuthError) as raised:
            await feed(Refusing()).recent(EURUSD, Timeframe.H1, 1)
        assert "secret-value" not in str(raised.value)

    async def test_a_rate_limit_is_retried_then_surfaces_as_transient(self) -> None:
        class Limited:
            calls = 0

            def request(self, endpoint: Any) -> dict[str, Any]:
                del endpoint
                Limited.calls += 1
                failure = Exception("too many requests")
                failure.code = 429  # type: ignore[attr-defined]
                raise failure

        with pytest.raises(BrokerConnectionError):
            await feed(Limited()).recent(EURUSD, Timeframe.H1, 1)
        assert Limited.calls > 1


class TestBackfillDefaults:
    def test_the_default_span_scales_with_the_timeframe(self) -> None:
        """Two years of M1 is 750,000 candles and 150 requests; two years of D1
        is 500 candles and one. A single default makes the first run look broken."""
        now = datetime(2026, 1, 1, tzinfo=UTC)
        minute = default_backfill_start(Timeframe.M1, now=now)
        daily = default_backfill_start(Timeframe.D1, now=now)
        assert minute > daily
        assert (now - minute) <= timedelta(days=60)
        assert (now - daily) >= timedelta(days=365 * 5)

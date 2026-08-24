"""Tests for the stored market data feed.

Needs a real database, so it lives with the integration suite. The subject is
the same guard the replay feed carries: a stored feed that returned everything
it held would be the easiest possible way to reintroduce lookahead.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from typing import Any

import pytest

from apex.adapters.data.stored import StoredData
from apex.domain.bar import Bar
from apex.domain.instrument import default_registry
from apex.domain.types import Timeframe
from apex.errors import DataUnavailableError
from apex.infra.clock import SimulatedClock
from apex.ports.market_data import MarketDataPort
from apex.storage.repositories import BarRepository

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
START = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)


def hourly(count: int) -> list[datetime]:
    return [START + timedelta(hours=i) for i in range(count)]


class TestStoredData:
    async def test_it_serves_only_bars_that_have_closed(self, database: Any) -> None:
        """The guard that stops a stored feed reintroducing lookahead after all
        the work spent preventing it."""

        bars = [
            Bar(
                timestamp=moment,
                timeframe=Timeframe.H1,
                open=Decimal("1.10000"),
                high=Decimal("1.10100"),
                low=Decimal("1.09900"),
                close=Decimal("1.10000"),
                volume=Decimal(10),
            )
            for moment in hourly(20)
        ]
        await database.run(partial(BarRepository().upsert, "EUR_USD", bars, source="test"))

        clock = SimulatedClock(START + timedelta(hours=5))
        stored = StoredData(database, clock)
        assert len(await stored.recent(EURUSD, Timeframe.H1, 100)) == 5

        clock.advance_by(timedelta(hours=10))
        assert len(await stored.recent(EURUSD, Timeframe.H1, 100)) == 15

    async def test_it_says_what_to_run_when_nothing_is_stored(self, database: Any) -> None:

        stored = StoredData(database, SimulatedClock(START))
        with pytest.raises(DataUnavailableError, match="apex fetch"):
            await stored.recent(EURUSD, Timeframe.H1, 10)

    async def test_it_satisfies_the_market_data_port(self, database: Any) -> None:

        assert isinstance(StoredData(database, SimulatedClock(START)), MarketDataPort)

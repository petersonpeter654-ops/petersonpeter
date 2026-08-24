"""Tests for the port contracts.

Two things are checked here.

*The protocols are satisfiable.* Minimal fakes implement each one and are
verified with ``isinstance``. If a method is added to a port without updating
the adapters, this is where it surfaces — at construction, in a fast unit test,
rather than at the first live call.

*The value objects the ports carry validate themselves.* :class:`Session` and
:class:`Notification` travel across the boundary, so their invariants belong
with the contract rather than with any one implementation.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.domain.account import AccountSnapshot
from apex.domain.bar import BarSeries, Quote
from apex.domain.instrument import Instrument
from apex.domain.order import Fill, OrderAck, OrderRequest, OrderState, Position
from apex.domain.types import Timeframe
from apex.errors import DomainError
from apex.ports import (
    BrokerPort,
    CalendarPort,
    Clock,
    MarketDataPort,
    Notification,
    NotifierPort,
    QuantityGrid,
    Session,
    Severity,
)

NOW = datetime(2026, 1, 15, 14, 30, tzinfo=UTC)


class FakeBroker:
    """A structurally complete BrokerPort. Bodies are irrelevant; shape is not."""

    name = "fake"
    is_connected = False

    async def connect(self) -> None: ...
    async def close(self) -> None: ...
    async def account(self) -> AccountSnapshot: ...  # type: ignore[empty-body]
    async def instruments(self) -> list[Instrument]:
        return []

    async def quantity_grid(self, instrument: Instrument) -> QuantityGrid:
        return QuantityGrid(
            minimum=instrument.min_quantity,
            step=instrument.quantity_step,
            maximum=instrument.max_quantity,
        )

    async def positions(self) -> list[Position]:
        return []

    async def submit(self, order: OrderRequest) -> OrderAck: ...  # type: ignore[empty-body]
    async def find_order(self, client_order_id: str) -> OrderState | None:
        return None

    async def cancel(self, broker_order_id: str) -> bool:
        return False

    async def modify_position(
        self,
        position_id: str,
        *,
        stop_loss: Decimal | None = None,
        take_profit: Decimal | None = None,
    ) -> bool:
        return False

    async def close_position(  # type: ignore[empty-body]
        self, position_id: str, *, quantity: Decimal | None = None
    ) -> OrderAck: ...

    async def fills_since(self, moment: datetime) -> list[Fill]:
        return []


class FakeMarketData:
    name = "fake"

    async def recent(
        self, instrument: Instrument, timeframe: Timeframe, count: int
    ) -> BarSeries:
        return BarSeries(instrument.symbol, timeframe, [])

    async def history(
        self,
        instrument: Instrument,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> BarSeries:
        return BarSeries(instrument.symbol, timeframe, [])

    async def quote(self, instrument: Instrument) -> Quote: ...  # type: ignore[empty-body]

    async def latest_bar_time(
        self, instrument: Instrument, timeframe: Timeframe
    ) -> datetime | None:
        return None


class FakeCalendar:
    name = "fake"

    def is_open(self, instrument: Instrument, moment: datetime) -> bool:
        return True

    def current_session(self, instrument: Instrument, moment: datetime) -> Session | None:
        return None

    def next_open(self, instrument: Instrument, after: datetime) -> datetime | None:
        return None

    def next_close(self, instrument: Instrument, after: datetime) -> datetime | None:
        return None

    def seconds_until_close(self, instrument: Instrument, moment: datetime) -> float | None:
        return None


class FakeNotifier:
    name = "fake"

    def __init__(self) -> None:
        self.sent: list[Notification] = []

    async def notify(self, notification: Notification) -> None:
        self.sent.append(notification)

    async def notify_many(self, notifications: list[Notification]) -> None:
        self.sent.extend(notifications)


class TestProtocolConformance:
    def test_a_broker_adapter_satisfies_the_contract(self) -> None:
        assert isinstance(FakeBroker(), BrokerPort)

    def test_a_market_data_adapter_satisfies_the_contract(self) -> None:
        assert isinstance(FakeMarketData(), MarketDataPort)

    def test_a_calendar_satisfies_the_contract(self) -> None:
        assert isinstance(FakeCalendar(), CalendarPort)

    def test_a_notifier_satisfies_the_contract(self) -> None:
        assert isinstance(FakeNotifier(), NotifierPort)

    def test_an_object_missing_a_method_does_not_satisfy_the_contract(self) -> None:
        """The check that catches an adapter drifting behind a changed port."""

        class Incomplete:
            async def connect(self) -> None: ...

        assert not isinstance(Incomplete(), BrokerPort)

    def test_the_clock_protocol_is_satisfied_by_its_implementations(self) -> None:
        from apex.infra.clock import LiveClock, SimulatedClock

        assert isinstance(LiveClock(), Clock)
        assert isinstance(SimulatedClock(NOW), Clock)


class TestSession:
    def test_rejects_a_session_that_closes_before_it_opens(self) -> None:
        with pytest.raises(DomainError, match="at or before it opens"):
            Session(opens_at=NOW, closes_at=NOW - timedelta(hours=1))

    def test_rejects_a_zero_length_session(self) -> None:
        with pytest.raises(DomainError, match="at or before it opens"):
            Session(opens_at=NOW, closes_at=NOW)

    def test_rejects_naive_boundaries(self) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            Session(
                opens_at=datetime(2026, 1, 15, 14, 30),
                closes_at=datetime(2026, 1, 15, 21, 0),
            )

    def test_normalises_venue_local_times_to_utc(self) -> None:
        """The one place wall-clock time is legitimate — but it does not escape as local."""
        from apex.timeutil import tz

        ny = tz("America/New_York")
        session = Session(
            opens_at=datetime(2026, 1, 15, 9, 30, tzinfo=ny),
            closes_at=datetime(2026, 1, 15, 16, 0, tzinfo=ny),
        )
        assert session.opens_at == datetime(2026, 1, 15, 14, 30, tzinfo=UTC)
        assert session.closes_at.tzinfo is UTC

    def test_the_interval_is_half_open(self) -> None:
        """A trade at the closing bell is not inside the session it ends."""
        session = Session(opens_at=NOW, closes_at=NOW + timedelta(hours=6, minutes=30))
        assert session.contains(NOW)
        assert not session.contains(session.closes_at)
        assert not session.contains(NOW - timedelta(seconds=1))

    def test_early_close_is_flagged_separately(self) -> None:
        """Liquidity thins dramatically; a strategy sized for a full session is over-sized."""
        half_day = Session(
            opens_at=NOW, closes_at=NOW + timedelta(hours=3, minutes=30), is_early_close=True
        )
        assert half_day.is_early_close
        assert half_day.duration_seconds == 12_600


class TestNotification:
    def test_requires_a_title(self) -> None:
        with pytest.raises(DomainError, match="needs a title"):
            Notification(Severity.INFO, title="   ")

    def test_only_critical_requires_attention(self) -> None:
        """Marking routine events critical trains the operator to ignore the real ones."""
        assert Notification(Severity.CRITICAL, "Engine halted").requires_attention
        assert not Notification(Severity.WARNING, "Feed stale").requires_attention
        assert not Notification(Severity.INFO, "Trade opened").requires_attention

    def test_normalises_a_supplied_timestamp(self) -> None:
        from apex.timeutil import tz

        notification = Notification(
            Severity.INFO,
            "Trade opened",
            created_at=datetime(2026, 1, 15, 9, 30, tzinfo=tz("America/New_York")),
        )
        assert notification.created_at == NOW

    def test_rejects_a_naive_timestamp(self) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            Notification(Severity.INFO, "x", created_at=datetime(2026, 1, 15, 9, 30))

    def test_carries_structured_context_for_the_dashboard(self) -> None:
        notification = Notification(
            Severity.INFO,
            "Trade opened",
            engine="forex",
            symbol="EUR_USD",
            context={"entry": "1.10000", "quantity": "10000"},
        )
        assert notification.context["entry"] == "1.10000"
        assert notification.engine == "forex"


class TestNotifierBehaviour:
    async def test_delivers_a_batch_in_one_call(self) -> None:
        notifier = FakeNotifier()
        await notifier.notify_many(
            [Notification(Severity.INFO, "a"), Notification(Severity.INFO, "b")]
        )
        assert [n.title for n in notifier.sent] == ["a", "b"]

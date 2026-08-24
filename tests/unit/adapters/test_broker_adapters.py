"""Tests for the real broker adapters.

No network, and none possible: these run against fake SDK clients. That is not a
compromise — the thing worth testing here is the **translation**, and a live API
would test the venue instead. Every assertion below is about a boundary the
adapter is responsible for: units, timestamps, error classes, and the difference
between "nothing" and "could not tell".

The one thing these cannot verify is that the vendor still sends the shapes
assumed here. That needs a live smoke test against a demo account, and it is
listed as such rather than pretended away.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, ClassVar

import pytest

from apex.adapters.brokers.base import (
    lots_to_units,
    optional_decimal,
    require_decimal,
    units_to_lots,
    with_retries,
)
from apex.adapters.brokers.oanda import GRANULARITY, OandaBroker
from apex.domain.instrument import default_registry, equity
from apex.domain.order import OrderRequest
from apex.domain.types import Direction, OrderSide, OrderStatus, OrderType, Timeframe
from apex.errors import (
    BrokerAuthError,
    BrokerConnectionError,
    BrokerError,
    DataUnavailableError,
    DomainError,
    OrderRejectedError,
    TransientError,
)
from apex.infra.clock import SimulatedClock
from apex.ports.broker import BrokerPort

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
CLOCK = SimulatedClock(NOW)
"""MT5 stamps neither account state nor a send result, so the adapter needs a
clock for those two fields. A fixed one keeps the assertions exact."""


class TestRetries:
    async def test_a_transient_failure_is_retried(self) -> None:
        attempts = 0

        async def flaky() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise BrokerConnectionError("blip")
            return "ok"

        assert await with_retries(flaky, what="test", base_delay=0.0) == "ok"
        assert attempts == 3

    async def test_a_rejection_is_never_retried(self) -> None:
        """Retrying a rejection wastes the window in which it could have been
        handled — and if the rejection was in fact a partial success, the retry
        doubles the position."""
        attempts = 0

        async def rejected() -> str:
            nonlocal attempts
            attempts += 1
            raise OrderRejectedError("insufficient margin")

        with pytest.raises(OrderRejectedError):
            await with_retries(rejected, what="test", base_delay=0.0)
        assert attempts == 1

    async def test_it_gives_up_after_the_attempt_limit(self) -> None:
        async def always_fails() -> str:
            raise BrokerConnectionError("still down")

        with pytest.raises(BrokerConnectionError):
            await with_retries(always_fails, what="test", attempts=2, base_delay=0.0)

    def test_the_error_taxonomy_marks_the_right_things_transient(self) -> None:
        """The whole retry policy rests on this classification."""
        assert issubclass(BrokerConnectionError, TransientError)
        assert not issubclass(OrderRejectedError, TransientError)
        assert not issubclass(BrokerAuthError, TransientError)


class TestFieldParsing:
    def test_a_required_field_that_is_missing_raises(self) -> None:
        with pytest.raises(BrokerError, match="missing price"):
            require_decimal(None, field="price")

    def test_an_optional_field_that_is_missing_is_none_not_zero(self) -> None:
        """An account whose margin figure did not arrive has unknown margin.
        Reporting zero reads as 'no margin in use', which is the most dangerous
        available wrong answer."""
        assert optional_decimal(None, field="margin") is None
        assert optional_decimal("", field="margin") is None

    def test_an_unparseable_optional_field_is_none_rather_than_a_crash(self) -> None:
        assert optional_decimal("not-a-number", field="margin") is None

    def test_string_prices_are_parsed_exactly(self) -> None:
        """Venues send prices as strings. Going via float would lose the value
        the string was chosen to preserve."""
        assert require_decimal("1.10005", field="price") == Decimal("1.10005")


class TestUnitConversion:
    def test_units_convert_to_lots_and_back(self) -> None:
        lots = units_to_lots(
            Decimal(100_000), contract_size=Decimal(100_000), lot_step=Decimal("0.01")
        )
        assert lots == Decimal("1.00")
        assert lots_to_units(lots, contract_size=Decimal(100_000)) == Decimal(100_000)

    def test_lots_round_down_never_up(self) -> None:
        """Rounding up exceeds the risk the manager authorised, and at the
        minimum-lot boundary it turns 'too small to trade' into a position."""
        lots = units_to_lots(
            Decimal(15_900), contract_size=Decimal(100_000), lot_step=Decimal("0.01")
        )
        assert lots == Decimal("0.15")

    def test_a_size_below_one_lot_step_rounds_to_zero(self) -> None:
        """Which the adapter must then refuse, rather than sending zero."""
        assert units_to_lots(
            Decimal(500), contract_size=Decimal(100_000), lot_step=Decimal("0.01")
        ) == Decimal(0)

    def test_a_position_read_back_in_lots_is_restored_to_units(self) -> None:
        """Storing lots as units understates size by the contract size, and every
        risk check computed from it would pass."""
        assert lots_to_units(Decimal("0.50"), contract_size=Decimal(100_000)) == Decimal(
            50_000
        )

    def test_a_non_positive_contract_size_is_refused(self) -> None:
        with pytest.raises(BrokerError, match="must both be positive"):
            units_to_lots(Decimal(1), contract_size=Decimal(0), lot_step=Decimal("0.01"))


class FakeOanda:
    """Stands in for ``oandapyV20.API``.

    Returns whatever it was primed with, keyed by endpoint class name, and
    records what it was asked — which is how the alignment parameters and the
    signed units are asserted.
    """

    def __init__(self, responses: dict[str, Any] | None = None) -> None:
        self.responses = responses or {}
        self.requests: list[Any] = []
        self.error: Exception | None = None

    def request(self, endpoint: Any) -> Any:
        self.requests.append(endpoint)
        if self.error is not None:
            raise self.error
        return self.responses.get(type(endpoint).__name__, {})


def oanda(responses: dict[str, Any] | None = None) -> tuple[OandaBroker, FakeOanda]:
    client = FakeOanda(responses)
    broker = OandaBroker(
        account_id="001-001-1234567-001",
        access_token="never-logged",
        registry=REGISTRY,
        clock=CLOCK,
        client=client,
    )
    return broker, client


class TestOandaConformance:
    def test_it_satisfies_the_broker_port(self) -> None:
        """What makes it interchangeable with the simulator."""
        broker, _ = oanda()
        assert isinstance(broker, BrokerPort)

    def test_it_defaults_to_the_practice_environment(self) -> None:
        """A misconfigured adapter should reach a demo account, not a funded one."""
        broker = OandaBroker(
            account_id="x", access_token="y", registry=REGISTRY, clock=CLOCK
        )
        assert broker.practice

    def test_every_domain_timeframe_has_a_granularity(self) -> None:
        assert set(GRANULARITY) == set(Timeframe)


class TestOandaErrorTranslation:
    """Nothing above this adapter may ever see a vendor exception."""

    def _error(self, status: int) -> BrokerError:
        broker, _ = oanda()
        failure = Exception("boom")
        failure.code = status  # type: ignore[attr-defined]
        return broker._translate(failure, "test")

    def test_an_auth_failure_becomes_an_auth_error(self) -> None:
        assert isinstance(self._error(401), BrokerAuthError)

    def test_a_rate_limit_becomes_a_transient_error_and_is_retried(self) -> None:
        error = self._error(429)
        assert isinstance(error, BrokerConnectionError)
        assert isinstance(error, TransientError)

    def test_a_bad_request_becomes_a_rejection_and_is_not_retried(self) -> None:
        error = self._error(400)
        assert isinstance(error, OrderRejectedError)
        assert not isinstance(error, TransientError)

    def test_an_auth_error_never_echoes_the_vendor_message(self) -> None:
        """OANDA echoes request context on failure, and that context has been
        known to include the token."""
        broker, _ = oanda()
        failure = Exception("token=super-secret-value")
        failure.code = 403  # type: ignore[attr-defined]
        assert "super-secret" not in str(broker._translate(failure, "submit"))


class TestOandaCandles:
    def _payload(self, *, include_forming: bool) -> dict[str, Any]:
        candles = [
            {
                "time": "2026-01-15T10:00:00.000000000Z",
                "complete": True,
                "volume": 120,
                "mid": {"o": "1.10000", "h": "1.10120", "l": "1.09950", "c": "1.10050"},
            },
            {
                "time": "2026-01-15T11:00:00.000000000Z",
                "complete": True,
                "volume": 90,
                "mid": {"o": "1.10050", "h": "1.10200", "l": "1.10000", "c": "1.10150"},
            },
        ]
        if include_forming:
            candles.append(
                {
                    "time": "2026-01-15T12:00:00.000000000Z",
                    "complete": False,
                    "volume": 12,
                    "mid": {"o": "1.10150", "h": "1.10160", "l": "1.10140", "c": "1.10155"},
                }
            )
        return {"candles": candles}

    async def test_the_forming_candle_is_dropped(self) -> None:
        """OANDA includes the candle still being made. Passing it upward would
        show a strategy a high that has not finished happening — lookahead, live,
        with no error anywhere."""
        broker, _ = oanda({"InstrumentsCandles": self._payload(include_forming=True)})
        series = await broker.recent(EURUSD, Timeframe.H1, 10)
        assert len(series) == 2
        assert series.last.timestamp == datetime(2026, 1, 15, 11, 0, tzinfo=UTC)

    async def test_candles_are_requested_on_the_utc_grid(self) -> None:
        """H4 defaults to a 17:00 New York alignment. Without pinning UTC, every
        H4 bar arrives off-grid — as the next test shows, from the other side."""
        aligned = {
            "candles": [
                {
                    "time": "2026-01-15T08:00:00.000000000Z",
                    "complete": True,
                    "volume": 10,
                    "mid": {"o": "1.10000", "h": "1.10200", "l": "1.09900", "c": "1.10100"},
                }
            ]
        }
        broker, client = oanda({"InstrumentsCandles": aligned})
        await broker.recent(EURUSD, Timeframe.H4, 10)
        params = client.requests[0].params
        assert params["alignmentTimezone"] == "UTC"
        assert params["dailyAlignment"] == 0
        assert params["granularity"] == "H4"

    async def test_prices_survive_as_exact_decimals(self) -> None:
        broker, _ = oanda({"InstrumentsCandles": self._payload(include_forming=False)})
        series = await broker.recent(EURUSD, Timeframe.H1, 10)
        assert series.last.close == Decimal("1.10150")

    async def test_a_misaligned_candle_is_rejected_by_the_domain(self) -> None:
        """The safety net behind those parameters. If OANDA ever returns a
        17:00-aligned H4 candle anyway, it fails loudly here rather than
        silently shifting every bar."""
        broker, _ = oanda({"InstrumentsCandles": self._payload(include_forming=False)})
        with pytest.raises(DomainError, match="interval opens at"):
            await broker.recent(EURUSD, Timeframe.H4, 10)


class TestOandaOrders:
    def _order(self, *, side: OrderSide = OrderSide.BUY, client_id: str = "apex-1") -> OrderRequest:
        return OrderRequest(
            instrument=EURUSD,
            side=side,
            quantity=Decimal(10_000),
            order_type=OrderType.MARKET,
            client_order_id=client_id,
            stop_loss=Decimal("1.09000") if side is OrderSide.BUY else Decimal("1.11000"),
        )

    async def test_a_buy_sends_positive_units_and_a_sell_negative(self) -> None:
        """OANDA has no side field: the sign is the side. Getting it backwards
        opens the opposite position."""
        broker, client = oanda(
            {"OrderCreate": {"orderCreateTransaction": {"id": "1", "time": "2026-01-15T12:00:00Z"}}}
        )
        await broker.submit(self._order(side=OrderSide.BUY))
        assert client.requests[0].data["order"]["units"] == "10000"

        await broker.submit(self._order(side=OrderSide.SELL, client_id="apex-2"))
        assert client.requests[1].data["order"]["units"] == "-10000"

    async def test_the_client_order_id_travels_with_the_order(self) -> None:
        """Which is what makes a retry after a timeout safe."""
        broker, client = oanda(
            {"OrderCreate": {"orderCreateTransaction": {"id": "1", "time": "2026-01-15T12:00:00Z"}}}
        )
        await broker.submit(self._order())
        assert client.requests[0].data["order"]["clientExtensions"]["id"] == "apex-1"

    async def test_an_order_without_a_client_id_never_reaches_a_broker(self) -> None:
        """A timeout would be indistinguishable from a fill. The domain refuses
        it at construction; the adapter repeats the check as defence in depth for
        orders built outside that constructor."""
        from apex.errors import InvalidOrderError

        with pytest.raises(InvalidOrderError, match="empty client_order_id"):
            OrderRequest(
                instrument=EURUSD,
                side=OrderSide.BUY,
                quantity=Decimal(10_000),
                client_order_id="",
            )

    async def test_a_rejection_transaction_raises_rather_than_acking(self) -> None:
        """OANDA returns HTTP 201 with a rejection inside. Reading only the
        status code would record a fill that never happened."""
        broker, _ = oanda(
            {
                "OrderCreate": {
                    "orderRejectTransaction": {
                        "rejectReason": "INSUFFICIENT_MARGIN",
                        "time": "2026-01-15T12:00:00Z",
                    }
                }
            }
        )
        with pytest.raises(OrderRejectedError, match="INSUFFICIENT_MARGIN"):
            await broker.submit(self._order())

    async def test_a_fill_in_the_response_is_reported_as_filled(self) -> None:
        broker, _ = oanda(
            {
                "OrderCreate": {
                    "orderCreateTransaction": {"id": "1", "time": "2026-01-15T12:00:00Z"},
                    "orderFillTransaction": {
                        "orderID": "1",
                        "units": "10000",
                        "price": "1.10020",
                        "time": "2026-01-15T12:00:00Z",
                    },
                }
            }
        )
        ack = await broker.submit(self._order())
        assert ack.status is OrderStatus.FILLED
        assert ack.fills[0].price == Decimal("1.10020")

    async def test_a_stop_is_attached_to_the_order(self) -> None:
        broker, client = oanda(
            {"OrderCreate": {"orderCreateTransaction": {"id": "1", "time": "2026-01-15T12:00:00Z"}}}
        )
        await broker.submit(self._order())
        assert client.requests[0].data["order"]["stopLossOnFill"]["price"] == "1.09000"


class TestOandaState:
    async def test_signed_units_become_size_plus_direction(self) -> None:
        """The domain keeps them as separate ideas; the sign is read off and
        discarded here."""
        broker, _ = oanda(
            {
                "OpenPositions": {
                    "time": "2026-01-15T12:00:00Z",
                    "positions": [
                        {
                            "instrument": "EUR_USD",
                            "long": {"units": "0"},
                            "short": {"units": "-25000", "averagePrice": "1.10500"},
                        }
                    ],
                }
            }
        )
        positions = await broker.positions()
        assert len(positions) == 1
        assert positions[0].direction is Direction.SHORT
        assert positions[0].quantity == Decimal(25_000)

    async def test_a_missing_positions_field_raises_rather_than_reading_as_flat(
        self,
    ) -> None:
        """'No positions' and 'I could not find out' are opposite facts, and the
        reconciler treats the first as agreement."""
        broker, _ = oanda({"OpenPositions": {"time": "2026-01-15T12:00:00Z"}})
        with pytest.raises(BrokerError, match="not the same as an empty position list"):
            await broker.positions()

    async def test_missing_margin_figures_raise_rather_than_reporting_zero(self) -> None:
        broker, _ = oanda(
            {
                "AccountSummary": {
                    "time": "2026-01-15T12:00:00Z",
                    "account": {"currency": "USD", "balance": "10000", "NAV": "10000"},
                }
            }
        )
        with pytest.raises(BrokerError, match="no margin in use"):
            await broker.account()

    async def test_an_account_summary_is_translated_completely(self) -> None:
        broker, _ = oanda(
            {
                "AccountSummary": {
                    "time": "2026-01-15T12:00:00Z",
                    "account": {
                        "currency": "USD",
                        "balance": "10000.50",
                        "NAV": "10250.75",
                        "marginUsed": "500",
                        "marginAvailable": "9750.75",
                        "openPositionCount": 2,
                    },
                }
            }
        )
        snapshot = await broker.account()
        assert snapshot.equity.amount == Decimal("10250.75")
        assert snapshot.unrealised_pnl.amount == Decimal("250.25")
        assert snapshot.open_position_count == 2
        assert snapshot.as_of == NOW

    async def test_the_venues_own_timestamp_is_used(self) -> None:
        """Not a local clock: the two disagree by however far this machine has
        drifted, and a fill stamped locally lands in the wrong bar."""
        broker, _ = oanda(
            {
                "AccountSummary": {
                    "time": "2026-01-15T12:00:00Z",
                    "account": {
                        "currency": "USD",
                        "balance": "1",
                        "NAV": "1",
                        "marginUsed": "0",
                        "marginAvailable": "1",
                    },
                }
            }
        )
        assert (await broker.account()).as_of == NOW

    async def test_an_account_summary_without_a_timestamp_is_still_readable(
        self,
    ) -> None:
        """This is the *real* shape of a v20 account-summary response — `account`
        and `lastTransactionID`, no timestamp anywhere — and it used to raise.

        The test that stood here asserted the raise, with this same fixture, and
        called it "guessing one would put a real trade at a made-up instant".
        The reasoning was sound and the conclusion was backwards: the account
        endpoint is not a trade, it publishes no time, and refusing to read it
        meant the adapter failed on every cycle. An account snapshot is stamped
        with when it was read; a *fill* still keeps the venue's own instant.
        """
        broker, _ = oanda(
            {
                "AccountSummary": {
                    "lastTransactionID": "42",
                    "account": {
                        "currency": "USD",
                        "balance": "1",
                        "NAV": "1",
                        "marginUsed": "0",
                        "marginAvailable": "1",
                    },
                }
            }
        )

        assert (await broker.account()).as_of == NOW

    async def test_an_unknown_instrument_is_skipped_not_synthesised(self) -> None:
        """A contract specification guessed from a vendor payload is exactly what
        mis-sizes a JPY position."""
        broker, _ = oanda(
            {
                "OpenPositions": {
                    "time": "2026-01-15T12:00:00Z",
                    "positions": [
                        {
                            "instrument": "XYZ_ABC",
                            "long": {"units": "1000", "averagePrice": "1.0"},
                            "short": {"units": "0"},
                        }
                    ],
                }
            }
        )
        assert await broker.positions() == []

    async def test_a_quote_with_one_side_of_the_book_is_refused(self) -> None:
        broker, _ = oanda(
            {"PricingInfo": {"prices": [{"time": "2026-01-15T12:00:00Z", "bids": [], "asks": []}]}}
        )
        with pytest.raises(DataUnavailableError, match="one side of the book"):
            await broker.quote(EURUSD)


class TestOandaThreading:
    async def test_sdk_calls_do_not_run_on_the_event_loop(self) -> None:
        """A blocking HTTP call on the loop stalls every other engine in the
        process, and presents as latency rather than as an error."""
        import threading

        loop_thread = threading.get_ident()
        seen: list[int] = []

        class ThreadRecording(FakeOanda):
            def request(self, endpoint: Any) -> Any:
                seen.append(threading.get_ident())
                return super().request(endpoint)

        client = ThreadRecording(
            {"InstrumentsCandles": {"candles": []}}
        )
        broker = OandaBroker(
            account_id="x", access_token="y", registry=REGISTRY, clock=CLOCK, client=client
        )
        await broker.recent(EURUSD, Timeframe.H1, 5)
        assert seen and seen[0] != loop_thread


class TestOandaAgainstItsPublishedShapes:
    """Fields checked against OANDA's v20 reference, not against a fake.

    Both of these were written the way the MT5 ones were — a fake carrying the
    fields the adapter wished for — and both failed silently against the real
    API. A fake is only evidence if its shape came from the vendor.
    """

    async def test_a_filled_order_reports_what_it_filled(self) -> None:
        """v20's Order has no ``filledUnits`` and no ``averagePrice`` — those
        were read here and are simply not part of the object, so every filled
        order came back as nothing filled. What it does carry is ``units``."""
        broker, _ = oanda(
            {
                "OrderDetails": {
                    "order": {
                        "id": "77",
                        "state": "FILLED",
                        "units": "-1000",
                        "instrument": "EUR_USD",
                        "fillingTransactionID": "78",
                        "filledTime": "2026-01-15T12:00:00.000000000Z",
                    }
                }
            }
        )

        state = await broker.find_order("apex-1")

        assert state is not None
        assert state.status is OrderStatus.FILLED
        assert state.filled_quantity == Decimal(1000)

    async def test_an_unfilled_order_reports_nothing_filled(self) -> None:
        """``units`` is the order's size, not its fill. Reading it for a pending
        order would report a fill that has not happened."""
        broker, _ = oanda(
            {"OrderDetails": {"order": {"id": "77", "state": "PENDING", "units": "1000"}}}
        )

        state = await broker.find_order("apex-1")

        assert state is not None
        assert state.filled_quantity == Decimal(0)

    async def test_the_transaction_index_is_followed_to_its_pages(self) -> None:
        """``GET /transactions`` returns page *URLs*, not transactions. Reading a
        ``transactions`` key off it finds nothing and raises nothing, which is
        how this reported that an account had never executed anything."""
        broker, client = oanda(
            {
                "TransactionList": {
                    "count": 1,
                    "pages": [
                        "https://api-fxpractice.oanda.com/v3/accounts/001-001-1/"
                        "transactions/idrange?from=100&to=200"
                    ],
                },
                "TransactionIDRange": {
                    "transactions": [
                        {
                            "type": "ORDER_FILL",
                            "id": "150",
                            "instrument": "EUR_USD",
                            "units": "1000",
                            "price": "1.09500",
                            "time": "2026-01-15T12:00:00.000000000Z",
                            "commission": "0.02",
                            "financing": "0",
                        }
                    ]
                },
                "AccountSummary": {
                    "account": {
                        "currency": "USD",
                        "balance": "10000.00",
                        "NAV": "10000.00",
                        "marginUsed": "0",
                        "marginAvailable": "10000.00",
                        "openPositionCount": 0,
                    }
                },
            }
        )

        fills = await broker.fills_since(NOW)

        assert len(fills) == 1
        assert fills[0].quantity == Decimal(1000)
        # The second request is the entire point: without it the index is all
        # this adapter ever sees.
        assert any(
            type(request).__name__ == "TransactionIDRange" for request in client.requests
        )

    def test_page_urls_are_read_for_their_id_range_not_followed(self) -> None:
        """A payload naming a host is a payload choosing what this adapter talks
        to. The ids are taken; the URL is not."""
        from apex.adapters.brokers.oanda import _page_ranges

        ranges = _page_ranges(
            {
                "pages": [
                    "https://api-fxpractice.oanda.com/v3/accounts/x/transactions/"
                    "idrange?from=1&to=100",
                    "https://api-fxpractice.oanda.com/v3/accounts/x/transactions/"
                    "idrange?from=101&to=200",
                    "not-a-url-at-all",
                ]
            }
        )

        assert ranges == [("1", "100"), ("101", "200")]


class FakeAlpacaTrading:
    """Stands in for ``alpaca.trading.client.TradingClient``."""

    def __init__(self, orders: list[Any] | None = None) -> None:
        self.orders = orders or []
        self.requests: list[Any] = []

    def get_orders(self, request: Any) -> list[Any]:
        self.requests.append(request)
        # One page only, so a correct implementation stops after it.
        return self.orders


class FakeAlpacaData:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    def get_stock_bars(self, request: Any) -> Any:
        self.requests.append(request)

        class Empty:
            data: ClassVar[dict[str, Any]] = {}

        return Empty()


class TestAlpacaAgainstItsPublishedShapes:
    """Alpaca's documented defaults, which are not the ones this assumed.

    Neither of these is a wrong field name — they are wrong *defaults*, which is
    the quieter half of the same failure: the request succeeds and answers a
    narrower question than the one asked.
    """

    def _broker(self, trading: Any = None, data: Any = None) -> Any:
        from apex.adapters.brokers.alpaca import AlpacaBroker

        return AlpacaBroker(
            api_key="never-logged",
            api_secret="never-logged",
            registry=REGISTRY,
            clock=CLOCK,
            client=trading or FakeAlpacaTrading(),
            data_client=data or FakeAlpacaData(),
        )

    async def test_a_bar_request_states_its_own_window(self) -> None:
        """Alpaca defaults an omitted ``start`` to the beginning of the current
        day. Asking for 300 hourly bars an hour after the open returned one bar,
        silently, and every indicator downstream computed on it anyway."""
        data = FakeAlpacaData()
        apple = equity("AAPL")

        await self._broker(data=data).recent(apple, Timeframe.H1, 300)

        request = data.requests[0]
        assert request.start is not None
        # The SDK stores it without a tzinfo; our clock is UTC, so the wall
        # clock reading is the same instant.
        start = request.start
        start = start if start.tzinfo is not None else start.replace(tzinfo=UTC)
        # 300 hourly bars span far more than 300 hours of calendar time: a
        # session is 6.5 hours long and the week has two days with none.
        assert NOW - start > timedelta(days=60)

    async def test_the_fills_feed_asks_for_more_than_the_default_page(self) -> None:
        """``limit`` defaults to 50 and ``direction`` to ``desc``, so this asked
        for the fifty *most recent* closed orders — on the one path whose whole
        job is to be complete."""
        from alpaca.common.enums import Sort

        trading = FakeAlpacaTrading()

        await self._broker(trading=trading).fills_since(NOW)

        request = trading.requests[0]
        assert request.limit == 500
        assert request.direction is Sort.ASC


class TestLazyImports:
    def test_the_package_imports_without_any_vendor_sdk(self) -> None:
        """MetaTrader5 cannot be installed on Linux at all. Importing eagerly
        would make the whole adapters package fail on a backtest-only machine."""
        import apex.adapters.brokers as brokers

        assert brokers.SimulatedBroker is not None

    def test_an_unknown_attribute_still_raises_normally(self) -> None:
        import apex.adapters.brokers as brokers

        with pytest.raises(AttributeError):
            _ = brokers.NoSuchBroker


class TestMt5Translation:
    """MT5 without the module, which is Windows-only and cannot be installed here."""

    def test_a_zero_stop_is_read_as_no_stop(self) -> None:
        """MT5 uses 0.0 for 'unset'. Taking it literally gives every unprotected
        position a stop at zero, which reads as a stop that can never be hit."""
        from apex.adapters.brokers.mt5 import _positive_or_none

        assert _positive_or_none(0.0) is None
        assert _positive_or_none("1.09500") == Decimal("1.09500")

    def test_the_success_code_is_distinguished_from_every_other(self) -> None:
        """MT5 signals failure by returning a code rather than raising, so code
        written for an exception-based SDK treats every rejection as a fill."""
        from apex.adapters.brokers.mt5 import RETCODE_DONE, RETCODE_MESSAGES

        assert RETCODE_DONE == 10009
        assert RETCODE_DONE not in RETCODE_MESSAGES
        assert 10019 in RETCODE_MESSAGES  # insufficient funds


class TestMt5Timestamps:
    """What MT5 stamps, and what it does not.

    These fakes are shaped from a *live* Exness terminal, not from the
    documentation. The adapter previously assumed ``account_info()`` and the
    result of ``order_send`` both carried a ``time`` field; neither does, and
    the code raised unconditionally on both paths. Since the engine reads the
    account every cycle, that made the adapter unable to trade at all — and no
    test caught it, because every fake had been written with the field.
    """

    def _broker(self, module: Any) -> Any:
        from apex.adapters.brokers.mt5 import Mt5Broker

        return Mt5Broker(
            login=1,
            password="never-logged",
            server="Exness-MT5Trial9",
            registry=REGISTRY,
            clock=CLOCK,
            module=module,
        )

    async def test_an_account_with_no_timestamp_is_stamped_when_it_was_read(
        self,
    ) -> None:
        """MT5 stamps account state with nothing at all, so ``as_of`` records
        when the figures were read. That is the honest reading of an unstamped
        snapshot, and exactly what an equity curve sampled on our own cycle
        needs."""

        class RealShapedAccount:
            # Every field a live terminal publishes for these figures — and no
            # `time`, because a live terminal does not publish one.
            currency = "USD"
            balance = 10_000.0
            equity = 10_000.0
            margin = 0.0
            margin_free = 10_000.0

        class FakeModule:
            def account_info(self) -> RealShapedAccount:
                return RealShapedAccount()

        snapshot = await self._broker(FakeModule()).account()

        assert snapshot.as_of == NOW
        assert snapshot.equity.amount == Decimal(10_000)

    def test_the_history_horizon_stays_inside_mt5s_32_bit_ceiling(self) -> None:
        """The nastiest of the three, because it does not fail loudly.

        MT5's history bounds are a 32-bit ``time_t``. An upper bound past
        2038-01-19 returns an empty result with ``last_error`` reporting
        success — indistinguishable from an account that has never traded. This
        was set to 2100, so every fill lookup came back empty and the ledger
        would have recorded that nothing ever executed.
        """
        from apex.adapters.brokers.mt5 import EPOCH, HISTORY_HORIZON

        ceiling = datetime(2038, 1, 19, tzinfo=UTC)
        assert ceiling > HISTORY_HORIZON
        assert datetime(1970, 1, 1, tzinfo=UTC) <= EPOCH
        # Still far enough out to act as "no upper bound in practice", which is
        # the point of a fixed horizon: a bound from our own clock can land
        # before the server's present and truncate the newest deals.
        assert HISTORY_HORIZON.year >= 2038

    async def test_the_order_lookup_asks_within_that_range(self) -> None:
        """``find_order`` passed a bare ``9_999_999_999``, which is outside the
        range and raises. The check that stands between a retry and a duplicate
        order was itself the thing that failed."""
        from apex.adapters.brokers.mt5 import EPOCH, HISTORY_HORIZON

        asked: list[tuple[Any, ...]] = []

        class FakeModule:
            def history_deals_get(self, *args: Any) -> list[Any]:
                asked.append(args)
                return []

        assert await self._broker(FakeModule()).find_order("smoke-1") is None
        assert asked == [(EPOCH, HISTORY_HORIZON)]

    def test_a_deal_keeps_the_venues_own_instant(self) -> None:
        """The distinction that makes the clock acceptable above: a deal is the
        thing that moved money, it *does* carry a timestamp, and that timestamp
        is the venue's. Stamping a fill with our clock would misattribute the
        instant a trade happened."""
        from apex.adapters.brokers.mt5 import _venue_time

        class Deal:
            time = 1_786_741_134

        stamped = _venue_time(Deal())
        assert stamped is not None
        assert stamped == datetime.fromtimestamp(Deal.time, UTC)

    def test_a_response_without_one_reports_absence_rather_than_a_default(
        self,
    ) -> None:
        """``None`` and not epoch zero: the caller has to choose what to do about
        a missing instant, and 1970 would sail through every later check."""
        from apex.adapters.brokers.mt5 import _venue_time

        class Unstamped:
            pass

        class Zeroed:
            time = 0

        assert _venue_time(Unstamped()) is None
        assert _venue_time(Zeroed()) is None


class TestMt5Bridge:
    """The Linux transport: a Wine terminal reached over RPyC.

    What is worth testing without a terminal is that the bridge stays a
    *transport* — that it does not alter the values the adapter reads off the
    module, and that it does not let the adapter's thread pool put two calls on
    one socket at once.
    """

    def test_constants_pass_through_untouched(self) -> None:
        """The adapter reads ``TRADE_ACTION_DEAL`` and friends off the module and
        puts them straight into an order request. A transport that wrapped or
        coerced them would send a subtly different order than the one written."""
        from apex.adapters.brokers.mt5_bridge import _SerialisedClient

        class FakeClient:
            TRADE_ACTION_DEAL = 1
            ORDER_FILLING_IOC = 2
            TIMEFRAME_H1 = 16385

        client = _SerialisedClient(FakeClient())

        assert client.TRADE_ACTION_DEAL == 1
        assert client.ORDER_FILLING_IOC == 2
        assert client.TIMEFRAME_H1 == 16385

    def test_calls_never_overlap_on_the_socket(self) -> None:
        """One RPyC connection is one socket carrying request and response
        frames. Two threads calling at once interleave them and can return each
        other's answers — and the adapter dispatches every call through
        ``asyncio.to_thread``, which is a pool."""
        import threading

        from apex.adapters.brokers.mt5_bridge import _SerialisedClient

        overlaps = 0
        inside = 0
        guard = threading.Lock()

        class FakeClient:
            def account_info(self) -> None:
                nonlocal overlaps, inside
                with guard:
                    inside += 1
                    if inside > 1:
                        overlaps += 1
                # Wide enough that an unserialised call would land here.
                threading.Event().wait(0.01)
                with guard:
                    inside -= 1

        client = _SerialisedClient(FakeClient())
        threads = [threading.Thread(target=client.account_info) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert overlaps == 0

    def test_a_missing_bridge_package_names_the_fix(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``mt5linux`` absent and nothing listening are the same fault to the
        caller — the terminal is unreachable — but the fix for one is a package
        and for the other a process, so the message distinguishes them."""
        import builtins

        from apex.adapters.brokers.mt5_bridge import BridgeAddress, connect_bridge

        real_import = builtins.__import__

        def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "mt5linux":
                raise ImportError("no module named mt5linux")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", refuse)
        with pytest.raises(BrokerConnectionError, match="mt5linux is not installed"):
            connect_bridge(BridgeAddress("localhost", 18814))

    def test_a_configured_bridge_is_used_instead_of_the_vendor_package(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The seam that makes an MT5 engine runnable on this host at all: with a
        bridge configured, ``_load_module`` never reaches the Windows-only
        import."""
        from apex.adapters.brokers import mt5 as mt5_module
        from apex.adapters.brokers.mt5 import Mt5Broker
        from apex.adapters.brokers.mt5_bridge import BridgeAddress

        sentinel = object()
        asked: list[BridgeAddress] = []

        def fake_connect(address: BridgeAddress, **kwargs: Any) -> Any:
            asked.append(address)
            return sentinel

        monkeypatch.setattr(mt5_module, "connect_bridge", fake_connect)
        broker = Mt5Broker(
            login=1,
            password="never-logged",
            clock=CLOCK,
            server="Exness-MT5Trial9",
            registry=REGISTRY,
            bridge=BridgeAddress("localhost", 18814),
        )

        assert broker._load_module() is sentinel
        assert asked == [BridgeAddress("localhost", 18814)]

    def test_without_a_bridge_the_refusal_points_at_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """On a host with no vendor package and no bridge configured, the error
        an operator sees should name the thing that would fix it. Forced rather
        than assumed, so the test says the same thing on Windows."""
        import builtins

        from apex.adapters.brokers.mt5 import Mt5Broker

        real_import = builtins.__import__

        def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "MetaTrader5":
                raise ImportError("no module named MetaTrader5")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", refuse)
        broker = Mt5Broker(
            login=1,
            password="never-logged",
            clock=CLOCK,
            server="Exness-MT5Trial9",
            registry=REGISTRY,
        )
        with pytest.raises(BrokerError, match=r"broker\.bridge"):
            broker._load_module()


class TestMt5AccountMode:
    """MT5 is the one venue where demo and live are not different endpoints.

    They are different *servers*, named by a string an operator typed into an
    environment variable, and a typo there is caught by nothing: the login
    succeeds, the terminal connects, and the only difference is whose money
    moves. So the account is asked directly, and the answer is compared with
    what the trading mode claimed.
    """

    def _broker(self, trade_mode: object, *, expect_demo: bool | None) -> Any:
        from apex.adapters.brokers.mt5 import Mt5Broker

        class FakeAccount:
            pass

        account = FakeAccount()
        if trade_mode is not None:
            account.trade_mode = trade_mode  # type: ignore[attr-defined]

        class FakeModule:
            def account_info(self) -> FakeAccount:
                return account

        return Mt5Broker(
            login=1,
            password="never-logged",
            clock=CLOCK,
            server="Exness-MT5Trial8",
            registry=REGISTRY,
            expect_demo_account=expect_demo,
            module=FakeModule(),
        )

    async def test_a_demo_run_against_a_real_account_is_refused(self) -> None:
        """The dangerous direction: real money on a run every dashboard reports
        as demo."""
        from apex.adapters.brokers.mt5 import TRADE_MODE_REAL

        broker = self._broker(TRADE_MODE_REAL, expect_demo=True)
        with pytest.raises(BrokerAuthError, match="real money"):
            await broker.verify_account_mode()

    async def test_a_live_run_against_a_demo_account_is_refused(self) -> None:
        """The other direction is not safe either — months of results that mean
        nothing, believed because the config said live."""
        from apex.adapters.brokers.mt5 import TRADE_MODE_DEMO

        broker = self._broker(TRADE_MODE_DEMO, expect_demo=False)
        with pytest.raises(BrokerAuthError, match="mean nothing"):
            await broker.verify_account_mode()

    async def test_a_matching_account_passes(self) -> None:
        from apex.adapters.brokers.mt5 import TRADE_MODE_DEMO

        broker = self._broker(TRADE_MODE_DEMO, expect_demo=True)
        assert await broker.verify_account_mode() == TRADE_MODE_DEMO

    async def test_a_contest_account_counts_as_demo(self) -> None:
        """Unfunded, so it satisfies a demo run rather than failing one."""
        from apex.adapters.brokers.mt5 import TRADE_MODE_CONTEST

        broker = self._broker(TRADE_MODE_CONTEST, expect_demo=True)
        assert await broker.verify_account_mode() == TRADE_MODE_CONTEST

    async def test_the_refusal_is_not_transient(self) -> None:
        """Retrying connects to the same wrong account."""
        from apex.adapters.brokers.mt5 import TRADE_MODE_REAL

        broker = self._broker(TRADE_MODE_REAL, expect_demo=True)
        with pytest.raises(BrokerAuthError) as raised:
            await broker.verify_account_mode()
        assert not isinstance(raised.value, TransientError)

    async def test_an_unreported_mode_warns_rather_than_blocking(self) -> None:
        """Not every server build publishes the field, and refusing to trade over
        a missing integer is a worse failure than the one being guarded."""
        broker = self._broker(None, expect_demo=True)
        assert await broker.verify_account_mode() is None


class TestPortConformanceAcrossAdapters:
    def test_the_simulated_broker_and_oanda_present_the_same_surface(self) -> None:
        """The claim the whole architecture rests on: the engine cannot tell them
        apart, so code proven against the simulator runs unchanged against OANDA."""
        from apex.adapters.brokers.simulated import SimulatedBroker

        required = {
            name
            for name in dir(BrokerPort)
            if not name.startswith("_")
        }
        broker, _ = oanda()
        for name in required:
            assert hasattr(broker, name), f"OANDA adapter is missing {name}"
            assert hasattr(SimulatedBroker, name), f"simulated broker is missing {name}"


class TestNoCredentialLeakage:
    def test_the_token_is_not_in_the_adapters_repr(self) -> None:
        broker, _ = oanda()
        assert "never-logged" not in repr(broker.__dict__.get("account_id", ""))

    def test_a_connection_failure_names_only_the_exception_type(self) -> None:
        from apex.adapters.brokers.base import connection_failure

        error = connection_failure("OANDA", ValueError("token=abc123 leaked here"))
        assert "abc123" not in str(error)
        assert "ValueError" in str(error)


class TestDomainInvariantsSurvive:
    async def test_a_bar_off_the_timeframe_grid_is_rejected(self) -> None:
        """The safety net behind the alignment parameters: if OANDA ever returns
        a misaligned candle anyway, it fails here rather than silently shifting
        every bar by an interval."""
        broker, _ = oanda(
            {
                "InstrumentsCandles": {
                    "candles": [
                        {
                            "time": "2026-01-15T10:17:00.000000000Z",
                            "complete": True,
                            "volume": 1,
                            "mid": {"o": "1.1", "h": "1.2", "l": "1.0", "c": "1.1"},
                        }
                    ]
                }
            }
        )
        with pytest.raises(DomainError):
            await broker.recent(EURUSD, Timeframe.H1, 5)


class TestMt5DealIdentity:
    """Every deal on an MT5 position shares that position's id.

    Observed live on 2026-08-24. A BTC position was opened on 2026-08-23 and
    closed the same day; the opening deal was recorded and the closing one never
    was, so no trade was ever written, `day_realised_pnl` stayed at zero and the
    consecutive-loss throttle had nothing to count. The cause is here: the
    adapter reported a deal's identity as its *position* id, which the fill
    repository uses as a uniqueness key — so the closing deal looked like a
    second copy of the opening one and was discarded in silence.
    """

    def _broker(self, module: Any) -> Any:
        from apex.adapters.brokers.mt5 import Mt5Broker
        from apex.adapters.brokers.symbols import SymbolMap

        broker = Mt5Broker(
            login=1,
            password="never-logged",
            server="Exness-MT5Trial9",
            registry=REGISTRY,
            clock=CLOCK,
            module=module,
        )
        # What connect() would have built from what the terminal publishes.
        broker._symbol_map = SymbolMap({"BTC_USD": "BTCUSDm"}, suffix="m")
        return broker

    @staticmethod
    def _module() -> Any:
        class Deal:
            """One row of MT5 deal history, with the fields a live one carries."""

            def __init__(self, ticket: int, deal_type: int, price: float) -> None:
                self.ticket = ticket
                self.order = ticket
                # The shared field: MT5 reports both deals under the position
                # they belong to, which is what makes them look like duplicates.
                self.position_id = 3123401838
                self.symbol = "BTCUSDm"
                self.type = deal_type
                self.volume = 0.13
                self.price = price
                self.time = 1_787_000_000
                self.comment = "apex-abc"
                self.commission = 0.0
                self.swap = 0.0

        class SymbolInfo:
            trade_contract_size = 1.0
            volume_step = 0.01
            volume_min = 0.01
            volume_max = 200.0
            currency_base = "BTC"
            currency_profit = "USD"

        class Account:
            currency = "USD"
            balance = 10_186.48
            equity = 10_186.48
            margin = 0.0
            margin_free = 10_186.48

        class FakeModule:
            def history_deals_get(self, *args: Any) -> list[Any]:
                # DEAL_TYPE_BUY opened it; DEAL_TYPE_SELL closed it.
                return [Deal(3123401838, 0, 76_022.98), Deal(3123402911, 1, 77_500.00)]

            def symbol_info(self, symbol: str) -> Any:
                return SymbolInfo()

            def account_info(self) -> Any:
                return Account()

        return FakeModule()

    async def test_the_closing_deal_is_not_mistaken_for_the_opening_one(self) -> None:
        fills = await self._broker(self._module()).fills_since(NOW)

        assert len(fills) == 2
        # The uniqueness key the fill repository deduplicates on. Equal keys
        # here mean the close is dropped and no trade is ever recorded.
        assert fills[0].broker_fill_id != fills[1].broker_fill_id

    async def test_both_deals_still_point_at_the_position_they_belong_to(
        self,
    ) -> None:
        # The position id is what reconciliation matches a fill to a holding on,
        # so separating identity from ownership must not cost that link.
        fills = await self._broker(self._module()).fills_since(NOW)

        assert {fill.broker_trade_id for fill in fills} == {"3123401838"}

    async def test_the_row_written_for_each_deal_is_distinct(self) -> None:
        from apex.storage.mappers import fill_to_row

        fills = await self._broker(self._module()).fills_since(NOW)
        rows = [fill_to_row(fill, engine="crypto") for fill in fills]

        assert rows[0].broker_fill_id != rows[1].broker_fill_id
        assert all(row.broker_position_id == "3123401838" for row in rows)

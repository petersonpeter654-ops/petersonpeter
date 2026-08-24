"""OANDA v20 adapter: the forex broker.

Translates completely at this boundary. Above it, nothing knows OANDA exists.

Five things about this venue that are easy to get wrong, all handled here:

**Candles include the one still forming.** OANDA returns the in-progress candle
with ``complete: false`` unless you filter it out. Passing it upward is
lookahead in live trading — the strategy would see a high that has not finished
being made. :meth:`OandaBroker.recent` drops every incomplete candle, always.

**H4 candles default to 17:00 New York.** Not UTC midnight. The same instrument
at the same granularity yields a genuinely different set of bars depending on
alignment, and :class:`~apex.domain.bar.Bar` will reject the misaligned ones —
loudly, which is the good outcome. Every candle request here pins
``alignmentTimezone=UTC`` and ``dailyAlignment=0`` so they arrive on the grid
the domain expects.

**Units are signed.** Positive is long, negative is short. The domain separates
size from direction, so the sign is read off and discarded at this boundary
rather than travelling upward as a negative quantity.

**The SDK is synchronous.** Every call is offloaded with
:func:`asyncio.to_thread`; a blocking HTTP call on the event loop stalls every
other engine in the process, and it presents as unexplained latency rather than
as an error.

**Client order ids go in ``clientExtensions``.** That is what makes a retried
submission safe after a timeout.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from decimal import Decimal
from typing import Any

from apex.adapters.brokers.base import (
    connection_failure,
    optional_decimal,
    require_decimal,
    with_retries,
)
from apex.domain.account import AccountSnapshot
from apex.domain.bar import Bar, BarSeries, Quote
from apex.domain.instrument import Instrument, InstrumentRegistry
from apex.domain.money import Money
from apex.domain.order import (
    Fill,
    OrderAck,
    OrderRequest,
    OrderState,
    Position,
)
from apex.domain.types import Direction, OrderSide, OrderStatus, OrderType, Timeframe
from apex.errors import (
    BrokerAuthError,
    BrokerConnectionError,
    BrokerError,
    DataUnavailableError,
    OrderRejectedError,
)
from apex.infra.logging import get_logger
from apex.ports.broker import QuantityGrid
from apex.ports.clock import Clock
from apex.timeutil import parse_iso

__all__ = ["GRANULARITY", "OandaBroker"]

log = get_logger(__name__)

GRANULARITY: dict[Timeframe, str] = {
    Timeframe.M1: "M1",
    Timeframe.M5: "M5",
    Timeframe.M15: "M15",
    Timeframe.M30: "M30",
    Timeframe.H1: "H1",
    Timeframe.H4: "H4",
    Timeframe.D1: "D",
    Timeframe.W1: "W",
}

_TRANSIENT_STATUS = frozenset({408, 429, 500, 502, 503, 504})
"""Codes worth retrying. Everything else is a decision, not a hiccup."""


class OandaBroker:
    """OANDA v20, satisfying :class:`~apex.ports.broker.BrokerPort`.

    Args:
        account_id: The v20 account, e.g. ``"101-004-1234567-001"``.
        access_token: API token. Never logged, never included in an error.
        registry: Contract specifications, for rebuilding domain objects.
        practice: Point at the demo environment. Defaults to ``True``, and that
            default is deliberate — a misconfigured adapter should reach a demo
            account, not a funded one.
    """

    name = "oanda"

    def __init__(
        self,
        *,
        account_id: str,
        access_token: str,
        registry: InstrumentRegistry,
        clock: Clock,
        practice: bool = True,
        client: Any | None = None,
    ) -> None:
        self.account_id = account_id
        self._token = access_token
        self.registry = registry
        self.clock = clock
        self.practice = practice
        self._client = client
        self._connected = client is not None
        self._currency = ""
        """Account currency, cached on first use. Commission and financing are
        charged in it, and it is not the instrument's quote currency."""

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ── Lifecycle ───────────────────────────────────────────────────────────

    async def connect(self) -> None:
        """Open the client and prove the credentials work.

        Fetching the account summary rather than merely constructing a client:
        a token that is wrong, expired or pointed at the wrong environment
        produces a working object and fails on the first real call, which would
        be during a trading cycle rather than at startup.
        """
        if self._client is None:
            self._client = self._build_client()
        await self.account()
        self._connected = True
        log.info("broker_connected", broker=self.name, practice=self.practice)

    def _build_client(self) -> Any:
        try:
            from oandapyV20 import API
        except ImportError as error:  # pragma: no cover - depends on extras
            raise BrokerError(
                "the OANDA SDK is not installed. Install the 'brokers' extra: "
                "uv sync --extra brokers"
            ) from error
        return API(
            access_token=self._token,
            environment="practice" if self.practice else "live",
        )

    async def close(self) -> None:
        self._connected = False

    # ── Request plumbing ────────────────────────────────────────────────────

    async def _request(self, endpoint: Any, *, what: str) -> dict[str, Any]:
        """Send one request, off the event loop, with the errors translated.

        Every vendor exception dies here. Above this method the only things that
        exist are :class:`~apex.errors.BrokerError` and its subclasses, which is
        what lets the engine treat OANDA and the simulator identically.
        """

        async def send() -> dict[str, Any]:
            if self._client is None:
                raise BrokerConnectionError("OANDA client is not connected")
            try:
                payload = await asyncio.to_thread(self._client.request, endpoint)
                return dict(payload or {})
            except Exception as error:
                raise self._translate(error, what) from error

        return await with_retries(send, what=f"oanda.{what}")

    @staticmethod
    def _translate(error: Exception, what: str) -> BrokerError:
        """Map a vendor exception onto this system's taxonomy.

        The split that matters is transient versus permanent. A 429 is retried;
        a 400 is a rejected order and must not be, because retrying a rejection
        wastes the window in which it could have been acted on — and if the
        rejection was in fact a partial success, the retry doubles the position.

        The vendor message is deliberately *not* interpolated into
        authentication errors: OANDA echoes request context on failure, and that
        context has been known to include the token.
        """
        status = getattr(error, "code", None) or getattr(error, "status_code", None)
        if isinstance(status, str) and status.isdigit():
            status = int(status)

        if status in (401, 403):
            return BrokerAuthError(
                f"OANDA rejected the credentials on {what} (HTTP {status}). "
                "Check the token and whether it belongs to the practice or live "
                "environment."
            )
        if status in _TRANSIENT_STATUS:
            return BrokerConnectionError(f"OANDA {what} failed with HTTP {status}")
        if status == 400:
            return OrderRejectedError(f"OANDA rejected {what}: {error}")
        if isinstance(error, TimeoutError | ConnectionError):
            return connection_failure("OANDA", error)
        return BrokerError(f"OANDA {what} failed: {type(error).__name__}: {error}")

    # ── State ───────────────────────────────────────────────────────────────

    async def account(self) -> AccountSnapshot:
        from oandapyV20.endpoints import accounts

        payload = await self._request(
            accounts.AccountSummary(accountID=self.account_id), what="account"
        )
        summary = payload.get("account", {})
        currency = str(summary.get("currency", ""))
        if not currency:
            raise BrokerError(
                "OANDA account summary carried no currency; every figure in it "
                "would be a number without a unit"
            )

        balance = require_decimal(summary.get("balance"), field="balance")
        equity = require_decimal(summary.get("NAV"), field="NAV")
        used = optional_decimal(summary.get("marginUsed"), field="marginUsed")
        available = optional_decimal(summary.get("marginAvailable"), field="marginAvailable")
        if used is None or available is None:
            raise BrokerError(
                "OANDA account summary is missing margin figures; reporting zero "
                "would read as 'no margin in use', which is the worst wrong answer"
            )

        return AccountSnapshot(
            account_id=self.account_id,
            currency=currency,
            balance=Money(balance, currency),
            equity=Money(equity, currency),
            margin_used=Money(used, currency),
            margin_available=Money(available, currency),
            # v20's account-summary response carries `account` and
            # `lastTransactionID` and nothing else — no timestamp, anywhere.
            # Demanding one raised on every call, and the engine reads the
            # account every cycle, so this alone made the adapter unable to
            # trade. Recording when the figures were read is the honest reading
            # of an unstamped snapshot; it claims nothing about the venue.
            as_of=_venue_time(payload) or self.clock.now(),
            open_position_count=int(summary.get("openPositionCount", 0) or 0),
        )

    async def instruments(self) -> list[Instrument]:
        """What this account may trade, mapped onto known contracts.

        Instruments the registry does not know are skipped rather than
        synthesised. A contract specification guessed from a vendor payload —
        tick size, pip size, minimum size — is exactly what mis-sizes a JPY
        position, and the registry is where those are stated deliberately.
        """
        from oandapyV20.endpoints import accounts

        payload = await self._request(
            accounts.AccountInstruments(accountID=self.account_id), what="instruments"
        )
        known: list[Instrument] = []
        for entry in payload.get("instruments", []):
            instrument = self.registry.find(str(entry.get("name", "")))
            if instrument is not None:
                known.append(instrument)
        return known

    async def quantity_grid(self, instrument: Instrument) -> QuantityGrid:
        """The registry's own grid. This venue deals in the units it states."""
        return QuantityGrid(
            minimum=instrument.min_quantity,
            step=instrument.quantity_step,
            maximum=instrument.max_quantity,
        )

    async def positions(self) -> list[Position]:
        """Open positions.

        Raises rather than returning an empty list when it cannot answer. "No
        positions" and "I could not find out" are opposite facts, and the
        reconciler treats the first as agreement.
        """
        from oandapyV20.endpoints import positions as endpoints

        payload = await self._request(
            endpoints.OpenPositions(accountID=self.account_id), what="positions"
        )
        if "positions" not in payload:
            raise BrokerError(
                "OANDA returned no positions field; that is not the same as an "
                "empty position list and must not be read as one"
            )

        opened = await self._open_times()

        found: list[Position] = []
        for entry in payload["positions"]:
            symbol = str(entry.get("instrument", ""))
            instrument = self.registry.find(symbol)
            if instrument is None:
                log.warning("unknown_instrument_in_positions", symbol=symbol)
                continue
            for side in ("long", "short"):
                leg = entry.get(side, {})
                units = optional_decimal(leg.get("units"), field=f"{side}.units")
                if units is None or units == 0:
                    continue
                found.append(
                    Position(
                        position_id=f"{symbol}:{side}",
                        instrument=instrument,
                        # The sign carried the direction; it is read off here and
                        # discarded, because the domain keeps size and direction
                        # as separate ideas.
                        direction=Direction.LONG if side == "long" else Direction.SHORT,
                        quantity=abs(units),
                        entry_price=require_decimal(
                            leg.get("averagePrice"), field="averagePrice"
                        ),
                        # A netted position has no open time to report: v20
                        # publishes `openTime` on a *Trade*, and this endpoint
                        # returns neither. Taken from the earliest open trade
                        # on this instrument and side, so the value is the
                        # venue's own — and only failing back to now when the
                        # venue offers nothing, rather than raising, which is
                        # what this did on every call.
                        opened_at=opened.get((symbol, side)) or self.clock.now(),
                        broker_position_id=f"{symbol}:{side}",
                    )
                )
        return found

    # ── Orders ──────────────────────────────────────────────────────────────

    async def submit(self, order: OrderRequest) -> OrderAck:
        """Send an order.

        The client order id travels in ``clientExtensions``, which is what makes
        a retry after a timeout safe: OANDA rejects a duplicate id rather than
        opening a second position.
        """
        from oandapyV20.endpoints import orders as endpoints

        if not order.client_order_id:
            raise OrderRejectedError(
                "an order without a client order id cannot be retried safely; "
                "a timeout would be indistinguishable from a fill"
            )

        body = self._order_body(order)
        payload = await self._request(
            endpoints.OrderCreate(accountID=self.account_id, data=body), what="submit"
        )

        rejected = payload.get("orderRejectTransaction")
        if rejected is not None:
            reason = str(rejected.get("rejectReason", "unspecified"))
            raise OrderRejectedError(f"OANDA rejected the order: {reason}")

        created = payload.get("orderCreateTransaction", {})
        filled = payload.get("orderFillTransaction")
        fills: tuple[Fill, ...] = ()
        status = OrderStatus.SUBMITTED
        if filled is not None:
            status = OrderStatus.FILLED
            fills = (self._fill_from(filled, order),)

        return OrderAck(
            broker_order_id=str(created.get("id", "")),
            client_order_id=order.client_order_id,
            status=status,
            submitted_at=_venue_time(payload) or self.clock.now(),
            fills=fills,
        )

    def _order_body(self, order: OrderRequest) -> dict[str, Any]:
        """Build the v20 request body.

        Units carry the sign: OANDA has no side field, so a sell is a negative
        quantity. That is the inverse of the translation done when reading
        positions, and both live here so neither can drift.
        """
        signed = order.quantity if order.side is OrderSide.BUY else -order.quantity
        body: dict[str, Any] = {
            "order": {
                "instrument": order.instrument.symbol,
                "units": str(signed),
                "type": "MARKET" if order.order_type is OrderType.MARKET else "LIMIT",
                "timeInForce": "FOK" if order.order_type is OrderType.MARKET else "GTC",
                "positionFill": "DEFAULT",
                "clientExtensions": {"id": order.client_order_id},
            }
        }
        if order.order_type is OrderType.LIMIT and order.limit_price is not None:
            body["order"]["price"] = str(order.limit_price)
        if order.stop_loss is not None:
            body["order"]["stopLossOnFill"] = {"price": str(order.stop_loss)}
        if order.take_profit is not None:
            body["order"]["takeProfitOnFill"] = {"price": str(order.take_profit)}
        return body

    def _fill_from(self, transaction: dict[str, Any], order: OrderRequest) -> Fill:
        return Fill(
            order_id=str(transaction.get("orderID", "")),
            client_order_id=order.client_order_id,
            instrument=order.instrument,
            side=order.side,
            quantity=abs(require_decimal(transaction.get("units"), field="units")),
            price=require_decimal(transaction.get("price"), field="price"),
            timestamp=parse_iso(str(transaction.get("time", ""))),
            commission=Money(
                optional_decimal(transaction.get("commission"), field="commission")
                or Decimal(0),
                order.instrument.quote_currency,
            ),
        )

    async def find_order(self, client_order_id: str) -> OrderState | None:
        """Look an order up by our own id. The post-timeout question.

        OANDA addresses client extensions with an ``@`` prefix. Getting that
        wrong returns a 404 that looks exactly like "the order was never
        received", which would lead straight to a duplicate submission.
        """
        from oandapyV20.endpoints import orders as endpoints

        try:
            payload = await self._request(
                endpoints.OrderDetails(
                    accountID=self.account_id, orderID=f"@{client_order_id}"
                ),
                what="find_order",
            )
        except BrokerError:
            return None

        order = payload.get("order")
        if not order:
            return None
        status = _ORDER_STATES.get(str(order.get("state", "")), OrderStatus.SUBMITTED)
        # v20 publishes neither a filled quantity nor an average price on an
        # Order — the fields read here previously, `filledUnits` and
        # `averagePrice`, do not exist on it at all, so every filled order came
        # back as nothing filled at no price. What an Order does carry is
        # `units` and the ids of what the fill produced (`fillingTransactionID`,
        # `tradeOpenedID`). A market order in state FILLED filled its units;
        # anything else reports zero rather than guessing.
        units = optional_decimal(order.get("units"), field="units")
        return OrderState(
            broker_order_id=str(order.get("id", "")),
            client_order_id=client_order_id,
            status=status,
            filled_quantity=(
                abs(units) if status is OrderStatus.FILLED and units is not None else Decimal(0)
            ),
            # Deliberately absent. The fill price lives on the transaction named
            # by `fillingTransactionID`, which is a second request — and this
            # method exists to answer "did my order land" before a retry, where
            # a wrong price is worse than no price.
            average_price=None,
        )

    async def cancel(self, broker_order_id: str) -> bool:
        from oandapyV20.endpoints import orders as endpoints

        try:
            await self._request(
                endpoints.OrderCancel(accountID=self.account_id, orderID=broker_order_id),
                what="cancel",
            )
        except BrokerError:
            return False
        return True

    async def modify_position(
        self,
        position_id: str,
        *,
        stop_loss: Decimal | None = None,
        take_profit: Decimal | None = None,
    ) -> bool:
        """Move a position's stop or target.

        OANDA attaches these to *trades*, not positions, so the id here is the
        trade id the position was opened with.
        """
        from oandapyV20.endpoints import trades as endpoints

        data: dict[str, Any] = {}
        if stop_loss is not None:
            data["stopLoss"] = {"price": str(stop_loss), "timeInForce": "GTC"}
        if take_profit is not None:
            data["takeProfit"] = {"price": str(take_profit), "timeInForce": "GTC"}
        if not data:
            return False
        try:
            await self._request(
                endpoints.TradeCRCDO(
                    accountID=self.account_id, tradeID=position_id, data=data
                ),
                what="modify_position",
            )
        except BrokerError:
            return False
        return True

    async def close_position(
        self, position_id: str, *, quantity: Decimal | None = None
    ) -> OrderAck:
        from oandapyV20.endpoints import positions as endpoints

        symbol, _, side = position_id.partition(":")
        amount = "ALL" if quantity is None else str(abs(quantity))
        data = {"longUnits": amount} if side == "long" else {"shortUnits": amount}
        payload = await self._request(
            endpoints.PositionClose(
                accountID=self.account_id, instrument=symbol, data=data
            ),
            what="close_position",
        )
        return OrderAck(
            broker_order_id=str(payload.get("longOrderCreateTransaction", {}).get("id", "")),
            client_order_id=f"close-{position_id}",
            status=OrderStatus.FILLED,
            submitted_at=_venue_time(payload) or self.clock.now(),
        )

    async def fills_since(self, moment: datetime) -> list[Fill]:
        """Executions at or after ``moment``, from the transaction stream.

        OANDA has no fills endpoint. It has a transaction log — every event on
        the account in order, of which ``ORDER_FILL`` is one type — and that log
        is the authoritative record of what executed. Filtering it is this
        method's whole job.

        A fill's ``tradesClosed`` names the trades it closed, which is what lets
        an execution be matched to a position rather than guessed at by symbol.
        OANDA reports a partial close as a fill against the same trade id, so a
        fill and a trade are not one-to-one and the caller must not assume they
        are.

        Returns an empty list rather than raising on a transport failure: this
        feeds recovery, not a live decision, and an engine that stopped trading
        because it could not read its own history would be down for as long as
        one endpoint was — with its open positions unmanaged the whole time.
        """
        from oandapyV20.endpoints import transactions as endpoints

        try:
            # This endpoint does NOT return transactions. Its body is a set of
            # page *URLs* — `from`, `to`, `pageSize`, `count`, `pages`,
            # `lastTransactionID` — and the transactions themselves have to be
            # fetched from the id ranges those URLs name. Reading a
            # `transactions` key off this response finds nothing and raises
            # nothing, which is how this method came to report that an account
            # had never executed anything.
            index = await self._request(
                endpoints.TransactionList(
                    accountID=self.account_id,
                    params={
                        "from": moment.isoformat().replace("+00:00", "Z"),
                        "type": "ORDER_FILL",
                    },
                ),
                what="fills_since",
            )
            ranges = _page_ranges(index)
            payloads = []
            for first, last in ranges:
                payloads.append(
                    await self._request(
                        endpoints.TransactionIDRange(
                            accountID=self.account_id,
                            params={"from": first, "to": last, "type": "ORDER_FILL"},
                        ),
                        what="fills_since_page",
                    )
                )
        except BrokerError as error:
            log.warning("fills_unavailable", broker=self.name, error=str(error))
            return []

        if not ranges and int(index.get("count", 0) or 0):
            # Pages that could not be parsed while the index says there are
            # transactions. Reporting no fills here is the failure this method
            # is meant to have stopped having.
            log.warning(
                "fill_pages_unreadable",
                broker=self.name,
                count=index.get("count"),
                detail="the transaction index named executions this adapter could "
                "not turn into a page request; recovery would under-report",
            )

        currency = await self._account_currency()
        fills: list[Fill] = []
        for payload in payloads:
            for raw in _transactions(payload):
                fill = self._fill_from_transaction(raw, currency)
                if fill is not None:
                    fills.append(fill)
        return fills

    async def _open_times(self) -> dict[tuple[str, str], datetime]:
        """When each netted position was actually opened, by instrument and side.

        v20 reports positions netted, and a netted position has no open time —
        the field lives on the individual Trades behind it. So the open trades
        are read and the *earliest* per instrument and side is taken: that is
        when the exposure now being held began, which is the question
        ``opened_at`` is asking.

        Failure is not fatal here. An open time that cannot be read costs
        accuracy on one field; refusing to report the position at all would
        leave the reconciler believing the account is flat while it is not.
        """
        from oandapyV20.endpoints import trades as endpoints

        try:
            payload = await self._request(
                endpoints.OpenTrades(accountID=self.account_id), what="open_trades"
            )
        except BrokerError as error:
            log.warning("open_times_unavailable", broker=self.name, error=str(error))
            return {}

        earliest: dict[tuple[str, str], datetime] = {}
        for trade in payload.get("trades") or []:
            symbol = str(trade.get("instrument", ""))
            units = optional_decimal(trade.get("currentUnits"), field="currentUnits")
            raw = trade.get("openTime")
            if not symbol or units is None or units == 0 or not raw:
                continue
            side = "long" if units > 0 else "short"
            moment = parse_iso(str(raw))
            key = (symbol, side)
            if key not in earliest or moment < earliest[key]:
                earliest[key] = moment
        return earliest

    async def _account_currency(self) -> str:
        """The currency OANDA charges commission and financing in, cached.

        Fetched rather than assumed. Costs are charged in the account's currency
        and the instrument's quote currency is frequently a different one, so a
        guessed label attaches a real number to the wrong unit — which is worse
        than no number, because it is silently additive.
        """
        if not self._currency:
            self._currency = (await self.account()).currency
        return self._currency

    def _fill_from_transaction(self, raw: dict[str, Any], currency: str) -> Fill | None:
        """Translate one ``ORDER_FILL`` transaction.

        Returns ``None`` for anything unusable rather than raising. A single
        malformed entry in a transaction stream must not cost the whole recovery
        pass — the other fills in it are still the only record of what happened.
        """
        symbol = str(raw.get("instrument", ""))
        instrument = self.registry.find(symbol)
        if instrument is None:
            log.warning("unknown_instrument_in_fills", symbol=symbol)
            return None

        units = optional_decimal(raw.get("units"), field="units")
        price = optional_decimal(raw.get("price"), field="price")
        if units is None or price is None or units == 0 or price <= 0:
            log.warning("unusable_fill", transaction=str(raw.get("id", "")))
            return None

        # OANDA signs units by direction and reports the closed trade separately.
        # The first entry is enough: a fill that closes several trades at once
        # still closes them at one price, and the caller matches on the position
        # it already holds.
        closed = raw.get("tradesClosed") or []
        opened = raw.get("tradeOpened") or {}
        trade_id = ""
        if closed:
            trade_id = str(closed[0].get("tradeID", ""))
        elif opened:
            trade_id = str(opened.get("tradeID", ""))

        commission = optional_decimal(raw.get("commission"), field="commission")
        financing = optional_decimal(raw.get("financing"), field="financing")
        charged = (commission or Decimal(0)) + (financing or Decimal(0))

        return Fill(
            order_id=str(raw.get("orderID", "")),
            client_order_id=str(
                (raw.get("clientExtensions") or {}).get("id", "")
            ),
            instrument=instrument,
            side=OrderSide.BUY if units > 0 else OrderSide.SELL,
            quantity=abs(units),
            price=price,
            timestamp=parse_iso(str(raw.get("time", ""))),
            # Commission and financing arrive as separate signed fields and are
            # both costs; the domain carries one figure, so they are summed here
            # rather than one of them being quietly dropped.
            commission=None if charged == 0 else Money(abs(charged), currency),
            broker_trade_id=trade_id,
        )

    # ── Market data ─────────────────────────────────────────────────────────

    async def recent(
        self, instrument: Instrument, timeframe: Timeframe, count: int
    ) -> BarSeries:
        """The last ``count`` **completed** candles.

        Incomplete candles are dropped. OANDA includes the one still forming,
        and passing it upward would show a strategy a high that has not finished
        being made — lookahead, live, with no error anywhere.
        """
        from oandapyV20.endpoints import instruments as endpoints

        granularity = GRANULARITY.get(timeframe)
        if granularity is None:
            raise DataUnavailableError(f"OANDA has no granularity for {timeframe}")

        payload = await self._request(
            endpoints.InstrumentsCandles(
                instrument=instrument.symbol,
                params={
                    # +1 because the forming candle will be discarded below.
                    "count": min(count + 1, 5000),
                    "granularity": granularity,
                    "price": "M",
                    # The alignment that matters. Without these, H4 and D candles
                    # arrive on a 17:00 New York grid and Bar rejects every one.
                    "alignmentTimezone": "UTC",
                    "dailyAlignment": 0,
                },
            ),
            what="candles",
        )
        return self._series_from(payload, instrument, timeframe, count)

    def _series_from(
        self,
        payload: dict[str, Any],
        instrument: Instrument,
        timeframe: Timeframe,
        count: int,
    ) -> BarSeries:
        bars: list[Bar] = []
        for candle in payload.get("candles", []):
            if not candle.get("complete", False):
                continue
            mid = candle.get("mid", {})
            bars.append(
                Bar(
                    timestamp=parse_iso(str(candle.get("time", ""))),
                    timeframe=timeframe,
                    open=require_decimal(mid.get("o"), field="candle.o"),
                    high=require_decimal(mid.get("h"), field="candle.h"),
                    low=require_decimal(mid.get("l"), field="candle.l"),
                    close=require_decimal(mid.get("c"), field="candle.c"),
                    volume=Decimal(int(candle.get("volume", 0) or 0)),
                )
            )
        return BarSeries(instrument.symbol, timeframe, bars[-count:])

    async def history(
        self, instrument: Instrument, timeframe: Timeframe, start: datetime, end: datetime
    ) -> BarSeries:
        """Candles in ``[start, end)``.

        OANDA's ``to`` is inclusive, so it is nudged back by one granularity to
        keep this half-open — otherwise consecutive fetches double-count the
        boundary bar, and a duplicate bar double-counts in every indicator.
        """
        from oandapyV20.endpoints import instruments as endpoints

        granularity = GRANULARITY.get(timeframe)
        if granularity is None:
            raise DataUnavailableError(f"OANDA has no granularity for {timeframe}")
        payload = await self._request(
            endpoints.InstrumentsCandles(
                instrument=instrument.symbol,
                params={
                    "from": start.isoformat().replace("+00:00", "Z"),
                    "to": (end - timeframe.duration).isoformat().replace("+00:00", "Z"),
                    "granularity": granularity,
                    "price": "M",
                    "alignmentTimezone": "UTC",
                    "dailyAlignment": 0,
                },
            ),
            what="history",
        )
        return self._series_from(payload, instrument, timeframe, 5000)

    async def quote(self, instrument: Instrument) -> Quote:
        from oandapyV20.endpoints import pricing as endpoints

        payload = await self._request(
            endpoints.PricingInfo(
                accountID=self.account_id, params={"instruments": instrument.symbol}
            ),
            what="quote",
        )
        prices = payload.get("prices", [])
        if not prices:
            raise DataUnavailableError(f"OANDA returned no price for {instrument.symbol}")
        price = prices[0]
        bids = price.get("bids", [])
        asks = price.get("asks", [])
        if not bids or not asks:
            raise DataUnavailableError(
                f"OANDA price for {instrument.symbol} has one side of the book only"
            )
        return Quote(
            symbol=instrument.symbol,
            timestamp=parse_iso(str(price.get("time", ""))),
            bid=require_decimal(bids[0].get("price"), field="bid"),
            ask=require_decimal(asks[0].get("price"), field="ask"),
        )

    async def latest_bar_time(
        self, instrument: Instrument, timeframe: Timeframe
    ) -> datetime | None:
        series = await self.recent(instrument, timeframe, 1)
        return series.last.timestamp if series else None


_ORDER_STATES: dict[str, OrderStatus] = {
    "PENDING": OrderStatus.SUBMITTED,
    "FILLED": OrderStatus.FILLED,
    "TRIGGERED": OrderStatus.SUBMITTED,
    "CANCELLED": OrderStatus.CANCELLED,
}


def _page_ranges(index: dict[str, Any]) -> list[tuple[str, str]]:
    """The id ranges named by a transaction-list response's page URLs.

    The URLs look like
    ``https://api-…/v3/accounts/…/transactions/idrange?from=1&to=100``, and the
    two numbers are the whole point of the response: they are how the actual
    transactions get fetched. Parsed rather than followed as raw URLs, because
    the SDK builds its own request from an account id and parameters, and
    handing it a host out of a payload would let a response choose what this
    adapter talks to.

    A page whose range cannot be read is skipped and the rest are kept. Losing
    one page of a recovery pass is bad; losing all of them because one was
    malformed is worse.
    """
    from urllib.parse import parse_qs, urlparse

    ranges: list[tuple[str, str]] = []
    for url in index.get("pages") or []:
        if not isinstance(url, str):
            continue
        query = parse_qs(urlparse(url).query)
        first = query.get("from", [""])[0]
        last = query.get("to", [""])[0]
        if first and last:
            ranges.append((first, last))
    return ranges


def _transactions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """The transaction entries in a list response.

    OANDA returns them under ``transactions`` on the ranged endpoint and under
    ``lastTransactionID`` alone when there are none. Anything that is not a
    mapping is skipped rather than allowed to raise: one malformed entry must
    not cost the rest of a recovery pass.
    """
    raw = payload.get("transactions")
    if not isinstance(raw, list):
        return []
    return [entry for entry in raw if isinstance(entry, dict)]


def _venue_time(payload: dict[str, Any]) -> datetime | None:
    """The venue's own timestamp for a response, if it carries one.

    Read from the payload rather than from a local clock wherever it exists: the
    two disagree by however far this machine's clock has drifted, and a fill
    stamped with local time lands in the wrong bar.

    ``None`` rather than an exception when there is none, because "there is
    none" is the *normal* case for several v20 endpoints and not an error. The
    account-summary and open-positions responses carry `account` / `positions`
    and `lastTransactionID`, and no timestamp at all — raising here made both
    methods fail on every call against the real API while passing against fakes
    that had been written with a `time` field.

    Order responses are the ones that genuinely carry a time, on the transaction
    they created, and those keep it.
    """
    for key in ("time", "createTime"):
        value = payload.get(key)
        if value:
            return parse_iso(str(value))
    for container in ("orderCreateTransaction", "orderFillTransaction"):
        value = payload.get(container, {}).get("time")
        if value:
            return parse_iso(str(value))
    return None

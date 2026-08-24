"""Alpaca adapter: the US equities broker.

Equities differ from FX in ways that matter here rather than upstream, so they
are absorbed at this boundary:

**Shares are whole and positions are netted.** Alpaca reports one position per
symbol with a signed quantity, so there is no hedging and no per-position id.
The reconciler already falls back to matching on symbol when a broker reports no
position id, which is exactly this case.

**Short selling needs a locate and can be refused.** A short that OANDA would
fill without comment can be rejected here because no borrow was available. That
arrives as a rejection, not a fill, and it must not be retried — the borrow will
not appear because we asked twice.

**Extended-hours orders are refused rather than quietly routed.** An order sent
outside regular hours either sits until the open or fills in a book several
times wider than the one it was sized against. This adapter marks orders
regular-hours-only and lets the calendar decide when to send them.

**Trading is halted per symbol, without warning.** A halt is not an outage: the
venue is up and this instrument is not tradable. It surfaces as a rejection with
its own reason so a halted symbol does not look like a broken connection.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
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
from apex.domain.instrument import Instrument, InstrumentRegistry, equity
from apex.domain.money import Money
from apex.domain.order import Fill, OrderAck, OrderRequest, OrderState, Position
from apex.domain.types import Direction, OrderSide, OrderStatus, OrderType, Timeframe
from apex.errors import (
    BrokerAuthError,
    BrokerConnectionError,
    BrokerConstraintError,
    BrokerError,
    DataUnavailableError,
    OrderRejectedError,
)
from apex.infra.logging import get_logger
from apex.ports.broker import QuantityGrid
from apex.ports.clock import Clock
from apex.timeutil import ensure_utc, parse_iso

__all__ = ["AlpacaBroker"]

log = get_logger(__name__)

_ORDER_PAGE = 500
"""Alpaca's documented maximum for one page of orders. The default is 50."""

_STATUS: dict[str, OrderStatus] = {
    "new": OrderStatus.SUBMITTED,
    "accepted": OrderStatus.SUBMITTED,
    "pending_new": OrderStatus.PENDING,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "expired": OrderStatus.EXPIRED,
    "rejected": OrderStatus.REJECTED,
}


def _submitted_at(order: Any) -> datetime | None:
    """When Alpaca says it received an order, for paging on."""
    raw = getattr(order, "submitted_at", None)
    return ensure_utc(raw, field="order.submitted_at") if raw is not None else None


class AlpacaBroker:
    """Alpaca, satisfying :class:`~apex.ports.broker.BrokerPort`.

    Args:
        api_key / api_secret: Credentials. Never logged.
        registry: Known contracts. Tickers the screener discovered but the
            registry has not seen are built with the standard US equity
            specification, which is genuinely uniform — one cent, one share.
        paper: Point at the paper endpoint. Defaults to ``True``, so a
            misconfigured adapter reaches paper rather than a funded account.
        clock: Used to bound a bar request. Alpaca defaults an omitted ``start``
            to the beginning of the current day, so a window has to be asked
            for explicitly or the answer is however much of today has happened.
    """

    name = "alpaca"

    def __init__(
        self,
        *,
        api_key: str,
        api_secret: str,
        registry: InstrumentRegistry,
        clock: Clock,
        paper: bool = True,
        client: Any | None = None,
        data_client: Any | None = None,
    ) -> None:
        self._key = api_key
        self._secret = api_secret
        self.registry = registry
        self.clock = clock
        self.paper = paper
        self._client = client
        self._data = data_client
        self._connected = client is not None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def trading(self) -> Any:
        """The trading client, or a clear error.

        Every call goes through here so that "not connected" is one message in
        one place rather than an AttributeError from whichever SDK method
        happened to be called first.
        """
        if self._client is None:
            raise BrokerConnectionError("Alpaca client is not connected")
        return self._client

    @property
    def data(self) -> Any:
        if self._data is None:
            raise BrokerConnectionError("Alpaca data client is not connected")
        return self._data

    # ── Lifecycle ───────────────────────────────────────────────────────────

    async def connect(self) -> None:
        if self._client is None:
            self._client, self._data = self._build_clients()
        await self.account()
        self._connected = True
        log.info("broker_connected", broker=self.name, paper=self.paper)

    def _build_clients(self) -> tuple[Any, Any]:
        try:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.trading.client import TradingClient
        except ImportError as error:  # pragma: no cover - depends on extras
            raise BrokerError(
                "the Alpaca SDK is not installed. Install the 'brokers' extra: "
                "uv sync --extra brokers"
            ) from error
        return (
            TradingClient(self._key, self._secret, paper=self.paper),
            StockHistoricalDataClient(self._key, self._secret),
        )

    async def close(self) -> None:
        self._connected = False

    async def _call(self, function: Any, *args: Any, what: str, **kwargs: Any) -> Any:
        """Run one SDK call off the event loop, with its errors translated.

        The SDK is synchronous. A blocking HTTP call on the loop stalls every
        other engine in the process, and presents as latency rather than error.
        """

        async def send() -> Any:
            try:
                return await asyncio.to_thread(function, *args, **kwargs)
            except Exception as error:
                raise self._translate(error, what) from error

        return await with_retries(send, what=f"alpaca.{what}")

    @staticmethod
    def _translate(error: Exception, what: str) -> BrokerError:
        status = getattr(error, "status_code", None)
        message = str(error).lower()

        if status in (401, 403):
            return BrokerAuthError(f"Alpaca rejected the credentials on {what}")
        if status in (429, 500, 502, 503, 504) or isinstance(
            error, TimeoutError | ConnectionError
        ):
            return connection_failure("Alpaca", error)
        if "halt" in message:
            # A halt is not an outage. Retrying would hammer a venue that is
            # working perfectly and has decided this symbol is not tradable.
            return BrokerConstraintError(f"Alpaca reports trading halted: {error}")
        if "insufficient" in message or "not shortable" in message or "borrow" in message:
            return BrokerConstraintError(f"Alpaca refused the order: {error}")
        if status == 422 or status == 400:
            return OrderRejectedError(f"Alpaca rejected {what}: {error}")
        return BrokerError(f"Alpaca {what} failed: {type(error).__name__}: {error}")

    # ── State ───────────────────────────────────────────────────────────────

    async def account(self) -> AccountSnapshot:
        raw = await self._call(self.trading.get_account, what="account")
        currency = str(getattr(raw, "currency", "USD") or "USD")
        equity_value = require_decimal(getattr(raw, "equity", None), field="equity")
        cash = require_decimal(getattr(raw, "cash", None), field="cash")
        buying_power = optional_decimal(
            getattr(raw, "buying_power", None), field="buying_power"
        )
        maintenance = optional_decimal(
            getattr(raw, "maintenance_margin", None), field="maintenance_margin"
        )
        if buying_power is None or maintenance is None:
            raise BrokerError(
                "Alpaca account is missing margin figures; reporting zero would "
                "read as 'no margin in use'"
            )
        return AccountSnapshot(
            account_id=str(getattr(raw, "account_number", "") or "alpaca"),
            currency=currency,
            balance=Money(cash, currency),
            equity=Money(equity_value, currency),
            margin_used=Money(maintenance, currency),
            margin_available=Money(buying_power, currency),
            as_of=_venue_time(raw),
            open_position_count=0,
        )

    async def instruments(self) -> list[Instrument]:
        raw = await self._call(self.trading.get_all_assets, what="instruments")
        found: list[Instrument] = []
        for asset in raw or []:
            symbol = str(getattr(asset, "symbol", ""))
            if not symbol or not getattr(asset, "tradable", False):
                continue
            known = self.registry.find(symbol)
            found.append(
                known
                if known is not None
                # US equities genuinely share one specification — one cent, one
                # share — so building it here is a fact rather than a guess. The
                # shortable flag is the part that varies, and it comes from the
                # venue rather than being assumed.
                else equity(symbol, shortable=bool(getattr(asset, "shortable", False)))
            )
        return found

    async def quantity_grid(self, instrument: Instrument) -> QuantityGrid:
        """The registry's own grid. This venue deals in the units it states."""
        return QuantityGrid(
            minimum=instrument.min_quantity,
            step=instrument.quantity_step,
            maximum=instrument.max_quantity,
        )

    async def positions(self) -> list[Position]:
        raw = await self._call(self.trading.get_all_positions, what="positions")
        if raw is None:
            raise BrokerError(
                "Alpaca returned nothing for positions; that is not an empty "
                "position list and must not be read as one"
            )
        found: list[Position] = []
        for entry in raw:
            symbol = str(getattr(entry, "symbol", ""))
            quantity = require_decimal(getattr(entry, "qty", None), field="qty")
            instrument = self.registry.find(symbol) or equity(symbol)
            found.append(
                Position(
                    position_id=symbol,
                    instrument=instrument,
                    direction=Direction.LONG if quantity > 0 else Direction.SHORT,
                    quantity=abs(quantity),
                    entry_price=require_decimal(
                        getattr(entry, "avg_entry_price", None), field="avg_entry_price"
                    ),
                    opened_at=_venue_time(entry),
                    # Netted: one position per symbol, so the symbol is the id.
                    # The reconciler already falls back to symbol matching where
                    # a venue reports no position id, which is this case.
                    broker_position_id=symbol,
                )
            )
        return found

    # ── Orders ──────────────────────────────────────────────────────────────

    async def submit(self, order: OrderRequest) -> OrderAck:
        from alpaca.trading.enums import OrderSide as AlpacaSide
        from alpaca.trading.enums import TimeInForce as AlpacaTif
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

        if not order.client_order_id:
            raise OrderRejectedError(
                "an order without a client order id cannot be retried safely"
            )
        if order.quantity != order.quantity.to_integral_value():
            raise BrokerConstraintError(
                f"Alpaca trades whole shares; {order.quantity} is fractional. The "
                "risk manager rounds down to the contract step, so this means the "
                "instrument was registered with the wrong quantity step."
            )

        common = {
            "symbol": order.instrument.symbol,
            "qty": int(order.quantity),
            "side": AlpacaSide.BUY if order.side is OrderSide.BUY else AlpacaSide.SELL,
            "time_in_force": AlpacaTif.DAY,
            "client_order_id": order.client_order_id,
            # Never route outside regular hours. An extended-hours order either
            # rests until the open or fills in a book several times wider than
            # the one the position was sized against.
            "extended_hours": False,
        }
        request = (
            LimitOrderRequest(**common, limit_price=float(order.limit_price))
            if order.order_type is OrderType.LIMIT and order.limit_price is not None
            else MarketOrderRequest(**common)
        )

        raw = await self._call(self.trading.submit_order, request, what="submit")
        status = _STATUS.get(str(getattr(raw, "status", "")).lower(), OrderStatus.SUBMITTED)
        if status is OrderStatus.REJECTED:
            raise OrderRejectedError(
                f"Alpaca rejected {order.instrument.symbol}: "
                f"{getattr(raw, 'reason', 'unspecified')}"
            )
        return OrderAck(
            broker_order_id=str(getattr(raw, "id", "")),
            client_order_id=order.client_order_id,
            status=status,
            submitted_at=_venue_time(raw),
        )

    async def find_order(self, client_order_id: str) -> OrderState | None:
        try:
            raw = await self._call(
                self.trading.get_order_by_client_id, client_order_id, what="find_order"
            )
        except BrokerError:
            return None
        if raw is None:
            return None
        return OrderState(
            broker_order_id=str(getattr(raw, "id", "")),
            client_order_id=client_order_id,
            status=_STATUS.get(str(getattr(raw, "status", "")).lower(), OrderStatus.SUBMITTED),
            filled_quantity=optional_decimal(
                getattr(raw, "filled_qty", None), field="filled_qty"
            )
            or Decimal(0),
            average_price=optional_decimal(
                getattr(raw, "filled_avg_price", None), field="filled_avg_price"
            ),
        )

    async def cancel(self, broker_order_id: str) -> bool:
        try:
            await self._call(
                self.trading.cancel_order_by_id, broker_order_id, what="cancel"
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
        """Not supported as an amendment.

        Alpaca attaches stops to bracket *orders*, not to positions, so moving
        one means cancelling and replacing the protective order. Returning
        ``False`` rather than raising lets the trade manager log a failed
        adjustment and try again next cycle — the position keeps the stop it
        already has, which is the safe outcome.
        """
        del position_id, stop_loss, take_profit
        log.warning("alpaca_stop_amendment_unsupported")
        return False

    async def close_position(
        self, position_id: str, *, quantity: Decimal | None = None
    ) -> OrderAck:
        """Close a position, whole or in part.

        A partial close sends a share count rather than a percentage: percentages
        round at the venue, and a rounding that leaves one share behind turns a
        closed position into an open one nobody is managing.
        """
        options = None
        if quantity is not None:
            from alpaca.trading.requests import ClosePositionRequest

            options = ClosePositionRequest(qty=str(int(quantity)))
        raw = await self._call(
            self.trading.close_position,
            position_id,
            options,
            what="close_position",
        )
        return OrderAck(
            broker_order_id=str(getattr(raw, "id", "")),
            client_order_id=f"close-{position_id}",
            status=OrderStatus.SUBMITTED,
            submitted_at=_venue_time(raw),
        )

    async def fills_since(self, moment: datetime) -> list[Fill]:
        """Executions at or after ``moment``, from the account activity feed.

        Read from closed orders rather than from the activity feed, because
        that is what this SDK exposes and because an order carries the client
        order id — the identifier that makes a recovered execution traceable back
        to the decision that caused it.

        Only the filled quantity is reported. An order that was cancelled after
        a partial fill still moved real shares, and reading ``qty`` rather than
        ``filled_qty`` would record a position larger than the one the venue
        actually opened.

        Equities net to one position per symbol, so there is no venue-side
        position id to match on. The symbol is used instead, which is what
        :meth:`positions` already does for the same reason.

        Transport failures return an empty list rather than raising. This feeds
        recovery, not a trading decision, and an engine that stopped because it
        could not read its own history would leave open positions unmanaged for
        the duration.
        """
        try:
            from alpaca.common.enums import Sort
            from alpaca.trading.enums import QueryOrderStatus
            from alpaca.trading.requests import GetOrdersRequest

            # `limit` defaults to 50 and `direction` to `desc`, so this asked
            # for the fifty *most recent* closed orders and silently dropped
            # everything before them — on the one path whose job is to be
            # complete. 500 is the documented maximum, ascending so that a
            # short page means the end rather than the middle, and paged on the
            # timestamp of the last order seen.
            orders = []
            cursor = moment
            while True:
                page = await self._call(
                    self.trading.get_orders,
                    GetOrdersRequest(
                        status=QueryOrderStatus.CLOSED,
                        after=cursor,
                        limit=_ORDER_PAGE,
                        direction=Sort.ASC,
                    ),
                    what="fills_since",
                )
                page = list(page or [])
                orders.extend(page)
                if len(page) < _ORDER_PAGE:
                    break
                advanced = _submitted_at(page[-1])
                if advanced is None or advanced <= cursor:
                    # Without a strictly later cursor the next request returns
                    # this page again. Stopping under-reports; looping never
                    # ends. The first is at least visible.
                    log.warning(
                        "fill_paging_stalled",
                        broker=self.name,
                        detail="a full page of closed orders carried no later "
                        "timestamp to page on; fills may be incomplete",
                    )
                    break
                cursor = advanced
        except Exception as error:
            log.warning("fills_unavailable", broker=self.name, error=str(error))
            return []

        fills: list[Fill] = []
        for entry in orders or []:
            fill = self._fill_from_order(entry)
            if fill is not None:
                fills.append(fill)
        return fills

    def _fill_from_order(self, entry: Any) -> Fill | None:
        """Translate one closed order into the execution it produced, or skip it.

        ``None`` rather than an exception for anything unusable — an order that
        was cancelled unfilled is the ordinary case here, not an error, and one
        malformed entry must not cost the whole recovery pass.
        """
        symbol = str(getattr(entry, "symbol", ""))
        instrument = self.registry.find(symbol)
        if instrument is None:
            log.warning("unknown_instrument_in_fills", symbol=symbol)
            return None

        quantity = optional_decimal(getattr(entry, "filled_qty", None), field="filled_qty")
        price = optional_decimal(
            getattr(entry, "filled_avg_price", None), field="filled_avg_price"
        )
        if quantity is None or price is None or quantity <= 0 or price <= 0:
            # Cancelled or expired without trading. Nothing happened, so there is
            # nothing to record.
            return None
        filled_at = getattr(entry, "filled_at", None)
        if filled_at is None:
            log.warning("fill_without_timestamp", order=str(getattr(entry, "id", "")))
            return None

        side = str(getattr(entry, "side", "")).lower()
        return Fill(
            order_id=str(getattr(entry, "id", "")),
            client_order_id=str(getattr(entry, "client_order_id", "") or ""),
            instrument=instrument,
            # `sell_short` is a sell. Reading only for equality with "sell"
            # would classify every short entry as a buy and pair it with the
            # wrong position.
            side=OrderSide.SELL if side.startswith("sell") else OrderSide.BUY,
            quantity=quantity,
            price=price,
            timestamp=ensure_utc(filled_at, field="filled_at"),
            # Alpaca's headline equities commission is zero, and the fees it does
            # charge arrive as separate activity types rather than on the fill.
            # Reporting zero here would state a fact we have not been told.
            commission=None,
            broker_trade_id=symbol,
        )

    # ── Market data ─────────────────────────────────────────────────────────

    async def recent(
        self, instrument: Instrument, timeframe: Timeframe, count: int
    ) -> BarSeries:
        raw = await self._call(
            self.data.get_stock_bars,
            self._bar_request(instrument, timeframe, count),
            what="bars",
        )
        return self._series_from(raw, instrument, timeframe, count)

    def _bar_request(
        self, instrument: Instrument, timeframe: Timeframe, count: int
    ) -> Any:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        units = {
            Timeframe.M1: TimeFrame(1, TimeFrameUnit.Minute),
            Timeframe.M5: TimeFrame(5, TimeFrameUnit.Minute),
            Timeframe.M15: TimeFrame(15, TimeFrameUnit.Minute),
            Timeframe.M30: TimeFrame(30, TimeFrameUnit.Minute),
            Timeframe.H1: TimeFrame(1, TimeFrameUnit.Hour),
            Timeframe.H4: TimeFrame(4, TimeFrameUnit.Hour),
            Timeframe.D1: TimeFrame(1, TimeFrameUnit.Day),
        }
        unit = units.get(timeframe)
        if unit is None:
            raise DataUnavailableError(f"Alpaca has no timeframe for {timeframe}")
        return StockBarsRequest(
            symbol_or_symbols=instrument.symbol,
            timeframe=unit,
            limit=count,
            start=self._window_start(timeframe, count),
        )

    def _window_start(self, timeframe: Timeframe, count: int) -> datetime:
        """How far back to ask, so that ``count`` bars can actually come back.

        Alpaca defaults an omitted ``start`` to *the beginning of the current
        day*. Asking for 300 hourly bars an hour after the open therefore
        returned one bar — no error, no warning, just a short series that every
        indicator downstream computed on regardless. So the window is stated.

        The span is deliberately generous. A trading day is six and a half
        hours, not twenty-four, and the calendar has weekends and holidays in
        it; asking for exactly ``count`` intervals of wall-clock time would
        under-fetch by roughly a factor of three on intraday timeframes. Over-
        fetching costs one request's bandwidth and is trimmed by ``limit`` and
        by the slice in :meth:`_series_from`. Under-fetching is silent.
        """
        # Intraday bars only exist during the session, so an hour of wall clock
        # is worth well under an hour of bars. Daily bars only exist on trading
        # days, ~252 of 365. Both are covered by asking for calendar time worth
        # several times the nominal span.
        slack = 2 if timeframe is Timeframe.D1 else 5
        span = timeframe.duration * count * slack
        # A floor, because a small `count` on a Monday morning would otherwise
        # ask for a window that lands inside the weekend and comes back empty.
        return self.clock.now() - max(span, timedelta(days=7))

    def _series_from(
        self, raw: Any, instrument: Instrument, timeframe: Timeframe, count: int
    ) -> BarSeries:
        entries = (getattr(raw, "data", {}) or {}).get(instrument.symbol, [])
        bars = [
            Bar(
                timestamp=ensure_utc(entry.timestamp, field="bar.timestamp"),
                timeframe=timeframe,
                open=require_decimal(entry.open, field="bar.open"),
                high=require_decimal(entry.high, field="bar.high"),
                low=require_decimal(entry.low, field="bar.low"),
                close=require_decimal(entry.close, field="bar.close"),
                volume=optional_decimal(entry.volume, field="bar.volume") or Decimal(0),
            )
            for entry in entries
        ]
        return BarSeries(instrument.symbol, timeframe, bars[-count:])

    async def history(
        self, instrument: Instrument, timeframe: Timeframe, start: datetime, end: datetime
    ) -> BarSeries:
        del start, end
        return await self.recent(instrument, timeframe, 5000)

    async def quote(self, instrument: Instrument) -> Quote:
        from alpaca.data.requests import StockLatestQuoteRequest

        raw = await self._call(
            self.data.get_stock_latest_quote,
            StockLatestQuoteRequest(symbol_or_symbols=instrument.symbol),
            what="quote",
        )
        entry = (raw or {}).get(instrument.symbol)
        if entry is None:
            raise DataUnavailableError(f"Alpaca returned no quote for {instrument.symbol}")
        return Quote(
            symbol=instrument.symbol,
            timestamp=ensure_utc(entry.timestamp, field="quote.timestamp"),
            bid=require_decimal(entry.bid_price, field="bid"),
            ask=require_decimal(entry.ask_price, field="ask"),
        )

    async def latest_bar_time(
        self, instrument: Instrument, timeframe: Timeframe
    ) -> datetime | None:
        series = await self.recent(instrument, timeframe, 1)
        return series.last.timestamp if series else None


def _venue_time(raw: Any) -> datetime:
    """The venue's own timestamp for an object.

    Read from the payload rather than a local clock: the two disagree by however
    far this machine has drifted, and a fill stamped locally lands in the wrong
    bar.

    Raises:
        BrokerError: if none of the usual fields carries one.
    """
    for attribute in ("timestamp", "created_at", "submitted_at", "updated_at"):
        value = getattr(raw, attribute, None)
        if isinstance(value, datetime):
            return ensure_utc(value, field=attribute)
        if isinstance(value, str) and value:
            return parse_iso(value, field=attribute)
    raise BrokerError(
        "Alpaca response carried no timestamp; using local time would place a "
        "real trade at an instant the venue never reported"
    )

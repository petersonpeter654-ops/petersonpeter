"""MetaTrader 5 adapter: the crypto broker (Exness).

The most awkward of the three, for reasons that are all structural rather than
incidental:

**MT5 sizes in lots, the domain sizes in units.** A lot is 100,000 currency
units on FX and whatever the symbol says on crypto. That conversion lives here
and nowhere else — a lot reaching the risk manager would mean position sizing
had to know which broker it was sizing for, and a position read back in lots and
stored as units is understated by five orders of magnitude with every risk check
still passing.

**The library is a global singleton with no client object.** ``mt5.initialize()``
mutates process state; two adapters in one process share it. That is a fact
about the library, not a design choice, and it is why this adapter refuses to
initialise twice.

**Everything is synchronous and Windows-only.** Every call is offloaded to a
thread. The module cannot even be imported on Linux, so it is imported lazily
and the rest of the system builds and tests without it.

**Errors arrive as return codes, not exceptions.** ``order_send`` returns a
result object with a ``retcode``; a failure is a value, not a raise. Code that
assumed exceptions would treat every rejection as a success.

**Symbols are named differently on every account.** The domain says
``EUR_USD``; Exness says ``EURUSD``, or ``EURUSDm``, or ``EURUSD.raw``, and which
one it says depends on the account type rather than the broker. The mapping is
built at connect time from what the terminal actually publishes — see
:mod:`apex.adapters.brokers.symbols` — and every mapped symbol has its base and
quote currency checked against the instrument's before it is traded.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from apex.adapters.brokers.base import (
    lots_to_units,
    optional_decimal,
    require_decimal,
    units_to_lots,
    with_retries,
)
from apex.adapters.brokers.mt5_bridge import BridgeAddress, connect_bridge
from apex.adapters.brokers.symbols import SymbolMap
from apex.domain.account import AccountSnapshot
from apex.domain.bar import Bar, BarSeries, Quote
from apex.domain.instrument import Instrument, InstrumentRegistry
from apex.domain.money import Money
from apex.domain.order import Fill, OrderAck, OrderRequest, OrderState, Position
from apex.domain.types import AssetClass, Direction, OrderSide, OrderStatus, OrderType, Timeframe
from apex.errors import (
    BrokerAuthError,
    BrokerConnectionError,
    BrokerConstraintError,
    BrokerError,
    DataUnavailableError,
    OrderRejectedError,
    SymbolResolutionError,
)
from apex.infra.logging import get_logger
from apex.ports.broker import QuantityGrid
from apex.ports.clock import Clock
from apex.timeutil import from_timestamp

__all__ = ["Mt5Broker"]

log = get_logger(__name__)

RETCODE_DONE = 10009
"""``TRADE_RETCODE_DONE``. Anything else is a refusal dressed as a return value."""

RETCODE_MESSAGES: dict[int, str] = {
    10004: "requote — the price moved between the quote and the order",
    10006: "rejected by the dealer",
    10013: "invalid request",
    10014: "invalid volume for this symbol",
    10015: "invalid price",
    10016: "invalid stop level: the stop is closer to price than the symbol allows",
    10018: "market is closed",
    10019: "insufficient funds",
    10027: "algorithmic trading is disabled in the terminal",
    10031: "no connection to the trade server",
}

@dataclass(frozen=True, slots=True)
class _SymbolSpec:
    """What ``symbol_info`` says about one symbol's contract and volume grid.

    Volumes are in *lots* here, exactly as MT5 reports them. Conversion to units
    happens at the boundary, once, so nothing downstream has to remember which
    of the two a number is in.
    """

    contract_size: Decimal
    lot_step: Decimal
    min_lots: Decimal
    max_lots: Decimal | None


TRADE_MODE_DEMO = 0
TRADE_MODE_CONTEST = 1
TRADE_MODE_REAL = 2
"""``ACCOUNT_TRADE_MODE_*``. The only authoritative answer to 'is this real money'.

Everywhere else in this system that question is answered by configuration, which
is a statement of intent. Here the account itself answers it, and the two are
compared. A server name is a string an operator typed; ``trade_mode`` is what the
venue believes about the account the credentials opened.
"""

_TRADE_MODE_NAMES: dict[int, str] = {
    TRADE_MODE_DEMO: "demo",
    TRADE_MODE_CONTEST: "contest",
    TRADE_MODE_REAL: "real",
}

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
"""Lower bound for "every deal this account has". Inside the 32-bit range."""

HISTORY_HORIZON = datetime(2038, 1, 1, tzinfo=UTC)
"""Upper bound for a deal-history query.

A fixed far-future instant rather than "now". MT5 filters history on the
*server's* clock, which sits on a broker-chosen offset from UTC that the API
does not publish, so a bound computed from our own clock can land before the
server believes the present is — silently truncating the most recent deals,
which are precisely the ones being looked for.

**Far future, but not past 2038.** MT5's history bounds are a 32-bit ``time_t``.
An upper bound beyond 2038-01-19 does not raise and does not warn: it returns an
empty result with ``last_error`` reporting success, which reads exactly like an
account that has never traded. Measured against a live terminal — 2038 returns
the deals, 2039 returns nothing — because the previous value here was 2100, and
with it every fill lookup in this adapter came back empty.
"""

_TRANSIENT_RETCODES = frozenset({10004, 10031})
"""Worth retrying. A requote and a dropped connection are both momentary.

Everything else — invalid volume, insufficient funds, market closed — is a
decision the venue has made, and asking again produces the same answer while
burning the window in which it could have been handled.
"""


class Mt5Broker:
    """MetaTrader 5, satisfying :class:`~apex.ports.broker.BrokerPort`.

    Args:
        login: Trading account number.
        password: Account password. Never logged.
        server: Broker server name, e.g. ``"Exness-MT5Trial"``. On MT5 this is
            the *only* thing separating a demo account from a live one — there is
            no separate endpoint and no practice flag the library understands.
        registry: Contract specifications.
        clock: Used only where MT5 publishes no instant of its own — account
            state and the result of ``order_send``. Deals carry their own time
            and keep it, which is what matters for cost attribution.
        symbols: The canonical symbols this engine will trade, resolved against
            the venue at connect time. Defaults to the whole registry, which is
            fine for a first look but means an account missing silver refuses to
            start an engine that only trades majors.
        symbol_suffix: The account-type suffix, e.g. ``"m"`` or ``".raw"``.
            Setting it switches off inference, which is what a live deployment
            should do.
        symbol_overrides: Canonical → venue names for anything no rule produces.
        expect_demo_account: What the trading mode says this account should be.
            Checked against what the account reports at connect time. ``None``
            skips the check, which is for tests and for nothing else.
        terminal_path: Optional path to ``terminal64.exe``.
        bridge: Where an ``mt5linux`` server is listening, for a terminal running
            under Wine on a Linux host. ``None`` uses the vendor package
            directly, which is what a Windows host does. See
            :mod:`~apex.adapters.brokers.mt5_bridge` — the bridge is a transport
            and changes nothing else, including which account is being traded.
        module: Injected for testing. The real module is a process-wide
            singleton, so tests cannot use it and must substitute a double.
    """

    name = "mt5"

    def __init__(
        self,
        *,
        login: int,
        password: str,
        server: str,
        registry: InstrumentRegistry,
        clock: Clock,
        symbols: Sequence[str] | None = None,
        symbol_suffix: str | None = None,
        symbol_overrides: Mapping[str, str] | None = None,
        expect_demo_account: bool | None = None,
        terminal_path: str | None = None,
        bridge: BridgeAddress | None = None,
        module: Any | None = None,
    ) -> None:
        self.login = login
        self._password = password
        self.server = server
        self.registry = registry
        self.clock = clock
        self.terminal_path = terminal_path
        self.bridge = bridge
        self._symbols = tuple(symbols) if symbols is not None else None
        self._symbol_suffix = symbol_suffix
        self._symbol_overrides = dict(symbol_overrides or {})
        self._expect_demo_account = expect_demo_account
        self._account_currency = ""
        """Cached from the account. Commission and swap are charged in it."""
        self._symbol_map: SymbolMap | None = None
        self._mt5 = module
        self._connected = module is not None
        self._specs: dict[str, _SymbolSpec] = {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def symbols(self) -> SymbolMap:
        """The resolved symbol map.

        Raises:
            SymbolResolutionError: before :meth:`refresh_symbols` has run. There
                is deliberately no fallback to canonical names: those are names
                this venue has been shown not to publish, and sending one is a
                certain rejection dressed as a broker fault.
        """
        if self._symbol_map is None:
            raise SymbolResolutionError(
                "MT5 symbols have not been resolved yet; connect() builds the map "
                "from what the terminal publishes"
            )
        return self._symbol_map

    @property
    def mt5(self) -> Any:
        if self._mt5 is None:
            raise BrokerConnectionError("MetaTrader 5 is not initialised")
        return self._mt5

    # ── Lifecycle ───────────────────────────────────────────────────────────

    async def connect(self) -> None:
        """Initialise the terminal and log in.

        Raises:
            BrokerConnectionError: if the terminal cannot be reached. MT5 needs a
                running terminal application; there is no headless mode, and a
                terminal that is closed looks exactly like bad credentials
                unless the error code is read.
            BrokerAuthError: if the credentials or server are wrong.
        """
        if self._mt5 is None:
            self._mt5 = self._load_module()
        if self._connected:
            # The library is a process-wide singleton. Initialising twice
            # silently rebinds the first adapter's session to the second's
            # account, which is a genuinely dangerous outcome on a machine
            # running more than one.
            raise BrokerError(
                "this MT5 adapter is already connected. The library is a "
                "process-wide singleton, so a second initialise would rebind the "
                "first session to a different account."
            )

        options: dict[str, Any] = {"login": self.login, "password": self._password,
                                   "server": self.server}
        if self.terminal_path:
            options["path"] = self.terminal_path

        ok = await asyncio.to_thread(lambda: self.mt5.initialize(**options))
        if not ok:
            code, message = await asyncio.to_thread(self.mt5.last_error)
            if code in (-6, -2):
                raise BrokerAuthError(
                    f"MT5 refused the login for account {self.login} on "
                    f"{self.server} (code {code})"
                )
            raise BrokerConnectionError(
                f"MT5 terminal could not be initialised (code {code}: {message}). "
                "The terminal application must be running; there is no headless mode."
            )
        self._connected = True
        log.info("broker_connected", broker=self.name, server=self.server)
        # Before anything else, including the symbol map. If this is the wrong
        # account there is nothing worth resolving against it.
        await self.verify_account_mode()
        await self.refresh_symbols()

    async def verify_account_mode(self) -> int | None:
        """Check the account is the kind of account the config said it was.

        MT5 is the one venue where demo and live are not different endpoints —
        they are different servers, named by a string an operator typed into an
        environment variable. A typo there is not caught by anything: the login
        succeeds, the terminal connects, and the only difference is whose money
        moves.

        So the account is asked directly. ``ACCOUNT_TRADE_MODE_REAL`` on a run
        that declared itself demo stops the process before a symbol is resolved,
        let alone an order sent.

        Returns:
            The reported trade mode, or ``None`` if the check was skipped or the
            field was not published.

        Raises:
            BrokerAuthError: if the account disagrees with the configuration.
                Not a connection error and not transient — retrying connects to
                the same wrong account.
        """
        if self._expect_demo_account is None:
            return None
        info = await self._call(self.mt5.account_info, what="account_info")
        reported = getattr(info, "trade_mode", None) if info is not None else None
        if reported is None:
            log.warning(
                "account_trade_mode_unreported",
                server=self.server,
                detail="cannot confirm this is a demo account; the server name is "
                "the only remaining evidence",
            )
            return None

        mode = int(reported)
        is_demo = mode in (TRADE_MODE_DEMO, TRADE_MODE_CONTEST)
        name = _TRADE_MODE_NAMES.get(mode, f"code {mode}")
        if is_demo != self._expect_demo_account:
            expected = "demo" if self._expect_demo_account else "live"
            raise BrokerAuthError(
                f"account {self.login} on {self.server} reports itself as a {name} "
                f"account, but the trading mode is {expected!r}. "
                + (
                    "This would trade real money on a run that every dashboard "
                    "reports as demo."
                    if not is_demo
                    else "The results would be recorded as live and mean nothing."
                )
            )
        log.info("account_mode_verified", server=self.server, trade_mode=name)
        return mode

    async def refresh_symbols(self) -> SymbolMap:
        """Build the canonical → venue symbol map from the terminal's catalogue.

        Called by :meth:`connect`, and separately by tests, which inject the
        module rather than connecting.

        Every requested symbol must resolve. Starting an engine with a partial
        map would give an engine that trades most of its universe and reports the
        rest as broker faults, one signal at a time.
        """
        published = await self._call(self.mt5.symbols_get, what="symbols_get")
        names = [str(getattr(symbol, "name", "")) for symbol in published or []]
        wanted = self._symbols if self._symbols is not None else self.registry.symbols()
        self._symbol_map = SymbolMap.resolve(
            canonical=wanted,
            published=names,
            suffix=self._symbol_suffix,
            overrides=self._symbol_overrides,
        )
        log.info(
            "symbols_resolved",
            broker=self.name,
            count=len(self._symbol_map),
            suffix=self._symbol_map.suffix,
        )
        return self._symbol_map

    def _load_module(self) -> Any:
        if self.bridge is not None:
            return connect_bridge(self.bridge)
        try:
            import MetaTrader5
        except ImportError as error:  # pragma: no cover - Windows only
            raise BrokerError(
                "MetaTrader5 is not installed. It is Windows-only, so this adapter "
                "needs either a Windows host, or a terminal running under Wine with "
                "a bridge in front of it — set broker.bridge in the config to reach "
                "one."
            ) from error
        return MetaTrader5

    async def close(self) -> None:
        if self._mt5 is not None and self._connected:
            await asyncio.to_thread(self.mt5.shutdown)
        self._connected = False

    async def _call(self, function: Any, *args: Any, what: str) -> Any:
        async def send() -> Any:
            try:
                return await asyncio.to_thread(function, *args)
            except Exception as error:
                raise BrokerError(f"MT5 {what} failed: {type(error).__name__}") from error

        return await with_retries(send, what=f"mt5.{what}")

    # ── Symbol specifications ───────────────────────────────────────────────

    async def _spec(self, instrument: Instrument) -> _SymbolSpec:
        """Contract size and volume grid for a symbol, cached.

        Fetched from the venue rather than assumed. Contract size varies by
        symbol on crypto — one BTC lot is not 100,000 of anything — and guessing
        it is precisely the error that sizes a position by a factor.

        This is also where the symbol map is *verified*. The venue reports each
        symbol's base and profit currency, and those are checked against the
        instrument's own before anything is traded. It is a cheap check with an
        expensive alternative: ``BTCUSD`` and ``BTCUSDT`` are one character apart
        and a map that resolved the second would otherwise trade happily,
        settling in a currency the account does not price risk in.
        """
        cached = self._specs.get(instrument.symbol)
        if cached is not None:
            return cached
        venue = self.symbols.to_venue(instrument.symbol)
        info = await self._call(self.mt5.symbol_info, venue, what="symbol_info")
        if info is None:
            raise BrokerConstraintError(
                f"{instrument.symbol} maps to {venue!r}, which this MT5 account "
                "does not report; it may need adding to Market Watch"
            )
        self._verify_currencies(instrument, venue, info)
        contract = require_decimal(
            getattr(info, "trade_contract_size", None), field="trade_contract_size"
        )
        step = require_decimal(getattr(info, "volume_step", None), field="volume_step")
        minimum = require_decimal(getattr(info, "volume_min", None), field="volume_min")
        # A ceiling of zero is MT5 for "no ceiling", and carrying it through as a
        # number would refuse every order for exceeding a maximum of nothing.
        maximum = optional_decimal(getattr(info, "volume_max", None), field="volume_max")
        spec = _SymbolSpec(
            contract_size=contract,
            lot_step=step,
            min_lots=minimum,
            max_lots=maximum if maximum and maximum > 0 else None,
        )
        self._specs[instrument.symbol] = spec
        return spec

    def _verify_currencies(self, instrument: Instrument, venue: str, info: Any) -> None:
        """Confirm the mapped symbol is the contract we think it is.

        Absent fields are reported, not treated as a mismatch — not every server
        build populates them, and refusing to trade over a missing string would
        be a worse failure than the one being guarded against. A *disagreement*
        is fatal.
        """
        base = str(getattr(info, "currency_base", "") or "").upper()
        quote = str(getattr(info, "currency_profit", "") or "").upper()
        if not base or not quote:
            log.warning(
                "symbol_currencies_unreported",
                symbol=instrument.symbol,
                venue=venue,
                detail="the mapping could not be cross-checked against the contract",
            )
            return
        expected_base = instrument.base_currency.upper()
        expected_quote = instrument.quote_currency.upper()
        if instrument.asset_class is AssetClass.STOCK:
            # A share has no base currency in the FX sense. MT5 reports a stock
            # CFD's `currency_base` as the MARGIN currency — AAPLm comes back
            # USD/USD — while the instrument calls its base the ticker. Checking
            # them against each other rejects every equity on the venue, which
            # is a false positive, not a caught mistake. The settlement currency
            # is the half that carries real risk of being wrong, and it is still
            # checked.
            if quote != expected_quote:
                raise SymbolResolutionError(
                    f"{instrument.symbol} maps to {venue!r}, which settles in "
                    f"{quote} rather than {expected_quote}. A share priced in "
                    "another currency is a different contract; set "
                    "broker.symbol_overrides rather than trading it."
                )
            return
        if base != expected_base or quote != expected_quote:
            raise SymbolResolutionError(
                f"{instrument.symbol} maps to {venue!r}, but that contract is "
                f"{base}/{quote} and not {expected_base}/{expected_quote}. This is "
                "a different instrument with a similar name; set "
                "broker.symbol_overrides rather than trading it."
            )

    # ── State ───────────────────────────────────────────────────────────────

    async def account(self) -> AccountSnapshot:
        """The account as the terminal currently holds it.

        ``as_of`` is this system's clock, not the venue's, because MT5 stamps
        account state with nothing — ``account_info()`` has no time field at
        all. So it records *when the figures were read*, which is the honest
        reading of an unstamped snapshot and exactly what an equity curve
        sampled on our own cycle needs. Nothing here is a claim about when the
        venue produced anything.
        """
        info = await self._call(self.mt5.account_info, what="account_info")
        if info is None:
            raise BrokerError("MT5 returned no account information")
        currency = str(getattr(info, "currency", "") or "")
        if not currency:
            raise BrokerError("MT5 account has no currency; its figures have no unit")
        used = optional_decimal(getattr(info, "margin", None), field="margin")
        free = optional_decimal(getattr(info, "margin_free", None), field="margin_free")
        if used is None or free is None:
            raise BrokerError(
                "MT5 account is missing margin figures; reporting zero would read "
                "as 'no margin in use'"
            )
        return AccountSnapshot(
            account_id=str(self.login),
            currency=currency,
            balance=Money(require_decimal(getattr(info, "balance", None), field="balance"),
                          currency),
            equity=Money(require_decimal(getattr(info, "equity", None), field="equity"),
                         currency),
            margin_used=Money(used, currency),
            margin_available=Money(free, currency),
            as_of=_venue_time(info) or self.clock.now(),
            open_position_count=0,
        )

    async def instruments(self) -> list[Instrument]:
        """The registry instruments this account can actually trade.

        Read through the symbol map rather than the registry directly: the venue
        publishes ``EURUSDm``, which the registry has never heard of, and a
        direct lookup would report an account carrying every major as carrying
        nothing.
        """
        symbols = await self._call(self.mt5.symbols_get, what="symbols_get")
        found: list[Instrument] = []
        for symbol in symbols or []:
            canonical = self.symbols.to_canonical(str(getattr(symbol, "name", "")))
            if canonical is None:
                continue
            instrument = self.registry.find(canonical)
            if instrument is not None:
                found.append(instrument)
        return found

    async def quantity_grid(self, instrument: Instrument) -> QuantityGrid:
        """The symbol's volume grid, in units.

        The registry states one unit on FX, which is OANDA's granularity and not
        this venue's: 0.01 lots of a 100,000 contract is 1,000 units, so an order
        for one unit rounds to zero lots and is refused, and an order for 12,345
        is quietly truncated to 12,000 on the way out. Read per symbol rather
        than assumed — the grid differs between symbols on one account, and by a
        factor on crypto, where a lot is not 100,000 of anything.
        """
        spec = await self._spec(instrument)
        return QuantityGrid(
            minimum=lots_to_units(spec.min_lots, contract_size=spec.contract_size),
            step=lots_to_units(spec.lot_step, contract_size=spec.contract_size),
            maximum=(
                lots_to_units(spec.max_lots, contract_size=spec.contract_size)
                if spec.max_lots is not None
                else None
            ),
        )

    async def positions(self) -> list[Position]:
        raw = await self._call(self.mt5.positions_get, what="positions_get")
        if raw is None:
            # MT5 returns None on error and an empty tuple when flat. Conflating
            # them would tell the reconciler the account is flat during an
            # outage, which is the one answer it must never be given wrongly.
            code, message = await asyncio.to_thread(self.mt5.last_error)
            raise BrokerError(
                f"MT5 could not report positions (code {code}: {message}). This is "
                "not the same as having none."
            )
        found: list[Position] = []
        for entry in raw:
            symbol = str(getattr(entry, "symbol", ""))
            canonical = self.symbols.to_canonical(symbol)
            instrument = self.registry.find(canonical) if canonical else None
            if instrument is None:
                # Skipped rather than fatal: an account may hold something this
                # engine does not manage — a manual trade, another engine's
                # symbol — and refusing to read any position because of one we
                # do not recognise would blind the reconciler to all of them.
                log.warning("unknown_instrument_in_positions", symbol=symbol)
                continue
            contract = (await self._spec(instrument)).contract_size
            lots = require_decimal(getattr(entry, "volume", None), field="volume")
            found.append(
                Position(
                    position_id=str(getattr(entry, "ticket", "")),
                    instrument=instrument,
                    # POSITION_TYPE_BUY is 0, SELL is 1.
                    direction=Direction.LONG
                    if int(getattr(entry, "type", 0)) == 0
                    else Direction.SHORT,
                    # Back into units. A position stored in lots understates size
                    # by the contract size, and every risk check would pass.
                    quantity=lots_to_units(lots, contract_size=contract),
                    entry_price=require_decimal(
                        getattr(entry, "price_open", None), field="price_open"
                    ),
                    opened_at=from_timestamp(int(getattr(entry, "time", 0) or 0)),
                    stop_loss=_positive_or_none(getattr(entry, "sl", 0)),
                    take_profit=_positive_or_none(getattr(entry, "tp", 0)),
                    broker_position_id=str(getattr(entry, "ticket", "")),
                    # MT5 knows nothing about strategies, so a position read
                    # back from it has no author — and a strategy that manages
                    # its own exit is inert without one. The comment is where
                    # our client order id was sent, and it is the only field on
                    # the position that survives the round trip, so it is what
                    # the engine matches on to recover authorship.
                    client_order_id=str(getattr(entry, "comment", "") or ""),
                )
            )
        return found

    # ── Orders ──────────────────────────────────────────────────────────────

    async def submit(self, order: OrderRequest) -> OrderAck:
        """Send an order, converting units to lots on the way.

        Raises:
            BrokerConstraintError: if the risk manager's size rounds down to
                zero lots. Sending zero would be rejected by the venue; refusing
                here says why, which is that the account is too small to take
                this trade at this stop distance.
            OrderRejectedError: on any non-successful return code.
        """
        spec = await self._spec(order.instrument)
        contract, step = spec.contract_size, spec.lot_step
        lots = units_to_lots(order.quantity, contract_size=contract, lot_step=step)
        if lots <= 0:
            raise BrokerConstraintError(
                f"{order.quantity} units of {order.instrument.symbol} rounds to zero "
                f"lots at a contract size of {contract} and a step of {step}"
            )

        request = {
            "action": self.mt5.TRADE_ACTION_DEAL
            if order.order_type is OrderType.MARKET
            else self.mt5.TRADE_ACTION_PENDING,
            "symbol": self.symbols.to_venue(order.instrument.symbol),
            "volume": float(lots),
            "type": self.mt5.ORDER_TYPE_BUY
            if order.side is OrderSide.BUY
            else self.mt5.ORDER_TYPE_SELL,
            "deviation": 20,
            # The comment field is the only place a client order id fits. It is
            # not enforced as unique by the venue, so idempotency here rests on
            # find_order() checking it before a retry rather than on the venue
            # refusing a duplicate.
            "comment": order.client_order_id[:31],
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }
        if order.stop_loss is not None:
            request["sl"] = float(order.stop_loss)
        if order.take_profit is not None:
            request["tp"] = float(order.take_profit)
        if order.order_type is OrderType.LIMIT and order.limit_price is not None:
            request["price"] = float(order.limit_price)

        result = await self._call(self.mt5.order_send, request, what="order_send")
        return self._ack_from(result, order)

    def _ack_from(self, result: Any, order: OrderRequest) -> OrderAck:
        """Turn a return code into an ack or an exception.

        MT5 signals failure by *returning* a code rather than raising, so code
        written for an exception-based SDK treats every rejection as a fill.
        """
        if result is None:
            raise BrokerError("MT5 order_send returned nothing")
        code = int(getattr(result, "retcode", 0))
        if code != RETCODE_DONE:
            detail = RETCODE_MESSAGES.get(code, f"return code {code}")
            error = OrderRejectedError(
                f"MT5 refused {order.instrument.symbol}: {detail}"
            )
            if code in _TRANSIENT_RETCODES:
                raise BrokerConnectionError(
                    f"MT5 {order.instrument.symbol}: {detail}"
                ) from error
            raise error
        return OrderAck(
            broker_order_id=str(getattr(result, "order", "")),
            client_order_id=order.client_order_id,
            status=OrderStatus.FILLED,
            # MT5's send result carries no timestamp — the deal it created
            # does, but fetching it means a second round-trip at the one moment
            # an order is in flight, which is a poor place to add a failure. So
            # this is when we were told, not when the venue acted; the fill
            # keeps the venue's own instant.
            submitted_at=_venue_time(result) or self.clock.now(),
        )

    async def find_order(self, client_order_id: str) -> OrderState | None:
        """Find an order by the id stored in its comment.

        The weakest link in this adapter, and worth being explicit about: MT5
        has no client order id field, so the comment is used and the venue does
        not enforce uniqueness on it. That makes this a *check before retrying*
        rather than a guarantee against duplication. An engine that retries a
        submission here must call this first and treat a match as a fill.

        Bounded by the same horizon as :meth:`fills_since` rather than by a
        bare integer. ``9_999_999_999`` was outside MT5's 32-bit ``time_t`` and
        raised on every call — so the check that stands between a retry and a
        duplicate order was itself the thing that failed.
        """
        deals = await self._call(
            self.mt5.history_deals_get,
            EPOCH,
            HISTORY_HORIZON,
            what="history_deals_get",
        )
        for deal in deals or []:
            if str(getattr(deal, "comment", "")) != client_order_id[:31]:
                continue
            return OrderState(
                broker_order_id=str(getattr(deal, "order", "")),
                client_order_id=client_order_id,
                status=OrderStatus.FILLED,
                filled_quantity=require_decimal(
                    getattr(deal, "volume", None), field="volume"
                ),
                average_price=optional_decimal(getattr(deal, "price", None), field="price"),
            )
        return None

    async def cancel(self, broker_order_id: str) -> bool:
        request = {
            "action": self.mt5.TRADE_ACTION_REMOVE,
            "order": int(broker_order_id),
        }
        result = await self._call(self.mt5.order_send, request, what="cancel")
        return result is not None and int(getattr(result, "retcode", 0)) == RETCODE_DONE

    async def modify_position(
        self,
        position_id: str,
        *,
        stop_loss: Decimal | None = None,
        take_profit: Decimal | None = None,
    ) -> bool:
        request: dict[str, Any] = {
            "action": self.mt5.TRADE_ACTION_SLTP,
            "position": int(position_id),
        }
        if stop_loss is not None:
            request["sl"] = float(stop_loss)
        if take_profit is not None:
            request["tp"] = float(take_profit)
        result = await self._call(self.mt5.order_send, request, what="modify_position")
        return result is not None and int(getattr(result, "retcode", 0)) == RETCODE_DONE

    async def close_position(
        self, position_id: str, *, quantity: Decimal | None = None
    ) -> OrderAck:
        """Close by sending an opposing deal.

        MT5 has no close operation: closing is opening the opposite side against
        the same ticket. Getting the direction backwards doubles the position
        rather than closing it, which is why the type is derived from the
        position's own rather than passed in.
        """
        positions = await self._call(
            self.mt5.positions_get, what="positions_get"
        )
        target = next(
            (p for p in positions or [] if str(getattr(p, "ticket", "")) == position_id),
            None,
        )
        if target is None:
            raise OrderRejectedError(f"MT5 has no open position {position_id}")

        volume = float(quantity) if quantity is not None else float(
            getattr(target, "volume", 0)
        )
        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": str(getattr(target, "symbol", "")),
            "volume": volume,
            "position": int(position_id),
            # The opposite of what is held. Derived, never supplied.
            "type": self.mt5.ORDER_TYPE_SELL
            if int(getattr(target, "type", 0)) == 0
            else self.mt5.ORDER_TYPE_BUY,
            "deviation": 20,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }
        result = await self._call(self.mt5.order_send, request, what="close_position")
        code = int(getattr(result, "retcode", 0)) if result is not None else 0
        if code != RETCODE_DONE:
            raise OrderRejectedError(
                f"MT5 could not close {position_id}: "
                f"{RETCODE_MESSAGES.get(code, f'return code {code}')}"
            )
        return OrderAck(
            broker_order_id=str(getattr(result, "order", "")),
            client_order_id=f"close-{position_id}",
            status=OrderStatus.FILLED,
            # MT5's send result carries no timestamp — the deal it created
            # does, but fetching it means a second round-trip at the one moment
            # an order is in flight, which is a poor place to add a failure. So
            # this is when we were told, not when the venue acted; the fill
            # keeps the venue's own instant.
            submitted_at=_venue_time(result) or self.clock.now(),
        )

    async def fills_since(self, moment: datetime) -> list[Fill]:
        """Executions at or after ``moment``, from the deal history.

        MT5 distinguishes orders, deals and positions. A *deal* is the execution
        — the thing that moved money — and its ``entry`` field says whether it
        opened or closed. Both are returned: an opening deal matches nothing and
        is recorded as evidence, and a closing deal is what produces a trade.

        ``position_id`` on a deal is the ticket of the position it belongs to,
        which is the same identifier :meth:`positions` reports. That is what
        makes a recovered execution matchable rather than guessed at by symbol —
        and it matters more here than elsewhere, because a hedging account can
        hold two positions in one symbol in opposite directions.

        Transport failures return an empty list rather than raising: this feeds
        recovery, not a trading decision, and an engine that stopped because it
        could not read its own history would leave open positions unmanaged.
        """
        try:
            deals = await self._call(
                self.mt5.history_deals_get,
                moment,
                HISTORY_HORIZON,
                what="history_deals_get",
            )
        except BrokerError as error:
            log.warning("fills_unavailable", broker=self.name, error=str(error))
            return []

        currency = await self._currency()
        fills: list[Fill] = []
        for deal in deals or []:
            fill = await self._fill_from_deal(deal, currency)
            if fill is not None:
                fills.append(fill)
        return fills

    async def _currency(self) -> str:
        """The currency MT5 charges commission and swap in, cached.

        Fetched rather than assumed. Costs are charged in the account's currency,
        which on an Exness account is frequently not the instrument's quote
        currency, and a guessed label attaches a real number to the wrong unit.
        """
        if not self._account_currency:
            self._account_currency = (await self.account()).currency
        return self._account_currency

    async def _fill_from_deal(self, deal: Any, currency: str) -> Fill | None:
        """Translate one deal, or skip it.

        Balance operations, credits and commissions arrive in the same history
        as trades and carry no symbol. They are skipped rather than allowed to
        raise: a deposit is not a fill, and one unusable entry must not cost the
        rest of a recovery pass.
        """
        symbol = str(getattr(deal, "symbol", ""))
        if not symbol:
            return None
        canonical = self.symbols.to_canonical(symbol)
        instrument = self.registry.find(canonical) if canonical else None
        if instrument is None:
            log.warning("unknown_instrument_in_fills", symbol=symbol)
            return None

        lots = optional_decimal(getattr(deal, "volume", None), field="volume")
        price = optional_decimal(getattr(deal, "price", None), field="price")
        if lots is None or price is None or lots <= 0 or price <= 0:
            return None

        # Read the specification rather than hoping it is already cached. A
        # recovery pass is precisely the case where it is not: a process that
        # has just started has placed no order and read no position for this
        # symbol, so a cache-only lookup drops every fill it exists to recover.
        # Still never guessed — a failed read skips the deal, because assuming
        # a contract size is the error that understates a position by five
        # orders of magnitude while every risk check still passes.
        try:
            contract = (await self._spec(instrument)).contract_size
        except (BrokerError, DataUnavailableError) as error:
            log.warning(
                "fill_without_contract_size",
                symbol=instrument.symbol,
                detail=f"deal skipped; the symbol specification could not be read: {error}",
            )
            return None

        commission = optional_decimal(getattr(deal, "commission", None), field="commission")
        swap = optional_decimal(getattr(deal, "swap", None), field="swap")
        charged = (commission or Decimal(0)) + (swap or Decimal(0))

        return Fill(
            order_id=str(getattr(deal, "order", "")),
            client_order_id=str(getattr(deal, "comment", "") or ""),
            instrument=instrument,
            # DEAL_TYPE_BUY is 0, SELL is 1.
            side=OrderSide.BUY if int(getattr(deal, "type", 0)) == 0 else OrderSide.SELL,
            quantity=lots_to_units(lots, contract_size=contract),
            price=price,
            timestamp=from_timestamp(int(getattr(deal, "time", 0) or 0)),
            commission=(
                None
                if charged == 0
                else Money(abs(charged), currency)
            ),
            broker_trade_id=str(getattr(deal, "position_id", "") or ""),
            # The deal's own ticket, which is unique per execution. The position
            # id above is not: MT5 reports the open and the close of one
            # position under the same one, and using it as the uniqueness key
            # discarded every closing deal as a duplicate of its own open.
            broker_fill_id=str(getattr(deal, "ticket", "") or ""),
        )

    # ── Market data ─────────────────────────────────────────────────────────

    async def recent(
        self, instrument: Instrument, timeframe: Timeframe, count: int
    ) -> BarSeries:
        """The last ``count`` completed bars.

        MT5's ``copy_rates_from_pos`` returns the forming bar at position 0, so
        the request starts at position 1. Starting at 0 would hand a strategy a
        bar whose high has not finished being made.
        """
        granularity = self._granularity(timeframe)
        rates = await self._call(
            self.mt5.copy_rates_from_pos,
            self.symbols.to_venue(instrument.symbol),
            granularity,
            1,
            count,
            what="copy_rates_from_pos",
        )
        if rates is None or len(rates) == 0:
            raise DataUnavailableError(
                f"MT5 returned no {timeframe} bars for {instrument.symbol}"
            )
        bars = [
            Bar(
                timestamp=from_timestamp(int(rate["time"])),
                timeframe=timeframe,
                open=require_decimal(rate["open"], field="open"),
                high=require_decimal(rate["high"], field="high"),
                low=require_decimal(rate["low"], field="low"),
                close=require_decimal(rate["close"], field="close"),
                volume=Decimal(int(rate["tick_volume"])),
            )
            for rate in rates
        ]
        return BarSeries(instrument.symbol, timeframe, bars)

    def _granularity(self, timeframe: Timeframe) -> Any:
        names = {
            Timeframe.M1: "TIMEFRAME_M1",
            Timeframe.M5: "TIMEFRAME_M5",
            Timeframe.M15: "TIMEFRAME_M15",
            Timeframe.M30: "TIMEFRAME_M30",
            Timeframe.H1: "TIMEFRAME_H1",
            Timeframe.H4: "TIMEFRAME_H4",
            Timeframe.D1: "TIMEFRAME_D1",
            Timeframe.W1: "TIMEFRAME_W1",
        }
        name = names.get(timeframe)
        if name is None:
            raise DataUnavailableError(f"MT5 has no timeframe for {timeframe}")
        return getattr(self.mt5, name)

    async def history(
        self, instrument: Instrument, timeframe: Timeframe, start: datetime, end: datetime
    ) -> BarSeries:
        del start, end
        return await self.recent(instrument, timeframe, 5000)

    async def quote(self, instrument: Instrument) -> Quote:
        tick = await self._call(
            self.mt5.symbol_info_tick,
            self.symbols.to_venue(instrument.symbol),
            what="symbol_info_tick",
        )
        if tick is None:
            raise DataUnavailableError(f"MT5 returned no tick for {instrument.symbol}")
        return Quote(
            # Canonical, not the venue spelling. A quote labelled EURUSDm would
            # not match the instrument anywhere above this line.
            symbol=instrument.symbol,
            timestamp=from_timestamp(int(getattr(tick, "time", 0) or 0)),
            bid=require_decimal(getattr(tick, "bid", None), field="bid"),
            ask=require_decimal(getattr(tick, "ask", None), field="ask"),
        )

    async def latest_bar_time(
        self, instrument: Instrument, timeframe: Timeframe
    ) -> datetime | None:
        series = await self.recent(instrument, timeframe, 1)
        return series.last.timestamp if series else None


def _positive_or_none(value: object) -> Decimal | None:
    """MT5 uses 0.0 to mean 'no stop set'.

    Taking that literally would give every unprotected position a stop at zero,
    which reads as a stop that can never be hit.
    """
    parsed = optional_decimal(value, field="price")
    return parsed if parsed is not None and parsed > 0 else None


def _venue_time(source: Any) -> datetime | None:
    """The venue's own instant, if this response carries one.

    Deals do. Account state and the result of ``order_send`` do not — checked
    against a live terminal, not inferred from the documentation, because this
    adapter previously assumed all three did and raised on every call as a
    result.
    """
    raw = getattr(source, "time", 0) or 0
    return from_timestamp(int(raw)) if raw else None

"""A broker that fills against historical bars.

This is the venue every backtest trades on, and it is written first for a
reason: it is the only broker whose behaviour is fully known, so it is where the
engine, the risk manager and the reconciler get tested before a real credential
exists anywhere.

It satisfies :class:`~apex.ports.broker.BrokerPort` exactly, which is what makes
backtest and live the same code path. The engine cannot tell it apart from
OANDA, because there is nothing in the interface to tell apart.

**Driving the simulation.** Real brokers are pushed by the market; this one is
pushed by :meth:`SimulatedBroker.on_bar`. The backtest runner feeds bars in
chronological order and everything else — pending orders filling, stops
triggering, financing accruing, equity moving — happens inside that call. The
port methods only read state or queue work.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from itertools import count

from apex.adapters.brokers.simulated.costs import (
    CommissionModel,
    FinancingModel,
    NoCommission,
    Spread,
    default_spread_for,
)
from apex.adapters.brokers.simulated.fills import FillModel, SlippageModel
from apex.adapters.rates import FixedRates
from apex.domain.account import AccountSnapshot
from apex.domain.bar import Bar
from apex.domain.instrument import Instrument, InstrumentRegistry
from apex.domain.money import Money, to_decimal
from apex.domain.order import (
    Fill,
    OrderAck,
    OrderRequest,
    OrderState,
    Position,
    Trade,
    new_client_order_id,
)
from apex.domain.types import (
    Direction,
    ExitReason,
    OrderSide,
    OrderStatus,
    OrderType,
)
from apex.errors import BrokerConstraintError, DomainError, OrderRejectedError
from apex.infra.logging import get_logger
from apex.ports.broker import QuantityGrid
from apex.ports.clock import Clock
from apex.ports.rates import RateSource, convert

__all__ = ["SimulatedBroker"]


log = get_logger(__name__)

class _OpenPosition:
    """Mutable bookkeeping for a position the simulator is carrying.

    Separate from the immutable :class:`~apex.domain.order.Position` the port
    hands out. The domain object is a value; this is the ledger entry behind it,
    and keeping them apart means nothing above the adapter can mutate a position
    by holding a reference to one.
    """

    __slots__ = (
        "client_order_id",
        "commission",
        "direction",
        "entry_price",
        "financed_through",
        "financing",
        "initial_risk",
        "instrument",
        "max_adverse",
        "max_favourable",
        "opened_at",
        "position_id",
        "quantity",
        "signal_score",
        "stop_loss",
        "strategy",
        "tag",
        "take_profit",
    )

    def __init__(
        self,
        *,
        position_id: str,
        instrument: Instrument,
        direction: Direction,
        quantity: Decimal,
        entry_price: Decimal,
        opened_at: datetime,
        stop_loss: Decimal | None,
        take_profit: Decimal | None,
        commission: Money,
        strategy: str,
        tag: str,
        client_order_id: str = "",
    ) -> None:
        self.position_id = position_id
        self.instrument = instrument
        self.direction = direction
        self.quantity = quantity
        self.entry_price = entry_price
        self.opened_at = opened_at
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.commission = commission
        self.financing = Money(Decimal(0), instrument.quote_currency)
        self.financed_through = opened_at
        self.strategy = strategy
        self.tag = tag
        self.client_order_id = client_order_id
        self.signal_score: float | None = None
        # Excursions separate a bad entry from bad management: a trade that ran
        # 2R in profit before stopping out at breakeven is a management problem,
        # and net P&L alone cannot show that.
        self.max_favourable = Decimal(0)
        self.max_adverse = Decimal(0)
        self.initial_risk: Money | None = None

    def unrealised(self, price: Decimal) -> Money:
        move = (price - self.entry_price) * self.direction.sign
        return Money(move * self.quantity, self.instrument.quote_currency)

    def to_domain(self) -> Position:
        return Position(
            position_id=self.position_id,
            instrument=self.instrument,
            direction=self.direction,
            quantity=self.quantity,
            entry_price=self.entry_price,
            opened_at=self.opened_at,
            stop_loss=self.stop_loss,
            take_profit=self.take_profit,
            strategy=self.strategy,
            broker_position_id=self.position_id,
            initial_risk=self.initial_risk,
            client_order_id=self.client_order_id,
        )


class SimulatedBroker:
    """Fills orders against a bar stream, keeping an account ledger.

    Args:
        registry: Contract specifications for everything tradable.
        clock: The simulated clock. Shared with the engine so both agree what
            time it is.
        starting_balance: Opening balance, in the account currency.
        rates: Converts quote-currency P&L into the account currency. Required
            whenever any instrument's quote currency differs from the account's.
        spreads: Per-symbol spread overrides. Anything unlisted gets a
            deliberately pessimistic default.
        commission: What the venue charges per side.
        financing: Overnight cost model, applied per rollover crossed.
        slippage: Additional adverse movement on market fills.
        leverage: Used only to report margin. A simulator that enforced margin
            calls would model the broker's liquidation logic, which differs by
            venue and is not what a strategy backtest is testing.

    Raises:
        DomainError: if the starting balance is not positive.
    """

    def __init__(
        self,
        registry: InstrumentRegistry,
        clock: Clock,
        *,
        starting_balance: Money,
        rates: RateSource | None = None,
        spreads: Mapping[str, Spread] | None = None,
        commission: CommissionModel | None = None,
        financing: FinancingModel | None = None,
        slippage: SlippageModel | None = None,
        leverage: Decimal = Decimal(30),
        account_id: str = "SIM-0001",
    ) -> None:
        if starting_balance.amount <= 0:
            raise DomainError(
                f"starting balance must be positive, got {starting_balance}. A "
                "backtest from zero reports every trade as an infinite return."
            )
        self.registry = registry
        self.clock = clock
        self.account_id = account_id
        self.currency = starting_balance.currency
        self.balance = starting_balance
        self.leverage = to_decimal(leverage, field="leverage")
        self.rates = rates or FixedRates()
        self._spreads = dict(spreads or {})
        self.commission_model: CommissionModel = commission or NoCommission()
        self.financing_model = financing or FinancingModel()
        self._slippage = slippage or SlippageModel()

        self._connected = False
        self._positions: dict[str, _OpenPosition] = {}
        self._pending: dict[str, OrderRequest] = {}
        self._orders: dict[str, OrderState] = {}
        self._fills: list[Fill] = []
        self._trades: list[Trade] = []
        self._last_price: dict[str, Decimal] = {}
        self._ids = count(1)

    name = "simulated"

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ── Port: lifecycle ─────────────────────────────────────────────────────

    async def connect(self) -> None:
        self._connected = True

    async def close(self) -> None:
        self._connected = False

    # ── Port: state ─────────────────────────────────────────────────────────

    async def account(self) -> AccountSnapshot:
        return self.snapshot()

    async def instruments(self) -> list[Instrument]:
        return [self.registry.get(symbol) for symbol in self.registry.symbols()]

    async def quantity_grid(self, instrument: Instrument) -> QuantityGrid:
        """The registry's own grid. This venue deals in the units it states."""
        return QuantityGrid(
            minimum=instrument.min_quantity,
            step=instrument.quantity_step,
            maximum=instrument.max_quantity,
        )

    async def positions(self) -> list[Position]:
        return [position.to_domain() for position in self._positions.values()]

    async def fills_since(self, moment: datetime) -> list[Fill]:
        return [fill for fill in self._fills if fill.timestamp >= moment]

    async def find_order(self, client_order_id: str) -> OrderState | None:
        return self._orders.get(client_order_id)

    # ── Port: actions ───────────────────────────────────────────────────────

    async def submit(self, order: OrderRequest) -> OrderAck:
        """Queue an order. It fills on the next bar, not now.

        This is the honest model and it is worth being explicit about the cost:
        a market order decided on a bar's close does **not** fill at that close.
        The strategy already read that price to make the decision; executing at
        it too is lookahead worth about one bar of movement per trade, in the
        favourable direction, on every trade.

        Returns:
            An ack with status ``SUBMITTED`` and no fills. The fill arrives on
            the next :meth:`on_bar`.

        Raises:
            OrderRejectedError: if the order cannot be accepted at all — an
                unknown instrument, or a reduce-only order against nothing.
        """
        client_id = order.client_order_id or new_client_order_id()
        if client_id in self._orders:
            # Idempotency. A retry after a timeout must not open a second
            # position; the venue recognises the id and returns what it already
            # has, which is exactly what a real broker does.
            existing = self._orders[client_id]
            return OrderAck(
                broker_order_id=existing.broker_order_id,
                client_order_id=client_id,
                status=existing.status,
                submitted_at=self.clock.now(),
                reason="duplicate client_order_id; returning the original order",
            )

        if self.registry.find(order.instrument.symbol) is None:
            raise OrderRejectedError(
                f"{order.instrument.symbol} is not a registered instrument"
            )
        if order.reduce_only and not self._position_for(order.instrument.symbol):
            raise OrderRejectedError(
                f"reduce-only order for {order.instrument.symbol} has no position to reduce"
            )
        if order.quantity < order.instrument.min_quantity:
            raise BrokerConstraintError(
                f"{order.instrument.symbol} quantity {order.quantity} is below the "
                f"venue minimum {order.instrument.min_quantity}"
            )

        broker_id = f"sim-{next(self._ids):06d}"
        state = OrderState(
            broker_order_id=broker_id,
            client_order_id=client_id,
            status=OrderStatus.SUBMITTED,
            filled_quantity=Decimal(0),
            average_price=None,
        )
        self._orders[client_id] = state
        self._pending[client_id] = _with_client_id(order, client_id)
        return OrderAck(
            broker_order_id=broker_id,
            client_order_id=client_id,
            status=OrderStatus.SUBMITTED,
            submitted_at=self.clock.now(),
        )

    async def cancel(self, broker_order_id: str) -> bool:
        for client_id, state in self._orders.items():
            if state.broker_order_id != broker_order_id or not state.status.is_live:
                continue
            self._pending.pop(client_id, None)
            self._orders[client_id] = _restate(state, OrderStatus.CANCELLED, "cancelled")
            return True
        return False

    async def modify_position(
        self,
        position_id: str,
        *,
        stop_loss: Decimal | None = None,
        take_profit: Decimal | None = None,
    ) -> bool:
        position = self._positions.get(position_id)
        if position is None:
            return False
        if stop_loss is not None:
            position.stop_loss = to_decimal(stop_loss, field="stop_loss")
        if take_profit is not None:
            position.take_profit = to_decimal(take_profit, field="take_profit")
        return True

    async def close_position(
        self, position_id: str, *, quantity: Decimal | None = None
    ) -> OrderAck:
        """Close a position at the last known price.

        Fills against the most recent bar's close rather than waiting for the
        next bar. That is a deliberate asymmetry with :meth:`submit`: a close is
        usually a risk action — a breaker firing, an operator flattening — and
        modelling it as delayed by a bar would understate how much a system can
        actually protect itself.
        """
        position = self._positions.get(position_id)
        if position is None:
            raise OrderRejectedError(f"no open position {position_id}")
        price = self._last_price.get(position.instrument.symbol)
        if price is None:
            raise OrderRejectedError(
                f"no price seen for {position.instrument.symbol}; cannot value a close"
            )
        if quantity is not None and quantity < position.quantity:
            raise BrokerConstraintError(
                "partial closes are not simulated; close the position and reopen "
                "the remainder so the trade record stays unambiguous"
            )
        self._close(position, price, ExitReason.MANUAL, self.clock.now())
        return OrderAck(
            broker_order_id=f"sim-close-{position_id}",
            client_order_id=new_client_order_id("close"),
            status=OrderStatus.FILLED,
            submitted_at=self.clock.now(),
        )

    # ── Simulation driver ───────────────────────────────────────────────────

    def on_bar(self, instrument: Instrument, bar: Bar) -> None:
        """Advance the simulation by one bar for one instrument.

        Order of operations matters and is fixed:

        1. **Pending orders fill at this bar's open.** They were queued after
           the previous bar closed, so this bar's open is the first price they
           could have reached.
        2. **Existing positions are checked against this bar's range.** A
           position opened in step 1 is included, because a stop can be hit on
           the same bar an entry fills — pretending otherwise grants every
           trade one bar of immunity.
        3. **Financing accrues** for any rollover this bar crossed.
        4. **Excursions update** from the bar's extremes.
        """
        symbol = instrument.symbol
        self._last_price[symbol] = bar.close

        self._fill_pending(instrument, bar)
        self._accrue_financing(instrument, bar)
        self._update_excursions(instrument, bar)
        self._check_exits(instrument, bar)

    def snapshot(self, *, as_of: datetime | None = None) -> AccountSnapshot:
        """Account state, including unrealised P&L on open positions."""
        moment = as_of or self.clock.now()
        equity = self.balance
        margin_used = Money(Decimal(0), self.currency)

        for position in self._positions.values():
            price = self._last_price.get(position.instrument.symbol, position.entry_price)
            equity = equity + self._to_account(position.unrealised(price), moment)
            equity = equity - self._to_account(position.financing, moment)
            notional = Money(
                position.quantity * price, position.instrument.quote_currency
            )
            margin_used = margin_used + Money(
                self._to_account(notional, moment).amount / self.leverage, self.currency
            )

        available = equity - margin_used
        if available.amount < 0:
            available = Money(Decimal(0), self.currency)
        return AccountSnapshot(
            account_id=self.account_id,
            currency=self.currency,
            balance=self.balance,
            equity=equity,
            margin_used=margin_used,
            margin_available=available,
            as_of=moment,
            open_position_count=len(self._positions),
        )

    @property
    def trades(self) -> list[Trade]:
        """Every closed trade, oldest first."""
        return list(self._trades)

    # ── Internals ───────────────────────────────────────────────────────────

    def fill_model_for(self, instrument: Instrument) -> FillModel:
        spread = self._spreads.get(instrument.symbol) or default_spread_for(instrument)
        return FillModel(spread=spread, slippage=self._slippage)

    def _position_for(self, symbol: str) -> _OpenPosition | None:
        for position in self._positions.values():
            if position.instrument.symbol == symbol:
                return position
        return None

    def _fill_pending(self, instrument: Instrument, bar: Bar) -> None:
        model = self.fill_model_for(instrument)
        for client_id, order in list(self._pending.items()):
            if order.instrument.symbol != instrument.symbol:
                continue
            price = self._fill_price(model, instrument, bar, order)
            if price is None:
                # A resting limit or stop that did not trade. It stays queued;
                # cancelling it here would silently drop working orders every
                # quiet bar.
                continue
            self._pending.pop(client_id, None)
            self._execute(client_id, order, instrument, price, bar)

    def _fill_price(
        self, model: FillModel, instrument: Instrument, bar: Bar, order: OrderRequest
    ) -> Decimal | None:
        if order.order_type is OrderType.MARKET:
            return model.market_fill(instrument, bar, order.side, at_open=True)
        if order.order_type is OrderType.LIMIT and order.limit_price is not None:
            return model.limit_fill(instrument, bar, order.side, order.limit_price)
        if order.order_type is OrderType.STOP and order.stop_price is not None:
            return model.stop_entry_fill(instrument, bar, order.side, order.stop_price)
        raise OrderRejectedError(
            f"{order.order_type} order for {instrument.symbol} carries no usable price"
        )

    def _execute(
        self,
        client_id: str,
        order: OrderRequest,
        instrument: Instrument,
        price: Decimal,
        bar: Bar,
    ) -> None:
        commission = self.commission_model.charge(instrument, order.quantity, price)
        timestamp = bar.timestamp
        state = self._orders[client_id]
        self._orders[client_id] = OrderState(
            broker_order_id=state.broker_order_id,
            client_order_id=client_id,
            status=OrderStatus.FILLED,
            filled_quantity=order.quantity,
            average_price=price,
        )
        self._fills.append(
            Fill(
                order_id=state.broker_order_id,
                client_order_id=client_id,
                instrument=instrument,
                side=order.side,
                quantity=order.quantity,
                price=price,
                timestamp=timestamp,
                commission=commission,
            )
        )

        existing = self._position_for(instrument.symbol)
        if existing is not None and order.side is existing.direction.exit_side:
            self._close(existing, price, ExitReason.MANUAL, timestamp, extra_commission=commission)
            return

        direction = Direction.LONG if order.side is OrderSide.BUY else Direction.SHORT

        # A target is computed against the price the STRATEGY saw. The fill
        # happens at a different one — spread, then slippage — and on a pair
        # quoted around 1.15 a close target is a rounding step away from being
        # behind the fill. The position then refuses to exist at all, which
        # ended 260 backtest cells outright rather than skipping one trade.
        #
        # The target is dropped rather than the trade refused, because by this
        # point the fill has happened: at the venue there would be a live
        # position either way, and inventing a target on the losing side of it
        # would be worse than having none. Management still owns the exit.
        target = order.take_profit
        if target is not None and direction.sign * (target - price) <= 0:
            log.info(
                "target_behind_fill",
                symbol=instrument.symbol,
                direction=str(direction),
                target=str(target),
                fill=str(price),
                detail="filled at or through the target; opened without one",
            )
            target = None

        position = _OpenPosition(
            position_id=f"pos-{next(self._ids):06d}",
            instrument=instrument,
            direction=direction,
            quantity=order.quantity,
            entry_price=price,
            opened_at=timestamp,
            stop_loss=order.stop_loss,
            take_profit=target,
            commission=commission,
            # The engine tags every order with the strategy that proposed it,
            # so the position knows its own author. Leaving this empty made a
            # position nobody owned: anything that looks a strategy up from a
            # position it opened — a strategy-driven exit, per-strategy
            # attribution — silently matched nothing and did nothing.
            strategy=order.tag or "",
            tag=order.tag,
            client_order_id=client_id,
        )
        if order.stop_loss is not None:
            risk_per_unit = abs(price - order.stop_loss)
            position.initial_risk = self._to_account(
                Money(risk_per_unit * order.quantity, instrument.quote_currency), timestamp
            )
        self._positions[position.position_id] = position

    def _check_exits(self, instrument: Instrument, bar: Bar) -> None:
        model = self.fill_model_for(instrument)
        for position in list(self._positions.values()):
            if position.instrument.symbol != instrument.symbol:
                continue
            exit_fill = model.resolve_exit(
                instrument,
                bar,
                position.direction,
                stop_loss=position.stop_loss,
                take_profit=position.take_profit,
            )
            if exit_fill is not None:
                self._close(position, exit_fill.price, exit_fill.reason, bar.timestamp)

    def _accrue_financing(self, instrument: Instrument, bar: Bar) -> None:
        for position in self._positions.values():
            if position.instrument.symbol != instrument.symbol:
                continue
            charge = self.financing_model.charge(
                instrument,
                position.quantity,
                bar.close,
                position.direction,
                from_time=position.financed_through,
                to_time=bar.end_time,
            )
            if charge.amount:
                position.financing = position.financing + charge
            position.financed_through = bar.end_time

    def _update_excursions(self, instrument: Instrument, bar: Bar) -> None:
        for position in self._positions.values():
            if position.instrument.symbol != instrument.symbol:
                continue
            if position.direction is Direction.LONG:
                best, worst = bar.high, bar.low
            else:
                best, worst = bar.low, bar.high
            favourable = (best - position.entry_price) * position.direction.sign
            adverse = (worst - position.entry_price) * position.direction.sign
            position.max_favourable = max(position.max_favourable, favourable)
            position.max_adverse = min(position.max_adverse, adverse)

    def _close(
        self,
        position: _OpenPosition,
        price: Decimal,
        reason: ExitReason,
        at: datetime,
        *,
        extra_commission: Money | None = None,
    ) -> None:
        gross = position.unrealised(price)
        commission = position.commission
        if extra_commission is not None:
            commission = commission + extra_commission
        else:
            commission = commission + self.commission_model.charge(
                position.instrument, position.quantity, price
            )

        net = (
            self._to_account(gross, at)
            - self._to_account(commission, at)
            - self._to_account(position.financing, at)
        )
        self.balance = self.balance + net

        # A real venue reports the closing execution the same way it reports the
        # opening one, and the ledger reads that stream to work out what closed.
        # Recording the trade without the fill would make this simulator the one
        # broker whose exits are invisible to recovery — and paper mode would
        # then exercise a different path from demo mode, which is exactly the
        # divergence backtest/live parity exists to prevent.
        self._fills.append(
            Fill(
                order_id=f"close-{position.position_id}",
                client_order_id=f"close-{position.position_id}",
                instrument=position.instrument,
                side=position.direction.exit_side,
                quantity=position.quantity,
                price=price,
                timestamp=at,
                commission=self._to_account(commission, at),
                broker_trade_id=position.position_id,
            )
        )

        self._trades.append(
            Trade(
                trade_id=f"trade-{next(self._ids):06d}",
                position_id=position.position_id,
                instrument=position.instrument,
                direction=position.direction,
                quantity=position.quantity,
                entry_price=position.entry_price,
                exit_price=price,
                opened_at=position.opened_at,
                closed_at=at,
                exit_reason=reason,
                pnl=self._to_account(gross, at),
                commission=self._to_account(commission, at),
                financing=self._to_account(position.financing, at),
                initial_risk=position.initial_risk,
                strategy=position.strategy,
                signal_score=position.signal_score,
                max_favourable_excursion=position.max_favourable,
                max_adverse_excursion=position.max_adverse,
                tag=position.tag,
            )
        )
        self._positions.pop(position.position_id, None)

    def _to_account(self, amount: Money, at: datetime) -> Money:
        return convert(amount, self.currency, self.rates, at)


def _with_client_id(order: OrderRequest, client_id: str) -> OrderRequest:
    from dataclasses import replace

    return replace(order, client_order_id=client_id)


def _restate(state: OrderState, status: OrderStatus, reason: str) -> OrderState:
    return OrderState(
        broker_order_id=state.broker_order_id,
        client_order_id=state.client_order_id,
        status=status,
        filled_quantity=state.filled_quantity,
        average_price=state.average_price,
        reason=reason,
    )

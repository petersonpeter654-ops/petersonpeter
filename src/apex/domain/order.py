"""Orders, fills, open positions and closed trades.

The lifecycle these types describe: a :class:`Signal` is sized by the risk
manager into an :class:`OrderRequest`; the broker returns :class:`Fill` records;
fills open and modify a :class:`Position`; a closed position becomes a
:class:`Trade`.

**Positions and trades are separate types on purpose.** A ``Position`` is
mutable-in-spirit live state that must be reconciled against the broker on every
cycle. A ``Trade`` is an immutable historical record that must never change once
written, because performance statistics and tax records are computed from it.
Merging them into one mutable object means a reconciliation bug can rewrite
history — and the resulting equity curve is unfalsifiable.

**Realised P&L is stored, never recomputed.** A trade records the money that
actually moved, including commission and financing. Recomputing it later from
prices produces a different number the moment a fee schedule changes, and then
no historical figure can be trusted.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from decimal import Decimal

from apex.domain.instrument import Instrument
from apex.domain.money import Money, to_decimal
from apex.domain.types import (
    Direction,
    ExitReason,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
    TradeOutcome,
)
from apex.errors import DomainError, InvalidOrderError
from apex.timeutil import ensure_utc

__all__ = [
    "Fill",
    "OrderAck",
    "OrderRequest",
    "OrderState",
    "Position",
    "Trade",
    "new_client_order_id",
]


def new_client_order_id(prefix: str = "apex") -> str:
    """Generate a client order id.

    Every order carries one, and it is the idempotency key. If a submission
    times out, the client id is what lets the next cycle ask "did this actually
    land?" instead of resubmitting and opening the position twice. Duplicate
    submission after a timeout is one of the few ways to lose money instantly
    and invisibly, and it is the single reason this exists.
    """
    return f"{prefix}-{uuid.uuid4().hex[:20]}"


@dataclass(frozen=True, slots=True)
class OrderRequest:
    """A fully specified, sized, validated order, ready to submit.

    Everything a broker adapter needs and nothing it does not. By the time an
    instance exists, quantity has been decided by the risk manager and prices
    have been snapped to the instrument's tick grid — an adapter should never
    need to adjust either, and one that does is hiding a bug upstream.

    Attributes:
        instrument: What to trade.
        side: Buy or sell. Note this is a *side*, not a direction: a sell can
            open a short or close a long, and ``reduce_only`` is what
            distinguishes them.
        quantity: Size in base-asset units. Always positive.
        order_type: How to price the order.
        client_order_id: Idempotency key. See :func:`new_client_order_id`.
        limit_price: Required for limit and stop-limit orders.
        stop_price: Trigger price for stop and stop-limit orders.
        stop_loss: Protective stop to attach on fill, where the broker supports
            server-side brackets. Strongly preferred over managing the stop
            locally: a broker-side stop survives our process dying.
        take_profit: Target to attach on fill.
        time_in_force: How long an unfilled order rests.
        reduce_only: When True this order may only shrink an existing position.
            The guard against a "close" that overshoots into a new position in
            the opposite direction.
        tag: Free-form label carried through to the trade record, normally the
            strategy name.
    """

    instrument: Instrument
    side: OrderSide
    quantity: Decimal
    order_type: OrderType = OrderType.MARKET
    client_order_id: str = field(default_factory=new_client_order_id)
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    stop_loss: Decimal | None = None
    take_profit: Decimal | None = None
    time_in_force: TimeInForce = TimeInForce.GTC
    reduce_only: bool = False
    tag: str = ""

    def __post_init__(self) -> None:
        symbol = self.instrument.symbol

        quantity = to_decimal(self.quantity, field="order.quantity")
        if quantity <= 0:
            raise InvalidOrderError(
                f"{symbol} order quantity must be positive, got {quantity}. "
                "Direction is carried by side, never by a negative quantity."
            )
        if not self.instrument.is_tradeable_quantity(quantity):
            raise InvalidOrderError(
                f"{symbol} quantity {quantity} violates the contract: "
                f"min {self.instrument.min_quantity}, "
                f"step {self.instrument.quantity_step}, "
                f"max {self.instrument.max_quantity}. "
                "Size with Instrument.round_quantity() before constructing the order."
            )
        object.__setattr__(self, "quantity", quantity)

        for name in ("limit_price", "stop_price", "stop_loss", "take_profit"):
            raw = getattr(self, name)
            if raw is None:
                continue
            price = to_decimal(raw, field=f"order.{name}")
            if price <= 0:
                raise InvalidOrderError(f"{symbol} {name} must be positive, got {price}")
            if not self.instrument.is_valid_price(price):
                raise InvalidOrderError(
                    f"{symbol} {name} {price} is not a multiple of the tick size "
                    f"{self.instrument.tick_size}. The broker would reject this; "
                    "snap it with Instrument.round_price() first."
                )
            object.__setattr__(self, name, price)

        self._validate_type_pricing(symbol)
        self._validate_bracket(symbol)

        if not str(self.client_order_id).strip():
            raise InvalidOrderError(f"{symbol} order has an empty client_order_id")

    def _validate_type_pricing(self, symbol: str) -> None:
        needs_limit = self.order_type in {OrderType.LIMIT, OrderType.STOP_LIMIT}
        needs_stop = self.order_type in {OrderType.STOP, OrderType.STOP_LIMIT}

        if needs_limit and self.limit_price is None:
            raise InvalidOrderError(f"{symbol} {self.order_type} order needs a limit_price")
        if needs_stop and self.stop_price is None:
            raise InvalidOrderError(f"{symbol} {self.order_type} order needs a stop_price")
        if not needs_limit and self.limit_price is not None:
            raise InvalidOrderError(
                f"{symbol} {self.order_type} order carries a limit_price that would "
                "be ignored at submission"
            )
        if not needs_stop and self.stop_price is not None:
            raise InvalidOrderError(
                f"{symbol} {self.order_type} order carries a stop_price that would "
                "be ignored at submission"
            )

    def _validate_bracket(self, symbol: str) -> None:
        """Check attached stop and target sit on the correct sides.

        A bracket with its stop on the profitable side closes the position at a
        loss the instant it fills, and the broker will accept it — the venue has
        no opinion about which side of the entry a stop belongs on.
        """
        if self.stop_loss is None and self.take_profit is None:
            return
        if self.reduce_only:
            raise InvalidOrderError(
                f"{symbol} reduce-only order carries a bracket. A closing order "
                "cannot attach a stop or target to a position it is closing."
            )

        reference = self.limit_price or self.stop_price
        if reference is None:
            # A market entry has no known price yet, so sides cannot be checked
            # here. The risk manager validated them against the signal, which is
            # where the intended entry price actually lives.
            return

        direction = self.side.as_opening_direction()
        sign = direction.sign
        if self.stop_loss is not None and sign * (reference - self.stop_loss) <= 0:
            raise InvalidOrderError(
                f"{symbol} {direction} order at {reference} has stop_loss "
                f"{self.stop_loss} on the wrong side; it would close at a loss "
                "immediately on fill"
            )
        if self.take_profit is not None and sign * (self.take_profit - reference) <= 0:
            raise InvalidOrderError(
                f"{symbol} {direction} order at {reference} has take_profit "
                f"{self.take_profit} on the wrong side"
            )

    @property
    def notional_at(self) -> Decimal | None:
        """Order value in quote currency at its own limit or stop price.

        ``None`` for a market order, whose value is unknown until it fills.
        """
        price = self.limit_price or self.stop_price
        return None if price is None else price * self.quantity

    def __str__(self) -> str:
        return (
            f"{self.side} {self.quantity} {self.instrument.symbol} "
            f"{self.order_type}"
            + (f" @ {self.limit_price}" if self.limit_price else "")
            + (f" stop {self.stop_price}" if self.stop_price else "")
        )


@dataclass(frozen=True, slots=True)
class Fill:
    """An execution report: quantity that traded, at what price, for what cost.

    One order can produce several. A large equity order routinely fills in
    pieces at different prices, and treating the first report as the whole fill
    leaves the rest of the position untracked — invisible to the risk manager
    and to reconciliation.

    Attributes:
        order_id: Broker's order identifier.
        client_order_id: Our idempotency key, echoed back.
        instrument: What traded.
        side: Which way.
        quantity: Units filled by *this* report, not cumulatively.
        price: Average price of this fill.
        timestamp: When the venue reports it executed.
        commission: Explicit fee, in the currency the broker charged it in.
            Kept as :class:`Money` because equity commissions are charged in the
            listing currency while an account may settle in another.
        broker_trade_id: The venue's identifier for the *position* this
            execution belongs to, when it has one. Reconciliation matches a fill
            to a holding on this, so it is deliberately shared by every
            execution against the same position.
        broker_fill_id: The venue's identifier for *this execution alone*. It is
            what deduplicates a re-fetched fill, and it must not be confused
            with ``broker_trade_id``: on MT5 the opening and closing deals of
            one position share a position id, so keying uniqueness on that made
            every close look like a duplicate of its own open and vanish.
    """

    order_id: str
    client_order_id: str
    instrument: Instrument
    side: OrderSide
    quantity: Decimal
    price: Decimal
    timestamp: datetime
    commission: Money | None = None
    broker_trade_id: str = ""
    broker_fill_id: str = ""

    def __post_init__(self) -> None:
        quantity = to_decimal(self.quantity, field="fill.quantity")
        price = to_decimal(self.price, field="fill.price")
        if quantity <= 0:
            raise DomainError(f"fill quantity must be positive, got {quantity}")
        if price <= 0:
            raise DomainError(f"fill price must be positive, got {price}")
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "price", price)
        object.__setattr__(self, "timestamp", ensure_utc(self.timestamp, field="fill.timestamp"))

    @property
    def notional(self) -> Money:
        """Value of this fill in the quote currency."""
        return Money(self.price * self.quantity, self.instrument.quote_currency)


@dataclass(frozen=True, slots=True)
class Position:
    """An open position, as this system believes it to be.

    "As this system believes" is the important qualifier. The broker holds the
    truth; this is a local model of it, and the reconciler's job is to keep the
    two in agreement and to halt trading when it cannot. Anything derived from a
    position — exposure, portfolio heat, correlation caps — is only as good as
    that reconciliation.

    Frozen. State changes produce a new instance via :meth:`with_stop` and
    friends, so a position's history is a sequence of values rather than a
    mutable object whose past is unrecoverable.

    Attributes:
        position_id: Our identifier, stable across the position's life.
        instrument: What is held.
        direction: Long or short.
        quantity: Units currently held. Positive; direction carries the sign.
        entry_price: Volume-weighted average of the opening fills.
        opened_at: Timestamp of the first opening fill.
        stop_loss: Current protective stop.
        take_profit: Current target, where a single fixed one applies.
        strategy: Which strategy opened this. Populated by brokers that know
            the author; empty on venues that only report a ticket, where
            ``client_order_id`` is what links the position back to one.
        broker_position_id: The venue's identifier, for reconciliation.
        client_order_id: The id we sent with the opening order, echoed back by
            the venue. Empty where the venue carries no such field. This is the
            only thing an MT5 position holds that ties it to the order that
            opened it, and therefore to the strategy that proposed it.
        initial_risk: Money at risk at entry, in the account currency, recorded
            once. Kept because "R" must be measured against the risk originally
            taken — recomputing it after the stop moves to breakeven would make
            every managed trade look infinitely profitable in R terms.
        realised_pnl: Money already banked from partial closes.
    """

    position_id: str
    instrument: Instrument
    direction: Direction
    quantity: Decimal
    entry_price: Decimal
    opened_at: datetime
    stop_loss: Decimal | None = None
    take_profit: Decimal | None = None
    strategy: str = ""
    broker_position_id: str = ""
    initial_risk: Money | None = None
    realised_pnl: Money | None = None
    client_order_id: str = ""

    def __post_init__(self) -> None:
        quantity = to_decimal(self.quantity, field="position.quantity")
        entry = to_decimal(self.entry_price, field="position.entry_price")
        if quantity <= 0:
            raise DomainError(
                f"{self.instrument.symbol} position quantity must be positive, got "
                f"{quantity}; direction is carried by the direction field"
            )
        if entry <= 0:
            raise DomainError(f"{self.instrument.symbol} entry price must be positive")
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "entry_price", entry)
        object.__setattr__(self, "opened_at", ensure_utc(self.opened_at, field="opened_at"))

        if self.stop_loss is not None:
            # Deliberately *not* required to sit on the losing side of the
            # entry. A stop at or beyond entry is the normal state of a managed
            # trade — moved to breakeven, then trailed into profit — and this
            # class is also the rehydration target for a position read back from
            # the database mid-life. Rejecting a profitable-side stop here would
            # make trailing impossible and restart un-survivable.
            #
            # The opening constraint is enforced where it belongs:
            # OrderRequest._validate_bracket, on the order that opens the
            # position. The constraint that matters afterwards — never widen a
            # stop — lives in with_stop().
            stop = to_decimal(self.stop_loss, field="position.stop_loss")
            if stop <= 0:
                raise DomainError(
                    f"{self.instrument.symbol} stop must be positive, got {stop}"
                )
            object.__setattr__(self, "stop_loss", stop)

        if self.take_profit is not None:
            target = to_decimal(self.take_profit, field="position.take_profit")
            if self.direction.sign * (target - entry) <= 0:
                raise DomainError(
                    f"{self.instrument.symbol} {self.direction} position at {entry} "
                    f"cannot have take-profit {target} on the losing side"
                )
            object.__setattr__(self, "take_profit", target)

    # ── Valuation ───────────────────────────────────────────────────────────

    def unrealised_pnl(self, current_price: Decimal) -> Money:
        """Open profit in the quote currency at ``current_price``.

        Quote currency, not account currency — converting needs a live rate,
        which the domain does not have. See :meth:`Money.convert_to`.
        """
        move = (current_price - self.entry_price) * self.direction.sign
        return self.instrument.quote_value(move, self.quantity)

    def notional(self, current_price: Decimal) -> Money:
        """Gross exposure in the quote currency."""
        return Money(current_price * self.quantity, self.instrument.quote_currency)

    def r_multiple(self, current_price: Decimal) -> Decimal | None:
        """Open profit as a multiple of the risk originally taken.

        ``None`` when the position has no stop, because without one there is no
        denominator — the risk is undefined, not zero.
        """
        if self.stop_loss is None:
            return None
        risk = abs(self.entry_price - self.stop_loss)
        if risk == 0:
            return None
        return (current_price - self.entry_price) * self.direction.sign / risk

    @property
    def is_stop_at_breakeven(self) -> bool:
        """Whether the stop has been moved to entry or better."""
        if self.stop_loss is None:
            return False
        return self.direction.sign * (self.stop_loss - self.entry_price) >= 0

    def would_stop_out(self, price: Decimal) -> bool:
        """Whether ``price`` is at or beyond the protective stop."""
        if self.stop_loss is None:
            return False
        return self.direction.sign * (price - self.stop_loss) <= 0

    def would_take_profit(self, price: Decimal) -> bool:
        if self.take_profit is None:
            return False
        return self.direction.sign * (price - self.take_profit) >= 0

    # ── Transitions ─────────────────────────────────────────────────────────

    def with_stop(self, stop: Decimal, *, allow_loosening: bool = False) -> Position:
        """A copy with a moved stop.

        Refuses to widen a stop by default. Moving a stop further away turns a
        planned loss into a larger one and is the mechanism behind almost every
        account-destroying single trade — the trade goes against you, the stop
        moves, the loss grows, repeat. Breaking that loop is worth an explicit
        override at the one legitimate call site (a volatility-driven widening
        decided *before* entry).

        Args:
            stop: The new stop price.
            allow_loosening: Permit moving the stop further from entry.
        """
        new_stop = to_decimal(stop, field="stop")
        if not self.instrument.is_valid_price(new_stop):
            raise InvalidOrderError(
                f"{self.instrument.symbol} stop {new_stop} is not on the tick grid"
            )
        if self.stop_loss is not None and not allow_loosening:
            # Positive means the new stop is further from the entry.
            loosened = self.direction.sign * (self.stop_loss - new_stop) > 0
            if loosened:
                raise DomainError(
                    f"{self.instrument.symbol} refusing to move stop from "
                    f"{self.stop_loss} to {new_stop}: that widens the loss on an "
                    "open position. Pass allow_loosening=True only where this was "
                    "planned before entry."
                )
        return replace(self, stop_loss=new_stop)

    def with_target(self, target: Decimal | None) -> Position:
        return replace(self, take_profit=target)

    def reduced_by(self, quantity: Decimal, realised: Money) -> Position:
        """A copy with ``quantity`` closed and ``realised`` banked.

        Used for scaling out. The entry price is unchanged: the remaining units
        were bought at the same average price, and adjusting it would corrupt
        every R measurement on the remainder.
        """
        closed = to_decimal(quantity, field="quantity")
        if closed <= 0:
            raise DomainError(f"reduction quantity must be positive, got {closed}")
        if closed > self.quantity:
            raise DomainError(
                f"{self.instrument.symbol} cannot close {closed} units of a "
                f"{self.quantity}-unit position"
            )
        banked = realised if self.realised_pnl is None else self.realised_pnl + realised
        return replace(self, quantity=self.quantity - closed, realised_pnl=banked)

    def __str__(self) -> str:
        return (
            f"{self.direction} {self.quantity} {self.instrument.symbol} "
            f"@ {self.entry_price}"
            + (f" stop {self.stop_loss}" if self.stop_loss else " (no stop)")
        )


@dataclass(frozen=True, slots=True)
class Trade:
    """A closed position. Immutable history.

    Once written this never changes. Every performance statistic the system
    reports is computed from these records, so a mutable trade history means
    unfalsifiable results.

    ``pnl`` is the money that actually moved, recorded rather than derived.
    Recomputing it later from prices and a current fee schedule silently
    restates the past the first time a fee changes.

    Attributes:
        trade_id: Stable identifier.
        position_id: The position this closed.
        instrument: What was traded.
        direction: Long or short.
        quantity: Units traded.
        entry_price: Average entry.
        exit_price: Average exit.
        opened_at: First opening fill.
        closed_at: Final closing fill.
        exit_reason: Why it closed. The distribution of these across a strategy
            is the fastest available diagnostic.
        pnl: Realised profit, gross of costs, in the quote currency.
        commission: Total explicit fees paid.
        financing: Swap or borrow cost. Small per night, decisive on a strategy
            that holds for weeks — and universally omitted from naive
            backtests, which is why it is a separate field rather than folded
            into ``pnl``.
        initial_risk: Money at risk at entry, for the R multiple.
        strategy: Which strategy produced it.
        signal_score: The score the signal carried. Stored so the relationship
            between score and outcome can be measured — the only honest way to
            find out whether the scoring model predicts anything.
        max_favourable_excursion: Best unrealised profit reached, in quote
            currency terms.
        max_adverse_excursion: Worst unrealised loss reached. Together these say
            whether stops are too tight and targets too far, which no
            entry-and-exit pair can reveal on its own.
        tag: Free-form label.
    """

    trade_id: str
    position_id: str
    instrument: Instrument
    direction: Direction
    quantity: Decimal
    entry_price: Decimal
    exit_price: Decimal
    opened_at: datetime
    closed_at: datetime
    exit_reason: ExitReason
    pnl: Money
    commission: Money | None = None
    financing: Money | None = None
    initial_risk: Money | None = None
    strategy: str = ""
    signal_score: float | None = None
    max_favourable_excursion: Decimal | None = None
    max_adverse_excursion: Decimal | None = None
    tag: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "opened_at", ensure_utc(self.opened_at, field="opened_at"))
        object.__setattr__(self, "closed_at", ensure_utc(self.closed_at, field="closed_at"))
        if self.closed_at < self.opened_at:
            raise DomainError(
                f"trade {self.trade_id} closes at {self.closed_at.isoformat()}, "
                f"before it opened at {self.opened_at.isoformat()}"
            )
        quantity = to_decimal(self.quantity, field="trade.quantity")
        if quantity <= 0:
            raise DomainError(f"trade quantity must be positive, got {quantity}")
        object.__setattr__(self, "quantity", quantity)

    @property
    def net_pnl(self) -> Money:
        """Profit after commission and financing.

        The only number that belongs on an equity curve. Gross P&L flatters
        every high-frequency strategy, because the costs it omits scale with
        trade count while the edge does not.

        Raises:
            DomainError: if costs were charged in a currency other than the
                P&L's. That is a real situation — a US broker charging USD
                commission on a EUR-quoted instrument — and it needs an explicit
                conversion by the caller, not a silent addition.
        """
        total = self.pnl
        if self.commission is not None:
            total = total - abs(self.commission)
        if self.financing is not None:
            total = total + self.financing
        return total

    @property
    def duration(self) -> timedelta:
        """How long the position was held."""
        return self.closed_at - self.opened_at

    @property
    def outcome(self) -> TradeOutcome:
        """Win, loss or breakeven, judged on net P&L."""
        net = self.net_pnl.amount
        if net > 0:
            return TradeOutcome.WIN
        if net < 0:
            return TradeOutcome.LOSS
        return TradeOutcome.BREAKEVEN

    @property
    def r_multiple(self) -> Decimal | None:
        """Net result as a multiple of the risk originally taken.

        The unit that makes trades comparable. A $50 win on a $25 risk and a
        $500 win on a $250 risk are the same trade, and only R says so.

        ``None`` when initial risk was not recorded or was zero — reported as
        unknown rather than defaulted, since a defaulted R silently distorts
        every aggregate it enters.
        """
        if self.initial_risk is None or self.initial_risk.amount == 0:
            return None
        net = self.net_pnl
        if net.currency != self.initial_risk.currency:
            raise DomainError(
                f"trade {self.trade_id} has P&L in {net.currency} and risk in "
                f"{self.initial_risk.currency}; convert before computing R"
            )
        return net.amount / abs(self.initial_risk.amount)

    @property
    def price_move(self) -> Decimal:
        """Signed price distance captured, in the trade's favour."""
        return (self.exit_price - self.entry_price) * self.direction.sign

    @property
    def was_stopped_out(self) -> bool:
        return self.exit_reason in {ExitReason.STOP_LOSS, ExitReason.GAP_THROUGH_STOP}

    def __str__(self) -> str:
        r = self.r_multiple
        r_text = f"{r:+.2f}R" if r is not None else "—"
        return (
            f"{self.direction} {self.quantity} {self.instrument.symbol} "
            f"{self.entry_price} → {self.exit_price} "
            f"{self.net_pnl} ({r_text}, {self.exit_reason})"
        )


@dataclass(frozen=True, slots=True)
class OrderAck:
    """What the broker said in response to a submission.

    Separate from :class:`OrderRequest` because what we asked for and what
    happened are different facts, and conflating them destroys the ability to
    measure slippage: the request holds the intended price, the ack holds the
    achieved one.

    A market order usually comes back ``FILLED`` with fills attached. A limit
    order comes back ``SUBMITTED`` with none. A rejection comes back
    ``REJECTED`` with a ``reason``, and that reason must be preserved verbatim —
    "market closed" and "insufficient margin" call for opposite responses, and a
    generic "order failed" makes them indistinguishable.

    Attributes:
        broker_order_id: The venue's identifier.
        client_order_id: Our idempotency key, echoed back.
        status: Lifecycle state at the moment of acknowledgement.
        submitted_at: When the broker says it received the order.
        fills: Executions reported so far. Empty for a resting order.
        reason: Broker's explanation for a rejection or cancellation, verbatim.
    """

    broker_order_id: str
    client_order_id: str
    status: OrderStatus
    submitted_at: datetime
    fills: tuple[Fill, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        submitted = ensure_utc(self.submitted_at, field="submitted_at")
        object.__setattr__(self, "submitted_at", submitted)
        object.__setattr__(self, "fills", tuple(self.fills))
        if self.status is OrderStatus.REJECTED and not str(self.reason).strip():
            raise DomainError(
                f"order {self.client_order_id} was rejected without a reason. "
                "'Market closed' and 'insufficient margin' need opposite "
                "responses; record what the broker actually said."
            )

    @property
    def filled_quantity(self) -> Decimal:
        """Total units executed across all reported fills."""
        return sum((f.quantity for f in self.fills), Decimal(0))

    @property
    def average_price(self) -> Decimal | None:
        """Quantity-weighted average fill price, or ``None`` if nothing filled.

        Weighted, not a plain mean. A 9,000-unit fill at 1.1000 and a 1,000-unit
        fill at 1.1050 average to 1.1005, not 1.1025 — and the difference is the
        entry price every subsequent R calculation is measured from.
        """
        total = self.filled_quantity
        if total == 0:
            return None
        weighted = sum((f.price * f.quantity for f in self.fills), Decimal(0))
        return weighted / total

    @property
    def is_working(self) -> bool:
        """Whether the order may still fill and is still consuming buying power."""
        return bool(self.status.is_live)


@dataclass(frozen=True, slots=True)
class OrderState:
    """The broker's current view of a previously submitted order.

    Returned by the idempotency lookup that runs after a submission times out.
    The question it answers is the only one that matters in that situation: did
    the order land? Resubmitting because a response was lost opens the position
    twice, and the second copy is invisible to everything that thinks there is
    one.
    """

    broker_order_id: str
    client_order_id: str
    status: OrderStatus
    filled_quantity: Decimal
    average_price: Decimal | None
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "filled_quantity", to_decimal(self.filled_quantity, field="filled_quantity")
        )
        if self.filled_quantity < 0:
            raise DomainError(f"filled_quantity must not be negative, got {self.filled_quantity}")

    @property
    def exists(self) -> bool:
        """Whether the broker knows about this order at all."""
        return bool(self.broker_order_id)

"""The broker contract.

Everything the system needs from a venue, expressed as a protocol so the engine
never knows which venue it is talking to. Three implementations will satisfy it:
OANDA for forex, Alpaca for equities, MetaTrader 5 for crypto — plus a simulated
broker that is built first and used by every backtest.

**Design rules for anyone implementing this.**

*Translate at the boundary, completely.* An adapter converts the venue's
spellings, units and timestamps into domain types and back. Lots become units,
``EURUSD`` becomes ``EUR_USD``, and every datetime comes back timezone-aware. If
a venue quirk reaches the engine, the engine has become venue-specific.

*Raise the taxonomy, not the SDK's exceptions.* Callers retry on
:class:`~apex.errors.TransientError` and only on that. An adapter that lets a
vendor exception escape makes correct retry behaviour impossible, because
nothing above knows whether retrying is safe.

*Never invent data.* If the venue does not report commission, leave it ``None``.
A zero that means "unknown" is indistinguishable from a zero that means "free",
and it silently flatters every performance figure downstream.

*Be idempotent where it counts.* :meth:`BrokerPort.submit` may time out after the
venue has already accepted the order. :meth:`BrokerPort.find_order` exists so the
next cycle can ask what happened instead of resubmitting — which would open the
position twice, with the second copy invisible to everything that thinks there
is one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Protocol, runtime_checkable

from apex.domain.account import AccountSnapshot
from apex.domain.instrument import Instrument
from apex.domain.order import Fill, OrderAck, OrderRequest, OrderState, Position

__all__ = ["BrokerPort", "QuantityGrid"]


@dataclass(frozen=True, slots=True)
class QuantityGrid:
    """The order sizes a venue accepts, in the domain's units.

    In units rather than lots, because a lot is a venue's word and nothing above
    the adapter layer knows it. The adapter multiplies out the contract size on
    the way through.

    Attributes:
        minimum: Smallest accepted order.
        step: Increment. Sizes between two steps are rounded *down* by the risk
            manager — rounding up would exceed the risk it authorised.
        maximum: Largest single order, or ``None`` where the venue publishes no
            ceiling.
    """

    minimum: Decimal
    step: Decimal
    maximum: Decimal | None = None

    def matches(self, instrument: Instrument) -> bool:
        """Whether an instrument already states this grid."""
        return (
            instrument.min_quantity == self.minimum
            and instrument.quantity_step == self.step
            and instrument.max_quantity == self.maximum
        )


@runtime_checkable
class BrokerPort(Protocol):
    """Everything the system needs from a trading venue."""

    async def connect(self) -> None:
        """Establish the session and verify credentials.

        Called once at startup. Must fail loudly on bad credentials — a
        :class:`~apex.errors.BrokerAuthError`, which is deliberately not
        transient, because retrying identical bad credentials cannot succeed and
        repeated attempts can lock the account.
        """
        ...

    async def close(self) -> None:
        """Release the session. Must be safe to call when never connected."""
        ...

    async def account(self) -> AccountSnapshot:
        """Current balance, equity and margin.

        Called every cycle. Risk sizing and the drawdown breakers key off
        ``equity``, so a stale or wrong value here mis-sizes every subsequent
        trade — this is not a place to serve a cached response.
        """
        ...

    async def instruments(self) -> list[Instrument]:
        """Contract specifications the venue publishes.

        Registered at startup and allowed to overwrite the local defaults.
        Broker data always wins: venues change minimum sizes and tick
        increments, and a stale local table produces rejections that look like
        network faults.
        """
        ...

    async def quantity_grid(self, instrument: Instrument) -> QuantityGrid:
        """The sizes this venue will accept for this instrument.

        Not the same as the registry's. The registry states one grid per
        instrument, but the grid is a property of the *venue*: a forex pair is
        one unit at a broker that deals in units, and 1,000 in 1,000-unit steps
        at one that deals in 0.01 lots of a 100,000 contract. A size computed on
        the wrong grid is not rejected by anything that checks it — it is
        rejected by the venue, seconds after the setup that justified it.

        Read at startup and applied to the instruments the engine sizes against,
        so "too small to trade" is a refusal with a reason before the order
        exists, rather than a return code after it.

        Adapters that deal in the registry's own units return the instrument's
        own values unchanged.
        """
        ...

    async def positions(self) -> list[Position]:
        """Open positions, as the **broker** believes them to be.

        The authoritative answer, and the input to reconciliation. Our local
        view is a model of this and is wrong whenever the two disagree.

        An adapter that cannot answer must raise rather than return an empty
        list. An empty list means "flat", and treating "I could not check" as
        "flat" is how a system opens a second position on top of one it already
        has.
        """
        ...

    async def submit(self, order: OrderRequest) -> OrderAck:
        """Send an order and return what the venue said.

        A rejection is a normal outcome and is returned as an ack with
        ``REJECTED`` status and the venue's verbatim reason — not raised. Raise
        only when the outcome is genuinely unknown, e.g. the connection dropped
        mid-request; the caller then resolves it through :meth:`find_order`.

        Implementations must submit ``order.client_order_id`` to the venue where
        the venue supports client-supplied identifiers. That is what makes
        recovery possible at all.
        """
        ...

    async def find_order(self, client_order_id: str) -> OrderState | None:
        """Look up a previously submitted order by our own identifier.

        The recovery path after a timed-out or failed submission, and the reason
        client order ids exist. ``None`` means the venue has no record, and only
        then is resubmission safe.
        """
        ...

    async def cancel(self, broker_order_id: str) -> bool:
        """Cancel a resting order.

        Returns whether the order was cancelled. ``False`` for an order that had
        already filled or been cancelled — a normal race, not an error.
        """
        ...

    async def modify_position(
        self,
        position_id: str,
        *,
        stop_loss: Decimal | None = None,
        take_profit: Decimal | None = None,
    ) -> bool:
        """Move the protective stop or target on an open position.

        ``None`` means *leave unchanged*, not *remove*. Removing a stop needs
        its own deliberate call rather than being reachable by omission — an
        accidental unprotected position is unbounded loss.
        """
        ...

    async def close_position(
        self, position_id: str, *, quantity: Decimal | None = None
    ) -> OrderAck:
        """Close all or part of a position.

        ``quantity`` of ``None`` closes it entirely. A partial close must submit
        a reduce-only order where the venue supports one, so that a rounding
        difference cannot overshoot into a new position in the opposite
        direction.
        """
        ...

    async def fills_since(self, moment: datetime) -> list[Fill]:
        """Executions reported at or after ``moment``.

        Used to recover activity missed while the process was down. Must be
        inclusive of the boundary and safe to call with overlapping ranges — the
        caller deduplicates on broker identifiers, so returning a fill twice is
        harmless while omitting one is not.
        """
        ...

    @property
    def name(self) -> str:
        """Short identifier for logs and the dashboard, e.g. ``"oanda"``."""
        ...

    @property
    def is_connected(self) -> bool:
        """Whether a usable session currently exists."""
        ...

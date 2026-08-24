"""Account state, as reported by the broker.

The numbers the risk manager sizes against. Three of them are routinely
confused, and the difference decides whether a drawdown breaker fires:

*Balance* is settled cash. It moves only when a position closes.

*Equity* is balance plus open profit. It moves tick by tick.

*Free margin* is what remains available to open new positions after the broker
has reserved collateral for existing ones.

**Risk sizing and drawdown breakers key off equity, not balance.** A account
holding three losing positions has a balance that says nothing has happened yet
and an equity that says a third of the account is gone. Sizing the next trade
off balance means sizing it off money that is already committed to losing
trades — which is exactly how a bad day compounds into a bad week.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from apex.domain.money import Money
from apex.errors import DomainError
from apex.timeutil import ensure_utc

__all__ = ["AccountSnapshot"]

_HUNDRED = Decimal(100)


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    """Broker-reported account state at an instant.

    Every monetary field is in ``currency``; construction rejects a mismatch
    rather than letting a JPY margin figure sit beside a USD balance.

    Attributes:
        account_id: Broker account identifier.
        currency: The account's settlement currency.
        balance: Settled cash. Excludes open profit.
        equity: Balance plus unrealised profit on open positions.
        margin_used: Collateral the broker has reserved.
        margin_available: What remains for new positions.
        as_of: When the broker reported this.
        open_position_count: How many positions the broker says are open. Cheap
            to compare against our own count, and a mismatch is the earliest
            signal that reconciliation is needed.
    """

    account_id: str
    currency: str
    balance: Money
    equity: Money
    margin_used: Money
    margin_available: Money
    as_of: datetime
    open_position_count: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "currency", str(self.currency).strip().upper())
        object.__setattr__(self, "as_of", ensure_utc(self.as_of, field="as_of"))

        for name in ("balance", "equity", "margin_used", "margin_available"):
            money: Money = getattr(self, name)
            if money.currency != self.currency:
                raise DomainError(
                    f"account {self.account_id} is denominated in {self.currency} "
                    f"but {name} is in {money.currency}. Convert at the adapter "
                    "boundary; the domain will not guess a rate."
                )

        if self.open_position_count < 0:
            raise DomainError(
                f"open_position_count must not be negative, got {self.open_position_count}"
            )

    @property
    def unrealised_pnl(self) -> Money:
        """Open profit: the part of equity that is not yet real.

        A large positive value is not money in hand — it can evaporate before
        the position closes, and a strategy sizing off equity is already
        accounting for it.
        """
        return self.equity - self.balance

    @property
    def margin_level(self) -> Decimal | None:
        """Equity as a percentage of used margin.

        The number brokers issue margin calls against — commonly at 100% and
        forced liquidation ("stop out") somewhere near 50%, though the exact
        levels are broker-specific. ``None`` when nothing is open, because
        margin level is undefined rather than infinite.
        """
        if self.margin_used.is_zero:
            return None
        return _HUNDRED * self.equity.amount / self.margin_used.amount

    @property
    def free_margin_ratio(self) -> Decimal:
        """Available margin as a fraction of equity.

        Falls toward zero as positions accumulate. A portfolio cap expressed
        against this is broker-agnostic in a way that a fixed position count is
        not: five positions in EUR/USD and five in gold consume very different
        collateral.
        """
        if self.equity.amount <= 0:
            return Decimal(0)
        return self.margin_available.amount / self.equity.amount

    def drawdown_from(self, peak_equity: Money) -> Decimal:
        """Fractional drawdown from ``peak_equity``. Zero at or above the peak.

        The input to every circuit breaker. Expressed as a fraction (``0.03``
        for 3%) rather than a percentage, so it compares directly against the
        configured limits without a factor of 100 to get wrong.

        Args:
            peak_equity: Highest equity previously reached, in the account
                currency.

        Raises:
            DomainError: on a currency mismatch, or a non-positive peak — a
                peak of zero would make every drawdown infinite and trip the
                breaker permanently.
        """
        if peak_equity.currency != self.currency:
            raise DomainError(
                f"peak equity is in {peak_equity.currency}, account is in {self.currency}"
            )
        if peak_equity.amount <= 0:
            raise DomainError(
                f"peak equity must be positive, got {peak_equity.amount}. A zero "
                "peak makes every drawdown infinite and latches the breaker on."
            )
        if self.equity >= peak_equity:
            return Decimal(0)
        return (peak_equity.amount - self.equity.amount) / peak_equity.amount

    def __str__(self) -> str:
        return (
            f"{self.account_id}: equity {self.equity}, balance {self.balance}, "
            f"free margin {self.margin_available}, {self.open_position_count} open"
        )

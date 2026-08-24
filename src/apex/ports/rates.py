"""Currency conversion.

A EUR_USD trade earns USD; a USD_JPY trade earns JPY. An account denominated in
USD needs those converted before they can be added to a balance, and the
conversion needs a rate.

**There is no default rate of 1.0.** Assuming one is the same class of bug as
the stored pip value that mis-sized every JPY position in the previous system:
it produces a number, the number looks like money, and it is wrong by roughly a
factor of 150 on yen pairs. A missing rate raises.

This is a port because the answer differs by context. A backtest may hold rates
constant; a live engine should read them from the same feed it prices positions
with. Both satisfy the same protocol, so nothing above changes.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Protocol, runtime_checkable

from apex.domain.money import Money

__all__ = ["RateSource", "convert"]


@runtime_checkable
class RateSource(Protocol):
    """Supplies the rate to convert one currency into another."""

    def rate(self, from_currency: str, to_currency: str, at: datetime) -> Decimal:
        """Units of ``to_currency`` per one unit of ``from_currency``.

        Raises:
            DomainError: if the pair is unknown. Never returns a guess.
        """
        ...


def convert(amount: Money, to_currency: str, rates: RateSource, at: datetime) -> Money:
    """Convert ``amount`` into ``to_currency``."""
    target = to_currency.strip().upper()
    if amount.currency == target:
        return amount
    return Money(amount.amount * rates.rate(amount.currency, target, at), target)

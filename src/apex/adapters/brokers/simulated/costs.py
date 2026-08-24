"""Trading costs: spread, commission, financing.

Costs are where a backtest lies most cheaply. Leaving them out turns a strategy
that loses slowly into one that wins slowly, and the error scales with trade
frequency — so the strategies that look best are precisely the ones the omission
flatters most. Every cost here is charged explicitly, and every default is
pessimistic rather than representative.

All costs are computed in the instrument's **quote currency**. Converting to the
account currency happens once, at the account boundary, through a rate that must
be supplied — see :class:`~apex.adapters.brokers.simulated.rates.RateSource`.
Charging in mixed currencies and adding the results is how a JPY commission ends
up subtracted from a USD balance at face value.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Protocol, runtime_checkable

from apex.domain.instrument import Instrument
from apex.domain.money import Money, to_decimal
from apex.domain.types import Direction
from apex.errors import DomainError

__all__ = [
    "BasisPointsCommission",
    "CommissionModel",
    "FinancingModel",
    "NoCommission",
    "PerShareCommission",
    "PerUnitCommission",
    "Spread",
    "default_spread_for",
]


# ── Spread ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Spread:
    """The gap between bid and ask, expressed however the venue quotes it.

    Bar prices are treated as **mid**. A buy fills at mid plus half the spread,
    a sell at mid minus half. That is the correct reading for OANDA and most
    crypto feeds; a feed that publishes bid candles is already half a spread
    away from mid, and using it as mid understates every cost by that half.
    Set the source explicitly on the data adapter rather than guessing here.

    Args:
        pips: Spread in pips, for instruments that have a pip convention.
        basis_points: Spread as one hundredths of a percent of price, for
            instruments that do not — crypto and equities. A percentage-based
            spread is the right shape there because the tick is fixed while the
            price is not: one cent on a $5 stock is twenty times the cost it is
            on a $100 one.

    Raises:
        DomainError: if neither or both are given. A spread with two definitions
            has none.
    """

    pips: Decimal | None = None
    basis_points: Decimal | None = None

    def __post_init__(self) -> None:
        if (self.pips is None) == (self.basis_points is None):
            raise DomainError(
                "a spread is defined either in pips or in basis points, not both "
                "and not neither"
            )
        for name in ("pips", "basis_points"):
            value = getattr(self, name)
            if value is not None:
                exact = to_decimal(value, field=f"spread.{name}")
                if exact < 0:
                    raise DomainError(f"spread.{name} must not be negative, got {exact}")
                object.__setattr__(self, name, exact)

    def width(self, instrument: Instrument, price: Decimal) -> Decimal:
        """Full bid-to-ask width in price units.

        Raises:
            DomainError: if the spread is quoted in pips for an instrument with
                no pip convention. Guessing a pip size for a stock produces a
                cost that is wrong by orders of magnitude.
        """
        if self.basis_points is not None:
            return price * self.basis_points / Decimal(10_000)
        pips = self.pips
        if pips is None:  # pragma: no cover - __post_init__ guarantees one or the other
            raise DomainError("spread has neither a pip nor a basis-point definition")
        if instrument.pip_size is None:
            raise DomainError(
                f"{instrument.symbol} has no pip convention, so its spread must be "
                "given in basis points rather than pips"
            )
        return pips * instrument.pip_size

    def half(self, instrument: Instrument, price: Decimal) -> Decimal:
        return self.width(instrument, price) / 2


def default_spread_for(instrument: Instrument) -> Spread:
    """A deliberately pessimistic spread for an instrument with none configured.

    These are wider than a major pair trades at in London hours and narrower
    than it trades at over a rollover. They exist so that an unconfigured
    instrument costs *too much* rather than nothing: a backtest that silently
    assumed zero spread is worse than one that assumed a bad fill, because only
    the second is visible in the result.
    """
    from apex.domain.types import AssetClass

    if instrument.asset_class is AssetClass.FOREX:
        # JPY crosses and minors run wider than the majors; one figure covers
        # both badly, which is the intended direction of error.
        return Spread(pips=Decimal("1.5"))
    if instrument.asset_class is AssetClass.METAL:
        return Spread(pips=Decimal(30))
    if instrument.asset_class is AssetClass.CRYPTO:
        return Spread(basis_points=Decimal(10))
    return Spread(basis_points=Decimal(5))


# ── Commission ──────────────────────────────────────────────────────────────


@runtime_checkable
class CommissionModel(Protocol):
    """What a venue charges to execute.

    Charged per side, in the instrument's quote currency, and always as a
    positive number — the sign is applied by whatever debits it.
    """

    def charge(self, instrument: Instrument, quantity: Decimal, price: Decimal) -> Money:
        """Commission for filling ``quantity`` at ``price``."""
        ...


@dataclass(frozen=True, slots=True)
class NoCommission:
    """Zero commission, for venues that take their fee in the spread.

    Correct for most retail FX and CFD accounts. Explicit rather than implied:
    a commission model of ``None`` reads as "not configured yet".
    """

    def charge(self, instrument: Instrument, quantity: Decimal, price: Decimal) -> Money:
        del quantity, price
        return Money(Decimal(0), instrument.quote_currency)


@dataclass(frozen=True, slots=True)
class PerUnitCommission:
    """A rate per million units of the base currency. The FX ECN convention.

    Args:
        per_million: Charge per one million base units, per side, in the quote
            currency.
    """

    per_million: Decimal = Decimal("35")

    def charge(self, instrument: Instrument, quantity: Decimal, price: Decimal) -> Money:
        del price
        amount = abs(quantity) / Decimal(1_000_000) * self.per_million
        return Money(amount, instrument.quote_currency)


@dataclass(frozen=True, slots=True)
class PerShareCommission:
    """A rate per share with a per-order minimum. The US equity convention.

    The minimum is what makes small equity positions uneconomic, and leaving it
    out is how a backtest concludes that trading 12 shares at a time is
    profitable.
    """

    per_share: Decimal = Decimal("0.005")
    minimum: Decimal = Decimal("1.00")

    def charge(self, instrument: Instrument, quantity: Decimal, price: Decimal) -> Money:
        del price
        amount = max(abs(quantity) * self.per_share, self.minimum)
        return Money(amount, instrument.quote_currency)


@dataclass(frozen=True, slots=True)
class BasisPointsCommission:
    """A fraction of notional. The crypto exchange convention.

    Defaults to the **taker** fee. Maker rebates apply only to orders that rest
    on the book and are not guaranteed to fill; assuming them turns an
    unfillable backtest into a profitable one.
    """

    basis_points: Decimal = Decimal(10)

    def charge(self, instrument: Instrument, quantity: Decimal, price: Decimal) -> Money:
        notional = abs(quantity) * price
        return Money(notional * self.basis_points / Decimal(10_000), instrument.quote_currency)


# ── Financing ───────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class FinancingModel:
    """Overnight financing: swap on FX, borrow on shorts, funding on perpetuals.

    Args:
        long_rate_annual: Annual rate charged on a long position's notional.
            Positive means it costs money to hold.
        short_rate_annual: Annual rate on a short. Often negative on FX — a
            short in a high-yield currency earns carry.
        triple_swap_weekday: The weekday on which three days of financing are
            charged to cover the weekend, as ``Monday = 0``. Wednesday for spot
            FX, because settlement is T+2 and Wednesday's trade settles Friday.

            Missing this understates the cost of every position held over a
            Wednesday by two days, and a strategy that happens to hold midweek
            gets a systematic free ride.
        days_per_year: 365 by convention for most retail venues.
    """

    long_rate_annual: Decimal = Decimal(0)
    short_rate_annual: Decimal = Decimal(0)
    triple_swap_weekday: int | None = 2
    days_per_year: Decimal = Decimal(365)

    def charge(
        self,
        instrument: Instrument,
        quantity: Decimal,
        price: Decimal,
        direction: Direction,
        *,
        from_time: datetime,
        to_time: datetime,
    ) -> Money:
        """Financing accrued between two instants.

        Charged per rollover crossed, not per elapsed hour. A position opened at
        23:00 and closed at 01:00 crosses one rollover and pays a full day; one
        opened at 09:00 and closed at 17:00 crosses none and pays nothing. That
        is how venues actually bill it, and prorating by hours makes intraday
        strategies look more expensive than they are while making overnight ones
        look cheaper.

        Returns:
            A positive amount when financing costs money, negative when it earns.
        """
        if to_time < from_time:
            raise DomainError(
                f"financing window ends ({to_time.isoformat()}) before it starts "
                f"({from_time.isoformat()})"
            )
        rollovers = self._rollovers_between(from_time, to_time)
        if not rollovers:
            return Money(Decimal(0), instrument.quote_currency)

        rate = self.long_rate_annual if direction is Direction.LONG else self.short_rate_annual
        notional = abs(quantity) * price
        daily = notional * rate / self.days_per_year
        return Money(daily * Decimal(rollovers), instrument.quote_currency)

    def _rollovers_between(self, from_time: datetime, to_time: datetime) -> int:
        """How many days of financing accrue, counting the triple-swap weekday."""
        total = 0
        day = from_time.date()
        while day < to_time.date():
            day += timedelta(days=1)
            total += self._weight(day)
        return total

    def _weight(self, day: date) -> int:
        if self.triple_swap_weekday is not None and day.weekday() == self.triple_swap_weekday:
            return 3
        return 1

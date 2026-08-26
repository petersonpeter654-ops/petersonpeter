"""Tradeable instruments and their contract specifications.

**Two conventions defined here are absolute, and every other module depends on
them holding.**

*Quantity is always expressed in units of the base asset.* Currency units for
forex (10,000 EUR, not 0.1 lots), shares for equities, coins for crypto. Lots
are a broker-facing packaging detail: MetaTrader wants lots, OANDA wants units,
and the conversion happens in the adapter that talks to each. If lots leak into
the domain then position sizing has to know which broker it is sizing for, and
the risk manager stops being broker-independent.

*Pip value is never stored.* A pip's worth in account currency depends on a live
exchange rate, so it is computed at the moment of use from a rate the caller
supplies. The previous system stored a per-instrument pip value in a table;
those numbers were correct on the day they were written and drifted thereafter,
which systematically mis-sized every JPY and CHF position. :meth:`quote_value`
returns money in the *quote* currency and hands conversion to the caller, who is
the only one holding a current rate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Decimal
from typing import Final

from apex.domain.money import (
    Money,
    from_float,
    is_multiple_of,
    round_to_step,
    step_places,
    to_decimal,
)
from apex.domain.types import AssetClass
from apex.errors import InvalidInstrumentError

__all__ = [
    "Instrument",
    "InstrumentRegistry",
    "default_registry",
    "equity",
]

_SYMBOL_PATTERN: Final = re.compile(r"^[A-Z0-9][A-Z0-9._/-]{0,23}$")


@dataclass(frozen=True, slots=True)
class Instrument:
    """The contract specification for one tradeable symbol.

    Everything here is a hard constraint published by a venue. An order that
    violates any of it is rejected — and a rejection arrives seconds after the
    setup that justified the order, by which time the setup is gone. So these
    are checked before submission, not discovered after it.

    Attributes:
        symbol: Canonical identifier within this system. Broker-specific
            spellings (``EURUSD``, ``EUR/USD``, ``EUR_USD``) are mapped to this
            in the adapter, so one instrument has exactly one name everywhere
            above the adapter layer.
        asset_class: Determines calendar, gap behaviour and session handling.
        base_currency: What a positive quantity is denominated in. ``EUR`` for
            ``EUR_USD``; the ticker itself for an equity.
        quote_currency: What price and P&L are denominated in.
        tick_size: Minimum price increment. Prices must be exact multiples.
        quantity_step: Minimum quantity increment.
        min_quantity: Smallest quantity the venue accepts.
        max_quantity: Largest quantity in a single order, or ``None``.
        lot_size: Units per broker "lot". Adapter metadata only — nothing in
            the domain divides by it.
        pip_size: The conventional pip for this instrument, for *reporting*.
            ``0.0001`` on most FX pairs, ``0.01`` on JPY crosses. ``None``
            where the concept does not apply, as for equities.
        shortable: Whether a short position is permitted at all. False for
            most spot crypto and for equities on a hard-to-borrow list.
        description: Human label for the dashboard.
    """

    symbol: str
    asset_class: AssetClass
    base_currency: str
    quote_currency: str
    tick_size: Decimal
    quantity_step: Decimal
    min_quantity: Decimal
    max_quantity: Decimal | None = None
    lot_size: Decimal = field(default_factory=lambda: Decimal(1))
    pip_size: Decimal | None = None
    shortable: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        symbol = str(self.symbol).strip().upper()
        if not _SYMBOL_PATTERN.match(symbol):
            raise InvalidInstrumentError(
                f"symbol {self.symbol!r} is not a valid identifier "
                "(expected uppercase alphanumerics, optionally with . _ / -)"
            )
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "base_currency", str(self.base_currency).strip().upper())
        object.__setattr__(self, "quote_currency", str(self.quote_currency).strip().upper())

        for name in ("tick_size", "quantity_step", "min_quantity", "lot_size"):
            value = to_decimal(getattr(self, name), field=f"{symbol}.{name}")
            if value <= 0:
                raise InvalidInstrumentError(f"{symbol}.{name} must be positive, got {value}")
            object.__setattr__(self, name, value)

        if self.max_quantity is not None:
            max_qty = to_decimal(self.max_quantity, field=f"{symbol}.max_quantity")
            if max_qty < self.min_quantity:
                raise InvalidInstrumentError(
                    f"{symbol}.max_quantity ({max_qty}) is below min_quantity "
                    f"({self.min_quantity}); no order size would be valid"
                )
            object.__setattr__(self, "max_quantity", max_qty)

        if self.pip_size is not None:
            pip = to_decimal(self.pip_size, field=f"{symbol}.pip_size")
            if pip <= 0:
                raise InvalidInstrumentError(f"{symbol}.pip_size must be positive, got {pip}")
            if pip < self.tick_size:
                # A pip smaller than a tick means one of the two is wrong, and
                # every risk calculation expressed in pips would be nonsense.
                raise InvalidInstrumentError(
                    f"{symbol}.pip_size ({pip}) is smaller than tick_size "
                    f"({self.tick_size}); one of them is misconfigured"
                )
            object.__setattr__(self, "pip_size", pip)

        if not is_multiple_of(self.min_quantity, self.quantity_step):
            raise InvalidInstrumentError(
                f"{symbol}.min_quantity ({self.min_quantity}) is not a multiple of "
                f"quantity_step ({self.quantity_step}); the smallest legal order "
                "would be rejected"
            )

        if self.base_currency == self.quote_currency:
            raise InvalidInstrumentError(
                f"{symbol} has identical base and quote currency ({self.base_currency})"
            )

    # ── Price handling ──────────────────────────────────────────────────────

    @property
    def price_precision(self) -> int:
        """Decimal places implied by the tick size, for formatting."""
        return step_places(self.tick_size)

    @property
    def quantity_precision(self) -> int:
        return step_places(self.quantity_step)

    def round_price(self, price: Decimal, *, rounding: str = ROUND_HALF_EVEN) -> Decimal:
        """Snap ``price`` to the tick grid.

        Half-even by default. Directional rounding matters for stops and limits
        and is the caller's choice: a protective stop should round *away* from
        the entry so it is never tightened by rounding into a price the market
        can reach a tick earlier than intended.
        """
        return round_to_step(price, self.tick_size, rounding=rounding, field=f"{self.symbol} price")

    def to_price(self, value: float, *, rounding: str = ROUND_HALF_EVEN) -> Decimal:
        """Turn a computed statistic into a tradable price.

        The one sanctioned crossing from float back to ``Decimal``. Indicators
        compute in float because they are statistics; the moment one of their
        outputs becomes something a broker acts on — an ATR-derived stop, a
        Bollinger band used as a target — it must land exactly on the tick grid,
        or the order is rejected or silently re-priced by the venue.

        Args:
            value: A finite float. Infinity and NaN are rejected rather than
                propagated, because a NaN price passes every comparison and
                fails only at the broker.
            rounding: As :meth:`round_price` — direction is the caller's call.

        Raises:
            DomainError: if ``value`` is not finite.
        """
        exact = from_float(value, places=self.price_precision, field=f"{self.symbol} price")
        return self.round_price(exact, rounding=rounding)

    def is_valid_price(self, price: Decimal) -> bool:
        return price > 0 and is_multiple_of(price, self.tick_size)

    def round_quantity(self, quantity: Decimal) -> Decimal:
        """Snap ``quantity`` down to the volume grid.

        Always down. Rounding a computed size up exceeds the risk the manager
        authorised, and at the ``min_quantity`` boundary it converts "this setup
        is too small to trade" into a live position — which is precisely the
        trade that should not have been taken.
        """
        return round_to_step(
            quantity,
            self.quantity_step,
            rounding=ROUND_DOWN,
            field=f"{self.symbol} quantity",
        )

    def is_tradeable_quantity(self, quantity: Decimal) -> bool:
        """Whether ``quantity`` would be accepted by the venue as-is."""
        if quantity < self.min_quantity:
            return False
        if self.max_quantity is not None and quantity > self.max_quantity:
            return False
        return is_multiple_of(quantity, self.quantity_step)

    # ── Value arithmetic ────────────────────────────────────────────────────

    def quote_value(self, price_move: Decimal, quantity: Decimal) -> Money:
        """Value of a ``price_move`` on ``quantity`` units, in the quote currency.

        This is the single arithmetic identity behind position sizing, unrealised
        P&L and realised P&L. Because quantity is in base-asset units for every
        asset class, it really is this simple, and it is deliberately not
        parameterised by broker.

        The result is in the *quote* currency. Converting to account currency
        requires a live rate and is the caller's job — see
        :meth:`Money.convert_to`. Nothing is hardcoded here precisely so that
        nothing here can go stale.

        Args:
            price_move: A signed price difference, e.g. ``exit - entry``.
            quantity: Position size in base-asset units. Always positive;
                direction is carried by the sign of ``price_move``.
        """
        return Money(price_move * quantity, self.quote_currency)

    def pips(self, price_distance: Decimal) -> Decimal:
        """Express a price distance in pips, for display and logging.

        Raises:
            InvalidInstrumentError: if this instrument has no pip convention.
                Equities are quoted in cents and crypto in ticks; forcing a pip
                onto them produces a number nobody can interpret.
        """
        if self.pip_size is None:
            raise InvalidInstrumentError(
                f"{self.symbol} ({self.asset_class}) has no pip convention; "
                "report this distance in price or percent terms instead"
            )
        return price_distance / self.pip_size

    def from_pips(self, count: Decimal) -> Decimal:
        """Convert a pip count into a price distance."""
        if self.pip_size is None:
            raise InvalidInstrumentError(f"{self.symbol} has no pip convention")
        return count * self.pip_size

    @property
    def is_jpy_quoted(self) -> bool:
        """Whether the quote currency is JPY.

        Worth a named property because JPY pairs are the standing exception in
        forex — two decimal places instead of four — and untested code paths
        involving them are where sizing bugs concentrate.
        """
        return self.quote_currency == "JPY"

    def __str__(self) -> str:
        return self.symbol


def equity(
    ticker: str,
    *,
    currency: str = "USD",
    shortable: bool = True,
    description: str = "",
    tick_size: Decimal | str = "0.01",
) -> Instrument:
    """Build an :class:`Instrument` for a US-listed equity.

    Equities are not enumerated in a static table — the tradeable universe is
    thousands of names and changes with listings, delistings and ticker changes.
    The screener discovers them and calls this.

    Whole shares only. Fractional trading exists at some brokers but is
    marketed-order-only at most of them, which makes stop placement unreliable,
    and unreliable stops are worse than smaller positions.

    Args:
        ticker: Exchange ticker, e.g. ``AAPL`` or ``BRK.B``.
        currency: Listing currency.
        shortable: False for hard-to-borrow names. The screener sets this from
            broker data; assuming a short is available and discovering
            otherwise at submission wastes the setup.
        description: Company name for display.
        tick_size: ``0.01`` above one dollar. Sub-dollar US equities quote in
            ``0.0001`` increments under Reg NMS Rule 612, so a penny-stock
            screener must pass that explicitly.
    """
    return Instrument(
        symbol=ticker,
        asset_class=AssetClass.STOCK,
        base_currency=ticker.strip().upper().replace(".", ""),
        quote_currency=currency,
        tick_size=Decimal(str(tick_size)),
        quantity_step=Decimal(1),
        min_quantity=Decimal(1),
        lot_size=Decimal(1),
        pip_size=None,
        shortable=shortable,
        description=description or ticker.strip().upper(),
    )


class InstrumentRegistry:
    """Lookup from canonical symbol to :class:`Instrument`.

    Populated at startup: seeded with the well-known specifications below, then
    overwritten by whatever the broker publishes. Broker data always wins —
    venues change minimum sizes and tick increments, and a stale local table
    that disagrees produces rejections that look like network faults.

    Not thread-safe for writes. Registration happens once during startup, before
    any engine task exists; reads afterwards are lock-free by construction.
    """

    __slots__ = ("_by_symbol",)

    def __init__(self, instruments: list[Instrument] | None = None) -> None:
        self._by_symbol: dict[str, Instrument] = {}
        for instrument in instruments or []:
            self.register(instrument)

    def register(self, instrument: Instrument, *, replace: bool = True) -> None:
        """Add or update an instrument.

        Args:
            instrument: The specification to store.
            replace: When False, registering an existing symbol raises. Use
                that when merging two sources that must not disagree.
        """
        existing = self._by_symbol.get(instrument.symbol)
        if existing is not None and not replace and existing != instrument:
            raise InvalidInstrumentError(
                f"conflicting specifications registered for {instrument.symbol}"
            )
        self._by_symbol[instrument.symbol] = instrument

    def get(self, symbol: str) -> Instrument:
        """Return the instrument for ``symbol``.

        Raises:
            InvalidInstrumentError: if unknown. Never returns a default — a
                guessed tick size or minimum quantity produces orders the venue
                rejects, or worse, accepts at the wrong size.
        """
        normalised = str(symbol).strip().upper()
        instrument = self._by_symbol.get(normalised)
        if instrument is None:
            raise InvalidInstrumentError(
                f"unknown instrument {symbol!r}. Register its specification "
                "before trading it; this system does not guess contract details."
            )
        return instrument

    def find(self, symbol: str) -> Instrument | None:
        """Return the instrument for ``symbol``, or ``None`` if unknown."""
        return self._by_symbol.get(str(symbol).strip().upper())

    def by_asset_class(self, asset_class: AssetClass) -> list[Instrument]:
        return sorted(
            (i for i in self._by_symbol.values() if i.asset_class is asset_class),
            key=lambda i: i.symbol,
        )

    def symbols(self) -> list[str]:
        return sorted(self._by_symbol)

    def __contains__(self, symbol: object) -> bool:
        return isinstance(symbol, str) and symbol.strip().upper() in self._by_symbol

    def __len__(self) -> int:
        return len(self._by_symbol)


# Spot FX specifications: (symbol, base, quote, description).
#
# Tick and pip follow from the quote currency and are derived rather than
# repeated: JPY crosses quote to three decimals with a 0.01 pip, everything else
# to five with a 0.0001 pip. Deriving it means a new JPY cross cannot be added
# with the wrong precision, which is exactly the mistake that mis-sizes a
# position by a factor of a hundred.
_FX_SPECS: Final = (
    ("EUR_USD", "EUR", "USD", "Euro / US Dollar"),
    ("GBP_USD", "GBP", "USD", "British Pound / US Dollar"),
    ("USD_JPY", "USD", "JPY", "US Dollar / Japanese Yen"),
    ("USD_CHF", "USD", "CHF", "US Dollar / Swiss Franc"),
    ("AUD_USD", "AUD", "USD", "Australian Dollar / US Dollar"),
    ("USD_CAD", "USD", "CAD", "US Dollar / Canadian Dollar"),
    ("NZD_USD", "NZD", "USD", "New Zealand Dollar / US Dollar"),
    ("EUR_GBP", "EUR", "GBP", "Euro / British Pound"),
    ("EUR_JPY", "EUR", "JPY", "Euro / Japanese Yen"),
    ("GBP_JPY", "GBP", "JPY", "British Pound / Japanese Yen"),
    ("AUD_JPY", "AUD", "JPY", "Australian Dollar / Japanese Yen"),
    ("EUR_CHF", "EUR", "CHF", "Euro / Swiss Franc"),
    # Crosses added 2026-08-26. Their absence was not a gap in coverage but a
    # source of wrong answers: `apex backtest` synthesises an EQUITY for a
    # symbol the registry does not know, so AUD/NZD at 1.15 was modelled as a
    # share with one-cent ticks and a contract size of one. Every stop and
    # target rounded onto a cent grid, which either raised
    # `DomainError: ... on the losing side` and killed the run, or produced a
    # cell whose numbers were about a share that does not exist. Seven of
    # nineteen pairs in the forex sweep were measured that way.
    ("CAD_JPY", "CAD", "JPY", "Canadian Dollar / Japanese Yen"),
    ("CHF_JPY", "CHF", "JPY", "Swiss Franc / Japanese Yen"),
    ("EUR_AUD", "EUR", "AUD", "Euro / Australian Dollar"),
    ("GBP_AUD", "GBP", "AUD", "British Pound / Australian Dollar"),
    ("AUD_NZD", "AUD", "NZD", "Australian Dollar / New Zealand Dollar"),
    ("EUR_CAD", "EUR", "CAD", "Euro / Canadian Dollar"),
    ("GBP_CAD", "GBP", "CAD", "British Pound / Canadian Dollar"),
)


def _fx(symbol: str, base: str, quote: str, description: str) -> Instrument:
    """Build a spot FX instrument with precision derived from the quote currency.

    Minimum size of one currency unit matches OANDA, which trades in units.
    Brokers that trade in lots divide by ``lot_size`` in their own adapter.
    """
    jpy = quote == "JPY"
    return Instrument(
        symbol=symbol,
        asset_class=AssetClass.FOREX,
        base_currency=base,
        quote_currency=quote,
        tick_size=Decimal("0.001") if jpy else Decimal("0.00001"),
        quantity_step=Decimal(1),
        min_quantity=Decimal(1),
        max_quantity=Decimal(100_000_000),
        lot_size=Decimal(100_000),
        pip_size=Decimal("0.01") if jpy else Decimal("0.0001"),
        description=description,
    )


def default_registry() -> InstrumentRegistry:
    """A registry seeded with commonly traded instruments.

    A *fallback*, not a source of truth. It exists so the simulated broker and
    the test suite have real contract specifications without a network call. In
    live operation the broker adapter re-registers everything it publishes, and
    those values take precedence.

    Equities are absent by design: the universe is discovered by the screener,
    not enumerated here. See :func:`equity`.
    """
    return InstrumentRegistry(
        [
            *(_fx(*spec) for spec in _FX_SPECS),
            # ── Metals ──────────────────────────────────────────────────────
            # Quoted per troy ounce. A "pip" on gold is conventionally 0.1, so
            # a 100-pip stop is $10 of price — an entirely different magnitude
            # from 100 pips on EUR/USD. Reports say "price" for metals.
            Instrument(
                symbol="XAU_USD",
                asset_class=AssetClass.METAL,
                base_currency="XAU",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("1"),
                min_quantity=Decimal("1"),
                max_quantity=Decimal("50000"),
                lot_size=Decimal("100"),
                pip_size=Decimal("0.1"),
                description="Gold / US Dollar (per troy ounce)",
            ),
            Instrument(
                symbol="XAG_USD",
                asset_class=AssetClass.METAL,
                base_currency="XAG",
                quote_currency="USD",
                tick_size=Decimal("0.001"),
                quantity_step=Decimal("1"),
                min_quantity=Decimal("1"),
                max_quantity=Decimal("1000000"),
                lot_size=Decimal("5000"),
                pip_size=Decimal("0.01"),
                description="Silver / US Dollar (per troy ounce)",
            ),

            # ── Industrial metals ───────────────────────────────────────────
            # Specs READ FROM THE VENUE on 2026-08-26 rather than assumed:
            # two decimals, 0.01 tick, 0.01 minimum lot. Platinum and palladium
            # carry a 100-unit contract like the precious metals; copper,
            # aluminium, nickel, lead and zinc are quoted per tonne with a
            # contract of 1. Absent from the registry, `apex backtest`
            # synthesises an EQUITY, which is how seven currency crosses came to
            # be measured as shares with one-cent ticks.
            Instrument(
                symbol="XPT_USD",
                asset_class=AssetClass.METAL,
                base_currency="XPT",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.01"),
                min_quantity=Decimal("0.01"),
                max_quantity=Decimal("10000"),
                lot_size=Decimal("100"),
                pip_size=Decimal("0.01"),
                description="Platinum / US Dollar",
            ),
            Instrument(
                symbol="XPD_USD",
                asset_class=AssetClass.METAL,
                base_currency="XPD",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.01"),
                min_quantity=Decimal("0.01"),
                max_quantity=Decimal("10000"),
                lot_size=Decimal("100"),
                pip_size=Decimal("0.01"),
                description="Palladium / US Dollar",
            ),
            Instrument(
                symbol="XCU_USD",
                asset_class=AssetClass.METAL,
                base_currency="XCU",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.01"),
                min_quantity=Decimal("0.01"),
                max_quantity=Decimal("10000"),
                lot_size=Decimal("1"),
                pip_size=Decimal("0.01"),
                description="Copper / US Dollar (per tonne)",
            ),
            Instrument(
                symbol="XAL_USD",
                asset_class=AssetClass.METAL,
                base_currency="XAL",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.01"),
                min_quantity=Decimal("0.01"),
                max_quantity=Decimal("10000"),
                lot_size=Decimal("1"),
                pip_size=Decimal("0.01"),
                description="Aluminium / US Dollar (per tonne)",
            ),
            Instrument(
                symbol="XNI_USD",
                asset_class=AssetClass.METAL,
                base_currency="XNI",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.01"),
                min_quantity=Decimal("0.01"),
                max_quantity=Decimal("10000"),
                lot_size=Decimal("1"),
                pip_size=Decimal("0.01"),
                description="Nickel / US Dollar (per tonne)",
            ),
            Instrument(
                symbol="XPB_USD",
                asset_class=AssetClass.METAL,
                base_currency="XPB",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.01"),
                min_quantity=Decimal("0.01"),
                max_quantity=Decimal("10000"),
                lot_size=Decimal("1"),
                pip_size=Decimal("0.01"),
                description="Lead / US Dollar (per tonne)",
            ),
            Instrument(
                symbol="XZN_USD",
                asset_class=AssetClass.METAL,
                base_currency="XZN",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.01"),
                min_quantity=Decimal("0.01"),
                max_quantity=Decimal("10000"),
                lot_size=Decimal("1"),
                pip_size=Decimal("0.01"),
                description="Zinc / US Dollar (per tonne)",
            ),
            # ── Crypto ──────────────────────────────────────────────────────
            # Fractional quantities, so quantity_step is far below 1. Sizing
            # that assumes whole units silently rounds a valid position to zero.
            Instrument(
                symbol="BTC_USD",
                asset_class=AssetClass.CRYPTO,
                base_currency="BTC",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.00001"),
                min_quantity=Decimal("0.0001"),
                max_quantity=Decimal("100"),
                lot_size=Decimal(1),
                pip_size=None,
                description="Bitcoin / US Dollar",
            ),
            Instrument(
                symbol="XRP_USD",
                asset_class=AssetClass.CRYPTO,
                base_currency="XRP",
                quote_currency="USD",
                tick_size=Decimal("0.00001"),
                quantity_step=Decimal("10"),
                min_quantity=Decimal("20"),
                max_quantity=Decimal(5000000),
                lot_size=Decimal(1),
                pip_size=None,
                description="Ripple / US Dollar",
            ),
            Instrument(
                symbol="LTC_USD",
                asset_class=AssetClass.CRYPTO,
                base_currency="LTC",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.01"),
                min_quantity=Decimal("0.1"),
                max_quantity=Decimal(10000),
                lot_size=Decimal(1),
                pip_size=None,
                description="Litecoin / US Dollar",
            ),
            Instrument(
                symbol="BCH_USD",
                asset_class=AssetClass.CRYPTO,
                base_currency="BCH",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.01"),
                min_quantity=Decimal("0.1"),
                max_quantity=Decimal(10000),
                lot_size=Decimal(1),
                pip_size=None,
                description="Bitcoin Cash / US Dollar",
            ),
            Instrument(
                symbol="SOL_USD",
                asset_class=AssetClass.CRYPTO,
                base_currency="SOL",
                quote_currency="USD",
                tick_size=Decimal("0.0001"),
                quantity_step=Decimal("0.1"),
                min_quantity=Decimal("0.1"),
                max_quantity=Decimal(100000),
                lot_size=Decimal(1),
                pip_size=None,
                description="Solana / US Dollar",
            ),
            Instrument(
                symbol="BNB_USD",
                asset_class=AssetClass.CRYPTO,
                base_currency="BNB",
                quote_currency="USD",
                tick_size=Decimal("0.001"),
                quantity_step=Decimal("0.1"),
                min_quantity=Decimal("0.1"),
                max_quantity=Decimal(100000),
                lot_size=Decimal(1),
                pip_size=None,
                description="Binance Coin / US Dollar",
            ),
            Instrument(
                symbol="ETH_USD",
                asset_class=AssetClass.CRYPTO,
                base_currency="ETH",
                quote_currency="USD",
                tick_size=Decimal("0.01"),
                quantity_step=Decimal("0.0001"),
                min_quantity=Decimal("0.001"),
                max_quantity=Decimal("1000"),
                lot_size=Decimal(1),
                pip_size=None,
                description="Ethereum / US Dollar",
            ),
        ]
    )

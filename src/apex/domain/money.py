"""Exact decimal arithmetic for prices, quantities and money.

**The rule this module enforces: anything that becomes a number a broker acts
on, or a number a human reconciles against a statement, is a ``Decimal``.**

Binary floating point cannot represent 0.1, and the error compounds. Two
concrete failure modes this has caused in real systems:

*Silent size drift.* ``0.1 + 0.2 == 0.30000000000000004``. Accumulate position
quantity across partial fills in float and the running total eventually fails an
equality check against the broker's, which trips reconciliation and halts
trading — on a discrepancy that does not exist.

*Rejected orders.* Brokers validate that a price is an exact multiple of the
tick size. ``1.1 / 0.0001`` in float is ``11000.000000000002``; rounding that
back gives a price the broker refuses, and the rejection arrives after the
setup has gone.

The counterpart rule: **indicator statistics may use float.** An ATR is an
estimate; its fourteenth decimal place is noise either way, and float is an
order of magnitude faster over the tens of thousands of bars a backtest walks.
The boundary is crossed in exactly one direction — a float indicator value is
converted to ``Decimal`` when it is used to *compute a price*, never the
reverse. See :func:`from_float`, which requires you to name the precision you
are asserting.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import (
    ROUND_DOWN,
    ROUND_HALF_EVEN,
    Decimal,
    InvalidOperation,
)
from typing import Final

from apex.errors import DomainError

__all__ = [
    "ROUND_DOWN",
    "ROUND_HALF_EVEN",
    "Money",
    "from_float",
    "is_multiple_of",
    "round_to_step",
    "step_places",
    "to_decimal",
]

ZERO: Final = Decimal(0)
ONE: Final = Decimal(1)

# Currencies and crypto symbols. Three letters covers ISO 4217 (USD, JPY); the
# upper bound accommodates crypto tickers like USDT, WBTC and MATIC.
_MIN_CURRENCY_LEN: Final = 2
_MAX_CURRENCY_LEN: Final = 10


def to_decimal(value: Decimal | int | str, *, field: str = "value") -> Decimal:
    """Convert an exact numeric representation to :class:`Decimal`.

    Accepts ``Decimal``, ``int`` and ``str``. **Rejects ``float``** — that
    conversion is lossy and must be made deliberately via :func:`from_float`,
    which forces the caller to state the precision they believe the value has.

    Args:
        value: An exactly-representable numeric value.
        field: Name used in error messages, so a failure identifies its source.

    Raises:
        DomainError: if ``value`` is a float, or is not parseable as a number.
    """
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise DomainError(f"{field} must be a finite number, got {value}")
        return value
    if isinstance(value, bool):
        # bool is a subclass of int. Silently reading True as 1 for a quantity
        # or a price is never what the caller meant.
        raise DomainError(f"{field} must be a number, got bool")
    if isinstance(value, int):
        return Decimal(value)
    # Widened deliberately. The annotation already excludes float, so mypy
    # catches static callers; this guard catches the dynamic ones that matter
    # more — YAML, JSON and vendor payloads, where a price arrives as a float
    # with no type checker in sight.
    dynamic: object = value
    if isinstance(dynamic, float):
        raise DomainError(
            f"{field} was passed as float ({value!r}). Floats cannot represent "
            "decimal prices exactly. Use a str/Decimal literal, or from_float() "
            "if this really is a statistic being converted to a price."
        )
    try:
        parsed = Decimal(str(value).strip())
    except (InvalidOperation, ValueError, ArithmeticError) as exc:
        raise DomainError(f"{field} is not a valid number: {value!r}") from exc
    if not parsed.is_finite():
        raise DomainError(f"{field} must be a finite number, got {value!r}")
    return parsed


def from_float(value: float, *, places: int, field: str = "value") -> Decimal:
    """Convert a float statistic to a ``Decimal`` at a declared precision.

    This is the one sanctioned crossing from the float world (indicators) into
    the decimal world (prices, quantities, money). ``places`` is mandatory: it
    is the caller asserting how many digits of the float are meaningful, which
    is a claim only the caller can make. An ATR on EUR/USD is meaningful to five
    places; the same call on USD/JPY is meaningful to three.

    Args:
        value: A finite float.
        places: Decimal places to retain. Digits beyond this are noise and are
            discarded by banker's rounding.
        field: Name used in error messages.

    Raises:
        DomainError: if ``value`` is NaN or infinite — which in practice means
            an indicator divided by zero, and must not be allowed to propagate
            into a price.
    """
    if places < 0:
        raise DomainError(f"places must be non-negative, got {places}")
    try:
        converted = Decimal(repr(float(value)))
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise DomainError(f"{field} is not a finite float: {value!r}") from exc
    if not converted.is_finite():
        raise DomainError(
            f"{field} is {value!r}, which usually means an indicator divided by "
            "zero. Refusing to turn it into a price."
        )
    return converted.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN)


def round_to_step(
    value: Decimal,
    step: Decimal,
    *,
    rounding: str = ROUND_HALF_EVEN,
    field: str = "value",
) -> Decimal:
    """Round ``value`` to the nearest multiple of ``step``.

    Used for two distinct jobs, with different rounding for each:

    *Prices* round half-even to the instrument tick size. Half-even rather than
    half-up because half-up biases every rounded price upward, which over
    thousands of fills is a systematic drift in one direction.

    *Quantities* round **down** to the volume step (pass ``ROUND_DOWN``). Never
    up: rounding a computed size up means risking more than the risk manager
    authorised, and at the minimum volume boundary it turns a "too small to
    trade" into a live position.

    Args:
        value: The value to round.
        step: The increment to round to. Must be positive.
        rounding: A ``decimal`` rounding mode constant.
        field: Name used in error messages.

    Raises:
        DomainError: if ``step`` is not positive.
    """
    if step <= 0:
        raise DomainError(f"step for {field} must be positive, got {step}")
    multiples = (value / step).quantize(ONE, rounding=rounding)
    return (multiples * step).quantize(step)


def is_multiple_of(value: Decimal, step: Decimal) -> bool:
    """Return whether ``value`` is an exact multiple of ``step``.

    The pre-flight check that stops a broker rejecting a price for violating
    tick size — a rejection that otherwise arrives seconds after the setup has
    already moved.
    """
    if step <= 0:
        raise DomainError(f"step must be positive, got {step}")
    return value % step == 0


def step_places(step: Decimal) -> int:
    """Return the number of decimal places implied by ``step``.

    ``0.0001`` gives 4, ``0.01`` gives 2, ``0.25`` gives 2, ``1`` gives 0. Used
    for formatting prices for display and for broker payloads that want a fixed
    string precision.
    """
    exponent = step.normalize().as_tuple().exponent
    if not isinstance(exponent, int):  # pragma: no cover - only for NaN/Inf
        raise DomainError(f"step has no finite exponent: {step}")
    return max(0, -exponent)


def _validate_currency(code: str) -> str:
    if not isinstance(code, str):
        raise DomainError(f"currency must be a string, got {type(code).__name__}")
    normalised = code.strip().upper()
    if not (_MIN_CURRENCY_LEN <= len(normalised) <= _MAX_CURRENCY_LEN):
        raise DomainError(f"currency code has implausible length: {code!r}")
    if not normalised.isalnum():
        raise DomainError(f"currency code must be alphanumeric, got {code!r}")
    return normalised


@dataclass(frozen=True, slots=True, order=False)
class Money:
    """An amount in a specific currency.

    The currency is part of the value, not context the caller is expected to
    remember. Arithmetic between different currencies raises rather than
    producing a number — a JPY profit added to a USD profit is meaningless, and
    without this it is also invisible: the sum is a plausible-looking float that
    reaches the dashboard as account P&L.

    This matters more than it sounds. A forex account holds positions quoted in
    JPY, CHF and CAD simultaneously; per-trade P&L is naturally computed in the
    quote currency and must be explicitly converted before it can be summed.
    :meth:`convert_to` is the only way across, and it demands a rate.
    """

    amount: Decimal
    currency: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", to_decimal(self.amount, field="amount"))
        object.__setattr__(self, "currency", _validate_currency(self.currency))

    @classmethod
    def zero(cls, currency: str) -> Money:
        """A zero balance in ``currency``."""
        return cls(ZERO, currency)

    def _require_same_currency(self, other: Money, op: str) -> None:
        if self.currency != other.currency:
            raise DomainError(
                f"cannot {op} {self.currency} and {other.currency}. "
                "Convert to a common currency with convert_to() first."
            )

    def __add__(self, other: Money) -> Money:
        self._require_same_currency(other, "add")
        return Money(self.amount + other.amount, self.currency)

    def __sub__(self, other: Money) -> Money:
        self._require_same_currency(other, "subtract")
        return Money(self.amount - other.amount, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.amount, self.currency)

    def __abs__(self) -> Money:
        return Money(abs(self.amount), self.currency)

    def __mul__(self, factor: Decimal | int) -> Money:
        return Money(self.amount * to_decimal(factor, field="factor"), self.currency)

    __rmul__ = __mul__

    def __truediv__(self, divisor: Decimal | int) -> Money:
        value = to_decimal(divisor, field="divisor")
        if value == 0:
            raise DomainError("cannot divide money by zero")
        return Money(self.amount / value, self.currency)

    def __lt__(self, other: Money) -> bool:
        self._require_same_currency(other, "compare")
        return self.amount < other.amount

    def __le__(self, other: Money) -> bool:
        self._require_same_currency(other, "compare")
        return self.amount <= other.amount

    def __gt__(self, other: Money) -> bool:
        self._require_same_currency(other, "compare")
        return self.amount > other.amount

    def __ge__(self, other: Money) -> bool:
        self._require_same_currency(other, "compare")
        return self.amount >= other.amount

    def convert_to(self, currency: str, rate: Decimal) -> Money:
        """Convert to ``currency`` at ``rate`` units of target per unit of self.

        The rate is always supplied by the caller, never looked up here — the
        domain has no I/O and no opinion about where FX rates come from. This is
        deliberate: the previous system hardcoded per-instrument conversion
        values, which went stale and mis-sized every JPY position it opened.

        Args:
            currency: Target currency code.
            rate: Price of one unit of ``self.currency`` in ``currency``.
        """
        converted_rate = to_decimal(rate, field="rate")
        if converted_rate <= 0:
            raise DomainError(f"conversion rate must be positive, got {rate}")
        target = _validate_currency(currency)
        if target == self.currency:
            return self
        return Money(self.amount * converted_rate, target)

    def quantize(self, places: int = 2) -> Money:
        """Round to ``places`` decimal places, for display or persistence."""
        return Money(
            self.amount.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN),
            self.currency,
        )

    @property
    def is_zero(self) -> bool:
        return self.amount == 0

    def __str__(self) -> str:
        return f"{self.amount} {self.currency}"

"""Django field types that survive the round trip.

A trading database must never turn a price into a float, must
never return a timestamp without a timezone, and must never hand back a bare
string where the code above expects an enum. None of the three is something
Django's stock fields prevent.

``DecimalField`` is not sufficient on its own. On SQLite Django stores decimals
in a column with NUMERIC affinity, which SQLite converts to a 64-bit float — so
``1.10005`` comes back as something very close to ``1.10005``, and "very close"
is not a price. :class:`AmountField` stores text there instead.

``DateTimeField`` with ``USE_TZ = True`` gets timezone handling nearly right,
but "nearly" is doing work: it *warns* about a naive datetime and stores it
anyway, interpreted in the current timezone. :class:`UTCTimestampField` refuses
it. A bar timestamped naively is a candle shifted by the server's offset, and
every indicator computed from it is then wrong in a way no test would catch.

``CharField(choices=...)`` stores an enum's value and returns a ``str``. Every
comparison in this system is written ``position.direction is Direction.LONG``,
which against a string is silently ``False`` — the worst available failure,
because it reads as "no long positions" rather than as an error.
:class:`EnumField` converts back.

**Nullable columns get their own classes.** ``AmountField`` is ``Decimal``;
``NullableAmountField`` is ``Decimal | None``. That mirrors the distinction
SQLAlchemy expressed as ``Mapped[Decimal]`` versus ``Mapped[Decimal | None]``,
and it is worth the extra name: this codebase treats "absent" and "zero" as
different facts everywhere else, and a type system that cannot tell them apart
would let the difference erode here first.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any

import django_stubs_ext
from django.db import models

from apex.domain.money import to_decimal
from apex.timeutil import ensure_utc

# Django's generics exist only in its type stubs; at runtime ``Field`` is not
# subscriptable, so the parameterised base classes below would raise on import.
# This makes them legal at runtime too, and it lives here rather than in the
# settings module because *here* is where the need is — a field module imported
# before Django's settings would otherwise fail with a type error that says
# nothing about what is actually missing.
django_stubs_ext.monkeypatch()

__all__ = [
    "AmountField",
    "EnumField",
    "JSONTextField",
    "NullableAmountField",
    "NullableEnumField",
    "NullableUTCTimestampField",
    "UTCTimestampField",
]

AMOUNT_PRECISION = 28
"""Total significant digits. Comfortably holds a crypto notional in satoshis."""

AMOUNT_SCALE = 12
"""Digits after the point. Deeper than any venue quotes, so nothing is truncated."""

_SQLITE_AMOUNT_WIDTH = 48
"""Characters reserved for an amount stored as text on SQLite."""


class _ExactAmount:
    """The conversion half of an amount column.

    Separated from the field class only so that the nullable and non-nullable
    variants can declare different types while sharing one implementation.
    """

    name: str

    def db_type(self, connection: Any) -> str:
        if connection.vendor == "sqlite":
            return f"varchar({_SQLITE_AMOUNT_WIDTH})"
        return f"numeric({AMOUNT_PRECISION}, {AMOUNT_SCALE})"

    def get_prep_value(self, value: Any) -> Any:
        """Convert on the way in, refusing floats.

        :func:`~apex.domain.money.to_decimal` rejects ``float`` outright. A float
        arriving here means something upstream skipped the conversion boundary,
        and writing it would make the rounding error permanent — which is worse
        than the error, because it survives the fix.
        """
        if value is None:
            return None
        return to_decimal(value, field=getattr(self, "name", None) or "amount")

    def get_db_prep_value(
        self, value: Any, connection: Any, prepared: bool = False
    ) -> Any:
        exact = value if prepared else self.get_prep_value(value)
        if exact is None:
            return None
        return str(exact) if connection.vendor == "sqlite" else exact

    def from_db_value(self, value: Any, expression: Any, connection: Any) -> Any:
        """Rebuild the exact value from whichever representation was stored."""
        del expression, connection
        if value is None:
            return None
        if isinstance(value, Decimal):
            return value
        return to_decimal(str(value), field=getattr(self, "name", None) or "amount")

    def to_python(self, value: Any) -> Any:
        if value is None or isinstance(value, Decimal):
            return value
        return to_decimal(value, field=getattr(self, "name", None) or "amount")


class AmountField(_ExactAmount, models.Field[Decimal, Decimal]):
    """An exact decimal that is always present: money, price or quantity.

    ``numeric(28, 12)`` on PostgreSQL, which is exact and fully orderable.
    **Text on SQLite**, because SQLite has no decimal type and its numeric
    affinity is a float.

    The cost of that is real and worth stating rather than discovering: **amount
    columns cannot be ordered, compared or summed in SQL on SQLite**, because
    they sort lexically and ``"9"`` outranks ``"10"``. Repositories aggregate
    amounts in Python for exactly this reason. PostgreSQL is what production
    runs; SQLite is for tests and single-user development.
    """

    description = "Exact decimal amount"


class NullableAmountField(_ExactAmount, models.Field[Decimal | None, Decimal | None]):
    """An exact decimal that may be absent.

    Absent is not zero. A position whose ``initial_risk`` was never reported has
    unknown risk, and reporting zero there would read as "nothing at stake" —
    which is the most dangerous available wrong answer and the reason this is a
    separate type rather than a flag.
    """

    description = "Exact decimal amount, optional"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("null", True)
        kwargs.setdefault("blank", True)
        super().__init__(*args, **kwargs)


class _UTCInstant:
    """The conversion half of a timestamp column."""

    name: str

    def get_prep_value(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, datetime):
            return ensure_utc(value, field=getattr(self, "name", None) or "timestamp")
        return super().get_prep_value(value)  # type: ignore[misc]

    def from_db_value(self, value: Any, expression: Any, connection: Any) -> Any:
        """Reattach UTC on the way out.

        SQLite has no timezone type, so Django hands back whatever it stored.
        With ``USE_TZ = True`` that is already UTC; stamping it explicitly means
        nothing downstream has to know which backend it came from.
        """
        del expression, connection
        if value is None:
            return None
        return ensure_utc(value, field=getattr(self, "name", None) or "timestamp")


class UTCTimestampField(_UTCInstant, models.DateTimeField[datetime, datetime]):
    """An instant, always timezone-aware, always UTC.

    Django would accept a naive datetime with a warning and interpret it in the
    active timezone. That is a guess, and here it is a guess about when a candle
    closed or a fill executed — so this refuses instead. The refusal is loud,
    immediate and at the boundary, which is the only place it can still be
    cheap.
    """

    description = "UTC instant"


class NullableUTCTimestampField(
    _UTCInstant, models.DateTimeField[datetime | None, datetime | None]
):
    """An instant that may not have happened yet.

    A position that has not closed, a command nobody has claimed, an alert
    nobody has acknowledged. Null means "not yet", which no sentinel date can
    express without being mistaken for a real one.
    """

    description = "UTC instant, optional"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("null", True)
        kwargs.setdefault("blank", True)
        super().__init__(*args, **kwargs)


class JSONTextField(models.JSONField[Any]):
    """JSON, stored as text on both backends.

    Django's ``JSONField`` uses ``jsonb`` on PostgreSQL, which is faster and
    also silently reorders keys and collapses duplicates. Every use of this in
    the schema is an audit payload — a command an operator queued, the context
    of an alert — and an audit record that is not byte-identical to what was
    submitted is a weaker record than one that is.
    """

    def db_type(self, connection: Any) -> str:
        del connection
        return "text"


class _EnumConversion[E: Enum]:
    """The conversion half of an enum column.

    Stores the enum's *value* — ``"long"``, not ``"LONG"`` — so the same string
    appears in the database, in the domain and in the JSON API, and a person
    querying at three in the morning reads what they expect.

    Deliberately a varchar with choices rather than a native database enum:
    adding a value to a native enum needs a migration and a table lock, and
    adding one here needs neither.
    """

    enum_class: type[E]

    def from_db_value(self, value: Any, expression: Any, connection: Any) -> Any:
        del expression, connection
        return self.to_python(value)

    def to_python(self, value: Any) -> Any:
        """Return the enum member, never the bare string.

        The whole reason this class exists. Every comparison in this system is
        written ``position.direction is Direction.LONG``; against a string that
        is silently ``False``, which reads as "no long positions" rather than as
        an error.
        """
        if value is None or isinstance(value, self.enum_class):
            return value
        return self.enum_class(value)

    def get_prep_value(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, Enum):
            return str(value.value)
        # Validated rather than passed through: a typo'd literal would otherwise
        # be stored and only fail when something later tried to read it back.
        return str(self.enum_class(value).value)

    def deconstruct(self) -> tuple[str, str, list[Any], dict[str, Any]]:
        name, path, args, kwargs = super().deconstruct()  # type: ignore[misc]
        kwargs["enum_class"] = self.enum_class
        return name, path, args, kwargs


class EnumField[E: Enum](_EnumConversion[E], models.Field[E, E]):
    """A string column constrained to an enum's values.

    Generic in the enum, so ``EnumField(Direction)`` reads back as a
    ``Direction`` rather than as "some enum" — which is what lets
    ``row.direction.sign`` type-check and, more importantly, what stops a bare
    string reaching an ``is`` comparison.
    """

    def __init__(self, enum_class: type[E], **kwargs: Any) -> None:
        self.enum_class = enum_class
        kwargs.setdefault("max_length", 32)
        kwargs.setdefault(
            "choices", [(member.value, member.name.lower()) for member in enum_class]
        )
        super().__init__(**kwargs)

    def db_type(self, connection: Any) -> str:
        del connection
        return f"varchar({self.max_length})"


class NullableEnumField[E: Enum](_EnumConversion[E], models.Field[E | None, E | None]):
    """An enum column that may be absent."""

    def __init__(self, enum_class: type[E], **kwargs: Any) -> None:
        self.enum_class = enum_class
        kwargs.setdefault("max_length", 32)
        kwargs.setdefault("null", True)
        kwargs.setdefault("blank", True)
        kwargs.setdefault(
            "choices", [(member.value, member.name.lower()) for member in enum_class]
        )
        super().__init__(**kwargs)

    def db_type(self, connection: Any) -> str:
        del connection
        return f"varchar({self.max_length})"

"""Tests for exact decimal arithmetic.

Each test is named for the production failure it prevents, not for the function
it calls.
"""

from __future__ import annotations

from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Decimal

import pytest

from apex.domain.money import (
    Money,
    from_float,
    is_multiple_of,
    round_to_step,
    step_places,
    to_decimal,
)
from apex.errors import DomainError


class TestToDecimal:
    def test_rejects_float_because_it_cannot_represent_prices(self) -> None:
        """A float price is the root of both silent size drift and tick-size rejections."""
        with pytest.raises(DomainError, match="passed as float"):
            to_decimal(1.1)  # type: ignore[arg-type]

    def test_error_points_at_the_sanctioned_alternative(self) -> None:
        with pytest.raises(DomainError, match="from_float"):
            to_decimal(0.0001)  # type: ignore[arg-type]

    def test_rejects_bool_masquerading_as_int(self) -> None:
        """``bool`` subclasses ``int``; reading True as a quantity of 1 is never intended."""
        with pytest.raises(DomainError, match="bool"):
            to_decimal(True)

    def test_accepts_string_literal(self) -> None:
        assert to_decimal("1.10005") == Decimal("1.10005")

    def test_accepts_int(self) -> None:
        assert to_decimal(100) == Decimal(100)

    def test_string_conversion_is_exact(self) -> None:
        """The whole point: the value survives the round trip unchanged."""
        assert to_decimal("0.1") + to_decimal("0.2") == to_decimal("0.3")

    def test_rejects_nan(self) -> None:
        with pytest.raises(DomainError, match="finite"):
            to_decimal(Decimal("NaN"))

    def test_rejects_infinity(self) -> None:
        with pytest.raises(DomainError, match="finite"):
            to_decimal(Decimal("Infinity"))

    def test_rejects_unparseable_text(self) -> None:
        with pytest.raises(DomainError, match="not a valid number"):
            to_decimal("about a dollar")

    def test_names_the_field_in_errors(self) -> None:
        with pytest.raises(DomainError, match="stop_loss"):
            to_decimal("nonsense", field="stop_loss")


class TestFromFloat:
    def test_truncates_float_noise_at_declared_precision(self) -> None:
        """0.1 + 0.2 in float is 0.30000000000000004; five places is the meaningful part."""
        assert from_float(0.1 + 0.2, places=5) == Decimal("0.30000")

    def test_rejects_nan_because_it_means_a_division_by_zero_upstream(self) -> None:
        with pytest.raises(DomainError, match="divided by zero"):
            from_float(float("nan"), places=5)

    def test_rejects_infinity(self) -> None:
        with pytest.raises(DomainError, match="divided by zero"):
            from_float(float("inf"), places=5)

    def test_rejects_negative_places(self) -> None:
        with pytest.raises(DomainError, match="non-negative"):
            from_float(1.0, places=-1)

    def test_places_zero_yields_an_integer(self) -> None:
        assert from_float(14.7, places=0) == Decimal("15")


class TestRoundToStep:
    def test_snaps_price_to_a_five_decimal_tick(self) -> None:
        assert round_to_step(Decimal("1.100047"), Decimal("0.00001")) == Decimal("1.10005")

    def test_snaps_to_a_quarter_point_grid(self) -> None:
        """Not every tick is a power of ten — index futures trade in quarters."""
        assert round_to_step(Decimal("4501.30"), Decimal("0.25")) == Decimal("4501.25")

    def test_half_even_avoids_the_upward_bias_of_half_up(self) -> None:
        """Half-up would round both of these up, drifting prices one way over thousands of fills."""
        assert round_to_step(Decimal("1.5"), Decimal("1")) == Decimal("2")
        assert round_to_step(Decimal("2.5"), Decimal("1")) == Decimal("2")

    def test_round_down_never_increases_a_quantity(self) -> None:
        """Sizing rounds down: rounding up risks more than the risk manager authorised."""
        assert round_to_step(Decimal("0.999"), Decimal("1"), rounding=ROUND_DOWN) == Decimal("0")

    def test_result_carries_the_step_precision(self) -> None:
        assert str(round_to_step(Decimal("1.1"), Decimal("0.00001"))) == "1.10000"

    def test_rejects_zero_step(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            round_to_step(Decimal("1.1"), Decimal(0))

    def test_rejects_negative_step(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            round_to_step(Decimal("1.1"), Decimal("-0.01"))

    @pytest.mark.parametrize("rounding", [ROUND_HALF_EVEN, ROUND_DOWN])
    def test_rounded_value_is_always_on_the_grid(self, rounding: str) -> None:
        step = Decimal("0.00001")
        result = round_to_step(Decimal("1.234567891"), step, rounding=rounding)
        assert is_multiple_of(result, step)


class TestIsMultipleOf:
    def test_accepts_an_exact_tick(self) -> None:
        assert is_multiple_of(Decimal("1.10005"), Decimal("0.00001"))

    def test_rejects_a_sub_tick_price_the_broker_would_refuse(self) -> None:
        assert not is_multiple_of(Decimal("1.100051"), Decimal("0.00001"))

    def test_rejects_zero_step(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            is_multiple_of(Decimal("1"), Decimal(0))


class TestStepPlaces:
    @pytest.mark.parametrize(
        ("step", "expected"),
        [
            ("0.00001", 5),
            ("0.001", 3),
            ("0.01", 2),
            ("0.25", 2),
            ("1", 0),
            ("100", 0),
        ],
    )
    def test_derives_display_precision(self, step: str, expected: int) -> None:
        assert step_places(Decimal(step)) == expected


class TestMoney:
    def test_refuses_to_add_different_currencies(self) -> None:
        """A JPY profit plus a USD profit is meaningless, and without this it is also invisible."""
        with pytest.raises(DomainError, match="cannot add USD and JPY"):
            Money(Decimal(100), "USD") + Money(Decimal(100), "JPY")

    def test_refuses_to_compare_different_currencies(self) -> None:
        with pytest.raises(DomainError, match="cannot compare"):
            _ = Money(Decimal(100), "USD") > Money(Decimal(100), "EUR")

    def test_adds_same_currency(self) -> None:
        total = Money(Decimal("10.50"), "USD") + Money(Decimal("4.50"), "USD")
        assert total == Money(Decimal("15.00"), "USD")

    def test_subtracts_into_a_loss(self) -> None:
        result = Money(Decimal(100), "USD") - Money(Decimal(150), "USD")
        assert result.amount == Decimal(-50)

    def test_normalises_currency_case(self) -> None:
        assert Money(Decimal(1), "usd").currency == "USD"

    def test_accepts_a_four_letter_crypto_ticker(self) -> None:
        assert Money(Decimal(1), "USDT").currency == "USDT"

    def test_rejects_an_implausible_currency_code(self) -> None:
        with pytest.raises(DomainError, match="implausible length"):
            Money(Decimal(1), "U")

    def test_rejects_a_float_amount(self) -> None:
        with pytest.raises(DomainError, match="passed as float"):
            Money(10.5, "USD")  # type: ignore[arg-type]

    def test_scales_by_a_factor(self) -> None:
        assert Money(Decimal(10), "USD") * 3 == Money(Decimal(30), "USD")

    def test_divides(self) -> None:
        assert Money(Decimal(10), "USD") / 4 == Money(Decimal("2.5"), "USD")

    def test_refuses_division_by_zero(self) -> None:
        with pytest.raises(DomainError, match="divide money by zero"):
            Money(Decimal(10), "USD") / 0

    def test_negation_flips_sign_and_keeps_currency(self) -> None:
        assert -Money(Decimal(10), "JPY") == Money(Decimal(-10), "JPY")

    def test_conversion_requires_a_caller_supplied_rate(self) -> None:
        """Rates are never looked up here — a stored rate is a rate that goes stale."""
        converted = Money(Decimal(100), "EUR").convert_to("USD", Decimal("1.10"))
        assert converted == Money(Decimal(110), "USD")

    def test_conversion_to_the_same_currency_is_a_no_op(self) -> None:
        original = Money(Decimal(100), "USD")
        assert original.convert_to("USD", Decimal("1.5")) is original

    def test_rejects_a_non_positive_conversion_rate(self) -> None:
        with pytest.raises(DomainError, match="rate must be positive"):
            Money(Decimal(100), "EUR").convert_to("USD", Decimal(0))

    def test_quantize_rounds_for_display(self) -> None:
        assert Money(Decimal("10.567"), "USD").quantize(2).amount == Decimal("10.57")

    def test_zero_constructor(self) -> None:
        assert Money.zero("USD").is_zero

    def test_str_includes_the_currency(self) -> None:
        assert str(Money(Decimal("1.50"), "USD")) == "1.50 USD"

    def test_is_hashable_so_it_can_key_a_dict(self) -> None:
        assert len({Money(Decimal(1), "USD"), Money(Decimal(1), "USD")}) == 1

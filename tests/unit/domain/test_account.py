"""Tests for account state and drawdown measurement."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from apex.domain.account import AccountSnapshot
from apex.domain.money import Money
from apex.errors import DomainError

AS_OF = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


def _account(**overrides: object) -> AccountSnapshot:
    defaults: dict[str, object] = {
        "account_id": "001-234",
        "currency": "USD",
        "balance": Money(Decimal(10_000), "USD"),
        "equity": Money(Decimal(10_000), "USD"),
        "margin_used": Money(Decimal(0), "USD"),
        "margin_available": Money(Decimal(10_000), "USD"),
        "as_of": AS_OF,
    }
    defaults.update(overrides)
    return AccountSnapshot(**defaults)  # type: ignore[arg-type]


class TestCurrencyConsistency:
    def test_rejects_a_field_in_a_different_currency(self) -> None:
        """A JPY margin figure beside a USD balance is a bug, not a conversion."""
        with pytest.raises(DomainError, match="but margin_used is in JPY"):
            _account(margin_used=Money(Decimal(500), "JPY"))

    def test_normalises_the_currency_code(self) -> None:
        assert _account(currency="usd").currency == "USD"

    def test_rejects_a_naive_timestamp(self) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            _account(as_of=datetime(2026, 1, 15, 12, 0))

    def test_rejects_a_negative_position_count(self) -> None:
        with pytest.raises(DomainError, match="must not be negative"):
            _account(open_position_count=-1)


class TestUnrealisedPnl:
    def test_equity_above_balance_is_open_profit(self) -> None:
        account = _account(equity=Money(Decimal(10_400), "USD"))
        assert account.unrealised_pnl == Money(Decimal(400), "USD")

    def test_equity_below_balance_is_open_loss(self) -> None:
        """The case that matters: balance says nothing has happened, equity says a third is gone."""
        account = _account(equity=Money(Decimal(6_700), "USD"))
        assert account.unrealised_pnl.amount == Decimal(-3_300)

    def test_a_flat_account_has_no_open_pnl(self) -> None:
        assert _account().unrealised_pnl.is_zero


class TestMarginLevel:
    def test_is_undefined_rather_than_infinite_when_flat(self) -> None:
        assert _account().margin_level is None

    def test_is_the_ratio_brokers_issue_calls_against(self) -> None:
        account = _account(
            equity=Money(Decimal(10_000), "USD"),
            margin_used=Money(Decimal(5_000), "USD"),
        )
        assert account.margin_level == Decimal(200)

    def test_falls_toward_the_stop_out_threshold_as_equity_drops(self) -> None:
        account = _account(
            equity=Money(Decimal(3_000), "USD"),
            margin_used=Money(Decimal(5_000), "USD"),
        )
        assert account.margin_level == Decimal(60)

    def test_free_margin_ratio_is_a_fraction_of_equity(self) -> None:
        account = _account(margin_available=Money(Decimal(2_500), "USD"))
        assert account.free_margin_ratio == Decimal("0.25")

    def test_free_margin_ratio_is_zero_on_a_wiped_account(self) -> None:
        """Guards the division; a negative equity would otherwise produce a negative ratio."""
        account = _account(
            equity=Money(Decimal(0), "USD"),
            margin_available=Money(Decimal(0), "USD"),
        )
        assert account.free_margin_ratio == Decimal(0)


class TestDrawdown:
    def test_is_zero_at_a_new_high(self) -> None:
        account = _account(equity=Money(Decimal(12_000), "USD"))
        assert account.drawdown_from(Money(Decimal(10_000), "USD")) == Decimal(0)

    def test_is_zero_exactly_at_the_peak(self) -> None:
        assert _account().drawdown_from(Money(Decimal(10_000), "USD")) == Decimal(0)

    def test_is_a_fraction_not_a_percentage(self) -> None:
        """So it compares directly against configured limits, with no factor of 100 to get wrong."""
        account = _account(equity=Money(Decimal(9_700), "USD"))
        assert account.drawdown_from(Money(Decimal(10_000), "USD")) == Decimal("0.03")

    def test_measures_a_deep_drawdown(self) -> None:
        account = _account(equity=Money(Decimal(5_000), "USD"))
        assert account.drawdown_from(Money(Decimal(20_000), "USD")) == Decimal("0.75")

    def test_rejects_a_peak_in_another_currency(self) -> None:
        with pytest.raises(DomainError, match="peak equity is in EUR"):
            _account().drawdown_from(Money(Decimal(10_000), "EUR"))

    def test_rejects_a_zero_peak_that_would_latch_the_breaker_on(self) -> None:
        """A peak of zero makes every drawdown infinite, halting trading permanently."""
        with pytest.raises(DomainError, match="latches the breaker on"):
            _account().drawdown_from(Money(Decimal(0), "USD"))

    def test_rejects_a_negative_peak(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            _account().drawdown_from(Money(Decimal(-100), "USD"))


class TestDisplay:
    def test_str_shows_the_numbers_an_operator_checks_first(self) -> None:
        text = str(_account(open_position_count=3))
        assert "001-234" in text
        assert "equity 10000 USD" in text
        assert "3 open" in text

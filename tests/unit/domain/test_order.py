"""Tests for orders, fills, positions and closed trades."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.domain.instrument import Instrument
from apex.domain.money import Money
from apex.domain.order import (
    Fill,
    OrderRequest,
    Position,
    Trade,
    new_client_order_id,
)
from apex.domain.types import (
    Direction,
    ExitReason,
    OrderSide,
    OrderType,
    TradeOutcome,
)
from apex.errors import DomainError, InvalidOrderError

OPENED_AT = datetime(2026, 1, 15, 10, 0, tzinfo=UTC)
CLOSED_AT = datetime(2026, 1, 15, 14, 0, tzinfo=UTC)


def _order(instrument: Instrument, **overrides: object) -> OrderRequest:
    defaults: dict[str, object] = {
        "instrument": instrument,
        "side": OrderSide.BUY,
        "quantity": Decimal(10_000),
    }
    defaults.update(overrides)
    return OrderRequest(**defaults)  # type: ignore[arg-type]


def _position(instrument: Instrument, **overrides: object) -> Position:
    defaults: dict[str, object] = {
        "position_id": "pos-1",
        "instrument": instrument,
        "direction": Direction.LONG,
        "quantity": Decimal(10_000),
        "entry_price": Decimal("1.10000"),
        "opened_at": OPENED_AT,
        "stop_loss": Decimal("1.09800"),
    }
    defaults.update(overrides)
    return Position(**defaults)  # type: ignore[arg-type]


def _trade(instrument: Instrument, **overrides: object) -> Trade:
    defaults: dict[str, object] = {
        "trade_id": "trd-1",
        "position_id": "pos-1",
        "instrument": instrument,
        "direction": Direction.LONG,
        "quantity": Decimal(10_000),
        "entry_price": Decimal("1.10000"),
        "exit_price": Decimal("1.10400"),
        "opened_at": OPENED_AT,
        "closed_at": CLOSED_AT,
        "exit_reason": ExitReason.TAKE_PROFIT,
        "pnl": Money(Decimal(40), "USD"),
    }
    defaults.update(overrides)
    return Trade(**defaults)  # type: ignore[arg-type]


class TestClientOrderId:
    def test_ids_are_unique(self) -> None:
        """The idempotency key. Without it, a timed-out submission is resubmitted blind."""
        assert len({new_client_order_id() for _ in range(500)}) == 500

    def test_id_carries_a_recognisable_prefix(self) -> None:
        assert new_client_order_id("engine").startswith("engine-")


class TestOrderValidation:
    def test_rejects_a_negative_quantity(self, eurusd: Instrument) -> None:
        """Direction is carried by side; a negative quantity would mean two things at once."""
        with pytest.raises(InvalidOrderError, match="must be positive"):
            _order(eurusd, quantity=Decimal(-100))

    def test_rejects_a_size_below_the_instrument_minimum(self, btc: Instrument) -> None:
        with pytest.raises(InvalidOrderError, match="violates the contract"):
            _order(btc, quantity=Decimal("0.00001"))

    def test_rejects_a_size_off_the_step_grid(self, btc: Instrument) -> None:
        with pytest.raises(InvalidOrderError, match="violates the contract"):
            _order(btc, quantity=Decimal("0.1234567"))

    def test_rejects_a_price_off_the_tick_grid(self, eurusd: Instrument) -> None:
        """The broker would reject this, seconds after the setup that justified it has gone."""
        with pytest.raises(InvalidOrderError, match="not a multiple of the tick size"):
            _order(
                eurusd,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.1000512"),
            )

    def test_rejects_an_empty_client_order_id(self, eurusd: Instrument) -> None:
        with pytest.raises(InvalidOrderError, match="empty client_order_id"):
            _order(eurusd, client_order_id="  ")

    def test_a_valid_market_order_is_accepted(self, eurusd: Instrument) -> None:
        order = _order(eurusd)
        assert order.order_type is OrderType.MARKET
        assert order.client_order_id


class TestOrderTypePricing:
    def test_a_limit_order_needs_a_limit_price(self, eurusd: Instrument) -> None:
        with pytest.raises(InvalidOrderError, match="needs a limit_price"):
            _order(eurusd, order_type=OrderType.LIMIT)

    def test_a_stop_order_needs_a_stop_price(self, eurusd: Instrument) -> None:
        with pytest.raises(InvalidOrderError, match="needs a stop_price"):
            _order(eurusd, order_type=OrderType.STOP)

    def test_a_stop_limit_order_needs_both(self, eurusd: Instrument) -> None:
        with pytest.raises(InvalidOrderError, match="needs a limit_price"):
            _order(
                eurusd,
                order_type=OrderType.STOP_LIMIT,
                stop_price=Decimal("1.10500"),
            )

    def test_a_market_order_carrying_a_limit_price_is_rejected(
        self, eurusd: Instrument
    ) -> None:
        """It would be dropped at submission — an error beats a silent difference."""
        with pytest.raises(InvalidOrderError, match="would be ignored"):
            _order(eurusd, limit_price=Decimal("1.10000"))

    def test_a_limit_order_carrying_a_stop_price_is_rejected(
        self, eurusd: Instrument
    ) -> None:
        with pytest.raises(InvalidOrderError, match="would be ignored"):
            _order(
                eurusd,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.10000"),
                stop_price=Decimal("1.09500"),
            )


class TestOrderBracket:
    def test_a_buy_cannot_attach_a_stop_above_its_entry(self, eurusd: Instrument) -> None:
        """The venue accepts this happily and closes the position at a loss on fill."""
        with pytest.raises(InvalidOrderError, match="wrong side"):
            _order(
                eurusd,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.10000"),
                stop_loss=Decimal("1.10500"),
            )

    def test_a_buy_cannot_attach_a_target_below_its_entry(self, eurusd: Instrument) -> None:
        with pytest.raises(InvalidOrderError, match="wrong side"):
            _order(
                eurusd,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.10000"),
                take_profit=Decimal("1.09500"),
            )

    def test_a_sell_bracket_is_checked_in_the_opposite_direction(
        self, eurusd: Instrument
    ) -> None:
        with pytest.raises(InvalidOrderError, match="wrong side"):
            _order(
                eurusd,
                side=OrderSide.SELL,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.10000"),
                stop_loss=Decimal("1.09500"),
            )

    def test_a_valid_sell_bracket_is_accepted(self, eurusd: Instrument) -> None:
        order = _order(
            eurusd,
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("1.10000"),
            stop_loss=Decimal("1.10500"),
            take_profit=Decimal("1.09000"),
        )
        assert order.stop_loss == Decimal("1.10500")

    def test_a_reduce_only_order_cannot_carry_a_bracket(self, eurusd: Instrument) -> None:
        """A closing order has no position of its own to protect."""
        with pytest.raises(InvalidOrderError, match="reduce-only order carries a bracket"):
            _order(
                eurusd,
                side=OrderSide.SELL,
                reduce_only=True,
                stop_loss=Decimal("1.09000"),
            )

    def test_a_market_bracket_is_not_side_checked_here(self, eurusd: Instrument) -> None:
        """A market entry has no known price yet; the risk manager checked it against the signal."""
        order = _order(eurusd, stop_loss=Decimal("1.20000"))
        assert order.stop_loss == Decimal("1.20000")


class TestOrderValue:
    def test_notional_of_a_priced_order(self, eurusd: Instrument) -> None:
        order = _order(
            eurusd,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("1.10000"),
            quantity=Decimal(10_000),
        )
        assert order.notional_at == Decimal("11000.00000")

    def test_notional_of_a_market_order_is_unknown_until_it_fills(
        self, eurusd: Instrument
    ) -> None:
        assert _order(eurusd).notional_at is None


class TestFill:
    def test_rejects_a_non_positive_quantity(self, eurusd: Instrument) -> None:
        with pytest.raises(DomainError, match="quantity must be positive"):
            Fill("o1", "c1", eurusd, OrderSide.BUY, Decimal(0), Decimal("1.1"), OPENED_AT)

    def test_rejects_a_naive_timestamp(self, eurusd: Instrument) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            Fill(
                "o1",
                "c1",
                eurusd,
                OrderSide.BUY,
                Decimal(100),
                Decimal("1.1"),
                datetime(2026, 1, 15, 10, 0),
            )

    def test_notional_is_in_the_quote_currency(self, usdjpy: Instrument) -> None:
        fill = Fill(
            "o1", "c1", usdjpy, OrderSide.BUY, Decimal(10_000), Decimal("150.000"), OPENED_AT
        )
        assert fill.notional == Money(Decimal("1500000.000"), "JPY")


class TestPositionValidation:
    def test_rejects_a_negative_quantity(self, eurusd: Instrument) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            _position(eurusd, quantity=Decimal(-1))

    def test_a_stop_beyond_entry_is_accepted_because_trailing_produces_one(
        self, eurusd: Instrument
    ) -> None:
        """A managed trade's normal state, and the shape a mid-life position rehydrates into.

        The opening constraint is enforced on the order that opens the position
        (see TestOrderBracket); the constraint that matters afterwards — never
        widen a stop — lives in with_stop().
        """
        trailed = _position(eurusd, stop_loss=Decimal("1.10300"))
        assert trailed.is_stop_at_breakeven

    def test_rejects_a_non_positive_stop(self, eurusd: Instrument) -> None:
        with pytest.raises(DomainError, match="stop must be positive"):
            _position(eurusd, stop_loss=Decimal(0))

    def test_a_long_cannot_open_with_its_target_below_entry(self, eurusd: Instrument) -> None:
        with pytest.raises(DomainError, match="losing side"):
            _position(eurusd, take_profit=Decimal("1.09500"))

    def test_a_short_position_is_checked_in_the_opposite_direction(
        self, eurusd: Instrument
    ) -> None:
        position = _position(
            eurusd,
            direction=Direction.SHORT,
            stop_loss=Decimal("1.10200"),
            take_profit=Decimal("1.09500"),
        )
        assert position.direction is Direction.SHORT

    def test_a_position_may_have_no_stop_at_all(self, eurusd: Instrument) -> None:
        assert _position(eurusd, stop_loss=None).stop_loss is None


class TestPositionValuation:
    def test_a_long_profits_when_price_rises(self, eurusd: Instrument) -> None:
        pnl = _position(eurusd).unrealised_pnl(Decimal("1.10400"))
        assert pnl == Money(Decimal("40.0000"), "USD")

    def test_a_short_profits_when_price_falls(self, eurusd: Instrument) -> None:
        """The sign inversion that a hand-written ``current > entry`` gets backwards."""
        short = _position(eurusd, direction=Direction.SHORT, stop_loss=Decimal("1.10200"))
        assert short.unrealised_pnl(Decimal("1.09600")).amount == Decimal("40.0000")

    def test_pnl_is_denominated_in_the_quote_currency(self, usdjpy: Instrument) -> None:
        position = _position(
            usdjpy, entry_price=Decimal("150.000"), stop_loss=Decimal("149.500")
        )
        assert position.unrealised_pnl(Decimal("151.000")).currency == "JPY"

    def test_r_multiple_measures_against_the_risk_taken(self, eurusd: Instrument) -> None:
        """Entry 1.10000, stop 1.09800 is 20 pips of risk; 1.10400 is +2R."""
        assert _position(eurusd).r_multiple(Decimal("1.10400")) == Decimal(2)

    def test_r_multiple_is_negative_when_losing(self, eurusd: Instrument) -> None:
        assert _position(eurusd).r_multiple(Decimal("1.09900")) == Decimal("-0.5")

    def test_r_multiple_is_unknown_without_a_stop(self, eurusd: Instrument) -> None:
        """Undefined, not zero — a defaulted R silently distorts every aggregate."""
        assert _position(eurusd, stop_loss=None).r_multiple(Decimal("1.10400")) is None

    def test_notional_is_gross_exposure(self, eurusd: Instrument) -> None:
        assert _position(eurusd).notional(Decimal("1.10000")) == Money(
            Decimal("11000.00000"), "USD"
        )


class TestPositionTriggers:
    def test_a_long_stops_out_at_or_below_its_stop(self, eurusd: Instrument) -> None:
        position = _position(eurusd)
        assert position.would_stop_out(Decimal("1.09800"))
        assert position.would_stop_out(Decimal("1.09700"))
        assert not position.would_stop_out(Decimal("1.09900"))

    def test_a_short_stops_out_at_or_above_its_stop(self, eurusd: Instrument) -> None:
        position = _position(
            eurusd, direction=Direction.SHORT, stop_loss=Decimal("1.10200")
        )
        assert position.would_stop_out(Decimal("1.10200"))
        assert not position.would_stop_out(Decimal("1.10100"))

    def test_take_profit_triggers_at_or_beyond_the_target(self, eurusd: Instrument) -> None:
        position = _position(eurusd, take_profit=Decimal("1.10400"))
        assert position.would_take_profit(Decimal("1.10400"))
        assert not position.would_take_profit(Decimal("1.10300"))

    def test_a_position_without_a_stop_never_stops_out(self, eurusd: Instrument) -> None:
        assert not _position(eurusd, stop_loss=None).would_stop_out(Decimal("0.50000"))


class TestPositionTransitions:
    def test_refuses_to_widen_a_stop(self, eurusd: Instrument) -> None:
        """The move-the-stop loop is behind almost every account-destroying trade."""
        with pytest.raises(DomainError, match="widens the loss"):
            _position(eurusd).with_stop(Decimal("1.09000"))

    def test_tightening_a_stop_is_always_allowed(self, eurusd: Instrument) -> None:
        moved = _position(eurusd).with_stop(Decimal("1.09900"))
        assert moved.stop_loss == Decimal("1.09900")

    def test_widening_is_possible_only_with_an_explicit_override(
        self, eurusd: Instrument
    ) -> None:
        moved = _position(eurusd).with_stop(Decimal("1.09000"), allow_loosening=True)
        assert moved.stop_loss == Decimal("1.09000")

    def test_a_short_tightens_downward(self, eurusd: Instrument) -> None:
        short = _position(eurusd, direction=Direction.SHORT, stop_loss=Decimal("1.10200"))
        assert short.with_stop(Decimal("1.10100")).stop_loss == Decimal("1.10100")
        with pytest.raises(DomainError, match="widens the loss"):
            short.with_stop(Decimal("1.10300"))

    def test_rejects_a_stop_off_the_tick_grid(self, eurusd: Instrument) -> None:
        with pytest.raises(InvalidOrderError, match="not on the tick grid"):
            _position(eurusd).with_stop(Decimal("1.0990012"))

    def test_moving_the_stop_to_entry_is_breakeven(self, eurusd: Instrument) -> None:
        assert _position(eurusd).with_stop(Decimal("1.10000")).is_stop_at_breakeven

    def test_a_stop_below_entry_is_not_breakeven(self, eurusd: Instrument) -> None:
        assert not _position(eurusd).is_stop_at_breakeven

    def test_the_original_position_is_unchanged_by_a_transition(
        self, eurusd: Instrument
    ) -> None:
        """Frozen: a position's history is a sequence of values, not a lost past."""
        original = _position(eurusd)
        original.with_stop(Decimal("1.09900"))
        assert original.stop_loss == Decimal("1.09800")

    def test_scaling_out_keeps_the_entry_price(self, eurusd: Instrument) -> None:
        """Adjusting it would corrupt every R measurement on the remainder."""
        reduced = _position(eurusd).reduced_by(Decimal(4000), Money(Decimal(16), "USD"))
        assert reduced.quantity == Decimal(6000)
        assert reduced.entry_price == Decimal("1.10000")

    def test_scaling_out_twice_accumulates_realised_pnl(self, eurusd: Instrument) -> None:
        position = _position(eurusd)
        after_first = position.reduced_by(Decimal(4000), Money(Decimal(16), "USD"))
        after_second = after_first.reduced_by(Decimal(3000), Money(Decimal(18), "USD"))
        assert after_second.realised_pnl == Money(Decimal(34), "USD")

    def test_cannot_close_more_than_is_held(self, eurusd: Instrument) -> None:
        with pytest.raises(DomainError, match="cannot close"):
            _position(eurusd).reduced_by(Decimal(20_000), Money(Decimal(0), "USD"))

    def test_cannot_close_a_non_positive_amount(self, eurusd: Instrument) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            _position(eurusd).reduced_by(Decimal(0), Money(Decimal(0), "USD"))


class TestTrade:
    def test_rejects_a_trade_that_closes_before_it_opened(self, eurusd: Instrument) -> None:
        with pytest.raises(DomainError, match="before it opened"):
            _trade(eurusd, closed_at=OPENED_AT - timedelta(hours=1))

    def test_net_pnl_subtracts_commission(self, eurusd: Instrument) -> None:
        """Gross P&L flatters every strategy whose costs scale with trade count."""
        trade = _trade(eurusd, commission=Money(Decimal(3), "USD"))
        assert trade.net_pnl == Money(Decimal(37), "USD")

    def test_commission_is_subtracted_even_if_supplied_negative(
        self, eurusd: Instrument
    ) -> None:
        """Brokers report fees with inconsistent sign; the magnitude is what costs money."""
        trade = _trade(eurusd, commission=Money(Decimal(-3), "USD"))
        assert trade.net_pnl == Money(Decimal(37), "USD")

    def test_financing_is_added_with_its_own_sign(self, eurusd: Instrument) -> None:
        """Swap can be a credit or a charge, and on a multi-week hold it decides the outcome."""
        charged = _trade(eurusd, financing=Money(Decimal(-5), "USD"))
        credited = _trade(eurusd, financing=Money(Decimal(5), "USD"))
        assert charged.net_pnl.amount == Decimal(35)
        assert credited.net_pnl.amount == Decimal(45)

    def test_costs_in_a_foreign_currency_must_be_converted_explicitly(
        self, eurusd: Instrument
    ) -> None:
        """A US broker charging USD commission on a EUR-quoted name is real, not hypothetical."""
        trade = _trade(eurusd, commission=Money(Decimal(3), "EUR"))
        with pytest.raises(DomainError, match="cannot subtract USD and EUR"):
            _ = trade.net_pnl

    def test_a_win_is_judged_on_net_not_gross(self, eurusd: Instrument) -> None:
        trade = _trade(
            eurusd, pnl=Money(Decimal(2), "USD"), commission=Money(Decimal(3), "USD")
        )
        assert trade.outcome is TradeOutcome.LOSS

    def test_breakeven_is_a_real_category(self, eurusd: Instrument) -> None:
        """Counting it as a loss understates a strategy; as a win, overstates it."""
        trade = _trade(eurusd, pnl=Money(Decimal(0), "USD"))
        assert trade.outcome is TradeOutcome.BREAKEVEN

    def test_r_multiple_makes_trades_of_different_sizes_comparable(
        self, eurusd: Instrument
    ) -> None:
        small = _trade(
            eurusd, pnl=Money(Decimal(50), "USD"), initial_risk=Money(Decimal(25), "USD")
        )
        large = _trade(
            eurusd, pnl=Money(Decimal(500), "USD"), initial_risk=Money(Decimal(250), "USD")
        )
        assert small.r_multiple == large.r_multiple == Decimal(2)

    def test_r_multiple_is_unknown_when_risk_was_not_recorded(
        self, eurusd: Instrument
    ) -> None:
        assert _trade(eurusd).r_multiple is None

    def test_r_multiple_refuses_a_currency_mismatch(self, eurusd: Instrument) -> None:
        trade = _trade(eurusd, initial_risk=Money(Decimal(20), "EUR"))
        with pytest.raises(DomainError, match="convert before computing R"):
            _ = trade.r_multiple

    def test_price_move_is_signed_in_the_trades_favour(self, eurusd: Instrument) -> None:
        winning_short = _trade(
            eurusd,
            direction=Direction.SHORT,
            entry_price=Decimal("1.10000"),
            exit_price=Decimal("1.09600"),
        )
        assert winning_short.price_move == Decimal("0.00400")

    def test_a_gap_through_a_stop_counts_as_being_stopped_out(
        self, eurusd: Instrument
    ) -> None:
        assert _trade(eurusd, exit_reason=ExitReason.GAP_THROUGH_STOP).was_stopped_out

    def test_a_take_profit_is_not_a_stop_out(self, eurusd: Instrument) -> None:
        assert not _trade(eurusd).was_stopped_out

    def test_duration_is_the_holding_period(self, eurusd: Instrument) -> None:
        assert _trade(eurusd).duration == timedelta(hours=4)

    def test_str_summarises_the_result(self, eurusd: Instrument) -> None:
        trade = _trade(eurusd, initial_risk=Money(Decimal(20), "USD"))
        text = str(trade)
        assert "EUR_USD" in text
        assert "+2.00R" in text

"""Tests for the risk manager.

Two things are being pinned down.

*The arithmetic.* Position size is the one calculation where being wrong by a
factor is both easy and invisible — every order it produces is valid, the broker
accepts them all, and the account simply moves faster than intended in both
directions. The JPY cases are here because that is where the previous system's
sizing bug lived.

*Every veto fires, and names itself.* A limit that exists but never triggers is
worse than no limit, because it is believed.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from apex.domain.instrument import default_registry, equity
from apex.domain.money import Money
from apex.domain.order import Position
from apex.domain.risk import RiskDecision, RiskLimits, RiskManager, RiskState, VetoReason
from apex.domain.signal import Score, ScoreComponent, Signal, TakeProfit
from apex.domain.types import Direction, Timeframe
from apex.errors import DomainError

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
USDJPY = REGISTRY.get("USD_JPY")
GBPUSD = REGISTRY.get("GBP_USD")
AUDUSD = REGISTRY.get("AUD_USD")
BTC = REGISTRY.get("BTC_USD")

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
USD = "USD"


def score(total: float = 80.0) -> Score:
    return Score.of(ScoreComponent("evidence", total, 100.0))


def signal(
    *,
    instrument: object = EURUSD,
    direction: Direction = Direction.LONG,
    entry: str = "1.10000",
    stop: str = "1.09000",
    targets: tuple[TakeProfit, ...] | None = None,
    quality: float = 80.0,
) -> Signal:
    if targets is None:
        targets = (TakeProfit(price=Decimal("1.13000")),)
    return Signal(
        instrument=instrument,  # type: ignore[arg-type]
        direction=direction,
        strategy="test",
        timeframe=Timeframe.H1,
        created_at=NOW,
        entry=Decimal(entry),
        stop_loss=Decimal(stop),
        score=score(quality),
        take_profits=targets,
    )


def state(
    *,
    equity_amount: str = "10000",
    peak: str | None = None,
    day_start: str | None = None,
    day_pnl: str = "0",
    free_margin_ratio: str = "1",
    consecutive_losses: int = 0,
    positions: tuple[Position, ...] = (),
    open_notional: str = "0",
) -> RiskState:
    amount = Decimal(equity_amount)
    return RiskState(
        equity=Money(amount, USD),
        peak_equity=Money(Decimal(peak) if peak else amount, USD),
        day_start_equity=Money(Decimal(day_start) if day_start else amount, USD),
        day_realised_pnl=Money(Decimal(day_pnl), USD),
        free_margin_ratio=Decimal(free_margin_ratio),
        consecutive_losses=consecutive_losses,
        open_positions=positions,
        open_notional=Money(Decimal(open_notional), USD),
    )


def position(
    instrument: object = EURUSD,
    *,
    direction: Direction = Direction.LONG,
    quantity: str = "10000",
    entry: str = "1.10000",
    identifier: str = "p1",
) -> Position:
    return Position(
        position_id=identifier,
        instrument=instrument,  # type: ignore[arg-type]
        direction=direction,
        quantity=Decimal(quantity),
        entry_price=Decimal(entry),
        opened_at=NOW,
    )


class TestLimitsValidation:
    def test_fractions_are_fractions_not_percentages(self) -> None:
        """The mistake that risks the whole account on one trade: writing 1
        meaning one percent."""
        with pytest.raises(DomainError, match="fractions of equity, not percentages"):
            RiskLimits(risk_per_trade=Decimal(1))

    def test_a_zero_risk_budget_is_refused(self) -> None:
        with pytest.raises(DomainError, match="risk_per_trade"):
            RiskLimits(risk_per_trade=Decimal(0))

    def test_a_total_cap_below_the_per_symbol_cap_is_refused(self) -> None:
        """Otherwise the per-symbol limit could never be reached and reads as
        enforced when it is unreachable."""
        with pytest.raises(DomainError, match="could never be reached"):
            RiskLimits(max_exposure_per_symbol=Decimal(10), max_total_exposure=Decimal(5))

    def test_a_score_threshold_above_the_scale_is_refused(self) -> None:
        """Scoring is a ratio out of 100 by construction, so a threshold of 150
        would silently block every trade forever."""
        with pytest.raises(DomainError, match="cannot exceed 100"):
            RiskLimits(min_score=150.0)

    def test_counts_must_be_positive_integers(self) -> None:
        with pytest.raises(DomainError, match="at least 1"):
            RiskLimits(max_open_positions=0)


class TestDecisionIntegrity:
    def test_an_approval_must_carry_a_size(self) -> None:
        """So a caller cannot submit a zero-quantity order from a decision it
        forgot to check."""
        with pytest.raises(DomainError, match="positive quantity"):
            RiskDecision(approved=True, quantity=Decimal(0))

    def test_a_refusal_must_name_itself(self) -> None:
        with pytest.raises(DomainError, match="name its reason"):
            RiskDecision(approved=False)

    def test_a_decision_is_truthy_only_when_approved(self) -> None:
        approved = RiskDecision.approve(
            Decimal(1), risk_amount=Money(Decimal(1), USD), notional=Money(Decimal(1), USD)
        )
        assert approved
        assert not RiskDecision.refuse(VetoReason.LOW_SCORE, "too weak")


class TestSizing:
    def setup_method(self) -> None:
        self.manager = RiskManager(RiskLimits(risk_per_trade=Decimal("0.01")))

    def test_size_is_the_risk_budget_divided_by_the_stop_distance(self) -> None:
        """1% of 10,000 is 100 USD. A 100-pip stop on EUR_USD risks 0.01 per
        unit, so 100 / 0.01 = 10,000 units."""
        decision = self.manager.evaluate(signal(), state())
        assert decision.approved
        assert decision.quantity == Decimal(10_000)
        assert decision.risk_amount == Money(Decimal(100), USD)

    def test_a_tighter_stop_buys_a_larger_position(self) -> None:
        wide = self.manager.evaluate(signal(stop="1.09000"), state())
        tight = self.manager.evaluate(signal(stop="1.09500"), state())
        assert tight.quantity == wide.quantity * 2  # type: ignore[operator]

    def test_risked_amount_stays_constant_as_the_stop_moves(self) -> None:
        """The whole point of risk-based sizing: the loss is the same whatever
        the stop distance, so a strategy cannot smuggle in leverage by tightening."""
        for stop in ("1.09000", "1.09500"):
            decision = self.manager.evaluate(signal(stop=stop), state())
            assert decision.risk_amount == Money(Decimal(100), USD)

    def test_tightening_the_stop_far_enough_hits_the_exposure_cap_instead(self) -> None:
        """Where risk-based sizing stops being the binding constraint. A 20-pip
        stop wants 50,000 units, which is 55,000 USD of notional against a
        10,000 USD account — past the 5x per-symbol cap. The trade is trimmed,
        so the *risked* amount comes in under budget rather than at it."""
        decision = self.manager.evaluate(signal(stop="1.09800"), state())
        assert decision.approved
        assert decision.risk_amount is not None
        assert decision.risk_amount.amount < Decimal(100)
        assert any("exposure cap" in note for note in decision.adjustments)

    def test_size_scales_with_equity(self) -> None:
        small = self.manager.evaluate(signal(), state(equity_amount="10000"))
        large = self.manager.evaluate(signal(), state(equity_amount="50000"))
        assert large.quantity == small.quantity * 5  # type: ignore[operator]

    def test_a_short_is_sized_the_same_as_a_long(self) -> None:
        short = self.manager.evaluate(
            signal(
                direction=Direction.SHORT,
                entry="1.10000",
                stop="1.11000",
                targets=(TakeProfit(price=Decimal("1.07000")),),
            ),
            state(),
        )
        assert short.quantity == Decimal(10_000)

    def test_size_rounds_down_to_the_contract_step(self) -> None:
        """Rounding up exceeds the authorised risk on every trade."""
        decision = self.manager.evaluate(signal(stop="1.09730"), state())
        assert decision.approved
        assert decision.quantity is not None
        assert decision.quantity % EURUSD.quantity_step == 0
        assert decision.risk_amount is not None
        assert decision.risk_amount.amount <= Decimal(100)

    def test_a_yen_pair_is_sized_through_its_own_conversion_rate(self) -> None:
        """Where the previous system's sizing bug lived. A 100-pip stop on
        USD_JPY is 1.000 JPY per unit, which is about 0.0066 USD — not 1.0."""
        jpy_signal = Signal(
            instrument=USDJPY,
            direction=Direction.LONG,
            strategy="test",
            timeframe=Timeframe.H1,
            created_at=NOW,
            entry=Decimal("150.000"),
            stop_loss=Decimal("149.000"),
            score=score(),
            take_profits=(TakeProfit(price=Decimal("153.000")),),
        )
        decision = self.manager.evaluate(
            jpy_signal, state(), quote_to_account=Decimal("0.0066")
        )
        assert decision.approved
        # 100 USD budget / (1.000 JPY * 0.0066 USD/JPY) = 15,151 units.
        assert decision.quantity == Decimal(15_151)
        assert decision.risk_amount is not None
        assert decision.risk_amount.amount <= Decimal(100)

    def test_a_missing_rate_is_a_refusal_not_an_assumption(self) -> None:
        """Assuming 1.0 would size this position about 150 times too large."""
        jpy_signal = Signal(
            instrument=USDJPY,
            direction=Direction.LONG,
            strategy="test",
            timeframe=Timeframe.H1,
            created_at=NOW,
            entry=Decimal("150.000"),
            stop_loss=Decimal("149.000"),
            score=score(),
            take_profits=(TakeProfit(price=Decimal("153.000")),),
        )
        decision = self.manager.evaluate(jpy_signal, state())
        assert not decision.approved
        assert decision.reason is VetoReason.MISSING_RATE

    def test_a_fractional_instrument_gets_a_fractional_size(self) -> None:
        btc_signal = Signal(
            instrument=BTC,
            direction=Direction.LONG,
            strategy="test",
            timeframe=Timeframe.H1,
            created_at=NOW,
            entry=Decimal("100000.00"),
            stop_loss=Decimal("95000.00"),
            score=score(),
            take_profits=(TakeProfit(price=Decimal("120000.00")),),
        )
        decision = self.manager.evaluate(btc_signal, state(equity_amount="100000"))
        assert decision.approved
        assert decision.quantity is not None
        assert decision.quantity < Decimal(1)


class TestSizeRefusals:
    def setup_method(self) -> None:
        self.manager = RiskManager()

    def test_a_budget_too_small_for_the_contract_minimum_is_refused(self) -> None:
        """Not silently rounded up to the minimum — that would risk more than
        authorised, on the smallest accounts, where it matters most."""
        # A share costs 100 with a 5-point stop, so a 0.20 budget buys 0.04
        # shares — and shares are indivisible.
        small = equity("XYZ")
        decision = self.manager.evaluate(
            signal(
                instrument=small,
                entry="100.00",
                stop="95.00",
                targets=(TakeProfit(price=Decimal("115.00")),),
            ),
            state(equity_amount="20"),
        )
        assert not decision.approved
        assert decision.reason is VetoReason.SIZE_BELOW_MINIMUM
        assert "would risk more than authorised" in decision.detail

    def test_a_zero_stop_distance_never_reaches_the_division(self) -> None:
        """Signal construction already forbids it; this is the second guard, and
        the one that would catch a stop moved onto the entry afterwards."""
        with pytest.raises(DomainError):
            signal(entry="1.10000", stop="1.10000")

    def test_a_short_in_an_unshortable_instrument_is_refused(self) -> None:
        hard_to_borrow = equity("XYZ", shortable=False)
        decision = self.manager.evaluate(
            signal(
                instrument=hard_to_borrow,
                direction=Direction.SHORT,
                entry="100.00",
                stop="105.00",
                targets=(TakeProfit(price=Decimal("85.00")),),
            ),
            state(),
        )
        assert decision.reason is VetoReason.NOT_SHORTABLE


class TestBreakers:
    def setup_method(self) -> None:
        self.manager = RiskManager(
            RiskLimits(
                max_drawdown=Decimal("0.15"),
                max_daily_loss=Decimal("0.03"),
                max_consecutive_losses=4,
                min_free_margin_ratio=Decimal("0.20"),
            )
        )

    def test_the_drawdown_breaker_fires_at_its_limit(self) -> None:
        decision = self.manager.evaluate(signal(), state(equity_amount="8500", peak="10000"))
        assert decision.reason is VetoReason.DRAWDOWN_LIMIT

    def test_just_inside_the_drawdown_limit_still_trades(self) -> None:
        decision = self.manager.evaluate(signal(), state(equity_amount="8600", peak="10000"))
        assert decision.approved

    def test_drawdown_is_measured_against_the_peak_not_the_start(self) -> None:
        """An account up 50% and then down 15% from that high is in a drawdown,
        even though it is well above where it began."""
        decision = self.manager.evaluate(
            signal(), state(equity_amount="12750", peak="15000")
        )
        assert decision.reason is VetoReason.DRAWDOWN_LIMIT

    def test_the_daily_loss_breaker_fires_at_its_limit(self) -> None:
        decision = self.manager.evaluate(
            signal(), state(equity_amount="9700", day_start="10000", day_pnl="-300")
        )
        assert decision.reason is VetoReason.DAILY_LOSS_LIMIT

    def test_a_winning_day_is_never_a_daily_loss(self) -> None:
        decision = self.manager.evaluate(
            signal(), state(equity_amount="10500", peak="10500", day_pnl="500")
        )
        assert decision.approved

    def test_consecutive_losses_stop_new_entries(self) -> None:
        assert (
            self.manager.evaluate(signal(), state(consecutive_losses=4)).reason
            is VetoReason.CONSECUTIVE_LOSSES
        )
        assert self.manager.evaluate(signal(), state(consecutive_losses=3)).approved

    def test_a_margin_floor_blocks_new_entries(self) -> None:
        decision = self.manager.evaluate(signal(), state(free_margin_ratio="0.10"))
        assert decision.reason is VetoReason.MARGIN_FLOOR

    def test_the_most_fundamental_blocker_is_the_one_reported(self) -> None:
        """An operator reading the dashboard needs the real reason. A halted
        account that also has a weak signal should say "drawdown", not "score"."""
        decision = self.manager.evaluate(
            signal(quality=10.0), state(equity_amount="8000", peak="10000")
        )
        assert decision.reason is VetoReason.DRAWDOWN_LIMIT


class TestPortfolioShape:
    def setup_method(self) -> None:
        self.manager = RiskManager(
            RiskLimits(max_open_positions=3, max_positions_per_currency=3)
        )

    def test_the_position_count_is_capped(self) -> None:
        held = tuple(
            position(inst, identifier=f"p{i}")
            for i, inst in enumerate([GBPUSD, AUDUSD, REGISTRY.get("USD_CHF")])
        )
        decision = self.manager.evaluate(signal(), state(positions=held))
        assert decision.reason is VetoReason.MAX_POSITIONS

    def test_a_second_position_in_the_same_instrument_is_refused(self) -> None:
        """Adding is averaging or pyramiding. Both are strategies; neither should
        happen because a signal fired twice."""
        decision = self.manager.evaluate(signal(), state(positions=(position(EURUSD),)))
        assert decision.reason is VetoReason.DUPLICATE_POSITION

    def test_an_opposing_position_is_refused_when_hedging_is_off(self) -> None:
        held = (position(EURUSD, direction=Direction.SHORT),)
        decision = self.manager.evaluate(signal(), state(positions=held))
        assert decision.reason is VetoReason.OPPOSING_POSITION
        assert "close the existing position" in decision.detail

    def test_currency_concentration_catches_correlated_pairs(self) -> None:
        """Long EUR_USD, GBP_USD and AUD_USD are three instruments and one bet:
        short the dollar. A per-pair limit lets all three through."""
        held = (
            position(GBPUSD, identifier="p1"),
            position(AUDUSD, identifier="p2"),
            position(REGISTRY.get("NZD_USD"), identifier="p3"),
        )
        manager = RiskManager(RiskLimits(max_open_positions=10, max_positions_per_currency=3))
        decision = manager.evaluate(signal(), state(positions=held))
        assert decision.reason is VetoReason.CURRENCY_CONCENTRATION
        assert "USD" in decision.detail

    def test_unrelated_instruments_do_not_trip_concentration(self) -> None:
        manager = RiskManager(RiskLimits(max_open_positions=10, max_positions_per_currency=2))
        held = (position(REGISTRY.get("EUR_GBP"), entry="0.85000", identifier="p1"),)
        decision = manager.evaluate(
            signal(
                instrument=AUDUSD,
                entry="0.65000",
                stop="0.64000",
                targets=(TakeProfit(price=Decimal("0.68000")),),
            ),
            state(positions=held),
        )
        assert decision.approved


class TestTradeQuality:
    def test_a_weak_score_is_refused(self) -> None:
        manager = RiskManager(RiskLimits(min_score=70.0))
        assert manager.evaluate(signal(quality=60.0), state()).reason is VetoReason.LOW_SCORE
        assert manager.evaluate(signal(quality=70.0), state()).approved

    def test_reward_risk_is_judged_on_the_weighted_expectation(self) -> None:
        """Half out at 1R and half at 3R is a 2R trade. Judging it as 3R lets a
        mediocre setup through on a number it will never realise."""
        manager = RiskManager(RiskLimits(min_reward_risk=Decimal("2.5")))
        scaled = signal(
            targets=(
                TakeProfit(price=Decimal("1.11000"), fraction=Decimal("0.5")),
                TakeProfit(price=Decimal("1.13000"), fraction=Decimal("0.5")),
            )
        )
        assert scaled.reward_risk == Decimal(3)
        assert scaled.expected_reward_risk == Decimal(2)
        assert manager.evaluate(scaled, state()).reason is VetoReason.POOR_REWARD_RISK

    def test_an_adequate_reward_risk_passes(self) -> None:
        manager = RiskManager(RiskLimits(min_reward_risk=Decimal("1.5")))
        assert manager.evaluate(signal(), state()).approved


class TestExposureCaps:
    def test_a_tight_stop_is_trimmed_by_the_notional_cap_not_refused(self) -> None:
        """Risk and exposure are different questions. A 2-pip stop lets a 1%
        risk buy 50x equity in notional, and it is the notional that gaps."""
        manager = RiskManager(
            RiskLimits(risk_per_trade=Decimal("0.01"), max_exposure_per_symbol=Decimal(5))
        )
        decision = manager.evaluate(signal(stop="1.09980"), state(equity_amount="10000"))
        assert decision.approved
        assert decision.notional is not None
        assert decision.notional.amount <= Decimal(50_000)
        assert any("per-symbol exposure cap" in note for note in decision.adjustments)

    def test_the_trim_is_recorded_so_a_smaller_size_is_explainable(self) -> None:
        manager = RiskManager(RiskLimits(max_exposure_per_symbol=Decimal(1)))
        decision = manager.evaluate(signal(), state())
        assert decision.adjustments

    def test_the_total_cap_counts_positions_already_held(self) -> None:
        manager = RiskManager(
            RiskLimits(max_exposure_per_symbol=Decimal(5), max_total_exposure=Decimal(5))
        )
        decision = manager.evaluate(
            signal(), state(equity_amount="10000", open_notional="49000")
        )
        assert decision.approved
        assert decision.notional is not None
        assert decision.notional.amount <= Decimal(1000)

    def test_no_headroom_under_the_total_cap_refuses_rather_than_sizing_zero(self) -> None:
        manager = RiskManager(
            RiskLimits(max_exposure_per_symbol=Decimal(5), max_total_exposure=Decimal(5))
        )
        decision = manager.evaluate(
            signal(), state(equity_amount="10000", open_notional="50000")
        )
        assert not decision.approved
        assert decision.reason is VetoReason.SIZE_BELOW_MINIMUM


class TestStateIntegrity:
    def test_mixed_currencies_in_the_state_are_refused(self) -> None:
        with pytest.raises(DomainError, match="two different units"):
            RiskState(
                equity=Money(Decimal(10_000), "USD"),
                peak_equity=Money(Decimal(10_000), "EUR"),
                day_start_equity=Money(Decimal(10_000), "USD"),
                day_realised_pnl=Money(Decimal(0), "USD"),
            )

    def test_a_zero_peak_is_refused_rather_than_latching_the_breaker(self) -> None:
        risk_state = RiskState(
            equity=Money(Decimal(10_000), USD),
            peak_equity=Money(Decimal(0), USD),
            day_start_equity=Money(Decimal(10_000), USD),
            day_realised_pnl=Money(Decimal(0), USD),
        )
        with pytest.raises(DomainError, match="latches the breaker on"):
            _ = risk_state.drawdown

    def test_a_wiped_account_cannot_size_anything(self) -> None:
        with pytest.raises(DomainError, match="equity must be positive"):
            RiskState(
                equity=Money(Decimal(0), USD),
                peak_equity=Money(Decimal(10_000), USD),
                day_start_equity=Money(Decimal(10_000), USD),
                day_realised_pnl=Money(Decimal(-10_000), USD),
            )

    def test_drawdown_is_zero_at_a_new_high(self) -> None:
        assert state(equity_amount="12000", peak="10000").drawdown == Decimal(0)


class TestExposureSizing:
    """Sizing to hold a share of equity, rather than to risk one."""

    def test_size_is_equity_times_target_divided_by_price(self) -> None:
        """1.0x of 10,000 USD at 1.10 buys 10,000 / 1.10 = 9,090.9 units."""
        manager = RiskManager(RiskLimits(target_exposure=Decimal(1)))
        decision = manager.evaluate(signal(), state())
        assert decision.approved
        # Rounded down to the contract step, never up: rounding a size up holds
        # more than was authorised.
        assert decision.quantity == Decimal(9090)

    def test_the_stop_distance_no_longer_changes_the_size(self) -> None:
        # The whole point. Under stop-based sizing a stop twice as far away
        # halves the position; here the stop is a backstop and the size is the
        # share of equity that was asked for.
        # min_reward_risk off: a very wide stop is vetoed on reward quality
        # before sizing is ever reached, which would hide what is being tested.
        manager = RiskManager(
            RiskLimits(target_exposure=Decimal(1), min_reward_risk=Decimal("0.01"))
        )
        wide = manager.evaluate(signal(stop="1.08000"), state())
        tight = manager.evaluate(signal(stop="1.09500"), state())
        assert wide.approved and tight.approved
        assert wide.quantity == tight.quantity

    def test_a_smaller_target_holds_proportionally_less(self) -> None:
        full = RiskManager(RiskLimits(target_exposure=Decimal(1))).evaluate(signal(), state())
        half = RiskManager(
            RiskLimits(target_exposure=Decimal("0.5"))
        ).evaluate(signal(), state())
        assert half.quantity == pytest.approx(full.quantity / 2)  # type: ignore[operator]

    def test_exposure_caps_still_bind(self) -> None:
        # It asks for a size; it does not get to demand one.
        manager = RiskManager(
            RiskLimits(
                target_exposure=Decimal(4),
                max_exposure_per_symbol=Decimal(1),
                max_total_exposure=Decimal(1),
            )
        )
        decision = manager.evaluate(signal(), state())
        assert decision.approved
        assert decision.quantity <= Decimal(10_000) / Decimal("1.10000")

    def test_omitting_it_leaves_stop_based_sizing_untouched(self) -> None:
        # The default must move nothing for every strategy already in the book.
        manager = RiskManager(RiskLimits(risk_per_trade=Decimal("0.01")))
        assert RiskLimits().target_exposure is None
        assert manager.evaluate(signal(), state()).quantity == Decimal(10_000)

"""Tests for signals and the scoring model."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.domain.instrument import Instrument
from apex.domain.signal import (
    Score,
    ScoreComponent,
    Signal,
    TakeProfit,
    sort_by_score,
)
from apex.domain.types import Direction, OrderType, SignalQuality, Timeframe
from apex.errors import DomainError

CREATED_AT = datetime(2026, 1, 15, 10, 0, tzinfo=UTC)


def _signal(instrument: Instrument, score: Score, **overrides: object) -> Signal:
    defaults: dict[str, object] = {
        "instrument": instrument,
        "direction": Direction.LONG,
        "strategy": "trend_pullback",
        "timeframe": Timeframe.H1,
        "created_at": CREATED_AT,
        "entry": Decimal("1.10000"),
        "stop_loss": Decimal("1.09800"),
        "score": score,
    }
    defaults.update(overrides)
    return Signal(**defaults)  # type: ignore[arg-type]


class TestScoreComponent:
    def test_rejects_awarding_more_than_was_available(self) -> None:
        with pytest.raises(DomainError, match="must fall within"):
            ScoreComponent("trend", points=50.0, max_points=40.0)

    def test_rejects_negative_points(self) -> None:
        with pytest.raises(DomainError, match="must fall within"):
            ScoreComponent("trend", points=-1.0, max_points=40.0)

    def test_rejects_a_component_that_can_award_nothing(self) -> None:
        with pytest.raises(DomainError, match="not evidence"):
            ScoreComponent("trend", points=0.0, max_points=0.0)

    def test_rejects_an_unnamed_component(self) -> None:
        with pytest.raises(DomainError, match="needs a name"):
            ScoreComponent("  ", points=1.0, max_points=1.0)

    def test_ratio_is_the_fraction_earned(self) -> None:
        assert ScoreComponent("trend", 30.0, 40.0).ratio == 0.75


class TestScoreIsBounded:
    def test_a_perfect_score_is_exactly_one_hundred(self, perfect_score: Score) -> None:
        assert perfect_score.total == 100.0

    def test_no_combination_of_components_can_exceed_one_hundred(self) -> None:
        """The defect this replaces: an additive model with a 1.5x multiplier reached ~217.

        With a ratio model the bound is arithmetic, not a convention that a new
        component can quietly violate.
        """
        many = Score(
            tuple(
                ScoreComponent(f"c{i}", points=float(i + 1), max_points=float(i + 1))
                for i in range(40)
            )
        )
        assert many.total == 100.0

    def test_an_empty_score_of_nothing_is_zero_not_negative(self) -> None:
        zeroed = Score.of(ScoreComponent("trend", 0.0, 40.0), ScoreComponent("mom", 0.0, 60.0))
        assert zeroed.total == 0.0

    def test_total_is_the_percentage_of_available_evidence(self, half_score: Score) -> None:
        assert half_score.total == 50.0

    def test_rejects_a_score_with_no_components(self) -> None:
        """An unexplained score is not reviewable after a loss."""
        with pytest.raises(DomainError, match="at least one component"):
            Score(())

    def test_rejects_counting_the_same_evidence_twice(self) -> None:
        """Gate-plus-points double counting left ~70 of the old model's 100 points constant."""
        with pytest.raises(DomainError, match="duplicate score component"):
            Score.of(
                ScoreComponent("trend", 40.0, 40.0),
                ScoreComponent("trend", 30.0, 30.0),
            )

    def test_adding_an_easy_component_lowers_scores_that_lack_it(self) -> None:
        """Deliberate: it prevents the inflation that comes from stacking easy criteria."""
        before = Score.of(ScoreComponent("trend", 40.0, 40.0))
        after = Score.of(
            ScoreComponent("trend", 40.0, 40.0),
            ScoreComponent("volume", 0.0, 40.0),
        )
        assert before.total == 100.0
        assert after.total == 50.0


class TestScoreReporting:
    @pytest.mark.parametrize(
        ("earned", "expected"),
        [
            (100.0, SignalQuality.EXCEPTIONAL),
            (85.0, SignalQuality.EXCEPTIONAL),
            (84.9, SignalQuality.STRONG),
            (70.0, SignalQuality.STRONG),
            (55.0, SignalQuality.MODERATE),
            (54.9, SignalQuality.WEAK),
            (0.0, SignalQuality.WEAK),
        ],
    )
    def test_quality_bands(self, earned: float, expected: SignalQuality) -> None:
        score = Score.of(ScoreComponent("all", points=earned, max_points=100.0))
        assert score.quality is expected

    def test_missing_lists_what_the_setup_lacked(self) -> None:
        """The most useful field in a post-mortem; a single number never says this."""
        score = Score.of(
            ScoreComponent("trend", 40.0, 40.0),
            ScoreComponent("volume", 0.0, 30.0),
            ScoreComponent("structure", 0.0, 30.0),
        )
        assert [c.name for c in score.missing()] == ["volume", "structure"]

    def test_get_finds_a_component_by_name(self, half_score: Score) -> None:
        component = half_score.get("trend")
        assert component is not None
        assert component.points == 20.0

    def test_get_returns_none_for_an_absent_component(self, half_score: Score) -> None:
        assert half_score.get("nope") is None

    def test_as_dict_gives_ratios_for_charting(self, half_score: Score) -> None:
        assert half_score.as_dict() == {"trend": 0.5, "momentum": 0.5}

    def test_str_shows_the_scale(self, half_score: Score) -> None:
        assert str(half_score) == "50.0/100 (weak)"


class TestTakeProfit:
    def test_rejects_a_fraction_above_one(self) -> None:
        with pytest.raises(DomainError, match=r"in \(0, 1\]"):
            TakeProfit(Decimal("1.10500"), Decimal("1.5"))

    def test_rejects_a_zero_fraction(self) -> None:
        with pytest.raises(DomainError, match=r"in \(0, 1\]"):
            TakeProfit(Decimal("1.10500"), Decimal(0))

    def test_rejects_a_non_positive_price(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            TakeProfit(Decimal(0))


class TestSignalDirectionInvariants:
    def test_a_long_cannot_have_its_stop_above_its_entry(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        """Not a protective stop but an immediate exit, and it makes risk distance negative."""
        with pytest.raises(DomainError, match="stop must sit below"):
            _signal(eurusd, perfect_score, stop_loss=Decimal("1.10500"))

    def test_a_long_cannot_have_its_stop_at_its_entry(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        """Zero risk distance would divide by zero during sizing."""
        with pytest.raises(DomainError, match="stop must sit below"):
            _signal(eurusd, perfect_score, stop_loss=Decimal("1.10000"))

    def test_a_short_cannot_have_its_stop_below_its_entry(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        with pytest.raises(DomainError, match="stop must sit above"):
            _signal(
                eurusd,
                perfect_score,
                direction=Direction.SHORT,
                stop_loss=Decimal("1.09800"),
            )

    def test_a_valid_short_is_accepted(self, eurusd: Instrument, perfect_score: Score) -> None:
        signal = _signal(
            eurusd,
            perfect_score,
            direction=Direction.SHORT,
            stop_loss=Decimal("1.10200"),
            take_profits=(TakeProfit(Decimal("1.09600")),),
        )
        assert signal.reward_risk == Decimal(2)

    def test_a_target_behind_the_entry_would_close_at_a_loss(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        with pytest.raises(DomainError, match="close the position at a loss"):
            _signal(eurusd, perfect_score, take_profits=(TakeProfit(Decimal("1.09500")),))

    def test_targets_must_run_from_nearest_to_furthest(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        with pytest.raises(DomainError, match="must be ordered"):
            _signal(
                eurusd,
                perfect_score,
                take_profits=(
                    TakeProfit(Decimal("1.10600"), Decimal("0.5")),
                    TakeProfit(Decimal("1.10200"), Decimal("0.5")),
                ),
            )

    def test_fractions_cannot_close_more_than_the_whole_position(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        with pytest.raises(DomainError, match="more than the whole position"):
            _signal(
                eurusd,
                perfect_score,
                take_profits=(
                    TakeProfit(Decimal("1.10200"), Decimal("0.7")),
                    TakeProfit(Decimal("1.10600"), Decimal("0.7")),
                ),
            )

    def test_a_partial_plan_leaving_a_runner_is_allowed(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        signal = _signal(
            eurusd,
            perfect_score,
            take_profits=(TakeProfit(Decimal("1.10200"), Decimal("0.5")),),
        )
        assert signal.take_profits[0].fraction == Decimal("0.5")

    def test_no_targets_at_all_is_allowed_for_trailing_strategies(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        signal = _signal(eurusd, perfect_score)
        assert signal.take_profits == ()
        assert signal.reward_risk is None


class TestSignalPricing:
    def test_a_limit_signal_needs_a_limit_price(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        with pytest.raises(DomainError, match="no limit_price"):
            _signal(eurusd, perfect_score, order_type=OrderType.LIMIT)

    def test_a_market_signal_carrying_a_limit_price_is_rejected(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        """It would be silently ignored at submission, which is worse than an error."""
        with pytest.raises(DomainError, match="silently ignored"):
            _signal(eurusd, perfect_score, limit_price=Decimal("1.10000"))

    def test_rejects_a_non_positive_entry(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            _signal(eurusd, perfect_score, entry=Decimal(0))

    def test_rejects_a_float_price(self, eurusd: Instrument, perfect_score: Score) -> None:
        with pytest.raises(DomainError, match="passed as float"):
            _signal(eurusd, perfect_score, entry=1.10)

    def test_requires_a_strategy_name(self, eurusd: Instrument, perfect_score: Score) -> None:
        """Recorded on the resulting trade; without it per-strategy statistics are impossible."""
        with pytest.raises(DomainError, match="must name the strategy"):
            _signal(eurusd, perfect_score, strategy="   ")

    def test_rejects_a_naive_creation_time(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            _signal(eurusd, perfect_score, created_at=datetime(2026, 1, 15, 10, 0))


class TestRewardMeasures:
    def test_risk_per_unit_is_the_stop_distance(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        assert _signal(eurusd, perfect_score).risk_per_unit == Decimal("0.00200")

    def test_reward_risk_uses_the_furthest_target(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        signal = _signal(
            eurusd,
            perfect_score,
            take_profits=(
                TakeProfit(Decimal("1.10200"), Decimal("0.5")),
                TakeProfit(Decimal("1.10600"), Decimal("0.5")),
            ),
        )
        assert signal.reward_risk == Decimal(3)

    def test_expected_reward_risk_reflects_what_a_scaled_exit_actually_earns(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        """Half at 1R and half at 3R yields 2R, not 3R.

        Reporting the furthest target as *the* R:R overstates every scaled plan,
        and it is the number most likely to meet a minimum-R:R filter.
        """
        signal = _signal(
            eurusd,
            perfect_score,
            take_profits=(
                TakeProfit(Decimal("1.10200"), Decimal("0.5")),
                TakeProfit(Decimal("1.10600"), Decimal("0.5")),
            ),
        )
        assert signal.reward_risk == Decimal(3)
        assert signal.expected_reward_risk == Decimal(2)

    def test_an_unassigned_runner_contributes_nothing_to_the_expectation(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        """So expected_reward_risk is a lower bound, never an optimistic one."""
        signal = _signal(
            eurusd,
            perfect_score,
            take_profits=(TakeProfit(Decimal("1.10200"), Decimal("0.5")),),
        )
        assert signal.expected_reward_risk == Decimal("0.5")

    def test_both_measures_are_none_without_targets(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        signal = _signal(eurusd, perfect_score)
        assert signal.reward_risk is None
        assert signal.expected_reward_risk is None

    def test_risk_in_pips_uses_the_instrument_convention(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        assert _signal(eurusd, perfect_score).risk_pips == Decimal(20)

    def test_risk_in_pips_is_none_for_an_equity(
        self, aapl: Instrument, perfect_score: Score
    ) -> None:
        signal = _signal(
            aapl, perfect_score, entry=Decimal("190.00"), stop_loss=Decimal("187.00")
        )
        assert signal.risk_pips is None

    def test_quality_delegates_to_the_score(
        self, eurusd: Instrument, half_score: Score
    ) -> None:
        assert _signal(eurusd, half_score).quality is SignalQuality.WEAK


class TestExpiry:
    def test_a_signal_without_an_expiry_never_expires(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        signal = _signal(eurusd, perfect_score)
        assert not signal.is_expired(CREATED_AT + timedelta(days=365))

    def test_expiry_is_reached_at_the_stated_instant(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        expiry = CREATED_AT + timedelta(hours=2)
        signal = _signal(eurusd, perfect_score, expires_at=expiry)
        assert not signal.is_expired(expiry - timedelta(seconds=1))
        assert signal.is_expired(expiry)

    def test_rejects_an_expiry_at_or_before_creation(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        with pytest.raises(DomainError, match="before its creation"):
            _signal(eurusd, perfect_score, expires_at=CREATED_AT)


class TestRationale:
    def test_a_filter_can_add_reasons_without_touching_prices(
        self, eurusd: Instrument, perfect_score: Score
    ) -> None:
        """The returned signal is a new frozen object; every price on it is unchanged."""
        original = _signal(eurusd, perfect_score, rationale=("H4 uptrend",))
        annotated = original.with_rationale("spread within limit")
        assert annotated.rationale == ("H4 uptrend", "spread within limit")
        assert annotated.entry == original.entry
        assert annotated.stop_loss == original.stop_loss
        assert original.rationale == ("H4 uptrend",)

    def test_str_summarises_the_trade(self, eurusd: Instrument, perfect_score: Score) -> None:
        signal = _signal(
            eurusd, perfect_score, take_profits=(TakeProfit(Decimal("1.10600")),)
        )
        text = str(signal)
        assert "trend_pullback" in text
        assert "EUR_USD" in text
        assert "3.00R" in text


class TestSorting:
    def test_orders_best_first(self, eurusd: Instrument) -> None:
        weak = _signal(eurusd, Score.of(ScoreComponent("a", 10.0, 100.0)))
        strong = _signal(eurusd, Score.of(ScoreComponent("a", 90.0, 100.0)))
        assert sort_by_score([weak, strong]) == [strong, weak]

    def test_ties_break_on_reward_risk(self, eurusd: Instrument) -> None:
        score = Score.of(ScoreComponent("a", 50.0, 100.0))
        modest = _signal(eurusd, score, take_profits=(TakeProfit(Decimal("1.10200")),))
        ambitious = _signal(eurusd, score, take_profits=(TakeProfit(Decimal("1.10600")),))
        assert sort_by_score([modest, ambitious]) == [ambitious, modest]

    def test_the_order_is_stable_so_a_run_is_reproducible(
        self, eurusd: Instrument, usdjpy: Instrument
    ) -> None:
        """Which signals get through the exposure cap must not depend on dict order."""
        score = Score.of(ScoreComponent("a", 50.0, 100.0))
        fx = _signal(eurusd, score)
        jpy = _signal(usdjpy, score, entry=Decimal("150.000"), stop_loss=Decimal("149.500"))
        assert sort_by_score([jpy, fx]) == sort_by_score([fx, jpy])

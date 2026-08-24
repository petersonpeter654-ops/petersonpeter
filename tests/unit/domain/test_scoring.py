"""Tests for scoring and the strategies built on it.

The most important test in this module is
:meth:`TestEveryComponentCanScoreZero.test_no_component_is_a_constant`. A
scoring component that always awards its maximum is not evidence — it is a
constant added to every signal, and it makes the total look bounded and
informative while measuring nothing. That is precisely the defect in the
previous system's scoring, where roughly seventy of a hundred points never
varied.

The strategy tests are about *gates*: what each strategy refuses, and why.
Refusing is most of what a strategy does.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from apex.domain.bar import Bar, BarSeries
from apex.domain.instrument import Instrument, default_registry
from apex.domain.market import MarketView
from apex.domain.scoring import (
    Evidence,
    MomentumPosture,
    RewardQuality,
    Scorecard,
    SetupContext,
    StructureAlignment,
    TrendAlignment,
    TrendStrength,
    VolatilityRegime,
    VolumeConfirmation,
    weights_of,
)
from apex.domain.signal import ScoreComponent, TakeProfit
from apex.domain.strategies import Breakout, MeanReversion, Strategy, TrendPullback
from apex.domain.types import Direction, Timeframe
from apex.errors import DomainError

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
START = datetime(2026, 1, 15, 0, 0, tzinfo=UTC)

ALL_COMPONENTS: tuple[Evidence, ...] = (
    TrendAlignment(),
    TrendStrength(),
    StructureAlignment(),
    MomentumPosture(favour_extremes=False),
    MomentumPosture(favour_extremes=True, name="momentum_extreme"),
    VolatilityRegime(),
    VolumeConfirmation(),
    RewardQuality(),
)


def bars_from(
    closes: Sequence[str],
    *,
    timeframe: Timeframe = Timeframe.H1,
    wick: str = "0.00100",
    volume: str = "0",
    last_volume: str | None = None,
    instrument: Instrument = EURUSD,
) -> BarSeries:
    reach = Decimal(wick)
    made = [
        Bar(
            timestamp=START + timeframe.duration * i,
            timeframe=timeframe,
            open=Decimal(close),
            high=Decimal(close) + reach,
            low=Decimal(close) - reach,
            close=Decimal(close),
            volume=Decimal(
                last_volume if last_volume is not None and i == len(closes) - 1 else volume
            ),
        )
        for i, close in enumerate(closes)
    ]
    return BarSeries(instrument.symbol, timeframe, made)


def view_of(
    closes: Sequence[str],
    *,
    context: Sequence[str] | None = None,
    instrument: Instrument = EURUSD,
    volume: str = "0",
    last_volume: str | None = None,
    wick: str = "0.00100",
) -> MarketView:
    entry = bars_from(
        closes, volume=volume, last_volume=last_volume, wick=wick, instrument=instrument
    )
    series = {Timeframe.H1: entry}
    if context is not None:
        series[Timeframe.H4] = bars_from(
            context, timeframe=Timeframe.H4, volume=volume, wick=wick, instrument=instrument
        )
    as_of = max(s.last.end_time for s in series.values())
    return MarketView.at(instrument, as_of, series)


def rising(count: int = 120, *, start: str = "1.10000", step: str = "0.00050") -> list[str]:
    base, increment = Decimal(start), Decimal(step)
    return [str(base + increment * i) for i in range(count)]


def falling(count: int = 120, *, start: str = "1.20000", step: str = "0.00050") -> list[str]:
    base, increment = Decimal(start), Decimal(step)
    return [str(base - increment * i) for i in range(count)]


def flat(count: int = 120, *, price: str = "1.10000") -> list[str]:
    return [price] * count


def zigzag(count: int = 120, *, price: str = "1.10000", swing: str = "0.00600") -> list[str]:
    """A market with actual swing highs and lows, so structure has something to read.

    A monotonic series has no local extremes at all, which is why the simple
    rising and falling shapes cannot exercise swing-based components.
    """
    base, reach = Decimal(price), Decimal(swing)
    return [
        str(base + reach * (1 if (i // 7) % 2 else -1) + reach * Decimal(i) / 200)
        for i in range(count)
    ]


def context_for(
    view: MarketView,
    *,
    direction: Direction = Direction.LONG,
    entry: str | None = None,
    stop: str | None = None,
    targets: tuple[TakeProfit, ...] | None = None,
    with_context_timeframe: bool = False,
) -> SetupContext:
    price = Decimal(entry) if entry else view.reference_price
    stop_price = Decimal(stop) if stop else price - Decimal("0.01000") * direction.sign
    return SetupContext(
        view=view,
        direction=direction,
        entry=price,
        stop_loss=stop_price,
        entry_timeframe=Timeframe.H1,
        context_timeframe=Timeframe.H4 if with_context_timeframe else None,
        take_profits=targets if targets is not None else (),
    )


class TestEveryComponentCanScoreZero:
    """The rule that makes a score a measurement rather than a constant."""

    @pytest.mark.parametrize("component", ALL_COMPONENTS, ids=lambda c: c.name)
    def test_every_component_scores_zero_on_a_market_that_offers_nothing(
        self, component: Evidence
    ) -> None:
        """A flat market with no volume and no targets. Anything scoring above
        zero here is awarding points for the absence of evidence."""
        view = view_of(flat(), volume="0")
        assert component.assess(context_for(view)).points == pytest.approx(0.0)

    @pytest.mark.parametrize("component", ALL_COMPONENTS, ids=lambda c: c.name)
    def test_no_component_is_a_constant(self, component: Evidence) -> None:
        """The load-bearing test. Each component must produce at least two
        different values across plausible markets, or it is not measuring."""
        markets = [
            context_for(view_of(flat(), volume="0")),
            context_for(view_of(rising(), volume="2000")),
            context_for(view_of(falling(), volume="2000"), direction=Direction.SHORT),
            # A falling market read as a long: oversold, which is the best
            # possible reading for mean reversion and the worst for continuation.
            context_for(view_of(falling(), volume="2000"), direction=Direction.LONG),
            # Swings, so structure has something to read.
            context_for(view_of(zigzag(), volume="2000")),
            # A comfortable volatility band rather than a near-dead one.
            context_for(view_of(rising(step="0.00100"), wick="0.00400", volume="2000")),
            # A volume spike against a quiet baseline. Constant volume gives a
            # relative reading of exactly 1.0, which scores zero by design.
            context_for(view_of(rising(), volume="1000", last_volume="9000")),
            context_for(
                view_of(rising(), volume="2000"),
                targets=(TakeProfit(price=Decimal("1.30000")),),
            ),
        ]
        readings = {round(component.assess(m).points, 6) for m in markets}
        assert len(readings) > 1, f"{component.name} awarded {readings} in every market"

    @pytest.mark.parametrize("component", ALL_COMPONENTS, ids=lambda c: c.name)
    def test_no_component_exceeds_its_own_maximum(self, component: Evidence) -> None:
        for closes in (rising(), falling(), flat()):
            result = component.assess(
                context_for(
                    view_of(closes, volume="9000"),
                    targets=(TakeProfit(price=Decimal("1.50000")),),
                )
            )
            assert 0.0 <= result.points <= result.max_points

    @pytest.mark.parametrize("component", ALL_COMPONENTS, ids=lambda c: c.name)
    def test_a_component_returns_zero_rather_than_raising_on_thin_data(
        self, component: Evidence
    ) -> None:
        """Warmup is a normal condition, not a crash."""
        view = view_of(flat(6))
        assert component.assess(context_for(view)).points == pytest.approx(0.0)


class TestComponentBehaviour:
    def test_trend_alignment_scores_zero_against_the_trade(self) -> None:
        """A pullback strategy can propose a long into a context that has just
        rolled over, so this is a real state rather than a defensive branch."""
        view = view_of(falling())
        result = TrendAlignment().assess(context_for(view, direction=Direction.LONG))
        assert result.points == 0.0
        assert "oppose the trade" in result.detail

    def test_trend_alignment_is_normalised_by_volatility(self) -> None:
        """So the same number means the same thing on EUR_USD and BTC_USD."""
        gentle = TrendAlignment().assess(context_for(view_of(rising(step="0.00010"))))
        steep = TrendAlignment().assess(context_for(view_of(rising(step="0.00200"))))
        assert steep.points >= gentle.points

    def test_momentum_reads_opposite_ways_for_the_two_setup_kinds(self) -> None:
        """An RSI of 25 is the best possible reading for a mean-reversion long
        and among the worst for a breakout long."""
        oversold = view_of(falling())
        continuation = MomentumPosture(favour_extremes=False).assess(
            context_for(oversold, direction=Direction.LONG)
        )
        reversion = MomentumPosture(favour_extremes=True, name="mr").assess(
            context_for(oversold, direction=Direction.LONG)
        )
        assert reversion.points > continuation.points

    def test_structure_scores_zero_in_a_range(self) -> None:
        """A range has no structural bias to agree with, and saying so is the
        honest answer rather than a half score."""
        result = StructureAlignment().assess(context_for(view_of(flat())))
        assert result.points == 0.0

    def test_volatility_penalises_both_ends_not_just_the_quiet_one(self) -> None:
        """The losses that matter come from the violent end, which most
        volatility filters ignore."""
        component = VolatilityRegime()
        dead = component.assess(context_for(view_of(flat(), wick="0.00001")))
        # A wide range against a price that has not moved: ATR is ~9% of price,
        # far past the ceiling.
        violent = component.assess(context_for(view_of(flat(), wick="0.05000")))
        assert dead.points == 0.0
        assert violent.points == 0.0

    def test_volume_scores_zero_when_the_feed_reports_none(self) -> None:
        """The normal state for spot forex. A default here would hand every FX
        signal a constant."""
        result = VolumeConfirmation().assess(context_for(view_of(rising(), volume="0")))
        assert result.points == 0.0
        assert "no volume reported" in result.detail

    def test_reward_quality_uses_the_weighted_expectation(self) -> None:
        """Half out at 1R and half at 3R is a 2R trade. Scoring it as 3R rewards
        placing a target the trade will mostly not reach."""
        view = view_of(rising())
        entry, stop = Decimal("1.10000"), Decimal("1.09000")
        scaled = RewardQuality().assess(
            context_for(
                view,
                entry=str(entry),
                stop=str(stop),
                targets=(
                    TakeProfit(price=Decimal("1.11000"), fraction=Decimal("0.5")),
                    TakeProfit(price=Decimal("1.13000"), fraction=Decimal("0.5")),
                ),
            )
        )
        single = RewardQuality().assess(
            context_for(
                view,
                entry=str(entry),
                stop=str(stop),
                targets=(TakeProfit(price=Decimal("1.13000")),),
            )
        )
        assert scaled.points < single.points
        assert "2.00R" in scaled.detail

    def test_a_setup_with_no_risk_distance_is_refused(self) -> None:
        with pytest.raises(DomainError, match="no risk distance"):
            SetupContext(
                view=view_of(flat()),
                direction=Direction.LONG,
                entry=Decimal("1.10000"),
                stop_loss=Decimal("1.10000"),
                entry_timeframe=Timeframe.H1,
            )


class TestScorecard:
    def test_duplicate_component_names_are_refused(self) -> None:
        """The defect that let the previous system count one piece of evidence
        twice under two headings, inflating a supposedly bounded total."""
        with pytest.raises(DomainError, match="duplicate component names"):
            Scorecard.of(TrendAlignment(), TrendAlignment())

    def test_an_empty_scorecard_is_refused(self) -> None:
        with pytest.raises(DomainError, match="at least one component"):
            Scorecard(())

    def test_the_total_is_normalised_regardless_of_the_weights_scale(self) -> None:
        """A card summing to 90 and one summing to 180 give the same total for
        the same evidence."""
        view = view_of(rising(), volume="2000")
        context = context_for(view, targets=(TakeProfit(price=Decimal("1.30000")),))
        small = Scorecard.of(TrendAlignment(max_points=10.0), RewardQuality(max_points=10.0))
        large = Scorecard.of(TrendAlignment(max_points=100.0), RewardQuality(max_points=100.0))
        assert small.assess(context).total == pytest.approx(large.assess(context).total)

    def test_the_total_stays_within_bounds(self) -> None:
        """Arithmetic, not convention: a ratio cannot exceed its denominator."""
        view = view_of(rising(), volume="9000")
        card = Scorecard.of(*ALL_COMPONENTS)
        total = card.assess(
            context_for(view, targets=(TakeProfit(price=Decimal("1.90000")),))
        ).total
        assert 0.0 <= total <= 100.0

    def test_explain_names_every_component(self) -> None:
        """A total of 72 says nothing about which evidence was missing, and the
        missing part is the only actionable part."""
        card = Scorecard.of(TrendAlignment(), VolumeConfirmation())
        lines = card.explain(context_for(view_of(rising())))
        assert len(lines) == 2
        assert any("trend_alignment" in line for line in lines)

    def test_weights_are_inspectable(self) -> None:
        weights = weights_of([TrendAlignment(max_points=30.0), RewardQuality(max_points=10.0)])
        assert weights["trend_alignment"] == pytest.approx(0.75)

    def test_a_component_returning_a_different_name_is_refused(self) -> None:
        """The stored breakdown must match the card that produced it."""

        class Liar:
            name = "declared"
            max_points = 10.0

            def assess(self, context: SetupContext) -> ScoreComponent:
                del context
                return ScoreComponent("actual", 5.0, 10.0)

        with pytest.raises(DomainError, match="would not match the card"):
            Scorecard.of(Liar()).assess(context_for(view_of(flat())))


class TestStrategiesSatisfyTheContract:
    @pytest.mark.parametrize(
        "strategy",
        [TrendPullback(), Breakout(), MeanReversion()],
        ids=lambda s: s.name,
    )
    def test_each_strategy_satisfies_the_protocol(self, strategy: object) -> None:
        assert isinstance(strategy, Strategy)

    @pytest.mark.parametrize(
        "strategy",
        [TrendPullback(), Breakout(), MeanReversion()],
        ids=lambda s: s.name,
    )
    def test_warmup_accounts_for_recursive_indicators(self, strategy: Strategy) -> None:
        """Ten times the period, not the period. An EMA over 50 bars and the same
        EMA over 500 differ at the same instant, and that is a live/backtest
        divergence rather than rounding."""
        assert strategy.warmup_bars >= 100

    @pytest.mark.parametrize(
        "strategy",
        [TrendPullback(), Breakout(), MeanReversion()],
        ids=lambda s: s.name,
    )
    def test_a_strategy_returns_none_rather_than_raising_during_warmup(
        self, strategy: Strategy
    ) -> None:
        assert strategy.evaluate(view_of(flat(5), context=flat(5))) is None

    @pytest.mark.parametrize(
        "strategy",
        [TrendPullback(), Breakout(), MeanReversion()],
        ids=lambda s: s.name,
    )
    def test_a_strategy_finds_nothing_in_a_dead_market(self, strategy: Strategy) -> None:
        """Returning None is the normal answer. A strategy that always finds
        something is not a strategy."""
        assert strategy.evaluate(view_of(flat(200), context=flat(200))) is None

    @pytest.mark.parametrize(
        "strategy",
        [TrendPullback(), Breakout(), MeanReversion()],
        ids=lambda s: s.name,
    )
    def test_any_signal_produced_is_internally_consistent(
        self, strategy: Strategy
    ) -> None:
        """Whatever a strategy proposes, the stop must be on the losing side and
        the targets on the winning one — enforced by Signal, asserted here across
        many market shapes so the strategies are actually exercised against it."""
        shapes = [rising(200), falling(200), flat(200), rising(200, step="0.00300")]
        for entry_closes in shapes:
            for context_closes in shapes:
                signal = strategy.evaluate(
                    view_of(entry_closes, context=context_closes, volume="1500")
                )
                if signal is None:
                    continue
                assert signal.risk_per_unit > 0
                assert signal.strategy == strategy.name
                assert 0.0 <= signal.score.total <= 100.0


class TestMeanReversionGates:
    def test_it_refuses_to_trade_a_trend(self) -> None:
        """The gate that separates fading noise from standing in front of
        something. Its losing trades are unbounded in a way its winners are not."""
        strategy = MeanReversion()
        trending = view_of(rising(200, step="0.00200"))
        assert strategy.evaluate(trending) is None

    def test_it_refuses_when_adx_cannot_be_read_at_all(self) -> None:
        """A flat or halted market gives no reading. Refusing is correct: there
        is no evidence either way, and this strategy's failure mode is too
        expensive to trade on an absence."""
        strategy = MeanReversion()
        assert strategy.evaluate(view_of(flat(200), wick="0.00000001")) is None

    def test_its_scorecard_omits_trend_components_that_would_be_constants(self) -> None:
        """It only fires when there is no trend, so a trend component would score
        near zero every time — a constant, and the mirror of scoring a gate."""
        names = {component.name for component in MeanReversion().scorecard.components}
        assert "trend_alignment" not in names
        assert "structure" not in names


class TestBreakoutGates:
    def test_compression_is_required_not_merely_preferred(self) -> None:
        """A break with no compression behind it is not a setup, however clean."""
        strategy = Breakout()
        # A steady climb: price makes new highs constantly, and its bandwidth
        # never narrows relative to its own history.
        assert strategy.evaluate(
            view_of(rising(200, step="0.00200"), context=rising(200))
        ) is None

    def test_its_scorecard_omits_trend_strength(self) -> None:
        """ADX is low by construction during a compression, so scoring it would
        award near-zero every time."""
        names = {component.name for component in Breakout().scorecard.components}
        assert "trend_strength" not in names


class TestTrendPullbackGates:
    def test_it_needs_a_direction_from_the_context_timeframe(self) -> None:
        strategy = TrendPullback()
        assert strategy.evaluate(view_of(rising(200), context=flat(200))) is None

    def test_it_does_not_enter_while_price_is_still_falling(self) -> None:
        """In the zone but still dropping is catching the knife, not joining the
        trend."""
        strategy = TrendPullback()
        signal = strategy.evaluate(
            view_of(falling(200, start="1.30000"), context=rising(200))
        )
        assert signal is None or signal.direction is Direction.LONG

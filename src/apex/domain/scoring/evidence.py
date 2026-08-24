"""Evidence: the reusable pieces a signal's score is built from.

A strategy decides *whether* a setup exists. Scoring decides *how good* it is,
and it does that by asking a fixed set of questions that every setup can be
asked. Keeping them here rather than inside each strategy means two strategies
that both score 78 mean roughly the same thing by it.

**The one rule that makes a score informative: a component must be able to score
zero.** If a strategy only ever proposes setups where the trend already aligns,
then scoring trend alignment awards full marks every time — and those points are
a constant, not a measurement. The previous system's scoring had roughly seventy
of its hundred points in that state, which is why its "premium" threshold
selected nothing in particular.

Two consequences follow, and both are enforced by
``tests/unit/domain/test_scoring.py``:

* Every component here can return zero for a plausible market. Where a
  strategy's own entry conditions already guarantee a component's maximum, that
  component does not belong in its scorecard.
* Nothing scores a condition the strategy used as a *gate*. A setup that cannot
  exist without ADX above 25 must not also be awarded points for ADX being above
  25.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol, runtime_checkable

from apex.domain.indicators.momentum import rsi
from apex.domain.indicators.structure import market_structure
from apex.domain.indicators.trend import adx, ema
from apex.domain.indicators.volatility import atr_percent
from apex.domain.indicators.volume import relative_volume
from apex.domain.market import MarketView
from apex.domain.signal import ScoreComponent, TakeProfit
from apex.domain.types import Direction, Timeframe
from apex.errors import DomainError, InsufficientDataError

__all__ = [
    "Evidence",
    "MomentumPosture",
    "RewardQuality",
    "SetupContext",
    "StructureAlignment",
    "TrendAlignment",
    "TrendStrength",
    "VolatilityRegime",
    "VolumeConfirmation",
]


@dataclass(frozen=True, slots=True)
class SetupContext:
    """Everything an evidence component needs to judge a proposed trade.

    Carries the *proposal* as well as the market, because several components
    judge the trade rather than the conditions — where the stop sits, what the
    targets are worth. A component that only saw the market could not tell a
    good entry from a bad one at the same moment.
    """

    view: MarketView
    direction: Direction
    entry: Decimal
    stop_loss: Decimal
    entry_timeframe: Timeframe
    take_profits: tuple[TakeProfit, ...] = ()
    context_timeframe: Timeframe | None = None

    def __post_init__(self) -> None:
        if self.entry <= 0 or self.stop_loss <= 0:
            raise DomainError("setup prices must be positive")
        if self.risk_per_unit <= 0:
            raise DomainError(
                f"entry {self.entry} and stop {self.stop_loss} give no risk distance; "
                "there is nothing to score against"
            )

    @property
    def risk_per_unit(self) -> Decimal:
        return abs(self.entry - self.stop_loss)

    @property
    def bias(self) -> Timeframe:
        """The timeframe used for context, falling back to the entry timeframe."""
        return self.context_timeframe or self.entry_timeframe


@runtime_checkable
class Evidence(Protocol):
    """One question asked of every setup."""

    @property
    def name(self) -> str:
        """Stable identifier. Stored on the signal, so treat it as permanent."""
        ...

    @property
    def max_points(self) -> float:
        """The most this component can contribute.

        Weights the question against the others. The scale is arbitrary — what
        matters is the ratio between components, because the total is
        normalised to 100 by :class:`~apex.domain.signal.Score`.
        """
        ...

    def assess(self, context: SetupContext) -> ScoreComponent:
        """Judge the setup.

        Must return a component with ``0 <= points <= max_points``, and must
        return zero rather than raising when the evidence is simply absent. A
        component that raises on thin data turns a warmup condition into a
        crash; a component that cannot return zero is not measuring anything.
        """
        ...


def _scaled(value: float, low: float, high: float) -> float:
    """Map ``value`` onto 0..1 across the band ``[low, high]``, clamped."""
    if high <= low:
        raise DomainError(f"scaling band must be increasing, got [{low}, {high}]")
    return max(0.0, min(1.0, (value - low) / (high - low)))


@dataclass(frozen=True, slots=True)
class TrendAlignment:
    """Does the higher timeframe agree with the trade's direction?

    Scores the *separation* between a fast and a slow moving average, not merely
    which is on top. A crossover that happened one bar ago and a trend that has
    been running for months both have the fast average above the slow one; only
    the separation distinguishes them, and it is normalised by ATR so the answer
    means the same thing on EUR_USD and BTC_USD.

    Scores zero when the averages are the wrong way round for the direction —
    which is a real and common state, since a pullback strategy can propose a
    long into a market whose context has just rolled over.
    """

    fast: int = 21
    slow: int = 50
    max_points: float = 25.0
    name: str = "trend_alignment"

    def assess(self, context: SetupContext) -> ScoreComponent:
        try:
            closes = context.view.bars(context.bias).close_floats
            quick = ema(closes, self.fast).last
            slow = ema(closes, self.slow).last
            width = atr_percent(context.view.bars(context.bias)).last
        except InsufficientDataError:
            return ScoreComponent(
                self.name, 0.0, self.max_points, "not enough history to judge trend"
            )

        reference = float(context.view.reference_price)
        if reference <= 0 or width <= 0:
            return ScoreComponent(self.name, 0.0, self.max_points, "no usable volatility")

        separation = (quick - slow) / reference * context.direction.sign
        # Expressed in ATRs so the same number means the same thing everywhere.
        in_atrs = separation / width
        if in_atrs <= 0:
            return ScoreComponent(
                self.name,
                0.0,
                self.max_points,
                f"averages oppose the trade ({in_atrs:.2f} ATR against)",
            )
        ratio = _scaled(in_atrs, 0.0, 2.0)
        return ScoreComponent(
            self.name,
            ratio * self.max_points,
            self.max_points,
            f"fast above slow by {in_atrs:.2f} ATR",
        )


@dataclass(frozen=True, slots=True)
class TrendStrength:
    """How directional the market is, by ADX.

    Deliberately not a gate. ADX says nothing about *which* way — it rises just
    as decisively in a crash — so it belongs in the score alongside a directional
    component rather than as a filter on its own.

    Include this only in strategies that do not already require a minimum ADX to
    fire. In a breakout strategy that gates on ADX above 25, this would award a
    near-constant number of points and measure nothing.
    """

    period: int = 14
    floor: float = 15.0
    ceiling: float = 40.0
    max_points: float = 20.0
    name: str = "trend_strength"

    def assess(self, context: SetupContext) -> ScoreComponent:
        try:
            reading = adx(context.view.bars(context.bias), self.period).adx.last
        except InsufficientDataError:
            return ScoreComponent(self.name, 0.0, self.max_points, "ADX still warming up")
        ratio = _scaled(reading, self.floor, self.ceiling)
        return ScoreComponent(
            self.name, ratio * self.max_points, self.max_points, f"ADX {reading:.1f}"
        )


@dataclass(frozen=True, slots=True)
class MomentumPosture:
    """Is momentum where it should be for this kind of entry?

    Args:
        favour_extremes: ``True`` for a mean-reversion setup, which wants RSI
            stretched against the trade's direction — an oversold reading for a
            long. ``False`` for a continuation setup, which wants momentum with
            the trade but *not* exhausted.

    The two readings are opposite, which is exactly why this takes a flag rather
    than being two near-identical classes. An RSI of 25 is the best possible
    reading for a mean-reversion long and among the worst for a breakout long.
    """

    period: int = 14
    favour_extremes: bool = False
    max_points: float = 15.0
    name: str = "momentum"

    def assess(self, context: SetupContext) -> ScoreComponent:
        try:
            closes = context.view.bars(context.entry_timeframe).close_floats
            reading = rsi(closes, self.period).last
        except InsufficientDataError:
            return ScoreComponent(self.name, 0.0, self.max_points, "RSI still warming up")

        # Read from the trade's point of view: for a short, an RSI of 70 is as
        # stretched as an RSI of 30 is for a long.
        aligned = reading if context.direction is Direction.LONG else 100.0 - reading

        if self.favour_extremes:
            ratio = _scaled(40.0 - aligned, 0.0, 25.0)
            detail = f"RSI {reading:.1f}, stretched against the move"
        else:
            # Momentum with the trade, but stopping short of exhaustion. The
            # band starts *at* the midline: an RSI of 50 is momentum being
            # absent, and awarding points for it would put a floor under every
            # score in a dead market.
            ratio = _scaled(aligned, 50.0, 65.0) * (1.0 - _scaled(aligned, 75.0, 90.0))
            detail = f"RSI {reading:.1f}, with the move"
        return ScoreComponent(self.name, ratio * self.max_points, self.max_points, detail)


@dataclass(frozen=True, slots=True)
class StructureAlignment:
    """Do the swing highs and lows agree with the trade?

    The slowest-moving evidence available and the hardest to fake: a sequence of
    higher highs and higher lows is a fact about where price has been, not an
    average that can be tuned. Scores zero in a range, which is the honest
    answer — a range has no structural bias to agree with.

    Only confirmed swings count. A swing high is not visible until the bars that
    confirm it exist, and scoring an unconfirmed one is lookahead.
    """

    strength: int = 3
    max_points: float = 20.0
    name: str = "structure"

    def assess(self, context: SetupContext) -> ScoreComponent:
        try:
            structure = market_structure(
                context.view.bars(context.bias),
                strength=self.strength,
                as_of=context.view.as_of,
            )
        except InsufficientDataError:
            return ScoreComponent(
                self.name, 0.0, self.max_points, "not enough bars for swing detection"
            )

        if not structure.is_established:
            return ScoreComponent(
                self.name, 0.0, self.max_points, "too few swings to read structure"
            )
        if structure.bias is None:
            return ScoreComponent(self.name, 0.0, self.max_points, "structure is ranging")
        if structure.bias is not context.direction:
            return ScoreComponent(
                self.name,
                0.0,
                self.max_points,
                f"structure is {structure.trend}, against the trade",
            )
        return ScoreComponent(
            self.name, self.max_points, self.max_points, f"structure is {structure.trend}"
        )


@dataclass(frozen=True, slots=True)
class VolatilityRegime:
    """Is volatility in a range where this system can operate?

    Scores highest in the middle of a band and falls off at both ends, which is
    the shape that matters: a dead market cannot reach a target before the stop
    is hit by noise, and an exploding one gaps through stops. Most volatility
    filters only guard one end, and it is usually the wrong one — the losses
    that matter come from the violent end.
    """

    period: int = 14
    floor: float = 0.002
    ideal_low: float = 0.004
    ideal_high: float = 0.015
    ceiling: float = 0.030
    max_points: float = 10.0
    name: str = "volatility"

    def assess(self, context: SetupContext) -> ScoreComponent:
        try:
            reading = atr_percent(
                context.view.bars(context.entry_timeframe), self.period
            ).last
        except InsufficientDataError:
            return ScoreComponent(self.name, 0.0, self.max_points, "ATR still warming up")

        if reading < self.floor:
            ratio = 0.0
            detail = f"ATR {reading:.3%} of price — too quiet to reach a target"
        elif reading > self.ceiling:
            ratio = 0.0
            detail = f"ATR {reading:.3%} of price — violent enough to gap through stops"
        elif reading < self.ideal_low:
            ratio = _scaled(reading, self.floor, self.ideal_low)
            detail = f"ATR {reading:.3%} of price, below the comfortable band"
        elif reading > self.ideal_high:
            ratio = 1.0 - _scaled(reading, self.ideal_high, self.ceiling)
            detail = f"ATR {reading:.3%} of price, above the comfortable band"
        else:
            ratio = 1.0
            detail = f"ATR {reading:.3%} of price"
        return ScoreComponent(self.name, ratio * self.max_points, self.max_points, detail)


@dataclass(frozen=True, slots=True)
class VolumeConfirmation:
    """Is anyone actually participating?

    Scores zero rather than penalising when the feed reports no volume, which is
    the normal state for spot forex — those feeds publish tick counts or
    nothing. Awarding a default here would hand every FX signal a constant, and
    a constant is not evidence.
    """

    period: int = 20
    strong: float = 1.8
    max_points: float = 10.0
    name: str = "volume"

    def assess(self, context: SetupContext) -> ScoreComponent:
        try:
            reading = relative_volume(
                context.view.bars(context.entry_timeframe), self.period
            ).last_or_none
        except InsufficientDataError:
            reading = None
        if reading is None:
            return ScoreComponent(
                self.name, 0.0, self.max_points, "no volume reported by this feed"
            )
        ratio = _scaled(reading, 1.0, self.strong)
        return ScoreComponent(
            self.name,
            ratio * self.max_points,
            self.max_points,
            f"{reading:.2f}x the recent average",
        )


@dataclass(frozen=True, slots=True)
class RewardQuality:
    """How much is on offer relative to what is being risked?

    Uses the fraction-weighted expectation, not the furthest target. Half out at
    1R and half at 3R is a 2R trade; scoring it as 3R rewards a strategy for
    placing a target it will mostly not reach.
    """

    floor: float = 1.0
    excellent: float = 3.0
    max_points: float = 15.0
    name: str = "reward_risk"

    def assess(self, context: SetupContext) -> ScoreComponent:
        if not context.take_profits:
            return ScoreComponent(
                self.name, 0.0, self.max_points, "no target, so nothing to weigh"
            )
        risk = context.risk_per_unit
        weighted = Decimal(0)
        covered = Decimal(0)
        for target in context.take_profits:
            reward = abs(target.price - context.entry)
            weighted += (reward / risk) * target.fraction
            covered += target.fraction
        if covered <= 0:
            return ScoreComponent(self.name, 0.0, self.max_points, "targets cover no size")
        expectation = float(weighted / covered)
        ratio = _scaled(expectation, self.floor, self.excellent)
        return ScoreComponent(
            self.name,
            ratio * self.max_points,
            self.max_points,
            f"{expectation:.2f}R expected across the targets",
        )

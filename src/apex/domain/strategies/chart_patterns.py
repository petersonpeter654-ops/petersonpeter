"""Classical chart patterns, read from confirmed swings.

Double bottoms, double tops and head-and-shoulders — the shapes every technical
analysis book opens with. They are included here for a specific reason: they are
the most *falsifiable* patterns in the discipline. Each has a geometric
definition, a defined trigger (the neckline), a defined invalidation (the
pattern extreme) and a defined objective (the measured move). There is nothing
to interpret, which means a backtest of them means something.

**Built from swings, not from eyeballing.** A double bottom here is two
confirmed swing lows within a tolerance of each other, separated by a swing high
— the neckline — that price has now closed above. Every one of those swings is
read through ``was_visible_at``, so the pattern cannot be recognised until the
bars that confirm its last leg have closed. This is the difference between a
pattern and a hindsight pattern, and it is most of why chart patterns backtest
so much worse than they appear on a chart with the right edge visible.

**The trigger is the neckline close, not the touch.** A pattern that has not
broken its neckline is a pattern that might still be something else — the second
low of a double bottom is indistinguishable from the middle of a downtrend until
the neckline gives way.

**The objective is the measured move**, the pattern's own height projected from
the break. Like CRT's opposite edge, it is a level the market defined rather
than a multiple of the account's risk, and the setup is rejected when that
objective is too close to the entry to pay for the stop.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.indicators.structure import SwingPoint, find_swings
from apex.domain.indicators.volatility import atr
from apex.domain.market import MarketView
from apex.domain.scoring.evidence import (
    MomentumPosture,
    RewardQuality,
    SetupContext,
    StructureAlignment,
    TrendAlignment,
    VolatilityRegime,
    VolumeConfirmation,
)
from apex.domain.scoring.scorecard import Scorecard
from apex.domain.signal import Signal, TakeProfit
from apex.domain.types import Direction, Timeframe
from apex.errors import InsufficientDataError

__all__ = ["ChartPatterns", "PatternParams"]


@dataclass(frozen=True, slots=True)
class PatternParams:
    """Configuration for :class:`ChartPatterns`.

    Args:
        equality_atr: How close two lows (or two highs) must be to count as the
            same level, in ATRs. Exact equality never happens; a wide tolerance
            calls any two lows a double bottom.
        min_separation: Bars required between the two touches. Two lows three
            bars apart are one event with a wick, not a pattern.
        shoulder_tolerance_atr: How unequal the two shoulders of a
            head-and-shoulders may be. The head must clear both.
        break_window: Bars within which the neckline must have been crossed.
            Not "on this bar": a swing is only confirmed ``swing_strength`` bars
            after it forms, so by the time the pattern is legally visible the
            break has often already happened. Demanding both in the same bar
            asks two events that are offset by construction to coincide.
        min_reward: Reject the pattern when its measured move is closer than
            this multiple of the risk the pattern itself defines.

            **Below 1.0 deliberately.** The classical measured move is the
            pattern's height, and the classical stop sits beyond the pattern's
            extreme — so reward is ``height`` while risk is ``height + buffer``,
            and the ratio is just under one *by construction*. A floor of 1.5
            here does not filter weak patterns; it rejects every pattern that
            has ever formed, which is exactly what it did: zero signals across
            four instruments. The honest consequence is stated rather than
            engineered away — a double bottom taken this way needs better than
            a 52% strike rate to break even, and this backtest measures whether
            it has one.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    entry_window: int = 150
    swing_strength: int = 3
    atr_period: int = 14
    equality_atr: Decimal = Decimal("0.75")
    shoulder_tolerance_atr: Decimal = Decimal("1.0")
    min_separation: int = 5
    break_window: int = 5
    stop_buffer_atr: Decimal = Decimal("0.25")
    min_reward: Decimal = Decimal("0.8")


@dataclass(frozen=True, slots=True)
class _Pattern:
    """A recognised shape, reduced to the four numbers a trade needs."""

    kind: str
    direction: Direction
    neckline: Decimal
    extreme: Decimal
    """Where invalidation sits.

    For a double this is the pattern's far side — there is nowhere nearer that
    means anything. For a head-and-shoulders it is the *right shoulder*, not the
    head: that is where the pattern is conventionally stopped, it is the level
    whose breach says the right shoulder was not a shoulder, and it gives the
    trade a risk materially smaller than the head would."""
    height: Decimal
    """The measured move, which is neckline-to-head even when the stop is not."""


class ChartPatterns:
    """Trades neckline breaks of double tops, double bottoms and head-and-shoulders."""

    def __init__(self, params: PatternParams | None = None) -> None:
        self.params = params or PatternParams()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            MomentumPosture(favour_extremes=False),
            VolatilityRegime(),
            RewardQuality(),
        )

    name = "chart_patterns"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe, self.params.context_timeframe)

    @property
    def warmup_bars(self) -> int:
        return max(self.params.entry_window, self.params.atr_period * 20)

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            bars = view.require(params.entry_timeframe, params.entry_window)
            view.require(params.context_timeframe, params.atr_period)
        except InsufficientDataError:
            return None

        band = atr(bars, params.atr_period).last
        if band <= 0:
            return None

        swings = tuple(
            swing
            for swing in find_swings(bars, strength=params.swing_strength)
            if swing.was_visible_at(view.as_of)
        )
        if len(swings) < 4:
            return None

        pattern = self._double(swings, band, view) or self._head_and_shoulders(
            swings, band, view
        )
        if pattern is None:
            return None

        # The trigger. Recognising the shape is not the trade — the neckline
        # giving way is, and until it does the shape is a hypothesis.
        #
        # Price must be through the neckline now *and* have been on the other
        # side within the break window. The second half is what keeps this from
        # firing on every bar of a trend that left the neckline behind days ago;
        # the first is what keeps it from requiring the break and the pattern's
        # confirmation to land on the same bar, which they rarely do.
        close = bars.last.close
        window = bars.tail(params.break_window + 1)
        if pattern.direction is Direction.LONG:
            broke = close > pattern.neckline and any(
                bar.close <= pattern.neckline for bar in window[:-1]
            )
        else:
            broke = close < pattern.neckline and any(
                bar.close >= pattern.neckline for bar in window[:-1]
            )
        if not broke:
            return None

        buffer = view.instrument.to_price(band * float(params.stop_buffer_atr))
        stop = view.instrument.round_price(
            pattern.extreme - buffer
            if pattern.direction is Direction.LONG
            else pattern.extreme + buffer
        )
        risk = abs(close - stop)
        if risk <= 0:
            return None

        # The measured move: the pattern's height, projected from the break.
        height = pattern.height
        objective = view.instrument.round_price(
            close + height * pattern.direction.sign
        )
        if height / risk < params.min_reward:
            return None

        targets = (
            TakeProfit(price=objective, fraction=Decimal(1), label="measured move"),
        )
        setup = SetupContext(
            view=view,
            direction=pattern.direction,
            entry=close,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            context_timeframe=params.context_timeframe,
            take_profits=targets,
        )
        score = self._scorecard.assess(setup)

        return Signal(
            instrument=view.instrument,
            direction=pattern.direction,
            strategy=self.name,
            timeframe=params.entry_timeframe,
            created_at=view.as_of,
            entry=close,
            stop_loss=stop,
            score=score,
            take_profits=targets,
            rationale=(
                f"{pattern.kind} completed on a neckline break at "
                f"{pattern.neckline}, measured move to {objective}",
                *self._scorecard.explain(setup),
            ),
        )

    # ── Shapes ──────────────────────────────────────────────────────────────

    def _double(
        self, swings: tuple[SwingPoint, ...], band: float, view: MarketView
    ) -> _Pattern | None:
        """Two touches of one level, with a swing between them.

        The neckline is that middle swing. A double bottom's neckline is the high
        between the two lows, and breaking it is what says the level held.
        """
        params = self.params
        tolerance = view.instrument.to_price(band * float(params.equality_atr))

        for kind, is_high in (("double bottom", False), ("double top", True)):
            touches = [s for s in swings if s.is_high is is_high]
            if len(touches) < 2:
                continue
            first, second = touches[-2], touches[-1]
            if second.index - first.index < params.min_separation:
                continue
            if abs(second.price - first.price) > tolerance:
                continue
            between = [
                s
                for s in swings
                if s.is_high is not is_high and first.index < s.index < second.index
            ]
            if not between:
                continue
            neckline = (
                max(s.price for s in between) if not is_high
                else min(s.price for s in between)
            )
            extreme = min(first.price, second.price) if not is_high else max(
                first.price, second.price
            )
            return _Pattern(
                kind=kind,
                direction=Direction.SHORT if is_high else Direction.LONG,
                neckline=neckline,
                extreme=extreme,
                height=abs(neckline - extreme),
            )
        return None

    def _head_and_shoulders(
        self, swings: tuple[SwingPoint, ...], band: float, view: MarketView
    ) -> _Pattern | None:
        """Three peaks, the middle one highest, shoulders roughly level.

        Inverted for the bullish case. The neckline is drawn through the two
        troughs between the peaks; here it is taken as the nearer of the two,
        which is the conservative reading — a sloping neckline broken at its
        shallower point has not been broken at its steeper one.
        """
        params = self.params
        tolerance = view.instrument.to_price(band * float(params.shoulder_tolerance_atr))

        for kind, is_high in (
            ("head and shoulders", True),
            ("inverse head and shoulders", False),
        ):
            peaks = [s for s in swings if s.is_high is is_high]
            if len(peaks) < 3:
                continue
            left, head, right = peaks[-3], peaks[-2], peaks[-1]
            if abs(right.price - left.price) > tolerance:
                continue
            clears = (
                head.price > left.price and head.price > right.price
                if is_high
                else head.price < left.price and head.price < right.price
            )
            if not clears:
                continue
            troughs = [
                s
                for s in swings
                if s.is_high is not is_high and left.index < s.index < right.index
            ]
            if len(troughs) < 2:
                continue
            prices = [s.price for s in troughs]
            neckline = max(prices) if is_high else min(prices)
            shoulder = max(left.price, right.price) if is_high else min(
                left.price, right.price
            )
            return _Pattern(
                kind=kind,
                direction=Direction.SHORT if is_high else Direction.LONG,
                neckline=neckline,
                extreme=shoulder,
                height=abs(neckline - head.price),
            )
        return None

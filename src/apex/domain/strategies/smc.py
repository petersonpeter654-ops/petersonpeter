"""Smart-money concepts: trade the reversal *after* the stop hunt.

SMC as usually written is a vocabulary rather than a strategy — order blocks,
fair value gaps, liquidity, premium and discount — and each term on its own
marks something that happens several times a session. Taken individually they
are not edges; taken as an ordered sequence they describe one specific event,
and this strategy trades only the complete sequence:

1. **Higher-timeframe bias.** Structure on the context timeframe must be a
   trend. Counter-trend reversals are the ones that keep going.
2. **A liquidity sweep.** Price must take out a prior swing low (for a long) and
   *close back above it*. The stops resting under that low are the fuel; a break
   that closes below it is not a sweep, it is a break.
3. **Displacement.** The move away from the sweep must be violent enough to be
   somebody's execution rather than drift: a body exceeding an ATR multiple,
   closing beyond the last opposing swing — a break of structure.
4. **An imbalance to return to.** The displacement leg must leave a fair value
   gap: three bars where the third's low sits above the first's high, a range
   that traded in one direction so fast no opposing orders filled.
5. **Entry on the retrace into that gap, in discount.** Price must come back
   into the gap, and the gap must sit in the lower half of the swept range. Buying
   the top of a leg is the same trade with a worse price and a wider stop.

**Every one of those five is a gate, not a score.** A setup missing any of them
is not a weaker setup, it is a different event. That is deliberate: the scoring
in this system ranks setups that already qualify, and a gate expressed as a
score becomes a thing a strong reading elsewhere can outvote.

**Why the stop goes below the sweep.** The sweep low is the reason for the
trade: price went there, found the liquidity, and rejected. Price returning
below it says that was not the rejection it appeared to be. An ATR stop under
the entry has no such meaning — it is a distance, and the market does not know
about it.

**On lookahead.** Every swing here is read through
:meth:`~apex.domain.indicators.structure.SwingPoint.was_visible_at`, so a swing
is invisible until the bars that confirm it have closed. This is not a
formality: a fractal swing low is only knowable ``strength`` bars after the bar
that made it, and an implementation that reads it at the low itself buys the
exact bottom of every sweep in the backtest and nothing at all in production.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from apex.domain.bar import Bar, BarSeries
from apex.domain.indicators.structure import (
    SwingPoint,
    find_swings,
    market_structure,
)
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

__all__ = ["SmartMoneyReversal", "SmcParams"]


@dataclass(frozen=True, slots=True)
class SmcParams:
    """Configuration for :class:`SmartMoneyReversal`.

    Args:
        sweep_lookback: Bars within which the sweep, the displacement and the
            retrace must all have happened. The sequence is one event; spread
            over fifty bars it is three unrelated ones.
        swing_strength: Fractal strength for entry-timeframe swings. Two finds
            the minor highs and lows that get swept; larger values find the
            structural ones, which are swept far less often.
        context_swing_strength: Fractal strength on the context timeframe, where
            the structural read wants the swings a swing trader would draw.
        min_displacement_atr: Body of the displacement bar, in ATRs. Below this
            the move away from the sweep is drift, and drift does not leave
            imbalance behind it.
        max_discount: How far up the swept range the entry may sit, as a
            fraction. ``0.5`` is the midpoint — the boundary between discount
            and premium in SMC terms.
        stop_buffer_atr: How far beyond the sweep extreme the stop goes. Placed
            exactly at it, the stop is where everyone else's is.
        min_reward: Reject the setup if the first target is closer than this
            multiple of risk. A sweep entry with 0.4R to the opposing liquidity
            is a good read of a bad trade.
    """

    entry_timeframe: Timeframe = Timeframe.H1
    context_timeframe: Timeframe = Timeframe.H4
    entry_window: int = 90
    """Entry-timeframe bars handed to swing detection.

    Not the same as :attr:`sweep_lookback`, which bounds where the *sequence*
    may sit. Swings need history on both sides to exist at all, so a window cut
    to the sequence length finds no levels for the sequence to sweep.
    """
    context_window: int = 120
    """Context-timeframe bars handed to structure classification.

    Sized for the classifier, not for the read. ``market_structure`` needs two
    highs and two lows to call a trend, each requiring ``strength`` bars either
    side — so a window of a dozen bars returns ``RANGE`` for lack of evidence
    rather than for lack of a trend, and every setup dies at the first gate.
    This one cost a backtest of 31,600 cycles and zero signals to find.
    """
    sweep_lookback: int = 12
    swing_strength: int = 2
    context_swing_strength: int = 3
    atr_period: int = 14
    min_displacement_atr: Decimal = Decimal("1.0")
    max_discount: Decimal = Decimal("0.5")
    stop_buffer_atr: Decimal = Decimal("0.15")
    min_reward: Decimal = Decimal("1.5")
    targets: tuple[tuple[Decimal, Decimal], ...] = (
        (Decimal(2), Decimal("0.5")),
        (Decimal(3), Decimal("0.5")),
    )


@dataclass(frozen=True, slots=True)
class _Sequence:
    """One complete sweep → displacement → imbalance, all confirmed."""

    direction: Direction
    sweep_price: Decimal
    """The extreme of the sweep — the low taken out, for a long."""
    displacement_extreme: Decimal
    """Where the displacement leg ended. The far end of the dealing range."""
    gap_near: Decimal
    """The edge of the fair value gap price retraces to first."""
    gap_far: Decimal
    """The far edge. Price entering beyond this has filled the imbalance."""
    liquidity_target: Decimal | None
    """The opposing swing the move is reaching for, when there is one."""


class SmartMoneyReversal:
    """Trades the reversal that follows a liquidity sweep."""

    def __init__(self, params: SmcParams | None = None) -> None:
        self.params = params or SmcParams()
        self._scorecard = Scorecard.of(
            TrendAlignment(),
            StructureAlignment(),
            VolumeConfirmation(),
            # A sweep is an extreme by construction — that is the setup, not a
            # warning — so an oscillator reading at the edge is not evidence
            # against the trade here.
            MomentumPosture(favour_extremes=True),
            VolatilityRegime(),
            RewardQuality(),
        )

    name = "smc_reversal"

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        return (self.params.entry_timeframe, self.params.context_timeframe)

    @property
    def warmup_bars(self) -> int:
        # Enough entry bars for swing detection, and enough context bars —
        # expressed on the entry timeframe, which is what the engine counts —
        # for the structure classifier to have something to classify.
        context_in_entry_bars = self.params.context_window * 4
        return max(
            self.params.entry_window,
            context_in_entry_bars,
            self.params.atr_period * 20,
        )

    @property
    def scorecard(self) -> Scorecard:
        return self._scorecard

    def evaluate(self, view: MarketView) -> Signal | None:
        params = self.params
        try:
            bars = view.require(params.entry_timeframe, params.entry_window)
            context = view.require(params.context_timeframe, params.context_window)
        except InsufficientDataError:
            return None

        bias = market_structure(
            context, strength=params.context_swing_strength, as_of=view.as_of
        ).bias
        if bias is None:
            return None

        sequence = self._find_sequence(bars, bias, view)
        if sequence is None:
            return None

        close = bars.last.close
        if not self._retraced_into_gap(close, sequence):
            return None
        if not self._in_discount(close, sequence):
            return None

        stop = self._stop_price(sequence, bars, view)
        risk = abs(close - stop)
        if risk <= 0:
            return None

        # The first target is the opposing liquidity when there is any, because
        # that is where the move is actually going. Falling back to a multiple
        # of risk keeps the reward test honest when there is no such level
        # rather than inventing one.
        first_target = sequence.liquidity_target
        if first_target is not None:
            reward = abs(first_target - close)
            if reward / risk < params.min_reward:
                return None

        targets = tuple(
            TakeProfit(
                price=view.instrument.round_price(
                    close + risk * multiple * sequence.direction.sign
                ),
                fraction=fraction,
                label=f"{multiple}R",
            )
            for multiple, fraction in params.targets
        )

        setup = SetupContext(
            view=view,
            direction=sequence.direction,
            entry=close,
            stop_loss=stop,
            entry_timeframe=params.entry_timeframe,
            context_timeframe=params.context_timeframe,
            take_profits=targets,
        )
        score = self._scorecard.assess(setup)

        return Signal(
            instrument=view.instrument,
            direction=sequence.direction,
            strategy=self.name,
            timeframe=params.entry_timeframe,
            created_at=view.as_of,
            entry=close,
            stop_loss=stop,
            score=score,
            take_profits=targets,
            rationale=(
                f"swept liquidity at {sequence.sweep_price} and displaced to "
                f"{sequence.displacement_extreme}, leaving a gap of "
                f"{sequence.gap_far} to {sequence.gap_near} that price has "
                "returned into at a discount",
                *self._scorecard.explain(setup),
            ),
        )

    # ── The sequence ────────────────────────────────────────────────────────

    def _find_sequence(
        self, bars: BarSeries, bias: Direction, view: MarketView
    ) -> _Sequence | None:
        """Locate a complete sweep → displacement → imbalance in the window.

        Searched newest-first and returns the most recent complete one: an older
        sequence is a level price has already dealt with, and the freshest
        imbalance is the one still unfilled.
        """
        params = self.params
        band = atr(bars, params.atr_period).last
        if band <= 0:
            return None
        min_body = view.instrument.to_price(band * float(params.min_displacement_atr))

        swings = tuple(
            swing
            for swing in find_swings(bars, strength=params.swing_strength)
            if swing.was_visible_at(view.as_of)
        )
        if not swings:
            return None

        window = min(params.sweep_lookback, len(bars) - 3)
        for offset in range(1, window):
            index = len(bars) - 1 - offset
            sweep_bar = bars[index]
            level = self._swept_level(sweep_bar, swings, bias, index)
            if level is None:
                continue
            displacement = self._displacement_after(
                bars, index, bias, min_body=min_body
            )
            if displacement is None:
                continue
            gap = self._gap_after(bars, index, displacement, bias)
            if gap is None:
                continue

            gap_near, gap_far = gap
            extreme = (
                max(bars[i].high for i in range(index, displacement + 1))
                if bias is Direction.LONG
                else min(bars[i].low for i in range(index, displacement + 1))
            )
            return _Sequence(
                direction=bias,
                sweep_price=sweep_bar.low if bias is Direction.LONG else sweep_bar.high,
                displacement_extreme=extreme,
                gap_near=gap_near,
                gap_far=gap_far,
                liquidity_target=self._opposing_liquidity(swings, bias, level),
            )
        return None

    def _swept_level(
        self,
        bar: Bar,
        swings: tuple[SwingPoint, ...],
        bias: Direction,
        index: int,
    ) -> Decimal | None:
        """The swing this bar took out and closed back inside, if any.

        The close is what separates a sweep from a break. Wicking through a low
        and closing above it says the level was defended; closing below says it
        gave way, and buying that is buying a breakdown.
        """
        wanted_high = bias is Direction.SHORT
        candidates = [
            swing
            for swing in swings
            if swing.is_high is wanted_high and swing.index < index
        ]
        if not candidates:
            return None
        level = candidates[-1].price
        if bias is Direction.LONG:
            return level if bar.low < level <= bar.close else None
        return level if bar.high > level >= bar.close else None

    def _displacement_after(
        self, bars: BarSeries, sweep_index: int, bias: Direction, *, min_body: Decimal
    ) -> int | None:
        """Index of the bar that displaced away from the sweep.

        Within three bars of the sweep. A move that takes ten bars to get going
        is not the reaction to a stop hunt, it is a new trend that happens to
        have started nearby.
        """
        for index in range(sweep_index + 1, min(sweep_index + 4, len(bars))):
            bar = bars[index]
            if bar.body_size < min_body:
                continue
            if bias is Direction.LONG and bar.is_bullish:
                return index
            if bias is Direction.SHORT and bar.is_bearish:
                return index
        return None

    def _gap_after(
        self, bars: BarSeries, sweep_index: int, displacement: int, bias: Direction
    ) -> tuple[Decimal, Decimal] | None:
        """The fair value gap left by the displacement leg.

        Three consecutive bars where the third does not overlap the first: for a
        bullish leg, ``low[i] > high[i - 2]``. The untraded band between them is
        the imbalance, and it is where price returns to find the orders that
        never filled.

        Returns the near edge (what price touches first on the way back) and the
        far edge, or ``None`` when the leg left no gap — which is common, and is
        the strategy declining a move that had no inefficiency in it.
        """
        for index in range(displacement, min(displacement + 3, len(bars))):
            if index - 2 < sweep_index:
                continue
            first, third = bars[index - 2], bars[index]
            if bias is Direction.LONG and third.low > first.high:
                return third.low, first.high
            if bias is Direction.SHORT and third.high < first.low:
                return third.high, first.low
        return None

    def _opposing_liquidity(
        self, swings: tuple[SwingPoint, ...], bias: Direction, swept: Decimal
    ) -> Decimal | None:
        """The nearest untouched swing on the other side — where the move is going.

        Resting stops above the highs are what a long after a sweep of the lows
        is reaching for. Without one there is no natural objective and the trade
        is judged on R alone.
        """
        wanted_high = bias is Direction.LONG
        levels = [
            swing.price
            for swing in swings
            if swing.is_high is wanted_high
            and (swing.price > swept if wanted_high else swing.price < swept)
        ]
        if not levels:
            return None
        return max(levels) if wanted_high else min(levels)

    # ── Entry tests ─────────────────────────────────────────────────────────

    def _retraced_into_gap(self, close: Decimal, sequence: _Sequence) -> bool:
        """Has price come back into the imbalance?

        Into, not through. A close beyond the far edge means the gap is filled
        and the reason to expect a reaction there is spent.
        """
        if sequence.direction is Direction.LONG:
            return sequence.gap_far <= close <= sequence.gap_near
        return sequence.gap_near <= close <= sequence.gap_far

    def _in_discount(self, close: Decimal, sequence: _Sequence) -> bool:
        """Is the entry in the cheap half of the range the displacement created?

        Bounded at both ends. The upper bound is the discount rule; the lower
        bound is that the sweep must still be holding — price back beyond the
        swept extreme means the rejection failed and there is no setup left.

        Without the lower bound a negative position passes the ``<=`` test, and
        the trade that results has its stop, which sits beyond the sweep, on the
        wrong side of its own entry. The domain rejects that signal outright
        rather than trading it, which is how this was found: a backtest that
        crashed on ``stop 1.09445 at or above entry 1.09421`` instead of quietly
        opening a long whose stop was above the price it paid.
        """
        low = min(sequence.sweep_price, sequence.displacement_extreme)
        high = max(sequence.sweep_price, sequence.displacement_extreme)
        span = high - low
        if span <= 0:
            return False
        position = (close - low) / span
        if sequence.direction is Direction.LONG:
            return Decimal(0) < position <= self.params.max_discount
        return 1 - self.params.max_discount <= position < Decimal(1)

    def _stop_price(
        self, sequence: _Sequence, bars: BarSeries, view: MarketView
    ) -> Decimal:
        """Beyond the sweep extreme, by a fraction of an ATR."""
        band = atr(bars, self.params.atr_period).last
        buffer = view.instrument.to_price(band * float(self.params.stop_buffer_atr))
        if sequence.direction is Direction.LONG:
            return view.instrument.round_price(sequence.sweep_price - buffer)
        return view.instrument.round_price(sequence.sweep_price + buffer)

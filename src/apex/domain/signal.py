"""Trade signals and the scoring model behind them.

A :class:`Signal` is a strategy's complete proposal: direction, entry, where the
idea is wrong, where it takes profit, and the evidence for it. It is a
*proposal*, not a decision — it carries no position size, because sizing belongs
to the risk manager and nowhere else. A strategy that could size its own trades
could also bypass the drawdown breaker.

**On scoring.** The specification this system was derived from used additive
scoring: components contributed points to a running total, one component applied
a 1.5x multiplier, and the result was compared against thresholds like "85 is
premium". Two defects followed. The multiplier let the total reach roughly 217,
so an 85-point threshold that reads as "top 15%" actually fired on distinctly
mediocre setups. And several components were double-counted — awarded once as a
pass/fail gate and again as points — which left about 70 of the 100 points
constant by construction, so the score varied over a range of 30 while being
presented as a range of 100.

:class:`Score` here is a ratio instead. Every component declares the points it
awards *and* the points that were available, and the total is the percentage of
available evidence that was met. Overflow past 100 is arithmetically impossible,
a score of 80 always means the same thing, and duplicate component names are
rejected so the same evidence cannot be counted twice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from typing import Final

from apex.domain.instrument import Instrument
from apex.domain.money import to_decimal
from apex.domain.types import Direction, OrderType, SignalQuality, Timeframe
from apex.errors import DomainError
from apex.timeutil import ensure_utc

__all__ = ["Score", "ScoreComponent", "Signal", "TakeProfit", "sort_by_score"]

# Band boundaries on the 0-100 ratio. Bands are for humans reading the
# dashboard; risk sizing keys off the number.
_EXCEPTIONAL_AT: Final = 85.0
_STRONG_AT: Final = 70.0
_MODERATE_AT: Final = 55.0

_ONE: Final = Decimal(1)


@dataclass(frozen=True, slots=True)
class ScoreComponent:
    """One piece of evidence, with the points it earned out of those available.

    Declaring ``max_points`` alongside ``points`` is what makes the total
    bounded and comparable. It also documents each component's weight in the
    same place the component is produced, rather than in a separate table that
    drifts out of sync with it.

    Attributes:
        name: Stable identifier, e.g. ``"trend_alignment"``. Unique within a
            score — the same evidence must not be counted twice.
        points: Points earned. ``0 <= points <= max_points``.
        max_points: Points that were available. Positive. A component that can
            award nothing is not evidence and should be removed.
        detail: Short human explanation for the dashboard, e.g.
            ``"H4 EMA50 > EMA200, price above both"``.
    """

    name: str
    points: float
    max_points: float
    detail: str = ""

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            raise DomainError("score component needs a name")
        object.__setattr__(self, "name", name)

        if self.max_points <= 0:
            raise DomainError(
                f"score component {name!r} has max_points={self.max_points}; a "
                "component that cannot award points is not evidence"
            )
        if not (0.0 <= self.points <= self.max_points):
            raise DomainError(
                f"score component {name!r} awarded {self.points} of "
                f"{self.max_points} available; points must fall within "
                "[0, max_points]"
            )

    @property
    def ratio(self) -> float:
        """Fraction of this component's available points that were earned."""
        return self.points / self.max_points


@dataclass(frozen=True, slots=True)
class Score:
    """A bounded, comparable measure of how well a setup met its criteria.

    The total is ``100 * earned / available``, so it is a percentage of the
    evidence the strategy looked for. Two consequences worth stating:

    A score is only comparable across signals from *the same* strategy. Two
    strategies weighting different things both produce 80s that mean different
    things, so cross-strategy thresholds are meaningless and the risk manager
    never applies one.

    Adding a component that a setup usually satisfies *lowers* every score it
    does not appear in and raises none — the denominator is shared. That is the
    intended behaviour: it prevents the score inflation that comes from stacking
    easy criteria.
    """

    components: tuple[ScoreComponent, ...]

    def __post_init__(self) -> None:
        components = tuple(self.components)
        if not components:
            raise DomainError(
                "a score needs at least one component; an unexplained score is "
                "not reviewable after a loss"
            )
        seen: set[str] = set()
        for component in components:
            if component.name in seen:
                raise DomainError(
                    f"duplicate score component {component.name!r}. Counting one "
                    "piece of evidence twice is how a score stops meaning what "
                    "its scale says it means."
                )
            seen.add(component.name)
        object.__setattr__(self, "components", components)

    @classmethod
    def of(cls, *components: ScoreComponent) -> Score:
        """Convenience constructor: ``Score.of(a, b, c)``."""
        return cls(components)

    @property
    def earned(self) -> float:
        return sum(c.points for c in self.components)

    @property
    def available(self) -> float:
        return sum(c.max_points for c in self.components)

    @property
    def total(self) -> float:
        """The score, from 0 to 100. Bounded by construction."""
        return 100.0 * self.earned / self.available

    @property
    def quality(self) -> SignalQuality:
        """Coarse band, for display only."""
        total = self.total
        if total >= _EXCEPTIONAL_AT:
            return SignalQuality.EXCEPTIONAL
        if total >= _STRONG_AT:
            return SignalQuality.STRONG
        if total >= _MODERATE_AT:
            return SignalQuality.MODERATE
        return SignalQuality.WEAK

    def get(self, name: str) -> ScoreComponent | None:
        for component in self.components:
            if component.name == name:
                return component
        return None

    def missing(self) -> tuple[ScoreComponent, ...]:
        """Components that earned nothing.

        The most useful field in a post-mortem: it says what the setup lacked,
        which a single number never can.
        """
        return tuple(c for c in self.components if c.points == 0)

    def as_dict(self) -> dict[str, float]:
        """Component ratios by name, for persistence and charting."""
        return {c.name: c.ratio for c in self.components}

    def __str__(self) -> str:
        return f"{self.total:.1f}/100 ({self.quality})"


@dataclass(frozen=True, slots=True)
class TakeProfit:
    """One profit target and the share of the position it closes.

    Attributes:
        price: Target price.
        fraction: Portion of the position to close here, in ``(0, 1]``.
        label: Human note, e.g. ``"1R"`` or ``"prior swing high"``.
    """

    price: Decimal
    fraction: Decimal = _ONE
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "price", to_decimal(self.price, field="take_profit.price"))
        fraction = to_decimal(self.fraction, field="take_profit.fraction")
        if not (0 < fraction <= 1):
            raise DomainError(
                f"take-profit fraction must be in (0, 1], got {fraction}"
            )
        object.__setattr__(self, "fraction", fraction)
        if self.price <= 0:
            raise DomainError(f"take-profit price must be positive, got {self.price}")


@dataclass(frozen=True, slots=True)
class Signal:
    """A strategy's proposal to open a position.

    Deliberately carries **no quantity**. Sizing is the risk manager's sole
    responsibility, and a signal that could specify its own size could also
    ignore the exposure cap and the drawdown breaker.

    Attributes:
        instrument: What to trade.
        direction: Long or short.
        strategy: Name of the strategy that produced this. Recorded on the
            resulting trade so per-strategy statistics are possible.
        timeframe: The timeframe the decision was made on.
        created_at: When the signal was produced, from the injected clock.
        entry: Intended entry price. For a market order this is the reference
            price at signal time and the fill will differ; the risk and reward
            figures below are computed from it, so they are estimates until the
            fill is known.
        stop_loss: Where the idea is wrong. Mandatory. A signal without a stop
            has undefined risk, which means it cannot be sized, which means it
            cannot be traded.
        score: The evidence, as a bounded :class:`Score`.
        take_profits: Ordered targets. May be empty for strategies that exit on
            a trailing stop or a signal reversal rather than at a fixed price.
        order_type: How to enter.
        limit_price: Required for limit and stop-limit entries.
        expires_at: When an unfilled signal stops being valid. A breakout setup
            that has not triggered in two bars is no longer the setup that was
            analysed.
        rationale: Human-readable reasons, shown on the dashboard and stored
            with the trade.
    """

    instrument: Instrument
    direction: Direction
    strategy: str
    timeframe: Timeframe
    created_at: datetime
    entry: Decimal
    stop_loss: Decimal
    score: Score
    take_profits: tuple[TakeProfit, ...] = ()
    order_type: OrderType = OrderType.MARKET
    limit_price: Decimal | None = None
    expires_at: datetime | None = None
    rationale: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        strategy = str(self.strategy).strip()
        if not strategy:
            raise DomainError("signal must name the strategy that produced it")
        object.__setattr__(self, "strategy", strategy)
        object.__setattr__(self, "created_at", ensure_utc(self.created_at, field="created_at"))

        entry = to_decimal(self.entry, field="signal.entry")
        stop = to_decimal(self.stop_loss, field="signal.stop_loss")
        if entry <= 0 or stop <= 0:
            raise DomainError(
                f"{self.instrument.symbol} signal prices must be positive "
                f"(entry={entry}, stop={stop})"
            )
        object.__setattr__(self, "entry", entry)
        object.__setattr__(self, "stop_loss", stop)

        # The stop must be on the losing side of the entry. A long whose stop
        # sits above its entry is not a protective stop — it is an immediate
        # exit, and sized against a negative risk distance it produces either a
        # nonsensical quantity or a division by zero.
        if self.direction is Direction.LONG and stop >= entry:
            raise DomainError(
                f"{self.instrument.symbol} long signal has stop {stop} at or above "
                f"entry {entry}; a long's stop must sit below its entry"
            )
        if self.direction is Direction.SHORT and stop <= entry:
            raise DomainError(
                f"{self.instrument.symbol} short signal has stop {stop} at or below "
                f"entry {entry}; a short's stop must sit above its entry"
            )

        self._validate_take_profits()
        self._validate_order_pricing()

        if self.expires_at is not None:
            expiry = ensure_utc(self.expires_at, field="expires_at")
            if expiry <= self.created_at:
                raise DomainError(
                    f"{self.instrument.symbol} signal expires at "
                    f"{expiry.isoformat()}, at or before its creation at "
                    f"{self.created_at.isoformat()}"
                )
            object.__setattr__(self, "expires_at", expiry)

        object.__setattr__(self, "rationale", tuple(self.rationale))

    def _validate_take_profits(self) -> None:
        targets = tuple(self.take_profits)
        if not targets:
            object.__setattr__(self, "take_profits", targets)
            return

        sign = self.direction.sign
        previous: Decimal | None = None
        for index, target in enumerate(targets):
            if sign * (target.price - self.entry) <= 0:
                raise DomainError(
                    f"{self.instrument.symbol} {self.direction} take-profit "
                    f"{target.price} is not beyond entry {self.entry}; it would "
                    "close the position at a loss the moment it filled"
                )
            if previous is not None and sign * (target.price - previous) <= 0:
                raise DomainError(
                    f"{self.instrument.symbol} take-profit {index} at {target.price} "
                    f"is not further from entry than the previous one at {previous}; "
                    "targets must be ordered from nearest to furthest"
                )
            previous = target.price

        total_fraction = sum((t.fraction for t in targets), Decimal(0))
        if total_fraction > 1:
            raise DomainError(
                f"{self.instrument.symbol} take-profit fractions sum to "
                f"{total_fraction}, which would close more than the whole position"
            )
        object.__setattr__(self, "take_profits", targets)

    def _validate_order_pricing(self) -> None:
        needs_limit = self.order_type in {OrderType.LIMIT, OrderType.STOP_LIMIT}
        if needs_limit and self.limit_price is None:
            raise DomainError(
                f"{self.instrument.symbol} {self.order_type} signal has no limit_price"
            )
        if not needs_limit and self.limit_price is not None:
            raise DomainError(
                f"{self.instrument.symbol} {self.order_type} signal carries a "
                "limit_price, which would be silently ignored at submission"
            )
        if self.limit_price is not None:
            limit = to_decimal(self.limit_price, field="signal.limit_price")
            if limit <= 0:
                raise DomainError(f"limit_price must be positive, got {limit}")
            object.__setattr__(self, "limit_price", limit)

    # ── Derived measures ────────────────────────────────────────────────────

    @property
    def risk_per_unit(self) -> Decimal:
        """Price distance from entry to stop. Always positive.

        One unit of "R". Every reward figure below is expressed as a multiple of
        this, which is what makes results comparable across instruments whose
        prices differ by orders of magnitude.
        """
        return abs(self.entry - self.stop_loss)

    @property
    def final_target(self) -> Decimal | None:
        """The furthest take-profit, or ``None`` if there are no fixed targets."""
        return self.take_profits[-1].price if self.take_profits else None

    @property
    def reward_per_unit(self) -> Decimal | None:
        """Price distance from entry to the furthest target."""
        target = self.final_target
        return None if target is None else abs(target - self.entry)

    @property
    def reward_risk(self) -> Decimal | None:
        """Reward-to-risk to the furthest target, in R.

        The headline number, and the optimistic one: it assumes the whole
        position runs to the last target. Use :attr:`expected_reward_risk` when
        the plan scales out, because that is what the position will actually
        earn.
        """
        reward = self.reward_per_unit
        if reward is None or self.risk_per_unit == 0:
            return None
        return reward / self.risk_per_unit

    @property
    def expected_reward_risk(self) -> Decimal | None:
        """Fraction-weighted reward-to-risk across all targets, in R.

        A plan that closes half at 1R and half at 3R yields 2R if both fill —
        not 3R. Reporting the furthest target as *the* R:R overstates every
        scaled exit, and it is the number most likely to be compared against a
        minimum-R:R filter.

        Any fraction left unassigned (a runner with no fixed target) contributes
        nothing here, so this is a lower bound on the plan's value.
        """
        if not self.take_profits or self.risk_per_unit == 0:
            return None
        weighted = sum(
            (t.fraction * abs(t.price - self.entry) for t in self.take_profits),
            Decimal(0),
        )
        return weighted / self.risk_per_unit

    @property
    def risk_pips(self) -> Decimal | None:
        """Stop distance in pips, where the instrument has a pip convention."""
        if self.instrument.pip_size is None:
            return None
        return self.instrument.pips(self.risk_per_unit)

    @property
    def quality(self) -> SignalQuality:
        return self.score.quality

    def is_expired(self, now: datetime) -> bool:
        """Whether this signal has passed its expiry.

        ``now`` comes from the injected clock — never from the wall clock, so
        this behaves identically in a backtest.
        """
        if self.expires_at is None:
            return False
        return ensure_utc(now, field="now") >= self.expires_at

    def with_rationale(self, *reasons: str) -> Signal:
        """A copy with extra rationale lines appended.

        Lets a filter or scorer record *why* it let a signal through without
        being able to alter the trade's prices — the returned signal is a new
        frozen object and every price on it is unchanged.
        """
        return replace(self, rationale=(*self.rationale, *reasons))

    def __str__(self) -> str:
        rr = self.reward_risk
        rr_text = f"{rr:.2f}R" if rr is not None else "open-ended"
        return (
            f"{self.strategy}: {self.direction} {self.instrument.symbol} "
            f"@ {self.entry} stop {self.stop_loss} ({rr_text}, {self.score})"
        )


def sort_by_score(signals: Sequence[Signal]) -> list[Signal]:
    """Order signals best-first.

    Ties break on reward-to-risk, then on symbol so the order is stable. A
    stable order matters more than it sounds: when the exposure cap admits only
    some of the day's signals, an unstable sort makes which ones got through
    depend on dictionary iteration order, and the run stops being reproducible.
    """
    return sorted(
        signals,
        key=lambda s: (-s.score.total, -float(s.reward_risk or 0), s.instrument.symbol),
    )

"""Risk limits and the vocabulary of refusal.

Every limit here is a fraction of equity rather than a currency amount. A
$500-per-trade limit is 5% of a $10,000 account and 0.5% of a $100,000 one, so
an absolute figure silently changes meaning as the account grows or shrinks —
and it shrinks fastest exactly when the limit matters most.

:class:`VetoReason` is a closed enum rather than free text because refusals are
queried, not just read. "Why is the system not trading" is answered by grouping
on this column; with prose it is answered by reading a thousand log lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from apex.domain.money import to_decimal
from apex.errors import DomainError

__all__ = ["RiskLimits", "VetoReason"]


class VetoReason(StrEnum):
    """Why a signal was refused.

    Ordered roughly by how far up the stack the block sits: account-level
    breakers first, then portfolio shape, then the trade itself.
    """

    DAILY_LOSS_LIMIT = "daily_loss_limit"
    """Today's realised losses have reached the day's budget."""
    DRAWDOWN_LIMIT = "drawdown_limit"
    """Equity is too far below its high-water mark."""
    CONSECUTIVE_LOSSES = "consecutive_losses"
    """Enough losers in a row to suggest the edge has stopped working."""
    MARGIN_FLOOR = "margin_floor"
    """Too little free margin left to open anything safely."""

    MAX_POSITIONS = "max_positions"
    DUPLICATE_POSITION = "duplicate_position"
    """Already in this instrument. Adding is averaging, not a new trade."""
    OPPOSING_POSITION = "opposing_position"
    """A position exists in the other direction and hedging is disabled."""
    EXPOSURE_LIMIT = "exposure_limit"
    CURRENCY_CONCENTRATION = "currency_concentration"
    """Too many positions leaning on the same currency. Four "different" FX
    trades that are all short USD are one trade in four costumes."""

    LOW_SCORE = "low_score"
    POOR_REWARD_RISK = "poor_reward_risk"
    SIZE_BELOW_MINIMUM = "size_below_minimum"
    """The risk budget buys less than the contract minimum. Trading the minimum
    anyway would risk more than authorised."""
    NO_STOP_DISTANCE = "no_stop_distance"
    """Entry and stop are the same price, so size would be infinite."""
    NOT_SHORTABLE = "not_shortable"
    MISSING_RATE = "missing_rate"
    """Cannot convert the instrument's risk into account currency. Sizing
    against an assumed rate is how a JPY position ends up 150 times too large."""
    STRATEGY_ALLOCATION = "strategy_allocation"
    """This strategy already holds its share of the book. Not a statement about
    the trade — a place is being kept for the strategies beside it."""
    VENUE_REFUSED = "venue_refused"
    """The venue received the order and refused it. Not a risk decision at all,
    but it ends the same way — no position — and it belongs in the same tally,
    because "why did nothing trade?" is one question however it was answered.
    An instrument the account is not permitted to trade reports here on every
    cycle."""


@dataclass(frozen=True, slots=True)
class RiskLimits:
    """The bounds within which the system is allowed to trade.

    Args:
        target_exposure: Size to hold this multiple of equity as notional,
            instead of sizing from the stop. ``None`` — the default — keeps the
            stop-based model, and nothing changes for any strategy already
            using it.

            This exists because the two are different questions. Stop-based
            sizing answers "how much can I lose if I am wrong", which is the
            right question when the stop is where the idea dies. A strategy
            whose exit is a condition rather than a price has no such distance:
            its stop is a backstop sitting far away, and dividing by that
            distance produces a position small enough that the strategy it was
            meant to express never happens. Measured: a regime filter validated
            at Calmar 1.30 fully invested came out at 0.40 when sized against a
            disaster stop.

            The exposure caps still apply, so this asks for a size rather than
            demanding one.
        risk_per_trade: Fraction of equity risked between entry and stop. One
            percent is the conventional starting point; the previous system's
            problem was not this number but the number of trades it applied to.
        max_daily_loss: Fraction of starting-day equity that stops new entries
            for the rest of the session. Exits keep working — a breaker that
            blocked closing positions would be a bug, not a safeguard.
        max_drawdown: Fraction below the equity high-water mark that halts new
            entries entirely.
        max_open_positions: Across the whole engine.
        max_positions_per_symbol: One by default. A second position in the same
            instrument is averaging into a loser or pyramiding into a winner;
            both are strategies, and neither should happen by accident.
        max_exposure_per_symbol: Notional cap for one instrument as a multiple
            of equity. Distinct from risk: a tight stop lets a small risk buy an
            enormous notional, and it is the notional that gaps.
        max_total_exposure: The same cap across every open position.
        max_positions_per_currency: How many open positions may lean on the same
            currency. The one limit that catches correlation in FX, where five
            pairs can be the same bet.
        min_reward_risk: Minimum reward-to-risk, measured against the *weighted*
            expectation rather than the furthest target.
        min_score: Minimum signal score out of 100.
        min_free_margin_ratio: Fraction of equity that must remain as free
            margin after the new position.
        max_consecutive_losses: Losers in a row before new entries stop.
        leverage: Used to compute margin requirements. Must match the venue's.

    Raises:
        DomainError: if any fraction is outside its sensible range, or any count
            is not positive. A misconfigured limit is silent otherwise: the
            system trades happily at 100% risk per trade until it does not.
    """

    target_exposure: Decimal | None = None
    risk_per_trade: Decimal = Decimal("0.01")
    max_daily_loss: Decimal = Decimal("0.03")
    max_drawdown: Decimal = Decimal("0.15")

    max_open_positions: int = 5
    max_positions_per_symbol: int = 1
    max_exposure_per_symbol: Decimal = Decimal(5)
    max_total_exposure: Decimal = Decimal(15)
    max_positions_per_currency: int = 3
    minimum_lot_risk_cap: Decimal | None = None
    """Take the venue's minimum lot when the sized position rounds below it, but
    only while its stop costs no more than this fraction of equity.

    Off by default, and deliberately so: rounding a size up to the minimum is
    exactly the trade the sizing rules exist to refuse. It earns its place in one
    situation — an account small enough that the smallest legal position is
    larger than its target, but large enough that being stopped out of that
    position is survivable.

    On ETH at $2,483 the minimum lot is $248 of notional and its stop sits 24%
    away, so a stop-out costs $60. At $500 equity that is 12% and normal sizing
    applies anyway; at $200 it is 30%; at $100 it is 60% and no cap should allow
    it. The number is therefore the largest single-trade loss the account can
    take and continue, not a target.

    Growth is the point: as equity rises the proportional size overtakes the
    minimum and this stops applying by itself, with no switch to flip.
    """

    max_positions_per_strategy: int | None = None
    """How many open positions one strategy may hold. ``None`` means no cap.

    Not a risk control — a fairness one. When several strategies share a book,
    slots go to whichever signals first, so a strategy that holds for months
    takes every slot and the ones beside it never trade at all. That is fine
    when the incumbent is known to be the best; it is useless when the whole
    point of running them together is to find out. Capping the incumbent below
    the slot count keeps a place open for a challenger.

    The cost is idle capital: while the challengers have no setup, the reserved
    slots hold nothing.
    """

    min_reward_risk: Decimal = Decimal("1.5")
    min_score: float = 55.0
    min_free_margin_ratio: Decimal = Decimal("0.20")
    max_consecutive_losses: int = 4

    leverage: Decimal = Decimal(30)
    allow_hedging: bool = False

    def __post_init__(self) -> None:
        for name, upper in (
            ("risk_per_trade", Decimal("0.10")),
            ("max_daily_loss", Decimal("0.50")),
            ("max_drawdown", Decimal("0.90")),
            ("min_free_margin_ratio", Decimal("0.95")),
        ):
            value = to_decimal(getattr(self, name), field=name)
            if not (Decimal(0) < value <= upper):
                raise DomainError(
                    f"{name} must be a fraction in (0, {upper}], got {value}. "
                    "These are fractions of equity, not percentages — 0.01 is one percent."
                )
            object.__setattr__(self, name, value)

        for name in ("max_exposure_per_symbol", "max_total_exposure", "leverage"):
            value = to_decimal(getattr(self, name), field=name)
            if value <= 0:
                raise DomainError(f"{name} must be positive, got {value}")
            object.__setattr__(self, name, value)

        if self.max_total_exposure < self.max_exposure_per_symbol:
            raise DomainError(
                f"max_total_exposure ({self.max_total_exposure}) is below "
                f"max_exposure_per_symbol ({self.max_exposure_per_symbol}); the "
                "per-symbol limit could never be reached"
            )

        for name in (
            "max_open_positions",
            "max_positions_per_symbol",
            "max_positions_per_currency",
            "max_consecutive_losses",
        ):
            value_int = getattr(self, name)
            if isinstance(value_int, bool) or not isinstance(value_int, int) or value_int < 1:
                raise DomainError(f"{name} must be an int of at least 1, got {value_int!r}")

        reward = to_decimal(self.min_reward_risk, field="min_reward_risk")
        if reward <= 0:
            raise DomainError(f"min_reward_risk must be positive, got {reward}")
        object.__setattr__(self, "min_reward_risk", reward)

        if not 0.0 <= self.min_score <= 100.0:
            raise DomainError(
                f"min_score must be between 0 and 100, got {self.min_score}. Scores "
                "are a ratio of earned to available points and cannot exceed 100."
            )

    @property
    def risk_percent(self) -> Decimal:
        """The per-trade risk as a percentage, for display only."""
        return self.risk_per_trade * 100

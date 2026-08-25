"""The risk manager: the only thing that decides a size or refuses a trade.

Strategies propose. They do not size, and they cannot overrule a refusal —
:class:`~apex.domain.signal.Signal` has no quantity field, so there is nothing
for a strategy to set. Everything that could grow a position beyond what was
authorised goes through this one class, which means there is exactly one place
to audit when a position turns out to be too big.

Three principles run through it:

**Fail closed.** Anything that cannot be computed with confidence is a refusal,
not a guess. A missing conversion rate, a zero stop distance, an equity figure
in the wrong currency — each produces a veto with a named reason rather than a
number that looks plausible.

**Every refusal is named.** :class:`~apex.domain.risk.limits.VetoReason` is a
closed enum, so "why is the system not trading" is a ``GROUP BY`` rather than a
log-reading exercise. That question comes up far more often than "why did this
trade lose".

**Risk and exposure are different limits.** Risk is what is lost if the stop
fills; exposure is what is at stake if it does not. A very tight stop lets a
1% risk buy a notional several times the account, and it is the notional that
gaps over a weekend. Both are capped, independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_DOWN, Decimal

from apex.domain.instrument import Instrument
from apex.domain.money import Money, round_to_step, to_decimal
from apex.domain.order import Position
from apex.domain.risk.limits import RiskLimits, VetoReason
from apex.domain.signal import Signal
from apex.domain.types import Direction
from apex.errors import DomainError

__all__ = ["RiskDecision", "RiskManager", "RiskState"]


@dataclass(frozen=True, slots=True)
class RiskState:
    """Everything the risk manager needs to know about the account right now.

    Passed in rather than fetched, which is what keeps this class pure: the same
    state produces the same decision in a backtest and in production, and the
    tests need no database.

    Args:
        equity: Balance plus unrealised P&L. The figure risk is measured
            against — not balance, because a drawdown sitting entirely in open
            positions is invisible in balance and is exactly the one a breaker
            exists to catch.
        peak_equity: The high-water mark, carried across restarts. Re-seeding it
            from current equity on startup silently disarms the drawdown
            breaker at the moment a crash has just caused the restart.
        day_start_equity: Equity at the start of the venue's session, for the
            daily loss limit.
        day_realised_pnl: Banked P&L so far today. Negative is a loss.
        consecutive_losses: Losing trades in a row.
        free_margin_ratio: Free margin as a fraction of equity.
        open_positions: Everything currently held, across every instrument.
        open_notional: Total notional of those positions, **already converted to
            the account currency**. Supplied rather than derived because
            positions are denominated in their own quote currencies, and adding
            a JPY notional to a USD one without a rate produces a number that is
            wrong by two orders of magnitude. The portfolio holds the rates; the
            domain does not.
    """

    equity: Money
    peak_equity: Money
    day_start_equity: Money
    day_realised_pnl: Money
    free_margin_ratio: Decimal = Decimal(1)
    consecutive_losses: int = 0
    open_positions: tuple[Position, ...] = field(default_factory=tuple)
    open_notional: Money | None = None

    def __post_init__(self) -> None:
        currency = self.equity.currency
        if self.open_notional is None:
            object.__setattr__(self, "open_notional", Money(Decimal(0), currency))
        for name in ("peak_equity", "day_start_equity", "day_realised_pnl", "open_notional"):
            amount: Money = getattr(self, name)
            if amount.currency != currency:
                raise DomainError(
                    f"risk state is denominated in {currency} but {name} is in "
                    f"{amount.currency}; comparing them would be arithmetic on "
                    "two different units"
                )
        if self.equity.amount <= 0:
            raise DomainError(
                f"equity must be positive to size anything, got {self.equity}"
            )
        if self.consecutive_losses < 0:
            raise DomainError("consecutive_losses must not be negative")

    @property
    def currency(self) -> str:
        return self.equity.currency

    @property
    def drawdown(self) -> Decimal:
        """Fraction below the high-water mark. Zero at a new high."""
        if self.peak_equity.amount <= 0:
            raise DomainError(
                "peak equity must be positive; a zero peak makes every drawdown "
                "infinite and latches the breaker on permanently"
            )
        if self.equity.amount >= self.peak_equity.amount:
            return Decimal(0)
        return (self.peak_equity.amount - self.equity.amount) / self.peak_equity.amount

    @property
    def day_loss_fraction(self) -> Decimal:
        """How much of the day's starting equity has been lost. Zero if up."""
        if self.day_start_equity.amount <= 0 or self.day_realised_pnl.amount >= 0:
            return Decimal(0)
        return -self.day_realised_pnl.amount / self.day_start_equity.amount


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """The answer: a size, or a named refusal.

    Never both, and never neither. An approved decision always carries a
    positive quantity, so a caller cannot accidentally submit a zero-size order
    from a decision it forgot to check.
    """

    approved: bool
    quantity: Decimal | None = None
    risk_amount: Money | None = None
    notional: Money | None = None
    reason: VetoReason | None = None
    detail: str = ""
    adjustments: tuple[str, ...] = field(default_factory=tuple)
    """Notes on why the size differs from the naive risk calculation — an
    exposure cap biting, a contract maximum. Recorded because a position that is
    smaller than expected looks like a bug until you can see why."""

    def __post_init__(self) -> None:
        if self.approved:
            if self.quantity is None or self.quantity <= 0:
                raise DomainError(
                    "an approved decision must carry a positive quantity; "
                    f"got {self.quantity}"
                )
            if self.reason is not None:
                raise DomainError("an approved decision cannot also carry a veto reason")
        elif self.reason is None:
            raise DomainError(
                "a refusal must name its reason so it can be counted and queried"
            )

    @classmethod
    def approve(
        cls,
        quantity: Decimal,
        *,
        risk_amount: Money,
        notional: Money,
        adjustments: tuple[str, ...] = (),
    ) -> RiskDecision:
        return cls(
            approved=True,
            quantity=quantity,
            risk_amount=risk_amount,
            notional=notional,
            adjustments=adjustments,
        )

    @classmethod
    def refuse(cls, reason: VetoReason, detail: str) -> RiskDecision:
        return cls(approved=False, reason=reason, detail=detail)

    def __bool__(self) -> bool:
        return self.approved

    def __str__(self) -> str:
        if self.approved:
            return f"approved {self.quantity} risking {self.risk_amount}"
        return f"refused ({self.reason}): {self.detail}"


class RiskManager:
    """Sizes what is allowed and refuses what is not.

    Args:
        limits: The bounds to enforce.

    The evaluation order in :meth:`evaluate` is deliberate: account-level
    breakers are checked before portfolio shape, and both before anything about
    the trade itself. That way the reported reason is the *most fundamental* one
    — a halted account reports "drawdown limit", not "score too low", even when
    both are true, and an operator reading the dashboard sees the real blocker.
    """

    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()

    def evaluate(
        self,
        signal: Signal,
        state: RiskState,
        *,
        quote_to_account: Decimal | None = None,
    ) -> RiskDecision:
        """Decide whether to take ``signal``, and at what size.

        Args:
            signal: The proposal. Carries no quantity by construction.
            state: Account and portfolio state.
            quote_to_account: Units of account currency per unit of the
                instrument's quote currency. Required whenever they differ.
                ``None`` when they match.

        Returns:
            An approval with a size, or a refusal with a named reason.
        """
        limits = self.limits
        instrument = signal.instrument

        breaker = self._check_breakers(state)
        if breaker is not None:
            return breaker

        portfolio = self._check_portfolio(signal, state)
        if portfolio is not None:
            return portfolio

        quality = self._check_quality(signal)
        if quality is not None:
            return quality

        if signal.direction is Direction.SHORT and not instrument.shortable:
            return RiskDecision.refuse(
                VetoReason.NOT_SHORTABLE,
                f"{instrument.symbol} cannot be sold short on this venue",
            )

        rate = self._rate(instrument, state, quote_to_account)
        if rate is None:
            return RiskDecision.refuse(
                VetoReason.MISSING_RATE,
                f"no rate to convert {instrument.quote_currency} into "
                f"{state.currency}; sizing against an assumed rate is how a "
                "position ends up orders of magnitude too large",
            )

        risk_per_unit = signal.risk_per_unit
        if risk_per_unit <= 0:
            return RiskDecision.refuse(
                VetoReason.NO_STOP_DISTANCE,
                f"{instrument.symbol} entry {signal.entry} and stop {signal.stop_loss} "
                "are the same price, which would make the position size infinite",
            )

        return self._size(signal, state, risk_per_unit=risk_per_unit, rate=rate, limits=limits)

    # ── Breakers ────────────────────────────────────────────────────────────

    def _check_breakers(self, state: RiskState) -> RiskDecision | None:
        """Account-level halts. These stop *new entries* only.

        Nothing here prevents closing a position. A breaker that blocked exits
        would trap the account in exactly the conditions it fired for.
        """
        limits = self.limits

        drawdown = state.drawdown
        if drawdown >= limits.max_drawdown:
            return RiskDecision.refuse(
                VetoReason.DRAWDOWN_LIMIT,
                f"equity is {drawdown:.1%} below its peak of {state.peak_equity}, "
                f"at or past the {limits.max_drawdown:.1%} limit",
            )

        day_loss = state.day_loss_fraction
        if day_loss >= limits.max_daily_loss:
            return RiskDecision.refuse(
                VetoReason.DAILY_LOSS_LIMIT,
                f"down {day_loss:.1%} on the session, at or past the "
                f"{limits.max_daily_loss:.1%} daily limit",
            )

        if state.consecutive_losses >= limits.max_consecutive_losses:
            return RiskDecision.refuse(
                VetoReason.CONSECUTIVE_LOSSES,
                f"{state.consecutive_losses} losing trades in a row, at or past "
                f"the limit of {limits.max_consecutive_losses}",
            )

        if state.free_margin_ratio < limits.min_free_margin_ratio:
            return RiskDecision.refuse(
                VetoReason.MARGIN_FLOOR,
                f"free margin is {state.free_margin_ratio:.1%} of equity, below the "
                f"{limits.min_free_margin_ratio:.1%} floor",
            )
        return None

    # ── Portfolio shape ─────────────────────────────────────────────────────

    def _check_portfolio(self, signal: Signal, state: RiskState) -> RiskDecision | None:
        limits = self.limits
        symbol = signal.instrument.symbol
        positions = state.open_positions

        if len(positions) >= limits.max_open_positions:
            return RiskDecision.refuse(
                VetoReason.MAX_POSITIONS,
                f"{len(positions)} positions open, at the limit of "
                f"{limits.max_open_positions}",
            )

        same_symbol = [p for p in positions if p.instrument.symbol == symbol]
        opposing = [p for p in same_symbol if p.direction is not signal.direction]
        if opposing and not limits.allow_hedging:
            return RiskDecision.refuse(
                VetoReason.OPPOSING_POSITION,
                f"already {opposing[0].direction} {symbol} and hedging is disabled; "
                "close the existing position rather than offsetting it",
            )
        if limits.max_positions_per_strategy is not None and signal.strategy:
            mine = [p for p in positions if p.strategy == signal.strategy]
            if len(mine) >= limits.max_positions_per_strategy:
                return RiskDecision.refuse(
                    VetoReason.STRATEGY_ALLOCATION,
                    f"{signal.strategy} already holds {len(mine)} of the book's "
                    f"positions, its limit of "
                    f"{limits.max_positions_per_strategy}. The remaining slots "
                    "are kept for the strategies it shares the book with.",
                )
        if len(same_symbol) >= limits.max_positions_per_symbol:
            return RiskDecision.refuse(
                VetoReason.DUPLICATE_POSITION,
                f"already holding {len(same_symbol)} position(s) in {symbol}; adding "
                "is averaging or pyramiding, which is a strategy rather than an accident",
            )

        concentration = self._currency_concentration(signal.instrument, positions)
        for currency, held in concentration.items():
            if held >= limits.max_positions_per_currency:
                return RiskDecision.refuse(
                    VetoReason.CURRENCY_CONCENTRATION,
                    f"{held} open positions already lean on {currency}; adding "
                    f"{symbol} would make it {held + 1}, past the limit of "
                    f"{limits.max_positions_per_currency}. Separate pairs sharing a "
                    "currency are one bet in several costumes.",
                )
        return None

    @staticmethod
    def _currency_concentration(
        instrument: Instrument, positions: tuple[Position, ...]
    ) -> dict[str, int]:
        """How many open positions already involve each of this instrument's currencies.

        Counts the currency, not the pair. Long EUR_USD, long GBP_USD and long
        AUD_USD are three instruments and one position: short the dollar. A
        limit on pairs would let all three through; a limit on currencies does
        not.
        """
        counts: dict[str, int] = {}
        for currency in (instrument.base_currency, instrument.quote_currency):
            counts[currency] = sum(
                1
                for position in positions
                if currency
                in (position.instrument.base_currency, position.instrument.quote_currency)
            )
        return counts

    # ── Trade quality ───────────────────────────────────────────────────────

    def _check_quality(self, signal: Signal) -> RiskDecision | None:
        limits = self.limits

        if signal.score.total < limits.min_score:
            return RiskDecision.refuse(
                VetoReason.LOW_SCORE,
                f"score {signal.score.total:.1f} is below the minimum of "
                f"{limits.min_score:.1f}",
            )

        # The weighted expectation, not the furthest target. Scaling out half at
        # 1R and half at 3R is a 2R trade; judging it as 3R lets a mediocre setup
        # through on a number it will never realise.
        reward = signal.expected_reward_risk
        if reward is None:
            reward = signal.reward_risk
        if reward is not None and reward < limits.min_reward_risk:
            return RiskDecision.refuse(
                VetoReason.POOR_REWARD_RISK,
                f"expected reward:risk of {reward:.2f} is below the minimum of "
                f"{limits.min_reward_risk}",
            )
        return None

    # ── Sizing ──────────────────────────────────────────────────────────────

    @staticmethod
    def _rate(
        instrument: Instrument, state: RiskState, supplied: Decimal | None
    ) -> Decimal | None:
        if instrument.quote_currency == state.currency:
            return Decimal(1)
        if supplied is None:
            return None
        rate = to_decimal(supplied, field="quote_to_account")
        return rate if rate > 0 else None

    def _size(
        self,
        signal: Signal,
        state: RiskState,
        *,
        risk_per_unit: Decimal,
        rate: Decimal,
        limits: RiskLimits,
    ) -> RiskDecision:
        instrument = signal.instrument
        adjustments: list[str] = []

        budget = state.equity.amount * limits.risk_per_trade
        risk_per_unit_account = risk_per_unit * rate
        entry_in_account = signal.entry * rate
        if limits.target_exposure is not None and entry_in_account > 0:
            # Hold a share of equity, rather than risk one. The stop is still
            # attached to the order and still bounds the loss; it just is not
            # what decides the size. Same notional definition the exposure caps
            # below use, so the two cannot disagree.
            raw_quantity = (state.equity.amount * limits.target_exposure) / entry_in_account
            adjustments.append(
                f"sized to hold {limits.target_exposure}x equity as notional, "
                "not from the stop distance"
            )
        else:
            raw_quantity = budget / risk_per_unit_account

        capped = self._apply_exposure_caps(
            raw_quantity,
            signal=signal,
            state=state,
            rate=rate,
            limits=limits,
            adjustments=adjustments,
        )

        if instrument.max_quantity is not None and capped > instrument.max_quantity:
            adjustments.append(
                f"clamped to the contract maximum of {instrument.max_quantity}"
            )
            capped = instrument.max_quantity

        # Always down. Rounding a computed size up exceeds the authorised risk,
        # and at the minimum boundary it turns "too small to trade" into a position.
        quantity = round_to_step(
            capped, instrument.quantity_step, rounding=ROUND_DOWN, field="quantity"
        )

        if quantity < instrument.min_quantity and limits.minimum_lot_risk_cap is not None:
            # The account is too small for its target size but may still be able
            # to carry the smallest legal one. Judged by what a stop-out costs,
            # not by the size itself: the minimum lot is a fixed notional, so on
            # a small account it is leverage, and the only honest question is
            # whether losing on it leaves an account still able to trade.
            at_minimum = instrument.min_quantity * risk_per_unit_account
            share = at_minimum / state.equity.amount if state.equity.amount else Decimal(1)
            if share <= limits.minimum_lot_risk_cap:
                quantity = instrument.min_quantity
            else:
                return RiskDecision.refuse(
                    VetoReason.SIZE_BELOW_MINIMUM,
                    f"the minimum {instrument.min_quantity} {instrument.symbol} "
                    f"risks {at_minimum:.2f} {state.currency} to its stop, "
                    f"{share * 100:.0f}% of equity, past the "
                    f"{limits.minimum_lot_risk_cap * 100:.0f}% this account may "
                    "lose on one trade. Fund it or trade a smaller contract.",
                )

        if quantity < instrument.min_quantity:
            wanted = (
                f"holding {limits.target_exposure}x equity"
                if limits.target_exposure is not None
                else f"a {limits.risk_percent}% risk budget of {budget:.2f} {state.currency}"
            )
            return RiskDecision.refuse(
                VetoReason.SIZE_BELOW_MINIMUM,
                f"{wanted} buys {quantity} {instrument.symbol}, "
                f"below the contract minimum of {instrument.min_quantity}. Trading the "
                "minimum anyway would risk more than authorised.",
            )

        actual_risk = Money(quantity * risk_per_unit_account, state.currency)
        notional = Money(quantity * signal.entry * rate, state.currency)

        margin_required = notional.amount / limits.leverage
        remaining = state.equity.amount * state.free_margin_ratio - margin_required
        if remaining < state.equity.amount * limits.min_free_margin_ratio:
            return RiskDecision.refuse(
                VetoReason.MARGIN_FLOOR,
                f"opening {quantity} {instrument.symbol} needs "
                f"{margin_required:.2f} {state.currency} of margin, which would "
                f"leave free margin below the {limits.min_free_margin_ratio:.1%} floor",
            )

        return RiskDecision.approve(
            quantity,
            risk_amount=actual_risk,
            notional=notional,
            adjustments=tuple(adjustments),
        )

    def _apply_exposure_caps(
        self,
        quantity: Decimal,
        *,
        signal: Signal,
        state: RiskState,
        rate: Decimal,
        limits: RiskLimits,
        adjustments: list[str],
    ) -> Decimal:
        """Trim the size so notional stays inside its caps.

        Trimmed rather than refused. A tight stop legitimately buys a large
        notional, and the trade is still worth taking at a smaller size — but it
        is the notional that gaps over a weekend, so it is the notional that is
        capped. The trim is recorded, because a position smaller than the risk
        calculation predicted looks like a bug until you can see why.
        """
        entry_in_account = signal.entry * rate
        if entry_in_account <= 0:
            return quantity

        symbol_cap = state.equity.amount * limits.max_exposure_per_symbol
        allowed = symbol_cap / entry_in_account
        if quantity > allowed:
            adjustments.append(
                f"trimmed to the per-symbol exposure cap of "
                f"{limits.max_exposure_per_symbol}x equity"
            )
            quantity = allowed

        held = state.open_notional.amount if state.open_notional is not None else Decimal(0)
        total_cap = state.equity.amount * limits.max_total_exposure
        headroom = total_cap - held
        if headroom <= 0:
            adjustments.append("no headroom under the total exposure cap")
            return Decimal(0)
        allowed_total = headroom / entry_in_account
        if quantity > allowed_total:
            adjustments.append(
                f"trimmed to the total exposure cap of {limits.max_total_exposure}x equity"
            )
            quantity = allowed_total
        return quantity

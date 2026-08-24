"""Managing open positions.

Once a trade is on, the only decisions left are where the stop goes and when to
give up on it. Those decisions are made here, as a *plan* — a list of intended
actions — rather than by calling the broker directly. Planning and executing are
separated so the rules can be tested against a position and a bar with no broker
in sight, and so a cycle can decide everything before it sends anything.

The rules are deliberately few. Every additional way to move a stop is another
way to move it in the wrong direction, and the failure mode of position
management is not "missed some profit" — it is "turned a losing trade into a
larger one".
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from enum import StrEnum

from apex.domain.indicators.volatility import atr
from apex.domain.market import MarketView
from apex.domain.money import to_decimal
from apex.domain.order import Position
from apex.domain.types import Direction, Timeframe
from apex.errors import DomainError, InsufficientDataError

__all__ = [
    "ActionKind",
    "ManagementPolicy",
    "PositionAction",
    "TradeManager",
]


class ActionKind(StrEnum):
    MOVE_STOP = "move_stop"
    CLOSE = "close"


@dataclass(frozen=True, slots=True)
class PositionAction:
    """One intended change to an open position.

    A value, not a call. The engine decides everything, then executes, which
    means a plan can be logged, tested and — in a dry run — produced without
    touching a venue.
    """

    kind: ActionKind
    position_id: str
    symbol: str
    reason: str
    new_stop: Decimal | None = None

    def __post_init__(self) -> None:
        if self.kind is ActionKind.MOVE_STOP and self.new_stop is None:
            raise DomainError("a move-stop action must carry the new stop price")

    def __str__(self) -> str:
        if self.kind is ActionKind.MOVE_STOP:
            return f"move {self.symbol} stop to {self.new_stop} ({self.reason})"
        return f"close {self.symbol} ({self.reason})"


@dataclass(frozen=True, slots=True)
class ManagementPolicy:
    """How open positions are looked after.

    Args:
        breakeven_at_r: Move the stop to entry once the trade is this many R in
            profit. ``None`` disables it.

            Not free, and worth being honest about: moving to breakeven converts
            some winners into scratches by stopping them out on noise that would
            have resolved. It buys a smaller loss distribution at the cost of a
            lower win rate, and whether that is an improvement depends on the
            strategy, not on principle.
        breakeven_buffer_r: How far past entry to place the breakeven stop, as a
            fraction of R. A stop exactly at entry still loses the spread and
            the commission, so a true scratch needs a little room.
        trail_atr_multiple: Trail the stop this many ATRs behind the extreme.
            ``None`` disables trailing.
        trail_after_r: Do not start trailing until the trade is this many R in
            profit. Trailing from the first bar tightens a stop through the
            noise the trade needs to survive.
        atr_period: Lookback for the trailing ATR.
        max_hold: Give up after this long. ``None`` means no time limit.
        close_before_session_end: Flatten this long before a venue closes.
            ``None`` disables it. Applies only to instruments that can gap;
            forcing a crypto position out at "the close" would exit at an
            arbitrary hour for no reason.
    """

    breakeven_at_r: Decimal | None = Decimal(1)
    breakeven_buffer_r: Decimal = Decimal("0.1")
    trail_atr_multiple: Decimal | None = Decimal(2)
    trail_after_r: Decimal = Decimal(1)
    atr_period: int = 14
    max_hold: timedelta | None = None
    close_before_session_end: timedelta | None = None

    def __post_init__(self) -> None:
        for name in ("breakeven_at_r", "trail_atr_multiple"):
            value = getattr(self, name)
            if value is not None and to_decimal(value, field=name) <= 0:
                raise DomainError(f"{name} must be positive when set, got {value}")
        if self.breakeven_buffer_r < 0:
            raise DomainError("breakeven_buffer_r must not be negative")


class TradeManager:
    """Decides what to do with positions that are already open.

    Args:
        policy: The rules to apply.

    Every stop this produces is checked against the current one and discarded if
    it would widen. That check is the single most valuable line in the class:
    the move-the-stop-and-hope loop is behind most account-destroying trades,
    and it usually arrives as a well-intentioned "give it room" rule rather than
    as a decision anyone made.
    """

    def __init__(self, policy: ManagementPolicy | None = None) -> None:
        self.policy = policy or ManagementPolicy()

    def plan(
        self,
        position: Position,
        view: MarketView,
        *,
        now: datetime,
        seconds_until_close: float | None = None,
        strategy_exit: str | None = None,
    ) -> list[PositionAction]:
        """Work out what should happen to ``position``, given what the market did.

        Args:
            position: The open position.
            view: Point-in-time market data. Cannot contain a bar that has not
                closed, so nothing here can act on the future.
            now: From the injected clock.
            seconds_until_close: From the calendar, or ``None`` on a venue that
                does not close.
            strategy_exit: Why the owning strategy wants out, or ``None``. The
                engine asks the strategy; this class stays ignorant of them.

        Returns:
            Actions in the order they should be applied. At most one close; a
            close makes any stop move moot, so the two are never both returned.
        """
        actions: list[PositionAction] = []

        # First, and without appeal. The strategy that opened the position is
        # the only thing that knows whether its idea still holds, and a stop
        # moved on a position the strategy has already abandoned is work done
        # on a trade that should not be open.
        if strategy_exit is not None:
            return [
                PositionAction(
                    kind=ActionKind.CLOSE,
                    position_id=position.position_id,
                    symbol=position.instrument.symbol,
                    reason=strategy_exit,
                )
            ]

        closing = self._time_based_close(position, now=now, seconds_until_close=seconds_until_close)
        if closing is not None:
            return [closing]

        stop = self._best_stop(position, view)
        if stop is not None:
            actions.append(stop)
        return actions

    # ── Exits ───────────────────────────────────────────────────────────────

    def _time_based_close(
        self,
        position: Position,
        *,
        now: datetime,
        seconds_until_close: float | None,
    ) -> PositionAction | None:
        policy = self.policy

        if policy.max_hold is not None and now - position.opened_at >= policy.max_hold:
            return PositionAction(
                kind=ActionKind.CLOSE,
                position_id=position.position_id,
                symbol=position.instrument.symbol,
                reason=(
                    f"held for {now - position.opened_at}, past the {policy.max_hold} "
                    "limit; the setup has had its chance"
                ),
            )

        if (
            policy.close_before_session_end is not None
            and seconds_until_close is not None
            and position.instrument.asset_class.can_gap
            and seconds_until_close <= policy.close_before_session_end.total_seconds()
        ):
            return PositionAction(
                kind=ActionKind.CLOSE,
                position_id=position.position_id,
                symbol=position.instrument.symbol,
                reason=(
                    f"{seconds_until_close:.0f}s until the close and this instrument "
                    "gaps; holding through it risks more than the stop allows"
                ),
            )
        return None

    # ── Stops ───────────────────────────────────────────────────────────────

    def _best_stop(self, position: Position, view: MarketView) -> PositionAction | None:
        """The tightest defensible stop, or nothing.

        Breakeven and trailing are both computed; the one that protects more is
        used. They are not alternatives — a trailing stop that has not yet
        reached entry should not undo a breakeven move already made.
        """
        candidates: list[tuple[Decimal, str]] = []

        breakeven = self._breakeven_stop(position, view)
        if breakeven is not None:
            candidates.append(breakeven)

        trailing = self._trailing_stop(position, view)
        if trailing is not None:
            candidates.append(trailing)

        if not candidates:
            return None

        # Tightest wins: highest for a long, lowest for a short.
        best, reason = (
            max(candidates, key=lambda item: item[0])
            if position.direction is Direction.LONG
            else min(candidates, key=lambda item: item[0])
        )

        if not self._tightens(position, best):
            return None

        return PositionAction(
            kind=ActionKind.MOVE_STOP,
            position_id=position.position_id,
            symbol=position.instrument.symbol,
            new_stop=best,
            reason=reason,
        )

    def _tightens(self, position: Position, candidate: Decimal) -> bool:
        """Whether ``candidate`` protects more than the current stop.

        The guard against the move-the-stop-and-hope loop. A stop that would
        move away from price is silently discarded rather than raising: the
        rules propose continuously and most proposals are not improvements, so a
        non-improvement is ordinary rather than exceptional.
        """
        current = position.stop_loss
        if current is None:
            return True
        if position.direction is Direction.LONG:
            return candidate > current
        return candidate < current

    def _breakeven_stop(
        self, position: Position, view: MarketView
    ) -> tuple[Decimal, str] | None:
        policy = self.policy
        if policy.breakeven_at_r is None or position.stop_loss is None:
            return None

        risk = abs(position.entry_price - self._initial_stop(position))
        if risk <= 0:
            return None

        price = view.reference_price
        progress = (price - position.entry_price) * position.direction.sign / risk
        if progress < policy.breakeven_at_r:
            return None

        buffer_amount = risk * policy.breakeven_buffer_r
        target = position.entry_price + buffer_amount * position.direction.sign
        rounded = self._round_protective(position, target)
        return rounded, f"{progress:.2f}R in profit; stop moved to breakeven plus costs"

    def _trailing_stop(
        self, position: Position, view: MarketView
    ) -> tuple[Decimal, str] | None:
        policy = self.policy
        if policy.trail_atr_multiple is None:
            return None

        timeframe = view.timeframes[0] if view.timeframes else Timeframe.H1
        try:
            series = view.bars(timeframe)
            volatility = atr(series, policy.atr_period)
            band = volatility.last
        except (InsufficientDataError, KeyError):
            # Not enough history to trail safely. Leaving the stop where it is
            # is the correct response; trailing off a guessed ATR would move a
            # real stop using a made-up number.
            return None

        risk = abs(position.entry_price - self._initial_stop(position))
        price = view.reference_price
        if risk > 0:
            progress = (price - position.entry_price) * position.direction.sign / risk
            if progress < policy.trail_after_r:
                return None

        distance = Decimal(str(band)) * policy.trail_atr_multiple
        if position.direction is Direction.LONG:
            extreme = max(bar.high for bar in series.bars[-policy.atr_period :])
            target = extreme - distance
        else:
            extreme = min(bar.low for bar in series.bars[-policy.atr_period :])
            target = extreme + distance

        rounded = self._round_protective(position, target)
        return rounded, f"trailing {policy.trail_atr_multiple} ATR behind the extreme"

    @staticmethod
    def _initial_stop(position: Position) -> Decimal:
        """Where the stop started, inferred from the risk recorded at entry.

        Falls back to the current stop when the position carries no initial
        risk — which is what a position adopted from the broker during
        reconciliation looks like. R-multiples computed from a trailed stop are
        meaningless, so this is the difference between a breakeven rule that
        fires at 1R and one that fires whenever the stop happens to be close.
        """
        return position.stop_loss if position.stop_loss is not None else position.entry_price

    @staticmethod
    def _round_protective(position: Position, price: Decimal) -> Decimal:
        """Snap a stop to the tick grid, away from the position.

        A long's stop rounds down, a short's rounds up. Rounding toward price
        would tighten the stop by up to a tick beyond what was intended, and the
        market can reach it a tick earlier than the rule meant.
        """
        rounding = ROUND_DOWN if position.direction is Direction.LONG else ROUND_UP
        return position.instrument.round_price(price, rounding=rounding)

"""How an order becomes a fill.

**The central problem: a bar has four prices and no path.** Open, high, low and
close say what happened during an interval but not in what order. When both a
stop and a target sit inside one bar's range, the bar cannot tell you which was
reached first — and the two answers differ by the whole trade.

Every ambiguity here is resolved against the position. That is not pessimism for
its own sake; it is the only assumption that cannot flatter a result. A backtest
that resolves ties favourably reports a strategy that does not exist, and the
error is largest exactly where a strategy trades most: volatile bars where both
levels are in range.

The rules, in order of application:

1. **A gap fills at the open, not at the level.** If a bar opens beyond a stop,
   the stop did not fill at its price — there was no trade there. It filled at
   the open, and the difference is the gap.
2. **Market orders fill on the next bar's open.** An order decided on a bar's
   close cannot also execute at that close; the decision consumed it.
3. **When both a stop and a target are in range, the stop fills.** Always.
4. **Slippage is adverse.** Never in the position's favour.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_UP, Decimal

from apex.adapters.brokers.simulated.costs import Spread
from apex.domain.bar import Bar
from apex.domain.instrument import Instrument
from apex.domain.money import to_decimal
from apex.domain.types import Direction, ExitReason, OrderSide
from apex.errors import DomainError

__all__ = ["ExitFill", "FillModel", "SlippageModel"]


@dataclass(frozen=True, slots=True)
class SlippageModel:
    """How far a fill lands from its intended price, adversely.

    Args:
        pips: A fixed adverse move, for instruments with a pip convention.
        basis_points: The same as a fraction of price, for those without.
        volatility_multiple: Additional slippage as a multiple of the bar's own
            range. Scales the cost with conditions — a market order into a bar
            that moved 200 pips does not fill like one into a bar that moved 5.

    Defaults are zero for the fixed components and a small fraction of range,
    so slippage is present but not punitive. Set it higher for anything trading
    around news or in size.
    """

    pips: Decimal = Decimal(0)
    basis_points: Decimal = Decimal(0)
    volatility_multiple: Decimal = Decimal("0.05")

    def amount(self, instrument: Instrument, bar: Bar, price: Decimal) -> Decimal:
        """Adverse price movement in price units. Always non-negative."""
        total = Decimal(0)
        if self.pips and instrument.pip_size is not None:
            total += self.pips * instrument.pip_size
        if self.basis_points:
            total += price * self.basis_points / Decimal(10_000)
        if self.volatility_multiple:
            total += (bar.high - bar.low) * self.volatility_multiple
        return total


@dataclass(frozen=True, slots=True)
class ExitFill:
    """A position's bracket being hit inside a bar."""

    price: Decimal
    reason: ExitReason


class FillModel:
    """Turns orders and price bars into fills.

    Args:
        spread: Bid-to-ask width. Bar prices are treated as mid.
        slippage: Additional adverse movement on market orders.

    Every method rounds the resulting price to the instrument's tick grid, away
    from the position. Rounding a fill in the trade's favour manufactures a
    fraction of a tick of profit on every trade, which compounds into a real
    number over a few thousand of them.
    """

    def __init__(self, *, spread: Spread, slippage: SlippageModel | None = None) -> None:
        self.spread = spread
        self.slippage = slippage or SlippageModel()

    # ── Entries ─────────────────────────────────────────────────────────────

    def market_fill(
        self, instrument: Instrument, bar: Bar, side: OrderSide, *, at_open: bool = True
    ) -> Decimal:
        """Where a market order fills on ``bar``.

        Args:
            at_open: Fill at the bar's open. This is the honest default: an
                order submitted after a bar closed reaches the market at the
                next bar's first print, and that print is its open. Filling at a
                close the strategy has already read is lookahead worth roughly
                one bar of edge per trade.

        Returns:
            The fill price, mid plus half the spread and slippage against the
            side, snapped to the tick grid away from the trade.
        """
        reference = bar.open if at_open else bar.close
        adverse = self.spread.half(instrument, reference) + self.slippage.amount(
            instrument, bar, reference
        )
        return self._snap(instrument, reference, adverse, side)

    def limit_fill(
        self, instrument: Instrument, bar: Bar, side: OrderSide, limit_price: Decimal
    ) -> Decimal | None:
        """Where a resting limit order fills on ``bar``, if it fills at all.

        A limit only fills if the market traded through it, and it fills at the
        limit price — never better, except on a gap, where the open is better
        and is what actually printed.

        The spread matters here in a way it does not for a market order: a buy
        limit is filled from the ask, so the *bid* must reach limit minus the
        half spread for the ask to touch the limit. Ignoring that fills limit
        orders that never traded, which is the single most common way a
        mean-reversion backtest becomes fictional.
        """
        limit = to_decimal(limit_price, field="limit_price")
        half = self.spread.half(instrument, limit)

        if side is OrderSide.BUY:
            # The ask reaches the limit when the mid reaches limit - half spread.
            trigger = limit - half
            if bar.open <= trigger:
                return instrument.round_price(bar.open + half, rounding=ROUND_UP)
            if bar.low <= trigger:
                return limit
            return None

        trigger = limit + half
        if bar.open >= trigger:
            return instrument.round_price(bar.open - half, rounding=ROUND_DOWN)
        if bar.high >= trigger:
            return limit
        return None

    def stop_entry_fill(
        self, instrument: Instrument, bar: Bar, side: OrderSide, stop_price: Decimal
    ) -> Decimal | None:
        """Where a stop-entry order fills — a breakout order, triggered by price
        reaching a level and then executing at market.

        Unlike a limit, a stop guarantees execution and not price. It fills at
        the trigger plus spread and slippage, or worse on a gap.
        """
        trigger = to_decimal(stop_price, field="stop_price")
        if side is OrderSide.BUY:
            if bar.open >= trigger:
                return self.market_fill(instrument, bar, side, at_open=True)
            if bar.high < trigger:
                return None
        else:
            if bar.open <= trigger:
                return self.market_fill(instrument, bar, side, at_open=True)
            if bar.low > trigger:
                return None
        adverse = self.spread.half(instrument, trigger) + self.slippage.amount(
            instrument, bar, trigger
        )
        return self._snap(instrument, trigger, adverse, side)

    # ── Exits ───────────────────────────────────────────────────────────────

    def resolve_exit(
        self,
        instrument: Instrument,
        bar: Bar,
        direction: Direction,
        *,
        stop_loss: Decimal | None,
        take_profit: Decimal | None,
    ) -> ExitFill | None:
        """Whether ``bar`` closed the position, and where.

        The order of checks *is* the model:

        1. A gap through the stop fills at the open. The stop price never traded.
        2. A gap through the target likewise fills at the open — in the
           position's favour, which is the one favourable case that is real,
           because the open genuinely printed there.
        3. Otherwise, if the stop is in range, it fills. Even when the target is
           also in range.
        4. Otherwise the target fills.

        Step 3 is the one that matters. On a bar spanning both levels the true
        answer depends on the path within the bar, which is not recoverable;
        choosing the stop is the assumption that cannot inflate a result.
        """
        stop = None if stop_loss is None else to_decimal(stop_loss, field="stop_loss")
        target = None if take_profit is None else to_decimal(take_profit, field="take_profit")
        if stop is None and target is None:
            return None

        if direction is Direction.LONG:
            if stop is not None and bar.open <= stop:
                return ExitFill(self._exit_price(instrument, bar.open, direction),
                                ExitReason.GAP_THROUGH_STOP)
            if target is not None and bar.open >= target:
                return ExitFill(self._exit_price(instrument, bar.open, direction),
                                ExitReason.TAKE_PROFIT)
            if stop is not None and bar.low <= stop:
                return ExitFill(self._exit_price(instrument, stop, direction),
                                ExitReason.STOP_LOSS)
            if target is not None and bar.high >= target:
                return ExitFill(self._exit_price(instrument, target, direction),
                                ExitReason.TAKE_PROFIT)
            return None

        if stop is not None and bar.open >= stop:
            return ExitFill(self._exit_price(instrument, bar.open, direction),
                            ExitReason.GAP_THROUGH_STOP)
        if target is not None and bar.open <= target:
            return ExitFill(self._exit_price(instrument, bar.open, direction),
                            ExitReason.TAKE_PROFIT)
        if stop is not None and bar.high >= stop:
            return ExitFill(self._exit_price(instrument, stop, direction),
                            ExitReason.STOP_LOSS)
        if target is not None and bar.low <= target:
            return ExitFill(self._exit_price(instrument, target, direction),
                            ExitReason.TAKE_PROFIT)
        return None

    def _exit_price(
        self, instrument: Instrument, level: Decimal, direction: Direction
    ) -> Decimal:
        """Apply the closing half-spread.

        Closing a long sells into the bid; closing a short buys from the ask.
        Both cost half a spread, which is why a round trip pays a full one.
        """
        half = self.spread.half(instrument, level)
        side = direction.exit_side
        return self._snap(instrument, level, half, side)

    @staticmethod
    def _snap(
        instrument: Instrument, reference: Decimal, adverse: Decimal, side: OrderSide
    ) -> Decimal:
        """Move ``reference`` against ``side`` by ``adverse`` and snap to the grid.

        Rounding direction follows the adversity: a buy rounds up, a sell rounds
        down. Rounding toward the trade would hand back a fraction of a tick on
        every fill.
        """
        if adverse < 0:
            raise DomainError(f"adverse adjustment must not be negative, got {adverse}")
        if side is OrderSide.BUY:
            return instrument.round_price(reference + adverse, rounding=ROUND_UP)
        price = instrument.round_price(reference - adverse, rounding=ROUND_DOWN)
        if price <= 0:
            raise DomainError(
                f"{instrument.symbol} fill price fell to {price} after costs; the "
                "spread or slippage model is misconfigured for this instrument"
            )
        return price

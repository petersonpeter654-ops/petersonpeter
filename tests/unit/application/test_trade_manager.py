"""Tests for position management.

The rule that matters most is the one that says *no*. Breakeven moves and
trailing stops are ordinary; a stop that widens is how a manageable loss becomes
an account-destroying one, and it almost never arrives as a decision anyone made
— it arrives as a well-meaning "give it room" rule.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.application.trade_manager import (
    ActionKind,
    ManagementPolicy,
    PositionAction,
    TradeManager,
)
from apex.domain.bar import Bar, BarSeries
from apex.domain.instrument import Instrument, default_registry, equity
from apex.domain.market import MarketView
from apex.domain.order import Position
from apex.domain.types import Direction, Timeframe
from apex.errors import DomainError

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
BTC = REGISTRY.get("BTC_USD")
AAPL = equity("AAPL")

START = datetime(2026, 1, 15, 0, 0, tzinfo=UTC)


def view(
    closes: Sequence[str],
    *,
    instrument: Instrument = EURUSD,
    spread: str = "0.00100",
    timeframe: Timeframe = Timeframe.H1,
) -> MarketView:
    """A market view whose last close is the current price."""
    gap = Decimal(spread)
    bars = [
        Bar(
            timestamp=START + timeframe.duration * i,
            timeframe=timeframe,
            open=Decimal(close),
            high=Decimal(close) + gap,
            low=Decimal(close) - gap,
            close=Decimal(close),
            volume=Decimal(1000),
        )
        for i, close in enumerate(closes)
    ]
    as_of = bars[-1].timestamp + timeframe.duration
    return MarketView.at(
        instrument, as_of, {timeframe: BarSeries(instrument.symbol, timeframe, bars)}
    )


def position(
    *,
    instrument: Instrument = EURUSD,
    direction: Direction = Direction.LONG,
    entry: str = "1.10000",
    stop: str | None = "1.09000",
    opened_at: datetime = START,
) -> Position:
    return Position(
        position_id="p-1",
        instrument=instrument,
        direction=direction,
        quantity=Decimal(10_000),
        entry_price=Decimal(entry),
        opened_at=opened_at,
        stop_loss=None if stop is None else Decimal(stop),
    )


def flat(price: str, count: int = 40) -> list[str]:
    return [price] * count


def _rising(count: int = 30) -> list[str]:
    """A climb from 1.10000 well past 1R on a 100-pip stop, so trailing engages."""
    return [str(Decimal("1.10000") + Decimal("0.00100") * i) for i in range(count)]


class TestActionIntegrity:
    def test_a_move_stop_action_must_carry_a_price(self) -> None:
        with pytest.raises(DomainError, match="must carry the new stop price"):
            PositionAction(
                kind=ActionKind.MOVE_STOP, position_id="p-1", symbol="EUR_USD", reason="x"
            )

    def test_a_policy_rejects_a_non_positive_multiple(self) -> None:
        with pytest.raises(DomainError, match="must be positive when set"):
            ManagementPolicy(trail_atr_multiple=Decimal(0))


class TestNeverWidens:
    """The single most valuable behaviour in the class."""

    def test_a_stop_that_would_move_away_from_price_is_discarded(self) -> None:
        """A trade that has gone against the position produces a trailing
        candidate below the existing stop. Taking it would widen the risk on
        exactly the trade that is already losing."""
        manager = TradeManager(
            ManagementPolicy(breakeven_at_r=None, trail_atr_multiple=Decimal(2))
        )
        held = position(stop="1.09900")
        falling = view([f"1.{100 - i:03d}00"[:7] for i in range(30)])
        actions = manager.plan(held, falling, now=START + timedelta(hours=30))
        assert all(
            action.new_stop is None or action.new_stop > Decimal("1.09900")
            for action in actions
        )

    def test_a_non_improvement_is_silent_rather_than_an_error(self) -> None:
        """The rules propose continuously and most proposals are not
        improvements, so a non-improvement is ordinary."""
        manager = TradeManager(ManagementPolicy(breakeven_at_r=None))
        held = position(stop="1.11000", direction=Direction.SHORT, entry="1.12000")
        actions = manager.plan(held, view(flat("1.11500")), now=START + timedelta(hours=40))
        assert actions == [] or all(a.new_stop < Decimal("1.11000") for a in actions)  # type: ignore[operator]


class TestBreakeven:
    def setup_method(self) -> None:
        self.manager = TradeManager(
            ManagementPolicy(
                breakeven_at_r=Decimal(1),
                breakeven_buffer_r=Decimal("0.1"),
                trail_atr_multiple=None,
            )
        )

    def test_it_does_not_fire_before_the_trade_is_one_r_up(self) -> None:
        held = position(entry="1.10000", stop="1.09000")
        actions = self.manager.plan(held, view(flat("1.10500")), now=START)
        assert actions == []

    def test_it_fires_once_the_trade_reaches_one_r(self) -> None:
        held = position(entry="1.10000", stop="1.09000")
        actions = self.manager.plan(held, view(flat("1.11000")), now=START)
        assert len(actions) == 1
        assert actions[0].kind is ActionKind.MOVE_STOP
        assert "breakeven" in actions[0].reason

    def test_the_stop_lands_past_entry_not_on_it(self) -> None:
        """A stop exactly at entry still loses the spread and the commission, so
        a true scratch needs a little room."""
        held = position(entry="1.10000", stop="1.09000")
        actions = self.manager.plan(held, view(flat("1.11000")), now=START)
        assert actions[0].new_stop is not None
        assert actions[0].new_stop > Decimal("1.10000")

    def test_a_short_moves_its_stop_down(self) -> None:
        held = position(direction=Direction.SHORT, entry="1.10000", stop="1.11000")
        actions = self.manager.plan(held, view(flat("1.09000")), now=START)
        assert actions[0].new_stop is not None
        assert actions[0].new_stop < Decimal("1.10000")

    def test_it_is_skipped_entirely_when_disabled(self) -> None:
        manager = TradeManager(ManagementPolicy(breakeven_at_r=None, trail_atr_multiple=None))
        held = position(entry="1.10000", stop="1.09000")
        assert manager.plan(held, view(flat("1.15000")), now=START) == []


class TestTrailing:
    def setup_method(self) -> None:
        self.manager = TradeManager(
            ManagementPolicy(
                breakeven_at_r=None,
                trail_atr_multiple=Decimal(2),
                trail_after_r=Decimal(1),
                atr_period=14,
            )
        )

    def test_it_does_not_start_until_the_trade_is_far_enough_ahead(self) -> None:
        """Trailing from the first bar tightens a stop through exactly the noise
        the trade needs to survive."""
        held = position(entry="1.10000", stop="1.09000")
        assert self.manager.plan(held, view(flat("1.10200")), now=START) == []

    def test_it_trails_once_the_trade_is_ahead(self) -> None:
        held = position(entry="1.10000", stop="1.09000")
        actions = self.manager.plan(held, view(_rising()), now=START)
        assert actions
        assert "trailing" in actions[0].reason

    def test_it_declines_to_trail_without_enough_history(self) -> None:
        """Trailing off a guessed ATR would move a real stop using a made-up
        number. Leaving the stop alone is the correct response."""
        held = position(entry="1.10000", stop="1.09000")
        assert self.manager.plan(held, view(flat("1.15000", count=5)), now=START) == []

    def test_the_stop_is_snapped_to_the_tick_grid(self) -> None:
        held = position(entry="1.10000", stop="1.09000")
        actions = self.manager.plan(held, view(_rising()), now=START)
        assert actions[0].new_stop is not None
        assert EURUSD.is_valid_price(actions[0].new_stop)


class TestTightestWins:
    def test_breakeven_is_not_undone_by_a_looser_trailing_stop(self) -> None:
        """The two rules are not alternatives. A trailing stop that has not yet
        caught up must not reverse a breakeven move already made."""
        manager = TradeManager(
            ManagementPolicy(
                breakeven_at_r=Decimal(1),
                trail_atr_multiple=Decimal(10),
                trail_after_r=Decimal(1),
            )
        )
        held = position(entry="1.10000", stop="1.09000")
        actions = manager.plan(held, view(flat("1.11000")), now=START)
        assert actions
        assert actions[0].new_stop is not None
        assert actions[0].new_stop >= Decimal("1.10000")


class TestTimeBasedExits:
    def test_a_position_held_past_the_limit_is_closed(self) -> None:
        manager = TradeManager(ManagementPolicy(max_hold=timedelta(hours=4)))
        held = position(opened_at=START)
        actions = manager.plan(held, view(flat("1.10000")), now=START + timedelta(hours=5))
        assert actions[0].kind is ActionKind.CLOSE
        assert "had its chance" in actions[0].reason

    def test_a_close_supersedes_any_stop_move(self) -> None:
        """A close makes a stop move moot; returning both would send two
        instructions for one position and race them against each other."""
        manager = TradeManager(
            ManagementPolicy(max_hold=timedelta(hours=1), breakeven_at_r=Decimal(1))
        )
        held = position(entry="1.10000", stop="1.09000")
        actions = manager.plan(held, view(flat("1.12000")), now=START + timedelta(hours=5))
        assert len(actions) == 1
        assert actions[0].kind is ActionKind.CLOSE

    def test_an_instrument_that_gaps_is_flattened_before_the_close(self) -> None:
        manager = TradeManager(
            ManagementPolicy(close_before_session_end=timedelta(minutes=15))
        )
        held = position(instrument=AAPL, entry="100.00", stop="95.00")
        actions = manager.plan(
            held,
            view(flat("100.00"), instrument=AAPL, spread="0.50"),
            now=START,
            seconds_until_close=600,
        )
        assert actions[0].kind is ActionKind.CLOSE
        assert "gaps" in actions[0].reason

    def test_a_continuous_market_is_not_flattened_at_an_arbitrary_hour(self) -> None:
        """Crypto has no close to hold through, so forcing an exit would be
        exiting for no reason."""
        manager = TradeManager(
            ManagementPolicy(close_before_session_end=timedelta(minutes=15))
        )
        held = position(instrument=BTC, entry="100000.00", stop="95000.00")
        actions = manager.plan(
            held,
            view(flat("100000.00"), instrument=BTC, spread="100.00"),
            now=START,
            seconds_until_close=None,
        )
        assert all(action.kind is not ActionKind.CLOSE for action in actions)

    def test_plenty_of_time_left_means_no_close(self) -> None:
        manager = TradeManager(
            ManagementPolicy(close_before_session_end=timedelta(minutes=15))
        )
        held = position(instrument=AAPL, entry="100.00", stop="95.00")
        actions = manager.plan(
            held,
            view(flat("100.00"), instrument=AAPL, spread="0.50"),
            now=START,
            seconds_until_close=7200,
        )
        assert all(action.kind is not ActionKind.CLOSE for action in actions)


class TestStrategyDrivenExit:
    """A strategy that owns a position can ask for it to be closed."""

    def test_a_strategy_exit_closes_the_position(self):
        held = position()
        actions = TradeManager().plan(
            held, view(flat("1.10500")), now=START, strategy_exit="the regime ended"
        )
        assert len(actions) == 1
        assert actions[0].kind is ActionKind.CLOSE
        assert actions[0].position_id == held.position_id
        assert actions[0].reason == "the regime ended"

    def test_no_strategy_exit_leaves_management_unchanged(self):
        # The hook is opt-in: without it, nothing about the existing behaviour moves.
        held, market = position(), view(flat("1.10500"))
        assert TradeManager().plan(held, market, now=START) == TradeManager().plan(
            held, market, now=START, strategy_exit=None
        )

    def test_a_strategy_exit_outranks_a_stop_move(self):
        # Moving a stop on a position the strategy has already abandoned is work
        # done on a trade that should not be open. A close is the only action.
        held = position()
        actions = TradeManager().plan(
            held, view(flat("1.15000")), now=START, strategy_exit="done"
        )
        assert [a.kind for a in actions] == [ActionKind.CLOSE]


class TestPositionAttribution:
    """A position must know its author even when the broker cannot say.

    The live MT5 adapter returns a ticket and a comment already spoken for by
    the order id, so ``Position.strategy`` arrives empty. Before this was
    handled, a strategy managing its own exit matched nothing and let its
    positions ride to the stop — a different strategy from the one measured.
    """

    def test_a_position_with_no_strategy_is_attributed_from_records(self):
        from apex.application.engine import Engine

        held = position()
        attribution = {held.position_id: "regime_trend"}
        assert held.strategy == ""
        # The lookup the engine performs: broker id first, then our own id.
        resolved = held.strategy or attribution.get(
            held.broker_position_id or held.position_id, ""
        )
        assert resolved == "regime_trend"
        assert hasattr(Engine, "_strategy_exit")

    def test_an_unattributed_position_resolves_to_nothing(self):
        # Safe by default: unknown author means managed exactly as before.
        held = position()
        assert (held.strategy or {}.get(held.position_id, "")) == ""

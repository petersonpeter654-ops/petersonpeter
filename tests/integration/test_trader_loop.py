"""Tests for the trader loop.

The loop is where every component finally meets, so these are about the seams:
does a command an operator queued actually get executed, does a cycle failure
take the engine down, does the equity peak survive a restart, and does anything
get written where the dashboard can read it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from apex.adapters.brokers.simulated import SimulatedBroker
from apex.adapters.calendars import CryptoCalendar
from apex.adapters.rates import FixedRates
from apex.application.engine import CycleResult, Engine, EngineConfig
from apex.application.portfolio import SessionState
from apex.application.reconciler import ReconciliationReport
from apex.application.runner import EngineRunner, RunnerOptions, TraderSupervisor
from apex.domain.bar import BarSeries, Quote
from apex.domain.instrument import Instrument, default_registry
from apex.domain.market import MarketView
from apex.domain.money import Money
from apex.domain.order import Fill, Position
from apex.domain.risk import RiskManager
from apex.domain.signal import Signal
from apex.domain.types import Direction, ExitReason, OrderSide, Timeframe
from apex.errors import BrokerConnectionError, DataUnavailableError, ReconciliationError
from apex.infra.clock import SimulatedClock
from apex.ports.market_data import MarketDataPort
from apex.storage.database import Database
from apex.storage.enums import CommandKind, CommandStatus, EngineStatus
from apex.storage.mappers import position_to_row
from apex.storage.models import (
    CommandRow,
    EngineStateRow,
    NotificationRow,
    PositionRow,
    TradeRow,
)
from apex.storage.repositories import (
    AccountRepository,
    CommandRepository,
    EngineStateRepository,
    NotificationRepository,
    PositionRepository,
    TradeRepository,
)

REGISTRY = default_registry()
BTC = REGISTRY.get("BTC_USD")
NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


class Quiet:
    """A strategy that proposes nothing. The loop is the subject, not the setup."""

    name = "quiet"
    timeframes = (Timeframe.H1,)
    warmup_bars = 1

    def evaluate(self, view: MarketView) -> Signal | None:
        del view
        return None


class DeadFeed:
    """A feed with no data. Instruments are skipped; the cycle still completes."""

    name = "dead"

    async def recent(
        self, instrument: Instrument, timeframe: Timeframe, count: int
    ) -> BarSeries:
        del count
        return BarSeries(instrument.symbol, timeframe, [])

    async def history(self, *args: object, **kwargs: object) -> BarSeries:
        del args, kwargs
        return BarSeries("BTC_USD", Timeframe.H1, [])

    async def quote(self, instrument: Instrument) -> Quote:
        raise DataUnavailableError(f"no quote for {instrument.symbol}")

    async def latest_bar_time(self, *args: object) -> datetime | None:
        del args
        return None


def build(
    database: Database, clock: SimulatedClock, *, feed: MarketDataPort | None = None
) -> EngineRunner:
    broker = SimulatedBroker(
        REGISTRY, clock, starting_balance=Money(Decimal(100_000), "USD")
    )
    engine = Engine(
        EngineConfig(name="crypto", instruments=(BTC,), registry=REGISTRY),
        broker=broker,
        data=feed or DeadFeed(),
        calendar=CryptoCalendar(),
        clock=clock,
        rates=FixedRates(),
        risk=RiskManager(),
        strategies=[Quiet()],
    )
    return EngineRunner(
        engine,
        database=database,
        clock=clock,
        options=RunnerOptions(interval=timedelta(seconds=0), worker="test-worker"),
    )


class TestTheLoopRuns:
    async def test_a_tick_completes_and_is_counted(self, database: Database) -> None:
        runner = build(database, SimulatedClock(NOW))
        await runner.tick()
        assert runner.stats.cycles == 1
        assert not runner.stats.halted

    async def test_it_runs_a_bounded_number_of_iterations(self, database: Database) -> None:
        runner = build(database, SimulatedClock(NOW))
        stats = await runner.run_forever(max_iterations=5)
        assert stats.cycles == 5

    async def test_it_records_a_heartbeat_the_dashboard_can_read(
        self, database: Database
    ) -> None:
        """An engine that never reports looks identical to one that is down."""
        runner = build(database, SimulatedClock(NOW))
        await runner.tick()
        state = await database.run(lambda: EngineStateRepository().get("crypto"))
        assert state is not None
        assert state.last_cycle_at == NOW
        assert state.status is EngineStatus.RUNNING

    async def test_it_writes_an_equity_snapshot_every_cycle(
        self, database: Database
    ) -> None:
        """Not only on trades. A drawdown that happens entirely in open positions
        is invisible in a trade-only history, and that is the one a breaker
        exists to catch."""
        runner = build(database, SimulatedClock(NOW))
        await runner.tick()
        await runner.tick()
        curve = await database.run(
            lambda: AccountRepository().curve("crypto", since=NOW - timedelta(days=1))
        )
        assert len(curve) == 2


class TestFailureHandling:
    async def test_one_failure_does_not_stop_the_loop(self, database: Database) -> None:
        """A venue hiccup must not take an engine down and leave its positions
        unmanaged."""
        runner = build(database, SimulatedClock(NOW))
        calls = 0
        original = runner.engine.run_cycle

        async def flaky(session: SessionState) -> CycleResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise BrokerConnectionError("blip")
            return await original(session)

        runner.engine.run_cycle = flaky  # type: ignore[method-assign]
        stats = await runner.run_forever(max_iterations=3)
        assert stats.cycles == 2
        assert not stats.halted

    async def test_repeated_failures_halt_the_engine_loudly(
        self, database: Database
    ) -> None:
        """An engine failing every cycle is not trading, it is pretending to."""
        runner = build(database, SimulatedClock(NOW))
        runner.options = RunnerOptions(
            interval=timedelta(seconds=0), max_consecutive_failures=3
        )

        async def always_fails(session: SessionState) -> CycleResult:
            del session
            raise BrokerConnectionError("still down")

        runner.engine.run_cycle = always_fails  # type: ignore[method-assign]
        stats = await runner.run_forever(max_iterations=10)
        assert stats.halted
        assert stats.cycles == 0

        def _work() -> tuple[EngineStateRow | None, list[NotificationRow]]:
            return (
                EngineStateRepository().get("crypto"),
                list(NotificationRepository().unacknowledged_critical()),
            )

        state, alerts = await database.run(_work)
        assert state is not None
        assert state.status is EngineStatus.HALTED
        assert alerts and "halted" in alerts[0].title

    async def test_a_reconciliation_failure_halts_immediately(
        self, database: Database
    ) -> None:
        """Never retried. A position list known to be wrong makes every risk
        check wrong in the same direction."""
        runner = build(database, SimulatedClock(NOW))

        async def mismatched(local_positions: Sequence[Position]) -> ReconciliationReport:
            del local_positions
            raise ReconciliationError("broker holds a position we do not know about")

        runner.engine.reconcile = mismatched  # type: ignore[method-assign]
        runner._reconciled_at = None
        await runner.tick()
        assert "broker holds a position" in runner.stats.halted
        assert runner.stats.cycles == 0


async def _queue_in(database: Database, work: object) -> str:
    """Run a queueing callable inside one unit of work."""
    return str(await database.run(work))  # type: ignore[arg-type]


class TestCommandQueue:
    async def _queue(
        self, database: Database, kind: CommandKind, **payload: object
    ) -> str:
        def _work() -> str:
            row = CommandRepository().enqueue(
                CommandRow(
                    kind=kind,
                    engine="crypto",
                    payload=payload,
                    expires_at=NOW + timedelta(minutes=10),
                )
            )
            return str(row.id)

        return await database.run(_work)

    async def test_a_queued_pause_is_executed(self, database: Database) -> None:
        """The dashboard's buttons doing something is the whole point of this."""
        runner = build(database, SimulatedClock(NOW))
        command_id = await self._queue(database, CommandKind.PAUSE_ENGINE)

        await runner.tick()

        assert runner.stats.commands_handled == 1
        rows = await database.run(lambda: CommandRepository().history())
        completed = next(row for row in rows if row.id == command_id)
        assert completed.status is CommandStatus.COMPLETED
        assert completed.claimed_by == "test-worker"

    async def test_a_command_from_a_real_operator_is_executed(
        self, database: Database
    ) -> None:
        """A command with an author attached, which is every command the
        dashboard queues.

        The regression: ``requested_by`` is a foreign key, so reading it lazily
        loads the user — a database query, from an async context, inside a log
        line. Django refuses it, the command is marked failed, and the recorded
        error says nothing about where it came from.
        """
        from apex.storage.enums import UserRole
        from apex.storage.models import UserRow

        def _author() -> str:
            user = UserRow(email="ops@example.com", role=UserRole.OPERATOR)
            user.set_password("correct-horse-battery-staple")
            user.save()
            return str(user.pk)

        author = await database.run(_author)

        def _queue() -> str:
            row = CommandRepository().enqueue(
                CommandRow(
                    kind=CommandKind.PAUSE_ENGINE,
                    engine="crypto",
                    payload={},
                    requested_by_id=author,
                )
            )
            return str(row.id)

        command_id = await _queue_in(database, _queue)
        runner = build(database, SimulatedClock(NOW))

        await runner.tick()

        rows = await database.run(lambda: CommandRepository().history())
        completed = next(row for row in rows if row.id == command_id)
        assert completed.status is CommandStatus.COMPLETED
        assert completed.error == ""

    async def test_a_queued_stop_ends_the_loop(self, database: Database) -> None:
        runner = build(database, SimulatedClock(NOW))
        await self._queue(database, CommandKind.STOP_ENGINE)
        stats = await runner.run_forever(max_iterations=10)
        assert stats.cycles == 0
        assert stats.commands_handled == 1

    async def test_commands_are_drained_before_the_cycle_runs(
        self, database: Database
    ) -> None:
        """An operator who pressed 'pause' wants it honoured before the next
        entry, not after it."""
        runner = build(database, SimulatedClock(NOW))
        await self._queue(database, CommandKind.STOP_ENGINE)
        await runner.tick()
        # The stop was seen and the cycle never ran.
        assert runner.stats.cycles == 0

    async def test_a_command_for_another_engine_is_left_alone(
        self, database: Database
    ) -> None:
        runner = build(database, SimulatedClock(NOW))
        def _work() -> None:
            CommandRepository().enqueue(
                CommandRow(kind=CommandKind.STOP_ENGINE, engine="forex", payload={})
            )

        await database.run(_work)
        await runner.tick()
        assert runner.stats.commands_handled == 0
        assert runner.stats.cycles == 1

    async def test_an_expired_command_is_never_executed(
        self, database: Database
    ) -> None:
        """A 'flatten' surfacing an hour late acts on a market the operator was
        not looking at."""
        runner = build(database, SimulatedClock(NOW))
        def _work() -> None:
            CommandRepository().enqueue(
                CommandRow(
                    kind=CommandKind.STOP_ENGINE,
                    engine="crypto",
                    payload={},
                    expires_at=NOW - timedelta(minutes=1),
                )
            )

        await database.run(_work)
        await runner.tick()
        assert runner.stats.commands_handled == 0
        assert runner.stats.cycles == 1


class TestExecutionRecovery:
    """What happened while nobody was looking.

    The scenario is the ordinary one: a stop fires overnight, the process is
    restarted in the morning, and our records still show a position the broker
    no longer holds. Reconciliation is right to call that a discrepancy and the
    loop is right to halt on it — so the fills have to be recovered *first*, or
    the most common event in trading takes the engine down every time.
    """

    async def _held(self, database: Database, clock: SimulatedClock) -> EngineRunner:
        runner = build(database, clock)
        held = Position(
            position_id="pos-1",
            instrument=BTC,
            direction=Direction.LONG,
            quantity=Decimal("0.5"),
            entry_price=Decimal(60_000),
            opened_at=NOW - timedelta(hours=8),
            stop_loss=Decimal(59_000),
            strategy="quiet",
            broker_position_id="ticket-1",
        )
        def _work() -> None:
            PositionRepository().add(
                position_to_row(held, engine="crypto")
            )

        await database.run(_work)
        return runner

    def _stop_fill(self) -> Fill:
        return Fill(
            order_id="order-1",
            client_order_id="client-1",
            instrument=BTC,
            side=OrderSide.SELL,
            quantity=Decimal("0.5"),
            price=Decimal(59_000),
            timestamp=NOW - timedelta(hours=2),
            broker_trade_id="ticket-1",
        )

    async def test_an_overnight_stop_no_longer_halts_the_engine(
        self, database: Database
    ) -> None:
        """The headline. Before the ledger existed this was a guaranteed halt on
        every restart after any exit."""
        runner = await self._held(database, SimulatedClock(NOW))
        fills = [self._stop_fill()]
        runner.engine.broker.fills_since = lambda moment: _resolved(fills)  # type: ignore[method-assign]

        await runner.tick()

        assert not runner.stats.halted
        assert runner.stats.cycles == 1

    async def test_the_trade_is_recorded_rather_than_merely_reconciled(
        self, database: Database
    ) -> None:
        """Resolving the discrepancy without recording the trade would leave the
        performance record permanently missing the losses."""
        runner = await self._held(database, SimulatedClock(NOW))
        fills = [self._stop_fill()]
        runner.engine.broker.fills_since = lambda moment: _resolved(fills)  # type: ignore[method-assign]

        await runner.tick()

        def _work() -> tuple[list[TradeRow], list[PositionRow]]:
            return (
                list(TradeRepository().recent(engine="crypto")),
                list(PositionRepository().open_positions("crypto")),
            )

        trades, still_open = await database.run(_work)
        assert len(trades) == 1
        assert trades[0].exit_reason is ExitReason.STOP_LOSS
        assert still_open == []
        assert runner.stats.trades_seen == 1

    async def test_recovery_runs_at_startup_too(self, database: Database) -> None:
        """A restart is exactly when there is something to recover, and start()
        reconciles before the first cycle."""
        runner = await self._held(database, SimulatedClock(NOW))
        fills = [self._stop_fill()]
        runner.engine.broker.fills_since = lambda moment: _resolved(fills)  # type: ignore[method-assign]

        await runner.start()

        trades = await database.run(lambda: TradeRepository().recent(engine="crypto"))
        assert len(trades) == 1

    async def test_the_daily_loss_total_is_written(self, database: Database) -> None:
        """Read on every cycle and never written, so the daily loss breaker saw
        zero forever and could not fire."""
        runner = await self._held(database, SimulatedClock(NOW))
        fills = [self._stop_fill()]
        runner.engine.broker.fills_since = lambda moment: _resolved(fills)  # type: ignore[method-assign]

        await runner.tick()

        state = await database.run(lambda: EngineStateRepository().get("crypto"))
        assert state is not None
        # Half a bitcoin, 1,000 dollars against us.
        assert state.day_realised_pnl == Decimal(-500)
        assert state.consecutive_losses == 1

    async def test_a_failure_to_read_history_does_not_stop_the_loop(
        self, database: Database
    ) -> None:
        """Recovery is not a decision path. An engine that refused to trade
        because one endpoint was unreadable would be down with its positions
        unmanaged for as long as that lasted."""
        runner = build(database, SimulatedClock(NOW))

        async def refuses(moment: datetime) -> list[Fill]:
            del moment
            raise BrokerConnectionError("history endpoint is down")

        runner.engine.broker.fills_since = refuses  # type: ignore[method-assign]
        await runner.tick()

        assert not runner.stats.halted
        assert runner.stats.cycles == 1


def _resolved(fills: list[Fill]) -> Any:
    """A coroutine returning ``fills``, for stubbing an async broker method."""

    async def call() -> list[Fill]:
        return fills

    return call()


class TestRestartSurvival:
    async def test_the_equity_peak_is_read_from_the_database_not_reseeded(
        self, database: Database
    ) -> None:
        """The bug this whole mechanism exists to prevent: an engine that
        re-seeds its peak from current equity believes it is at a new high, which
        disarms the drawdown breaker at exactly the moment a crash caused the
        restart."""
        def _work() -> None:
            EngineStateRepository().record_peak_equity(
                "crypto", Decimal(250_000), "USD"
            )

        await database.run(_work)
        runner = build(database, SimulatedClock(NOW))
        state = await runner._load_session()

        # Current equity is 100,000; the peak must not follow it down.
        assert state.peak_equity == Money(Decimal(250_000), "USD")

    async def test_a_new_high_raises_the_peak(self, database: Database) -> None:
        runner = build(database, SimulatedClock(NOW))
        await runner.tick()
        state = await database.run(lambda: EngineStateRepository().get("crypto"))
        assert state is not None
        assert state.peak_equity == Decimal(100_000)


class TestSupervisor:
    async def test_it_runs_several_engines_concurrently(
        self, database: Database
    ) -> None:
        clock = SimulatedClock(NOW)
        runners = {}
        for name in ("crypto", "forex"):
            runner = build(database, clock)
            runner.name = name
            runner.engine.config = EngineConfig(
                name=name, instruments=(BTC,), registry=REGISTRY
            )
            runners[name] = runner

        results = await TraderSupervisor(runners).run(max_iterations=2)
        assert set(results) == {"crypto", "forex"}
        assert all(stats.cycles == 2 for stats in results.values())

    async def test_one_engine_failing_to_start_does_not_stop_the_others(
        self, database: Database
    ) -> None:
        """Refusing to run anything because one broker is unreachable leaves
        positions on the others unmanaged."""
        clock = SimulatedClock(NOW)
        healthy = build(database, clock)
        broken = build(database, clock)
        broken.name = "broken"

        async def refuses() -> None:
            raise ConnectionError("terminal is not running")

        broken.engine.broker.connect = refuses  # type: ignore[method-assign]

        results = await TraderSupervisor(
            {"crypto": healthy, "broken": broken}
        ).run(max_iterations=1)
        assert set(results) == {"crypto"}

    async def test_it_raises_when_nothing_could_start(self, database: Database) -> None:
        clock = SimulatedClock(NOW)
        broken = build(database, clock)

        async def refuses() -> None:
            raise ConnectionError("down")

        broken.engine.broker.connect = refuses  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="no engine could be started"):
            await TraderSupervisor({"crypto": broken}).run(max_iterations=1)

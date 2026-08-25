"""The trader loop: what actually runs an engine against a live market.

Everything below this has been drivable for a while — the engine, the risk
manager, the reconciler, the adapters. This is the thing that drives them on a
schedule, writes down what happened, and picks up what an operator asked for.

The order within an iteration is the design, and it mirrors the cycle's own:

1. **Drain the command queue.** An operator who pressed "pause" wants that
   honoured *before* the next entry, not after it.
2. **Record executions.** Whatever the venue filled since we last looked,
   including while the process was down. Before reconciliation, because a stop
   that fired overnight is an ordinary event and should not look like a
   disagreement.
3. **Reconcile**, on a schedule. Disagreement halts the engine rather than
   being logged and continued past.
4. **Run one cycle**, which manages open positions before considering new ones.
5. **Persist everything** — signals accepted and refused, orders, the account
   snapshot, the session state. In one transaction, so a crash cannot leave an
   order recorded against a position that does not exist.
6. **Sleep** until the next tick, on the injected clock.

**A cycle that raises does not stop the loop.** It is logged, counted, and the
loop sleeps and tries again; consecutive failures escalate to a halt. An engine
that exits on the first transient error is an engine that is down every time a
venue hiccups, and the positions it was managing are then unmanaged.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from decimal import Decimal
from functools import partial

from apex.application.engine import CycleResult, Engine
from apex.application.ledger import TradeLedger
from apex.application.portfolio import SessionState
from apex.domain.money import Money
from apex.errors import ReconciliationError, TransientError
from apex.infra.logging import get_logger
from apex.ports.clock import Clock
from apex.ports.notifier import Severity
from apex.storage.database import Database
from apex.storage.enums import CommandKind, EngineStatus, SignalOutcome
from apex.storage.mappers import account_snapshot_to_row, position_to_row, signal_to_row
from apex.storage.models import CommandRow, NotificationRow
from apex.storage.repositories import (
    AccountRepository,
    CommandRepository,
    EngineStateRepository,
    NotificationRepository,
    PositionRepository,
    SignalRepository,
)

__all__ = ["EngineRunner", "RunnerOptions", "TraderSupervisor"]

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RunnerOptions:
    """How the loop behaves.

    Args:
        interval: How often to wake. Not the bar interval — the engine
            re-evaluates on a schedule and acts only on closed bars, so waking
            more often than the bar closes is wasteful but never wrong.
        reconcile_every: How often to re-check the broker against our records.
            Every cycle would be correct and expensive; never would be cheap and
            is how a divergence goes unnoticed for a day.
        max_consecutive_failures: Failures in a row before the engine halts.
            Not one: a venue hiccup must not take an engine down and leave its
            positions unmanaged. Not unlimited either — an engine failing every
            cycle for an hour is not trading, it is pretending to.
        worker: Identifies this process when claiming commands, so two traders
            during a deploy cannot both execute the same one.
    """

    interval: timedelta = timedelta(seconds=15)
    reconcile_every: timedelta = timedelta(minutes=15)
    max_consecutive_failures: int = 5
    worker: str = "trader"


@dataclass(slots=True)
class RunnerStats:
    """What the loop has done. Returned rather than logged so tests can assert."""

    cycles: int = 0
    failures: int = 0
    commands_handled: int = 0
    trades_seen: int = 0
    halted: str = ""
    last_cycle: CycleResult | None = field(default=None, repr=False)


class EngineRunner:
    """Runs one engine against a live market, forever.

    Args:
        engine: A fully constructed engine.
        database: Where state is written and commands are read.
        clock: The clock everything shares.
        options: Loop behaviour.
    """

    def __init__(
        self,
        engine: Engine,
        *,
        database: Database,
        clock: Clock,
        options: RunnerOptions | None = None,
    ) -> None:
        self.engine = engine
        self.database = database
        self.clock = clock
        self.options = options or RunnerOptions()
        self.stats = RunnerStats()
        self.name = engine.config.name
        self.ledger = TradeLedger(
            database=database,
            clock=clock,
            engine=self.name,
            registry=engine.config.registry,
            rates=engine.portfolio.rates,
            account_currency=engine.config.account_currency,
        )
        self._log = log.bind(engine=self.name)
        self._paused = False
        self._stopped = False
        self._reconciled_at: datetime | None = None

    # ── Lifecycle ───────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Connect, reconcile, and mark the engine running.

        Reconciliation happens before the first cycle, not after it. An engine
        that traded once and then discovered its position list was wrong has
        already acted on the wrong list.
        """
        await self.engine.broker.connect()
        # Before anything is sized. The volume grid is the account's, not the
        # registry's, and a size computed on the wrong one is refused by the
        # venue rather than by anything that could explain it.
        await self.engine.adopt_venue_quantities()
        # Everything that executed while this process was not running. Without
        # it, an overnight stop-out is a discrepancy at every restart and the
        # engine halts on the most ordinary event there is.
        await self._record_fills()
        await self._reconcile()
        await self.database.run(
            lambda: EngineStateRepository().set_status(
                self.name, EngineStatus.RUNNING, now=self.clock.now()
            )
        )
        self._log.info("engine_started")

    async def run_forever(self, *, max_iterations: int | None = None) -> RunnerStats:
        """The loop.

        Args:
            max_iterations: Stop after this many. For tests and for a bounded
                dry run; ``None`` runs until stopped.
        """
        iterations = 0
        while not self._stopped:
            if max_iterations is not None and iterations >= max_iterations:
                break
            iterations += 1
            await self.tick()
            if not self._stopped:
                await self.clock.sleep(self.options.interval.total_seconds())
        return self.stats

    async def stop(self, reason: str = "") -> None:
        """Stop looping. Does **not** close positions.

        Stopping an engine that holds positions leaves them unmanaged, which is
        why this is separate from flattening and why the dashboard offers both.
        """
        self._stopped = True
        await self.database.run(
            lambda: EngineStateRepository().set_status(
                self.name, EngineStatus.STOPPED, reason=reason, now=self.clock.now()
            )
        )
        await self.engine.broker.close()
        self._log.info("engine_stopped", reason=reason)

    # ── One iteration ───────────────────────────────────────────────────────

    async def tick(self) -> None:
        """Do one pass. Never raises."""
        try:
            self.stats.commands_handled += await self._drain_commands()
            if self._stopped:
                return
            # Before reconciliation, always. A stop that filled since the last
            # tick leaves a position the broker no longer holds, which
            # reconciliation would correctly call a discrepancy and the loop
            # would correctly turn into a halt. Recording the fill first closes
            # the position properly, so the halt is reserved for disagreements
            # that are not simply "something executed and we had not looked yet".
            await self._record_fills()
            await self._reconcile_if_due()

            await self._refresh_attribution()
            session_state = await self._load_session()
            result = await self.engine.run_cycle(session_state)
            await self._persist(result, session_state)

            self.stats.cycles += 1
            self.stats.failures = 0
            self.stats.last_cycle = result
        except ReconciliationError as error:
            # Never retried. A position list known to be wrong makes every risk
            # check wrong in the same direction, and the usual result is
            # doubling a position that was already open.
            await self._halt(str(error))
        except TransientError as error:
            await self._record_failure(error, transient=True)
        except Exception as error:
            await self._record_failure(error, transient=False)

    async def _refresh_attribution(self) -> None:
        """Tell the engine which strategy opened each position it is holding.

        The broker knows a ticket; only our own records know the author, and a
        strategy that manages its own exit is useless without that link — it
        matched nothing and quietly let its positions ride. Refreshed every
        cycle rather than cached, so a position opened by another process, or
        before a restart, is attributed too.
        """
        if self.database is None:
            return
        try:
            rows = await self.database.run(
                lambda: PositionRepository().open_positions(engine=self.engine.config.name)
            )
        except Exception as error:  # pragma: no cover - attribution is best effort
            self._log.warning("attribution_refresh_failed", error=str(error))
            return
        self.engine.position_attribution = {
            row.broker_position_id: row.strategy
            for row in rows
            if row.broker_position_id and row.strategy
        }

    async def _record_failure(self, error: Exception, *, transient: bool) -> None:
        self.stats.failures += 1
        self._log.warning(
            "cycle_failed",
            error=str(error),
            transient=transient,
            consecutive=self.stats.failures,
        )
        if self.stats.failures >= self.options.max_consecutive_failures:
            await self._halt(
                f"{self.stats.failures} consecutive cycle failures; last was {error}"
            )

    async def _halt(self, reason: str) -> None:
        """Stop trading and say so loudly.

        A halt is not a stop: positions stay open and stay in the database, so a
        human resolving this can see exactly what is held.
        """
        self._stopped = True
        self.stats.halted = reason
        now = self.clock.now()

        def write() -> None:
            # Status and alert together. A halted engine with no alert beside it
            # is a halt nobody is told about.
            EngineStateRepository().set_status(
                self.name, EngineStatus.HALTED, reason=reason, now=now
            )
            NotificationRepository().add(
                NotificationRow(
                    severity=Severity.CRITICAL,
                    title=f"{self.name} halted",
                    body=reason,
                    engine=self.name,
                    occurred_at=now,
                    context={},
                )
            )

        await self.database.run(write)
        self._log.critical("engine_halted", reason=reason)

    # ── Commands ────────────────────────────────────────────────────────────

    async def _drain_commands(self) -> int:
        """Execute whatever the dashboard asked for.

        Claimed with a conditional update, so two trader processes overlapping
        during a deploy cannot both run the same command — "close all positions"
        executed twice is not idempotent.

        Claim, execute and complete are three separate units of work rather than
        one, and deliberately so: executing a command talks to a broker, and a
        database transaction held open across a network call holds its locks for
        as long as the venue takes to answer. The claim is what makes that safe
        — the command is already owned by this worker before anything is sent.
        """
        now = self.clock.now()

        def take() -> list[CommandRow]:
            CommandRepository().expire_stale(now=now)
            return [
                row
                for row in CommandRepository().pending(now=now)
                if not row.engine or row.engine == self.name
            ]

        pending = await self.database.run(take)

        def claim(command_id: str) -> CommandRow:
            return CommandRepository().claim(
                command_id, worker=self.options.worker, now=now
            )

        def complete(command_id: str, error: str) -> None:
            CommandRepository().complete(command_id, now=now, error=error)

        handled = 0
        for command in pending:
            try:
                claimed = await self.database.run(partial(claim, command.id))
            except Exception:
                # Another process won the claim. Not an error.
                continue

            error = ""
            try:
                await self._execute(claimed)
            except Exception as failure:
                error = str(failure)
                self._log.warning("command_failed", kind=str(claimed.kind), error=error)

            await self.database.run(partial(complete, command.id, error))
            handled += 1
        return handled

    async def _execute(self, command: CommandRow) -> None:
        """Carry out one operator instruction."""
        kind = command.kind
        # The *id*, not the related object. `requested_by` is a foreign key now,
        # and touching it lazily loads the user — a database query, from an
        # async context, inside a log line. Django refuses it, the command is
        # marked failed, and nothing about the message says why.
        self._log.info("command", kind=str(kind), by=command.requested_by_id)

        # Nothing here opens a transaction. It is already running inside the one
        # that claimed this command, and a nested write deadlocks on SQLite and
        # blocks on PostgreSQL. Status changes are flags; the cycle's own
        # persistence writes them.
        if kind is CommandKind.PAUSE_ENGINE:
            self._paused = True
        elif kind in (CommandKind.RESUME_ENGINE, CommandKind.START_ENGINE):
            self._paused = False
        elif kind is CommandKind.HOLD_ORDERS:
            self.engine.orders_held = True
        elif kind is CommandKind.RELEASE_ORDERS:
            self.engine.orders_held = False
        elif kind is CommandKind.STOP_ENGINE:
            self._stopped = True
        elif kind is CommandKind.RECONCILE:
            await self._reconcile()
        elif kind is CommandKind.CLOSE_POSITION:
            position_id = str(command.payload.get("position_id", ""))
            if position_id:
                await self.engine.broker.close_position(position_id)
        elif kind is CommandKind.CLOSE_ALL_POSITIONS:
            for position in await self.engine.broker.positions():
                await self.engine.broker.close_position(position.position_id)
        elif kind is CommandKind.MOVE_STOP:
            position_id = str(command.payload.get("position_id", ""))
            stop = command.payload.get("stop_loss")
            if position_id and stop is not None:
                await self.engine.broker.modify_position(
                    position_id, stop_loss=Decimal(str(stop))
                )

    # ── Executions ──────────────────────────────────────────────────────────

    async def _record_fills(self) -> None:
        """Drain executions from the venue and turn them into history.

        Failures here are logged and swallowed rather than raised. This is a
        recovery mechanism, not a decision path: an engine that refused to trade
        because it could not read its own history would be down for exactly as
        long as one venue endpoint was, while the positions it holds went
        unmanaged. What *is* raised is the consequence — a position the ledger
        could not close still disagrees with the broker, and reconciliation
        halts on it a moment later, which is the correct outcome by a safer
        route.
        """
        try:
            result = await self.ledger.record(self.engine.broker)
        except Exception as error:
            self._log.warning("fill_recovery_failed", error=str(error))
            return
        self.stats.trades_seen += result.trades_closed
        if result.unmatched:
            # An opening fill looks exactly like this, so it is not an error.
            # A steady stream of them on an engine that opened nothing is
            # somebody else trading the account.
            self._log.info("fills_unmatched", count=len(result.unmatched))

    # ── Reconciliation ──────────────────────────────────────────────────────

    async def _reconcile_if_due(self) -> None:
        now = self.clock.now()
        if (
            self._reconciled_at is not None
            and now - self._reconciled_at < self.options.reconcile_every
        ):
            return
        await self._reconcile()

    async def _reconcile(self) -> None:
        """Compare the broker against what the database says we hold.

        Raises:
            ReconciliationError: on any disagreement, which the caller turns
                into a halt.
        """
        from apex.storage.mappers import row_to_position

        registry = self.engine.config.registry
        rows = await self.database.run(
            lambda: PositionRepository().open_positions(self.name)
        )
        local = [row_to_position(row, registry) for row in rows]
        await self.engine.reconcile(local)
        self._reconciled_at = self.clock.now()

    # ── Persistence ─────────────────────────────────────────────────────────

    async def _load_session(self) -> SessionState:
        """Rebuild the state that must survive a restart.

        The equity peak comes from the database, never from current equity. An
        engine that re-seeded it on startup would believe it was at a new high —
        disarming the drawdown breaker at exactly the moment a crash caused the
        restart.
        """
        def read() -> tuple[Decimal, str, Decimal, int, str]:
            state = EngineStateRepository().ensure(self.name)
            currency = state.currency or "USD"
            peak = state.peak_equity
            if peak is None:
                # No stored mark — after a restore from backup, say. Recovered
                # from the equity history rather than seeded from current
                # equity, which would read as a new high.
                snapshot = AccountRepository().latest(self.name)
                peak = snapshot.equity if snapshot is not None else Decimal(100_000)
                currency = snapshot.currency if snapshot is not None else currency
            return (
                peak,
                currency,
                state.day_realised_pnl or Decimal(0),
                state.consecutive_losses,
                state.trading_day,
            )

        peak, currency, day_pnl, losses, trading_day = await self.database.run(read)

        return SessionState(
            peak_equity=Money(peak, currency),
            day_start_equity=Money(peak, currency),
            day_realised_pnl=Money(day_pnl, currency),
            consecutive_losses=losses,
            trading_day=trading_day,
        )

    async def _persist(self, result: CycleResult, session_state: SessionState) -> None:
        """Write down everything the cycle decided.

        One transaction. A crash partway through must not leave a signal
        recorded as accepted with no order beside it — the refusals are the half
        that gets read most, and a half-written cycle makes them untrustworthy.
        """
        now = self.clock.now()
        snapshot = self.engine.portfolio.snapshot

        def write() -> None:
            signals = SignalRepository()
            for signal in result.signals:
                accepted = any(
                    order.instrument.symbol == signal.instrument.symbol
                    for order in result.submitted
                )
                refusal = next(
                    (
                        decision
                        for refused, decision in result.refusals
                        if refused is signal
                    ),
                    None,
                )
                signals.add(
                    signal_to_row(
                        signal,
                        engine=self.name,
                        outcome=(
                            SignalOutcome.ACCEPTED
                            if accepted
                            else SignalOutcome.REJECTED
                            if refusal is not None
                            else SignalOutcome.PROPOSED
                        ),
                        rejection_reason=(
                            str(refusal.reason) if refusal is not None else ""
                        ),
                    )
                )

            AccountRepository().add(account_snapshot_to_row(snapshot, engine=self.name))

            positions = PositionRepository()
            for position in self.engine.portfolio.positions:
                existing = positions.get(position.position_id)
                if existing is None:
                    # Resolved here rather than taken from the broker. A venue
                    # position carries no author, so a row written straight from
                    # it is the reason a strategy-managed exit matched nothing:
                    # the runner read the author back from the row each cycle
                    # and the row had never had one written to it.
                    positions.add(
                        position_to_row(
                            replace(
                                position,
                                strategy=self.engine.author_of(position),
                                initial_risk=self.engine.risk_of(position),
                            ),
                            engine=self.name,
                        )
                    )
                elif not existing.strategy and self.engine.author_of(position):
                    # A row written before the author was known — by an older
                    # build, or by a cycle that saw the position before the
                    # submit that opened it was remembered.
                    existing.strategy = self.engine.author_of(position)
                    risk = self.engine.risk_of(position)
                    if existing.initial_risk is None and risk is not None:
                        existing.initial_risk = risk.amount
                    existing.stop_loss = position.stop_loss
                    existing.take_profit = position.take_profit
                    existing.quantity = position.quantity
                    existing.save(
                        update_fields=[
                            "strategy",
                            "initial_risk",
                            "stop_loss",
                            "take_profit",
                            "quantity",
                        ]
                    )
                else:
                    # Saved explicitly: Django does not flush a mutated instance
                    # on the way out of anything, so the assignment alone would
                    # leave a trailed stop correct in memory and stale on disk.
                    existing.stop_loss = position.stop_loss
                    existing.take_profit = position.take_profit
                    existing.quantity = position.quantity
                    existing.save(
                        update_fields=["stop_loss", "take_profit", "quantity"]
                    )

            state = EngineStateRepository()
            row = state.ensure(self.name)
            row.last_cycle_at = now
            row.status = EngineStatus.PAUSED if self._paused else EngineStatus.RUNNING
            row.save(update_fields=["last_cycle_at", "status"])
            state.record_peak_equity(
                self.name, snapshot.equity.amount, snapshot.currency
            )

        await self.database.run(write)
        del session_state


class TraderSupervisor:
    """Runs several engines concurrently, each in its own task.

    They share no state. An engine that halts takes nothing else down with it,
    which is the point of running three separate engines rather than one loop
    over three universes — a forex outage should not stop the crypto book being
    managed.
    """

    def __init__(self, runners: dict[str, EngineRunner]) -> None:
        self.runners = runners

    async def run(self, *, max_iterations: int | None = None) -> dict[str, RunnerStats]:
        """Start every engine and run until they stop.

        A failure to *start* one engine is logged and the others continue. The
        alternative — refusing to run anything because one broker is
        unreachable — leaves positions on the other two unmanaged.
        """
        started: dict[str, EngineRunner] = {}
        for name, runner in self.runners.items():
            try:
                await runner.start()
                started[name] = runner
            except Exception:
                # One engine failing to start must not stop the others. Refusing
                # to run anything because one broker is unreachable leaves
                # positions on the other two unmanaged.
                log.exception("engine_start_failed", engine=name)

        if not started:
            raise RuntimeError("no engine could be started")

        results = await asyncio.gather(
            *(
                runner.run_forever(max_iterations=max_iterations)
                for runner in started.values()
            ),
            return_exceptions=True,
        )
        return {
            name: result
            for name, result in zip(started, results, strict=True)
            if isinstance(result, RunnerStats)
        }

    async def stop_all(self, reason: str = "shutdown") -> None:
        for runner in self.runners.values():
            await runner.stop(reason)

"""Persistence, through the Django ORM.

The same invariants ``test_persistence.py`` asserts against SQLAlchemy, asserted
against the replacement. Deliberately the same tests rather than new ones: the
conversion is only finished when the new stack keeps every promise the old one
kept, and a test suite rewritten alongside the code it tests proves nothing
about the change.

The ones that matter most are exactness and idempotency. A price that survives
a round trip, an order that cannot be written twice, a claim only one worker
can win — those are the properties that fail silently, and silence is what makes
them worth a test rather than a comment.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.domain.bar import Bar
from apex.domain.instrument import default_registry
from apex.domain.money import Money
from apex.domain.order import Position
from apex.domain.types import (
    Direction,
    ExitReason,
    OrderSide,
    OrderStatus,
    OrderType,
    Timeframe,
    TimeInForce,
    TradeOutcome,
)
from apex.errors import ConcurrencyError, DomainError, SchemaOutOfDateError
from apex.storage.database import Database, require_schema
from apex.storage.enums import CommandKind, CommandStatus, EngineStatus
from apex.storage.mappers import position_to_row, row_to_position
from apex.storage.models import (
    AccountSnapshotRow,
    BarRow,
    CommandRow,
    OrderRow,
    TradeRow,
)
from apex.storage.repositories import (
    AccountRepository,
    BarRepository,
    CommandRepository,
    EngineStateRepository,
    InstrumentRepository,
    OrderRepository,
    PositionRepository,
    TradeRepository,
)

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
BTC = REGISTRY.get("BTC_USD")
NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


def bar(price: str, *, index: int = 0, volume: str = "1000") -> Bar:
    value = Decimal(price)
    return Bar(
        timestamp=NOW + Timeframe.H1.duration * index,
        timeframe=Timeframe.H1,
        open=value,
        high=value + Decimal("0.00100"),
        low=value - Decimal("0.00100"),
        close=value,
        volume=Decimal(volume),
    )


class TestExactness:
    async def test_a_price_survives_the_round_trip_unchanged(
        self, database: Database
    ) -> None:
        """The reason amounts are text on SQLite. Through a float column this
        comes back as 1.1000499999999999, and every comparison against a stop
        thereafter is decided by the difference."""

        def write() -> None:
            BarRepository().upsert("EUR_USD", [bar("1.10005")])

        await database.run(write)

        def read() -> Decimal:
            return BarRepository().recent("EUR_USD", Timeframe.H1, 1).last.open

        assert await database.run(read) == Decimal("1.10005")

    async def test_a_large_crypto_notional_keeps_every_digit(
        self, database: Database
    ) -> None:
        """Eight decimals on a five-figure price is beyond float's exact range."""
        exact = Decimal("67123.12345678")

        def write() -> None:
            TradeRepository().add(
                TradeRow(
                    position_id="p1",
                    engine="crypto",
                    symbol="BTC_USD",
                    direction=Direction.LONG,
                    quantity=Decimal("0.5"),
                    entry_price=exact,
                    exit_price=exact,
                    opened_at=NOW,
                    closed_at=NOW,
                    gross_pnl=Decimal(0),
                    net_pnl=Decimal(0),
                    currency="USD",
                    exit_reason=ExitReason.MANUAL,
                    outcome=TradeOutcome.BREAKEVEN,
                )
            )

        await database.run(write)
        rows = await database.run(lambda: TradeRepository().recent())
        assert rows[0].entry_price == exact

    async def test_a_float_is_refused_at_the_column(
        self, database: Database
    ) -> None:
        """A float reaching an amount column means something upstream skipped
        the conversion boundary, and storing it makes the error permanent."""

        def write() -> None:
            BarRow.objects.create(
                symbol="EUR_USD",
                timeframe=Timeframe.H1,
                timestamp=NOW,
                # A float, deliberately: the column must refuse it.
                open=1.10005,  # type: ignore[misc]
                high=Decimal("1.2"),
                low=Decimal("1.0"),
                close=Decimal("1.1"),
                volume=Decimal(1),
            )

        with pytest.raises(DomainError, match="float"):
            await database.run(write)

    async def test_a_timestamp_comes_back_timezone_aware(
        self, database: Database
    ) -> None:
        await database.run(
            lambda: BarRepository().upsert("EUR_USD", [bar("1.10000")])
        )
        stored = await database.run(
            lambda: BarRepository().recent("EUR_USD", Timeframe.H1, 1).last.timestamp
        )
        assert stored.tzinfo is not None
        assert stored == NOW

    async def test_a_naive_timestamp_is_refused_on_the_way_in(
        self, database: Database
    ) -> None:
        """Django would accept it with a warning and guess a timezone. The guess
        is about when a candle closed."""

        def write() -> None:
            AccountSnapshotRow.objects.create(
                engine="forex",
                currency="USD",
                balance=Decimal(1),
                equity=Decimal(1),
                margin_used=Decimal(0),
                margin_available=Decimal(1),
                as_of=datetime(2026, 1, 15, 12, 0),
            )

        with pytest.raises(DomainError, match="naive"):
            await database.run(write)


class TestEnumsComeBackAsEnums:
    async def test_a_direction_is_an_enum_not_a_string(
        self, database: Database
    ) -> None:
        """Every comparison in this system is ``is Direction.LONG``. Against a
        bare string that is silently False, which reads as "no long positions"
        rather than as an error."""
        held = Position(
            position_id="p1",
            instrument=EURUSD,
            direction=Direction.LONG,
            quantity=Decimal(10_000),
            entry_price=Decimal("1.10000"),
            opened_at=NOW,
        )
        await database.run(
            lambda: PositionRepository().add(position_to_row(held, engine="forex"))
        )
        row = await database.run(lambda: PositionRepository().get("p1"))
        assert row is not None
        assert row.direction is Direction.LONG

    async def test_exposure_nets_by_direction(self, database: Database) -> None:
        """Which only works because the direction survives as an enum with a
        sign; a string has neither."""

        def write() -> None:
            for index, direction in enumerate((Direction.LONG, Direction.SHORT)):
                PositionRepository().add(
                    position_to_row(
                        Position(
                            position_id=f"p{index}",
                            instrument=EURUSD,
                            direction=direction,
                            quantity=Decimal(10_000),
                            entry_price=Decimal("1.10000"),
                            opened_at=NOW,
                        ),
                        engine="forex",
                    )
                )

        await database.run(write)
        exposure = await database.run(
            lambda: PositionRepository().exposure_by_symbol("forex")
        )
        assert exposure == {"EUR_USD": Decimal(0)}


class TestBarStorage:
    async def test_an_overlapping_backfill_updates_rather_than_duplicating(
        self, database: Database
    ) -> None:
        """The safe way to fetch is to re-request bars you already have. A
        duplicate double-counts in every indicator that reads it."""

        def write() -> None:
            repository = BarRepository()
            repository.upsert("EUR_USD", [bar("1.10000"), bar("1.10100", index=1)])
            repository.upsert("EUR_USD", [bar("1.10100", index=1), bar("1.10200", index=2)])

        await database.run(write)
        count = await database.run(
            lambda: BarRepository().count("EUR_USD", Timeframe.H1)
        )
        assert count == 3

    async def test_a_revised_candle_replaces_the_stored_one(
        self, database: Database
    ) -> None:
        """Brokers revise recent candles as late ticks arrive, and the newer
        version is the right one."""

        def write() -> None:
            repository = BarRepository()
            repository.upsert("EUR_USD", [bar("1.10000")])
            repository.upsert("EUR_USD", [bar("1.10500")])

        await database.run(write)
        series = await database.run(
            lambda: BarRepository().recent("EUR_USD", Timeframe.H1, 5)
        )
        assert len(series) == 1
        assert series.last.open == Decimal("1.10500")

    async def test_recent_returns_bars_oldest_first(
        self, database: Database
    ) -> None:
        """Fetched newest-first for the limit, then reversed. A series in the
        wrong order silently inverts every indicator computed from it."""
        await database.run(
            lambda: BarRepository().upsert(
                "EUR_USD", [bar("1.10000"), bar("1.10100", index=1), bar("1.10200", index=2)]
            )
        )
        series = await database.run(
            lambda: BarRepository().recent("EUR_USD", Timeframe.H1, 2)
        )
        assert [b.open for b in series] == [Decimal("1.10100"), Decimal("1.10200")]

    async def test_history_is_half_open_so_windows_tile(
        self, database: Database
    ) -> None:
        """An inclusive end double-counts the boundary bar in whichever window
        is fetched second."""
        await database.run(
            lambda: BarRepository().upsert(
                "EUR_USD", [bar("1.1", index=i) for i in range(4)]
            )
        )
        first = await database.run(
            lambda: BarRepository().history(
                "EUR_USD", Timeframe.H1, NOW, NOW + timedelta(hours=2)
            )
        )
        second = await database.run(
            lambda: BarRepository().history(
                "EUR_USD", Timeframe.H1, NOW + timedelta(hours=2), NOW + timedelta(hours=4)
            )
        )
        assert len(first) == 2
        assert len(second) == 2
        assert not {b.timestamp for b in first} & {b.timestamp for b in second}

    async def test_latest_timestamp_tells_a_backfill_where_to_resume(
        self, database: Database
    ) -> None:
        await database.run(
            lambda: BarRepository().upsert(
                "EUR_USD", [bar("1.1", index=i) for i in range(3)]
            )
        )
        latest = await database.run(
            lambda: BarRepository().latest_timestamp("EUR_USD", Timeframe.H1)
        )
        assert latest == NOW + Timeframe.H1.duration * 2

    async def test_timeframes_do_not_collide(self, database: Database) -> None:
        """The composite key includes the timeframe. Without it an H1 and an H4
        bar at the same instant overwrite each other."""

        def write() -> None:
            repository = BarRepository()
            repository.upsert("EUR_USD", [bar("1.10000")])
            hourly = bar("1.20000")
            four = Bar(
                timestamp=hourly.timestamp,
                timeframe=Timeframe.H4,
                open=Decimal("1.20000"),
                high=Decimal("1.21000"),
                low=Decimal("1.19000"),
                close=Decimal("1.20000"),
                volume=Decimal(1),
            )
            repository.upsert("EUR_USD", [four])

        await database.run(write)
        assert await database.run(
            lambda: BarRepository().count("EUR_USD", Timeframe.H1)
        ) == 1
        assert await database.run(
            lambda: BarRepository().count("EUR_USD", Timeframe.H4)
        ) == 1


class TestIdempotency:
    def _order(self, client_id: str) -> OrderRow:
        return OrderRow(
            client_order_id=client_id,
            engine="forex",
            symbol="EUR_USD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.GTC,
            quantity=Decimal(10_000),
            status=OrderStatus.SUBMITTED,
            submitted_at=NOW,
        )

    async def test_the_same_client_order_id_cannot_be_written_twice(
        self, database: Database
    ) -> None:
        """The system's idempotency guarantee. Without it a network blip becomes
        two positions."""
        from django.db.utils import IntegrityError

        await database.run(lambda: OrderRepository().add(self._order("abc")))
        with pytest.raises(IntegrityError):
            await database.run(lambda: OrderRepository().add(self._order("abc")))

    async def test_an_order_can_be_found_by_its_client_id_after_a_timeout(
        self, database: Database
    ) -> None:
        """The question asked after a submission times out: did we record it."""
        await database.run(lambda: OrderRepository().add(self._order("xyz")))
        found = await database.run(
            lambda: OrderRepository().by_client_id("xyz")
        )
        assert found is not None
        assert found.quantity == Decimal(10_000)

    async def test_an_unknown_client_id_is_none_not_an_error(
        self, database: Database
    ) -> None:
        assert await database.run(
            lambda: OrderRepository().by_client_id("never-sent")
        ) is None


class TestDomainRoundTrips:
    async def test_a_position_rebuilds_with_its_instrument_and_money(
        self, database: Database
    ) -> None:
        held = Position(
            position_id="p1",
            instrument=EURUSD,
            direction=Direction.SHORT,
            quantity=Decimal(25_000),
            entry_price=Decimal("1.10500"),
            opened_at=NOW,
            stop_loss=Decimal("1.11000"),
            initial_risk=Money(Decimal("125.00"), "USD"),
            strategy="breakout",
        )
        await database.run(
            lambda: PositionRepository().add(position_to_row(held, engine="forex"))
        )
        row = await database.run(lambda: PositionRepository().get("p1"))
        assert row is not None
        rebuilt = row_to_position(row, REGISTRY)
        assert rebuilt.instrument is EURUSD
        assert rebuilt.initial_risk == Money(Decimal("125.00"), "USD")
        assert rebuilt.direction is Direction.SHORT

    async def test_an_instrument_survives_the_universe_refresh(
        self, database: Database
    ) -> None:
        await database.run(
            lambda: InstrumentRepository().upsert([EURUSD, BTC], now=NOW)
        )
        found = await database.run(lambda: InstrumentRepository().get("BTC_USD"))
        assert found is not None
        assert found.quantity_step == BTC.quantity_step

    async def test_a_ticker_dropped_from_the_universe_is_deactivated_not_deleted(
        self, database: Database
    ) -> None:
        """A delisted ticker still appears in the trade history, and a dangling
        reference turns that history into an error page."""

        def write() -> int:
            repository = InstrumentRepository()
            repository.upsert([EURUSD, BTC], now=NOW)
            return repository.deactivate_missing(["EUR_USD"])

        assert await database.run(write) == 1
        active = await database.run(lambda: InstrumentRepository().active())
        assert [i.symbol for i in active] == ["EUR_USD"]
        assert await database.run(
            lambda: InstrumentRepository().get("BTC_USD")
        ) is not None


class TestEngineState:
    async def test_the_peak_equity_mark_only_ever_rises(
        self, database: Database
    ) -> None:
        """An engine that re-seeds its peak from current equity believes it is
        at a new high, which disarms the drawdown breaker at exactly the moment
        a crash caused the restart."""

        def write() -> Decimal:
            repository = EngineStateRepository()
            repository.record_peak_equity("forex", Decimal(120_000), "USD")
            return repository.record_peak_equity("forex", Decimal(90_000), "USD")

        assert await database.run(write) == Decimal(120_000)

    async def test_the_mark_survives_a_restart(self, database: Database) -> None:
        await database.run(
            lambda: EngineStateRepository().record_peak_equity(
                "forex", Decimal(250_000), "USD"
            )
        )
        state = await database.run(lambda: EngineStateRepository().get("forex"))
        assert state is not None
        assert state.peak_equity == Decimal(250_000)

    async def test_the_daily_counters_roll_on_the_venue_date(
        self, database: Database
    ) -> None:
        """A daily loss limit that resets at UTC midnight resets in the middle
        of the New York session, handing a losing day a second allowance."""

        def write() -> tuple[bool, bool]:
            repository = EngineStateRepository()
            repository.roll_trading_day("forex", "2026-01-15")
            repository.record_closed_trade(
                "forex", realised_pnl=Decimal(-500), is_loss=True
            )
            same = repository.roll_trading_day("forex", "2026-01-15")
            rolled = repository.roll_trading_day("forex", "2026-01-16")
            return same, rolled

        same, rolled = await database.run(write)
        assert not same
        assert rolled
        state = await database.run(lambda: EngineStateRepository().get("forex"))
        assert state is not None
        assert state.day_realised_pnl == Decimal(0)

    async def test_the_risk_counters_are_written(
        self, database: Database
    ) -> None:
        """These are read on every cycle by the daily-loss limit and the
        consecutive-loss throttle."""

        def write() -> None:
            repository = EngineStateRepository()
            repository.record_closed_trade("forex", realised_pnl=Decimal(-200), is_loss=True)
            repository.record_closed_trade("forex", realised_pnl=Decimal(-300), is_loss=True)

        await database.run(write)
        state = await database.run(lambda: EngineStateRepository().get("forex"))
        assert state is not None
        assert state.day_realised_pnl == Decimal(-500)
        assert state.consecutive_losses == 2

    async def test_a_halt_reason_is_cleared_when_the_engine_leaves_halted(
        self, database: Database
    ) -> None:
        """A stale reason on a running engine is worse than none: it is read as
        current."""

        def write() -> None:
            repository = EngineStateRepository()
            repository.set_status("forex", EngineStatus.HALTED, reason="broker down")
            repository.set_status("forex", EngineStatus.RUNNING)

        await database.run(write)
        state = await database.run(lambda: EngineStateRepository().get("forex"))
        assert state is not None
        assert state.halted_reason == ""


class TestCommandQueue:
    def _command(self, **kwargs: object) -> CommandRow:
        return CommandRow(kind=CommandKind.PAUSE_ENGINE, engine="forex", payload={}, **kwargs)

    async def test_only_one_worker_can_claim_a_command(
        self, database: Database
    ) -> None:
        """A "close all positions" executed twice is not idempotent."""
        row = await database.run(
            lambda: CommandRepository().enqueue(self._command())
        )

        await database.run(
            lambda: CommandRepository().claim(row.id, worker="first", now=NOW)
        )
        with pytest.raises(ConcurrencyError):
            await database.run(
                lambda: CommandRepository().claim(row.id, worker="second", now=NOW)
            )

    async def test_a_claimed_command_records_who_took_it(
        self, database: Database
    ) -> None:
        row = await database.run(
            lambda: CommandRepository().enqueue(self._command())
        )
        claimed = await database.run(
            lambda: CommandRepository().claim(row.id, worker="trader-1", now=NOW)
        )
        assert claimed.claimed_by == "trader-1"
        assert claimed.status is CommandStatus.CLAIMED

    async def test_a_failed_command_keeps_its_error(
        self, database: Database
    ) -> None:
        row = await database.run(
            lambda: CommandRepository().enqueue(self._command())
        )
        await database.run(
            lambda: CommandRepository().complete(row.id, now=NOW, error="broker refused")
        )
        history = await database.run(lambda: CommandRepository().history())
        assert history[0].status is CommandStatus.FAILED
        assert "broker refused" in history[0].error

    async def test_an_expired_command_is_never_handed_out(
        self, database: Database
    ) -> None:
        """A "flatten everything" surfacing an hour late acts on a market the
        operator was not looking at."""
        await database.run(
            lambda: CommandRepository().enqueue(
                self._command(expires_at=NOW - timedelta(minutes=1))
            )
        )
        pending = await database.run(
            lambda: CommandRepository().pending(now=NOW)
        )
        assert pending == []

    async def test_expiring_marks_them_rather_than_hiding_them(
        self, database: Database
    ) -> None:
        await database.run(
            lambda: CommandRepository().enqueue(
                self._command(expires_at=NOW - timedelta(minutes=1))
            )
        )
        assert await database.run(
            lambda: CommandRepository().expire_stale(now=NOW)
        ) == 1
        history = await database.run(lambda: CommandRepository().history())
        assert history[0].status is CommandStatus.EXPIRED


class TestTransactions:
    async def test_a_failure_mid_unit_of_work_rolls_the_whole_write_back(
        self, database: Database
    ) -> None:
        """The reason a unit of work is a function rather than a block: a signal
        recorded as accepted with no order beside it makes the refusals — the
        half that gets read most — untrustworthy."""

        def write() -> None:
            BarRepository().upsert("EUR_USD", [bar("1.10000")])
            raise RuntimeError("something failed after the first write")

        with pytest.raises(RuntimeError):
            await database.run(write)

        assert await database.run(
            lambda: BarRepository().count("EUR_USD", Timeframe.H1)
        ) == 0


class TestAggregatesAreExact:
    async def test_realised_pnl_is_reported_per_currency(
        self, database: Database
    ) -> None:
        """Adding a JPY result to a USD one produces a figure wrong in both."""

        def write() -> None:
            repository = TradeRepository()
            for index, (currency, net) in enumerate(
                [("USD", Decimal("100.50")), ("USD", Decimal("-40.25")), ("JPY", Decimal(9000))]
            ):
                repository.add(
                    TradeRow(
                        position_id=f"p{index}",
                        engine="forex",
                        symbol="EUR_USD",
                        direction=Direction.LONG,
                        quantity=Decimal(1),
                        entry_price=Decimal(1),
                        exit_price=Decimal(1),
                        opened_at=NOW,
                        closed_at=NOW,
                        gross_pnl=net,
                        net_pnl=net,
                        currency=currency,
                        exit_reason=ExitReason.MANUAL,
                        outcome=TradeOutcome.WIN,
                    )
                )

        await database.run(write)
        totals = await database.run(lambda: TradeRepository().realised_pnl())
        assert totals == {"USD": Decimal("60.25"), "JPY": Decimal(9000)}

    async def test_the_peak_is_found_by_value_not_by_string_order(
        self, database: Database
    ) -> None:
        """Amounts are text on SQLite, where ``MAX`` would rank "9" above "10".
        This is why the repository aggregates in Python."""

        def write() -> None:
            repository = AccountRepository()
            for equity in (Decimal(9), Decimal(10), Decimal(8)):
                repository.add(
                    AccountSnapshotRow(
                        engine="forex",
                        currency="USD",
                        balance=equity,
                        equity=equity,
                        margin_used=Decimal(0),
                        margin_available=equity,
                        as_of=NOW,
                    )
                )

        await database.run(write)
        assert await database.run(
            lambda: AccountRepository().peak_equity("forex")
        ) == Decimal(10)


class TestStartupGuards:
    async def test_a_missing_schema_is_caught_before_trading_starts(
        self, tmp_path_factory: pytest.TempPathFactory, _django_schema: str
    ) -> None:
        """A trader that starts, connects, evaluates a market and *then* fails
        to record what it did has already taken the risk it cannot account for."""
        from asgiref.sync import sync_to_async
        from django.db import connections

        empty = tmp_path_factory.mktemp("empty") / "unmigrated.db"
        # Repointing closes the live connection, which Django refuses from an
        # async context — correctly, so the construction goes to a thread.
        database = await sync_to_async(Database)(f"sqlite+aiosqlite:///{empty}")
        try:
            with pytest.raises(SchemaOutOfDateError, match="init-db"):
                await require_schema(database)
        finally:
            # Repointing is process-global, so this test has to put it back or
            # every test after it runs against an empty database. The tidier
            # alternative would be a fixture; the reason there is not one is that
            # this is the only test that repoints, and hiding that in a fixture
            # would hide the constraint too.
            await sync_to_async(Database)(f"sqlite+aiosqlite:///{_django_schema}")
            await sync_to_async(connections.close_all)()

    async def test_a_migrated_schema_passes(self, database: Database) -> None:
        await require_schema(database)

    async def test_ping_reports_rather_than_raises(
        self, database: Database
    ) -> None:
        """A health check that raises cannot report anything."""
        assert await database.ping() is True

    async def test_the_repr_does_not_leak_the_password(self) -> None:
        """Connection strings travel further than anyone expects — into logs,
        into tickets, into screenshots."""
        database = Database.__new__(Database)
        database.url = "postgresql+asyncpg://apex:hunter2@localhost/apex"
        assert "hunter2" not in repr(database)


class TestForeignKeys:
    async def test_foreign_keys_are_actually_enforced(
        self, database: Database
    ) -> None:
        """SQLite disables them by default, which makes every constraint in the
        schema decorative under test — including the ones a migration relies on."""
        from django.db.utils import IntegrityError

        def write() -> None:
            CommandRepository().enqueue(
                CommandRow(
                    kind=CommandKind.PAUSE_ENGINE,
                    engine="forex",
                    payload={},
                    requested_by_id="no-such-user",
                )
            )

        with pytest.raises(IntegrityError):
            await database.run(write)

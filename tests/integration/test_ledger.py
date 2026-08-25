"""Tests for the execution ledger.

Three things depended on this and none of them worked: two risk breakers had no
source, downtime was unrecoverable, and there was no performance record. The
tests are grouped by which of the three they defend.

Idempotence gets its own class because it is the property everything else rests
on — fills are re-fetched from an overlapping window on every cycle, so if the
second sighting of an execution produced a second trade, the daily P&L would
drift further from the truth the more reliably the loop ran.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from apex.adapters.rates import FixedRates
from apex.application.ledger import TradeLedger
from apex.domain.instrument import default_registry
from apex.domain.money import Money
from apex.domain.order import Fill, Position
from apex.domain.types import Direction, ExitReason, OrderSide
from apex.infra.clock import SimulatedClock
from apex.storage.database import Database
from apex.storage.mappers import position_to_row
from apex.storage.models import FillRow, PositionRow, TradeRow
from apex.storage.repositories import (
    EngineStateRepository,
    FillRepository,
    NotificationRepository,
    PositionRepository,
    TradeRepository,
)

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
USDJPY = REGISTRY.get("USD_JPY")
NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


class StubBroker:
    """A broker that reports whatever fills it was given.

    Records the ``moment`` it was asked from, which is how the watermark and the
    re-fetch overlap are asserted.
    """

    name = "stub"

    def __init__(self, fills: list[Fill] | None = None) -> None:
        self.fills = fills or []
        self.asked_from: list[datetime] = []

    async def fills_since(self, moment: datetime) -> list[Fill]:
        self.asked_from.append(moment)
        return list(self.fills)


def fill(
    *,
    price: str = "1.10500",
    quantity: str = "10000",
    side: OrderSide = OrderSide.SELL,
    at: datetime = NOW,
    fill_id: str = "deal-1",
    instrument: object = EURUSD,
    commission: Money | None = None,
) -> Fill:
    return Fill(
        order_id=fill_id,
        client_order_id=f"client-{fill_id}",
        instrument=instrument,  # type: ignore[arg-type]
        side=side,
        quantity=Decimal(quantity),
        price=Decimal(price),
        timestamp=at,
        commission=commission,
        broker_trade_id=fill_id,
    )


def position(
    *,
    entry: str = "1.10000",
    quantity: str = "10000",
    direction: Direction = Direction.LONG,
    stop: str | None = None,
    target: str | None = None,
    instrument: object = EURUSD,
    position_id: str = "pos-1",
    broker_position_id: str = "deal-1",
) -> Position:
    return Position(
        position_id=position_id,
        instrument=instrument,  # type: ignore[arg-type]
        direction=direction,
        quantity=Decimal(quantity),
        entry_price=Decimal(entry),
        opened_at=NOW - timedelta(hours=4),
        stop_loss=None if stop is None else Decimal(stop),
        take_profit=None if target is None else Decimal(target),
        strategy="trend_pullback",
        broker_position_id=broker_position_id,
    )


def ledger(database: Database, *, rates: FixedRates | None = None) -> TradeLedger:
    return TradeLedger(
        database=database,
        clock=SimulatedClock(NOW),
        engine="forex",
        registry=REGISTRY,
        rates=rates or FixedRates(),
        account_currency="USD",
    )


async def store(database: Database, held: Position) -> None:
    await database.run(lambda: PositionRepository().add(position_to_row(held, engine="forex")))


class TestThePerformanceRecord:
    async def test_a_closing_fill_writes_a_trade(self, database: Database) -> None:
        """The trades table was never written outside backtests, so every
        statistic the report can compute had nothing to compute from."""
        await store(database, position())
        result = await ledger(database).record(StubBroker([fill()]))

        assert result.trades_closed == 1
        trades = await database.run(lambda: TradeRepository().recent(engine="forex"))
        assert len(trades) == 1
        assert trades[0].symbol == "EUR_USD"
        assert trades[0].entry_price == Decimal("1.10000")
        assert trades[0].exit_price == Decimal("1.10500")
        # 50 pips on 10,000 units of a USD-quoted pair.
        assert trades[0].gross_pnl == Decimal("50.00000000")

    async def test_the_position_is_closed_not_left_looking_open(
        self, database: Database
    ) -> None:
        """Persistence only ever updated positions that were still open, so a
        closed one's row sat there looking held indefinitely."""
        await store(database, position())
        await ledger(database).record(StubBroker([fill()]))

        still_open = await database.run(lambda: PositionRepository().open_positions("forex"))
        assert still_open == []

    async def test_costs_stay_in_their_own_field(self, database: Database) -> None:
        """Folding commission into P&L is how a strategy that pays more in fees
        than it earns in edge looks profitable."""
        await store(database, position())
        await ledger(database).record(
            StubBroker([fill(commission=Money(Decimal("2.50"), "USD"))])
        )
        trades = await database.run(lambda: TradeRepository().recent(engine="forex"))
        assert trades[0].gross_pnl == Decimal("50.00000000")
        assert trades[0].commission == Decimal("2.50")
        assert trades[0].net_pnl == Decimal("47.50")

    async def test_a_short_makes_money_when_price_falls(self, database: Database) -> None:
        """The sign convention, which is worth an explicit test: getting it
        backwards records every winner as a loser and still balances."""
        await store(database, position(direction=Direction.SHORT))
        await ledger(database).record(
            StubBroker([fill(side=OrderSide.BUY, price="1.09500")])
        )
        trades = await database.run(lambda: TradeRepository().recent(engine="forex"))
        assert trades[0].gross_pnl == Decimal("50.00000000")

    async def test_a_partial_close_reduces_rather_than_closes(
        self, database: Database
    ) -> None:
        """Closing the whole row on a partial fill would leave the remainder
        unmanaged and invisible to every later risk check."""
        await store(database, position(quantity="10000"))
        await ledger(database).record(StubBroker([fill(quantity="4000")]))

        def _work() -> tuple[list[PositionRow], list[TradeRow]]:
            return (
                list(PositionRepository().open_positions("forex")),
                list(TradeRepository().recent(engine="forex")),
            )

        still_open, trades = await database.run(_work)
        assert len(still_open) == 1
        assert still_open[0].quantity == Decimal(6000)
        assert trades[0].quantity == Decimal(4000)


class TestIdempotence:
    async def test_the_same_fill_twice_produces_one_trade(
        self, database: Database
    ) -> None:
        """The property everything rests on. Fills are re-fetched from an
        overlapping window every cycle, so a second sighting that produced a
        second trade would make the daily P&L drift further from the truth the
        more reliably the loop ran."""
        await store(database, position())
        broker = StubBroker([fill()])
        book = ledger(database)

        await book.record(broker)
        second = await book.record(broker)

        assert second.trades_closed == 0
        def _work() -> tuple[list[TradeRow], list[FillRow]]:
            return (
                list(TradeRepository().recent(engine="forex")),
                list(FillRepository().recent(engine="forex")),
            )

        trades, fills = await database.run(_work)
        assert len(trades) == 1
        assert len(fills) == 1

    async def test_a_duplicate_inside_one_batch_is_collapsed(
        self, database: Database
    ) -> None:
        """A venue that reports the same deal twice in one response must not
        cost the transaction — the database would catch it, but only after
        everything else in the pass was lost."""
        await store(database, position())
        result = await ledger(database).record(StubBroker([fill(), fill()]))
        assert result.fills_recorded == 1

    async def test_the_next_fetch_starts_from_the_last_fill_less_the_overlap(
        self, database: Database
    ) -> None:
        """A window that starts exactly at the watermark loses anything the
        venue timestamps during the request itself."""
        from apex.application.ledger import REFETCH_OVERLAP

        await store(database, position())
        broker = StubBroker([fill()])
        book = ledger(database)
        await book.record(broker)
        await book.record(broker)

        assert broker.asked_from[1] == NOW - REFETCH_OVERLAP

    async def test_the_first_fetch_is_bounded(self, database: Database) -> None:
        """Not the epoch. A first connection to an account with history would
        pull years of executions belonging to whoever traded it before."""
        broker = StubBroker([])
        await ledger(database).record(broker)
        assert broker.asked_from[0] > NOW - timedelta(days=3)


class TestTheRiskCounters:
    async def _state(self, database: Database) -> object:
        return await database.run(lambda: EngineStateRepository().get("forex"))
    async def test_a_loss_moves_the_daily_total(self, database: Database) -> None:
        """The write that arms the daily loss limit. It was read on every cycle
        and never written, so it was zero forever and the breaker could not
        fire."""
        await store(database, position())
        await ledger(database).record(StubBroker([fill(price="1.09000")]))

        state = await self._state(database)
        assert state.day_realised_pnl == Decimal("-100.00000000")  # type: ignore[attr-defined]

    async def test_losses_in_a_row_are_counted(self, database: Database) -> None:
        await store(database, position(position_id="p1"))
        await store(database, position(position_id="p2", instrument=USDJPY))
        book = ledger(database, rates=FixedRates({("JPY", "USD"): Decimal("0.0064")}))

        await book.record(StubBroker([fill(price="1.09000", fill_id="d1")]))
        await book.record(
            StubBroker([fill(price="1.09000", fill_id="d2", instrument=USDJPY)])
        )

        state = await self._state(database)
        assert state.consecutive_losses == 2  # type: ignore[attr-defined]

    async def test_a_winner_resets_the_streak(self, database: Database) -> None:
        """Otherwise the throttle latches on and never lets go."""
        await store(database, position(position_id="p1"))
        book = ledger(database)
        await book.record(StubBroker([fill(price="1.09000", fill_id="d1")]))

        await store(database, position(position_id="p2"))
        await book.record(StubBroker([fill(price="1.11000", fill_id="d2")]))

        state = await self._state(database)
        assert state.consecutive_losses == 0  # type: ignore[attr-defined]

    async def test_a_foreign_currency_result_is_converted(
        self, database: Database
    ) -> None:
        """A JPY P&L added to a USD total unconverted is wrong by about two
        orders of magnitude."""
        await store(database, position(instrument=USDJPY, entry="150.000"))
        book = ledger(database, rates=FixedRates({("JPY", "USD"): Decimal("0.0064")}))
        await book.record(StubBroker([fill(instrument=USDJPY, price="151.000")]))

        state = await self._state(database)
        # 1.000 * 10,000 JPY at 0.0064.
        assert state.day_realised_pnl == Decimal("64.000000000000")  # type: ignore[attr-defined]

    async def test_an_unconvertible_result_is_recorded_but_not_totalled(
        self, database: Database
    ) -> None:
        """There is no default rate of 1.0 anywhere in this system, and the
        daily loss limit is the worst place to introduce one."""
        await store(database, position(instrument=USDJPY, entry="150.000"))
        await ledger(database).record(
            StubBroker([fill(instrument=USDJPY, price="149.000")])
        )

        state = await self._state(database)
        assert state.day_realised_pnl == Decimal(0)  # type: ignore[attr-defined]
        trades = await database.run(lambda: TradeRepository().recent(engine="forex"))
        assert len(trades) == 1

    async def test_the_operator_is_told_loudly(self, database: Database) -> None:
        """A daily loss limit quietly missing a currency permits more than it
        says it does."""
        await store(database, position(instrument=USDJPY, entry="150.000"))
        await ledger(database).record(
            StubBroker([fill(instrument=USDJPY, price="149.000")])
        )
        alerts = await database.run(lambda: NotificationRepository().unacknowledged_critical())
        assert alerts
        assert "cannot value" in alerts[0].title

    async def test_the_streak_still_counts_when_the_rate_is_missing(
        self, database: Database
    ) -> None:
        """Judged on the trade's own currency, so it stays correct even when the
        conversion did not."""
        await store(database, position(instrument=USDJPY, entry="150.000"))
        await ledger(database).record(
            StubBroker([fill(instrument=USDJPY, price="149.000")])
        )
        state = await self._state(database)
        assert state.consecutive_losses == 1  # type: ignore[attr-defined]


class TestExitReasons:
    async def _reason(self, database: Database, held: Position, executed: Fill) -> str:
        await store(database, held)
        await ledger(database).record(StubBroker([executed]))
        trades = await database.run(lambda: TradeRepository().recent(engine="forex"))
        return trades[0].exit_reason

    async def test_a_fill_at_the_stop_is_a_stop_loss(self, database: Database) -> None:
        reason = await self._reason(
            database, position(stop="1.09500"), fill(price="1.09500")
        )
        assert reason is ExitReason.STOP_LOSS

    async def test_a_fill_well_through_the_stop_is_a_gap(
        self, database: Database
    ) -> None:
        """The difference is real money, and the codebase refuses to average it
        away: stops filling a tick late is fine, half a percent late is not the
        strategy that was tested."""
        reason = await self._reason(
            database, position(stop="1.09500"), fill(price="1.09000")
        )
        assert reason is ExitReason.GAP_THROUGH_STOP

    async def test_a_fill_at_the_target_is_a_take_profit(
        self, database: Database
    ) -> None:
        reason = await self._reason(
            database, position(target="1.10500"), fill(price="1.10500")
        )
        assert reason is ExitReason.TAKE_PROFIT

    async def test_anything_else_is_not_guessed_at(self, database: Database) -> None:
        """A margin call and a human clicking in the terminal look identical from
        here, and claiming to know which would be an invention."""
        reason = await self._reason(database, position(), fill(price="1.10200"))
        assert reason is ExitReason.MANUAL


class TestWhatItRefusesToDo:
    async def test_a_fill_with_no_identifier_is_not_recorded(
        self, database: Database
    ) -> None:
        """There would be no deduplication key, and a synthesised one differs on
        the next fetch — producing a second copy of the fill and a second trade
        from it."""
        anonymous = Fill(
            order_id="",
            client_order_id="",
            instrument=EURUSD,
            side=OrderSide.SELL,
            quantity=Decimal(10_000),
            price=Decimal("1.10500"),
            timestamp=NOW,
        )
        await store(database, position())
        result = await ledger(database).record(StubBroker([anonymous]))
        assert result.fills_recorded == 0

    async def test_an_unmatched_fill_is_still_recorded(
        self, database: Database
    ) -> None:
        """Discarding it would delete the only evidence that something happened
        on the account. An opening fill looks exactly like this."""
        result = await ledger(database).record(StubBroker([fill(side=OrderSide.BUY)]))

        assert result.fills_recorded == 1
        assert result.trades_closed == 0
        assert result.unmatched
        rows = await database.run(lambda: FillRepository().recent(engine="forex"))
        assert rows[0].position_id is None

    async def test_a_fill_on_a_symbol_we_do_not_hold_closes_nothing(
        self, database: Database
    ) -> None:
        await store(database, position(instrument=EURUSD))
        result = await ledger(database).record(
            StubBroker([fill(instrument=USDJPY, price="150.000")])
        )
        assert result.trades_closed == 0
        still_open = await database.run(lambda: PositionRepository().open_positions("forex"))
        assert len(still_open) == 1


class TestMatching:
    async def test_the_broker_position_id_wins_over_the_symbol(
        self, database: Database
    ) -> None:
        """A hedging account can hold two positions in one symbol, and matching
        on symbol alone pairs the wrong ones together."""
        await store(database, position(position_id="wrong"))
        def _work() -> None:
            row = position_to_row(position(position_id="right"), engine="forex")
            row.broker_position_id = "deal-9"
            PositionRepository().add(row)

        await database.run(_work)
        await ledger(database).record(StubBroker([fill(fill_id="deal-9")]))

        still_open = await database.run(lambda: PositionRepository().open_positions("forex"))
        assert [row.id for row in still_open] == ["wrong"]

    async def test_a_buy_does_not_close_a_long(self, database: Database) -> None:
        """It adds to it. Treating every fill on a symbol as a close would
        record a trade that never happened and free risk that is still at
        stake."""
        await store(database, position(direction=Direction.LONG))
        result = await ledger(database).record(
            StubBroker([fill(side=OrderSide.BUY, fill_id="other")])
        )
        assert result.trades_closed == 0


class TestAgainstTheRealSimulatedBroker:
    """The one broker that can actually be run here.

    Every other test in this file stubs the fill stream, which proves the ledger
    interprets fills correctly and proves nothing about whether real fills look
    the way it assumes. The simulated broker is a real implementation of the
    port, so driving it end to end is the closest available check that the
    assumptions hold — in particular that its fills carry an identifier at all,
    without which nothing here records anything.
    """

    def _broker(self, clock: SimulatedClock) -> object:
        from apex.adapters.brokers.simulated import SimulatedBroker

        return SimulatedBroker(
            REGISTRY, clock, starting_balance=Money(Decimal(100_000), "USD")
        )

    def _bar(self, price: str, *, index: int) -> object:
        from apex.domain.bar import Bar
        from apex.domain.types import Timeframe

        value = Decimal(price)
        return Bar(
            timestamp=NOW + Timeframe.H1.duration * index,
            timeframe=Timeframe.H1,
            open=value,
            high=value + Decimal("0.00200"),
            low=value - Decimal("0.00200"),
            close=value,
            volume=Decimal(1000),
        )

    async def _traded(self, clock: SimulatedClock) -> object:
        """Open a position through the broker and let it fill on the next bar."""
        from apex.domain.order import OrderRequest
        from apex.domain.types import OrderSide, OrderType

        broker = self._broker(clock)
        broker.on_bar(EURUSD, self._bar("1.10000", index=0))  # type: ignore[attr-defined]
        await broker.submit(  # type: ignore[attr-defined]
            OrderRequest(
                instrument=EURUSD,
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=Decimal(10_000),
                client_order_id="entry-1",
            )
        )
        # Market orders fill at the *next* bar's open, never at the close the
        # decision was made on.
        await clock.sleep(3600)
        broker.on_bar(EURUSD, self._bar("1.10000", index=1))  # type: ignore[attr-defined]
        return broker

    async def test_a_real_opening_fill_is_recorded_and_matches_nothing(
        self, database: Database
    ) -> None:
        """It carries an identifier — which is the assumption the whole ledger
        rests on — and it opens rather than closes, so no trade comes of it."""
        broker = await self._traded(SimulatedClock(NOW))
        result = await ledger(database).record(broker)  # type: ignore[arg-type]

        assert result.fills_recorded == 1
        assert result.trades_closed == 0

    async def test_a_real_closing_fill_produces_a_trade(
        self, database: Database
    ) -> None:
        clock = SimulatedClock(NOW)
        broker = await self._traded(clock)
        held = (await broker.positions())[0]  # type: ignore[attr-defined]
        await store(database, held)

        book = ledger(database)
        await book.record(broker)  # type: ignore[arg-type]

        await clock.sleep(3600)
        await broker.close_position(held.position_id)  # type: ignore[attr-defined]
        broker.on_bar(EURUSD, self._bar("1.10500", index=2))  # type: ignore[attr-defined]
        result = await book.record(broker)  # type: ignore[arg-type]

        assert result.trades_closed == 1

        def _read() -> tuple[list[TradeRow], list[PositionRow]]:
            return (
                list(TradeRepository().recent(engine="forex")),
                list(PositionRepository().open_positions("forex")),
            )

        trades, still_open = await database.run(_read)
        assert len(trades) == 1
        assert still_open == []


class TestOneVenueIdPerPositionNotPerExecution:
    """MT5 reports every deal on a position under that position's id.

    Observed live on 2026-08-24. A BTC position opened on 2026-08-23 and closed
    the same day produced two deals; only the opening one was ever stored. The
    close carried the same position id, the fill repository deduplicates on the
    identifier the adapter reports, and so the close was dropped in silence — no
    trade record, `day_realised_pnl` stuck at zero, and the consecutive-loss
    throttle counting nothing. The fix separates an execution's own id from the
    position it belongs to; these hold that line.
    """

    @staticmethod
    def _deal(
        *, execution: str, side: OrderSide, price: str, at: datetime
    ) -> Fill:
        """One deal as MT5 reports it: its own ticket, a shared position id."""
        return Fill(
            order_id=execution,
            client_order_id="apex-abc",
            instrument=EURUSD,
            side=side,
            quantity=Decimal("10000"),
            price=Decimal(price),
            timestamp=at,
            broker_trade_id="3123401838",   # the position — shared by both
            broker_fill_id=execution,       # the deal — unique to each
        )

    async def test_a_close_sharing_its_opens_position_id_still_writes_a_trade(
        self, database: Database
    ) -> None:
        """Fetched on separate cycles, which is how it happened live.

        The open is stored first and the close arrives hours later, so the
        deduplication that dropped it was against the *database*, not against
        its own batch. A test that hands over both at once does not reproduce
        this: the batch keeps one row and reads the other's prices through it,
        which looks almost right.
        """
        await store(
            database,
            position(position_id="3123401838", broker_position_id="3123401838"),
        )
        opening = self._deal(
            execution="3123401838",
            side=OrderSide.BUY,
            price="1.10000",
            at=NOW - timedelta(hours=4),
        )
        closing = self._deal(
            execution="3123402911", side=OrderSide.SELL, price="1.10500", at=NOW
        )
        book = ledger(database)

        await book.record(StubBroker([opening]))
        result = await book.record(StubBroker([opening, closing]))

        assert result.trades_closed == 1
        trades = await database.run(lambda: TradeRepository().recent(engine="forex"))
        assert len(trades) == 1
        assert trades[0].exit_price == Decimal("1.10500")
        assert trades[0].entry_price == Decimal("1.10000")

    async def test_both_deals_are_kept_as_evidence(self, database: Database) -> None:
        await store(
            database,
            position(position_id="3123401838", broker_position_id="3123401838"),
        )
        opening = self._deal(
            execution="3123401838",
            side=OrderSide.BUY,
            price="1.10000",
            at=NOW - timedelta(hours=4),
        )
        closing = self._deal(
            execution="3123402911", side=OrderSide.SELL, price="1.10500", at=NOW
        )

        book = ledger(database)
        await book.record(StubBroker([opening]))
        await book.record(StubBroker([opening, closing]))

        stored = await database.run(lambda: list(FillRow.objects.all()))
        assert {row.broker_fill_id for row in stored} == {"3123401838", "3123402911"}
        # Ownership survives the split: both still point at the same position.
        assert {row.broker_position_id for row in stored} == {"3123401838"}

    async def test_the_close_is_still_only_recorded_once(
        self, database: Database
    ) -> None:
        # The property everything rests on: the overlapping re-fetch sees this
        # pair again every cycle and the second sighting must cost nothing.
        await store(
            database,
            position(position_id="3123401838", broker_position_id="3123401838"),
        )
        deals = [
            self._deal(
                execution="3123401838",
                side=OrderSide.BUY,
                price="1.10000",
                at=NOW - timedelta(hours=4),
            ),
            self._deal(
                execution="3123402911", side=OrderSide.SELL, price="1.10500", at=NOW
            ),
        ]
        book = ledger(database)

        await book.record(StubBroker(deals))
        again = await book.record(StubBroker(deals))

        assert again.trades_closed == 0
        trades = await database.run(lambda: TradeRepository().recent(engine="forex"))
        assert len(trades) == 1


class TestAnOpeningDealIsNotAClose:
    """An id match is not enough when the id belongs to the position.

    Every MT5 deal carries its position's id, so the opening deal names the
    position it created. Matching on that alone books the buy that opened a long
    as the sell that closed it: a trade that never happened, and a live position
    marked closed while the venue still holds it.
    """

    @staticmethod
    def _opening_deal() -> Fill:
        return Fill(
            order_id="2573890818",
            client_order_id="apex-abc",
            instrument=EURUSD,
            side=OrderSide.BUY,          # same side as the position it opened
            quantity=Decimal("10000"),
            price=Decimal("1.10000"),
            timestamp=NOW,
            broker_trade_id="3123401838",
            broker_fill_id="2573890818",
        )

    async def test_it_does_not_close_the_position_it_opened(
        self, database: Database
    ) -> None:
        await store(
            database,
            position(position_id="3123401838", broker_position_id="3123401838"),
        )

        result = await ledger(database).record(StubBroker([self._opening_deal()]))

        assert result.trades_closed == 0
        still_open = await database.run(
            lambda: PositionRepository().open_positions("forex")
        )
        assert len(still_open) == 1

    async def test_it_is_still_recorded_as_evidence(self, database: Database) -> None:
        # Unmatched is not discarded: an execution nobody can explain is still
        # the only proof it happened.
        await store(
            database,
            position(position_id="3123401838", broker_position_id="3123401838"),
        )

        result = await ledger(database).record(StubBroker([self._opening_deal()]))

        assert result.fills_recorded == 1
        assert result.unmatched == ("2573890818",)

    async def test_two_partial_closes_do_not_collide(
        self, database: Database
    ) -> None:
        """Both report the same position id, and the trade id is a primary key.

        Keyed on the position, the second insert collided with the first inside
        the transaction that wrote them.
        """
        await store(
            database,
            position(
                position_id="3123401838",
                quantity="10000",
                broker_position_id="3123401838",
            ),
        )
        halves = [
            Fill(
                order_id=execution,
                client_order_id="apex-abc",
                instrument=EURUSD,
                side=OrderSide.SELL,
                quantity=Decimal("5000"),
                price=Decimal("1.10500"),
                timestamp=NOW,
                broker_trade_id="3123401838",
                broker_fill_id=execution,
            )
            for execution in ("2574384937", "2574384999")
        ]

        result = await ledger(database).record(StubBroker(halves))

        assert result.trades_closed == 2
        trades = await database.run(lambda: TradeRepository().recent(engine="forex"))
        assert len({trade.id for trade in trades}) == 2


class TestGrowingASmallAccount:
    """An account below its target size may still carry the minimum lot.

    Below roughly $500 the proportional size rounds under ETH's 0.10 lot and
    every signal is refused, so a small account cannot begin at all. Taking the
    minimum instead is normally the exact trade the sizing rules exist to
    prevent — the minimum is a fixed notional, so on a small account it is
    leverage. The rule is therefore judged by what a stop-out COSTS: allowed
    while that is survivable, refused when it is not.
    """

    @staticmethod
    def _decide(equity: str, cap: str | None):
        from datetime import UTC, datetime
        from decimal import Decimal

        from apex.domain.instrument import default_registry
        from apex.domain.money import Money
        from apex.domain.risk import RiskLimits, RiskManager, RiskState
        from apex.domain.signal import Score, ScoreComponent, Signal
        from apex.domain.types import Direction, Timeframe

        eth = default_registry().get("ETH_USD")
        eth = replace(eth, min_quantity=Decimal("0.10"), quantity_step=Decimal("0.010"))
        now = datetime(2026, 8, 25, tzinfo=UTC)
        signal = Signal(
            instrument=eth,
            direction=Direction.LONG,
            strategy="regime_trend",
            timeframe=Timeframe.H1,
            created_at=now,
            entry=Decimal("2483"),
            stop_loss=Decimal("1875"),
            score=Score.of(ScoreComponent("evidence", 90.0, 100.0)),
        )
        limits = RiskLimits(
            target_exposure=Decimal("0.5"),
            min_score=0,
            min_reward_risk=Decimal("0.1"),
            minimum_lot_risk_cap=None if cap is None else Decimal(cap),
        )
        amount = Money(Decimal(equity), "USD")
        state = RiskState(
            equity=amount,
            peak_equity=amount,
            day_start_equity=amount,
            day_realised_pnl=Money(Decimal(0), "USD"),
        )
        return RiskManager(limits).evaluate(signal, state)

    def test_an_account_too_small_for_its_target_takes_the_minimum(self) -> None:
        from decimal import Decimal

        decision = self._decide("300", "0.30")

        assert decision.approved
        assert decision.quantity == Decimal("0.10")

    def test_it_refuses_once_a_stop_would_take_the_account(self) -> None:
        # $100 of equity against a $60 stop. The refusal is the feature.
        from apex.domain.risk import VetoReason

        decision = self._decide("100", "0.30")

        assert not decision.approved
        assert decision.reason is VetoReason.SIZE_BELOW_MINIMUM

    def test_a_larger_account_is_sized_normally_not_at_the_minimum(self) -> None:
        # The rule switches itself off: at $1,000 the proportional size overtakes
        # the minimum lot and nothing has to be changed for it to stop applying.
        from decimal import Decimal

        decision = self._decide("1000", "0.30")

        assert decision.approved
        assert decision.quantity == Decimal("0.200")

    def test_off_by_default_the_small_account_is_refused(self) -> None:
        assert not self._decide("300", None).approved

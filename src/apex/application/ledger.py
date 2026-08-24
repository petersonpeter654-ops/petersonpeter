"""Turning executions into a record.

The system decides things and writes down what it decided. This is the other
half: what the *venue* did, fetched from the venue, reconciled against what we
believed, and written down as history. It had been missing, and three things
depended on it:

**Two risk breakers had no source.** ``day_realised_pnl`` and
``consecutive_losses`` are reloaded from the database on every cycle and nothing
ever wrote them, so the daily-loss limit and the consecutive-loss throttle read
zero forever and could not fire. They are written here.

**Downtime was unrecoverable.** A stop that filled while the process was down
left a position we still believed in and the broker no longer held — which
reconciliation correctly reports as a discrepancy and the runner correctly turns
into a halt. Recovering the fill first turns the ordinary case (a stop hit
overnight) back into an ordinary case, and leaves the halt for the genuine
disagreements it exists for.

**There was no performance record.** The trades table was never written outside
backtests, so every statistic the report can compute had nothing to compute from.

Three rules hold here:

**Recording is idempotent.** Fills are fetched from an overlapping window every
cycle, because a boundary that is exactly right loses anything that arrives
during the fetch. The same execution therefore arrives many times and must cost
nothing after the first — enforced by a unique index, not by remembering.

**A fill is recorded even when it explains nothing.** An execution on a symbol
we do not manage, or one that matches no open position, is stored with a null
``position_id``. Discarding it would delete the only evidence that something
happened on the account.

**Nothing is converted without a rate.** A trade whose P&L cannot be expressed
in the account currency is still recorded, and the daily total is left alone
rather than moved by an unconverted number. The operator is told, loudly,
because a daily loss limit missing a currency is a limit that permits more than
it says.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Protocol, runtime_checkable

from apex.domain.instrument import InstrumentRegistry
from apex.domain.money import Money
from apex.domain.order import Fill, Position, Trade
from apex.domain.types import Direction, ExitReason, OrderSide
from apex.errors import DomainError
from apex.infra.logging import get_logger
from apex.ports.clock import Clock
from apex.ports.notifier import Severity
from apex.ports.rates import RateSource, convert
from apex.storage.database import Database
from apex.storage.mappers import fill_to_row, row_to_position, trade_to_row
from apex.storage.models import FillRow, NotificationRow, PositionRow
from apex.storage.repositories import (
    EngineStateRepository,
    FillRepository,
    NotificationRepository,
    PositionRepository,
    TradeRepository,
)

__all__ = ["FillSource", "LedgerResult", "TradeLedger"]

log = get_logger(__name__)


@runtime_checkable
class FillSource(Protocol):
    """The one thing this needs from a broker.

    Narrower than :class:`~apex.ports.broker.BrokerPort` on purpose. The ledger
    reads executions and nothing else, and a dependency that names the whole
    port would let it quietly grow the ability to submit orders — which is the
    one thing a recovery path must never do.
    """

    async def fills_since(self, moment: datetime) -> list[Fill]: ...


REFETCH_OVERLAP = timedelta(minutes=5)
"""How far back before the watermark to re-ask.

A fetch that starts exactly at the last recorded fill loses anything the venue
timestamps at or just before that instant while the request is in flight — and a
lost fill is a trade that never gets recorded and a position that reconciliation
will halt on. Re-asking is free because storage deduplicates.
"""

FIRST_RUN_LOOKBACK = timedelta(days=1)
"""How far back to look when nothing has ever been recorded.

Not the epoch: a first connection to an account with history would pull years of
executions belonging to whoever traded it before, and record trades against
positions this system never opened. Not zero either, or a first start immediately
after a crash recovers nothing.
"""


@dataclass(slots=True)
class LedgerResult:
    """What one recording pass found."""

    fills_recorded: int = 0
    trades_closed: int = 0
    positions_closed: tuple[str, ...] = field(default_factory=tuple)
    unmatched: tuple[str, ...] = field(default_factory=tuple)
    """Fills that matched no position we manage. Not an error — an opening fill
    looks exactly like this — but a persistent stream of them means someone else
    is trading the account."""

    def __str__(self) -> str:
        return (
            f"{self.fills_recorded} fills recorded, {self.trades_closed} trades closed"
        )


class TradeLedger:
    """Drains executions from a broker and turns them into history.

    Args:
        database: Where fills, trades and positions live.
        clock: The clock everything shares.
        engine: Which engine's book this is.
        registry: Contract specifications, for rebuilding positions from rows.
        rates: Converts a trade's P&L into the account currency.
        account_currency: What the daily totals are denominated in.
    """

    def __init__(
        self,
        *,
        database: Database,
        clock: Clock,
        engine: str,
        registry: InstrumentRegistry,
        rates: RateSource,
        account_currency: str = "USD",
    ) -> None:
        self.database = database
        self.clock = clock
        self.engine = engine
        self.registry = registry
        self.rates = rates
        self.account_currency = account_currency.strip().upper()
        self._log = log.bind(engine=engine)

    async def record(self, broker: FillSource) -> LedgerResult:
        """Fetch, store and interpret everything that has executed.

        One transaction for the whole pass. A crash between storing a fill and
        closing the position it closed would leave the fill looking processed
        while the position stayed open forever — the fill's uniqueness key means
        it is never offered again.
        """
        since = await self._since()
        # The fetch is the only await in this method, and it happens *outside*
        # the unit of work below. Network latency inside a transaction is how a
        # database lock is held for a broker's timeout.
        fills = await broker.fills_since(since - REFETCH_OVERLAP)
        if not fills:
            return LedgerResult()

        result = await self.database.run(lambda: self._store(fills))

        if result.trades_closed:
            self._log.info(
                "trades_recovered",
                trades=result.trades_closed,
                positions=list(result.positions_closed),
            )
        return result

    # ── Internals ───────────────────────────────────────────────────────────

    def _store(self, fills: list[Fill]) -> LedgerResult:
        """One unit of work: record the fills, then interpret them.

        Synchronous and indivisible. A crash between storing a fill and closing
        the position it closed would leave the fill looking processed while the
        position stayed open forever — the fill's uniqueness key means it is
        never offered again.
        """
        rows = [
            fill_to_row(fill, engine=self.engine)
            for fill in fills
            if self._is_identifiable(fill)
        ]
        new_rows = FillRepository().record(rows)
        if not new_rows:
            return LedgerResult()

        by_key = {
            (row.broker_fill_id, row.symbol): fill
            for row, fill in zip(rows, _identifiable(fills), strict=True)
        }
        result = LedgerResult(fills_recorded=len(new_rows))
        self._apply(
            positions=PositionRepository(),
            trades=TradeRepository(),
            state=EngineStateRepository(),
            notifications=NotificationRepository(),
            rows=new_rows,
            by_key=by_key,
            result=result,
        )
        return result

    async def _since(self) -> datetime:
        """Where to start asking from.

        The last fill recorded for this engine, or a bounded window when there
        has never been one. Never the last *cycle* time: a cycle can run and
        record nothing, and using it would skip fills that arrived while the
        engine was between ticks.
        """
        latest = await self.database.run(
            lambda: FillRepository().latest_timestamp(self.engine)
        )
        if latest is not None:
            return latest
        return self.clock.now() - FIRST_RUN_LOOKBACK

    @staticmethod
    def _is_identifiable(fill: Fill) -> bool:
        """Whether the venue gave this fill any stable identifier.

        Without one there is no deduplication key, and a synthesised key would
        differ on the next fetch — producing a second copy of the fill and a
        second trade from it. Refusing to record is the lesser failure, and it is
        logged rather than silent.
        """
        if (
            fill.broker_fill_id
            or fill.order_id
            or fill.client_order_id
            or fill.broker_trade_id
        ):
            return True
        log.warning(
            "fill_without_identifier",
            symbol=fill.instrument.symbol,
            at=fill.timestamp.isoformat(),
            detail="cannot be deduplicated, so it is not recorded",
        )
        return False

    def _apply(
        self,
        *,
        positions: PositionRepository,
        trades: TradeRepository,
        state: EngineStateRepository,
        notifications: NotificationRepository,
        rows: list[FillRow],
        by_key: dict[tuple[str, str], Fill],
        result: LedgerResult,
    ) -> None:
        """Match each new fill against an open position and close what it closes."""
        open_rows = positions.open_positions(self.engine)
        by_id = {row.id: row for row in open_rows}
        unmatched: list[str] = []
        closed: list[str] = []

        for row in sorted(rows, key=lambda item: item.executed_at):
            fill = by_key.get((row.broker_fill_id, row.symbol))
            if fill is None:  # pragma: no cover - the mapping is built from rows
                continue
            target = self._match(row, by_id.values())
            if target is None:
                unmatched.append(row.broker_fill_id)
                continue

            row.position_id = target.id
            position = row_to_position(target, self.registry)
            closing = min(fill.quantity, position.quantity)
            trade = self._trade(position, fill, quantity=closing)

            trades.add(trade_to_row(trade, engine=self.engine))
            result.trades_closed += 1

            realised, unconverted = self._in_account_currency(trade)
            state.record_closed_trade(
                self.engine,
                realised_pnl=realised,
                is_loss=trade.net_pnl.amount < 0,
            )
            if unconverted is not None:
                notifications.add(
                    NotificationRow(
                        severity=Severity.CRITICAL,
                        title=f"{self.engine} cannot value a closed trade",
                        body=unconverted,
                        engine=self.engine,
                        occurred_at=self.clock.now(),
                        context={"symbol": row.symbol},
                    )
                )

            if closing >= position.quantity:
                positions.close(target.id, closed_at=fill.timestamp)
                del by_id[target.id]
                closed.append(target.id)
            else:
                # A partial close leaves a smaller position, not a closed one.
                # Overwriting the quantity is what keeps every later risk check
                # sized against what is actually held.
                #
                # Saved explicitly. SQLAlchemy flushed a mutated instance on the
                # way out of the session; Django does not, and the assignment
                # alone would leave the database holding the original size while
                # every reading of it in this process looked correct.
                target.quantity = position.quantity - closing
                target.save(update_fields=["quantity"])

        result.unmatched = tuple(unmatched)
        result.positions_closed = tuple(closed)

    def _match(
        self, row: FillRow, candidates: Iterable[PositionRow]
    ) -> PositionRow | None:
        """Find the position a fill closes, or ``None`` if it opens one.

        Broker position id first, because it is the only key that survives an
        account holding two positions in one symbol. Symbol and opposing side
        second — a sell closes a long — which is all a venue that reports
        neither leaves to work with.

        **The id match still has to agree on the symbol.** An id that matches a
        position in a different instrument is a contradiction, not a match: one
        of the two records is wrong about what that id refers to, and trusting
        the id would book a trade against an instrument that never traded. Left
        unmatched, the fill is still recorded and the position still disagrees
        with the broker — which reconciliation halts on a moment later, and a
        halt is the right outcome for a contradiction nobody can resolve here.

        **And on the side.** Every deal on an MT5 position carries that
        position's id, the opening one included, so an id match alone will
        happily hand back the position a fill *opened* — and booking that as a
        close writes a trade that never happened, from a buy, against the
        position it created. A fill on the same side as the position it names is
        an addition to it, and this returns nothing rather than pretending
        otherwise.
        """
        rows = list(candidates)
        opposing = Direction.SHORT if row.side is OrderSide.BUY else Direction.LONG
        if row.broker_position_id:
            for candidate in rows:
                if (
                    candidate.broker_position_id == row.broker_position_id
                    and candidate.symbol == row.symbol
                    and candidate.direction is opposing
                ):
                    return candidate
        for candidate in rows:
            if candidate.symbol == row.symbol and candidate.direction is opposing:
                return candidate
        return None

    def _trade(self, position: Position, fill: Fill, *, quantity: Decimal) -> Trade:
        """Build the closed trade a fill produced.

        P&L is computed from the two prices rather than taken from the venue,
        because most venues do not report it per deal and the ones that do report
        it net of costs we also record separately. Costs stay in their own
        fields: folding commission into P&L is how a strategy that pays more in
        fees than it earns in edge looks profitable.
        """
        gross = (
            (fill.price - position.entry_price)
            * quantity
            * Decimal(position.direction.sign)
        )
        currency = position.instrument.quote_currency
        return Trade(
            # Keyed on the execution, never on the position: this is a row's
            # primary key, and two partial closes of one MT5 position report the
            # same position id — so keying on that made the second one collide
            # with the first inside the transaction that wrote them both.
            trade_id=(
                f"{position.position_id}:"
                f"{fill.broker_fill_id or fill.broker_trade_id or fill.order_id}"
            ),
            position_id=position.position_id,
            instrument=position.instrument,
            direction=position.direction,
            quantity=quantity,
            entry_price=position.entry_price,
            exit_price=fill.price,
            opened_at=position.opened_at,
            closed_at=fill.timestamp,
            exit_reason=_exit_reason(position, fill),
            pnl=Money(gross, currency),
            commission=(
                None
                if fill.commission is None
                else Money(abs(fill.commission.amount), fill.commission.currency)
            ),
            initial_risk=position.initial_risk,
            strategy=position.strategy,
        )

    def _in_account_currency(self, trade: Trade) -> tuple[Decimal | None, str | None]:
        """Net P&L in the account currency, or a reason it could not be had.

        Returns ``(None, explanation)`` rather than a guess. There is no default
        rate of 1.0 anywhere in this system, and the daily loss limit is the
        worst possible place to introduce one: an unconverted JPY loss added to a
        USD balance understates the day by about two orders of magnitude, in the
        direction that keeps trading.
        """
        try:
            net = trade.net_pnl
        except DomainError as error:
            return None, (
                f"{trade.instrument.symbol} closed with costs in a currency the "
                f"P&L is not denominated in: {error}. The trade is recorded; the "
                "daily loss total does not include it."
            )
        try:
            converted = convert(net, self.account_currency, self.rates, trade.closed_at)
        except DomainError as error:
            return None, (
                f"{trade.instrument.symbol} closed with a P&L in {net.currency}, "
                f"which cannot be converted to {self.account_currency}: {error}. "
                "The trade is recorded, but the daily loss limit is now measuring "
                "less than the account is actually risking. Configure the rate."
            )
        return converted.amount, None


def _identifiable(fills: list[Fill]) -> list[Fill]:
    return [
        fill
        for fill in fills
        if fill.broker_trade_id or fill.order_id or fill.client_order_id
    ]


def _exit_reason(position: Position, fill: Fill) -> ExitReason:
    """Infer why a position closed, from where it closed.

    The venue does not say. What it does say is the price, and a position that
    closed at or through its own stop closed because of that stop — which is the
    fact the exit-reason distribution exists to expose.

    ``GAP_THROUGH_STOP`` is separated from ``STOP_LOSS`` by more than one tick of
    adverse difference. That distinction is real money and the codebase refuses
    to average it away: a strategy whose stops fill a tick late is fine, and one
    whose stops fill half a percent late is not the strategy that was tested.

    Anything else is ``MANUAL`` — closed by something that was not us and not a
    level we set. A margin call and a human clicking in the terminal look
    identical from here, and claiming to know which would be an invention.
    """
    sign = Decimal(position.direction.sign)
    tick = position.instrument.tick_size

    stop = position.stop_loss
    if stop is not None:
        beyond = (stop - fill.price) * sign
        if beyond >= 0:
            return ExitReason.GAP_THROUGH_STOP if beyond > tick else ExitReason.STOP_LOSS

    target = position.take_profit
    if target is not None and (fill.price - target) * sign >= 0:
        return ExitReason.TAKE_PROFIT

    return ExitReason.MANUAL

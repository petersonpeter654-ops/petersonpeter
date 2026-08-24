"""Repositories: every query the system runs, in one place.

Nothing above this module writes a QuerySet. That is not tidiness — it is what
makes the query set auditable. A stray ``.filter()`` in a view is how an
unindexed scan over the bars table reaches production, and how the dashboard
comes to answer a question differently from the report that answers it too.

**These are synchronous.** Django's ORM is, and there is no async transaction to
build on; the async boundary is :meth:`apex.storage.database.Database.run`,
which takes a unit of work as a function. So a repository method here reads like
ordinary Django, can be stepped through, and can be pasted into ``manage.py
shell`` — which is most of the reason this system moved onto Django.

They also hold no session. Django's connection is ambient and per-thread, so a
repository is a namespace for queries rather than an object with state. The
class shape is kept anyway: ``TradeRepository().recent()`` says which table is
being read at the call site, and a module of eighty loose functions does not.

**Aggregation of amounts happens in Python, not in SQL.** Amount columns are
text on SQLite (see :class:`~apex.storage.fields.AmountField`), so ``Sum`` and
``Max`` over them would be right in production and wrong in every test — and
lexical ordering puts ``"9"`` above ``"10"``. Summing exact ``Decimal`` values in
Python is correct on both, and the row counts involved — thousands of trades,
not millions — make the difference immaterial. Aggregates over *timestamps* and
*counts* stay in SQL, where they are exact on both backends.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any

from django.db import connection, models

from apex.domain.bar import Bar, BarSeries
from apex.domain.instrument import Instrument
from apex.domain.types import OrderStatus, Timeframe
from apex.errors import ConcurrencyError
from apex.ports.notifier import Severity
from apex.storage.enums import CommandStatus, EngineStatus, SignalOutcome
from apex.storage.mappers import instrument_to_row, row_to_bar, row_to_instrument
from apex.storage.models import (
    AccountSnapshotRow,
    BarRow,
    CommandRow,
    EngineStateRow,
    FillRow,
    InstrumentRow,
    NotificationRow,
    OrderRow,
    PositionRow,
    RiskEventRow,
    SignalRow,
    TradeRow,
)

__all__ = [
    "AccountRepository",
    "BarRepository",
    "CommandRepository",
    "EngineStateRepository",
    "FillRepository",
    "InstrumentRepository",
    "NotificationRepository",
    "OrderRepository",
    "PositionRepository",
    "SignalRepository",
    "TradeRepository",
]


def _is_sqlite() -> bool:
    vendor: Any = connection.vendor
    return bool(vendor == "sqlite")


# ── Market data ─────────────────────────────────────────────────────────────


class InstrumentRepository:
    """The discovered universe.

    Forex and crypto contracts are defined in code; equities land here because
    the screener finds them and the list changes daily.
    """

    def upsert(self, instruments: Iterable[Instrument], *, now: datetime) -> int:
        """Insert or refresh contract specifications. Returns how many were written."""
        written = 0
        for instrument in instruments:
            fresh = instrument_to_row(instrument, updated_at=now)
            values = {
                field.attname: getattr(fresh, field.attname)
                for field in InstrumentRow._meta.concrete_fields
                if field.attname not in {"symbol", "is_active"}
            }
            # Re-activated on sight. A ticker that reappears in the screener's
            # output is tradable again, and leaving it inactive would silently
            # exclude it from a universe the screener believes it chose.
            values["is_active"] = True
            InstrumentRow.objects.update_or_create(symbol=instrument.symbol, defaults=values)
            written += 1
        return written

    def get(self, symbol: str) -> Instrument | None:
        row = InstrumentRow.objects.filter(symbol=symbol.strip().upper()).first()
        return None if row is None else row_to_instrument(row)

    def active(self) -> list[Instrument]:
        return [
            row_to_instrument(row)
            for row in InstrumentRow.objects.filter(is_active=True).order_by("symbol")
        ]

    def deactivate_missing(self, keep: Iterable[str]) -> int:
        """Mark everything outside ``keep`` inactive.

        Deactivated, never deleted: a delisted ticker still appears in the trade
        history, and a dangling reference turns that history into an error page.
        """
        keeping = {symbol.strip().upper() for symbol in keep}
        return int(
            InstrumentRow.objects.filter(is_active=True)
            .exclude(symbol__in=keeping)
            .update(is_active=False)
        )


class BarRepository:
    """Cached market data.

    Backfills overlap by design — the safe way to fetch is to re-request a
    margin of bars you already have — so writes go through an upsert keyed on
    ``(symbol, timeframe, timestamp)``. A plain insert would either raise on
    every backfill or, with the wrong error handling, quietly write a duplicate
    that double-counts in every indicator reading it.
    """

    def upsert(self, symbol: str, bars: Sequence[Bar], *, source: str = "") -> int:
        if not bars:
            return 0
        rows = [
            BarRow(
                symbol=symbol.strip().upper(),
                timeframe=bar.timeframe,
                timestamp=bar.timestamp,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                source=source,
            )
            for bar in bars
        ]
        # A re-fetched bar replaces the stored one. Brokers revise recent
        # candles as late ticks arrive, and the newer version is the right one.
        BarRow.objects.bulk_create(
            rows,
            update_conflicts=True,
            unique_fields=["symbol", "timeframe", "timestamp"],
            update_fields=["open", "high", "low", "close", "volume", "source"],
        )
        return len(rows)

    def recent(self, symbol: str, timeframe: Timeframe, count: int) -> BarSeries:
        """The last ``count`` bars, oldest first."""
        rows = list(
            BarRow.objects.filter(
                symbol=symbol.strip().upper(), timeframe=timeframe
            ).order_by("-timestamp")[:count]
        )
        rows.reverse()
        return BarSeries(symbol, timeframe, [row_to_bar(row) for row in rows])

    def history(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
    ) -> BarSeries:
        """Bars in ``[start, end)`` — half-open, matching the port contract.

        Half-open so consecutive windows tile without overlapping. An inclusive
        end double-counts the boundary bar in whichever window is fetched second.
        """
        rows = BarRow.objects.filter(
            symbol=symbol.strip().upper(),
            timeframe=timeframe,
            timestamp__gte=start,
            timestamp__lt=end,
        ).order_by("timestamp")
        return BarSeries(symbol, timeframe, [row_to_bar(row) for row in rows])

    def latest_timestamp(self, symbol: str, timeframe: Timeframe) -> datetime | None:
        """Where a backfill should resume from.

        Aggregated in SQL: a timestamp column is a real date on both backends,
        unlike an amount, so ``Max`` is exact here.
        """
        result = BarRow.objects.filter(
            symbol=symbol.strip().upper(), timeframe=timeframe
        ).aggregate(latest=models.Max("timestamp"))
        latest: datetime | None = result["latest"]
        return latest

    def count(self, symbol: str, timeframe: Timeframe) -> int:
        return int(
            BarRow.objects.filter(
                symbol=symbol.strip().upper(), timeframe=timeframe
            ).count()
        )

    def purge_before(self, cutoff: datetime) -> int:
        """Drop bars older than ``cutoff``. Housekeeping."""
        deleted, _ = BarRow.objects.filter(timestamp__lt=cutoff).delete()
        return int(deleted)


# ── Decisions and orders ────────────────────────────────────────────────────


class SignalRepository:
    """Every proposal, accepted or not."""

    def add(self, row: SignalRow) -> SignalRow:
        row.save(force_insert=True)
        return row

    def mark(self, signal_id: str, outcome: SignalOutcome, *, reason: str = "") -> None:
        SignalRow.objects.filter(id=signal_id).update(
            outcome=outcome, rejection_reason=reason
        )

    def recent(self, *, engine: str | None = None, limit: int = 100) -> list[SignalRow]:
        query = SignalRow.objects.all()
        if engine:
            query = query.filter(engine=engine)
        return list(query.order_by("-generated_at")[:limit])

    def rejection_reasons(self, *, since: datetime) -> dict[str, int]:
        """Why nothing is being traded, counted.

        The most useful diagnostic the system has. A period with no trades is
        either "no setups" or "every setup vetoed by one filter", and those need
        opposite responses.
        """
        rows = (
            SignalRow.objects.filter(
                outcome=SignalOutcome.REJECTED, generated_at__gte=since
            )
            .values("rejection_reason")
            .annotate(total=models.Count("id"))
        )
        return {row["rejection_reason"]: int(row["total"]) for row in rows}


class OrderRepository:
    """Submitted orders, keyed for idempotency."""

    def add(self, row: OrderRow) -> OrderRow:
        row.save(force_insert=True)
        return row

    def by_client_id(self, client_order_id: str) -> OrderRow | None:
        """The idempotency lookup.

        After a submission times out, the engine does not know whether the
        broker got it. This answers whether *we* recorded it, which combined
        with the broker's own lookup decides between retrying and adopting.
        """
        return OrderRow.objects.filter(client_order_id=client_order_id).first()

    def working(self, engine: str | None = None) -> list[OrderRow]:
        """Orders the broker may still fill."""
        live = [status for status in OrderStatus if status.is_live]
        query = OrderRow.objects.filter(status__in=live)
        if engine:
            query = query.filter(engine=engine)
        return list(query.order_by("submitted_at"))


class PositionRepository:
    """Open and historical positions."""

    def add(self, row: PositionRow) -> PositionRow:
        row.save(force_insert=True)
        return row

    def get(self, position_id: str) -> PositionRow | None:
        return PositionRow.objects.filter(id=position_id).first()

    def open_positions(self, engine: str | None = None) -> list[PositionRow]:
        query = PositionRow.objects.filter(is_open=True)
        if engine:
            query = query.filter(engine=engine)
        return list(query.order_by("opened_at"))

    def by_broker_id(self, broker_position_id: str) -> PositionRow | None:
        """For reconciliation: find our record of what the broker is holding."""
        return PositionRow.objects.filter(broker_position_id=broker_position_id).first()

    def close(self, position_id: str, *, closed_at: datetime) -> None:
        PositionRow.objects.filter(id=position_id).update(
            is_open=False, closed_at=closed_at
        )

    def exposure_by_symbol(self, engine: str | None = None) -> dict[str, Decimal]:
        """Open quantity per symbol, signed by direction.

        Summed in Python — see the module docstring on why amounts are not
        aggregated in SQL.
        """
        exposure: dict[str, Decimal] = {}
        for row in self.open_positions(engine):
            signed = row.quantity * row.direction.sign
            exposure[row.symbol] = exposure.get(row.symbol, Decimal(0)) + signed
        return exposure


class FillRepository:
    """The execution record: what the venue says actually happened.

    The only repository whose writes are expected to collide with themselves.
    Fills are re-fetched from an overlapping window on every cycle so that a
    boundary race cannot lose one, which means the same execution arrives
    repeatedly and the second arrival must be a no-op.
    """

    def record(self, rows: Sequence[FillRow]) -> list[FillRow]:
        """Insert fills that are new, ignoring ones already stored.

        Deduplicated in Python against a single lookup rather than by catching
        integrity errors: a failed insert poisons the surrounding transaction on
        PostgreSQL, and this runs inside the same transaction that writes the
        trades those fills produced.

        Returns:
            Only the rows actually inserted, so the caller derives trades from
            new executions and not from every one it has ever seen.
        """
        if not rows:
            return []
        known: set[tuple[str, str]] = set()
        for engine in {row.engine for row in rows}:
            known |= {
                (engine, str(value))
                for value in FillRow.objects.filter(
                    engine=engine,
                    broker_fill_id__in=[row.broker_fill_id for row in rows],
                ).values_list("broker_fill_id", flat=True)
            }

        inserted: list[FillRow] = []
        seen: set[tuple[str, str]] = set()
        for row in rows:
            key = (row.engine, row.broker_fill_id)
            # `seen` guards against a duplicate inside one batch, which the
            # database would catch but only after the transaction was lost.
            if key in known or key in seen:
                continue
            seen.add(key)
            inserted.append(row)
        if inserted:
            FillRow.objects.bulk_create(inserted)
        return inserted

    def latest_timestamp(self, engine: str) -> datetime | None:
        """When the most recent recorded fill executed.

        The watermark a recovery fetch starts from. ``None`` means nothing has
        ever been recorded for this engine, which the caller must not read as
        "nothing ever happened" — it is the first-run case and needs its own
        starting point.
        """
        result = FillRow.objects.filter(engine=engine).aggregate(
            latest=models.Max("executed_at")
        )
        latest: datetime | None = result["latest"]
        return latest

    def for_position(self, position_id: str) -> list[FillRow]:
        return list(
            FillRow.objects.filter(position_id=position_id).order_by("executed_at")
        )

    def recent(self, *, engine: str | None = None, limit: int = 100) -> list[FillRow]:
        query = FillRow.objects.all()
        if engine:
            query = query.filter(engine=engine)
        return list(query.order_by("-executed_at")[:limit])


class TradeRepository:
    """The immutable performance record."""

    def add(self, row: TradeRow) -> TradeRow:
        row.save(force_insert=True)
        return row

    def recent(self, *, engine: str | None = None, limit: int = 100) -> list[TradeRow]:
        query = TradeRow.objects.all()
        if engine:
            query = query.filter(engine=engine)
        return list(query.order_by("-closed_at")[:limit])

    def between(
        self, start: datetime, end: datetime, *, engine: str | None = None
    ) -> list[TradeRow]:
        query = TradeRow.objects.filter(closed_at__gte=start, closed_at__lt=end)
        if engine:
            query = query.filter(engine=engine)
        return list(query.order_by("closed_at"))

    def realised_pnl(
        self, *, engine: str | None = None, since: datetime | None = None
    ) -> dict[str, Decimal]:
        """Net P&L per currency.

        Keyed by currency rather than summed to a single number: adding a JPY
        result to a USD one produces a figure that is wrong in both. Converting
        needs a rate, and this layer has no business inventing one.
        """
        query = TradeRow.objects.all()
        if engine:
            query = query.filter(engine=engine)
        if since is not None:
            query = query.filter(closed_at__gte=since)
        totals: dict[str, Decimal] = {}
        for currency, net in query.values_list("currency", "net_pnl"):
            totals[currency] = totals.get(currency, Decimal(0)) + net
        return totals

    def count_since(self, since: datetime, *, engine: str | None = None) -> int:
        query = TradeRow.objects.filter(closed_at__gte=since)
        if engine:
            query = query.filter(engine=engine)
        return int(query.count())


# ── Account and operations ──────────────────────────────────────────────────


class AccountRepository:
    """Equity history."""

    def add(self, row: AccountSnapshotRow) -> AccountSnapshotRow:
        row.save(force_insert=True)
        return row

    def latest(self, engine: str) -> AccountSnapshotRow | None:
        return (
            AccountSnapshotRow.objects.filter(engine=engine).order_by("-as_of").first()
        )

    def curve(
        self, engine: str, *, since: datetime, limit: int = 5000
    ) -> list[AccountSnapshotRow]:
        return list(
            AccountSnapshotRow.objects.filter(engine=engine, as_of__gte=since).order_by(
                "as_of"
            )[:limit]
        )

    def peak_equity(self, engine: str) -> Decimal | None:
        """The high-water mark, recomputed from history.

        The fallback when :class:`~apex.storage.models.EngineStateRow` has none —
        after a restore from backup, say. Computed in Python for the reason in
        the module docstring: ``Max`` over a text column on SQLite compares
        lexically, and would rank 9 above 10.
        """
        values = list(
            AccountSnapshotRow.objects.filter(engine=engine).values_list(
                "equity", flat=True
            )
        )
        return max(values) if values else None


class EngineStateRepository:
    """The state that must survive a restart."""

    def get(self, engine: str) -> EngineStateRow | None:
        return EngineStateRow.objects.filter(engine=engine).first()

    def ensure(self, engine: str) -> EngineStateRow:
        row, _ = EngineStateRow.objects.get_or_create(
            engine=engine,
            defaults={"status": EngineStatus.STOPPED, "is_enabled": False},
        )
        return row

    def all_states(self) -> list[EngineStateRow]:
        return list(EngineStateRow.objects.order_by("engine"))

    def record_peak_equity(self, engine: str, equity: Decimal, currency: str) -> Decimal:
        """Raise the high-water mark, never lower it.

        The whole point of persisting it. An engine that re-seeds its peak from
        current equity on startup believes it is at a new high, which disarms
        the drawdown breaker at exactly the moment a crash has just triggered a
        restart. Returns the mark in force after the update.
        """
        row = self.ensure(engine)
        if row.peak_equity is None or equity > row.peak_equity:
            row.peak_equity = equity
            row.currency = currency
            row.save(update_fields=["peak_equity", "currency"])
        return row.peak_equity

    def set_status(
        self,
        engine: str,
        status: EngineStatus,
        *,
        reason: str = "",
        now: datetime | None = None,
    ) -> EngineStateRow:
        row = self.ensure(engine)
        row.status = status
        row.halted_reason = reason if status is EngineStatus.HALTED else ""
        row.updated_at = now
        row.save(update_fields=["status", "halted_reason", "updated_at"])
        return row

    def roll_trading_day(self, engine: str, trading_day: str) -> bool:
        """Reset the daily counters when the venue's session date changes.

        Keyed on the *venue's* date, not UTC's. A daily loss limit that rolls
        over at UTC midnight resets in the middle of the New York session, which
        hands a losing day a second full allowance. Returns whether it rolled.
        """
        row = self.ensure(engine)
        if row.trading_day == trading_day:
            return False
        row.trading_day = trading_day
        row.day_realised_pnl = Decimal(0)
        row.day_trade_count = 0
        row.save(update_fields=["trading_day", "day_realised_pnl", "day_trade_count"])
        return True

    def record_closed_trade(
        self, engine: str, *, realised_pnl: Decimal | None, is_loss: bool
    ) -> EngineStateRow:
        """Advance the counters two risk breakers are computed from.

        These are the fields :class:`~apex.application.portfolio.SessionState`
        reloads on every cycle, and they were read long before anything wrote
        them — so the daily-loss limit and the consecutive-loss throttle saw zero
        forever and could not fire. This is the write that arms them.

        Args:
            realised_pnl: Net P&L **in the account currency**. ``None`` when the
                conversion was not available, in which case the day total is left
                alone rather than moved by an unconverted figure — a JPY amount
                added to a USD balance is wrong by about two orders of magnitude,
                and a daily loss limit is exactly the wrong place to be wrong by
                two orders of magnitude in the permissive direction.
            is_loss: Whether the streak continues. Judged on the trade's own
                currency, so it stays correct even when the conversion did not.
        """
        row = self.ensure(engine)
        if realised_pnl is not None:
            row.day_realised_pnl = (row.day_realised_pnl or Decimal(0)) + realised_pnl
        row.day_trade_count = (row.day_trade_count or 0) + 1
        row.consecutive_losses = (row.consecutive_losses + 1) if is_loss else 0
        row.save(
            update_fields=["day_realised_pnl", "day_trade_count", "consecutive_losses"]
        )
        return row


class CommandRepository:
    """The dashboard-to-trader queue."""

    def enqueue(self, row: CommandRow) -> CommandRow:
        row.status = CommandStatus.PENDING
        row.save(force_insert=True)
        return row

    def pending(self, *, now: datetime, limit: int = 20) -> list[CommandRow]:
        """Commands waiting, oldest first, excluding any past their deadline."""
        return list(
            CommandRow.objects.filter(status=CommandStatus.PENDING)
            .filter(models.Q(expires_at__isnull=True) | models.Q(expires_at__gt=now))
            .order_by("created_at")[:limit]
        )

    def claim(self, command_id: str, *, worker: str, now: datetime) -> CommandRow:
        """Take exclusive ownership of a command.

        A conditional update from ``PENDING``, so if two trader processes overlap
        during a deploy only one wins. The loser gets
        :class:`~apex.errors.ConcurrencyError` and moves on — a "close all
        positions" executed twice is not idempotent.

        Raises:
            ConcurrencyError: if another worker claimed it first.
        """
        claimed = CommandRow.objects.filter(
            id=command_id, status=CommandStatus.PENDING
        ).update(status=CommandStatus.CLAIMED, claimed_by=worker, claimed_at=now)
        if not claimed:
            raise ConcurrencyError(
                f"command {command_id} was already claimed by another process"
            )
        row = CommandRow.objects.filter(id=command_id).first()
        if row is None:  # pragma: no cover - the update above proved it exists
            raise ConcurrencyError(f"command {command_id} vanished after being claimed")
        return row

    def complete(self, command_id: str, *, now: datetime, error: str = "") -> None:
        CommandRow.objects.filter(id=command_id).update(
            status=CommandStatus.FAILED if error else CommandStatus.COMPLETED,
            completed_at=now,
            error=error,
        )

    def expire_stale(self, *, now: datetime) -> int:
        """Retire commands that sat past their deadline.

        A "flatten everything" that surfaces an hour after it was requested acts
        on a market the operator was not looking at.
        """
        return int(
            CommandRow.objects.filter(
                status=CommandStatus.PENDING,
                expires_at__isnull=False,
                expires_at__lte=now,
            ).update(status=CommandStatus.EXPIRED, completed_at=now)
        )

    def history(self, *, limit: int = 50) -> list[CommandRow]:
        return list(CommandRow.objects.order_by("-created_at")[:limit])


class NotificationRepository:
    """What the dashboard shows and what risk control recorded."""

    def add(self, row: NotificationRow) -> NotificationRow:
        row.save(force_insert=True)
        return row

    def add_many(self, rows: Sequence[NotificationRow]) -> int:
        NotificationRow.objects.bulk_create(list(rows))
        return len(rows)

    def recent(
        self, *, engine: str | None = None, limit: int = 50
    ) -> list[NotificationRow]:
        query = NotificationRow.objects.all()
        if engine:
            query = query.filter(engine=engine)
        return list(query.order_by("-occurred_at")[:limit])

    def unacknowledged_critical(self) -> list[NotificationRow]:
        return list(
            NotificationRow.objects.filter(
                severity=Severity.CRITICAL, acknowledged_at__isnull=True
            ).order_by("-occurred_at")
        )

    def acknowledge(self, notification_id: str, *, now: datetime) -> None:
        NotificationRow.objects.filter(id=notification_id).update(acknowledged_at=now)

    def add_risk_event(self, row: RiskEventRow) -> RiskEventRow:
        row.save(force_insert=True)
        return row

    def risk_events(
        self,
        *,
        engine: str | None = None,
        since: datetime | None = None,
        limit: int = 100,
    ) -> list[RiskEventRow]:
        query = RiskEventRow.objects.all()
        if engine:
            query = query.filter(engine=engine)
        if since is not None:
            query = query.filter(occurred_at__gte=since)
        return list(query.order_by("-occurred_at")[:limit])

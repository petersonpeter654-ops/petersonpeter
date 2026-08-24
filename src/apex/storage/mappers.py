"""Conversion between storage rows and domain objects.

This module exists so that neither side knows about the other. ``apex.domain``
has no SQLAlchemy import and no ``id`` column it did not ask for; ``models.py``
has no behaviour. Everything that would otherwise leak across that line — a
symbol resolving to an :class:`~apex.domain.instrument.Instrument`, a
``Decimal`` pairing with a currency to become :class:`~apex.domain.money.Money` —
happens here, in functions, where it can be tested without a database.

Reading is the asymmetric direction. A row stores a symbol; a domain object
holds a full contract specification. Every ``row_to_*`` function that rebuilds
one therefore takes an
:class:`~apex.domain.instrument.InstrumentRegistry` and will raise rather than
invent a plausible instrument — a position rebuilt against a guessed tick size
is a position sized against the wrong risk.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from apex.domain.account import AccountSnapshot
from apex.domain.bar import Bar
from apex.domain.instrument import Instrument, InstrumentRegistry
from apex.domain.money import Money
from apex.domain.order import Fill, Position, Trade
from apex.domain.signal import Score, ScoreComponent, Signal, TakeProfit
from apex.ports.notifier import Notification
from apex.storage.enums import SignalOutcome
from apex.storage.models import (
    AccountSnapshotRow,
    BarRow,
    FillRow,
    InstrumentRow,
    NotificationRow,
    PositionRow,
    SignalRow,
    TradeRow,
)

__all__ = [
    "account_snapshot_to_row",
    "bar_to_row",
    "fill_to_row",
    "instrument_to_row",
    "notification_to_row",
    "position_to_row",
    "row_to_account_snapshot",
    "row_to_bar",
    "row_to_fill",
    "row_to_instrument",
    "row_to_notification",
    "row_to_position",
    "row_to_signal",
    "row_to_trade",
    "signal_to_row",
    "trade_to_row",
]


def _score(value: float | None) -> Decimal | None:
    """A statistic on its way into an exact column.

    Via ``str`` deliberately: ``Decimal(0.1)`` is 0.1000000000000000055511151231
    while ``Decimal("0.1")`` is 0.1. Scores are displayed, so the shorter one is
    the honest one.
    """
    return None if value is None else Decimal(str(value))


def _exact(value: float) -> Decimal:
    """A statistic that is always present, on its way into an exact column.

    The non-optional half of :func:`_score`, and separate from it because the
    column is non-null: a helper that could return ``None`` would type-check
    against a column that cannot store one, and the failure would land at
    insert time rather than here.
    """
    return Decimal(str(value))


def _money(amount: Decimal | None, currency: str) -> Money | None:
    """Rebuild Money, or ``None`` if either half is missing.

    An amount without its currency is not a smaller amount — it is an unanswered
    question, and defaulting the currency here would let a JPY figure be read as
    USD by everything downstream.
    """
    if amount is None or not currency:
        return None
    return Money(amount, currency)


# ── Instruments ─────────────────────────────────────────────────────────────


def instrument_to_row(
    instrument: Instrument, *, updated_at: datetime | None = None
) -> InstrumentRow:
    return InstrumentRow(
        symbol=instrument.symbol,
        asset_class=instrument.asset_class,
        base_currency=instrument.base_currency,
        quote_currency=instrument.quote_currency,
        tick_size=instrument.tick_size,
        quantity_step=instrument.quantity_step,
        min_quantity=instrument.min_quantity,
        max_quantity=instrument.max_quantity,
        lot_size=instrument.lot_size,
        pip_size=instrument.pip_size,
        shortable=instrument.shortable,
        description=instrument.description,
        updated_at=updated_at,
    )


def row_to_instrument(row: InstrumentRow) -> Instrument:
    return Instrument(
        symbol=row.symbol,
        asset_class=row.asset_class,
        base_currency=row.base_currency,
        quote_currency=row.quote_currency,
        tick_size=row.tick_size,
        quantity_step=row.quantity_step,
        min_quantity=row.min_quantity,
        max_quantity=row.max_quantity,
        lot_size=row.lot_size,
        pip_size=row.pip_size,
        shortable=row.shortable,
        description=row.description,
    )


# ── Bars ────────────────────────────────────────────────────────────────────


def bar_to_row(bar: Bar, symbol: str, *, source: str = "") -> BarRow:
    return BarRow(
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


def row_to_bar(row: BarRow) -> Bar:
    """Rebuild a bar, revalidating it on the way out.

    :class:`~apex.domain.bar.Bar` re-runs every invariant here — high above low,
    open and close inside the range, timestamp on the timeframe grid. That is
    the point of going through the constructor rather than around it: a row
    written by an older version of an adapter, or edited by hand during an
    incident, fails here rather than in a strategy three layers up.
    """
    return Bar(
        timestamp=row.timestamp,
        timeframe=row.timeframe,
        open=row.open,
        high=row.high,
        low=row.low,
        close=row.close,
        volume=row.volume,
    )


# ── Signals ─────────────────────────────────────────────────────────────────


def signal_to_row(
    signal: Signal,
    *,
    engine: str,
    outcome: SignalOutcome = SignalOutcome.PROPOSED,
    rejection_reason: str = "",
    signal_id: str | None = None,
) -> SignalRow:
    row = SignalRow(
        engine=engine,
        symbol=signal.instrument.symbol,
        timeframe=signal.timeframe,
        strategy=signal.strategy,
        direction=signal.direction,
        generated_at=signal.created_at,
        entry=signal.entry,
        stop_loss=signal.stop_loss,
        order_type=signal.order_type,
        limit_price=signal.limit_price,
        expires_at=signal.expires_at,
        score_total=_exact(signal.score.total),
        score_quality=signal.score.quality,
        score_components=[
            {
                "name": component.name,
                "points": component.points,
                "max_points": component.max_points,
                "detail": component.detail,
            }
            for component in signal.score.components
        ],
        take_profits=[
            {
                "price": str(target.price),
                "fraction": str(target.fraction),
                "label": target.label,
            }
            for target in signal.take_profits
        ],
        rationale=list(signal.rationale),
        outcome=outcome,
        rejection_reason=rejection_reason,
    )
    if signal_id is not None:
        row.id = signal_id
    return row


def row_to_signal(row: SignalRow, registry: InstrumentRegistry) -> Signal:
    """Rebuild a signal for display and for replaying a decision.

    Raises:
        InvalidInstrumentError: if the symbol is no longer registered. Reading a
            historical signal against a guessed contract would show prices at
            the wrong scale.
    """
    return Signal(
        instrument=registry.get(row.symbol),
        direction=row.direction,
        strategy=row.strategy,
        timeframe=row.timeframe,
        created_at=row.generated_at,
        entry=row.entry,
        stop_loss=row.stop_loss,
        score=Score.of(
            *(
                ScoreComponent(
                    name=str(component["name"]),
                    points=float(component["points"]),
                    max_points=float(component["max_points"]),
                    detail=str(component.get("detail", "")),
                )
                for component in row.score_components
            )
        ),
        take_profits=tuple(
            TakeProfit(
                price=Decimal(str(target["price"])),
                fraction=Decimal(str(target["fraction"])),
                label=str(target.get("label", "")),
            )
            for target in row.take_profits
        ),
        order_type=row.order_type,
        limit_price=row.limit_price,
        expires_at=row.expires_at,
        rationale=tuple(row.rationale),
    )


# ── Positions ───────────────────────────────────────────────────────────────


def position_to_row(
    position: Position,
    *,
    engine: str,
    is_open: bool = True,
    closed_at: datetime | None = None,
    signal_id: str | None = None,
) -> PositionRow:
    risk = position.initial_risk
    realised = position.realised_pnl
    currency = ""
    if risk is not None:
        currency = risk.currency
    elif realised is not None:
        currency = realised.currency
    return PositionRow(
        id=position.position_id,
        broker_position_id=position.broker_position_id,
        engine=engine,
        symbol=position.instrument.symbol,
        direction=position.direction,
        quantity=position.quantity,
        entry_price=position.entry_price,
        opened_at=position.opened_at,
        stop_loss=position.stop_loss,
        take_profit=position.take_profit,
        initial_risk=None if risk is None else risk.amount,
        realised_pnl=None if realised is None else realised.amount,
        currency=currency,
        is_open=is_open,
        closed_at=closed_at,
        strategy=position.strategy,
        signal_id=signal_id,
    )


def row_to_position(row: PositionRow, registry: InstrumentRegistry) -> Position:
    return Position(
        position_id=row.id,
        instrument=registry.get(row.symbol),
        direction=row.direction,
        quantity=row.quantity,
        entry_price=row.entry_price,
        opened_at=row.opened_at,
        stop_loss=row.stop_loss,
        take_profit=row.take_profit,
        strategy=row.strategy,
        broker_position_id=row.broker_position_id or "",
        initial_risk=_money(row.initial_risk, row.currency),
        realised_pnl=_money(row.realised_pnl, row.currency),
    )


# ── Fills ───────────────────────────────────────────────────────────────────


def fill_to_row(fill: Fill, *, engine: str, position_id: str | None = None) -> FillRow:
    """Freeze one execution.

    ``broker_fill_id`` falls back through the identifiers the venue offered,
    because the value is a uniqueness key rather than a display string and an
    empty one would let the same execution be recorded twice. A venue that gave
    us nothing at all is handled by the caller, which refuses the fill rather
    than inventing an id — a synthesised key would be different on the next
    fetch and duplicate the trade it produced.

    The execution's own id comes first, and the position id is the *last*
    resort rather than the first. Every execution against one position shares a
    position id, so preferring it made a closing deal indistinguishable from the
    opening deal it closed — the close was dropped as already-seen and no trade
    was ever written.
    """
    return FillRow(
        broker_fill_id=(
            fill.broker_fill_id
            or fill.order_id
            or fill.client_order_id
            or fill.broker_trade_id
        ),
        engine=engine,
        order_id=fill.order_id,
        client_order_id=fill.client_order_id,
        broker_position_id=fill.broker_trade_id,
        symbol=fill.instrument.symbol,
        side=fill.side,
        quantity=fill.quantity,
        price=fill.price,
        commission=Decimal(0) if fill.commission is None else fill.commission.amount,
        currency="" if fill.commission is None else fill.commission.currency,
        executed_at=fill.timestamp,
        position_id=position_id,
    )


def row_to_fill(row: FillRow, registry: InstrumentRegistry) -> Fill:
    return Fill(
        order_id=row.order_id,
        client_order_id=row.client_order_id,
        instrument=registry.get(row.symbol),
        side=row.side,
        quantity=row.quantity,
        price=row.price,
        timestamp=row.executed_at,
        broker_fill_id=row.broker_fill_id,
        commission=_money(row.commission, row.currency),
        broker_trade_id=row.broker_position_id,
    )


# ── Trades ──────────────────────────────────────────────────────────────────


def trade_to_row(trade: Trade, *, engine: str, signal_id: str | None = None) -> TradeRow:
    """Freeze a closed trade.

    ``net_pnl`` and ``r_multiple`` are computed once here and stored. Both are
    derived, and deriving them again on every read is how two reports come to
    disagree about the same quarter.
    """
    return TradeRow(
        id=trade.trade_id,
        position_id=trade.position_id,
        engine=engine,
        symbol=trade.instrument.symbol,
        direction=trade.direction,
        strategy=trade.strategy,
        quantity=trade.quantity,
        entry_price=trade.entry_price,
        exit_price=trade.exit_price,
        opened_at=trade.opened_at,
        closed_at=trade.closed_at,
        gross_pnl=trade.pnl.amount,
        # A missing cost is stored as zero, not as NULL. Unknown commission and
        # zero commission produce the same net P&L, and a nullable column here
        # would make every sum over the table need a COALESCE nobody writes.
        commission=Decimal(0) if trade.commission is None else trade.commission.amount,
        financing=Decimal(0) if trade.financing is None else trade.financing.amount,
        net_pnl=trade.net_pnl.amount,
        currency=trade.pnl.currency,
        initial_risk=None if trade.initial_risk is None else trade.initial_risk.amount,
        r_multiple=trade.r_multiple,
        signal_score=_score(trade.signal_score),
        max_favourable_excursion=trade.max_favourable_excursion,
        max_adverse_excursion=trade.max_adverse_excursion,
        exit_reason=trade.exit_reason,
        outcome=trade.outcome,
        tag=trade.tag,
        signal_id=signal_id,
    )


def row_to_trade(row: TradeRow, registry: InstrumentRegistry) -> Trade:
    return Trade(
        trade_id=row.id,
        position_id=row.position_id,
        instrument=registry.get(row.symbol),
        direction=row.direction,
        quantity=row.quantity,
        entry_price=row.entry_price,
        exit_price=row.exit_price,
        opened_at=row.opened_at,
        closed_at=row.closed_at,
        exit_reason=row.exit_reason,
        pnl=Money(row.gross_pnl, row.currency),
        commission=Money(row.commission, row.currency),
        financing=Money(row.financing, row.currency),
        initial_risk=_money(row.initial_risk, row.currency),
        strategy=row.strategy,
        signal_score=None if row.signal_score is None else float(row.signal_score),
        max_favourable_excursion=row.max_favourable_excursion,
        max_adverse_excursion=row.max_adverse_excursion,
        tag=row.tag,
    )


# ── Account and notifications ───────────────────────────────────────────────


def account_snapshot_to_row(snapshot: AccountSnapshot, *, engine: str) -> AccountSnapshotRow:
    return AccountSnapshotRow(
        engine=engine,
        account_id=snapshot.account_id,
        currency=snapshot.currency,
        balance=snapshot.balance.amount,
        equity=snapshot.equity.amount,
        margin_used=snapshot.margin_used.amount,
        margin_available=snapshot.margin_available.amount,
        open_position_count=snapshot.open_position_count,
        as_of=snapshot.as_of,
    )


def row_to_account_snapshot(row: AccountSnapshotRow) -> AccountSnapshot:
    currency = row.currency
    return AccountSnapshot(
        account_id=row.account_id,
        currency=currency,
        balance=Money(row.balance, currency),
        equity=Money(row.equity, currency),
        margin_used=Money(row.margin_used, currency),
        margin_available=Money(row.margin_available, currency),
        as_of=row.as_of,
        open_position_count=row.open_position_count,
    )


def notification_to_row(notification: Notification, *, occurred_at: datetime) -> NotificationRow:
    """Store a notification.

    ``occurred_at`` is passed in rather than defaulted, because
    :class:`~apex.ports.notifier.Notification` allows it to be unset and this
    layer has no clock of its own. The caller holds the injected one.
    """
    return NotificationRow(
        severity=notification.severity,
        title=notification.title,
        body=notification.body,
        engine=notification.engine,
        symbol=notification.symbol,
        occurred_at=notification.created_at or occurred_at,
        context=dict(notification.context),
    )


def row_to_notification(row: NotificationRow) -> Notification:
    context: dict[str, str] = {str(k): str(v) for k, v in dict(row.context).items()}
    return Notification(
        severity=row.severity,
        title=row.title,
        body=row.body,
        engine=row.engine,
        symbol=row.symbol,
        created_at=row.occurred_at,
        context=context,
    )

"""The schema, as Django models.

Every table in the system, in one module so the whole shape is readable at
once and so Django sees one migration history over one schema.

Conventions, all enforced by ``tests/unit/storage/test_schema.py``:

* Money, prices and quantities use :class:`~apex.storage.fields.AmountField`.
  There are no ``FloatField`` or stock ``DecimalField`` columns anywhere here.
* Instants use :class:`~apex.storage.fields.UTCTimestampField`.
* Enums are stored as their string values, not as native database enums.
* Primary keys are UUID strings generated in Python.

The ``Row`` suffix is kept from the SQLAlchemy schema and is not an accident of
translation. These are storage rows, not domain objects: they are mutable, they
carry database concerns, and nothing in ``apex.domain`` imports them.
Conversion in both directions lives in :mod:`apex.storage.mappers`.
"""

from __future__ import annotations

from typing import Any, ClassVar

from django.contrib.auth.base_user import AbstractBaseUser, BaseUserManager
from django.db import models

from apex.domain.types import (
    AssetClass,
    Direction,
    ExitReason,
    OrderSide,
    OrderStatus,
    OrderType,
    SignalQuality,
    Timeframe,
    TimeInForce,
    TradeOutcome,
)
from apex.ports.notifier import Severity
from apex.storage.enums import (
    CommandKind,
    CommandStatus,
    EngineStatus,
    RiskEventKind,
    SignalOutcome,
    UserRole,
)
from apex.storage.fields import (
    AmountField,
    EnumField,
    JSONTextField,
    NullableAmountField,
    NullableUTCTimestampField,
    UTCTimestampField,
)
from apex.storage.ids import new_id

__all__ = [
    "AccountSnapshotRow",
    "BarRow",
    "CommandRow",
    "EngineStateRow",
    "FillRow",
    "InstrumentRow",
    "NotificationRow",
    "OrderRow",
    "PositionRow",
    "RiskEventRow",
    "SignalRow",
    "TradeRow",
    "UserRow",
    "UserSessionRow",
]


class CreatedAt(models.Model):
    """When the row was written, as distinct from when the thing happened.

    Both matter and they are not the same. A fill *executed* at one instant and
    was *recorded* at another, and the gap between them is how long the system
    was blind — which is the number worth having during an incident.

    A database default rather than a Python one, so a row inserted by a
    migration or by hand still gets a real value.
    """

    created_at = UTCTimestampField(auto_now_add=True, db_index=True)

    class Meta:
        abstract = True


# ── People and access ───────────────────────────────────────────────────────


class UserManager(BaseUserManager["UserRow"]):
    """Creation, including the paths ``manage.py`` uses.

    Django calls these; nothing in the application does. They exist so that
    ``createsuperuser`` works, which is how the first account on a new
    deployment gets made — and an admin site nobody can log into is not an admin
    site.
    """

    def create_user(self, email: str, password: str, **extra: Any) -> UserRow:
        if not email:
            raise ValueError("a user needs an email address; it is the login")
        user: UserRow = self.model(email=self.normalize_email(email), **extra)
        # Through set_password, never by assignment. The column stores a hash,
        # and the one way to put a plaintext password in it is to write to the
        # wrong attribute.
        user.set_password(password)
        user.save(using=self._db)
        return user

    def create_superuser(self, email: str, password: str, **extra: Any) -> UserRow:
        extra.setdefault("role", UserRole.ADMIN)
        if extra.get("role") is not UserRole.ADMIN:
            raise ValueError("a superuser must have the admin role")
        return self.create_user(email, password, **extra)


class UserRow(AbstractBaseUser, CreatedAt):
    """A registered human, and Django's user model.

    A real ``AUTH_USER_MODEL`` rather than a table with a login form beside it.
    That decision buys the session framework, ``@login_required``, the admin
    site and ``createsuperuser`` — all of which were hand-written before, and
    all of which are the parts a maintainer least wants to be original.

    The columns did not move. ``password`` and ``last_login`` are what Django
    insists on calling them; ``db_column`` keeps them ``password_hash`` and
    ``last_login_at`` in the database, so the schema is unchanged and the names
    that appear in a query at three in the morning still say what they mean.

    Only the hash is stored, never a password and never anything reversible.
    """

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    email = models.CharField(max_length=320, unique=True, db_index=True)
    password = models.CharField(max_length=255, db_column="password_hash")
    display_name = models.CharField(max_length=120, default="", blank=True)
    role = EnumField(UserRole)
    is_active = models.BooleanField(default=True)

    last_login = NullableUTCTimestampField(db_column="last_login_at")
    # Lockout is keyed on the account, not the source address. Address-keyed
    # lockout is trivially defeated from a second address and, worse, lets an
    # attacker lock a legitimate user out by failing logins from theirs.
    failed_login_count = models.IntegerField(default=0)
    locked_until = NullableUTCTimestampField()

    objects = UserManager()

    USERNAME_FIELD = "email"
    REQUIRED_FIELDS: ClassVar[list[str]] = []

    class Meta:
        db_table = "users"

    def __str__(self) -> str:
        return self.email

    @property
    def can_operate(self) -> bool:
        """Whether this account may act rather than only look.

        The boundary an operator most needs to trust, expressed once here so
        that a template, a view and the admin cannot disagree about where it is.
        """
        return self.role in (UserRole.OPERATOR, UserRole.ADMIN)

    @property
    def is_staff(self) -> bool:
        """Admin-site access. Derived from the role rather than stored.

        A separate stored flag is a second source of truth about the same
        question, and the two drift the first time someone is demoted in one
        place and not the other.
        """
        return self.role is UserRole.ADMIN

    @property
    def is_superuser(self) -> bool:
        return self.role is UserRole.ADMIN

    def has_perm(self, perm: str, obj: object = None) -> bool:
        del perm, obj
        return self.role is UserRole.ADMIN

    def has_module_perms(self, app_label: str) -> bool:
        del app_label
        return self.role is UserRole.ADMIN


class UserSessionRow(CreatedAt):
    """A server-side login session.

    The session token itself is never stored — only its hash. A database dump,
    a backup on a laptop or a log line that captured a row cannot then be
    replayed as a live login.
    """

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    user = models.ForeignKey(
        UserRow, on_delete=models.CASCADE, db_column="user_id", related_name="sessions"
    )
    token_hash = models.CharField(max_length=128, unique=True)
    expires_at = UTCTimestampField(db_index=True)
    revoked_at = NullableUTCTimestampField()
    user_agent = models.CharField(max_length=255, default="", blank=True)
    ip_address = models.CharField(max_length=45, default="", blank=True)

    class Meta:
        db_table = "user_sessions"


# ── Market data ─────────────────────────────────────────────────────────────


class InstrumentRow(models.Model):
    """A tradable contract as the system currently understands it.

    ``is_active`` rather than deletion. A delisted ticker still appears in
    historical trades, and a foreign key that dangles turns the trade history
    into an error page.
    """

    symbol = models.CharField(max_length=32, primary_key=True)
    asset_class = EnumField(AssetClass, db_index=True)
    base_currency = models.CharField(max_length=16)
    quote_currency = models.CharField(max_length=16)

    tick_size = AmountField()
    quantity_step = AmountField()
    min_quantity = AmountField()
    max_quantity = NullableAmountField()
    lot_size = AmountField()
    pip_size = NullableAmountField()

    shortable = models.BooleanField(default=True)
    is_active = models.BooleanField(default=True, db_index=True)
    description = models.CharField(max_length=255, default="", blank=True)
    updated_at = NullableUTCTimestampField()

    class Meta:
        db_table = "instruments"


class BarRow(models.Model):
    """One closed candle.

    The largest table by far, and the only one whose access pattern dictates its
    shape. Every read is "the last N bars of this symbol at this timeframe", so
    the primary key is ordered to serve exactly that and no secondary index is
    needed.

    The composite primary key also makes a duplicate bar impossible at the
    storage layer, which matters because the usual way one appears is two
    overlapping backfills merged without deduplication — and a duplicated bar
    double-counts in every indicator that reads it.

    ``timestamp`` is the bar's **open** time, matching
    :class:`~apex.domain.bar.Bar`.
    """

    pk = models.CompositePrimaryKey("symbol", "timeframe", "timestamp")
    symbol = models.CharField(max_length=32)
    timeframe = EnumField(Timeframe, max_length=8)
    timestamp = UTCTimestampField()

    open = AmountField()
    high = AmountField()
    low = AmountField()
    close = AmountField()
    volume = AmountField(default=0)
    source = models.CharField(max_length=32, default="", blank=True)
    """Which feed produced it. Two brokers' candles for the same instrument
    differ, and a backtest run against mixed sources is not reproducible."""

    class Meta:
        db_table = "bars"


# ── Decisions and orders ────────────────────────────────────────────────────


class SignalRow(CreatedAt):
    """A trade proposal, whether or not it was acted on.

    Rejected proposals are kept. The question an operator actually asks is "why
    is nothing being traded", and answering it from an empty table means
    reproducing last Tuesday's market.
    """

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    engine = models.CharField(max_length=32, db_index=True)
    symbol = models.CharField(max_length=32, db_index=True)
    timeframe = EnumField(Timeframe, max_length=8)
    strategy = models.CharField(max_length=64, db_index=True)
    direction = EnumField(Direction)

    generated_at = UTCTimestampField(db_index=True)
    """From the injected clock — the instant the bars described. Distinct from
    ``created_at``, which is when the row was written."""

    entry = AmountField()
    stop_loss = AmountField()
    order_type = EnumField(OrderType)
    limit_price = NullableAmountField()
    expires_at = NullableUTCTimestampField()

    score_total = AmountField()
    score_quality = EnumField(SignalQuality)
    score_components = JSONTextField(default=list)
    """The full breakdown: name, points, max_points, detail. Kept because a
    total of 72 says nothing about *which* evidence was missing, and that is the
    only part worth tuning."""
    take_profits = JSONTextField(default=list)
    rationale = JSONTextField(default=list)

    outcome = EnumField(SignalOutcome, db_index=True)
    rejection_reason = models.CharField(max_length=255, default="", blank=True)

    class Meta:
        db_table = "signals"
        indexes = [
            models.Index(
                fields=["engine", "generated_at"], name="ix_signals_engine_generated"
            )
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(entry__gt=0), name="signals_entry_positive"
            ),
            models.CheckConstraint(
                condition=models.Q(stop_loss__gt=0), name="signals_stop_positive"
            ),
        ]


class OrderRow(CreatedAt):
    """An order as submitted to a broker.

    ``client_order_id`` is unique and not null, and that constraint is the
    system's idempotency guarantee. When a submission times out, the engine does
    not know whether the broker received it; it retries with the *same* client
    order id, and either the broker rejects the duplicate or this constraint
    does. Without it, a network blip becomes two positions.
    """

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    client_order_id = models.CharField(max_length=64, unique=True)
    broker_order_id = models.CharField(max_length=64, null=True, blank=True, db_index=True)

    engine = models.CharField(max_length=32, db_index=True)
    symbol = models.CharField(max_length=32, db_index=True)
    side = EnumField(OrderSide)
    order_type = EnumField(OrderType)
    time_in_force = EnumField(TimeInForce)

    quantity = AmountField()
    limit_price = NullableAmountField()
    stop_price = NullableAmountField()
    reduce_only = models.BooleanField(default=False)

    status = EnumField(OrderStatus, db_index=True)
    submitted_at = UTCTimestampField(db_index=True)
    filled_quantity = AmountField(default=0)
    average_price = NullableAmountField()
    commission = AmountField(default=0)
    reason = models.CharField(max_length=255, default="", blank=True)

    signal = models.ForeignKey(
        SignalRow,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        db_column="signal_id",
        related_name="orders",
    )
    position_id = models.CharField(max_length=36, null=True, blank=True, db_index=True)

    class Meta:
        db_table = "orders"
        constraints = [
            models.CheckConstraint(
                condition=models.Q(quantity__gt=0), name="orders_quantity_positive"
            )
        ]


class PositionRow(CreatedAt):
    """An open position, or one that has been closed.

    ``initial_risk`` is the money at stake when the position opened, and it
    never changes; ``stop_loss`` moves as the trade is managed. Both are needed.
    R-multiple is measured against the risk originally taken, and recomputing it
    from a trailed stop reports every runner as an infinite R and every trade
    moved to breakeven as a division by zero.
    """

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    broker_position_id = models.CharField(
        max_length=64, null=True, blank=True, db_index=True
    )

    engine = models.CharField(max_length=32, db_index=True)
    symbol = models.CharField(max_length=32, db_index=True)
    direction = EnumField(Direction)

    quantity = AmountField()
    entry_price = AmountField()
    opened_at = UTCTimestampField(db_index=True)

    stop_loss = NullableAmountField()
    take_profit = NullableAmountField()

    initial_risk = NullableAmountField()
    realised_pnl = NullableAmountField()
    currency = models.CharField(max_length=16, default="", blank=True)
    """Account currency for ``initial_risk`` and ``realised_pnl``. Empty while
    both are unknown, which is the state of a position read back from a broker
    that reports neither."""

    is_open = models.BooleanField(default=True, db_index=True)
    closed_at = NullableUTCTimestampField()

    strategy = models.CharField(max_length=64, default="", blank=True)
    signal = models.ForeignKey(
        SignalRow,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        db_column="signal_id",
        related_name="positions",
    )

    class Meta:
        db_table = "positions"
        indexes = [
            models.Index(fields=["engine", "is_open"], name="ix_positions_engine_open")
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(quantity__gt=0), name="positions_quantity_positive"
            ),
            models.CheckConstraint(
                condition=models.Q(entry_price__gt=0), name="positions_entry_positive"
            ),
        ]


class FillRow(CreatedAt):
    """One execution, exactly as the venue reported it.

    The rawest record the system keeps. Signals say what was decided, positions
    say what is believed to be held, trades say what the outcome was — but all
    three are *our* account of events. This is the venue's, and it is the only
    table that can answer "what actually executed while the process was down".

    ``broker_fill_id`` is unique per engine, which is what makes recovery safe to
    repeat. Fills are fetched from a watermark on every cycle and after every
    restart, so the same execution is offered to this table many times; the
    constraint means the second offer is a no-op rather than a duplicate trade.
    """

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    broker_fill_id = models.CharField(max_length=64)
    engine = models.CharField(max_length=32, db_index=True)

    order_id = models.CharField(max_length=64, default="", blank=True)
    client_order_id = models.CharField(max_length=64, default="", blank=True)
    broker_position_id = models.CharField(max_length=64, default="", blank=True)

    symbol = models.CharField(max_length=32, db_index=True)
    side = EnumField(OrderSide)
    quantity = AmountField()
    price = AmountField()
    commission = AmountField(default=0)
    currency = models.CharField(max_length=16, default="", blank=True)

    executed_at = UTCTimestampField(db_index=True)

    position_id = models.CharField(max_length=36, null=True, blank=True, db_index=True)
    """Our position this fill was applied to, once matched. Null means the fill
    was recorded but matched nothing we manage — an opening fill, or activity on
    an account we share with a human."""

    class Meta:
        db_table = "fills"
        indexes = [
            models.Index(
                fields=["engine", "executed_at"], name="ix_fills_engine_executed"
            )
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["engine", "broker_fill_id"], name="uq_fills_engine_broker_id"
            ),
            models.CheckConstraint(
                condition=models.Q(quantity__gt=0), name="fills_quantity_positive"
            ),
            models.CheckConstraint(
                condition=models.Q(price__gt=0), name="fills_price_positive"
            ),
        ]


class TradeRow(CreatedAt):
    """A closed trade. Immutable once written.

    The performance record. Nothing updates a row here — a position that reopens
    is a new trade — so a report run twice gives the same answer, and an equity
    curve does not silently change shape when a bug is fixed upstream.
    """

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    position_id = models.CharField(max_length=36, db_index=True)

    engine = models.CharField(max_length=32, db_index=True)
    symbol = models.CharField(max_length=32, db_index=True)
    direction = EnumField(Direction)
    strategy = models.CharField(max_length=64, default="", blank=True, db_index=True)

    quantity = AmountField()
    entry_price = AmountField()
    exit_price = AmountField()

    opened_at = UTCTimestampField(db_index=True)
    closed_at = UTCTimestampField(db_index=True)

    gross_pnl = AmountField()
    commission = AmountField(default=0)
    financing = AmountField(default=0)
    net_pnl = AmountField()
    """Stored rather than computed on read. Two reports must not disagree because
    one of them netted the costs differently."""
    currency = models.CharField(max_length=16)

    initial_risk = NullableAmountField()
    r_multiple = NullableAmountField()
    signal_score = NullableAmountField()
    """The score the signal carried, so "do high scores actually win" is a query
    rather than a research project."""
    max_favourable_excursion = NullableAmountField()
    max_adverse_excursion = NullableAmountField()
    """Together these separate a bad entry from bad management: a trade that ran
    2R in profit before stopping out at breakeven is a management problem, and
    the net P&L alone cannot tell you that."""
    tag = models.CharField(max_length=64, default="", blank=True)

    exit_reason = EnumField(ExitReason, db_index=True)
    outcome = EnumField(TradeOutcome, db_index=True)
    signal = models.ForeignKey(
        SignalRow,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        db_column="signal_id",
        related_name="trades",
    )

    class Meta:
        db_table = "trades"
        indexes = [
            models.Index(fields=["engine", "closed_at"], name="ix_trades_engine_closed")
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(quantity__gt=0), name="trades_quantity_positive"
            )
        ]


# ── Account and operations ──────────────────────────────────────────────────


class AccountSnapshotRow(CreatedAt):
    """Equity at a moment, written every cycle rather than only on trades.

    A drawdown that happens entirely inside open positions never appears in a
    trade-only history, and that is precisely the drawdown a breaker exists to
    catch.
    """

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    engine = models.CharField(max_length=32, db_index=True)
    account_id = models.CharField(max_length=64, default="", blank=True)
    currency = models.CharField(max_length=16)

    balance = AmountField()
    equity = AmountField()
    margin_used = AmountField()
    margin_available = AmountField()
    open_position_count = models.IntegerField(default=0)

    as_of = UTCTimestampField(db_index=True)

    class Meta:
        db_table = "account_snapshots"
        indexes = [
            models.Index(fields=["engine", "as_of"], name="ix_account_engine_as_of")
        ]


class EngineStateRow(models.Model):
    """One row per engine. The state that must survive a restart.

    ``peak_equity`` is the important one. A drawdown breaker measures against
    the high-water mark, and an engine that re-seeds that mark from its current
    equity on startup wakes up believing it is at a new high — so a restart
    silently disarms the breaker, exactly when a crash has just happened.
    """

    engine = models.CharField(max_length=32, primary_key=True)
    status = EnumField(EngineStatus)
    is_enabled = models.BooleanField(default=False)

    peak_equity = NullableAmountField()
    currency = models.CharField(max_length=16, default="", blank=True)
    trading_day = models.CharField(max_length=10, default="", blank=True)
    """The venue's session date as ``YYYY-MM-DD``, not a UTC calendar day. A
    daily loss limit that resets at UTC midnight resets in the middle of the New
    York session."""
    day_realised_pnl = AmountField(default=0)
    day_trade_count = models.IntegerField(default=0)
    consecutive_losses = models.IntegerField(default=0)

    last_cycle_at = NullableUTCTimestampField()
    last_error = models.TextField(default="", blank=True)
    halted_reason = models.CharField(max_length=255, default="", blank=True)
    updated_at = NullableUTCTimestampField()

    class Meta:
        db_table = "engine_state"


class RiskEventRow(CreatedAt):
    """A queryable record of risk control intervening."""

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    engine = models.CharField(max_length=32, db_index=True)
    kind = EnumField(RiskEventKind, max_length=48, db_index=True)
    occurred_at = UTCTimestampField(db_index=True)
    symbol = models.CharField(max_length=32, default="", blank=True)
    detail = models.TextField(default="", blank=True)
    equity = NullableAmountField()
    threshold = NullableAmountField()
    observed = NullableAmountField()
    resolved_at = NullableUTCTimestampField()

    class Meta:
        db_table = "risk_events"


class NotificationRow(CreatedAt):
    """A message for a human, as delivered to the dashboard."""

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    severity = EnumField(Severity, db_index=True)
    title = models.CharField(max_length=255)
    body = models.TextField(default="", blank=True)
    engine = models.CharField(max_length=32, default="", blank=True, db_index=True)
    symbol = models.CharField(max_length=32, default="", blank=True)
    occurred_at = UTCTimestampField(db_index=True)
    context = JSONTextField(default=dict)
    acknowledged_at = NullableUTCTimestampField()

    class Meta:
        db_table = "notifications"


class CommandRow(CreatedAt):
    """An instruction from the dashboard, awaiting the trader process.

    The web process writes; the trader claims and executes. A claim is a
    conditional update from ``PENDING`` to ``CLAIMED``, so if two trader
    processes overlap during a deploy only one wins and the command runs once.
    """

    id = models.CharField(max_length=36, primary_key=True, default=new_id)
    kind = EnumField(CommandKind, max_length=48)
    engine = models.CharField(max_length=32, default="", blank=True, db_index=True)
    payload = JSONTextField(default=dict)

    status = EnumField(CommandStatus, db_index=True)
    requested_by = models.ForeignKey(
        UserRow,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        db_column="requested_by",
        related_name="commands",
    )
    expires_at = NullableUTCTimestampField()
    """After this, the command is expired rather than executed. A "close
    everything" that surfaces an hour late is more dangerous than one that never
    runs at all."""

    claimed_at = NullableUTCTimestampField()
    claimed_by = models.CharField(max_length=64, default="", blank=True)
    completed_at = NullableUTCTimestampField()
    error = models.TextField(default="", blank=True)

    class Meta:
        db_table = "commands"
        indexes = [
            models.Index(
                fields=["status", "created_at"], name="ix_commands_status_created"
            )
        ]

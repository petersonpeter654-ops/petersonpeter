"""The admin site.

Free, in the sense that the models were going to exist anyway — and the reason
the contrib apps earn their tables. It is also the most dangerous page in the
system, so the defaults are inverted: **everything is read-only unless there is
a reason it should not be.**

Trades, fills, signals and bars are history. Editing history in a form makes
every report downstream of it a fiction, and the fact that it is possible at all
is worse than the inconvenience of it not being. Only the operational rows —
instruments and engine state — can be changed here, and commands can be created
because queuing one is exactly what the control panel does.
"""

from __future__ import annotations

from typing import Any

from django.contrib import admin
from django.db.models import Model
from django.http import HttpRequest

from apex.storage.models import (
    AccountSnapshotRow,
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
    UserRow,
)


# The names Django puts in the <title>, the login page and the breadcrumb root.
# Set here rather than in a template so that the login page — the one page that
# renders before any of this system's own chrome is available — still says what
# it is. "Django site admin" on a page asking for the credentials to a trading
# account is the kind of detail that makes an operator hesitate.
admin.site.site_title = "Apex"
admin.site.site_header = "Apex"
admin.site.index_title = "Database"


class ReadOnly(admin.ModelAdmin[Any]):
    """A record of what happened, displayed and not editable.

    Deletion is disabled too. A trade removed from the history changes every
    figure computed from it, and the change leaves no trace of itself.
    """

    def has_add_permission(self, request: HttpRequest) -> bool:
        del request
        return False

    def has_change_permission(
        self, request: HttpRequest, obj: Model | None = None
    ) -> bool:
        del request, obj
        return False

    def has_delete_permission(
        self, request: HttpRequest, obj: Model | None = None
    ) -> bool:
        del request, obj
        return False


@admin.register(TradeRow)
class TradeAdmin(ReadOnly):
    list_display = ("closed_at", "engine", "symbol", "direction", "net_pnl", "exit_reason")
    list_filter = ("engine", "symbol", "exit_reason", "outcome")
    search_fields = ("symbol", "position_id", "strategy")
    date_hierarchy = "closed_at"


@admin.register(FillRow)
class FillAdmin(ReadOnly):
    list_display = ("executed_at", "engine", "symbol", "side", "quantity", "price")
    list_filter = ("engine", "symbol", "side")
    search_fields = ("broker_fill_id", "order_id", "client_order_id", "position_id")


@admin.register(SignalRow)
class SignalAdmin(ReadOnly):
    list_display = ("generated_at", "engine", "symbol", "strategy", "outcome", "score_total")
    list_filter = ("engine", "outcome", "strategy", "symbol")
    search_fields = ("symbol", "rejection_reason")


@admin.register(PositionRow)
class PositionAdmin(ReadOnly):
    list_display = ("opened_at", "engine", "symbol", "direction", "quantity", "is_open")
    list_filter = ("engine", "is_open", "symbol")


@admin.register(OrderRow)
class OrderAdmin(ReadOnly):
    list_display = ("submitted_at", "engine", "symbol", "side", "quantity", "status")
    list_filter = ("engine", "status", "symbol")
    search_fields = ("client_order_id", "broker_order_id")


@admin.register(AccountSnapshotRow)
class AccountSnapshotAdmin(ReadOnly):
    list_display = ("as_of", "engine", "equity", "balance", "open_position_count")
    list_filter = ("engine",)


# Bars are deliberately absent. Django's admin cannot register a model with a
# composite primary key, and the composite key on (symbol, timeframe, timestamp)
# is what makes a duplicate candle impossible at the storage layer — which is
# worth far more than a browsable table of several million rows nobody should be
# editing anyway.


@admin.register(RiskEventRow)
class RiskEventAdmin(ReadOnly):
    list_display = ("occurred_at", "engine", "kind", "symbol")
    list_filter = ("engine", "kind")


@admin.register(NotificationRow)
class NotificationAdmin(admin.ModelAdmin[NotificationRow]):
    """Editable in one respect only: an alert can be acknowledged."""

    list_display = ("occurred_at", "severity", "title", "engine", "acknowledged_at")
    list_filter = ("severity", "engine")
    fields = ("severity", "title", "body", "engine", "occurred_at", "acknowledged_at")
    readonly_fields = ("severity", "title", "body", "engine", "occurred_at")

    def has_add_permission(self, request: HttpRequest) -> bool:
        del request
        return False


@admin.register(EngineStateRow)
class EngineStateAdmin(admin.ModelAdmin[EngineStateRow]):
    """Editable, and the one place a stuck engine can be reset by hand.

    ``peak_equity`` is editable too, which is worth a warning: lowering it
    disarms the drawdown breaker exactly as effectively as the bug this system
    was designed to prevent. It is here because after a genuine deposit there is
    no other way to correct it.
    """

    list_display = ("engine", "status", "is_enabled", "peak_equity", "last_cycle_at")
    list_filter = ("status", "is_enabled")


@admin.register(InstrumentRow)
class InstrumentAdmin(admin.ModelAdmin[InstrumentRow]):
    list_display = ("symbol", "asset_class", "tick_size", "lot_size", "is_active")
    list_filter = ("asset_class", "is_active", "shortable")
    search_fields = ("symbol", "description")


@admin.register(CommandRow)
class CommandAdmin(admin.ModelAdmin[CommandRow]):
    """Queueable, because queuing one is what the control panel does."""

    list_display = ("created_at", "kind", "engine", "status", "claimed_by", "completed_at")
    list_filter = ("status", "kind", "engine")
    readonly_fields = ("status", "claimed_at", "claimed_by", "completed_at", "error")


@admin.register(UserRow)
class UserAdmin(admin.ModelAdmin[UserRow]):
    """Accounts, with the password field deliberately absent.

    A password set through a form here would be written straight into the hash
    column as plaintext. Resets go through ``manage.py changepassword``, which
    hashes.
    """

    list_display = ("email", "display_name", "role", "is_active", "last_login")
    list_filter = ("role", "is_active")
    search_fields = ("email", "display_name")
    fields = ("email", "display_name", "role", "is_active", "failed_login_count", "locked_until")

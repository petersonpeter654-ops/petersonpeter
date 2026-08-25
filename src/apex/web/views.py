"""The dashboard and the control plane.

Split down one line and only one: **looking versus acting**. Every read-only
page needs a session and changes nothing; every control needs an operator role
and queues a command. That boundary is the one an operator most needs to trust,
so it is enforced by a decorator on each view rather than by a convention.

Nothing here talks to a broker. The web process and the trader process share a
database and nothing else — a control writes a row and returns, and the trader
picks it up on its next cycle. That is what makes the dashboard safe to restart
during an incident, and it is why an operator pressing "flatten" sees a queued
command rather than a spinner attached to a venue's timeout.

**These views are synchronous.** Django's ORM is, and a view that must not await
cannot hold a transaction open across a network call by accident. See
:mod:`apex.storage.database` for the same reasoning applied to the trader.
"""

from __future__ import annotations

import os
from datetime import timedelta
from decimal import Decimal
from typing import Any

from django.contrib import messages
from django.contrib.auth import login as start_session
from django.contrib.auth import logout as end_session
from django.contrib.auth.decorators import login_required, user_passes_test
from django.db import transaction
from django.http import Http404, HttpRequest, HttpResponse, HttpResponseRedirect, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from apex.storage.enums import CommandKind
from apex.storage.models import CommandRow, UserRow
from apex.storage.repositories import (
    AccountRepository,
    CommandRepository,
    EngineStateRepository,
    NotificationRepository,
    PositionRepository,
    SignalRepository,
    TradeRepository,
)
from apex.web.forms import FlattenForm, LoginForm, RegisterForm

__all__ = ["control", "equity", "health", "login", "overview", "positions", "signals", "trades"]

STALE_AFTER = timedelta(minutes=10)
"""Silence beyond this marks an engine unhealthy on the overview.

An engine that never reports looks exactly like one that is running quietly, and
the difference is the whole reason anyone opens this page.
"""

COMMAND_TTL = timedelta(minutes=10)
"""How long a queued command stays valid.

A "flatten everything" that surfaces an hour after it was requested acts on a
market the operator was not looking at. Expiring is the safe failure.
"""


def operator_required(view: Any) -> Any:
    """Refuse anything that acts to an account that may only look."""
    return login_required(
        user_passes_test(lambda user: bool(getattr(user, "can_operate", False)))(view),
        login_url="/login",
    )


# ── Reading ─────────────────────────────────────────────────────────────────


@login_required(login_url="/login")
@require_GET
def overview(request: HttpRequest) -> HttpResponse:
    """The page an operator opens first, and often the only one they read.

    Deliberately shows the unglamorous numbers: what is open, what risk control
    has been doing, and whether each engine is still running. A dashboard that
    leads with a profit figure trains its reader to check the wrong thing.
    """
    now = timezone.now()
    refusals = SignalRepository().rejection_reasons(since=now - timedelta(days=1))
    return render(
        request,
        "web/overview.html",
        {
            "title": "Overview",
            "engines": EngineStateRepository().all_states(),
            "positions": PositionRepository().open_positions(),
            "alerts": NotificationRepository().unacknowledged_critical(),
            "refusals": sorted(refusals.items(), key=lambda item: -item[1]),
            "stale_before": now - STALE_AFTER,
            "now": now,
        },
    )


@login_required(login_url="/login")
@require_GET
def positions(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "web/positions.html",
        {"title": "Positions", "positions": PositionRepository().open_positions()},
    )


@login_required(login_url="/login")
@require_GET
def trades(request: HttpRequest) -> HttpResponse:
    repository = TradeRepository()
    return render(
        request,
        "web/trades.html",
        {
            "title": "Trades",
            "trades": repository.recent(limit=200),
            "totals": sorted(repository.realised_pnl().items()),
        },
    )



@login_required(login_url="/login")
@require_GET
def strategies(request: HttpRequest) -> HttpResponse:
    """Each strategy's record, against the thing it has to beat.

    Net P&L alone cannot answer whether a strategy is worth running. Every test
    in this project's research produced strategies that made money and still lost
    to holding the instrument — one made $447,762 and was the wrong decision in
    29 windows out of 30. So the benchmark column is the point of this page: what
    simply holding would have returned between the strategy's first entry and its
    last exit, on the same instrument.

    R is shown beside money because expectancy is measured in R, and because a
    strategy can be up in dollars while its average trade risks more than it
    makes.
    """
    rows = _strategy_rows()
    return render(
        request,
        "web/strategies.html",
        {"title": "Strategies", "rows": rows, "open_rows": _open_by_strategy()},
    )


def _strategy_rows() -> list[dict[str, object]]:
    """One row per strategy, with a hold-instead benchmark."""
    from collections import defaultdict

    from apex.storage.models import TradeRow

    by_strategy: dict[str, list[TradeRow]] = defaultdict(list)
    for trade in TradeRow.objects.all().order_by("closed_at"):
        by_strategy[trade.strategy or "(unattributed)"].append(trade)

    rows: list[dict[str, object]] = []
    for name, trades in sorted(by_strategy.items()):
        wins = [t for t in trades if Decimal(t.net_pnl) > 0]
        net = sum(Decimal(t.net_pnl) for t in trades)
        scored = [t for t in trades if t.r_multiple is not None]
        total_r = sum(Decimal(t.r_multiple) for t in scored)

        # What holding would have made instead: first entry to last exit, per
        # instrument, averaged. Long-only, which every strategy here is.
        per_symbol: dict[str, list[TradeRow]] = defaultdict(list)
        for trade in trades:
            per_symbol[trade.symbol].append(trade)
        holds = []
        for group in per_symbol.values():
            first, last = group[0], group[-1]
            entry = Decimal(first.entry_price)
            if entry > 0:
                holds.append((Decimal(last.exit_price) - entry) / entry * 100)
        benchmark = sum(holds) / len(holds) if holds else None

        # The strategy's own return on the same trades, as a percentage of the
        # notional it committed — comparable to the hold above.
        committed = sum(Decimal(t.quantity) * Decimal(t.entry_price) for t in trades)
        realised_pct = (net / committed * 100) if committed else None

        rows.append(
            {
                "name": name,
                "trades": len(trades),
                "wins": len(wins),
                "win_rate": (100.0 * len(wins) / len(trades)) if trades else 0.0,
                "net": net,
                "currency": trades[0].currency if trades else "",
                "total_r": total_r if scored else None,
                "avg_r": (total_r / len(scored)) if scored else None,
                "unscored": len(trades) - len(scored),
                "realised_pct": realised_pct,
                "benchmark": benchmark,
                "beat": (
                    None
                    if benchmark is None or realised_pct is None
                    else realised_pct > benchmark
                ),
                "symbols": ", ".join(sorted(per_symbol)),
            }
        )
    return rows


def _open_by_strategy() -> list[dict[str, object]]:
    from collections import defaultdict

    from apex.storage.models import PositionRow

    held: dict[str, list[PositionRow]] = defaultdict(list)
    for row in PositionRow.objects.filter(is_open=True):
        held[row.strategy or "(unattributed)"].append(row)
    return [
        {
            "name": name,
            "count": len(rows),
            "detail": "; ".join(
                f"{r.symbol} {r.quantity} @ {r.entry_price}" for r in rows
            ),
        }
        for name, rows in sorted(held.items())
    ]

@login_required(login_url="/login")
@require_GET
def signals(request: HttpRequest) -> HttpResponse:
    """Proposals, including the refused ones.

    The refused ones are the point. "Why is nothing being traded" is asked far
    more often than "why did this trade lose", and it cannot be answered from a
    list of trades that do not exist.
    """
    repository = SignalRepository()
    refusals = repository.rejection_reasons(since=timezone.now() - timedelta(days=7))
    return render(
        request,
        "web/signals.html",
        {
            "title": "Signals",
            "signals": repository.recent(limit=100),
            "refusals": sorted(refusals.items(), key=lambda item: -item[1]),
        },
    )


@login_required(login_url="/login")
@require_GET
def equity(request: HttpRequest) -> HttpResponse:
    engine = request.GET.get("engine", "forex")
    # Clamped rather than trusted. An unbounded day count is an unbounded scan
    # over the largest table an operator can reach from a query string.
    days = max(1, min(int(request.GET.get("days", 30) or 30), 365))
    curve = AccountRepository().curve(engine, since=timezone.now() - timedelta(days=days))
    return render(
        request,
        "web/equity.html",
        {
            "title": "Equity",
            "engine": engine,
            "points": [
                {"at": point.as_of.isoformat(), "equity": str(point.equity)}
                for point in curve
            ],
        },
    )


@require_GET
def health(request: HttpRequest) -> JsonResponse:
    """Liveness, without authentication.

    Unauthenticated on purpose: a health check that needs a session cannot be
    used by the thing that restarts the process. It reports only whether the
    database answers — no counts, no balances, nothing an unauthenticated caller
    could learn from.
    """
    del request
    from django.db import connection

    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            ok = cursor.fetchone() is not None
    except Exception:
        ok = False
    return JsonResponse({"status": "ok" if ok else "degraded"})


# ── Data for the live layer ─────────────────────────────────────────────────


@login_required(login_url="/login")
@require_GET
def state_json(request: HttpRequest) -> JsonResponse:
    """Everything the overview refreshes between page loads.

    One endpoint rather than several, because the page shows one moment: engine
    health, open positions and outstanding alerts fetched separately can
    disagree with each other, and a dashboard that contradicts itself is worse
    than one that updates a second later.

    Read-only and session-authenticated, like every other page here. It exists
    so an operator watching a screen sees a stop appear without pressing
    anything — not so that anything can be driven by script.
    """
    del request
    now = timezone.now()
    engines = EngineStateRepository().all_states()
    held = PositionRepository().open_positions()
    alerts = NotificationRepository().unacknowledged_critical()

    return JsonResponse(
        {
            "as_of": now.isoformat(),
            "engines": [
                {
                    "engine": row.engine,
                    "status": str(row.status.value),
                    "last_cycle_at": (
                        row.last_cycle_at.isoformat() if row.last_cycle_at else None
                    ),
                    "stale": (
                        row.last_cycle_at is None or row.last_cycle_at < now - STALE_AFTER
                    ),
                    "peak_equity": str(row.peak_equity) if row.peak_equity else None,
                    "currency": row.currency,
                    "day_realised_pnl": str(row.day_realised_pnl),
                    "day_trade_count": row.day_trade_count,
                    "halted_reason": row.halted_reason,
                }
                for row in engines
            ],
            "positions": [
                {
                    "id": row.id,
                    "engine": row.engine,
                    "symbol": row.symbol,
                    "direction": str(row.direction.value),
                    "quantity": str(row.quantity),
                    "entry_price": str(row.entry_price),
                    "stop_loss": str(row.stop_loss) if row.stop_loss else None,
                    "opened_at": row.opened_at.isoformat(),
                }
                for row in held
            ],
            "alerts": [
                {
                    "title": row.title,
                    "body": row.body,
                    "engine": row.engine,
                    "occurred_at": row.occurred_at.isoformat(),
                }
                for row in alerts
            ],
        }
    )


@login_required(login_url="/login")
@require_GET
def equity_json(request: HttpRequest) -> JsonResponse:
    """The equity curve, for the chart.

    Points only. The drawing happens in the browser from these numbers, which
    keeps the server honest: there is no rendered image that can disagree with
    the figures on the page beside it.
    """
    engine = request.GET.get("engine", "forex")
    days = max(1, min(int(request.GET.get("days", 30) or 30), 365))
    curve = AccountRepository().curve(engine, since=timezone.now() - timedelta(days=days))
    return JsonResponse(
        {
            "engine": engine,
            "days": days,
            "points": [
                {"at": point.as_of.isoformat(), "equity": str(point.equity)}
                for point in curve
            ],
        }
    )


# ── Access ──────────────────────────────────────────────────────────────────


def login(request: HttpRequest) -> HttpResponse:
    """Sign in.

    The failure message is identical whether the address is unknown, the
    password is wrong or the account is locked. Distinguishing them tells an
    attacker which addresses are registered, and that is the one piece of
    information a login page gives away for free.
    """
    if request.user.is_authenticated:
        return redirect("/")

    form = LoginForm(request.POST or None, request=request)
    if request.method == "POST" and form.is_valid():
        start_session(request, form.user)
        return redirect(request.GET.get("next") or "/")
    return render(request, "web/login.html", {"title": "Sign in", "form": form})


def register(request: HttpRequest) -> HttpResponse:
    """Create an account.

    The first account is an admin and every later one is a viewer. Someone has
    to be able to act on a fresh deployment, and everyone after that should have
    to be promoted deliberately — an open registration form that grants control
    of a trading system is not a registration form.
    """
    form = RegisterForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        start_session(request, user)
        return redirect("/")
    return render(request, "web/register.html", {"title": "Register", "form": form})


@require_POST
def logout(request: HttpRequest) -> HttpResponse:
    end_session(request)
    return redirect("/login")


# ── Acting ──────────────────────────────────────────────────────────────────


ACTIONS = {
    "start": CommandKind.START_ENGINE,
    "stop": CommandKind.STOP_ENGINE,
    "pause": CommandKind.PAUSE_ENGINE,
    "resume": CommandKind.RESUME_ENGINE,
    "reconcile": CommandKind.RECONCILE,
    "hold-orders": CommandKind.HOLD_ORDERS,
    "release-orders": CommandKind.RELEASE_ORDERS,
}
"""What an operator may ask an engine to do.

Named here rather than parsed from the URL so an unknown action is a 404 rather
than a command nobody handles sitting in the queue until it expires.
"""


@operator_required
@require_GET
def control(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "web/control.html",
        {
            "title": "Control",
            "engines": EngineStateRepository().all_states(),
            "configured": _configured_engines(),
            "history": CommandRepository().history(limit=25),
            "flatten": FlattenForm(),
            "actions": list(ACTIONS),
        },
    )


def _configured_engines() -> list[dict[str, object]]:
    """What each engine was STARTED with, read from the config on disk.

    The status pill says whether an engine is running; it cannot say whether
    that engine is allowed to place an order, what it trades, or how large a
    position it would take. Those live in the config file, and an operator
    deciding whether to hold orders needs them on the same screen as the button.

    A config that fails to load is reported rather than raised: the control page
    is where someone goes when things are wrong, and it should not be the second
    thing that is broken.
    """
    from apex.config.loader import load_config
    from apex.storage.models import PositionRow

    try:
        # The config this process was started with, first. APEX_CONFIG_PATH is
        # a default for tools launched without one and points at the shipped
        # template, where every engine is disabled — reading it here reported
        # three disabled engines while the trader beside them was trading.
        path = (
            os.environ.get("APEX_ACTIVE_CONFIG")
            or os.environ.get("APEX_CONFIG_PATH")
            or "config/exness-demo.yaml"
        )
        config = load_config(path)
    except Exception as error:  # pragma: no cover - defensive on a diagnostic page
        return [{"name": "config could not be read", "detail": str(error)}]

    held: dict[str, int] = {}
    for row in PositionRow.objects.filter(is_open=True):
        held[row.engine] = held.get(row.engine, 0) + 1

    rows: list[dict[str, object]] = []
    for name, engine in config.engines.items():
        # Carried on every row so the page can name the file it read. A panel
        # that shows the wrong config confidently is worse than one that shows
        # nothing.
        risk = engine.risk
        exposure = risk.target_exposure
        rows.append(
            {
                "name": name,
                "enabled": engine.enabled,
                "dry_run": engine.dry_run,
                "mode": str(config.mode),
                "instruments": ", ".join(engine.instruments) or "(screener)",
                "strategies": ", ".join(s.id for s in engine.strategies if s.enabled),
                "slots": risk.max_concurrent_positions,
                "per_strategy": risk.max_positions_per_strategy or "—",
                "exposure": exposure,
                "max_exposure": (
                    None if exposure is None else exposure * risk.max_concurrent_positions
                ),
                "open": held.get(name, 0),
                "source": path,
            }
        )
    return rows


@operator_required
@require_POST
def engine_action(request: HttpRequest, engine: str, action: str) -> HttpResponse:
    """Start, stop, pause or resume one engine.

    Pausing is not stopping: a paused engine keeps managing its open positions
    and only stops opening new ones. Stopping an engine that holds positions
    leaves them unmanaged, which is why the two are separate actions rather than
    a toggle.
    """
    kind = ACTIONS.get(action)
    if kind is None:
        raise Http404(f"unknown action {action!r}")
    _queue(request, kind=kind, engine=engine)
    messages.success(request, f"{action} queued for {engine}")
    return redirect(reverse("control"))


@operator_required
@require_POST
def close_position(request: HttpRequest, position_id: str) -> HttpResponse:
    held = PositionRepository().get(position_id)
    if held is None or not held.is_open:
        raise Http404("no such open position")
    _queue(
        request,
        kind=CommandKind.CLOSE_POSITION,
        engine=held.engine,
        payload={"position_id": position_id},
    )
    messages.success(request, f"close queued for {held.symbol}")
    return redirect(reverse("positions"))


@operator_required
@require_POST
def flatten(request: HttpRequest) -> HttpResponse:
    """Close every open position.

    Requires typing the word ``FLATTEN``. A confirmation dialog is dismissed by
    reflex; typing a word is not, and this is the one control that cannot be
    undone by clicking it again.
    """
    form = FlattenForm(request.POST)
    if not form.is_valid():
        return render(
            request,
            "web/control.html",
            {
                "title": "Control",
                "engines": EngineStateRepository().all_states(),
                "history": CommandRepository().history(limit=25),
                "flatten": form,
                "actions": list(ACTIONS),
            },
            status=400,
        )
    _queue(
        request,
        kind=CommandKind.CLOSE_ALL_POSITIONS,
        engine=form.cleaned_data["engine"],
    )
    messages.success(request, "flatten queued")
    return redirect(reverse("control"))


def _queue(
    request: HttpRequest,
    *,
    kind: CommandKind,
    engine: str,
    payload: dict[str, object] | None = None,
) -> CommandRow:
    """Write one instruction for the trader to pick up.

    Every command carries an expiry and the account that asked for it. The
    expiry because a stale instruction is dangerous rather than merely useless;
    the account because "who flattened the book at 3am" is a question that gets
    asked.
    """
    now = timezone.now()
    user = request.user
    with transaction.atomic():
        return CommandRepository().enqueue(
            CommandRow(
                kind=kind,
                engine=engine,
                payload=payload or {},
                requested_by_id=user.pk if isinstance(user, UserRow) else None,
                expires_at=now + COMMAND_TTL,
            )
        )


def redirect_home(request: HttpRequest) -> HttpResponseRedirect:
    del request
    return redirect("/")

"""Enumerations that belong to storage rather than to the domain.

The domain has its own — direction, order side, exit reason — because those are
facts about trading. These are facts about *this system*: what an operator can
ask for, what state an engine is in, what happened to a proposal. Nothing in
``apex.domain`` imports them, and that separation is what keeps the trading
logic portable to a deployment shaped differently from this one.

Every one is a ``StrEnum`` whose value is what gets stored. ``"long"``, not
``"LONG"`` and not ``1`` — so a person reading the database directly at three in
the morning sees the same string the code and the JSON API use, and an added
member costs neither a migration nor a lock.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "CommandKind",
    "CommandStatus",
    "EngineStatus",
    "RiskEventKind",
    "SignalOutcome",
    "UserRole",
]


class UserRole(StrEnum):
    """What an account may do.

    Three, and the boundary that matters is between the first two and the third:
    ``viewer`` may look and nothing else. Everything that acts is gated on
    :attr:`~apex.storage.models.UserRow.can_operate`, which is the only place
    that boundary is expressed.
    """

    ADMIN = "admin"
    OPERATOR = "operator"
    VIEWER = "viewer"


class EngineStatus(StrEnum):
    """Where an engine is in its lifecycle.

    ``paused`` is not ``stopped`` and the difference is deliberate: a paused
    engine keeps managing its open positions and only stops opening new ones,
    while a stopped one leaves them unmanaged. Collapsing the two into a toggle
    is how an operator flattens a book by accident.
    """

    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    HALTED = "halted"
    """Stopped by the system rather than by a person, and not restarted
    automatically. A halt means something disagreed about reality — usually
    reconciliation — and resuming without a human looking would compound it."""


class SignalOutcome(StrEnum):
    """What became of a proposal.

    Refused proposals are kept and this field is why. "Why is nothing being
    traded" is asked far more often than "why did this trade lose", and it
    cannot be answered from a table of trades that do not exist.
    """

    PROPOSED = "proposed"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EXPIRED = "expired"


class CommandKind(StrEnum):
    """What the dashboard can ask the trader to do.

    A closed set, checked before a row is written. An unknown action is a 404 at
    the web layer rather than a command nobody handles sitting in the queue
    until it expires.
    """

    START_ENGINE = "start_engine"
    STOP_ENGINE = "stop_engine"
    PAUSE_ENGINE = "pause_engine"
    RESUME_ENGINE = "resume_engine"
    HOLD_ORDERS = "hold_orders"
    """Keep deciding, stop submitting. The engine scores, sizes, refuses and
    records exactly as it would live and stops at the order — the `dry_run`
    switch, reachable without editing a config file and restarting."""
    RELEASE_ORDERS = "release_orders"
    """Submit again."""
    CLOSE_POSITION = "close_position"
    CLOSE_ALL_POSITIONS = "close_all_positions"
    MOVE_STOP = "move_stop"
    RECONCILE = "reconcile"


class CommandStatus(StrEnum):
    """How far a queued instruction got.

    ``claimed`` exists so that two trader processes overlapping during a deploy
    cannot both execute the same command — the claim is a conditional update
    from ``pending``, and only one wins.
    """

    PENDING = "pending"
    CLAIMED = "claimed"
    COMPLETED = "completed"
    FAILED = "failed"
    EXPIRED = "expired"
    """Its deadline passed before anything picked it up. A "close everything"
    that surfaces an hour late acts on a market nobody was looking at, so
    expiring is the safe failure."""


class RiskEventKind(StrEnum):
    """Which control intervened.

    Recorded so that "risk control is blocking everything" is a query rather
    than an afternoon spent reading logs.
    """

    DAILY_LOSS_LIMIT = "daily_loss_limit"
    DRAWDOWN_LIMIT = "drawdown_limit"
    EXPOSURE_LIMIT = "exposure_limit"
    CORRELATION_LIMIT = "correlation_limit"
    MARGIN_FLOOR = "margin_floor"
    CONSECUTIVE_LOSSES = "consecutive_losses"
    MANUAL_HALT = "manual_halt"
    RECONCILIATION_MISMATCH = "reconciliation_mismatch"

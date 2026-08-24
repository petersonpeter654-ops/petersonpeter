"""Orchestration: the layer that decides when things happen.

The domain knows what a trade *is*; the adapters know how to talk to a venue.
This layer knows the order of operations, and that order is where most of the
value sits.

* :mod:`~apex.application.engine` — the cycle. Manage before you open;
  reconcile before you trade; one clock and one market view per pass.
* :mod:`~apex.application.portfolio` — the seam between the broker's view and
  the risk manager's, and the home of state that must survive a restart.
* :mod:`~apex.application.reconciler` — do we and the venue agree about what is
  open. Disagreement halts trading.
* :mod:`~apex.application.trade_manager` — what to do with positions already
  open, expressed as a plan rather than as calls.

Everything here holds ports, never adapters. Three engines run in production —
forex, crypto, stocks — sharing no state, so one halting takes nothing else
down.
"""

from __future__ import annotations

from apex.application.engine import CycleResult, Engine, EngineConfig, refusal_counts
from apex.application.filters import EventFilter, FilterVerdict
from apex.application.portfolio import Portfolio, SessionState
from apex.application.reconciler import (
    Discrepancy,
    DiscrepancyKind,
    Reconciler,
    ReconciliationReport,
)
from apex.application.screener import (
    ScreeningCriteria,
    ScreenResult,
    Universe,
    UniverseScreener,
)
from apex.application.trade_manager import (
    ActionKind,
    ManagementPolicy,
    PositionAction,
    TradeManager,
)

__all__ = [
    "ActionKind",
    "CycleResult",
    "Discrepancy",
    "DiscrepancyKind",
    "Engine",
    "EngineConfig",
    "EventFilter",
    "FilterVerdict",
    "ManagementPolicy",
    "Portfolio",
    "PositionAction",
    "Reconciler",
    "ReconciliationReport",
    "ScreenResult",
    "ScreeningCriteria",
    "SessionState",
    "TradeManager",
    "Universe",
    "UniverseScreener",
    "refusal_counts",
]

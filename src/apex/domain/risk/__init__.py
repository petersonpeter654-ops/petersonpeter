"""Risk control: the only authority over size and the only power to refuse.

Kept in the domain, and pure, for the same reason the rest of the domain is:
the decision must be identical in a backtest and in production. A risk manager
that could read a database could return a different answer for the same inputs,
and the backtest would stop being evidence.

Read :mod:`~apex.domain.risk.limits` first for the bounds and the vocabulary of
refusal, then :mod:`~apex.domain.risk.manager` for how they are applied.
"""

from __future__ import annotations

from apex.domain.risk.limits import RiskLimits, VetoReason
from apex.domain.risk.manager import RiskDecision, RiskManager, RiskState

__all__ = [
    "RiskDecision",
    "RiskLimits",
    "RiskManager",
    "RiskState",
    "VetoReason",
]

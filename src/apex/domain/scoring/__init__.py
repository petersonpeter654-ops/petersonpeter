"""Scoring: how good is this setup?

A strategy decides whether a setup exists; scoring decides how good it is. The
separation matters because it lets two strategies be compared — a 78 from the
breakout and a 78 from the pullback mean roughly the same thing, because both
were computed from the same questions.

The rule that makes a score informative is that **every component must be able
to score zero**. A component whose maximum is guaranteed by the strategy's own
entry conditions contributes a constant, and a constant is not a measurement.
The previous system had most of its hundred points in that state.

* :mod:`~apex.domain.scoring.evidence` — the questions.
* :mod:`~apex.domain.scoring.scorecard` — assembling them.
"""

from __future__ import annotations

from apex.domain.scoring.evidence import (
    Evidence,
    MomentumPosture,
    RewardQuality,
    SetupContext,
    StructureAlignment,
    TrendAlignment,
    TrendStrength,
    VolatilityRegime,
    VolumeConfirmation,
)
from apex.domain.scoring.scorecard import Scorecard, weights_of

__all__ = [
    "Evidence",
    "MomentumPosture",
    "RewardQuality",
    "Scorecard",
    "SetupContext",
    "StructureAlignment",
    "TrendAlignment",
    "TrendStrength",
    "VolatilityRegime",
    "VolumeConfirmation",
    "weights_of",
]

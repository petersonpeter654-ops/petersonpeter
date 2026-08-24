"""Assembling evidence into a score.

A scorecard is an ordered list of evidence components plus the arithmetic that
turns them into a :class:`~apex.domain.signal.Score`. It exists so that adding a
question to a strategy is a one-line change, and so that the questions a
strategy asks are inspectable without reading its evaluation logic.

The weighting lives in each component's ``max_points``. The total is normalised
to 100 by :class:`~apex.domain.signal.Score`, so those numbers express relative
importance and nothing else — a scorecard whose components sum to 90 and one
whose components sum to 180 produce identical totals for identical evidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from apex.domain.scoring.evidence import Evidence, SetupContext
from apex.domain.signal import Score, ScoreComponent
from apex.errors import DomainError

__all__ = ["Scorecard"]


@dataclass(frozen=True, slots=True)
class Scorecard:
    """The questions one strategy asks of every setup it proposes.

    Raises:
        DomainError: if two components share a name, or if the card is empty.
            Duplicate names are the specific defect that let the previous
            system's scoring double-count one piece of evidence under two
            headings, inflating a total that looked bounded.
    """

    components: tuple[Evidence, ...]

    def __post_init__(self) -> None:
        if not self.components:
            raise DomainError(
                "a scorecard needs at least one component; an empty one would "
                "score every setup identically"
            )
        names = [component.name for component in self.components]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise DomainError(
                f"scorecard has duplicate component names: {sorted(duplicates)}. "
                "The same evidence counted twice inflates a total that is "
                "supposed to be bounded."
            )

    @classmethod
    def of(cls, *components: Evidence) -> Scorecard:
        return cls(tuple(components))

    @property
    def available_points(self) -> float:
        return sum(component.max_points for component in self.components)

    def assess(self, context: SetupContext) -> Score:
        """Ask every question and collect the answers.

        A component that raises is fatal rather than skipped. Dropping it would
        silently change the denominator — the same setup would score 78 out of
        90 one cycle and 78 out of 70 the next — and a score that means
        different things on different bars is worse than no score.
        """
        assessed: list[ScoreComponent] = []
        for component in self.components:
            result = component.assess(context)
            if result.name != component.name:
                raise DomainError(
                    f"{type(component).__name__} declares the name {component.name!r} "
                    f"but returned {result.name!r}; the stored breakdown would not "
                    "match the card that produced it"
                )
            assessed.append(result)
        return Score.of(*assessed)

    def explain(self, context: SetupContext) -> list[str]:
        """One human-readable line per component.

        What the dashboard shows and what a rationale is built from. A total of
        72 says nothing about which evidence was missing, and the missing part
        is the only part worth acting on.
        """
        score = self.assess(context)
        return [
            f"{component.name}: {component.points:.1f}/{component.max_points:.0f}"
            f" — {component.detail}"
            for component in score.components
        ]


def weights_of(components: Sequence[Evidence]) -> dict[str, float]:
    """Each component's share of the available points, for display.

    Useful when tuning: the intuition about which evidence dominates a scorecard
    is often wrong once the numbers are laid out.
    """
    total = sum(component.max_points for component in components)
    if total <= 0:
        raise DomainError("scorecard components must offer some points between them")
    return {component.name: component.max_points / total for component in components}

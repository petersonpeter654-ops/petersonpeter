"""Reconciliation: does our record match the broker's?

Run at startup and periodically after. It answers one question — *do we and the
venue agree about what is open* — and the answer decides whether the engine is
allowed to trade at all.

**Disagreement halts trading.** Not "logs a warning and continues". Every risk
decision is computed from the position list: how many are open, how much is at
stake, whether this instrument is already held. A list that is wrong makes every
one of those answers wrong in the same direction, and the usual result is
doubling a position that was already open.

**The broker is the source of truth about existence.** It holds the money. Where
the two disagree about *whether* a position exists, the broker is right and our
record is stale. Where they disagree about size, neither is trusted — that is
the shape of a partial fill nobody recorded, and guessing which is right is how
a half-closed position gets closed twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from apex.domain.order import Position

__all__ = ["Discrepancy", "DiscrepancyKind", "Reconciler", "ReconciliationReport"]


class DiscrepancyKind(StrEnum):
    """What kind of disagreement was found."""

    UNKNOWN_TO_US = "unknown_to_us"
    """The broker holds a position we have no record of.

    Usually a fill that landed while the engine was down, or an order we
    submitted and never saw acknowledged. Money is at risk with no stop being
    managed, which makes this the most urgent kind."""

    MISSING_AT_BROKER = "missing_at_broker"
    """We think we hold something the broker does not.

    Usually it closed while we were down — a stop filled overnight. Less urgent
    than the reverse, because nothing is unmanaged, but our exposure figures are
    overstated until it is cleared."""

    QUANTITY_MISMATCH = "quantity_mismatch"
    """Both agree the position exists and disagree about its size.

    A partial fill or partial close that was not recorded. Neither figure is
    trusted."""

    DIRECTION_MISMATCH = "direction_mismatch"
    """Both agree it exists and disagree about which way it points.

    Should be impossible. It means a close-and-reverse was recorded as one leg,
    and every stop being managed for it is on the wrong side."""


@dataclass(frozen=True, slots=True)
class Discrepancy:
    """One disagreement, with enough detail to act on it."""

    kind: DiscrepancyKind
    symbol: str
    detail: str
    position_id: str = ""
    ours: Decimal | None = None
    theirs: Decimal | None = None

    def __str__(self) -> str:
        return f"{self.kind} on {self.symbol}: {self.detail}"


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    """The outcome of a comparison."""

    matched: tuple[str, ...] = field(default_factory=tuple)
    discrepancies: tuple[Discrepancy, ...] = field(default_factory=tuple)

    @property
    def is_clean(self) -> bool:
        return not self.discrepancies

    @property
    def unmanaged(self) -> tuple[Discrepancy, ...]:
        """Positions at the broker with nothing managing their stops.

        The subset that is actively dangerous rather than merely wrong.
        """
        return tuple(
            d for d in self.discrepancies if d.kind is DiscrepancyKind.UNKNOWN_TO_US
        )

    def summary(self) -> str:
        if self.is_clean:
            return f"{len(self.matched)} positions reconciled"
        counts: dict[DiscrepancyKind, int] = {}
        for discrepancy in self.discrepancies:
            counts[discrepancy.kind] = counts.get(discrepancy.kind, 0) + 1
        parts = ", ".join(f"{count} {kind}" for kind, count in sorted(counts.items()))
        return f"{len(self.matched)} matched, {parts}"


class Reconciler:
    """Compares our position record against the broker's.

    Args:
        quantity_tolerance: How much size difference to accept before calling it
            a mismatch. Not zero, because venues round lot sizes and report them
            back at their own precision; a hard equality check would flag every
            position on brokers that do. Kept small enough that a genuine
            partial fill cannot hide inside it.
    """

    def __init__(self, *, quantity_tolerance: Decimal = Decimal("0.0000001")) -> None:
        self.quantity_tolerance = quantity_tolerance

    def reconcile(
        self,
        *,
        broker_positions: list[Position],
        local_positions: list[Position],
    ) -> ReconciliationReport:
        """Compare two position lists.

        Matched on the broker's own position id where both sides have one, and
        on symbol otherwise. Broker ids are the reliable key — a symbol can host
        two positions on a hedging account, and matching on symbol there pairs
        the wrong ones together.
        """
        theirs = {self._key(position): position for position in broker_positions}
        ours = {self._key(position): position for position in local_positions}

        matched: list[str] = []
        discrepancies: list[Discrepancy] = []

        for key, their_position in theirs.items():
            our_position = ours.get(key)
            if our_position is None:
                discrepancies.append(
                    Discrepancy(
                        kind=DiscrepancyKind.UNKNOWN_TO_US,
                        symbol=their_position.instrument.symbol,
                        position_id=their_position.position_id,
                        theirs=their_position.quantity,
                        detail=(
                            f"the broker holds {their_position.quantity} "
                            f"{their_position.direction} with no local record; nothing "
                            "is managing its stop"
                        ),
                    )
                )
                continue

            if our_position.direction is not their_position.direction:
                discrepancies.append(
                    Discrepancy(
                        kind=DiscrepancyKind.DIRECTION_MISMATCH,
                        symbol=their_position.instrument.symbol,
                        position_id=their_position.position_id,
                        detail=(
                            f"we record {our_position.direction} but the broker holds "
                            f"{their_position.direction}; every stop being managed for "
                            "this position is on the wrong side"
                        ),
                    )
                )
                continue

            difference = abs(our_position.quantity - their_position.quantity)
            if difference > self.quantity_tolerance:
                discrepancies.append(
                    Discrepancy(
                        kind=DiscrepancyKind.QUANTITY_MISMATCH,
                        symbol=their_position.instrument.symbol,
                        position_id=their_position.position_id,
                        ours=our_position.quantity,
                        theirs=their_position.quantity,
                        detail=(
                            f"we record {our_position.quantity} and the broker holds "
                            f"{their_position.quantity}; a partial fill or close went "
                            "unrecorded and neither figure is trusted"
                        ),
                    )
                )
                continue

            matched.append(their_position.instrument.symbol)

        for key, our_position in ours.items():
            if key not in theirs:
                discrepancies.append(
                    Discrepancy(
                        kind=DiscrepancyKind.MISSING_AT_BROKER,
                        symbol=our_position.instrument.symbol,
                        position_id=our_position.position_id,
                        ours=our_position.quantity,
                        detail=(
                            f"we record {our_position.quantity} "
                            f"{our_position.direction} but the broker holds nothing; it "
                            "most likely closed while the engine was down"
                        ),
                    )
                )

        return ReconciliationReport(
            matched=tuple(sorted(matched)), discrepancies=tuple(discrepancies)
        )

    @staticmethod
    def _key(position: Position) -> str:
        """Prefer the broker's own id; fall back to the symbol.

        The fallback matters for a broker that nets positions and reports no
        per-position id — MT5 in netting mode, for instance — where the symbol
        genuinely is the identity.
        """
        return position.broker_position_id or position.instrument.symbol

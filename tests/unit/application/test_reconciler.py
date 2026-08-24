"""Tests for reconciliation.

Every case here is a way the engine's picture of the world can come apart from
the broker's, and each one is dangerous in its own way. The point of the module
under test is that none of them resolves silently: a disagreement is named,
classified, and halts trading.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from apex.application.reconciler import DiscrepancyKind, Reconciler
from apex.domain.instrument import default_registry
from apex.domain.order import Position
from apex.domain.types import Direction

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
GBPUSD = REGISTRY.get("GBP_USD")
NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


def position(
    *,
    instrument: object = EURUSD,
    direction: Direction = Direction.LONG,
    quantity: str = "10000",
    broker_id: str = "b-1",
    identifier: str = "p-1",
) -> Position:
    return Position(
        position_id=identifier,
        instrument=instrument,  # type: ignore[arg-type]
        direction=direction,
        quantity=Decimal(quantity),
        entry_price=Decimal("1.10000"),
        opened_at=NOW,
        broker_position_id=broker_id,
    )


class TestAgreement:
    def test_identical_lists_reconcile_clean(self) -> None:
        reconciler = Reconciler()
        report = reconciler.reconcile(
            broker_positions=[position()], local_positions=[position()]
        )
        assert report.is_clean
        assert report.matched == ("EUR_USD",)

    def test_two_empty_lists_reconcile_clean(self) -> None:
        report = Reconciler().reconcile(broker_positions=[], local_positions=[])
        assert report.is_clean
        assert report.summary() == "0 positions reconciled"

    def test_a_tiny_rounding_difference_is_tolerated(self) -> None:
        """Venues round lot sizes and report them back at their own precision. A
        hard equality check would flag every position on brokers that do."""
        report = Reconciler(quantity_tolerance=Decimal("0.01")).reconcile(
            broker_positions=[position(quantity="10000.005")],
            local_positions=[position(quantity="10000")],
        )
        assert report.is_clean


class TestDisagreement:
    def setup_method(self) -> None:
        self.reconciler = Reconciler()

    def test_a_position_the_broker_holds_and_we_do_not_is_flagged_unmanaged(self) -> None:
        """The most urgent kind. Money is at risk with nothing managing its stop."""
        report = self.reconciler.reconcile(
            broker_positions=[position()], local_positions=[]
        )
        assert not report.is_clean
        assert report.discrepancies[0].kind is DiscrepancyKind.UNKNOWN_TO_US
        assert report.unmanaged
        assert "nothing is managing its stop" in report.discrepancies[0].detail

    def test_a_position_we_hold_and_the_broker_does_not_is_flagged(self) -> None:
        """Usually a stop that filled while the engine was down. Less urgent, but
        every exposure figure is overstated until it is cleared."""
        report = self.reconciler.reconcile(
            broker_positions=[], local_positions=[position()]
        )
        assert report.discrepancies[0].kind is DiscrepancyKind.MISSING_AT_BROKER
        assert not report.unmanaged

    def test_a_size_difference_trusts_neither_figure(self) -> None:
        report = self.reconciler.reconcile(
            broker_positions=[position(quantity="5000")],
            local_positions=[position(quantity="10000")],
        )
        found = report.discrepancies[0]
        assert found.kind is DiscrepancyKind.QUANTITY_MISMATCH
        assert found.ours == Decimal(10_000)
        assert found.theirs == Decimal(5_000)
        assert "neither figure is trusted" in found.detail

    def test_a_direction_difference_is_called_out_separately(self) -> None:
        """Should be impossible, and if it happens every stop being managed for
        that position is on the wrong side."""
        report = self.reconciler.reconcile(
            broker_positions=[position(direction=Direction.SHORT)],
            local_positions=[position(direction=Direction.LONG)],
        )
        assert report.discrepancies[0].kind is DiscrepancyKind.DIRECTION_MISMATCH
        assert "wrong side" in report.discrepancies[0].detail

    def test_several_disagreements_are_all_reported(self) -> None:
        """Not just the first. An operator resolving this needs the whole picture,
        and fixing one at a time across restarts is how the second gets missed."""
        report = self.reconciler.reconcile(
            broker_positions=[position(broker_id="b-1")],
            local_positions=[position(instrument=GBPUSD, broker_id="b-2", identifier="p-2")],
        )
        kinds = {d.kind for d in report.discrepancies}
        assert kinds == {DiscrepancyKind.UNKNOWN_TO_US, DiscrepancyKind.MISSING_AT_BROKER}

    def test_the_summary_counts_by_kind(self) -> None:
        report = self.reconciler.reconcile(
            broker_positions=[position(broker_id="b-1"), position(broker_id="b-2")],
            local_positions=[],
        )
        assert "2 unknown_to_us" in report.summary()


class TestMatching:
    def test_positions_are_matched_on_the_brokers_own_id(self) -> None:
        """A hedging account can hold two positions in one symbol. Matching on
        symbol there pairs the wrong ones together and reports both as fine."""
        reconciler = Reconciler()
        report = reconciler.reconcile(
            broker_positions=[
                position(broker_id="b-1", quantity="10000"),
                position(broker_id="b-2", quantity="5000", identifier="p-2"),
            ],
            local_positions=[
                position(broker_id="b-2", quantity="5000", identifier="p-2"),
                position(broker_id="b-1", quantity="10000"),
            ],
        )
        assert report.is_clean

    def test_matching_falls_back_to_symbol_when_there_is_no_broker_id(self) -> None:
        """Netting accounts report no per-position id, and there the symbol
        genuinely is the identity."""
        report = Reconciler().reconcile(
            broker_positions=[position(broker_id="")],
            local_positions=[position(broker_id="")],
        )
        assert report.is_clean

"""Tests for the core enumerations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.domain.types import (
    AssetClass,
    Direction,
    ExitReason,
    OrderSide,
    OrderStatus,
    Timeframe,
)
from apex.errors import DomainError


class TestDirection:
    def test_sign_lets_pnl_be_written_once(self) -> None:
        assert Direction.LONG.sign == 1
        assert Direction.SHORT.sign == -1

    def test_opposite(self) -> None:
        assert Direction.LONG.opposite is Direction.SHORT
        assert Direction.SHORT.opposite is Direction.LONG

    def test_a_long_opens_with_a_buy_and_closes_with_a_sell(self) -> None:
        """Conflating these is how a 'close' doubles a position instead."""
        assert Direction.LONG.entry_side is OrderSide.BUY
        assert Direction.LONG.exit_side is OrderSide.SELL

    def test_a_short_opens_with_a_sell_and_closes_with_a_buy(self) -> None:
        assert Direction.SHORT.entry_side is OrderSide.SELL
        assert Direction.SHORT.exit_side is OrderSide.BUY

    def test_profit_test_is_inverted_for_a_short(self) -> None:
        entry, lower = Decimal(100), Decimal(95)
        assert not Direction.LONG.is_favourable(entry, lower)
        assert Direction.SHORT.is_favourable(entry, lower)

    def test_equal_price_is_not_favourable_either_way(self) -> None:
        price = Decimal(100)
        assert not Direction.LONG.is_favourable(price, price)
        assert not Direction.SHORT.is_favourable(price, price)


class TestOrderSide:
    def test_opening_direction_maps_from_side(self) -> None:
        assert OrderSide.BUY.as_opening_direction() is Direction.LONG
        assert OrderSide.SELL.as_opening_direction() is Direction.SHORT

    def test_opposite(self) -> None:
        assert OrderSide.BUY.opposite is OrderSide.SELL


class TestOrderStatus:
    @pytest.mark.parametrize(
        "status",
        [
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
        ],
    )
    def test_terminal_states_cannot_transition(self, status: OrderStatus) -> None:
        assert status.is_terminal
        assert not status.is_live

    @pytest.mark.parametrize(
        "status",
        [OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED],
    )
    def test_live_states_still_consume_buying_power(self, status: OrderStatus) -> None:
        assert status.is_live
        assert not status.is_terminal


class TestAssetClass:
    def test_only_crypto_trades_continuously(self) -> None:
        assert AssetClass.CRYPTO.trades_continuously
        for other in (AssetClass.FOREX, AssetClass.STOCK, AssetClass.METAL, AssetClass.INDEX):
            assert not other.trades_continuously

    def test_anything_that_closes_can_gap_through_a_stop(self) -> None:
        assert AssetClass.STOCK.can_gap
        assert AssetClass.FOREX.can_gap
        assert not AssetClass.CRYPTO.can_gap


class TestExitReason:
    def test_a_gap_through_a_stop_is_classified_adverse(self) -> None:
        assert ExitReason.GAP_THROUGH_STOP.is_adverse

    def test_taking_profit_is_not_adverse(self) -> None:
        assert not ExitReason.TAKE_PROFIT.is_adverse

    def test_gap_is_recorded_separately_from_a_clean_stop(self) -> None:
        """The difference between them is real money and must not be averaged away."""
        assert len({ExitReason.GAP_THROUGH_STOP, ExitReason.STOP_LOSS}) == 2


class TestTimeframeDuration:
    @pytest.mark.parametrize(
        ("timeframe", "expected"),
        [
            (Timeframe.M1, timedelta(minutes=1)),
            (Timeframe.M5, timedelta(minutes=5)),
            (Timeframe.M15, timedelta(minutes=15)),
            (Timeframe.M30, timedelta(minutes=30)),
            (Timeframe.H1, timedelta(hours=1)),
            (Timeframe.H4, timedelta(hours=4)),
            (Timeframe.D1, timedelta(days=1)),
            (Timeframe.W1, timedelta(weeks=1)),
        ],
    )
    def test_durations(self, timeframe: Timeframe, expected: timedelta) -> None:
        assert timeframe.duration == expected

    def test_rank_orders_by_duration_not_alphabetically(self) -> None:
        """StrEnum sorts M1 < M15 < M5. Multi-timeframe logic must not use that order."""
        ordered = sorted([Timeframe.M15, Timeframe.M1, Timeframe.M5], key=lambda t: t.rank)
        assert ordered == [Timeframe.M1, Timeframe.M5, Timeframe.M15]

    def test_is_higher_than(self) -> None:
        assert Timeframe.H4.is_higher_than(Timeframe.H1)
        assert not Timeframe.M5.is_higher_than(Timeframe.M15)


class TestTimeframeFloor:
    def test_floors_a_tick_into_its_five_minute_bar(self) -> None:
        moment = datetime(2026, 1, 15, 10, 7, 23, tzinfo=UTC)
        assert Timeframe.M5.floor(moment) == datetime(2026, 1, 15, 10, 5, tzinfo=UTC)

    def test_h4_boundaries_are_utc_midnight_anchored(self) -> None:
        """OANDA's default H4 anchors to 17:00 New York — a different set of bars, same name."""
        moment = datetime(2026, 1, 15, 13, 30, tzinfo=UTC)
        assert Timeframe.H4.floor(moment) == datetime(2026, 1, 15, 12, 0, tzinfo=UTC)

    def test_daily_bars_open_at_utc_midnight(self) -> None:
        moment = datetime(2026, 1, 15, 23, 59, 59, tzinfo=UTC)
        assert Timeframe.D1.floor(moment) == datetime(2026, 1, 15, 0, 0, tzinfo=UTC)

    def test_weekly_bars_anchor_to_monday_not_to_the_epochs_thursday(self) -> None:
        """1970-01-01 was a Thursday; epoch alignment would put weekly bars on Thursdays."""
        thursday = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
        floored = Timeframe.W1.floor(thursday)
        assert floored.weekday() == 0
        assert floored == datetime(2026, 1, 12, 0, 0, tzinfo=UTC)

    def test_an_exact_boundary_is_unchanged(self) -> None:
        boundary = datetime(2026, 1, 15, 10, 5, tzinfo=UTC)
        assert Timeframe.M5.floor(boundary) == boundary

    def test_rejects_naive_input(self) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            Timeframe.M5.floor(datetime(2026, 1, 15, 10, 7))


class TestTimeframeBoundaries:
    def test_bar_end_is_exclusive(self) -> None:
        opened = datetime(2026, 1, 15, 10, 5, tzinfo=UTC)
        assert Timeframe.M5.bar_end(opened) == datetime(2026, 1, 15, 10, 10, tzinfo=UTC)

    def test_counts_elapsed_intervals(self) -> None:
        start = datetime(2026, 1, 15, 10, 0, tzinfo=UTC)
        end = datetime(2026, 1, 15, 11, 0, tzinfo=UTC)
        assert Timeframe.M5.bars_between(start, end) == 12

    def test_partial_interval_is_not_counted(self) -> None:
        start = datetime(2026, 1, 15, 10, 0, tzinfo=UTC)
        end = datetime(2026, 1, 15, 10, 9, tzinfo=UTC)
        assert Timeframe.M5.bars_between(start, end) == 1

    def test_rejects_reversed_range(self) -> None:
        start = datetime(2026, 1, 15, 11, 0, tzinfo=UTC)
        end = datetime(2026, 1, 15, 10, 0, tzinfo=UTC)
        with pytest.raises(DomainError, match="precedes start"):
            Timeframe.M5.bars_between(start, end)


class TestTimeframeParse:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("M5", Timeframe.M5),
            ("m5", Timeframe.M5),
            ("5m", Timeframe.M5),
            ("5min", Timeframe.M5),
            ("15M", Timeframe.M15),
            ("1H", Timeframe.H1),
            ("60min", Timeframe.H1),
            ("4h", Timeframe.H4),
            ("240m", Timeframe.H4),
            ("daily", Timeframe.D1),
            ("1d", Timeframe.D1),
            ("weekly", Timeframe.W1),
            (" H4 ", Timeframe.H4),
        ],
    )
    def test_normalises_vendor_spellings(self, text: str, expected: Timeframe) -> None:
        """Three spellings of one timeframe would otherwise become three cache keys."""
        assert Timeframe.parse(text) is expected

    def test_unknown_spelling_lists_the_valid_ones(self) -> None:
        with pytest.raises(DomainError, match="unknown timeframe"):
            Timeframe.parse("fortnightly")

    def test_monthly_is_absent_because_it_has_no_fixed_duration(self) -> None:
        with pytest.raises(DomainError):
            Timeframe.parse("MN1")

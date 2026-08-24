"""Tests for the replay feed and timeframe resampling."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from apex.backtest.feed import resample
from apex.domain.bar import Bar, BarSeries
from apex.domain.types import Timeframe


class TestResamplingAnInstrumentThatDoesNotTradeAllDay:
    """A bucket is judged by its interval elapsing, not by a bar count.

    Requiring exactly `per_bucket` source bars meant a D1 bar needed 24 hourly
    ones. Gold breaks for an hour a day and equities trade six and a half, so no
    day ever qualified: `resample` returned an EMPTY series and every strategy
    declaring a daily timeframe read nothing. In a backtest report that is
    indistinguishable from a strategy that found no setups — which is how it
    survived. Only crypto escaped, by trading around the clock.
    """

    @staticmethod
    def _hours(days: int, per_day: int) -> BarSeries:
        """`per_day` hourly bars a day, starting at midnight — a session, not a
        full 24 hours."""
        made = []
        for day in range(days):
            for hour in range(per_day):
                stamp = datetime(2026, 1, 5, tzinfo=UTC) + timedelta(days=day, hours=hour)
                made.append(
                    Bar(
                        timestamp=stamp,
                        timeframe=Timeframe.H1,
                        open=Decimal(100),
                        high=Decimal(101),
                        low=Decimal(99),
                        close=Decimal(100),
                        volume=Decimal(1),
                    )
                )
        return BarSeries("XAU_USD", Timeframe.H1, made)

    def test_a_short_session_still_produces_a_daily_bar(self) -> None:
        daily = resample(self._hours(days=10, per_day=23), Timeframe.D1)

        # Nine, not ten: the final day has not finished when the data ends.
        assert len(daily) == 9

    def test_an_equity_session_produces_daily_bars_too(self) -> None:
        # Six and a half hours a day; under a count rule this was empty.
        assert len(resample(self._hours(days=10, per_day=7), Timeframe.D1)) == 9

    def test_the_unfinished_final_bucket_is_still_dropped(self) -> None:
        # The reason the count rule existed: a bar for an interval that has not
        # closed would let a strategy act on a range still being made.
        daily = resample(self._hours(days=4, per_day=23), Timeframe.D1)

        assert [bar.timestamp.day for bar in daily] == [5, 6, 7]

    def test_history_starting_mid_bucket_drops_that_bucket(self) -> None:
        full = self._hours(days=3, per_day=23)
        # Begin at 09:00 on the first day, part-way into it.
        trimmed = BarSeries("XAU_USD", Timeframe.H1, list(full)[9:])

        daily = resample(trimmed, Timeframe.D1)

        assert [bar.timestamp.day for bar in daily] == [6]

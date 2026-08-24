"""Tests for trading calendars.

Two themes run through this module.

*Daylight saving.* Every venue defines its hours locally and the UTC offset
moves twice a year, so nearly every test here has a winter case and a summer
case. A calendar that passes only one of them is wrong for a third of the year,
and wrong in the direction that matters: an hour early or late at a session
boundary is exactly where gaps and liquidity holes live.

*Holidays are computed, not listed.* The expected dates below were checked
against the published NYSE schedule. If the rules drift, these fail.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time

import pytest

from apex.adapters.calendars import (
    CryptoCalendar,
    EquityCalendar,
    ForexCalendar,
    MaintenanceBreak,
    calendar_for,
)
from apex.adapters.calendars.holidays import early_closes, easter_sunday, market_holidays
from apex.domain.instrument import Instrument, default_registry, equity
from apex.domain.types import AssetClass
from apex.errors import CalendarError
from apex.ports.calendar import CalendarPort

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
BTC = REGISTRY.get("BTC_USD")
AAPL = equity("AAPL")


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


class TestConformance:
    @pytest.mark.parametrize(
        "calendar",
        [ForexCalendar(), EquityCalendar(), CryptoCalendar()],
        ids=["forex", "equity", "crypto"],
    )
    def test_each_calendar_satisfies_the_port(self, calendar: object) -> None:
        assert isinstance(calendar, CalendarPort)

    @pytest.mark.parametrize(
        ("asset_class", "expected"),
        [
            (AssetClass.FOREX, "forex"),
            (AssetClass.CRYPTO, "crypto"),
            (AssetClass.STOCK, "us_equity"),
            (AssetClass.METAL, "forex"),
        ],
    )
    def test_the_factory_routes_by_asset_class(
        self, asset_class: AssetClass, expected: str
    ) -> None:
        assert calendar_for(asset_class).name == expected


class TestHolidayRules:
    @pytest.mark.parametrize(
        ("year", "expected"),
        [
            (2024, date(2024, 3, 31)),
            (2025, date(2025, 4, 20)),
            (2026, date(2026, 4, 5)),
        ],
    )
    def test_easter_is_computed_correctly(self, year: int, expected: date) -> None:
        """Good Friday is the one market holiday that moves with the lunar calendar."""
        assert easter_sunday(year) == expected

    @pytest.mark.parametrize(
        ("year", "expected"),
        [
            (2024, date(2024, 3, 29)),
            (2025, date(2025, 4, 18)),
            (2026, date(2026, 4, 3)),
        ],
    )
    def test_good_friday_is_a_holiday(self, year: int, expected: date) -> None:
        assert expected in market_holidays(year)

    def test_the_2026_schedule_matches_the_published_calendar(self) -> None:
        assert market_holidays(2026) == {
            date(2026, 1, 1),
            date(2026, 1, 19),
            date(2026, 2, 16),
            date(2026, 4, 3),
            date(2026, 5, 25),
            date(2026, 6, 19),
            date(2026, 7, 3),
            date(2026, 9, 7),
            date(2026, 11, 26),
            date(2026, 12, 25),
        }

    def test_a_saturday_holiday_moves_to_the_friday_before(self) -> None:
        """4 July 2026 is a Saturday, so the exchange closes on the 3rd."""
        assert date(2026, 7, 3) in market_holidays(2026)
        assert date(2026, 7, 4) not in market_holidays(2026)

    def test_a_sunday_holiday_moves_to_the_monday_after(self) -> None:
        """25 December 2022 was a Sunday."""
        assert date(2022, 12, 26) in market_holidays(2022)

    def test_new_years_day_on_a_saturday_does_not_close_the_previous_friday(self) -> None:
        """The one exception to the observance rule. 1 January 2022 was a
        Saturday and the exchange traded normally on 31 December 2021."""
        assert date(2021, 12, 31) not in market_holidays(2021)
        assert date(2022, 1, 1) not in market_holidays(2022)

    def test_juneteenth_did_not_exist_before_2022(self) -> None:
        """A backtest that closes 19 June 2019 is testing a market that did not exist."""
        assert date(2019, 6, 19) not in market_holidays(2019)
        assert date(2022, 6, 20) in market_holidays(2022)

    def test_mlk_day_did_not_exist_before_1998(self) -> None:
        assert not any(day.month == 1 and day.day > 10 for day in market_holidays(1995))


class TestEarlyCloses:
    def test_the_friday_after_thanksgiving_is_always_a_half_day(self) -> None:
        assert date(2026, 11, 27) in early_closes(2026)
        assert date(2025, 11, 28) in early_closes(2025)

    def test_christmas_eve_is_a_half_day_on_a_weekday(self) -> None:
        assert date(2026, 12, 24) in early_closes(2026)

    def test_july_third_is_a_half_day_only_when_it_is_not_the_holiday(self) -> None:
        """In 2026 the 4th is a Saturday, so the 3rd *is* the holiday — a full
        close, not a half day. Reporting it as a half day would have the engine
        expecting a 1pm close on a day with no session at all."""
        assert date(2026, 7, 3) not in early_closes(2026)
        assert date(2025, 7, 3) in early_closes(2025)

    def test_no_early_close_is_also_a_full_holiday(self) -> None:
        for year in (2024, 2025, 2026):
            assert not (early_closes(year) & market_holidays(year))


class TestEquityCalendar:
    def setup_method(self) -> None:
        self.calendar = EquityCalendar()

    def test_opens_at_1430_utc_in_winter(self) -> None:
        """09:30 New York with the offset at -5."""
        assert not self.calendar.is_open(AAPL, utc(2026, 1, 15, 14, 29))
        assert self.calendar.is_open(AAPL, utc(2026, 1, 15, 14, 30))

    def test_opens_at_1330_utc_in_summer(self) -> None:
        """The same 09:30 New York, offset -4. A calendar that hardcodes 14:30
        UTC misses the first hour of every summer session."""
        assert not self.calendar.is_open(AAPL, utc(2026, 7, 15, 13, 29))
        assert self.calendar.is_open(AAPL, utc(2026, 7, 15, 13, 30))

    def test_the_close_is_exclusive(self) -> None:
        """A trade at the closing bell is not inside the session it ends."""
        assert self.calendar.is_open(AAPL, utc(2026, 1, 15, 20, 59))
        assert not self.calendar.is_open(AAPL, utc(2026, 1, 15, 21, 0))

    def test_closed_at_the_weekend(self) -> None:
        assert not self.calendar.is_open(AAPL, utc(2026, 1, 17, 15, 0))
        assert not self.calendar.is_open(AAPL, utc(2026, 1, 18, 15, 0))

    def test_closed_on_a_holiday(self) -> None:
        assert not self.calendar.is_open(AAPL, utc(2026, 12, 25, 15, 0))
        assert not self.calendar.is_open(AAPL, utc(2026, 4, 3, 15, 0))

    def test_a_half_day_closes_three_hours_early(self) -> None:
        """13:00 New York on the Friday after Thanksgiving, which is 18:00 UTC
        in November."""
        assert self.calendar.is_open(AAPL, utc(2026, 11, 27, 17, 59))
        assert not self.calendar.is_open(AAPL, utc(2026, 11, 27, 18, 0))

    def test_a_half_day_is_flagged_so_sizing_can_react(self) -> None:
        session = self.calendar.current_session(AAPL, utc(2026, 11, 27, 15, 0))
        assert session is not None
        assert session.is_early_close
        full = self.calendar.current_session(AAPL, utc(2026, 11, 30, 15, 0))
        assert full is not None
        assert not full.is_early_close

    def test_next_open_skips_the_weekend(self) -> None:
        friday_evening = utc(2026, 1, 16, 22, 0)
        assert self.calendar.next_open(AAPL, friday_evening) == utc(2026, 1, 20, 14, 30)

    def test_next_open_skips_a_holiday_run(self) -> None:
        """Christmas 2026 is a Friday, so the next session is the following Monday."""
        assert self.calendar.next_open(AAPL, utc(2026, 12, 24, 19, 0)) == utc(
            2026, 12, 28, 14, 30
        )

    def test_next_open_is_strictly_after_so_a_waiting_loop_advances(self) -> None:
        opening = utc(2026, 1, 15, 14, 30)
        assert self.calendar.next_open(AAPL, opening) == utc(2026, 1, 16, 14, 30)

    def test_seconds_until_close_counts_down_within_the_session(self) -> None:
        assert self.calendar.seconds_until_close(AAPL, utc(2026, 1, 15, 20, 30)) == 1800.0

    def test_seconds_until_close_is_none_when_shut_not_zero(self) -> None:
        """Zero would read as 'closing right now' and fire every
        flatten-before-the-close rule when there is nothing to flatten."""
        assert self.calendar.seconds_until_close(AAPL, utc(2026, 1, 17, 15, 0)) is None

    def test_extended_hours_are_off_by_default(self) -> None:
        """Thin books, multiple-width spreads, and stops that fill nowhere near
        their level. Opting in is a risk decision."""
        assert not self.calendar.is_open(AAPL, utc(2026, 1, 15, 10, 0))
        extended = EquityCalendar(include_extended=True)
        assert extended.is_open(AAPL, utc(2026, 1, 15, 10, 0))

    def test_extended_hours_still_respect_a_half_day(self) -> None:
        extended = EquityCalendar(include_extended=True)
        assert not extended.is_open(AAPL, utc(2026, 11, 27, 19, 0))

    def test_every_listed_equity_shares_the_same_hours(self) -> None:
        other = equity("MSFT")
        moment = utc(2026, 1, 15, 15, 0)
        assert self.calendar.is_open(AAPL, moment) == self.calendar.is_open(other, moment)


class TestForexCalendar:
    def setup_method(self) -> None:
        self.calendar = ForexCalendar()

    def test_the_week_opens_at_2200_utc_in_winter(self) -> None:
        """17:00 New York on a Sunday, offset -5."""
        assert not self.calendar.is_open(EURUSD, utc(2026, 1, 11, 21, 59))
        assert self.calendar.is_open(EURUSD, utc(2026, 1, 11, 22, 0))

    def test_the_week_opens_at_2100_utc_in_summer(self) -> None:
        """The bug this test exists for: hardcoding 22:00 UTC opens the week an
        hour late for the eight months the US is on daylight time."""
        assert not self.calendar.is_open(EURUSD, utc(2026, 7, 12, 20, 59))
        assert self.calendar.is_open(EURUSD, utc(2026, 7, 12, 21, 0))

    def test_the_week_closes_friday_evening(self) -> None:
        assert self.calendar.is_open(EURUSD, utc(2026, 1, 16, 21, 59))
        assert not self.calendar.is_open(EURUSD, utc(2026, 1, 16, 22, 0))

    def test_trading_runs_continuously_through_midweek_nights(self) -> None:
        """There is no daily close. A calendar built from daily sessions would
        report Wednesday 03:00 as shut and stop the engine every night."""
        assert self.calendar.is_open(EURUSD, utc(2026, 1, 14, 3, 0))
        assert self.calendar.is_open(EURUSD, utc(2026, 1, 15, 12, 0))

    def test_closed_over_the_weekend(self) -> None:
        assert not self.calendar.is_open(EURUSD, utc(2026, 1, 17, 12, 0))
        assert not self.calendar.is_open(EURUSD, utc(2026, 1, 18, 12, 0))

    def test_the_session_spans_the_whole_week(self) -> None:
        session = self.calendar.current_session(EURUSD, utc(2026, 1, 14, 12, 0))
        assert session is not None
        assert session.opens_at == utc(2026, 1, 11, 22, 0)
        assert session.closes_at == utc(2026, 1, 16, 22, 0)

    def test_next_open_after_the_friday_close_is_sunday_evening(self) -> None:
        assert self.calendar.next_open(EURUSD, utc(2026, 1, 16, 22, 0)) == utc(
            2026, 1, 18, 22, 0
        )

    def test_seconds_until_close_measures_to_the_end_of_the_week(self) -> None:
        remaining = self.calendar.seconds_until_close(EURUSD, utc(2026, 1, 16, 21, 0))
        assert remaining == 3600.0

    def test_thin_holidays_are_treated_as_closed(self) -> None:
        """Brokers quote on Christmas Day, but a quoted spread bears no relation
        to a fillable one."""
        assert not self.calendar.is_open(EURUSD, utc(2026, 12, 25, 12, 0))
        assert not self.calendar.is_open(EURUSD, utc(2026, 1, 1, 12, 0))

    def test_thin_holiday_skipping_can_be_turned_off(self) -> None:
        quoting = ForexCalendar(skip_thin_holidays=False)
        assert quoting.is_open(EURUSD, utc(2026, 12, 25, 12, 0))

    def test_metals_trade_on_the_forex_week(self) -> None:
        gold = REGISTRY.get("XAU_USD")
        assert gold.asset_class is AssetClass.METAL
        assert self.calendar.is_open(gold, utc(2026, 1, 14, 12, 0))


class TestCryptoCalendar:
    def test_a_continuous_venue_is_always_open(self) -> None:
        calendar = CryptoCalendar()
        for moment in [
            utc(2026, 1, 17, 3, 0),
            utc(2026, 12, 25, 12, 0),
            utc(2026, 7, 4, 23, 59),
        ]:
            assert calendar.is_open(BTC, moment)

    def test_seconds_until_close_is_none_rather_than_a_countdown_to_midnight(self) -> None:
        """Midnight UTC is not a close. Reporting a countdown to it would fire
        every flatten-before-the-close rule once a day."""
        assert CryptoCalendar().seconds_until_close(BTC, utc(2026, 1, 15, 23, 0)) is None

    def test_a_maintenance_break_closes_the_market(self) -> None:
        """MT5-bridged crypto stops quoting daily. A calendar that reports
        'always open' sends orders into that window and has them rejected."""
        calendar = CryptoCalendar(
            maintenance=MaintenanceBreak(time(21, 0), minutes=15, timezone="UTC")
        )
        assert calendar.is_open(BTC, utc(2026, 1, 15, 20, 59))
        assert not calendar.is_open(BTC, utc(2026, 1, 15, 21, 0))
        assert not calendar.is_open(BTC, utc(2026, 1, 15, 21, 14))
        assert calendar.is_open(BTC, utc(2026, 1, 15, 21, 15))

    def test_a_break_defined_locally_moves_with_daylight_saving(self) -> None:
        """A venue whose server clock follows European time shifts an hour in
        UTC terms twice a year. Expressing the break locally is what keeps it
        aligned to when the venue actually stops quoting."""
        calendar = CryptoCalendar(
            maintenance=MaintenanceBreak(time(23, 0), minutes=10, timezone="Europe/Berlin")
        )
        assert not calendar.is_open(BTC, utc(2026, 1, 15, 22, 5))
        assert calendar.is_open(BTC, utc(2026, 7, 15, 22, 5))
        assert not calendar.is_open(BTC, utc(2026, 7, 15, 21, 5))

    def test_the_break_shows_up_as_a_countdown(self) -> None:
        calendar = CryptoCalendar(
            maintenance=MaintenanceBreak(time(21, 0), minutes=15, timezone="UTC")
        )
        assert calendar.seconds_until_close(BTC, utc(2026, 1, 15, 20, 30)) == 1800.0

    def test_next_open_after_a_break_is_when_quoting_resumes(self) -> None:
        calendar = CryptoCalendar(
            maintenance=MaintenanceBreak(time(21, 0), minutes=15, timezone="UTC")
        )
        assert calendar.next_open(BTC, utc(2026, 1, 15, 21, 5)) == utc(2026, 1, 15, 21, 15)

    def test_a_break_of_a_day_or_more_is_refused(self) -> None:
        with pytest.raises(CalendarError, match="between 1 minute and a day"):
            MaintenanceBreak(time(0, 0), minutes=1440)

    def test_a_zero_length_break_is_refused(self) -> None:
        with pytest.raises(CalendarError, match="between 1 minute and a day"):
            MaintenanceBreak(time(0, 0), minutes=0)


class TestTimezoneDiscipline:
    def test_a_naive_moment_is_refused(self) -> None:
        """A naive datetime is almost always someone's local wall clock, and
        assuming UTC shifts every session boundary by their offset."""
        from apex.errors import DomainError

        with pytest.raises(DomainError, match="timezone-naive"):
            EquityCalendar().is_open(AAPL, datetime(2026, 1, 15, 15, 0))

    def test_a_moment_in_another_zone_is_normalised(self) -> None:
        from apex.timeutil import tz

        calendar = EquityCalendar()
        ny_open = datetime(2026, 1, 15, 9, 30, tzinfo=tz("America/New_York"))
        assert calendar.is_open(AAPL, ny_open)

    def test_session_boundaries_come_back_as_utc(self) -> None:
        session = EquityCalendar().current_session(AAPL, utc(2026, 1, 15, 15, 0))
        assert session is not None
        assert session.opens_at.tzinfo is UTC
        assert session.closes_at.tzinfo is UTC


class TestUnknownAssetClass:
    def test_an_undefined_asset_class_raises_rather_than_assuming_open(self) -> None:
        """Defaulting to 'always open' turns a configuration gap into orders
        placed into a closed venue."""

        class Unlisted:
            pass

        with pytest.raises(CalendarError, match="no trading calendar"):
            calendar_for(Unlisted())  # type: ignore[arg-type]

    def test_an_instrument_argument_is_accepted_even_where_unused(self) -> None:
        """The port takes an instrument because some venues differ per symbol.
        These calendars do not, but the signature must still hold."""
        calendar: CalendarPort = ForexCalendar()
        assert isinstance(EURUSD, Instrument)
        assert calendar.is_open(EURUSD, utc(2026, 1, 14, 12, 0))

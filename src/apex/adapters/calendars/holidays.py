"""US market holidays, computed rather than listed.

A hardcoded table of dates expires. It works until the year after whoever wrote
it stopped maintaining it, and then the system places orders into a closed
market — or, worse, holds a position through a close it did not expect and
carries the gap.

Every holiday here is derived from its rule, so the calendar is correct for any
year, forwards or backwards. That matters for backtests too: Juneteenth was not
an exchange holiday before 2022, and a backtest that treats 19 June 2019 as
closed is testing a market that did not exist.

Rules implemented are the NYSE and Nasdaq schedule, which is also what the US
equity data feeds follow.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

__all__ = [
    "EARLY_CLOSE_HOUR_ET",
    "early_closes",
    "easter_sunday",
    "is_early_close",
    "is_holiday",
    "market_holidays",
]

EARLY_CLOSE_HOUR_ET = 13
"""Half-days close at 1pm New York time rather than 4pm.

Not a curiosity: liquidity thins dramatically and the close arrives three hours
before anything sized for a full session expects it.
"""

_JUNETEENTH_FROM = 2022
"""First year Juneteenth was observed as an exchange holiday."""

_MLK_FROM = 1998
"""First year Martin Luther King Jr. Day was observed by the NYSE."""


def easter_sunday(year: int) -> date:
    """Easter Sunday by the anonymous Gregorian algorithm.

    Needed only because Good Friday is a market holiday, and it is the one US
    market holiday that moves with the lunar calendar rather than sitting on a
    fixed date or an nth weekday.
    """
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    length = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * length) // 451
    month, day = divmod(h + length - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    """The ``nth`` ``weekday`` of a month. ``nth = -1`` means the last one."""
    if nth < 0:
        if month < 12:
            last_day = date(year, month + 1, 1) - timedelta(days=1)
        else:
            last_day = date(year, 12, 31)
        offset = (last_day.weekday() - weekday) % 7
        return last_day - timedelta(days=offset)
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (nth - 1))


def _observed(day: date) -> date:
    """Shift a fixed-date holiday off a weekend.

    Saturday moves back to Friday, Sunday forward to Monday — the standard US
    federal rule, which the exchanges follow.
    """
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


@lru_cache(maxsize=64)
def market_holidays(year: int) -> frozenset[date]:
    """Every day the US equity market is closed in ``year``, weekends excluded.

    Cached per year: a backtest asks this question once per bar, and the answer
    for a given year never changes.
    """
    days: set[date] = set()

    # New Year's Day. The one exception to the observance rule: when 1 January
    # falls on a Saturday the exchange does *not* close the preceding Friday,
    # because that Friday is the last session of the previous year and closing
    # it would move a holiday into a year it does not belong to.
    new_year = date(year, 1, 1)
    if new_year.weekday() == 6:
        days.add(date(year, 1, 2))
    elif new_year.weekday() != 5:
        days.add(new_year)

    if year >= _MLK_FROM:
        days.add(_nth_weekday(year, 1, weekday=0, nth=3))  # MLK Day
    days.add(_nth_weekday(year, 2, weekday=0, nth=3))  # Washington's Birthday
    days.add(easter_sunday(year) - timedelta(days=2))  # Good Friday
    days.add(_nth_weekday(year, 5, weekday=0, nth=-1))  # Memorial Day
    if year >= _JUNETEENTH_FROM:
        days.add(_observed(date(year, 6, 19)))
    days.add(_observed(date(year, 7, 4)))  # Independence Day
    days.add(_nth_weekday(year, 9, weekday=0, nth=1))  # Labor Day
    days.add(_nth_weekday(year, 11, weekday=3, nth=4))  # Thanksgiving
    days.add(_observed(date(year, 12, 25)))  # Christmas

    return frozenset(days)


@lru_cache(maxsize=64)
def early_closes(year: int) -> frozenset[date]:
    """Days the US equity market closes at 1pm New York time.

    Three rules:

    * The Friday after Thanksgiving, always.
    * Christmas Eve, when it is a weekday and not itself the observed holiday.
    * 3 July, when Independence Day falls on a weekday — the session before the
      holiday, not the holiday itself.

    A strategy sized for a full session is over-sized on these days, and one
    holding into the close discovers the close three hours early.
    """
    days: set[date] = set()
    holidays = market_holidays(year)

    thanksgiving = _nth_weekday(year, 11, weekday=3, nth=4)
    days.add(thanksgiving + timedelta(days=1))

    christmas_eve = date(year, 12, 24)
    if christmas_eve.weekday() < 5 and christmas_eve not in holidays:
        days.add(christmas_eve)

    july_third = date(year, 7, 3)
    if july_third.weekday() < 5 and date(year, 7, 4).weekday() < 5:
        days.add(july_third)

    return frozenset(day for day in days if day.weekday() < 5 and day not in holidays)


def is_holiday(day: date) -> bool:
    """Whether the US equity market is closed all day.

    Weekends included, so this is the single question a calendar needs to ask.
    """
    return day.weekday() >= 5 or day in market_holidays(day.year)


def is_early_close(day: date) -> bool:
    return day in early_closes(day.year)

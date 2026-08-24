"""US equity market hours.

Regular trading is 9:30 to 16:00 New York time, weekdays, minus holidays, with
half-days closing at 13:00. All of that is computed in ``America/New_York`` and
converted to UTC at the boundary, because the offset is -5 in winter and -4 in
summer and the exchange does not move.
"""

from __future__ import annotations

from datetime import date, datetime, time

from apex.adapters.calendars.base import SessionCalendar
from apex.adapters.calendars.holidays import (
    EARLY_CLOSE_HOUR_ET,
    is_early_close,
    is_holiday,
)
from apex.domain.instrument import Instrument
from apex.ports.calendar import Session
from apex.timeutil import tz

__all__ = ["EquityCalendar"]

NEW_YORK = tz("America/New_York")

REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
EARLY_CLOSE = time(EARLY_CLOSE_HOUR_ET, 0)

PRE_MARKET_OPEN = time(4, 0)
POST_MARKET_CLOSE = time(20, 0)


class EquityCalendar(SessionCalendar):
    """NYSE and Nasdaq regular trading hours.

    Args:
        include_extended: When True, sessions span pre-market (04:00) through
            post-market (20:00) rather than the regular 09:30 to 16:00.

            Off by default, and that default is a risk decision rather than a
            convenience. Extended-hours books are thin: spreads are multiples of
            their regular width, a market order can move the price several
            percent, and a stop placed at 4am fills nowhere near where it was
            meant to. A strategy sized on regular-session volatility is
            mis-sized in extended hours.

            Half-days do not extend either way — an early close is an early
            close, so extended hours end at 13:00 too.
    """

    def __init__(self, *, include_extended: bool = False) -> None:
        self.include_extended = include_extended
        self.name = "us_equity_extended" if include_extended else "us_equity"

    def sessions_on(self, instrument: Instrument, day: date) -> list[Session]:
        del instrument  # Every US-listed equity keeps the same hours.
        if is_holiday(day):
            return []

        early = is_early_close(day)
        if early:
            opens_at = PRE_MARKET_OPEN if self.include_extended else REGULAR_OPEN
            closes_at = EARLY_CLOSE
        elif self.include_extended:
            opens_at, closes_at = PRE_MARKET_OPEN, POST_MARKET_CLOSE
        else:
            opens_at, closes_at = REGULAR_OPEN, REGULAR_CLOSE

        return [
            Session(
                opens_at=datetime.combine(day, opens_at, tzinfo=NEW_YORK),
                closes_at=datetime.combine(day, closes_at, tzinfo=NEW_YORK),
                is_early_close=early,
            )
        ]

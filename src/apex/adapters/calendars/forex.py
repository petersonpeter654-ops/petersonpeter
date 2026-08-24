"""Spot forex market hours.

Forex trades continuously from Sunday evening to Friday evening New York time.
There is no daily close — it is one session per week, roughly 120 hours long.

**The week boundary is 17:00 New York, not 22:00 UTC.** Those coincide only from
November to March. Hardcoding the UTC hour makes the week open an hour late and
close an hour late for the eight months the United States is on daylight time,
which puts a weekend-gap check on the wrong side of the gap and lets a Friday
position ride into a market that has already stopped quoting.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from apex.adapters.calendars.base import SessionCalendar
from apex.domain.instrument import Instrument
from apex.ports.calendar import Session
from apex.timeutil import ensure_utc, tz

__all__ = ["ForexCalendar"]

NEW_YORK = tz("America/New_York")

WEEK_OPEN = time(17, 0)
"""Sunday 17:00 New York — when the Sydney session begins quoting."""

WEEK_CLOSE = time(17, 0)
"""Friday 17:00 New York — the last print of the week."""

_SUNDAY = 6
_FRIDAY = 4

# Days when interbank liquidity is effectively absent. Brokers quote, but
# spreads are several times normal and a stop can fill a long way from its
# level. Treating these as closed is a deliberate choice to stay out rather
# than a claim that no price exists.
_CLOSED_MONTH_DAYS = frozenset({(1, 1), (12, 25), (12, 26)})


class ForexCalendar(SessionCalendar):
    """The forex trading week: one continuous session, Sunday evening to Friday evening.

    Args:
        skip_thin_holidays: Treat New Year's Day and Christmas as closed. On by
            default. These are the days where a quoted spread bears no relation
            to a fillable one.
    """

    name = "forex"

    def __init__(self, *, skip_thin_holidays: bool = True) -> None:
        self.skip_thin_holidays = skip_thin_holidays

    def sessions_on(self, instrument: Instrument, day: date) -> list[Session]:
        del instrument  # Every spot pair keeps the same week.
        if day.weekday() != _SUNDAY:
            return []

        opens_at = datetime.combine(day, WEEK_OPEN, tzinfo=NEW_YORK)
        friday = day + timedelta(days=5)
        closes_at = datetime.combine(friday, WEEK_CLOSE, tzinfo=NEW_YORK)
        return [Session(opens_at=opens_at, closes_at=closes_at)]

    def _nearby_sessions(self, instrument: Instrument, moment: datetime) -> list[Session]:
        """Look back a full week rather than a day.

        The base implementation checks yesterday, today and tomorrow, which is
        right for a daily session and wrong for one that runs five days: a
        Wednesday lookup would find nothing, because the session containing it
        started on Sunday.
        """
        centre = moment.date()
        found: list[Session] = []
        for offset in range(-7, 2):
            found.extend(self.sessions_on(instrument, centre + timedelta(days=offset)))
        return sorted(found, key=lambda session: session.opens_at)

    def is_open(self, instrument: Instrument, moment: datetime) -> bool:
        when = ensure_utc(moment, field="moment")
        if self.skip_thin_holidays and self._is_thin(when):
            return False
        return super().is_open(instrument, when)

    def current_session(self, instrument: Instrument, moment: datetime) -> Session | None:
        when = ensure_utc(moment, field="moment")
        if self.skip_thin_holidays and self._is_thin(when):
            return None
        return super().current_session(instrument, when)

    @staticmethod
    def _is_thin(moment: datetime) -> bool:
        """Whether interbank liquidity has effectively gone for the day.

        Judged in New York time, since that is where the trading day is defined.
        """
        local = moment.astimezone(NEW_YORK)
        return (local.month, local.day) in _CLOSED_MONTH_DAYS

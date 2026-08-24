"""Shared calendar machinery.

Every calendar here answers the same five questions, and four of them can be
derived from one: *what session, if any, contains this instant, and what is the
next one*. :class:`SessionCalendar` implements the derived four so each concrete
calendar writes only the rule that distinguishes it.

**Wall-clock reasoning is legitimate in this package and nowhere else.** Market
hours are defined in a venue's local time — the New York Stock Exchange opens at
9:30 Eastern, not at a fixed UTC offset — and that offset moves twice a year.
Computing in the venue's timezone and converting to UTC at the boundary is the
only correct way to express that; hardcoding the UTC hour is right for eight
months of the year and an hour wrong for the other four.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from apex.domain.instrument import Instrument
from apex.errors import CalendarError
from apex.ports.calendar import Session
from apex.timeutil import ensure_utc

__all__ = ["SessionCalendar"]

_SEARCH_LIMIT_DAYS = 30
"""How far forward to look for the next session before giving up.

Long enough to cross any holiday run, short enough that a misconfigured calendar
raises instead of spinning. A market with no session in the next month is a
configuration error, not a quiet weekend.
"""


class SessionCalendar:
    """Base for calendars defined as a sequence of daily sessions.

    Subclasses implement :meth:`sessions_on`, returning the sessions that *start*
    on a given venue-local date. Everything else follows.

    Sessions are returned per start date rather than per UTC day because a
    session may cross midnight UTC — the New York close at 16:00 Eastern is
    21:00 or 20:00 UTC, and the Sydney session spans the UTC date boundary
    outright. Keying on the local start date keeps that from splitting a session
    in two.
    """

    name: str = "session"
    """Short identifier for logs. Subclasses that vary it by configuration set
    it in ``__init__`` rather than overriding it as a property — the port
    declares a plain attribute, and a read-only property is not a substitute."""

    def sessions_on(self, instrument: Instrument, day: date) -> list[Session]:
        """Sessions beginning on ``day`` in the venue's local time.

        Empty for a weekend or a holiday. Ordered by open time.
        """
        raise NotImplementedError

    # ── Derived ─────────────────────────────────────────────────────────────

    def _nearby_sessions(self, instrument: Instrument, moment: datetime) -> list[Session]:
        """Sessions that could contain or follow ``moment``.

        Looks one day either side, because a session starting yesterday may
        still be running and one starting tomorrow may already have opened in
        UTC terms.
        """
        centre = moment.date()
        found: list[Session] = []
        for offset in (-1, 0, 1):
            found.extend(self.sessions_on(instrument, centre + timedelta(days=offset)))
        return sorted(found, key=lambda session: session.opens_at)

    def current_session(self, instrument: Instrument, moment: datetime) -> Session | None:
        when = ensure_utc(moment, field="moment")
        for session in self._nearby_sessions(instrument, when):
            if session.contains(when):
                return session
        return None

    def is_open(self, instrument: Instrument, moment: datetime) -> bool:
        return self.current_session(instrument, moment) is not None

    def next_open(self, instrument: Instrument, after: datetime) -> datetime | None:
        """The next open strictly after ``after``.

        Strictly after, so calling this at the exact moment of an open returns
        the *following* session rather than the one now starting. A loop that
        waits for ``next_open`` would otherwise never advance.
        """
        when = ensure_utc(after, field="after")
        for day_offset in range(-1, _SEARCH_LIMIT_DAYS):
            day = when.date() + timedelta(days=day_offset)
            for session in self.sessions_on(instrument, day):
                if session.opens_at > when:
                    return session.opens_at
        raise CalendarError(
            f"{self.name} found no session for {instrument.symbol} within "
            f"{_SEARCH_LIMIT_DAYS} days of {when.isoformat()}; the calendar is "
            "misconfigured"
        )

    def next_close(self, instrument: Instrument, after: datetime) -> datetime | None:
        when = ensure_utc(after, field="after")
        for day_offset in range(-1, _SEARCH_LIMIT_DAYS):
            day = when.date() + timedelta(days=day_offset)
            for session in self.sessions_on(instrument, day):
                if session.closes_at > when:
                    return session.closes_at
        raise CalendarError(
            f"{self.name} found no close for {instrument.symbol} within "
            f"{_SEARCH_LIMIT_DAYS} days of {when.isoformat()}; the calendar is "
            "misconfigured"
        )

    def seconds_until_close(self, instrument: Instrument, moment: datetime) -> float | None:
        """Seconds left in the current session, or ``None`` when closed.

        ``None`` means "not trading", which is different from zero. Zero would
        read as "closing right now" and trigger every flatten-before-the-close
        rule at a moment when there is nothing to flatten.
        """
        when = ensure_utc(moment, field="moment")
        session = self.current_session(instrument, when)
        if session is None:
            return None
        return (session.closes_at - when).total_seconds()

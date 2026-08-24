"""Crypto market hours.

Crypto trades continuously. The interesting case is not that it never closes —
it is that some venues *do* close, briefly, and the ones this system trades
through are among them.

Exness and most MT5 crypto feeds take a short daily maintenance break during
which quotes stop and orders are rejected. A calendar that reports "always open"
sends orders into that window and gets them refused, and any position held
through it cannot be managed. Hence :class:`CryptoCalendar` supports an optional
break rather than hardcoding a market that is open by definition.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from apex.adapters.calendars.base import SessionCalendar
from apex.domain.instrument import Instrument
from apex.errors import CalendarError
from apex.ports.calendar import Session
from apex.timeutil import ensure_utc, tz

__all__ = ["CryptoCalendar", "MaintenanceBreak"]

UTC_ZONE = tz("UTC")


class MaintenanceBreak:
    """A daily window during which a venue stops quoting.

    Args:
        starts_at: Local time the break begins.
        minutes: How long it lasts.
        timezone: The venue's timezone. Exness quotes crypto against a server
            clock that follows European daylight time, so the break moves in UTC
            terms twice a year — expressing it locally is what keeps it correct.

    Raises:
        CalendarError: if the break is not shorter than a day. A break of 24
            hours or more describes a venue that never opens.
    """

    def __init__(self, starts_at: time, minutes: int, *, timezone: str = "UTC") -> None:
        if minutes <= 0 or minutes >= 24 * 60:
            raise CalendarError(
                f"maintenance break must be between 1 minute and a day, got {minutes} minutes"
            )
        self.starts_at = starts_at
        self.minutes = minutes
        self.zone = tz(timezone)

    def window_on(self, day: date) -> tuple[datetime, datetime]:
        """The break's start and end for a given local date, in UTC."""
        start = datetime.combine(day, self.starts_at, tzinfo=self.zone)
        return start, start + timedelta(minutes=self.minutes)

    def __repr__(self) -> str:
        return f"MaintenanceBreak({self.starts_at.isoformat()} for {self.minutes}m, {self.zone})"


class CryptoCalendar(SessionCalendar):
    """A 24/7 market, optionally interrupted by a daily maintenance break.

    Args:
        maintenance: The venue's daily break, if it has one. ``None`` means
            genuinely continuous — a spot exchange rather than an MT5 bridge.

    With no break, sessions are reported as UTC days. That is a presentation
    choice with one real consequence worth stating: :meth:`seconds_until_close`
    counts down to midnight UTC, which is *not* a close. Nothing should flatten
    positions on it. Rules that act near a close must check
    :attr:`~apex.domain.types.AssetClass.trades_continuously` first — which is
    exactly why that property exists on the asset class.
    """

    def __init__(self, *, maintenance: MaintenanceBreak | None = None) -> None:
        self.maintenance = maintenance
        self.name = "crypto_with_break" if maintenance else "crypto"

    def sessions_on(self, instrument: Instrument, day: date) -> list[Session]:
        del instrument
        day_start = datetime.combine(day, time(0, 0), tzinfo=UTC_ZONE)
        day_end = day_start + timedelta(days=1)

        if self.maintenance is None:
            return [Session(opens_at=day_start, closes_at=day_end)]

        break_start, break_end = self.maintenance.window_on(day)
        # The break may land outside this UTC day once the venue's own timezone
        # is applied, in which case the day is uninterrupted.
        if break_end <= day_start or break_start >= day_end:
            return [Session(opens_at=day_start, closes_at=day_end)]

        sessions: list[Session] = []
        if break_start > day_start:
            sessions.append(Session(opens_at=day_start, closes_at=break_start))
        if break_end < day_end:
            sessions.append(Session(opens_at=break_end, closes_at=day_end))
        return sessions

    def is_open(self, instrument: Instrument, moment: datetime) -> bool:
        """Open unless inside the maintenance break.

        Short-circuits the session machinery when there is no break, so the
        common case does not build three days of session objects to answer
        "yes".
        """
        when = ensure_utc(moment, field="moment")
        if self.maintenance is None:
            return True
        return super().is_open(instrument, when)

    def seconds_until_close(self, instrument: Instrument, moment: datetime) -> float | None:
        """Seconds until the next maintenance break, or ``None`` if there is none.

        Deliberately ``None`` for a continuous venue rather than a countdown to
        midnight. A caller asking this question wants to know how long it has to
        exit before it loses the ability to; on a market that never closes the
        answer is not "six hours", it is "that does not apply".
        """
        when = ensure_utc(moment, field="moment")
        if self.maintenance is None:
            return None
        return super().seconds_until_close(instrument, when)

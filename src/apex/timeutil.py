"""Timezone-safe datetime helpers.

A leaf module: imports nothing from ``apex`` except :mod:`apex.errors`, so any
layer may use it.

**The rule this module enforces: every datetime crossing a module boundary is
timezone-aware and normalised to UTC.**

Naive datetimes are the single most reliable source of silent errors in a
trading system. They compare unequal to aware datetimes, they raise ``TypeError``
on subtraction, and — worst of all — they *silently* mean the wrong instant when
a machine's local timezone differs from the venue's. A previous iteration of
this system crashed in production comparing a naive vendor timestamp against an
aware one; the crash was the lucky outcome, because the alternative is trading
on data you believe is fresh and is in fact hours old.

So: parse to aware at the adapter boundary, store aware, compare aware. Local
timezones appear in exactly two places — trading calendars, which must reason in
venue-local wall-clock time, and the web layer, which renders for a human.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo

from apex.errors import DomainError

__all__ = [
    "EPOCH",
    "UTC",
    "ensure_utc",
    "floor_to",
    "from_timestamp",
    "is_aware",
    "parse_iso",
    "tz",
]

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

# Cache of ZoneInfo objects. ZoneInfo construction reads the tz database from
# disk; calendars ask for the same handful of zones on every single bar.
_TZ_CACHE: dict[str, ZoneInfo] = {}


def tz(name: str) -> ZoneInfo:
    """Return a cached :class:`ZoneInfo` for ``name``.

    Args:
        name: IANA timezone name, e.g. ``"America/New_York"``.

    Raises:
        DomainError: if the timezone is unknown. This is a configuration
            mistake, not a runtime condition, so it fails loudly.
    """
    cached = _TZ_CACHE.get(name)
    if cached is not None:
        return cached
    try:
        zone = ZoneInfo(name)
    except Exception as exc:  # ZoneInfoNotFoundError, and OS-level lookup errors
        raise DomainError(f"Unknown timezone: {name!r}") from exc
    _TZ_CACHE[name] = zone
    return zone


def is_aware(value: datetime) -> bool:
    """Return whether ``value`` carries a concrete UTC offset.

    A tzinfo alone is not sufficient: a ``tzinfo`` whose ``utcoffset()`` returns
    ``None`` is still ambiguous, which is the definition Python itself uses.
    """
    return value.tzinfo is not None and value.tzinfo.utcoffset(value) is not None


def ensure_utc(value: datetime, *, field: str = "datetime") -> datetime:
    """Normalise an aware datetime to UTC, rejecting naive input.

    This is the guard to call on every datetime entering the system from an
    adapter, a config file or an HTTP request.

    Args:
        value: The datetime to normalise.
        field: Name used in the error message, so failures identify their source.

    Returns:
        The same instant, expressed in UTC.

    Raises:
        DomainError: if ``value`` is naive. We refuse to guess a timezone —
            guessing is precisely the bug this function exists to prevent.
    """
    if not isinstance(value, datetime):  # pragma: no cover - defensive
        # A genuine type error rather than a domain condition: some adapter
        # handed us a string or a float where a datetime was declared.
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if not is_aware(value):
        raise DomainError(
            f"{field} is timezone-naive ({value.isoformat()}). "
            "Attach a timezone at the point of parsing; this system never "
            "assumes one."
        )
    return value.astimezone(UTC)


def parse_iso(text: str, *, field: str = "datetime", assume: tzinfo | None = None) -> datetime:
    """Parse an ISO-8601 string to an aware UTC datetime.

    Args:
        text: ISO-8601 text. A trailing ``Z`` is accepted (Python's
            ``fromisoformat`` handles it from 3.11, but vendors also emit
            fractional seconds of varying width, which it tolerates).
        field: Name used in error messages.
        assume: Timezone to attach when ``text`` carries no offset. Supply this
            **only** when the source documents its timezone; leaving it ``None``
            makes offset-less input an error rather than a silent guess.

    Raises:
        DomainError: if the text is unparseable, or is offset-less and no
            ``assume`` timezone was given.
    """
    try:
        parsed = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise DomainError(f"{field} is not valid ISO-8601: {text!r}") from exc

    if not is_aware(parsed):
        if assume is None:
            raise DomainError(
                f"{field} has no UTC offset ({text!r}) and no source timezone was declared."
            )
        parsed = parsed.replace(tzinfo=assume)
    return parsed.astimezone(UTC)


def from_timestamp(seconds: float | int, *, field: str = "timestamp") -> datetime:
    """Convert a POSIX timestamp to an aware UTC datetime.

    Raises:
        DomainError: if the value is out of the representable datetime range,
            which usually means milliseconds were passed where seconds were
            expected — a common and otherwise silent vendor mismatch.
    """
    try:
        return datetime.fromtimestamp(seconds, tz=UTC)
    except (OverflowError, OSError, ValueError) as exc:
        raise DomainError(
            f"{field} {seconds!r} is not a valid POSIX timestamp in seconds "
            "(milliseconds are a common cause)."
        ) from exc


def floor_to(value: datetime, interval: timedelta, *, origin: datetime = EPOCH) -> datetime:
    """Round ``value`` down to the previous multiple of ``interval``.

    Used for bar alignment: a tick at 10:07:23 belongs to the 10:05 bar on a
    five-minute timeframe.

    Args:
        value: An aware datetime.
        interval: Bar width. Must be positive.
        origin: Alignment anchor. The Unix epoch aligns minute, hour and day
            boundaries correctly; weekly bars pass an explicit week start.

    Raises:
        DomainError: if ``interval`` is not positive, or ``value`` is naive.
    """
    if interval <= timedelta(0):
        raise DomainError(f"interval must be positive, got {interval!r}")
    value = ensure_utc(value, field="value")
    origin = ensure_utc(origin, field="origin")
    elapsed = (value - origin) // interval
    return origin + elapsed * interval

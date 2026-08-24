"""Tests for timezone-safe datetime handling."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from apex.errors import DomainError
from apex.timeutil import (
    EPOCH,
    ensure_utc,
    floor_to,
    from_timestamp,
    is_aware,
    parse_iso,
    tz,
)


class TestEnsureUtc:
    def test_rejects_naive_datetime(self) -> None:
        """Naive input is an error, never a guess.

        This is the whole point of the module: assuming a timezone is how a
        system trades on data it wrongly believes is fresh.
        """
        with pytest.raises(DomainError, match="timezone-naive"):
            ensure_utc(datetime(2026, 1, 1, 12, 0))

    def test_error_names_the_field(self) -> None:
        with pytest.raises(DomainError, match="bar_timestamp"):
            ensure_utc(datetime(2026, 1, 1), field="bar_timestamp")

    def test_passes_through_utc(self) -> None:
        value = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
        assert ensure_utc(value) == value

    def test_converts_other_zones_to_utc(self) -> None:
        ny = datetime(2026, 1, 15, 9, 30, tzinfo=tz("America/New_York"))
        result = ensure_utc(ny)
        assert result.tzinfo is UTC
        assert result == datetime(2026, 1, 15, 14, 30, tzinfo=UTC)  # EST = UTC-5

    def test_converts_across_dst(self) -> None:
        """July is EDT (UTC-4), January is EST (UTC-5)."""
        summer = datetime(2026, 7, 15, 9, 30, tzinfo=tz("America/New_York"))
        assert ensure_utc(summer) == datetime(2026, 7, 15, 13, 30, tzinfo=UTC)


class TestIsAware:
    def test_naive_is_not_aware(self) -> None:
        assert not is_aware(datetime(2026, 1, 1))

    def test_utc_is_aware(self) -> None:
        assert is_aware(datetime(2026, 1, 1, tzinfo=UTC))


class TestTz:
    def test_returns_cached_instance(self) -> None:
        assert tz("America/New_York") is tz("America/New_York")

    def test_unknown_timezone_fails_loudly(self) -> None:
        with pytest.raises(DomainError, match="Unknown timezone"):
            tz("Mars/Olympus_Mons")


class TestParseIso:
    def test_parses_z_suffix(self) -> None:
        assert parse_iso("2026-01-15T14:30:00Z") == datetime(2026, 1, 15, 14, 30, tzinfo=UTC)

    def test_parses_explicit_offset_and_normalises(self) -> None:
        assert parse_iso("2026-01-15T09:30:00-05:00") == datetime(2026, 1, 15, 14, 30, tzinfo=UTC)

    def test_parses_fractional_seconds(self) -> None:
        result = parse_iso("2026-01-15T14:30:00.123456Z")
        assert result.microsecond == 123456

    def test_rejects_offsetless_input_by_default(self) -> None:
        with pytest.raises(DomainError, match="no UTC offset"):
            parse_iso("2026-01-15T14:30:00")

    def test_accepts_offsetless_when_source_timezone_declared(self) -> None:
        result = parse_iso("2026-01-15T09:30:00", assume=tz("America/New_York"))
        assert result == datetime(2026, 1, 15, 14, 30, tzinfo=UTC)

    def test_rejects_garbage(self) -> None:
        with pytest.raises(DomainError, match="not valid ISO-8601"):
            parse_iso("last tuesday")


class TestFromTimestamp:
    def test_converts_seconds(self) -> None:
        assert from_timestamp(0) == EPOCH

    def test_rejects_milliseconds_masquerading_as_seconds(self) -> None:
        """A vendor sending milliseconds is a real and otherwise silent bug."""
        with pytest.raises(DomainError, match="milliseconds"):
            from_timestamp(1_767_000_000_000)


class TestFloorTo:
    @pytest.mark.parametrize(
        ("moment", "minutes", "expected_minute"),
        [
            (datetime(2026, 1, 15, 10, 7, 23, tzinfo=UTC), 5, 5),
            (datetime(2026, 1, 15, 10, 7, 23, tzinfo=UTC), 15, 0),
            (datetime(2026, 1, 15, 10, 47, 59, tzinfo=UTC), 15, 45),
            (datetime(2026, 1, 15, 10, 0, 0, tzinfo=UTC), 5, 0),
        ],
    )
    def test_floors_to_interval(self, moment: datetime, minutes: int, expected_minute: int) -> None:
        result = floor_to(moment, timedelta(minutes=minutes))
        assert result.minute == expected_minute
        assert result.second == 0

    def test_exact_boundary_is_unchanged(self) -> None:
        boundary = datetime(2026, 1, 15, 10, 15, tzinfo=UTC)
        assert floor_to(boundary, timedelta(minutes=15)) == boundary

    def test_hourly_alignment(self) -> None:
        result = floor_to(datetime(2026, 1, 15, 10, 47, tzinfo=UTC), timedelta(hours=1))
        assert result == datetime(2026, 1, 15, 10, 0, tzinfo=UTC)

    def test_rejects_non_positive_interval(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            floor_to(datetime(2026, 1, 15, tzinfo=UTC), timedelta(0))

    def test_rejects_naive_input(self) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            floor_to(datetime(2026, 1, 15), timedelta(minutes=5))

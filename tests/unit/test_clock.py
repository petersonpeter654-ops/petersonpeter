"""Tests for the clock implementations.

The simulated clock is what makes backtest/live parity possible, so its
contract is tested as carefully as any trading logic.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from apex.errors import DomainError
from apex.infra.clock import LiveClock, SimulatedClock
from apex.ports.clock import Clock

START = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


class TestProtocolConformance:
    def test_live_clock_satisfies_protocol(self) -> None:
        assert isinstance(LiveClock(), Clock)

    def test_simulated_clock_satisfies_protocol(self) -> None:
        assert isinstance(SimulatedClock(START), Clock)


class TestLiveClock:
    def test_now_is_aware_utc(self) -> None:
        assert LiveClock().now().tzinfo is UTC

    def test_now_is_monotonic_under_backwards_system_clock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An NTP step backwards must not rewind our view of time.

        Rewinding would let a bar loop reprocess a bar it already handled, and
        would make a staleness check pass on data that is in fact old.
        """
        clock = LiveClock()
        first = clock.now()

        import apex.infra.clock as clock_module

        class _Rewound:
            @staticmethod
            def now(tz: object = None) -> datetime:
                return first - timedelta(seconds=30)

        monkeypatch.setattr(clock_module, "datetime", _Rewound)
        assert clock.now() >= first

    async def test_sleep_of_zero_returns_promptly(self) -> None:
        await asyncio.wait_for(LiveClock().sleep(0), timeout=1.0)

    async def test_negative_sleep_does_not_raise(self) -> None:
        await asyncio.wait_for(LiveClock().sleep(-5), timeout=1.0)

    async def test_sleep_until_past_returns_promptly(self) -> None:
        clock = LiveClock()
        past = clock.now() - timedelta(hours=1)
        await asyncio.wait_for(clock.sleep_until(past), timeout=1.0)


class TestSimulatedClock:
    def test_starts_at_given_instant(self) -> None:
        assert SimulatedClock(START).now() == START

    def test_rejects_naive_start(self) -> None:
        with pytest.raises(DomainError, match="timezone-naive"):
            SimulatedClock(datetime(2026, 1, 15, 12, 0))

    def test_normalises_start_to_utc(self) -> None:
        from apex.timeutil import tz

        clock = SimulatedClock(datetime(2026, 1, 15, 7, 0, tzinfo=tz("America/New_York")))
        assert clock.now() == datetime(2026, 1, 15, 12, 0, tzinfo=UTC)

    async def test_sleep_advances_virtual_time_instantly(self) -> None:
        clock = SimulatedClock(START)
        loop = asyncio.get_running_loop()

        before = loop.time()
        await clock.sleep(3600)
        elapsed_real = loop.time() - before

        assert clock.now() == START + timedelta(hours=1)
        assert elapsed_real < 0.5, "simulated sleep must not actually wait"

    async def test_sleep_yields_to_event_loop(self) -> None:
        """Sibling tasks must still get a turn, or long backtests hang.

        Without a yield, a loop of simulated sleeps starves cancellation checks
        and progress reporting, and the run becomes uninterruptible.
        """
        clock = SimulatedClock(START)
        observed: list[str] = []

        async def sibling() -> None:
            observed.append("sibling ran")

        task = asyncio.create_task(sibling())
        await clock.sleep(60)
        await task

        assert observed == ["sibling ran"]

    async def test_sleep_until_moves_to_target(self) -> None:
        clock = SimulatedClock(START)
        target = START + timedelta(minutes=15)
        await clock.sleep_until(target)
        assert clock.now() == target

    async def test_sleep_until_past_does_not_rewind(self) -> None:
        clock = SimulatedClock(START)
        await clock.sleep_until(START - timedelta(hours=5))
        assert clock.now() == START

    async def test_non_positive_sleep_does_not_move_time(self) -> None:
        clock = SimulatedClock(START)
        await clock.sleep(0)
        await clock.sleep(-10)
        assert clock.now() == START

    def test_advance_to_moves_forward(self) -> None:
        clock = SimulatedClock(START)
        clock.advance_to(START + timedelta(days=1))
        assert clock.now() == START + timedelta(days=1)

    def test_advance_to_rejects_backwards_movement(self) -> None:
        """Backwards movement means bars are being replayed out of order.

        Silently allowing it would invalidate the run while still producing a
        plausible-looking result.
        """
        clock = SimulatedClock(START)
        with pytest.raises(DomainError, match="cannot move backwards"):
            clock.advance_to(START - timedelta(seconds=1))

    def test_advance_by_rejects_negative_delta(self) -> None:
        clock = SimulatedClock(START)
        with pytest.raises(DomainError, match="cannot move backwards"):
            clock.advance_by(timedelta(seconds=-1))

    def test_advance_to_same_instant_is_allowed(self) -> None:
        """Two events within one bar are normal and must not raise."""
        clock = SimulatedClock(START)
        clock.advance_to(START)
        assert clock.now() == START

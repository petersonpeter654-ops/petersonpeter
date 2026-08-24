"""Driving the engine over history.

The runner does not contain a trading system. It contains a loop that advances
a clock and calls :meth:`~apex.application.engine.Engine.run_cycle` — the same
method the live process calls, on the same class, with the same risk manager and
the same trade manager. Nothing branches on whether this is a backtest, because
there is nothing to branch on: the difference is entirely in which adapters were
constructed.

That is the whole design, and it is the reason the backtest is evidence. A
runner that reimplemented the cycle would be testing a second trading system
that happens to resemble the first.

**The order within a step is load-bearing:**

1. Set the clock to the bar's **close**. The bar has now happened.
2. Give the bar to the broker. Orders queued at the previous close fill at this
   bar's *open*; stops and targets are checked against its range.
3. Run the cycle. Strategies see history up to and including this bar and may
   queue orders — which will fill at the *next* bar's open.

Step 2 before step 3 is what stops a strategy from reacting to a bar that also
filled its order at that bar's close.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

from apex.adapters.brokers.simulated import SimulatedBroker
from apex.application.engine import CycleResult, Engine
from apex.application.portfolio import SessionState
from apex.backtest.feed import ReplayFeed
from apex.backtest.report import EquityPoint, PerformanceReport, build_report
from apex.domain.instrument import Instrument
from apex.domain.money import Money
from apex.domain.order import Trade
from apex.domain.types import Timeframe
from apex.errors import DomainError
from apex.infra.clock import SimulatedClock
from apex.infra.logging import get_logger

__all__ = ["BacktestResult", "BacktestRunner"]

log = get_logger(__name__)


@dataclass(slots=True)
class BacktestResult:
    """Everything a run produced."""

    trades: tuple[Trade, ...]
    curve: tuple[EquityPoint, ...]
    report: PerformanceReport
    cycles: int = 0
    signals: int = 0
    refusals: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.report.summary()

    def why_no_trades(self) -> str:
        """Explain a run that did nothing.

        The most common backtest outcome and the least well served by most
        tools: an empty result looks identical whether the strategy found no
        setups, the risk manager vetoed all of them, or the data never loaded.
        These three are distinguished here.
        """
        if self.trades:
            return f"{len(self.trades)} trades were taken"
        if not self.signals:
            if self.skipped:
                top = sorted(self.skipped.items(), key=lambda item: -item[1])[:3]
                detail = ", ".join(f"{reason} ({count})" for reason, count in top)
                return f"no signals were generated; instruments were skipped: {detail}"
            return (
                "no signals were generated across "
                f"{self.cycles} cycles — the strategies found no setups"
            )
        if self.refusals:
            top = sorted(self.refusals.items(), key=lambda item: -item[1])[:3]
            detail = ", ".join(f"{reason} ({count})" for reason, count in top)
            return f"{self.signals} signals were generated and all were refused: {detail}"
        return f"{self.signals} signals were generated but none reached the broker"


class BacktestRunner:
    """Steps a clock through history, driving one engine.

    Args:
        engine: A fully constructed engine. Built by the caller, with simulated
            adapters, so the runner has no say in its configuration — including
            no ability to accidentally relax a limit for the backtest.
        broker: The same simulated broker the engine holds. Needed separately
            because the runner must feed it bars, which is not part of
            :class:`~apex.ports.broker.BrokerPort` — a live broker is pushed by
            the market instead.
        feed: The same replay feed, for the timeline.
        clock: The same simulated clock.
        base_timeframe: The timeframe whose bars drive the loop. Should be the
            shortest any strategy reads: stepping on H4 while a strategy reads
            H1 means it sees four hours of price appear at once and reacts to
            all of it at the same instant.

    Raises:
        DomainError: if the engine, broker and feed do not share one clock.
            Three components disagreeing about the time is the exact shape of a
            lookahead bug, and it is silent.
    """

    def __init__(
        self,
        engine: Engine,
        *,
        broker: SimulatedBroker,
        feed: ReplayFeed,
        clock: SimulatedClock,
        base_timeframe: Timeframe = Timeframe.H1,
    ) -> None:
        if engine.clock is not clock or broker.clock is not clock or feed.clock is not clock:
            raise DomainError(
                "the engine, broker and feed must share one clock. Separate clocks "
                "let one component see a different instant from another, which is "
                "indistinguishable from lookahead and produces no error."
            )
        self.engine = engine
        self.broker = broker
        self.feed = feed
        self.clock = clock
        self.base_timeframe = base_timeframe
        self._log = log.bind(engine=engine.config.name)

    async def run(
        self,
        *,
        warmup_bars: int = 0,
        start: datetime | None = None,
        end: datetime | None = None,
        close_at_end: bool = True,
    ) -> BacktestResult:
        """Replay the loaded history.

        Args:
            warmup_bars: Bars to advance the clock through before letting the
                engine trade. Must cover the longest strategy warmup; recursive
                indicators need considerably more than their period, and a
                strategy evaluated before it has warmed up either raises or —
                worse — computes something.
            start: Skip bars before this instant.
            end: Stop after this instant.
            close_at_end: Flatten open positions on the final bar. On by
                default, because a run that ends holding a large unrealised
                profit reports it as though it had been banked. Turning it off
                is legitimate for a walk-forward segment that hands its
                positions to the next one.

        Returns:
            Trades, equity curve, report, and — importantly — a record of what
            was refused and skipped.
        """
        timeline = [
            moment
            for moment in self.feed.timeline(self.base_timeframe)
            if (start is None or moment >= start) and (end is None or moment <= end)
        ]
        if not timeline:
            raise DomainError(
                "no bars in the requested range; a backtest over no data reports "
                "a flat curve rather than an error unless this is caught here"
            )

        session = self._initial_session()
        curve: list[EquityPoint] = []
        refusals: dict[str, int] = {}
        skipped: dict[str, int] = {}
        cycles = 0
        signals = 0

        for index, moment in enumerate(timeline):
            bar_close = moment + self.base_timeframe.duration
            self.clock.advance_to(bar_close)

            for symbol, bar in self.feed.bars_at(moment, self.base_timeframe).items():
                self.broker.on_bar(self._instrument(symbol), bar)

            if index < warmup_bars:
                continue

            result = await self.engine.run_cycle(session)
            cycles += 1
            signals += len(result.signals)
            self._tally(result, refusals, skipped)

            snapshot = self.broker.snapshot(as_of=bar_close)
            session = session.with_equity(snapshot.equity)
            curve.append(
                EquityPoint(
                    at=bar_close,
                    equity=snapshot.equity,
                    open_positions=snapshot.open_position_count,
                )
            )

        if close_at_end:
            await self._flatten(timeline[-1])
            final = self.broker.snapshot()
            curve.append(EquityPoint(at=self.clock.now(), equity=final.equity))

        trades = tuple(self.broker.trades)
        return BacktestResult(
            trades=trades,
            curve=tuple(curve),
            report=build_report(
                trades, curve, starting_equity=self._starting_equity(curve)
            ),
            cycles=cycles,
            signals=signals,
            refusals=refusals,
            skipped=skipped,
        )

    # ── Internals ───────────────────────────────────────────────────────────

    def _instrument(self, symbol: str) -> Instrument:
        for instrument in self.engine.config.instruments:
            if instrument.symbol == symbol:
                return instrument
        raise DomainError(
            f"history contains {symbol}, which the engine was not configured to "
            "trade; feeding it would move an account against an instrument no "
            "risk limit covers"
        )

    def _initial_session(self) -> SessionState:
        opening = self.broker.balance
        return SessionState(
            peak_equity=opening,
            day_start_equity=opening,
            day_realised_pnl=Money(Decimal(0), opening.currency),
        )

    @staticmethod
    def _starting_equity(curve: Sequence[EquityPoint]) -> Money:
        if not curve:
            raise DomainError("a run with no equity observations cannot be reported on")
        return curve[0].equity

    @staticmethod
    def _tally(
        result: CycleResult, refusals: dict[str, int], skipped: dict[str, int]
    ) -> None:
        for _, decision in result.refusals:
            if decision.reason is not None:
                key = str(decision.reason)
                refusals[key] = refusals.get(key, 0) + 1
        for reason in result.skipped.values():
            # Collapsed to the reason's first clause: "data unavailable: EUR_USD
            # feed is down" and the same for GBP_USD are one problem, and a
            # per-symbol tally would bury it.
            key = reason.split(":")[0].strip()
            skipped[key] = skipped.get(key, 0) + 1

    async def _flatten(self, last_moment: datetime) -> None:
        """Close everything still open at the end of the run.

        A run that finishes holding a large unrealised profit would otherwise
        report it as banked, and the equity curve would end on a number the
        strategy never actually took.
        """
        del last_moment
        for position in await self.broker.positions():
            await self.broker.close_position(position.position_id)

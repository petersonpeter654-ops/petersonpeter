"""The strategy contract.

A strategy is a pure function of a :class:`~apex.domain.market.MarketView`. It
returns a proposal or nothing, and that is the whole of its authority.

**A strategy cannot size a position and cannot open one.** There is no quantity
on :class:`~apex.domain.signal.Signal` to set and no broker in scope to call.
Everything that turns a proposal into an order goes through the risk manager,
which means a strategy that becomes overconfident can only propose more often,
never larger.

Strategies declare their data requirements up front — which timeframes and how
much history — so the engine can fetch once for all of them and refuse to run
one that has not warmed up, rather than letting it compute an indicator from
four bars and act on it.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from apex.domain.market import MarketView
from apex.domain.signal import Signal
from apex.domain.types import Direction, Timeframe

__all__ = [
    "ExitAware","Strategy"]


@runtime_checkable
class ExitAware(Protocol):
    """A strategy that decides when to leave, not just when to enter.

    Some systems are defined by their exit: "hold while price is above its
    moving average" is one rule, and expressing it as an entry plus a fixed
    stop changes it into a different strategy that exits intrabar on a wick.
    A strategy implementing this is asked, once per cycle, whether the idea
    that opened a position still holds.

    Optional. The engine checks for it and strategies without it are managed
    exactly as before.
    """

    def wants_exit(self, view: MarketView, direction: Direction) -> str | None:
        """Return why the position should close now, or ``None`` to hold.

        Called only for positions this strategy opened. Same purity rules as
        :meth:`Strategy.evaluate`: deterministic, no clock, no I/O. The view
        cannot contain an unclosed bar, so the decision is made on closed
        prices and cannot see the future.
        """
        ...


@runtime_checkable
class Strategy(Protocol):
    """Proposes trades from market data. Pure, deterministic, side-effect free."""

    @property
    def name(self) -> str:
        """Stable identifier, stored on every signal and trade it produces.

        Changing it orphans the performance history of everything it traded
        before, so treat it as permanent.
        """
        ...

    @property
    def timeframes(self) -> tuple[Timeframe, ...]:
        """Every timeframe this strategy reads, shortest first.

        The engine fetches the union across all strategies, so declaring one
        that is never used costs a request per cycle, and failing to declare one
        that is used raises rather than silently reading nothing.
        """
        ...

    @property
    def warmup_bars(self) -> int:
        """Bars of history needed on the shortest timeframe before evaluating.

        Must account for recursive indicators, which never fully forget their
        seed — see :func:`~apex.domain.indicators.base.warmup_bars`. An EMA
        computed over 60 bars and the same EMA over 600 give different numbers
        at the same instant, and that difference is a backtest/live divergence
        rather than a rounding detail.
        """
        ...

    def evaluate(self, view: MarketView) -> Signal | None:
        """Look at the market and decide whether to propose a trade.

        Must be deterministic: the same view returns the same answer, every
        time. Must not read a clock — the view carries ``as_of`` — and must not
        perform I/O.

        Returns:
            A proposal, or ``None`` when there is no setup. ``None`` is the
            normal answer and carries no penalty; a strategy that always finds
            something is not a strategy.

        Raises:
            InsufficientDataError: if the view lacks the history it declared.
                Preferable to computing an indicator from too few bars, which
                produces a number rather than an error.
        """
        ...

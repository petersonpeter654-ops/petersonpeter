"""Backtesting.

The runner does not contain a trading system. It advances a clock and calls the
same :meth:`~apex.application.engine.Engine.run_cycle` the live process calls,
on the same class, with the same risk manager. The only difference between a
backtest and production is which adapters were constructed — there is no
``if backtest:`` anywhere, because there is nothing to branch on.

* :mod:`~apex.backtest.feed` — history served against a simulated clock. The
  most dangerous adapter in the system, and the one place lookahead could hide.
* :mod:`~apex.backtest.runner` — the loop, and the order of operations within a
  step.
* :mod:`~apex.backtest.report` — performance measurement that refuses to
  produce a figure the data cannot support.
"""

from __future__ import annotations

from apex.backtest.feed import ReplayFeed, resample
from apex.backtest.report import (
    Benchmark,
    EquityPoint,
    PerformanceReport,
    build_report,
    buy_and_hold,
)
from apex.backtest.runner import BacktestResult, BacktestRunner

__all__ = [
    "BacktestResult",
    "BacktestRunner",
    "Benchmark",
    "EquityPoint",
    "PerformanceReport",
    "ReplayFeed",
    "build_report",
    "buy_and_hold",
    "resample",
]

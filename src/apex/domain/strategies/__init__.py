"""Strategies: what to propose, never how much.

Every strategy here is a pure function of a
:class:`~apex.domain.market.MarketView`. None can size a position — there is no
quantity on :class:`~apex.domain.signal.Signal` to set — and none can open one.
A strategy that becomes overconfident can only propose more often, never larger.

Three are implemented, covering the three market conditions that exist:

* :class:`~apex.domain.strategies.trend_pullback.TrendPullback` — a trend
  pauses and resumes. Natural stop at the swing.
* :class:`~apex.domain.strategies.breakout.Breakout` — a compression resolves.
  The compression is the gate; the break alone is not a setup.
* :class:`~apex.domain.strategies.mean_reversion.MeanReversion` — a stretch
  snaps back. Refuses to trade in a trend, which is where its unbounded loss
  lives.

They are deliberately conventional. The edge in this system is meant to come
from execution, risk control and cost modelling, not from a setup nobody has
thought of.

Five more are research strategies, exported here so the live factory can build
them at all. Exported is not enabled: none is listed in any engine's config,
and an unlisted strategy is never constructed. They were reachable only from
the backtest CLI before, which meant a result measured on them could not be
acted on without editing code.

* :class:`~apex.domain.strategies.smc.SmartMoneyReversal`
* :class:`~apex.domain.strategies.pure_price_action.PurePriceAction`
* :class:`~apex.domain.strategies.crt.CandleRangeTheory`
* :class:`~apex.domain.strategies.chart_patterns.ChartPatterns`
* :class:`~apex.domain.strategies.rsi_pullback.Rsi2Pullback`
"""

from __future__ import annotations

from apex.domain.strategies.base import Strategy
from apex.domain.strategies.breakout import Breakout, BreakoutParams
from apex.domain.strategies.chart_patterns import ChartPatterns, PatternParams
from apex.domain.strategies.crt import CandleRangeTheory, CrtParams
from apex.domain.strategies.mean_reversion import MeanReversion, MeanReversionParams
from apex.domain.strategies.pure_price_action import PureParams, PurePriceAction
from apex.domain.strategies.regime_trend import RegimeTrend, RegimeTrendParams
from apex.domain.strategies.rsi_pullback import Rsi2Params, Rsi2Pullback
from apex.domain.strategies.smc import SmartMoneyReversal, SmcParams
from apex.domain.strategies.time_series_momentum import (
    DonchianBreakout,
    DonchianParams,
    TimeSeriesMomentum,
    TsMomParams,
)
from apex.domain.strategies.trend_pullback import TrendPullback, TrendPullbackParams

__all__ = [
    "Breakout",
    "BreakoutParams",
    "CandleRangeTheory",
    "ChartPatterns",
    "CrtParams",
    "DonchianBreakout",
    "DonchianParams",
    "MeanReversion",
    "MeanReversionParams",
    "PatternParams",
    "PureParams",
    "PurePriceAction",
    "RegimeTrend",
    "RegimeTrendParams",
    "Rsi2Params",
    "Rsi2Pullback",
    "SmartMoneyReversal",
    "SmcParams",
    "Strategy",
    "TimeSeriesMomentum",
    "TrendPullback",
    "TrendPullbackParams",
    "TsMomParams",
]

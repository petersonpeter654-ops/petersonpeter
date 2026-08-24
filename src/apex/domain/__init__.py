"""The pure domain layer: what this system knows about trading.

Nothing here performs I/O, reads a clock, or touches a network, a database or a
broker SDK. That is enforced mechanically by
``tests/unit/test_architecture.py::test_domain_is_pure``, which walks the AST of
every module in this package and fails the build on a disallowed import.

The restriction buys three things:

*Strategies are deterministic.* Given the same :class:`~apex.domain.market.MarketView`
and the same parameters, a strategy returns the same signal — every time, in a
backtest and in production. Anything that could reach a database could also
return a different answer for the same bars.

*Tests need no fixtures.* Every rule in this layer is exercised by constructing
objects and asserting, with no container, no network and no clock.

*The backtest runs the production code path.* Because the decision logic depends
only on values, swapping the adapters underneath it changes where the values
came from and nothing else.

Read the modules in this order: :mod:`~apex.domain.money` and
:mod:`~apex.domain.types` for the vocabulary, :mod:`~apex.domain.instrument` for
contract specifications, :mod:`~apex.domain.bar` for market data,
:mod:`~apex.domain.market` for the point-in-time guarantee, then
:mod:`~apex.domain.signal` and :mod:`~apex.domain.order` for the trade lifecycle.
"""

from __future__ import annotations

from apex.domain.account import AccountSnapshot
from apex.domain.bar import Bar, BarSeries, Quote
from apex.domain.instrument import (
    Instrument,
    InstrumentRegistry,
    default_registry,
    equity,
)
from apex.domain.market import MarketView
from apex.domain.money import Money, from_float, round_to_step, to_decimal
from apex.domain.order import (
    Fill,
    OrderAck,
    OrderRequest,
    OrderState,
    Position,
    Trade,
    new_client_order_id,
)
from apex.domain.signal import (
    Score,
    ScoreComponent,
    Signal,
    TakeProfit,
    sort_by_score,
)
from apex.domain.types import (
    AssetClass,
    Direction,
    ExitReason,
    OrderSide,
    OrderStatus,
    OrderType,
    SignalQuality,
    Timeframe,
    TimeInForce,
    TradeOutcome,
)

__all__ = [
    "AccountSnapshot",
    "AssetClass",
    "Bar",
    "BarSeries",
    "Direction",
    "ExitReason",
    "Fill",
    "Instrument",
    "InstrumentRegistry",
    "MarketView",
    "Money",
    "OrderAck",
    "OrderRequest",
    "OrderSide",
    "OrderState",
    "OrderStatus",
    "OrderType",
    "Position",
    "Quote",
    "Score",
    "ScoreComponent",
    "Signal",
    "SignalQuality",
    "TakeProfit",
    "TimeInForce",
    "Timeframe",
    "Trade",
    "TradeOutcome",
    "default_registry",
    "equity",
    "from_float",
    "new_client_order_id",
    "round_to_step",
    "sort_by_score",
    "to_decimal",
]

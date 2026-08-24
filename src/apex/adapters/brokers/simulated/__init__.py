"""A broker that fills against historical bars.

Written before any real adapter, and deliberately. It is the only venue whose
behaviour is fully known, so it is where the engine, the risk manager and the
reconciler are exercised long before a live credential exists — and because it
satisfies :class:`~apex.ports.broker.BrokerPort` exactly, code proven against it
runs unchanged against OANDA.

The modules, in the order worth reading them:

* :mod:`~apex.adapters.brokers.simulated.costs` — spread, commission and
  financing. Every default is pessimistic; omitted costs are what turn a
  strategy that loses slowly into one that appears to win slowly.
* :mod:`~apex.adapters.brokers.simulated.fills` — the intrabar rules. A bar has
  four prices and no path, and every ambiguity is resolved against the position.
* :mod:`~apex.ports.rates` and :mod:`~apex.adapters.rates` — currency
  conversion, with no default rate of 1.0.
* :mod:`~apex.adapters.brokers.simulated.broker` — the ledger and the port.
"""

from __future__ import annotations

from apex.adapters.brokers.simulated.broker import SimulatedBroker
from apex.adapters.brokers.simulated.costs import (
    BasisPointsCommission,
    CommissionModel,
    FinancingModel,
    NoCommission,
    PerShareCommission,
    PerUnitCommission,
    Spread,
    default_spread_for,
)
from apex.adapters.brokers.simulated.fills import ExitFill, FillModel, SlippageModel
from apex.adapters.rates import FixedRates
from apex.ports.rates import RateSource, convert

__all__ = [
    "BasisPointsCommission",
    "CommissionModel",
    "ExitFill",
    "FillModel",
    "FinancingModel",
    "FixedRates",
    "NoCommission",
    "PerShareCommission",
    "PerUnitCommission",
    "RateSource",
    "SimulatedBroker",
    "SlippageModel",
    "Spread",
    "convert",
    "default_spread_for",
]

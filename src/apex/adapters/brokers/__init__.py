"""Broker adapters.

One per venue, each satisfying :class:`~apex.ports.broker.BrokerPort` exactly.
That exactness is the point: the engine holds a port, so swapping OANDA for the
simulator changes which object was constructed and nothing else.

* :mod:`~apex.adapters.brokers.simulated` — fills against historical bars.
  Written first, and the only venue whose behaviour is fully known.
* :mod:`~apex.adapters.brokers.oanda` — forex.
* :mod:`~apex.adapters.brokers.alpaca` — US equities.
* :mod:`~apex.adapters.brokers.mt5` — crypto via MetaTrader 5. Windows-only, so
  it is imported lazily and the rest of the system builds without it.

Every one of them **translates completely at its boundary**: vendor exceptions
become this system's error taxonomy, vendor units become base-asset units, and
missing fields become ``None`` rather than zero. See
:mod:`~apex.adapters.brokers.base` for the shared machinery and the reasoning.
"""

from __future__ import annotations

from apex.adapters.brokers.base import (
    lots_to_units,
    optional_decimal,
    require_decimal,
    units_to_lots,
    with_retries,
)
from apex.adapters.brokers.simulated import SimulatedBroker

__all__ = [
    "SimulatedBroker",
    "lots_to_units",
    "optional_decimal",
    "require_decimal",
    "units_to_lots",
    "with_retries",
]


def __getattr__(name: str) -> object:
    """Import a real adapter only when it is asked for.

    Each pulls in a vendor SDK that may not be installed — MetaTrader5 cannot be
    installed on Linux at all. Importing eagerly would make ``import
    apex.adapters.brokers`` fail on a machine that only runs backtests.
    """
    if name == "OandaBroker":
        from apex.adapters.brokers.oanda import OandaBroker

        return OandaBroker
    if name == "AlpacaBroker":
        from apex.adapters.brokers.alpaca import AlpacaBroker

        return AlpacaBroker
    if name == "Mt5Broker":
        from apex.adapters.brokers.mt5 import Mt5Broker

        return Mt5Broker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Ports: the boundary between decisions and the outside world.

Every one of these is a :class:`typing.Protocol`. Nothing here has an
implementation, imports a vendor SDK, or knows which broker or database sits
behind it. That is what makes two things possible:

*Backtest/live parity.* The engine holds a ``BrokerPort`` and a
``MarketDataPort``. In production those are OANDA and its data feed; in a
backtest they are a simulated broker and a historical file reader. The engine's
code does not branch on which — there is no ``if backtest:`` anywhere in it,
because there is nothing for it to branch on.

*Bounded change.* Adding a fourth broker means writing one adapter that
satisfies :class:`~apex.ports.broker.BrokerPort`. Nothing above the adapter layer
is touched, and ``tests/unit/test_architecture.py`` fails the build if a vendor
import appears outside ``adapters/``.

Protocols are structural, so an adapter satisfies one by having the right
methods — it does not inherit from anything. They are also
``runtime_checkable``, which makes ``isinstance`` usable in tests to catch a
drifted signature at the point of construction rather than at the first call.
"""

from __future__ import annotations

from apex.ports.broker import BrokerPort, QuantityGrid
from apex.ports.calendar import CalendarPort, Session
from apex.ports.clock import Clock
from apex.ports.market_data import MarketDataPort
from apex.ports.notifier import Notification, NotifierPort, Severity

__all__ = [
    "BrokerPort",
    "CalendarPort",
    "Clock",
    "MarketDataPort",
    "Notification",
    "NotifierPort",
    "QuantityGrid",
    "Session",
    "Severity",
]

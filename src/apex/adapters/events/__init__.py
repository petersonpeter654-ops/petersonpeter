"""Sources of scheduled events.

See :mod:`apex.ports.events` for the contract and :mod:`apex.domain.events` for
why the filter above them is a hard block rather than a scored preference.
"""

from __future__ import annotations

from apex.adapters.events.static import NoEvents, StaticEventSource

__all__ = ["NoEvents", "StaticEventSource"]

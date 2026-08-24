"""Trading calendars.

When a market is open decides three things the engine cannot get wrong: whether
an order can be placed at all, whether a data gap is a fault or a weekend, and
how long is left to exit before liquidity disappears.

This is the one package where wall-clock reasoning belongs. Market hours are
defined in a venue's local time and the UTC offset moves twice a year, so every
calendar computes locally and converts at the boundary. The architecture test
``test_no_direct_wall_clock_use`` permits it here and nowhere else.

Three implementations, one per asset class:

* :class:`~apex.adapters.calendars.forex.ForexCalendar` — one session a week,
  Sunday 17:00 to Friday 17:00 New York.
* :class:`~apex.adapters.calendars.equity.EquityCalendar` — 09:30 to 16:00 New
  York, minus rule-derived holidays, with 13:00 half-days.
* :class:`~apex.adapters.calendars.crypto.CryptoCalendar` — continuous, with an
  optional daily maintenance break for MT5-bridged venues.
"""

from __future__ import annotations

from apex.adapters.calendars.crypto import CryptoCalendar, MaintenanceBreak
from apex.adapters.calendars.equity import EquityCalendar
from apex.adapters.calendars.forex import ForexCalendar
from apex.adapters.calendars.holidays import (
    early_closes,
    is_early_close,
    is_holiday,
    market_holidays,
)
from apex.domain.types import AssetClass
from apex.errors import CalendarError
from apex.ports.calendar import CalendarPort

__all__ = [
    "CryptoCalendar",
    "EquityCalendar",
    "ForexCalendar",
    "MaintenanceBreak",
    "calendar_for",
    "early_closes",
    "is_early_close",
    "is_holiday",
    "market_holidays",
]


def calendar_for(asset_class: AssetClass) -> CalendarPort:
    """The calendar an asset class trades on.

    Raises:
        CalendarError: for an asset class with no calendar. Deliberately not a
            fallback to "always open": a class nobody has defined hours for is a
            gap in configuration, and defaulting it to continuous trading turns
            that gap into orders placed into a closed market.
    """
    if asset_class is AssetClass.FOREX:
        return ForexCalendar()
    if asset_class is AssetClass.CRYPTO:
        return CryptoCalendar()
    if asset_class is AssetClass.STOCK:
        return EquityCalendar()
    if asset_class is AssetClass.METAL:
        # Spot metals quote on the same interbank week as forex.
        return ForexCalendar()
    raise CalendarError(
        f"no trading calendar is defined for {asset_class}. Add one rather than "
        "assuming the market is open — assuming sends orders into a closed venue."
    )

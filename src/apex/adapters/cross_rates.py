"""Conversion rates for instruments with no USD leg.

:class:`~apex.adapters.rates.SeriesRates` reads an instrument's own price as
its conversion rate, which is exact for USD/JPY — the pair *is* JPY per USD —
and undefined for EUR/CHF, where neither leg is the account currency. That gap
is why every cross signal in this system has historically been refused at
sizing with ``no rate to convert CHF into USD``.

This closes it the only honest way: by reading the missing leg from stored
bars. CHF/USD comes from USD/CHF inverted, AUD/USD from AUD/USD directly, and
so on. A currency with no stored leg raises rather than defaulting to 1.0,
which is the same refusal as before and for the same reason — an unconverted
CHF amount added to a USD balance is wrong by the whole exchange rate.

Rates are read as of the bar in force at the requested instant, never a later
one, so a backtest cannot convert yesterday's profit at tomorrow's rate.
"""

from __future__ import annotations

import os
import sqlite3
from bisect import bisect_right
from datetime import datetime, timezone
from decimal import Decimal

from apex.errors import DomainError

__all__ = ["DbCrossRates"]

# currency -> (stored pair, invert?). USD per unit of the currency.
LEGS: dict[str, tuple[str, bool]] = {
    "EUR": ("EUR_USD", False),
    "GBP": ("GBP_USD", False),
    "AUD": ("AUD_USD", False),
    "NZD": ("NZD_USD", False),
    "CHF": ("USD_CHF", True),
    "CAD": ("USD_CAD", True),
    "JPY": ("USD_JPY", True),
}


def _db_path() -> str:
    url = os.environ.get("APEX_DATABASE_URL", "").strip()
    if url.startswith("sqlite:///"):
        return url[len("sqlite:///") :]
    raise DomainError(
        "DbCrossRates needs a sqlite APEX_DATABASE_URL to read conversion legs from"
    )


class DbCrossRates:
    """USD conversion rates assembled from stored major-pair bars."""

    def __init__(self, timeframe: str = "H1", db: str | None = None) -> None:
        self._series: dict[str, tuple[list[datetime], list[Decimal]]] = {}
        con = sqlite3.connect(db or _db_path())
        try:
            for pair, _ in set(LEGS.values()):
                rows = con.execute(
                    "select timestamp, close from bars where symbol=? and timeframe=? "
                    "order by timestamp",
                    (pair, timeframe),
                ).fetchall()
                if not rows:
                    continue
                stamps, closes = [], []
                for ts, close in rows:
                    stamps.append(datetime.fromisoformat(str(ts)).replace(tzinfo=timezone.utc))
                    closes.append(Decimal(str(close)))
                self._series[pair] = (stamps, closes)
        finally:
            con.close()

    def _usd_per(self, currency: str, at: datetime) -> Decimal:
        if currency == "USD":
            return Decimal(1)
        leg = LEGS.get(currency)
        if leg is None or leg[0] not in self._series:
            raise DomainError(
                f"no stored leg to convert {currency} into USD. Fetch the major "
                f"pair it needs rather than assuming a rate."
            )
        pair, invert = leg
        stamps, closes = self._series[pair]
        i = bisect_right(stamps, at) - 1
        if i < 0:
            raise DomainError(
                f"no {pair} bar at or before {at.isoformat()}; the conversion leg "
                "starts after the period being tested"
            )
        price = closes[i]
        if price <= 0:
            raise DomainError(f"{pair} close is {price} at {at.isoformat()}")
        return (Decimal(1) / price) if invert else price

    def rate(self, from_currency: str, to_currency: str, at: datetime) -> Decimal:
        source = from_currency.strip().upper()
        target = to_currency.strip().upper()
        if source == target:
            return Decimal(1)
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        return self._usd_per(source, at) / self._usd_per(target, at)

    def __repr__(self) -> str:
        return f"DbCrossRates({len(self._series)} legs)"

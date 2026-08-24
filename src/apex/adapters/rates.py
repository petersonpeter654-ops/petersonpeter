"""Rate sources.

See :mod:`apex.ports.rates` for the contract and for why there is no default
rate of 1.0.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime
from decimal import Decimal

from apex.domain.bar import BarSeries
from apex.domain.money import to_decimal
from apex.errors import DomainError

__all__ = ["FixedRates", "SeriesRates"]


class FixedRates:
    """Constant rates, for backtests that do not model currency drift.

    A real limitation, stated rather than hidden: holding a JPY-denominated
    position over a period when the yen moved 15% against the dollar produces a
    P&L that is wrong by most of that. Acceptable when the account currency is
    the quote currency of nearly every instrument traded — which is the case for
    a USD account trading USD-quoted pairs and crypto — and not acceptable for a
    book weighted toward crosses.

    Args:
        rates: Mapping of ``("EUR", "USD")`` to the rate. The inverse is derived,
            so only one direction needs supplying.
    """

    def __init__(self, rates: dict[tuple[str, str], Decimal] | None = None) -> None:
        self._rates: dict[tuple[str, str], Decimal] = {}
        for (source, target), value in (rates or {}).items():
            exact = to_decimal(value, field=f"rate {source}/{target}")
            if exact <= 0:
                raise DomainError(f"rate {source}/{target} must be positive, got {exact}")
            self._rates[(source.upper(), target.upper())] = exact

    def rate(self, from_currency: str, to_currency: str, at: datetime) -> Decimal:
        del at  # Fixed rates do not vary with time; the parameter is the contract.
        source = from_currency.strip().upper()
        target = to_currency.strip().upper()
        if source == target:
            return Decimal(1)
        direct = self._rates.get((source, target))
        if direct is not None:
            return direct
        inverse = self._rates.get((target, source))
        if inverse is not None:
            return Decimal(1) / inverse
        raise DomainError(
            f"no rate configured to convert {source} into {target}. Add it rather "
            "than defaulting to 1.0 — an unconverted JPY amount added to a USD "
            "balance is wrong by about two orders of magnitude."
        )

    def __repr__(self) -> str:
        return f"FixedRates({len(self._rates)} pairs)"


class SeriesRates:
    """The instrument's own price, used as its own conversion rate.

    A USD/JPY trade earns JPY, and a USD account needs that in dollars. The rate
    required is JPY per USD — which is exactly what the USD/JPY series already
    says, bar by bar. Reading it from there is both free and correct, where
    :class:`FixedRates` must either be told a constant (wrong by however much the
    yen moved) or raise, which is what made every JPY-quoted backtest refuse
    every signal with ``missing_rate``.

    **Point-in-time.** The rate is taken from the last bar to have *closed* at or
    before the moment asked about, so a conversion performed during replay uses
    the same information the strategy had. A rate read from a bar that has not
    closed is the same lookahead as a price read from one.

    Only the held instrument's own pair is answered; anything else raises, as the
    port requires. This is a backtest convenience for the common single-symbol
    case, not a substitute for a rate feed on a multi-currency book.

    Args:
        base: Base currency of the series, ``USD`` for USD/JPY.
        quote: Quote currency, ``JPY`` for USD/JPY.
        series: The bars whose closes carry the rate.
    """

    def __init__(self, base: str, quote: str, series: BarSeries) -> None:
        self._base = base.strip().upper()
        self._quote = quote.strip().upper()
        self._series = series
        self._ends = [bar.end_time for bar in series]

    def rate(self, from_currency: str, to_currency: str, at: datetime) -> Decimal:
        source = from_currency.strip().upper()
        target = to_currency.strip().upper()
        if source == target:
            return Decimal(1)

        price = self._price_at(at)
        if source == self._base and target == self._quote:
            return price
        if source == self._quote and target == self._base:
            return Decimal(1) / price
        raise DomainError(
            f"no rate available to convert {source} into {target} from a "
            f"{self._base}/{self._quote} series. Supply a rate source that "
            "covers this pair rather than defaulting to 1.0."
        )

    def _price_at(self, at: datetime) -> Decimal:
        """Close of the last bar to have finished by ``at``."""
        index = bisect_right(self._ends, at) - 1
        if index < 0:
            # Before the series begins. Raising beats extrapolating backwards
            # from the first close, which would silently price the warmup.
            raise DomainError(
                f"no {self._base}/{self._quote} bar had closed at "
                f"{at.isoformat()}; no rate exists yet"
            )
        price = self._series[index].close
        if price <= 0:
            raise DomainError(f"{self._base}/{self._quote} close at {at} is not positive")
        return price

    def __repr__(self) -> str:
        return f"SeriesRates({self._base}/{self._quote}, {len(self._ends)} bars)"

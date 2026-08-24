"""Choosing which equities to trade.

Forex and crypto have fixed universes — a dozen pairs, a handful of coins, all
liquid, all defined in code. Equities do not. There are several thousand listed
US tickers and most of them cannot absorb a position without moving, so the
universe is a decision that has to be made repeatedly rather than written down
once.

**What this filters for is executability, not opportunity.** A stock that looks
perfect on a chart and trades 40,000 shares a day is not a trade; it is a
position that cannot be exited. Every criterion here asks whether a fill is
available at something near the screen price, and none of them asks whether the
chart looks good — that is the strategy's job, and conflating the two produces a
screener that quietly becomes an unbacktested strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from apex.domain.bar import BarSeries
from apex.domain.indicators.volatility import atr_percent
from apex.domain.instrument import Instrument
from apex.errors import DomainError, InsufficientDataError

__all__ = ["ScreenResult", "ScreeningCriteria", "Universe", "UniverseScreener"]


@dataclass(frozen=True, slots=True)
class ScreeningCriteria:
    """What a ticker must clear to be tradable.

    Args:
        min_price: Below this, the tick is a large fraction of the price and
            spreads are proportionally enormous. A one-cent spread on a $2 stock
            is 50 basis points before anything else goes wrong.
        max_price: Above this, the contract minimum of one share is a large
            position. A $3,000 share price means position size quantises in
            $3,000 steps, so a 1% risk budget on a small account cannot buy a
            sensible number of them.
        min_dollar_volume: Average daily turnover. The single most useful
            criterion: it combines price and share volume into the question that
            actually matters, which is how much money can move without moving
            the price.
        min_atr_percent: Below this the stock does not move enough for a
            reward-to-risk target to be reachable before the stop is hit by
            noise.
        max_atr_percent: Above this it moves too much to size honestly — a
            biotech that gaps 40% on a trial result cannot be risk-managed with
            a stop.
        lookback: Bars used to compute the averages. Daily bars, so 20 is a
            trading month.

    Raises:
        DomainError: if any bound is inverted or non-positive.
    """

    min_price: Decimal = Decimal(5)
    max_price: Decimal = Decimal(1000)
    min_dollar_volume: Decimal = Decimal(20_000_000)
    min_atr_percent: float = 0.010
    max_atr_percent: float = 0.080
    lookback: int = 20

    def __post_init__(self) -> None:
        if self.min_price <= 0 or self.max_price <= self.min_price:
            raise DomainError(
                f"price band must be increasing and positive, got "
                f"[{self.min_price}, {self.max_price}]"
            )
        if self.min_dollar_volume <= 0:
            raise DomainError("min_dollar_volume must be positive")
        if not 0 < self.min_atr_percent < self.max_atr_percent:
            raise DomainError(
                f"volatility band must be increasing and positive, got "
                f"[{self.min_atr_percent}, {self.max_atr_percent}]"
            )
        if self.lookback < 2:
            raise DomainError("lookback must be at least 2 bars")


@dataclass(frozen=True, slots=True)
class ScreenResult:
    """Why one ticker was accepted or rejected.

    The rejections are the useful part. "The screener returned 40 names" says
    nothing; "310 rejected for turnover, 90 for volatility" says the criteria
    are doing something, and which one is binding.
    """

    symbol: str
    accepted: bool
    reason: str = ""
    price: Decimal | None = None
    dollar_volume: Decimal | None = None
    atr_percent: float | None = None

    def __str__(self) -> str:
        verdict = "accepted" if self.accepted else f"rejected ({self.reason})"
        return f"{self.symbol}: {verdict}"


@dataclass(frozen=True, slots=True)
class Universe:
    """The outcome of a screening pass."""

    accepted: tuple[Instrument, ...] = field(default_factory=tuple)
    results: tuple[ScreenResult, ...] = field(default_factory=tuple)

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(instrument.symbol for instrument in self.accepted)

    def rejection_counts(self) -> dict[str, int]:
        """How many were rejected by each criterion.

        The diagnostic that says whether the criteria are calibrated. A screen
        rejecting everything for one reason usually means that threshold is
        wrong, not that the market has no tradable stocks in it.
        """
        counts: dict[str, int] = {}
        for result in self.results:
            if not result.accepted:
                counts[result.reason] = counts.get(result.reason, 0) + 1
        return counts

    def summary(self) -> str:
        rejected = len(self.results) - len(self.accepted)
        parts = ", ".join(
            f"{count} {reason}" for reason, count in sorted(self.rejection_counts().items())
        )
        return f"{len(self.accepted)} accepted, {rejected} rejected" + (
            f" ({parts})" if parts else ""
        )


class UniverseScreener:
    """Reduces a candidate list to the tickers that can actually be traded.

    Args:
        criteria: The thresholds to apply.

    Pure: it takes bars and returns a verdict, with no I/O of its own. The
    caller fetches the daily history, which means the screen can be run over
    stored data in a backtest exactly as it runs live — and a backtest whose
    universe was chosen with hindsight is worthless, so that matters.
    """

    def __init__(self, criteria: ScreeningCriteria | None = None) -> None:
        self.criteria = criteria or ScreeningCriteria()

    def screen(self, candidates: dict[Instrument, BarSeries]) -> Universe:
        """Apply the criteria to each candidate's daily history."""
        accepted: list[Instrument] = []
        results: list[ScreenResult] = []
        for instrument, bars in candidates.items():
            result = self.assess(instrument, bars)
            results.append(result)
            if result.accepted:
                accepted.append(instrument)
        accepted.sort(key=lambda instrument: instrument.symbol)
        return Universe(tuple(accepted), tuple(results))

    def assess(self, instrument: Instrument, bars: BarSeries) -> ScreenResult:
        """Judge one ticker.

        Criteria are applied cheapest-first and the first failure wins, so the
        reported reason is the most fundamental one. A ticker that is both too
        cheap and too illiquid reports "price", which is the thing to look at.
        """
        criteria = self.criteria
        if len(bars) < criteria.lookback:
            return ScreenResult(
                instrument.symbol,
                accepted=False,
                reason="insufficient_history",
            )

        window = bars.tail(criteria.lookback)
        price = window.last.close

        if price < criteria.min_price:
            return ScreenResult(
                instrument.symbol, accepted=False, reason="price_too_low", price=price
            )
        if price > criteria.max_price:
            return ScreenResult(
                instrument.symbol, accepted=False, reason="price_too_high", price=price
            )

        turnover = self._dollar_volume(window)
        if turnover is None:
            return ScreenResult(
                instrument.symbol,
                accepted=False,
                reason="no_volume_reported",
                price=price,
            )
        if turnover < criteria.min_dollar_volume:
            return ScreenResult(
                instrument.symbol,
                accepted=False,
                reason="turnover_too_low",
                price=price,
                dollar_volume=turnover,
            )

        try:
            volatility = atr_percent(window, min(14, criteria.lookback - 1)).last
        except InsufficientDataError:
            return ScreenResult(
                instrument.symbol, accepted=False, reason="insufficient_history", price=price
            )

        if volatility < criteria.min_atr_percent:
            reason = "too_quiet"
        elif volatility > criteria.max_atr_percent:
            reason = "too_volatile"
        else:
            reason = ""

        return ScreenResult(
            instrument.symbol,
            accepted=not reason,
            reason=reason,
            price=price,
            dollar_volume=turnover,
            atr_percent=volatility,
        )

    @staticmethod
    def _dollar_volume(bars: BarSeries) -> Decimal | None:
        """Average daily turnover: shares traded times the price they traded at.

        Computed per bar rather than as average volume times current price. A
        stock that has halved has half the turnover it appears to have if the
        two are multiplied after averaging, and it is the stocks that have
        halved which most need screening out.

        ``None`` when the feed reports no volume, which must not read as "low
        turnover" — one is missing data and the other is a fact about the stock.
        """
        total = Decimal(0)
        counted = 0
        for bar in bars:
            if bar.volume <= 0:
                continue
            total += bar.volume * bar.close
            counted += 1
        if counted == 0:
            return None
        return total / Decimal(counted)

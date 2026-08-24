"""Performance measurement.

Backtest statistics are easy to compute and easy to over-read. Every figure here
carries the qualification it needs, and several deliberately refuse to produce a
number rather than produce a misleading one.

Three things this module will not do:

*It will not annualise a short run.* A CAGR from six weeks of data is an
extrapolation of noise, and multiplying by eight makes it look like a finding.
:attr:`PerformanceReport.cagr` is ``None`` below a year and the raw return is
reported instead.

*It will not report a ratio from a handful of trades.* Sharpe from 12 trades has
a confidence interval wider than any value it could take. The sample size sits
beside every ratio, and :attr:`PerformanceReport.is_significant` says plainly
whether there is enough to read.

*It will not hide an infinite profit factor.* A run with no losing trades has an
undefined profit factor, not an excellent one. It is ``None``, and that usually
means the sample is too small rather than that the strategy is remarkable.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from itertools import pairwise

from apex.domain.money import Money
from apex.domain.order import Trade
from apex.domain.types import ExitReason, TradeOutcome
from apex.errors import DomainError

__all__ = [
    "Benchmark",
    "EquityPoint",
    "PerformanceReport",
    "build_report",
    "buy_and_hold",
]

MINIMUM_TRADES_FOR_RATIOS = 30
"""Below this, ratios are reported but flagged as not meaningful.

Thirty is not a magic number — it is the conventional point at which a sample
mean starts behaving. The purpose of the constant is that the threshold is
stated somewhere rather than assumed by whoever reads the output.
"""

DAYS_PER_YEAR = Decimal(365)


@dataclass(frozen=True, slots=True)
class EquityPoint:
    """One observation of account equity."""

    at: datetime
    equity: Money
    open_positions: int = 0


@dataclass(frozen=True, slots=True)
class PerformanceReport:
    """What a run actually did.

    Every field is either a fact about the trades or explicitly ``None`` where
    the data cannot support a figure.
    """

    starting_equity: Money
    ending_equity: Money
    trades: int
    wins: int
    losses: int
    scratches: int

    gross_profit: Money
    gross_loss: Money
    net_pnl: Money
    commission: Money
    financing: Money

    max_drawdown: Decimal
    max_drawdown_at: datetime | None
    longest_losing_streak: int

    expectancy_r: Decimal | None
    """Mean R per trade — the number that decides whether the edge is real."""
    average_win_r: Decimal | None
    average_loss_r: Decimal | None
    """Reported separately because their ratio is what a win rate has to beat.
    A 40% win rate is excellent at 3R average wins against 1R losses and fatal
    the other way round, and the two are indistinguishable from expectancy alone."""
    profit_factor: Decimal | None
    sharpe: float | None
    sortino: float | None

    span: timedelta
    cagr: Decimal | None
    by_exit_reason: dict[ExitReason, int] = field(default_factory=dict)
    by_strategy: dict[str, int] = field(default_factory=dict)
    by_symbol: dict[str, int] = field(default_factory=dict)

    @property
    def calmar(self) -> Decimal | None:
        """Annual return per unit of worst drawdown.

        The comparison that survives a change of leverage. Two runs with the
        same return are not equally good if one of them fell 50% on the way,
        and position size can always be scaled to trade one for the other.
        ``None`` where CAGR is (a run under a year), or where nothing ever fell.
        """
        if self.cagr is None or self.max_drawdown <= 0:
            return None
        return self.cagr / self.max_drawdown

    @property
    def total_return(self) -> Decimal:
        """Fraction gained or lost over the run. Not annualised."""
        if self.starting_equity.amount <= 0:
            raise DomainError("starting equity must be positive to compute a return")
        return (
            self.ending_equity.amount - self.starting_equity.amount
        ) / self.starting_equity.amount

    @property
    def win_rate(self) -> Decimal | None:
        """Fraction of decided trades that won. Scratches are excluded.

        Counting a breakeven exit as a loss understates a strategy that manages
        its risk well; counting it as a win overstates one that scratches
        constantly. It is neither.
        """
        decided = self.wins + self.losses
        return None if decided == 0 else Decimal(self.wins) / Decimal(decided)

    @property
    def is_significant(self) -> bool:
        """Whether there are enough trades for the ratios to mean anything."""
        return self.trades >= MINIMUM_TRADES_FOR_RATIOS

    def caveats(self) -> list[str]:
        """Everything a reader should know before believing the numbers.

        Returned rather than logged so the dashboard and the report can show the
        same warnings, and so a run that is not worth acting on says so next to
        its own results.
        """
        notes: list[str] = []
        if not self.is_significant:
            notes.append(
                f"only {self.trades} trades; below {MINIMUM_TRADES_FOR_RATIOS} the "
                "ratios below have confidence intervals wider than their values"
            )
        if self.span < timedelta(days=365):
            notes.append(
                f"the run covers {self.span.days} days, so there is no annualised "
                "return — extrapolating a short window multiplies its noise"
            )
        if self.losses == 0 and self.trades:
            notes.append(
                "no losing trades, which makes profit factor undefined rather than "
                "excellent; this nearly always means the sample is too small"
            )
        if self.max_drawdown >= Decimal("0.20"):
            notes.append(
                f"peak-to-trough drawdown reached {self.max_drawdown:.1%}, which is "
                "the figure that decides whether a strategy is survivable in practice"
            )
        return notes

    def summary(self) -> str:
        lines = [
            f"{self.trades} trades over {self.span.days} days",
            f"return {self.total_return:.2%}, max drawdown {self.max_drawdown:.2%}",
            f"net {self.net_pnl}, costs {self.commission + self.financing}",
        ]
        if self.win_rate is not None:
            lines.append(f"win rate {self.win_rate:.1%}")
        if self.expectancy_r is not None:
            lines.append(f"expectancy {self.expectancy_r:.3f}R per trade")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class Benchmark:
    """What simply holding the instrument did over the very same bars.

    The bar a strategy has to clear, and the one a backtest reported against
    zero quietly hides: any positive number looks like success until you ask
    what owning the thing would have paid. Reported with drawdown and Calmar
    because "beat buy-and-hold" and "beat it per unit of risk" are different
    claims, and a strategy can lose the first while winning the second.
    """

    total_return: Decimal
    max_drawdown: Decimal
    cagr: Decimal | None
    calmar: Decimal | None

    def summary(self) -> str:
        head = (
            f"buy & hold  return {self.total_return:.2%}, "
            f"max drawdown {self.max_drawdown:.2%}"
        )
        if self.cagr is not None:
            head += f", CAGR {self.cagr:.2%}"
        if self.calmar is not None:
            head += f", Calmar {self.calmar:.2f}"
        return head


def buy_and_hold(closes: Sequence[Decimal], span: timedelta) -> Benchmark | None:
    """Hold one unit from the first close to the last, and measure it.

    Deliberately measured on the same closes the strategy replayed, so the two
    cover one window and one instrument. Returns ``None`` when there is nothing
    to hold or the series opens at a non-positive price.

    No spread is charged: a benchmark is entered once and exited once, and at
    that frequency the cost is invisible next to the drift it is measuring.
    Being marginally generous to the benchmark is the safe direction for a
    number whose job is to be hard to beat.
    """
    if len(closes) < 2 or closes[0] <= 0:
        return None
    first, last = closes[0], closes[-1]

    peak = first
    worst = Decimal(0)
    for price in closes:
        if price > peak:
            peak = price
        if peak > 0:
            fall = (peak - price) / peak
            if fall > worst:
                worst = fall

    total_return = last / first - 1
    cagr: Decimal | None = None
    if span >= timedelta(days=365) and last > 0:
        years = Decimal(span.days) / DAYS_PER_YEAR
        cagr = Decimal(str(float(last / first) ** (1 / float(years)))) - 1
    calmar = (cagr / worst) if (cagr is not None and worst > 0) else None
    return Benchmark(total_return=total_return, max_drawdown=worst, cagr=cagr, calmar=calmar)


def build_report(
    trades: Sequence[Trade],
    curve: Sequence[EquityPoint],
    *,
    starting_equity: Money,
) -> PerformanceReport:
    """Compute a report from a run's trades and equity curve.

    Args:
        trades: Closed trades, in any order.
        curve: Equity observations, oldest first. Drawdown is measured from this
            rather than from the trade list, because a drawdown that happens
            entirely in open positions never appears in closed trades — and that
            is exactly the drawdown that ends an account.
        starting_equity: Opening balance.

    Raises:
        DomainError: if the trades span more than one currency. Adding a JPY
            result to a USD one produces a figure that is wrong in both.
    """
    currency = starting_equity.currency
    for trade in trades:
        if trade.net_pnl.currency != currency:
            raise DomainError(
                f"trade {trade.trade_id} is denominated in {trade.net_pnl.currency} "
                f"but the account is in {currency}; convert before reporting"
            )

    ending = curve[-1].equity if curve else starting_equity
    wins = [t for t in trades if t.outcome is TradeOutcome.WIN]
    losses = [t for t in trades if t.outcome is TradeOutcome.LOSS]
    scratches = [t for t in trades if t.outcome is TradeOutcome.BREAKEVEN]

    gross_profit = _total((t.net_pnl for t in wins), currency)
    gross_loss = _total((t.net_pnl for t in losses), currency)
    commission = _total((t.commission for t in trades if t.commission), currency)
    financing = _total((t.financing for t in trades if t.financing), currency)

    drawdown, drawdown_at = _max_drawdown(curve)
    r_multiples = [t.r_multiple for t in trades if t.r_multiple is not None]

    return PerformanceReport(
        starting_equity=starting_equity,
        ending_equity=ending,
        trades=len(trades),
        wins=len(wins),
        losses=len(losses),
        scratches=len(scratches),
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        net_pnl=_total((t.net_pnl for t in trades), currency),
        commission=commission,
        financing=financing,
        max_drawdown=drawdown,
        max_drawdown_at=drawdown_at,
        longest_losing_streak=_longest_losing_streak(trades),
        expectancy_r=_mean(r_multiples),
        average_win_r=_mean([t.r_multiple for t in wins if t.r_multiple is not None]),
        average_loss_r=_mean([t.r_multiple for t in losses if t.r_multiple is not None]),
        profit_factor=_profit_factor(gross_profit, gross_loss),
        sharpe=_sharpe(curve),
        sortino=_sortino(curve),
        span=_span(curve),
        cagr=_cagr(starting_equity, ending, _span(curve)),
        by_exit_reason=_count(t.exit_reason for t in trades),
        by_strategy=_count(t.strategy or "unattributed" for t in trades),
        by_symbol=_count(t.instrument.symbol for t in trades),
    )


# ── Helpers ─────────────────────────────────────────────────────────────────


def _total(amounts: Iterable[Money], currency: str) -> Money:
    total = Money(Decimal(0), currency)
    for amount in amounts:
        total = total + amount
    return total


def _count[T: Hashable](values: Iterable[T]) -> dict[T, int]:
    counts: dict[T, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _mean(values: Sequence[Decimal]) -> Decimal | None:
    if not values:
        return None
    return sum(values, Decimal(0)) / Decimal(len(values))


def _profit_factor(gross_profit: Money, gross_loss: Money) -> Decimal | None:
    """Gross winnings over gross losses.

    ``None`` when there were no losses. That is not an infinitely good result —
    it is an undefined ratio, and reporting it as a number invites a reader to
    compare it against a strategy that has both.
    """
    if gross_loss.amount == 0:
        return None
    return gross_profit.amount / abs(gross_loss.amount)


def _longest_losing_streak(trades: Sequence[Trade]) -> int:
    """The run of consecutive losses, in the order they closed.

    The figure that decides whether a strategy is psychologically and
    financially survivable. A 55% win rate says nothing about whether eleven
    losses arrived in a row.
    """
    ordered = sorted(trades, key=lambda t: t.closed_at)
    longest = 0
    current = 0
    for trade in ordered:
        if trade.outcome is TradeOutcome.LOSS:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _max_drawdown(curve: Sequence[EquityPoint]) -> tuple[Decimal, datetime | None]:
    """Deepest peak-to-trough fall in equity, as a fraction.

    Measured on equity rather than on closed trades, so a drawdown that happened
    entirely in open positions is counted. That is the one that ends accounts,
    and a trade-based measure cannot see it at all.
    """
    peak: Decimal | None = None
    worst = Decimal(0)
    worst_at: datetime | None = None
    for point in curve:
        value = point.equity.amount
        if peak is None or value > peak:
            peak = value
        if peak and peak > 0:
            fall = (peak - value) / peak
            if fall > worst:
                worst = fall
                worst_at = point.at
    return worst, worst_at


def _returns(curve: Sequence[EquityPoint]) -> list[float]:
    """Period-over-period returns from the equity curve."""
    values = [float(point.equity.amount) for point in curve]
    return [
        (later - earlier) / earlier
        for earlier, later in pairwise(values)
        if earlier > 0
    ]


def _sharpe(curve: Sequence[EquityPoint]) -> float | None:
    """Mean return over its standard deviation, per period.

    **Not annualised.** Annualising requires knowing the sampling frequency, and
    an equity curve sampled per bar has a frequency that changes with the
    timeframe and with market hours. A per-period figure is comparable between
    two runs on the same data; an annualised one invites comparison with figures
    computed a different way.
    """
    returns = _returns(curve)
    if len(returns) < 2:
        return None
    mean = sum(returns) / len(returns)
    variance = sum((value - mean) ** 2 for value in returns) / (len(returns) - 1)
    deviation = math.sqrt(variance)
    if deviation == 0:
        return None
    return mean / deviation


def _sortino(curve: Sequence[EquityPoint]) -> float | None:
    """Sharpe, counting only downside deviation.

    The more honest of the two for a trading strategy: upside volatility is not
    a risk, and penalising it rewards strategies that never win big.
    """
    returns = _returns(curve)
    if len(returns) < 2:
        return None
    mean = sum(returns) / len(returns)
    downside = [value for value in returns if value < 0]
    if not downside:
        return None
    variance = sum(value**2 for value in downside) / len(downside)
    deviation = math.sqrt(variance)
    if deviation == 0:
        return None
    return mean / deviation


def _span(curve: Sequence[EquityPoint]) -> timedelta:
    if len(curve) < 2:
        return timedelta(0)
    return curve[-1].at - curve[0].at


def _cagr(start: Money, end: Money, span: timedelta) -> Decimal | None:
    """Compound annual growth rate, or ``None`` for a run shorter than a year.

    Refusing below a year is the point. Annualising six weeks multiplies its
    noise by eight and presents the result as a rate.
    """
    if span < timedelta(days=365) or start.amount <= 0 or end.amount <= 0:
        return None
    years = Decimal(span.days) / DAYS_PER_YEAR
    growth = end.amount / start.amount
    return Decimal(str(float(growth) ** (1 / float(years)))) - 1

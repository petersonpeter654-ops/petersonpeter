"""Does this result beat its own null?

A backtest number means nothing on its own. Buy-and-hold answers "did the
trading beat owning the thing"; this module answers the prior question — "could
a rule with no edge have produced this on data shaped like ours anyway".

The null is built by permuting the bars rather than by simulating a market.
Each bar is decomposed into an overnight gap and three intrabar offsets, in log
space, and those four numbers move together as a unit when the order is
shuffled. What survives is every property a trend rule does not trade on: the
distribution of returns, their fat tails, the volatility of each instrument,
the shape of an individual candle, and the calendar. What is destroyed is the
only thing it does trade on — the order events arrive in, and therefore every
trend, every breakout and every serial correlation in the series.

So a strategy that scores well on permuted data was never reading a trend. It
was reading the return distribution, or the drift, or a bug.

Two properties make this worth more than a walk-forward split:

*It needs no held-out data.* A split spends half the history to test the other
half, and on a decade of daily bars there is not enough of either. Every
permutation reuses the whole series.

*It audits the harness, not just the strategy.* Permuted bars are
unpredictable by construction, so a system with lookahead still scores well on
them. A null mean that sits near zero is evidence the feed's point-in-time
guarantee held; a null mean that is comfortably positive means the result being
tested is measuring the backtester rather than the market. That check is
otherwise very hard to make, and :mod:`~apex.backtest.feed` is the one place
lookahead could hide.

What this does not do
─────────────────────
It does not correct for how many strategies were tried before this one. A
p-value of 0.03 on the eleventh rule tested is not the same evidence as 0.03 on
the first, and nothing here knows which this is. It does not permute across
instruments together, so a portfolio null also loses the correlation between
symbols and is looser than the real world. And it says a result is unlikely
under the null; it does not say the edge will persist.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise
from random import Random

from apex.domain.bar import Bar, BarSeries
from apex.errors import DomainError

__all__ = [
    "MINIMUM_PERMUTATIONS",
    "PermutationTest",
    "permutation_test",
    "permute",
]

MINIMUM_PERMUTATIONS = 20
"""Below this the smallest reachable p-value is too coarse to mean anything.

With ``n`` permutations the best possible p-value is ``1 / (n + 1)``, and
:attr:`PermutationTest.is_significant` is a strict ``< 0.05`` — so 19
permutations bottom out at exactly 0.05 and can never clear it, 20 reach 0.0476
and can, and 99 are needed before 0.01 is expressible at all. Asking for fewer
is not a cheaper test, it is a test that cannot return the answer being asked
for, so it raises instead.
"""


@dataclass(frozen=True, slots=True)
class PermutationTest:
    """How the real run compares with runs on shuffled versions of its own data.

    Attributes:
        observed: The statistic from the real bars. Whatever was measured —
            total return, expectancy in R — as long as larger is better.
        null: The same statistic from each permuted run, ascending.
        p_value: Share of the null at or above ``observed``, counting the
            observed value itself. Never zero: with ``n`` permutations the
            floor is ``1 / (n + 1)``, because a finite sample cannot establish
            more than it contains.
    """

    observed: Decimal
    null: tuple[Decimal, ...]
    p_value: float

    @property
    def null_mean(self) -> Decimal:
        """Average statistic under the null.

        For a trend rule paying costs this should be *negative*: shuffled bars
        have no trend to catch, and the fees are still charged. A null mean at
        or above zero on a costed run is worth understanding before reading the
        p-value beside it.
        """
        return sum(self.null, Decimal(0)) / Decimal(len(self.null))

    @property
    def null_best(self) -> Decimal:
        """The luckiest permutation. The bar the real run actually had to clear."""
        return self.null[-1]

    @property
    def is_significant(self) -> bool:
        """``p < 0.05``, with the usual caveat that 0.05 is a convention.

        It is not a verdict. It says this result would be uncommon if the
        strategy had no edge, on this one series, having tried this one rule.
        """
        return self.p_value < 0.05

    def summary(self) -> str:
        verdict = "beats its null" if self.is_significant else "NOT distinguishable from luck"
        return (
            f"permutation  p = {self.p_value:.4f} over {len(self.null)} shuffles "
            f"({verdict}); observed {self.observed:.4f} against null mean "
            f"{self.null_mean:.4f}, best {self.null_best:.4f}"
        )


def permutation_test(observed: Decimal, null: Sequence[Decimal]) -> PermutationTest:
    """Score a real result against statistics from permuted runs.

    Args:
        observed: The real run's statistic. Larger must mean better; pass a
            negated value for a statistic where it does not.
        null: One statistic per permuted run.

    Returns:
        The comparison, with the p-value already computed.

    Raises:
        DomainError: if fewer than :data:`MINIMUM_PERMUTATIONS` were supplied.
    """
    if len(null) < MINIMUM_PERMUTATIONS:
        raise DomainError(
            f"{len(null)} permutations cannot express a p-value below "
            f"{1 / (len(null) + 1):.3f}; at least {MINIMUM_PERMUTATIONS} are needed "
            "for the conventional 0.05 threshold to be reachable at all"
        )
    # The observed run counts as one draw from the null. Omitting it allows a
    # p-value of exactly zero, which claims the result is impossible by chance
    # on evidence that only ever contained a finite number of samples.
    at_least_as_good = sum(1 for value in null if value >= observed)
    return PermutationTest(
        observed=observed,
        null=tuple(sorted(null)),
        p_value=(1 + at_least_as_good) / (len(null) + 1),
    )


def permute(series: BarSeries, rng: Random) -> BarSeries:
    """Shuffle the order of a series' price changes, keeping its shape.

    Each bar after the first is reduced to four log quantities — the gap from
    the previous close to this open, and the high, low and close as offsets
    from this open — which are shuffled as one unit and replayed onto the
    original timestamps.

    Moving the four together is what keeps the output a legal series. The
    offsets encode the candle's geometry, so a bar that closed near its high
    still closes near its high wherever it lands, and ``high >= low`` holds by
    construction rather than by repair. Shuffling the four independently would
    manufacture bars no market printed.

    Args:
        series: The bars to permute. Prices are already guaranteed positive by
            :class:`~apex.domain.bar.Bar`, which is what makes the log safe.
        rng: Seeded externally, so a null distribution can be reproduced.

    Returns:
        A series with the same symbol, timeframe, timestamps and first bar, and
        the same multiset of price changes in a different order.

    Raises:
        DomainError: if the series is too short to have any change to shuffle.

    Note:
        Timestamps are **not** permuted. The calendar — which bars are Mondays,
        where the weekend gaps fall, when a session is short — is a property of
        the venue rather than of the strategy, and a null that scrambled it
        would be testing against a market that does not exist.
    """
    bars = tuple(series)
    if len(bars) < 3:
        raise DomainError(
            f"{series.symbol} has {len(bars)} bars; permuting needs at least 3 so "
            "that there are two changes to reorder"
        )

    # Decomposed against the PREVIOUS close, so the shuffled series stays
    # continuous: each new open is priced off the open before it, and the level
    # the series reaches is a consequence of the shuffled changes rather than
    # something carried over from the original.
    changes: list[tuple[float, float, float, float, Decimal]] = []
    for previous, bar in pairwise(bars):
        open_ = math.log(float(bar.open) / float(previous.close))
        changes.append(
            (
                open_,
                math.log(float(bar.high) / float(bar.open)),
                math.log(float(bar.low) / float(bar.open)),
                math.log(float(bar.close) / float(bar.open)),
                bar.volume,
            )
        )
    rng.shuffle(changes)

    rebuilt = [bars[0]]
    close = float(bars[0].close)
    for bar, (gap, high, low, shut, volume) in zip(bars[1:], changes, strict=True):
        opened = close * math.exp(gap)
        close = opened * math.exp(shut)
        rebuilt.append(
            Bar(
                timestamp=bar.timestamp,
                timeframe=bar.timeframe,
                open=_price(opened),
                # Clamped, not trusted. The offsets order these correctly in
                # float, but the conversion to Decimal rounds each one
                # separately and can close a gap of less than a tick — which
                # Bar rejects outright rather than tolerating.
                high=max(_price(opened * math.exp(high)), _price(opened), _price(close)),
                low=min(_price(opened * math.exp(low)), _price(opened), _price(close)),
                close=_price(close),
                volume=volume,
            )
        )
    return BarSeries(series.symbol, series.timeframe, rebuilt)


def _price(value: float) -> Decimal:
    """A float price as a Decimal, at a precision no venue quotes beyond.

    Twelve significant digits is far past the tick of anything tradeable and
    far short of float's noise floor, so the round-trip neither invents
    precision nor loses a real one.
    """
    return round(Decimal(repr(value)), 12)

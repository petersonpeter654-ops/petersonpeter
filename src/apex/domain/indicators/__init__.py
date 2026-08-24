"""Indicators: statistics computed from bars.

Everything here is a pure function of a :class:`~apex.domain.bar.BarSeries` or a
sequence of floats. No state, no caching between calls, no clock. Given the same
bars, an indicator returns the same values in a backtest and in production —
which is what makes the two comparable at all.

Three conventions run through the package, each described in detail in
:mod:`apex.domain.indicators.base`:

1. **Output is index-aligned to input.** One value per bar, always, so two
   indicators with different warmups can be compared position by position
   without anyone computing an offset.
2. **Warmup is ``None``, never a substitute.** Not zero, not NaN — a value that
   does not exist is absent, and reading it raises.
3. **Statistics are floats; prices are Decimals.** Indicators compute in float.
   :mod:`apex.domain.indicators.structure` is the exception and works entirely
   in ``Decimal``, because swing levels and Fibonacci retracements *are* prices.
   Crossing back from a statistic to a price goes through
   :meth:`~apex.domain.instrument.Instrument.to_price`.

The modules split by what they answer. :mod:`~apex.domain.indicators.trend` —
is there a direction. :mod:`~apex.domain.indicators.momentum` — how stretched.
:mod:`~apex.domain.indicators.volatility` — how wide, and thus how large a
position may be. :mod:`~apex.domain.indicators.volume` — how much
participation, with the caveat that spot forex has none.
:mod:`~apex.domain.indicators.structure` — where the levels are.
"""

from __future__ import annotations

from apex.domain.indicators.base import (
    IndicatorSeries,
    Smoothing,
    warmup_bars,
)
from apex.domain.indicators.momentum import (
    Stochastic,
    rate_of_change,
    rsi,
    stochastic,
)
from apex.domain.indicators.structure import (
    EXTENSION_RATIOS,
    RETRACEMENT_RATIOS,
    FibonacciLevels,
    MarketStructure,
    StructureTrend,
    SwingKind,
    SwingPoint,
    fibonacci_levels,
    find_swings,
    market_structure,
    price_range,
)
from apex.domain.indicators.trend import (
    MACD,
    DirectionalIndex,
    adx,
    ema,
    macd,
    sma,
    wma,
)
from apex.domain.indicators.volatility import (
    BollingerBands,
    KeltnerChannels,
    atr,
    atr_percent,
    bollinger_bands,
    keltner_channels,
    stdev,
    true_ranges,
)
from apex.domain.indicators.volume import (
    AnchoredVWAP,
    on_balance_volume,
    relative_volume,
    typical_prices,
    vwap,
)

__all__ = [
    "EXTENSION_RATIOS",
    "MACD",
    "RETRACEMENT_RATIOS",
    "AnchoredVWAP",
    "BollingerBands",
    "DirectionalIndex",
    "FibonacciLevels",
    "IndicatorSeries",
    "KeltnerChannels",
    "MarketStructure",
    "Smoothing",
    "Stochastic",
    "StructureTrend",
    "SwingKind",
    "SwingPoint",
    "adx",
    "atr",
    "atr_percent",
    "bollinger_bands",
    "ema",
    "fibonacci_levels",
    "find_swings",
    "keltner_channels",
    "macd",
    "market_structure",
    "on_balance_volume",
    "price_range",
    "rate_of_change",
    "relative_volume",
    "rsi",
    "sma",
    "stdev",
    "stochastic",
    "true_ranges",
    "typical_prices",
    "vwap",
    "warmup_bars",
    "wma",
]

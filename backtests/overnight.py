#!/usr/bin/env python3
"""Does the equity risk premium accrue overnight, in OUR data?

The documented result is that most of the equity return arrives between the
close and the next open, not during the session. If that holds here it is a
premise worth building a strategy on — structural, not a pattern found by
searching, which is what every failed rule in this book has been.

Measured before anything is built, and measured on the instrument we would
actually trade: an Exness stock CFD, not the share. Two costs decide it and
neither appears in a naive backtest — an overnight-only rule crosses the spread
TWICE a day, and a CFD position held overnight pays financing. The break-even
spread is therefore the whole question, so it is what this reports.

Daily bars are resampled from the stored H1 session bars, so "open" is the
session open and "previous close" the prior session's close.
"""
import os, sys, asyncio, statistics, math
os.environ["DJANGO_SETTINGS_MODULE"] = "apex.settings"
os.environ["APEX_DATABASE_URL"] = "sqlite:////home/peterson/newpro/backtests/stocks.db"
sys.path.insert(0, "/home/peterson/newpro/src")

from apex.storage.database import Database, configure  # noqa: E402
configure()
from apex.backtest.feed import resample  # noqa: E402
from apex.domain.types import Timeframe  # noqa: E402
from apex.storage.repositories import BarRepository  # noqa: E402

SYMBOLS = ["AAPL", "MSFT", "AMZN", "NVDA", "TSLA", "META", "GOOGL", "JPM", "XOM"]
db = Database(os.environ["APEX_DATABASE_URL"])

print(f"{'symbol':<8}{'days':>6}{'overnight%':>12}{'intraday%':>11}{'total%':>10}"
      f"{'on/day bp':>11}{'breakeven bp':>14}{'on win%':>9}")
rows = []
for sym in SYMBOLS:
    bars = asyncio.run(db.run(lambda s=sym: BarRepository().recent(s, Timeframe.H1, 20000)))
    daily = resample(bars, Timeframe.D1)
    o = [float(b.open) for b in daily]
    c = [float(b.close) for b in daily]
    # overnight return t = open[t] / close[t-1] - 1 ; intraday t = close[t]/open[t] - 1
    on = [o[i] / c[i - 1] - 1 for i in range(1, len(daily))]
    intra = [c[i] / o[i] - 1 for i in range(1, len(daily))]
    tot = [c[i] / c[i - 1] - 1 for i in range(1, len(daily))]
    comp = lambda xs: (math.prod(1 + x for x in xs) - 1) * 100
    mean_on_bp = statistics.mean(on) * 10_000
    # An overnight-only position is opened and closed once a day: two spread
    # crossings, so break-even is half the daily edge per crossing.
    breakeven_bp = mean_on_bp / 2
    win = sum(1 for x in on if x > 0) / len(on) * 100
    rows.append((sym, len(daily), comp(on), comp(intra), comp(tot), mean_on_bp, breakeven_bp, win))
    print(f"{sym:<8}{len(daily):>6}{comp(on):>12.1f}{comp(intra):>11.1f}{comp(tot):>10.1f}"
          f"{mean_on_bp:>11.2f}{breakeven_bp:>14.2f}{win:>9.1f}")

n = len(rows)
print(f"\n{'MEAN':<8}{'':>6}{sum(r[2] for r in rows)/n:>12.1f}{sum(r[3] for r in rows)/n:>11.1f}"
      f"{sum(r[4] for r in rows)/n:>10.1f}{sum(r[5] for r in rows)/n:>11.2f}"
      f"{sum(r[6] for r in rows)/n:>14.2f}{sum(r[7] for r in rows)/n:>9.1f}")
print(f"\novernight beat intraday in {sum(1 for r in rows if r[2] > r[3])} of {n} symbols")

# ── Against the venue's actual costs ────────────────────────────────────────
# Spread and swap read from the live terminal 2026-08-24. An overnight-only
# position is a full round trip every day: it pays the whole spread, not half,
# plus one night of financing.
COST_BP = {"AAPL": 4.83 + 1.37, "MSFT": 6.55 + 2.08, "AMZN": 2.67 + 1.15,
           "NVDA": 7.67 + 0.93, "TSLA": 3.15 + 1.51, "META": 11.44 + 2.38,
           "GOOGL": 9.17 + 1.48, "JPM": 8.99 + 1.53, "XOM": 8.55 + 0.71}

print(f"\n{'symbol':<8}{'edge bp/day':>13}{'cost bp/day':>13}{'net bp/day':>12}   verdict")
survivors = []
for sym, _, _, _, _, edge, _, _ in rows:
    cost = COST_BP[sym]; net = edge - cost
    if net > 0:
        survivors.append(sym)
    print(f"{sym:<8}{edge:>13.2f}{cost:>13.2f}{net:>12.2f}   {'survives' if net > 0 else 'costs exceed it'}")
mean_edge = sum(r[5] for r in rows) / len(rows)
mean_cost = sum(COST_BP.values()) / len(COST_BP)
print(f"\n{'MEAN':<8}{mean_edge:>13.2f}{mean_cost:>13.2f}{mean_edge - mean_cost:>12.2f}")
print(f"survives costs: {survivors or 'none'}")

# Stability of the survivors: an edge concentrated in one stretch is a story
# about that stretch.
print("\nper-window overnight edge, bp/day (5 equal windows, oldest first)")
import asyncio as _a
for sym in SYMBOLS:
    bars = _a.run(db.run(lambda s=sym: BarRepository().recent(s, Timeframe.H1, 20000)))
    daily = resample(bars, Timeframe.D1)
    o = [float(b.open) for b in daily]; c = [float(b.close) for b in daily]
    on = [o[i] / c[i - 1] - 1 for i in range(1, len(daily))]
    size = len(on) // 5
    parts = [statistics.mean(on[i * size:(i + 1) * size]) * 10_000 for i in range(5)]
    beats = sum(1 for p in parts if p > COST_BP[sym])
    print(f"  {sym:<7}" + "".join(f"{p:>9.2f}" for p in parts) + f"   beats cost in {beats}/5")

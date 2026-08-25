#!/usr/bin/env python3
"""Cross-sectional momentum: rank the universe, hold the leaders.

Every equity test in this project so far asked "is THIS stock going up?" — a
time-series question, and one that loses to simply holding, because equities
drift upward and a rule that is ever flat forfeits the drift. Cross-sectional
momentum asks a different question: "which stocks are going up MOST?" It ranks
the universe, holds the top few, and rebalances monthly. It is a relative bet,
so the drift that defeats a trend filter is not what it has to beat.

Convention follows Jegadeesh & Titman: rank on the trailing twelve months
SKIPPING the most recent one, because the last month reverses. Equal weight,
monthly rebalance, long only.

Two costs are charged, because the last equity idea died on them: the full
spread on every position actually changed at a rebalance, plus financing for
every day held. Turnover is what makes this survivable where an overnight rule
was not — monthly rebalancing pays the spread once a month, not twice a day.

Benchmark is the equal-weighted universe, held. That is the honest comparison:
it is what you get for making no decisions at all.
"""
import os, sys, asyncio, statistics
os.environ["DJANGO_SETTINGS_MODULE"] = "apex.settings"
os.environ["APEX_DATABASE_URL"] = "sqlite:////home/peterson/newpro/backtests/stocks.db"
sys.path.insert(0, "/home/peterson/newpro/src")
from apex.storage.database import Database, configure  # noqa: E402
configure()
from apex.domain.types import Timeframe  # noqa: E402
from apex.storage.repositories import BarRepository  # noqa: E402

LOOKBACK, SKIP, HOLD, TOP = 252, 21, 21, 8
SPREAD_BP, SWAP_BP = 8.0, 1.6      # medians measured on the venue 2026-08-24

db = Database(os.environ["APEX_DATABASE_URL"])
symbols = [s.strip() for s in open("/tmp/symlist.txt")]
series, dates = {}, {}
for sym in symbols:
    bars = asyncio.run(db.run(lambda s=sym: BarRepository().recent(s, Timeframe.D1, 3000)))
    if len(bars) < 1250:
        continue
    series[sym] = [float(b.close) for b in bars]
    dates[sym] = [b.timestamp.date() for b in bars]

# Align on a common calendar: use the longest series' dates and take each
# symbol's close on those dates, dropping any symbol that does not cover them.
# Anchor on a RECENT common window, not on the longest series. Anchoring on the
# longest one asks every symbol to cover six years and drops the whole universe
# down to the two oldest listings — which is how this first reported a
# two-symbol "cross-section".
anchor = max(series, key=lambda s: len(series[s]))
cal = dates[anchor][-1200:]
aligned = {}
for sym in series:
    idx = {d: c for d, c in zip(dates[sym], series[sym])}
    if sum(1 for d in cal if d in idx) < len(cal) * 0.95:
        continue
    last = None
    row = []
    for d in cal:
        last = idx.get(d, last)
        row.append(last)
    if row[0] is None:
        continue
    aligned[sym] = row
names = sorted(aligned)
print(f"{len(names)} symbols aligned over {len(cal)} trading days "
      f"({cal[0]} -> {cal[-1]})\n")

def run(start: int, end: int) -> tuple[float, float, int]:
    """Equity multiple for the strategy and for the held universe."""
    equity, bench, turnover = 1.0, 1.0, 0
    held: list[str] = []
    t = start
    while t + HOLD < end:
        scores = {}
        for s in names:
            past, recent = aligned[s][t - LOOKBACK], aligned[s][t - SKIP]
            if past and past > 0:
                scores[s] = recent / past - 1
        picks = sorted(scores, key=lambda s: -scores[s])[:TOP]
        changed = len(set(picks) ^ set(held))
        turnover += changed
        # Cost: the spread on each position actually changed, plus swap on the
        # whole book for every day held.
        cost = (changed / max(len(picks), 1)) * SPREAD_BP / 10_000
        cost += HOLD * SWAP_BP / 10_000
        rets = [aligned[s][t + HOLD] / aligned[s][t] - 1 for s in picks if aligned[s][t]]
        equity *= (1 + sum(rets) / len(rets) - cost) if rets else 1
        allr = [aligned[s][t + HOLD] / aligned[s][t] - 1 for s in names if aligned[s][t]]
        bench *= 1 + sum(allr) / len(allr)
        held = picks
        t += HOLD
    return equity, bench, turnover

first = LOOKBACK + SKIP
total = len(cal)

# A single parameter set proves nothing — the question is whether the result is
# a plateau or a knife-edge. A real effect should survive holding more or fewer
# names and ranking over a different horizon; an artefact will not.
print(f"{'lookback':>9}{'top':>5}{'hold':>6}{'strategy':>11}{'benchmark':>11}{'windows':>9}")
grid = []
for LB in (126, 252):
    for TP in (4, 8, 12, 20):
        LOOKBACK, TOP = LB, TP
        first = LOOKBACK + SKIP
        edges = (total - first) // 4
        wins = 0
        for w in range(4):
            a, b = first + w * edges, first + (w + 1) * edges
            s_eq, b_eq, _ = run(a, b)
            wins += s_eq > b_eq
        s_eq, b_eq, _ = run(first, total)
        grid.append((LB, TP, wins, (s_eq - 1) * 100, (b_eq - 1) * 100))
        print(f"{LB:>9}{TP:>5}{HOLD:>6}{(s_eq - 1) * 100:>10.1f}%{(b_eq - 1) * 100:>10.1f}%{wins:>7}/4")

beat_full = sum(1 for _, _, _, s_, b_ in grid if s_ > b_)
mean_edge = sum(s_ - b_ for _, _, _, s_, b_ in grid) / len(grid)
print(f"\n{beat_full} of {len(grid)} parameter sets beat the held universe over the full period")
print(f"mean excess over benchmark: {mean_edge:+.1f} percentage points")
print(f"total windows beaten: {sum(g[2] for g in grid)}/{len(grid) * 4}  "
      f"(a coin flip gives {len(grid) * 2})")

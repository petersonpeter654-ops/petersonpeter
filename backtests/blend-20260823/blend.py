#!/usr/bin/env python3
"""Hold the asset AND run the strategy. Does the pair beat holding alone?

Every test so far asked whether a strategy beats buy-and-hold, and the answer
was always no. This asks a different question. The strategies are not competitors
to holding — they are defensive: their drawdowns are 11-18% against BTC's 54%,
and trend/BTC made +9.42% in the window BTC fell 41.63%. Something that pays out
while the hold is bleeding is a hedge, and the right way to judge a hedge is what
it does to the portfolio that owns it, not whether it wins on its own.

So: allocate w to the regime strategy and 1-w to simply holding, rebalance
monthly, and look at Calmar across w. If any w > 0 beats w = 0, the blend is
worth something even though the strategy alone never was.

No lookahead: signal from bar i's close earns bar i+1's return, as before.
"""
import sqlite3
from decimal import Decimal

DB = "/home/peterson/newpro/backtests/matrix-20260822/bars-snapshot.db"
REBALANCE = 730          # hours ~= monthly
HALF_BP = {"BTC_USD": 0.65, "ETH_USD": 2.05}


def closes(sym, limit=32000):
    db = sqlite3.connect(DB)
    rows = [r[0] for r in db.execute(
        "select cast(close as real) from (select close,timestamp from bars where symbol=? "
        "and timeframe='H1' order by timestamp desc limit ?) order by timestamp", (sym, limit))]
    db.close()
    return rows


def strategy_curve(px, window, half_bp):
    """Equity of the regime rule alone: long above its average, else cash."""
    eq, pos, run_sum = [1.0], 0, 0.0
    hist = []
    for i in range(len(px) - 1):
        hist.append(px[i])
        if len(hist) > window:
            hist.pop(0)
        v = eq[-1]
        want = 1 if (len(hist) >= window and px[i] > sum(hist) / len(hist)) else 0
        if want != pos:
            v *= (1 - half_bp / 10000.0)
            pos = want
        if pos:
            v *= px[i + 1] / px[i]
        eq.append(v)
    return eq


def stats(curve, hours):
    peak, mdd = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        mdd = max(mdd, (peak - v) / peak)
    yrs = hours / (24 * 365)
    cagr = (curve[-1] / curve[0]) ** (1 / yrs) - 1
    return {"ret": (curve[-1] / curve[0] - 1) * 100, "mdd": mdd * 100,
            "cagr": cagr * 100, "calmar": (cagr / mdd) if mdd > 0 else None}


def blend(hold, strat, w):
    """w in the strategy, 1-w held, rebalanced back to those weights monthly."""
    total = 1.0
    a, b = total * w, total * (1 - w)
    out = [1.0]
    for i in range(1, len(hold)):
        a *= strat[i] / strat[i - 1]
        b *= hold[i] / hold[i - 1]
        total = a + b
        if i % REBALANCE == 0:            # drift back to target weights
            a, b = total * w, total * (1 - w)
        out.append(total)
    return out


for sym in ("BTC_USD", "ETH_USD"):
    px = closes(sym)
    hold = [p / px[0] for p in px]
    strat = strategy_curve(px, 800, HALF_BP[sym])
    n = min(len(hold), len(strat))
    hold, strat = hold[:n], strat[:n]
    print(f"\n=== {sym} — {n} H1 bars, SMA-800 regime blended with holding ===")
    print(f"{'weight in strategy':<22}{'net on $100k':>14}{'ret%':>9}{'maxDD%':>9}{'CAGR%':>8}{'Calmar':>8}")
    print("-" * 70)
    base = None
    for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        s = stats(blend(hold, strat, w), n)
        if w == 0.0:
            base = s["calmar"]
        flag = "  <-- beats holding" if base is not None and s["calmar"] and s["calmar"] > base else ""
        label = "0% (hold only)" if w == 0 else ("100% (strategy only)" if w == 1 else f"{w:.0%}")
        print(f"{label:<22}{s['ret']*1000:>14,.0f}{s['ret']:>9.1f}{s['mdd']:>9.1f}"
              f"{s['cagr']:>8.1f}{(s['calmar'] or 0):>8.2f}{flag}")

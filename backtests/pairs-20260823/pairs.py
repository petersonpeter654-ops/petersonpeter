#!/usr/bin/env python3
"""Statistical arbitrage on FX majors: trade the spread, not the direction.

Every directional strategy tested on forex lost, and the reason is structural:
EUR_USD returned -2.4% over four years, so there is no drift to harvest and a
directional bet just pays costs. A pairs trade does not need drift. It needs two
series that wander apart and come back, and it earns from the coming back.

Method, deliberately plain:

* Hedge ratio from an ordinary least-squares fit of A on B over a rolling
  window, so the spread is A minus what B says A should be.
* z-score of that spread against its own rolling mean and deviation.
* Enter when the spread is stretched, exit when it reverts, stop if it stretches
  much further — a spread that keeps widening is a relationship that has broken,
  which is the way this strategy loses money.

**On look-ahead**, which is the whole risk in pairs research: every statistic at
bar i uses bars strictly before i, and the position taken at i earns bar i+1's
return. Fitting the hedge ratio over the full sample and then "testing" on it is
the classic way this idea looks profitable and is not.
"""
import sqlite3
from itertools import combinations

DB = "/home/peterson/newpro/backtests/matrix-20260822/bars-snapshot.db"
SYMBOLS = ("EUR_USD", "GBP_USD", "USD_JPY")
HALF_BP = 0.35          # per leg, per side. EURUSDm measured 0.69bp full width.


def load():
    db = sqlite3.connect(DB)
    out = {}
    for s in SYMBOLS:
        rows = db.execute(
            "select timestamp, cast(close as real) from (select timestamp, close from bars "
            "where symbol=? and timeframe='H1' order by timestamp desc limit 32000) "
            "order by timestamp", (s,)).fetchall()
        out[s] = dict(rows)
    db.close()
    stamps = sorted(set.intersection(*(set(d) for d in out.values())))
    return {s: [out[s][t] for t in stamps] for s in SYMBOLS}, stamps


def run(a, b, window, entry_z, exit_z, stop_z):
    """Long the spread when it is cheap, short when rich, flat in between."""
    eq, pos, trades, wins = [1.0], 0, 0, 0
    entry_eq = 1.0
    n = len(a)
    for i in range(window, n - 1):
        xa, xb = a[i - window:i], b[i - window:i]
        mb = sum(xb) / window
        ma = sum(xa) / window
        var = sum((v - mb) ** 2 for v in xb)
        if var <= 0:
            eq.append(eq[-1]); continue
        beta = sum((xa[k] - ma) * (xb[k] - mb) for k in range(window)) / var
        spread = [xa[k] - beta * xb[k] for k in range(window)]
        ms = sum(spread) / window
        sd = (sum((v - ms) ** 2 for v in spread) / window) ** 0.5
        if sd <= 0:
            eq.append(eq[-1]); continue
        z = (a[i] - beta * b[i] - ms) / sd

        want = pos
        if pos == 0:
            if z > entry_z: want = -1        # spread rich: short A, long B
            elif z < -entry_z: want = 1
        else:
            if abs(z) < exit_z or abs(z) > stop_z:
                want = 0

        v = eq[-1]
        if want != pos:
            # Two legs cross the spread on entry and again on exit.
            v *= (1 - 2 * HALF_BP / 10000.0)
            if pos != 0:
                trades += 1
                if v > entry_eq: wins += 1
            if want != 0:
                entry_eq = v
            pos = want
        if pos:
            ra = a[i + 1] / a[i] - 1
            rb = b[i + 1] / b[i] - 1
            v *= 1 + pos * (ra - beta * b[i] / a[i] * rb)
        eq.append(v)
    return eq, trades, wins


def stats(eq, hours):
    peak, mdd = eq[0], 0.0
    for v in eq:
        peak = max(peak, v); mdd = max(mdd, (peak - v) / peak)
    yrs = hours / (24 * 365)
    cagr = (eq[-1] / eq[0]) ** (1 / yrs) - 1 if eq[-1] > 0 else -1
    return {"ret": (eq[-1] / eq[0] - 1) * 100, "mdd": mdd * 100,
            "cagr": cagr * 100, "calmar": (cagr / mdd) if mdd > 0 else None}


px, stamps = load()
print(f"{len(stamps)} aligned H1 bars ({len(stamps)/24/365:.1f} years)\n")
print(f"{'pair':<20}{'window':>8}{'net $100k':>12}{'ret%':>8}{'maxDD%':>9}{'Calmar':>8}{'trades':>8}{'win%':>7}")
print("-" * 80)
for x, y in combinations(SYMBOLS, 2):
    for window in (200, 500, 1000):
        eq, trades, wins = run(px[x], px[y], window, 2.0, 0.5, 4.0)
        if trades < 5:
            continue
        s = stats(eq, len(stamps))
        print(f"{x+'/'+y:<20}{window:>8}{s['ret']*1000:>12,.0f}{s['ret']:>8.1f}"
              f"{s['mdd']:>9.1f}{(s['calmar'] or 0):>8.2f}{trades:>8}{wins/trades*100:>7.1f}")

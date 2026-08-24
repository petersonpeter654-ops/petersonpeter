#!/usr/bin/env python3
"""Pairs on the instruments that actually have a prior.

The first attempt tested three FX majors sharing a USD leg — correlated, but not
cointegrated, and it found nothing. These are different:

* **XAU/XAG** — gold and silver share a driver and have held a stable ratio for
  a very long time. This is the pair that passed walk-forward 5/5 in earlier work
  on another codebase; testing it here is the actual port of that result.
* **AUD/USD vs NZD/USD** — two commodity currencies, same hemisphere, same trade
  cycle, routinely the most cointegrated pair in FX.

Same method and the same lookahead discipline as before: statistics at bar i use
bars strictly before i, the position taken at i earns bar i+1's return, and both
legs pay a half-spread on entry and on exit.
"""
import sqlite3
from itertools import product

DB = "fx.db"
SNAP = "/home/peterson/newpro/backtests/matrix-20260822/bars-snapshot.db"
HALF_BP = {"XAU_USD": 1.0, "XAG_USD": 3.5, "AUD_USD": 0.5, "NZD_USD": 0.8}


def series(sym):
    for db, q in ((DB, "select ts, close from bars where symbol=? order by ts"),
                  (SNAP, "select timestamp, cast(close as real) from bars "
                         "where symbol=? and timeframe='H1' order by timestamp")):
        try:
            con = sqlite3.connect(db)
            rows = con.execute(q, (sym,)).fetchall()
            con.close()
            if rows:
                return dict(rows)
        except sqlite3.Error:
            continue
    return {}


def aligned(x, y):
    a, b = series(x), series(y)
    keys = sorted(set(a) & set(b))
    return [a[k] for k in keys], [b[k] for k in keys], len(keys)


def run(a, b, window, entry_z, exit_z, stop_z, cost_bp):
    eq, pos, trades, wins = [1.0], 0, 0, 0
    entry_eq = 1.0
    for i in range(window, len(a) - 1):
        xa, xb = a[i - window:i], b[i - window:i]
        ma, mb = sum(xa) / window, sum(xb) / window
        var = sum((v - mb) ** 2 for v in xb)
        if var <= 0:
            eq.append(eq[-1]); continue
        beta = sum((xa[k] - ma) * (xb[k] - mb) for k in range(window)) / var
        sp = [xa[k] - beta * xb[k] for k in range(window)]
        ms = sum(sp) / window
        sd = (sum((v - ms) ** 2 for v in sp) / window) ** 0.5
        if sd <= 0:
            eq.append(eq[-1]); continue
        z = (a[i] - beta * b[i] - ms) / sd
        want = pos
        if pos == 0:
            if z > entry_z: want = -1
            elif z < -entry_z: want = 1
        elif abs(z) < exit_z or abs(z) > stop_z:
            want = 0
        v = eq[-1]
        if want != pos:
            v *= (1 - 2 * cost_bp / 10000.0)
            if pos != 0:
                trades += 1
                if v > entry_eq: wins += 1
            if want != 0: entry_eq = v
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


PAIRS = (("XAU_USD", "XAG_USD"), ("AUD_USD", "NZD_USD"))
print(f"{'pair':<20}{'win':>6}{'z':>5}{'net $100k':>12}{'ret%':>8}{'maxDD%':>9}{'Calmar':>8}{'trades':>8}{'win%':>7}")
print("-" * 83)
for x, y in PAIRS:
    a, b, n = aligned(x, y)
    if n < 5000:
        print(f"{x}/{y}: only {n} aligned bars"); continue
    cost = HALF_BP[x] + HALF_BP[y]
    for window, ez in product((250, 500, 1000), (2.0, 2.5)):
        eq, trades, wins = run(a, b, window, ez, 0.5, 4.0, cost)
        if trades < 10: continue
        s = stats(eq, n)
        star = "  <--" if s["ret"] > 0 and (s["calmar"] or 0) > 0.3 else ""
        print(f"{x+'/'+y:<20}{window:>6}{ez:>5.1f}{s['ret']*1000:>12,.0f}{s['ret']:>8.1f}"
              f"{s['mdd']:>9.1f}{(s['calmar'] or 0):>8.2f}{trades:>8}{wins/trades*100:>7.1f}{star}")
    print()

#!/usr/bin/env python3
"""Forex on daily bars — the last untested axis.

Every one of today's ~750 backtests ran on H1. The one rule that worked all
session used an 800-hour (33-day) average, and "slower is better" was the
consistent direction of travel. So this asks the obvious remaining question:
does the same trend-following idea work on forex when the bar is a day rather
than an hour?

Long-only is wrong for FX — a currency pair has no drift to be long of — so this
runs the rule in both directions: long above the average, SHORT below it, which
is the honest form of a trend follower on an instrument that goes both ways.
Buy-and-hold is reported alongside, but on FX it is close to meaningless (EUR_USD
returned -2.4% over four years); the real test is whether the rule makes money
at all.

No lookahead: the signal is bar i's close against an average of bars before it,
and it earns bar i+1's return. Each switch pays a half-spread.
"""
import sqlite3, time
from collections import defaultdict

SNAP = "/home/peterson/newpro/backtests/matrix-20260822/bars-snapshot.db"
HALF_BP = {"EUR_USD":0.35,"GBP_USD":0.5,"USD_JPY":0.5,"AUD_USD":0.5,
           "NZD_USD":0.8,"AUD_NZD":1.0}


def daily(sym):
    """Resample H1 closes to daily: the last close of each UTC day."""
    rows = []
    for db, q in (("fx.db", "select ts, close from bars where symbol=? order by ts"),
                  (SNAP, "select timestamp, cast(close as real) from bars where symbol=? "
                         "and timeframe='H1' order by timestamp")):
        try:
            con = sqlite3.connect(db); rows = con.execute(q, (sym,)).fetchall(); con.close()
            if rows: break
        except sqlite3.Error:
            continue
    if not rows: return []
    byday = {}
    for ts, close in rows:
        key = time.strftime("%Y-%m-%d", time.gmtime(int(ts))) if isinstance(ts, int) \
              else str(ts)[:10]
        byday[key] = float(close)
    return [byday[k] for k in sorted(byday)]


def run(px, window, half_bp, long_only):
    eq, pos = [1.0], 0
    switches = 0
    for i in range(len(px) - 1):
        v = eq[-1]
        want = 0
        if i >= window:
            avg = sum(px[i - window:i]) / window
            if px[i] > avg: want = 1
            elif not long_only: want = -1
        if want != pos:
            v *= (1 - half_bp / 10000.0); switches += 1; pos = want
        if pos:
            v *= 1 + pos * (px[i + 1] / px[i] - 1)
        eq.append(v)
    return eq, switches


def stats(eq, days):
    peak, mdd = eq[0], 0.0
    for v in eq:
        peak = max(peak, v); mdd = max(mdd, (peak - v) / peak)
    yrs = days / 365
    cagr = (eq[-1] / eq[0]) ** (1 / yrs) - 1 if eq[-1] > 0 else -1
    return {"ret": (eq[-1]/eq[0]-1)*100, "mdd": mdd*100, "cagr": cagr*100,
            "calmar": (cagr/mdd) if mdd > 0 else None}


print(f"{'symbol':<10}{'rule':<16}{'net $100k':>12}{'ret%':>8}{'maxDD%':>9}{'Calmar':>8}{'switch':>8}")
print("-" * 71)
total = defaultdict(float)
for sym in ("EUR_USD","GBP_USD","USD_JPY","AUD_USD","NZD_USD","AUD_NZD"):
    px = daily(sym)
    if len(px) < 400:
        print(f"{sym:<10}only {len(px)} daily bars"); continue
    bh = stats([p/px[0] for p in px], len(px))
    print(f"{sym:<10}{'buy & hold':<16}{bh['ret']*1000:>12,.0f}{bh['ret']:>8.1f}"
          f"{bh['mdd']:>9.1f}{(bh['calmar'] or 0):>8.2f}{1:>8}")
    for w in (20, 50, 100, 200):
        for lo, tag in ((False, "L/S"), (True, "long-only")):
            eq, sw = run(px, w, HALF_BP[sym], lo)
            s = stats(eq, len(px))
            total[(w, tag)] += s["ret"] * 1000
            mark = "  <--" if s["ret"] > 0 else ""
            print(f"{'':<10}{'SMA'+str(w)+' '+tag:<16}{s['ret']*1000:>12,.0f}{s['ret']:>8.1f}"
                  f"{s['mdd']:>9.1f}{(s['calmar'] or 0):>8.2f}{sw:>8}{mark}")
    print()
print("SUM of net across all six pairs, by rule:")
for (w, tag), v in sorted(total.items(), key=lambda kv: -kv[1]):
    print(f"   SMA{w:<5}{tag:<11}{v:>12,.0f}")

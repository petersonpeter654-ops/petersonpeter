#!/usr/bin/env python3
"""Gold and silver as directional instruments, not as a pair.

The pair failed because the ratio between them stopped mean-reverting. That says
nothing about each metal on its own — and unlike FX majors, gold has had real
drift. Trend-following needs drift; this is the test of whether these two have
enough of it.

Run on both timeframes, because the one rule that worked all session was slow:
H1 with hour-windows, and D1 with day-windows. Long-only and long/short, since
FX showed the short side can be actively destructive.

No lookahead: signal from bar i's close against an average of earlier bars,
earning bar i+1's return. Each switch pays a half-spread.
"""
import sqlite3, time

HALF_BP = {"XAU_USD": 1.0, "XAG_USD": 3.5}   # silver quotes far wider than gold


def load(sym):
    con = sqlite3.connect("fx.db")
    rows = con.execute("select ts, close from bars where symbol=? order by ts", (sym,)).fetchall()
    con.close()
    return rows


def to_daily(rows):
    byday = {}
    for ts, c in rows:
        byday[time.strftime("%Y-%m-%d", time.gmtime(int(ts)))] = float(c)
    return [byday[k] for k in sorted(byday)]


def run(px, window, half_bp, long_only):
    eq, pos, sw = [1.0], 0, 0
    for i in range(len(px) - 1):
        v = eq[-1]
        want = 0
        if i >= window:
            avg = sum(px[i - window:i]) / window
            if px[i] > avg: want = 1
            elif not long_only: want = -1
        if want != pos:
            v *= (1 - half_bp / 10000.0); sw += 1; pos = want
        if pos:
            v *= 1 + pos * (px[i + 1] / px[i] - 1)
        eq.append(v)
    return eq, sw


def stats(eq, periods_per_year, n):
    peak, mdd = eq[0], 0.0
    for v in eq:
        peak = max(peak, v); mdd = max(mdd, (peak - v) / peak)
    yrs = n / periods_per_year
    cagr = (eq[-1] / eq[0]) ** (1 / yrs) - 1 if eq[-1] > 0 else -1
    return {"ret": (eq[-1]/eq[0]-1)*100, "mdd": mdd*100, "cagr": cagr*100,
            "calmar": (cagr/mdd) if mdd > 0 else None}


for sym in ("XAU_USD", "XAG_USD"):
    rows = load(sym)
    hourly = [float(c) for _, c in rows]
    day = to_daily(rows)
    half = HALF_BP[sym]
    for label, px, ppy, windows in (("H1", hourly, 24*365, (200, 400, 800, 1600)),
                                    ("D1", day, 365, (20, 50, 100, 200))):
        bh = stats([p/px[0] for p in px], ppy, len(px))
        print(f"\n=== {sym} on {label} — {len(px)} bars ({len(px)/ppy:.1f} years) ===")
        print(f"{'rule':<20}{'net $100k':>12}{'ret%':>9}{'maxDD%':>9}{'Calmar':>8}{'switch':>8}")
        print("-" * 66)
        print(f"{'buy & hold':<20}{bh['ret']*1000:>12,.0f}{bh['ret']:>9.1f}"
              f"{bh['mdd']:>9.1f}{(bh['calmar'] or 0):>8.2f}{1:>8}")
        for w in windows:
            for lo, tag in ((True, "long-only"), (False, "L/S")):
                eq, sw = run(px, w, half, lo)
                s = stats(eq, ppy, len(px))
                beat = (s["calmar"] or -9) > (bh["calmar"] or -9)
                print(f"{'SMA'+str(w)+' '+tag:<20}{s['ret']*1000:>12,.0f}{s['ret']:>9.1f}"
                      f"{s['mdd']:>9.1f}{(s['calmar'] or 0):>8.2f}{sw:>8}"
                      f"{'  <-- beats hold' if beat else ''}")

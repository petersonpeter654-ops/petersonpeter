#!/usr/bin/env python3
"""Does a trivial trend filter beat buy-and-hold on risk-adjusted return?

The decisive first question for a signal rebuild. Eight hand-built strategies
already lose to holding the asset, so the thing to establish is not another
pattern but whether ANY filter improves on the benchmark. The simplest one that
could work: hold while price is above a moving average, stand aside below it.

If a two-line rule beats buy-and-hold on Calmar, that is the foundation to build
on. If it does not, no amount of pattern complexity will rescue it, and weeks
are saved.

No lookahead: the signal is read from bar i's close and earns bar i+1's return.
Switching costs the measured live half-spread on each side.
"""
import sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "matrix-20260822/bars-snapshot.db"
# Full bid-ask width measured live 2026-08-22; half is paid per side.
SPREAD_BP = {"BTC_USD": 1.29, "ETH_USD": 4.09, "AAPL": 2.0, "EUR_USD": 0.69}


def load(sym, limit=32000):
    db = sqlite3.connect(DB)
    rows = db.execute(
        "select cast(close as real) c, timestamp from (select close,timestamp from bars "
        "where symbol=? and timeframe='H1' order by timestamp desc limit ?) order by timestamp",
        (sym, limit)).fetchall()
    db.close()
    return [r[0] for r in rows]


def stats(equity, hours):
    if len(equity) < 2 or equity[0] <= 0:
        return None
    ret = equity[-1] / equity[0] - 1
    peak, mdd = equity[0], 0.0
    for v in equity:
        peak = max(peak, v)
        mdd = max(mdd, (peak - v) / peak)
    years = hours / (24 * 365)
    cagr = (equity[-1] / equity[0]) ** (1 / years) - 1 if years > 0 and equity[-1] > 0 else None
    calmar = (cagr / mdd) if (cagr is not None and mdd > 0) else None
    return {"ret": ret * 100, "mdd": mdd * 100,
            "cagr": (cagr or 0) * 100, "calmar": calmar}


def run(closes, window, half_bp):
    """Long while close > SMA(window), flat otherwise."""
    eq, pos, switches, in_mkt = [1.0], 0, 0, 0
    run_sum = 0.0
    for i in range(len(closes) - 1):
        if i >= window:
            run_sum += closes[i] - closes[i - window]
        else:
            run_sum += closes[i]
        if i < window - 1:
            eq.append(eq[-1]); continue
        sma = run_sum / window
        want = 1 if closes[i] > sma else 0
        v = eq[-1]
        if want != pos:
            v *= (1 - half_bp / 10000.0)   # pay half-spread on the switch
            switches += 1
            pos = want
        if pos:
            v *= closes[i + 1] / closes[i]
            in_mkt += 1
        eq.append(v)
    s = stats(eq, len(closes))
    if s: s.update(switches=switches, exposure=in_mkt / max(1, len(closes)) * 100)
    return s


for sym in ("BTC_USD", "ETH_USD", "AAPL", "EUR_USD"):
    closes = load(sym)
    if len(closes) < 3000:
        continue
    half = SPREAD_BP[sym] / 2
    bh = stats([c / closes[0] for c in closes], len(closes))
    print(f"\n=== {sym}  ({len(closes)} H1 bars) ===")
    print(f"{'rule':<18}{'ret%':>10}{'maxDD%':>9}{'CAGR%':>8}{'Calmar':>8}{'switch':>8}{'inMkt%':>8}")
    print(f"{'buy & hold':<18}{bh['ret']:>10.1f}{bh['mdd']:>9.1f}{bh['cagr']:>8.1f}"
          f"{bh['calmar']:>8.2f}{1:>8}{100.0:>8.1f}")
    for w in (24, 48, 100, 200, 400, 800, 1600):
        r = run(closes, w, half)
        if not r: continue
        flag = "  <-- beats B&H" if r["calmar"] and bh["calmar"] and r["calmar"] > bh["calmar"] else ""
        print(f"{'SMA ' + str(w):<18}{r['ret']:>10.1f}{r['mdd']:>9.1f}{r['cagr']:>8.1f}"
              f"{(r['calmar'] or 0):>8.2f}{r['switches']:>8}{r['exposure']:>8.1f}{flag}")

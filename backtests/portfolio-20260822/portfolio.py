#!/usr/bin/env python3
"""A regime-filtered portfolio of every crypto this account quotes.

The single-asset regime filter beat buy-and-hold on risk-adjusted return but
carried 25-42% drawdowns, because one asset going down is the whole book going
down. This asks whether spreading the same rule over twelve assets fixes that —
the one mechanism in finance that reduces risk without giving up return.

Each coin gets an equal slot of equity. A slot is invested only while that coin
closes above its own moving average, and sits in cash otherwise, so the book
de-grosses on its own in a bear market rather than being talked out of it.

Five of the twelve stop quoting in 2024. They are kept, and their slots go to
cash when they stop. Dropping them would be survivorship bias: it would measure
a portfolio chosen with the knowledge of which coins survived.

No lookahead: the signal comes from bar i's close and earns bar i+1's return.
Switching pays a half-spread, wider than majors because altcoins are wider.
"""
import sqlite3
from collections import defaultdict

HALF_BP = 5.0          # half-spread per switch, bp. BTC measured 0.65; alts are worse.
DB = "crypto.db"


def load():
    db = sqlite3.connect(DB)
    px = defaultdict(dict)
    for sym, ts, close in db.execute("select symbol, ts, close from bars"):
        px[sym][ts] = close
    db.close()
    return px


def stats(curve, hours):
    if len(curve) < 2 or curve[0] <= 0:
        return None
    peak, mdd = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        mdd = max(mdd, (peak - v) / peak)
    yrs = hours / (24 * 365)
    cagr = (curve[-1] / curve[0]) ** (1 / yrs) - 1 if curve[-1] > 0 else -1
    return {"ret": (curve[-1] / curve[0] - 1) * 100, "mdd": mdd * 100,
            "cagr": cagr * 100, "calmar": (cagr / mdd) if mdd > 0 else None}


def run(px, timeline, window, filtered=True):
    """Equal slots; each invested only while its coin is above its own SMA."""
    syms = sorted(px)
    n = len(syms)
    slot = [1.0 / n] * n
    hist = {s: [] for s in syms}
    pos = {s: 0 for s in syms}
    equity, switches, exposure_sum = [1.0], 0, 0.0

    for i, t in enumerate(timeline[:-1]):
        nxt = timeline[i + 1]
        total, invested = 0.0, 0.0
        for k, s in enumerate(syms):
            p, p2 = px[s].get(t), px[s].get(nxt)
            if p is not None:
                h = hist[s]
                h.append(p)
                if len(h) > window:
                    h.pop(0)
            want = 0
            if p is not None and p2 is not None and len(hist[s]) >= window:
                want = 1 if (not filtered or p > sum(hist[s]) / len(hist[s])) else 0
            if want != pos[s]:
                slot[k] *= (1 - HALF_BP / 10000.0)
                switches += 1
                pos[s] = want
            if pos[s] and p and p2:
                slot[k] *= p2 / p
                invested += slot[k]
            total += slot[k]
        equity.append(total)
        exposure_sum += invested / total if total > 0 else 0
    st = stats(equity, len(timeline))
    if st:
        st.update(switches=switches, exposure=exposure_sum / max(1, len(timeline)) * 100)
    return st


px = load()
timeline = sorted({t for s in px for t in px[s]})
print(f"universe: {len(px)} coins, {len(timeline)} hourly steps "
      f"({len(timeline)/24/365:.1f} years)\n")

bh = run(px, timeline, 1, filtered=False)
print(f"{'rule':<22}{'ret%':>10}{'maxDD%':>9}{'CAGR%':>8}{'Calmar':>8}{'switch':>8}{'inMkt%':>8}")
print("-" * 73)
print(f"{'equal-weight hold':<22}{bh['ret']:>10.1f}{bh['mdd']:>9.1f}{bh['cagr']:>8.1f}"
      f"{(bh['calmar'] or 0):>8.2f}{bh['switches']:>8}{bh['exposure']:>8.1f}")
for w in (200, 400, 800, 1600):
    r = run(px, timeline, w)
    flag = "  <-- beats hold" if r["calmar"] and bh["calmar"] and r["calmar"] > bh["calmar"] else ""
    print(f"{'SMA ' + str(w) + ' portfolio':<22}{r['ret']:>10.1f}{r['mdd']:>9.1f}{r['cagr']:>8.1f}"
          f"{(r['calmar'] or 0):>8.2f}{r['switches']:>8}{r['exposure']:>8.1f}{flag}")

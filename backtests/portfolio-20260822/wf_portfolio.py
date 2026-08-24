#!/usr/bin/env python3
"""Walk the portfolio forward, and judge it against holding BTC.

Two things the in-sample table cannot answer. First: the window was picked with
hindsight, so each fold here picks it using only earlier folds. Second: beating
an equal-weight crypto basket that lost 23.7% is a low bar — the alternative a
person actually has is holding Bitcoin, so that is the benchmark that matters.
"""
import sys
sys.path.insert(0, ".")
from portfolio import load, run, stats

WINDOWS = (200, 400, 800, 1600)
FOLDS = 4

px = load()
timeline = sorted({t for s in px for t in px[s]})
n = len(timeline) // FOLDS

def slice_px(tl):
    keep = set(tl)
    return {s: {t: v for t, v in d.items() if t in keep} for s, d in px.items()}

def btc_hold(tl):
    series = [px["BTC_USD"][t] for t in tl if t in px["BTC_USD"]]
    if len(series) < 2: return None
    return stats([p / series[0] for p in series], len(tl))

print(f"{'fold':<6}{'chosen':>8}{'port ret%':>11}{'port DD%':>10}{'port Cal':>10}"
      f"{'BTC ret%':>10}{'BTC DD%':>9}{'BTC Cal':>9}  verdict")
print("-" * 84)
wins = tested = 0
for i in range(1, FOLDS):
    train_tl = timeline[: i * n]
    test_tl = timeline[i * n : (i + 1) * n]
    if len(test_tl) < 3000: continue
    tr = slice_px(train_tl)
    best, best_c = None, None
    for w in WINDOWS:
        if len(train_tl) < w * 3: continue
        r = run(tr, train_tl, w)
        if r and r["calmar"] is not None and (best_c is None or r["calmar"] > best_c):
            best, best_c = w, r["calmar"]
    if best is None: continue
    oos = run(slice_px(test_tl), test_tl, best)
    btc = btc_hold(test_tl)
    if not oos or not btc or oos["calmar"] is None or btc["calmar"] is None: continue
    tested += 1
    won = oos["calmar"] > btc["calmar"]
    wins += won
    print(f"{i:<6}{best:>8}{oos['ret']:>11.1f}{oos['mdd']:>10.1f}{(oos['calmar'] or 0):>10.2f}"
          f"{btc['ret']:>10.1f}{btc['mdd']:>9.1f}{(btc['calmar'] or 0):>9.2f}  {'BEAT' if won else 'lost'}")
if tested:
    print(f"\n  -> portfolio beat BTC buy-and-hold out-of-sample in {wins}/{tested} folds")

full = btc_hold(timeline)
print(f"\nfull period, BTC buy-and-hold: ret {full['ret']:.1f}%  maxDD {full['mdd']:.1f}%  "
      f"Calmar {(full['calmar'] or 0):.2f}")

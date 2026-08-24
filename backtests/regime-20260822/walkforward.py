#!/usr/bin/env python3
"""Walk the SMA filter forward. Choose the window on the past, judge on the future.

The in-sample sweep found rules that beat buy-and-hold, but it chose them with
hindsight over the whole series — the exact procedure that built V6's whitelist
and that Aronson calls data-mining bias. This picks the window using only bars
that precede the test fold, so every number below is out-of-sample.

A rule that only works when you already know which window won is not a rule.
"""
import sys
sys.path.insert(0, ".")
from regime_test import SPREAD_BP, load, run, stats

FOLDS = 5
WINDOWS = (24, 48, 100, 200, 400, 800, 1600)

for sym in ("BTC_USD", "ETH_USD", "AAPL"):
    closes = load(sym)
    n = len(closes) // FOLDS
    print(f"\n=== {sym} — {FOLDS} sequential folds, window chosen on prior folds only ===")
    print(f"{'fold':<6}{'chosen':>8}{'OOS Calmar':>12}{'B&H Calmar':>12}{'OOS ret%':>10}{'B&H ret%':>10}  verdict")
    wins = 0; tested = 0
    for i in range(1, FOLDS):
        train = closes[: i * n]
        test = closes[i * n : (i + 1) * n]
        if len(test) < 2000:
            continue
        half = SPREAD_BP[sym] / 2
        # choose on the past
        best, best_c = None, None
        for w in WINDOWS:
            if len(train) < w * 3:
                continue
            r = run(train, w, half)
            if r and r["calmar"] is not None and (best_c is None or r["calmar"] > best_c):
                best, best_c = w, r["calmar"]
        if best is None:
            continue
        # judge on the future
        oos = run(test, best, half)
        bh = stats([c / test[0] for c in test], len(test))
        if not oos or oos["calmar"] is None or not bh or bh["calmar"] is None:
            continue
        tested += 1
        won = oos["calmar"] > bh["calmar"]
        wins += won
        print(f"{i:<6}{best:>8}{oos['calmar']:>12.2f}{bh['calmar']:>12.2f}"
              f"{oos['ret']:>10.1f}{bh['ret']:>10.1f}  {'BEAT' if won else 'lost'}")
    if tested:
        print(f"  -> beat buy-and-hold out-of-sample in {wins}/{tested} folds")

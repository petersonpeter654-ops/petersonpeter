#!/usr/bin/env python3
"""Turn the matrix cell files into one table and one JSON blob.

Each cell is the human-readable `apex backtest` report. The numbers we rank on
live in five lines of it; everything else is context we keep but do not sort by.
A cell that produced no trades is not an error and is kept with trades=0, since
"this strategy never fires on this symbol" is a result.
"""
import json
import re
import sys
from pathlib import Path

CELLS = Path(__file__).parent / "cells"

PATTERNS = {
    "trades":     re.compile(r"^\s*(\d+) trades over (\d+) days", re.M),
    "ret":        re.compile(r"^return (-?[\d.]+)%, max drawdown ([\d.]+)%", re.M),
    "net":        re.compile(r"^net (-?[\d.]+) (\w+), costs (-?[\d.]+)", re.M),
    "winrate":    re.compile(r"^win rate ([\d.]+)%", re.M),
    "expectancy": re.compile(r"^expectancy (-?[\d.]+)R per trade", re.M),
    "cycles":     re.compile(r"cycles run\s+(\d+)"),
    "signals":    re.compile(r"signals generated\s+(\d+)"),
    "exit":       re.compile(r"^EXIT_CODE=(\d+)", re.M),
}
REFUSAL = re.compile(r"^\s{4}(\w+)\s+(\d+)\s*$", re.M)


def parse(path: Path) -> dict:
    text = path.read_text(errors="replace")
    strategy, symbol, gate = path.stem.split("__")
    row = {
        "strategy": strategy,
        "symbol": symbol,
        "gate": int(gate.replace("gate", "")),
        "trades": 0, "days": None, "return_pct": None, "max_dd_pct": None,
        "net": None, "currency": None, "costs": None, "win_rate": None,
        "expectancy_r": None, "cycles": None, "signals": None,
        "exit_code": None, "refusals": {}, "status": "ok",
    }
    if m := PATTERNS["exit"].search(text):
        row["exit_code"] = int(m.group(1))
    if m := PATTERNS["trades"].search(text):
        row["trades"], row["days"] = int(m.group(1)), int(m.group(2))
    if m := PATTERNS["ret"].search(text):
        row["return_pct"], row["max_dd_pct"] = float(m.group(1)), float(m.group(2))
    if m := PATTERNS["net"].search(text):
        row["net"], row["currency"], row["costs"] = float(m.group(1)), m.group(2), float(m.group(3))
    if m := PATTERNS["winrate"].search(text):
        row["win_rate"] = float(m.group(1))
    if m := PATTERNS["expectancy"].search(text):
        row["expectancy_r"] = float(m.group(1))
    if m := PATTERNS["cycles"].search(text):
        row["cycles"] = int(m.group(1))
    if m := PATTERNS["signals"].search(text):
        row["signals"] = int(m.group(1))
    row["refusals"] = {k: int(v) for k, v in REFUSAL.findall(text)}
    # How much of the signal book actually reached the broker. With
    # max_positions_per_symbol=1 a strategy that fires often while holding long
    # trades is sampled, not expressed, so expectancy alone compares strategies
    # on uneven terms. This is the number that says how uneven.
    if row["signals"]:
        row["expression_rate"] = row["trades"] / row["signals"]
    else:
        row["expression_rate"] = None
    row["top_refusal"] = max(row["refusals"], key=row["refusals"].get) if row["refusals"] else None

    if row["exit_code"] == 124:
        row["status"] = "timeout"
    elif row["exit_code"] not in (0, None):
        row["status"] = "error"
    elif row["trades"] == 0:
        row["status"] = "no_trades"
    return row


def main() -> int:
    files = sorted(CELLS.glob("*.txt"))
    if not files:
        print("no completed cells yet", file=sys.stderr)
        return 1
    rows = [parse(f) for f in files]
    out = CELLS.parent / "results.json"
    out.write_text(json.dumps(rows, indent=2))

    traded = [r for r in rows if r["status"] == "ok"]
    traded.sort(key=lambda r: r["expectancy_r"], reverse=True)

    print(f"\n{len(rows)}/128 cells parsed  "
          f"({len(traded)} traded, "
          f"{sum(r['status'] == 'no_trades' for r in rows)} no-trades, "
          f"{sum(r['status'] == 'timeout' for r in rows)} timeout, "
          f"{sum(r['status'] == 'error' for r in rows)} error)\n")

    hdr = (f"{'strategy':<10} {'symbol':<8} {'gate':>4} {'trades':>7} {'exp R':>7} "
           f"{'win%':>6} {'ret%':>8} {'maxDD%':>7} {'totR':>7} {'sig':>6} {'expr%':>6} {'top refusal':<20}")
    print(hdr); print("-" * len(hdr))
    for r in traded:
        expr = f"{r['expression_rate']*100:>6.1f}" if r["expression_rate"] is not None else f"{'-':>6}"
        print(f"{r['strategy']:<10} {r['symbol']:<8} {r['gate']:>4} {r['trades']:>7} "
              f"{r['expectancy_r']:>7.3f} {r['win_rate']:>6.1f} {r['return_pct']:>8.2f} "
              f"{r['max_dd_pct']:>7.2f} {r['expectancy_r']*r['trades']:>7.1f} "
              f"{r['signals'] or 0:>6} {expr} {r['top_refusal'] or '-':<20}")

    if traded:
        print(f"\nprofitable cells (expectancy > 0): "
              f"{sum(r['expectancy_r'] > 0 for r in traded)}/{len(traded)}")
        tot = sum(r["expectancy_r"] * r["trades"] for r in traded)
        print(f"total R across all traded cells: {tot:+.1f}")
    # The score gate's own question: does refusing low-score setups help?
    # Pair each (strategy, symbol) at gate 0 against itself at gate 55, so the
    # comparison is within-cell and not across a changing mix of instruments.
    by_key = {(r["strategy"], r["symbol"], r["gate"]): r for r in rows}
    pairs = []
    for (strat, sym, gate), r in by_key.items():
        if gate != 0:
            continue
        other = by_key.get((strat, sym, 55))
        if other and r["status"] == "ok" and other["status"] == "ok":
            pairs.append((strat, sym, r, other))
    if pairs:
        print("\n" + "=" * 60)
        print(f"score gate 0 -> 55, paired within (strategy, symbol): {len(pairs)} pairs")
        better = sum(1 for _, _, a, b in pairs if b["expectancy_r"] > a["expectancy_r"])
        d_tot = sum(b["expectancy_r"] * b["trades"] - a["expectancy_r"] * a["trades"]
                    for _, _, a, b in pairs)
        d_exp = sum(b["expectancy_r"] - a["expectancy_r"] for _, _, a, b in pairs) / len(pairs)
        print(f"  gate 55 improved expectancy in {better}/{len(pairs)} pairs")
        print(f"  mean expectancy change: {d_exp:+.4f}R per trade")
        print(f"  total R change across the book: {d_tot:+.1f}R")

    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Read the spread sweep as a cost-tolerance table.

One row per (strategy, symbol), one column per half-spread. The number that
matters is not any single cell but where the row crosses zero: that is the cost
the setup can absorb before its edge disappears. A row that is already negative
at 2.0bp never had one.
"""
import json, re, sys
from pathlib import Path

CELLS = Path(__file__).parent / "cells"
P_TRADES = re.compile(r"^\s*(\d+) trades over", re.M)
P_EXP    = re.compile(r"^expectancy (-?[\d.]+)R per trade", re.M)
P_RET    = re.compile(r"^return (-?[\d.]+)%", re.M)
P_EXIT   = re.compile(r"^EXIT_CODE=(\d+)", re.M)

rows = {}
spreads = set()
for f in sorted(CELLS.glob("*.txt")):
    strat, sym, sp = f.stem.split("__")
    sp = float(sp.replace("sp", ""))
    spreads.add(sp)
    t = f.read_text(errors="replace")
    exit_code = int(m.group(1)) if (m := P_EXIT.search(t)) else None
    trades = int(m.group(1)) if (m := P_TRADES.search(t)) else 0
    exp = float(m.group(1)) if (m := P_EXP.search(t)) else None
    ret = float(m.group(1)) if (m := P_RET.search(t)) else None
    rows.setdefault((strat, sym), {})[sp] = {
        "trades": trades, "expectancy_r": exp, "return_pct": ret,
        "total_r": (exp * trades) if exp is not None else None,
        "exit_code": exit_code,
    }

spreads = sorted(spreads)
if not rows:
    print("no cells yet", file=sys.stderr); sys.exit(1)

def render(metric, label, fmt):
    print(f"\n=== {label} (columns = half-spread in bp) ===")
    print(f"{'strategy':<10}{'symbol':<9}" + "".join(f"{s:>10.1f}" for s in spreads))
    print("-" * (19 + 10 * len(spreads)))
    for (strat, sym), by_sp in sorted(rows.items()):
        cells = []
        for s in spreads:
            v = by_sp.get(s, {}).get(metric)
            cells.append(f"{'-':>10}" if v is None else f"{v:>10{fmt}}")
        print(f"{strat:<10}{sym:<9}" + "".join(cells))

render("expectancy_r", "EXPECTANCY R per trade", ".3f")
render("total_r", "TOTAL R", ".1f")
render("trades", "TRADES", "d")

print("\n=== COST TOLERANCE: highest spread still profitable ===")
for (strat, sym), by_sp in sorted(rows.items()):
    ok = [s for s in spreads if (by_sp.get(s, {}).get("expectancy_r") or -1) > 0]
    verdict = f"survives to {max(ok):.1f}bp" if ok else "negative at every spread tested"
    print(f"  {strat:<10}{sym:<9} {verdict}")

json.dump({f"{k[0]}|{k[1]}": v for k, v in rows.items()},
          open(Path(__file__).parent / "spread_results.json", "w"),
          indent=2, default=str)
print(f"\n{sum(len(v) for v in rows.values())}/50 cells parsed")

#!/usr/bin/env python3
"""The overnight effect across every stock CFD this account can trade.

Nine symbols produced one clean 5/5 (TSLA), which is roughly a 25% event by
chance when nine are tested. This is the test that separates the two readings:
if overnight edge survives costs across many names — and concentrates somewhere
explicable, like high-volatility ones — it is structural. If TSLA stands alone
among ninety-two, it won a lottery.

Costs are per symbol and read live: the full spread (an overnight rule is a
round trip every day) plus one night of financing, interpreted according to the
symbol's own swap mode rather than assumed.

Read-only. Run with the trader stopped.
"""
import os
import statistics
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

for line in Path("/home/peterson/newpro/.env").read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
os.environ.pop("APEX_MODE", None)

from apex.adapters.brokers.mt5_bridge import BridgeAddress, connect_bridge  # noqa: E402

SWAP_MODES = {0: "disabled", 1: "points", 2: "ccy", 3: "pct-annual-current",
              4: "pct-annual-open", 5: "reopen-current", 6: "reopen-bid"}

mt5 = connect_bridge(BridgeAddress(host="localhost", port=18814))
mt5.initialize(login=int(os.environ["APEX_EXNESS_DEMO_LOGIN"]),
               password=os.environ["APEX_EXNESS_DEMO_PASSWORD"],
               server=os.environ["APEX_EXNESS_DEMO_SERVER"])

# Every symbol the account may actually trade that is not FX, crypto, metal,
# index or energy — i.e. the single-name equities.
import re  # noqa: E402
FX = re.compile(r"^(AUD|CAD|CHF|CNH|DKK|EUR|GBP|HKD|ILS|JPY|MXN|NOK|NZD|PLN|SEK|SGD|THB|TRY|USD|ZAR){2}m?$")
SKIP = re.compile(r"^(X[A-Z]{2}|BTC|ETH|XRP|SOL|BNB|LTC|BCH|ADA|DOGE|DOT|LINK|US30|US500|USTEC|UK100|DE30|DE40|JP225|HK50|AUS200|FRA40|STOXX|USOIL|UKOIL)")
names = []
for s in mt5.symbols_get() or []:
    name = str(s.name)
    if int(s.trade_mode) != 4 or FX.match(name) or SKIP.match(name):
        continue
    names.append(name)
print(f"{len(names)} tradeable single-name equities\n")

rows = []
skipped: list[str] = []
for name in sorted(names):
    mt5.symbol_select(name, True)
    info = mt5.symbol_info(name)
    if info is None:
        skipped.append(name)
        continue
    # A symbol selected a moment ago has no history in the terminal yet, and
    # MT5 answers that with None rather than with what it has — the same way it
    # answers a request above its max-bars setting. Walk the request down, then
    # give it a beat and try once more, before believing a symbol is empty.
    rates = None
    for attempt in range(2):
        for want in (10_000, 5_000, 2_000, 1_000):
            rates = mt5.copy_rates_from_pos(name, mt5.TIMEFRAME_H1, 0, want)
            if rates is not None and len(rates) >= 500:
                break
        if rates is not None and len(rates) >= 500:
            break
        time.sleep(1.5)
    if rates is None or len(rates) < 500:
        skipped.append(name)
        continue
    # The bid is zero outside the session for a symbol nobody is quoting, and
    # the spread only needs a price SCALE to express in basis points. Falling
    # back to the last close is what lets this cover the whole book rather than
    # the handful of names that happen to be streaming.
    point = float(info.point)
    price = float(info.bid) or float(rates[-1][4])
    if price <= 0:
        skipped.append(name)
        continue
    spread_bp = int(info.spread) * point / price * 10_000
    mode = int(getattr(info, "swap_mode", 0))
    swap_long = float(getattr(info, "swap_long", 0.0))
    if mode == 1:                      # points per night
        swap_bp = abs(swap_long) * point / price * 10_000
    elif mode in (3, 4):               # percent per annum
        swap_bp = abs(swap_long) / 365 * 100
    else:
        swap_bp = abs(swap_long) / 365 * 100

    sessions: dict[str, list] = defaultdict(list)
    for row in rates:
        sessions[datetime.fromtimestamp(int(row[0]), UTC).date().isoformat()].append(row)
    days = [(d, float(bars[0][1]), float(bars[-1][4])) for d, bars in sorted(sessions.items())]
    if len(days) < 300:
        skipped.append(name)
        continue
    overnight = [days[i][1] / days[i - 1][2] - 1 for i in range(1, len(days))]
    edge_bp = statistics.mean(overnight) * 10_000
    cost_bp = spread_bp + swap_bp
    size = len(overnight) // 5
    windows = [statistics.mean(overnight[i * size:(i + 1) * size]) * 10_000 for i in range(5)]
    rows.append((name, len(days), edge_bp, spread_bp, swap_bp, cost_bp, edge_bp - cost_bp,
                 sum(1 for w in windows if w > cost_bp), SWAP_MODES.get(mode, str(mode))))

mt5.shutdown()

rows.sort(key=lambda r: -r[6])
print(f"{'symbol':<9}{'days':>6}{'edge bp':>9}{'spread':>8}{'swap':>7}{'cost':>7}{'net':>8}{'windows':>9}  swap mode")
for r in rows[:20]:
    print(f"{r[0]:<9}{r[1]:>6}{r[2]:>9.2f}{r[3]:>8.2f}{r[4]:>7.2f}{r[5]:>7.2f}{r[6]:>8.2f}{r[7]:>7}/5  {r[8]}")

survivors = [r for r in rows if r[6] > 0]
robust = [r for r in rows if r[7] >= 4]
print(f"\n{len(rows)} symbols measured, {len(skipped)} skipped for want of history")
print(f"  edge positive before costs : {sum(1 for r in rows if r[2] > 0)}")
print(f"  survives costs             : {len(survivors)}")
print(f"  beats cost in 4+ of 5 windows: {len(robust)}  -> {[r[0] for r in robust]}")
print(f"  expected at 5/5 by chance   : {len(rows) * 0.5**5:.1f}")
print(f"  actually at 5/5             : {sum(1 for r in rows if r[7] == 5)}")
print(f"\nmean edge {statistics.mean([r[2] for r in rows]):.2f} bp/day, "
      f"mean cost {statistics.mean([r[5] for r in rows]):.2f} bp/day, "
      f"mean net {statistics.mean([r[6] for r in rows]):.2f} bp/day")

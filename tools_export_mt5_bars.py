"""Export candles from the MT5 terminal into a research database.

`apex fetch` pulls from OANDA, which needs a key we do not have and — more to
the point — is not the venue these strategies would trade. Exness publishes its
own history: 6-7 years of H1 on US stock CFDs, 8 on gold. Research on the
candles we will actually trade against is the honest arrangement; research on
another venue's feed silently tests a different instrument.

Read-only against the terminal. Run with the trader STOPPED: a second MT5
client takes the session from a live one.

    python tools_export_mt5_bars.py NVDA TSLA META --db backtests/stocks.db
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for line in (ROOT / ".env").read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
os.environ.pop("APEX_MODE", None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbols", nargs="+", help="canonical symbols, e.g. NVDA XAU_USD")
    parser.add_argument("--db", default="backtests/stocks.db")
    parser.add_argument("--timeframe", default="H1")
    parser.add_argument("--suffix", default="m", help="venue suffix; Exness uses 'm'")
    args = parser.parse_args()

    os.environ["APEX_DATABASE_URL"] = f"sqlite:///{(ROOT / args.db).resolve()}"

    from apex.domain.bar import Bar
    from apex.domain.types import Timeframe
    from apex.storage.database import Database, configure

    configure()
    from apex.adapters.brokers.mt5_bridge import BridgeAddress, connect_bridge
    from apex.storage.repositories import BarRepository

    timeframe = Timeframe.parse(args.timeframe)
    mt5 = connect_bridge(BridgeAddress(host="localhost", port=18814))
    if not mt5.initialize(
        login=int(os.environ["APEX_EXNESS_DEMO_LOGIN"]),
        password=os.environ["APEX_EXNESS_DEMO_PASSWORD"],
        server=os.environ["APEX_EXNESS_DEMO_SERVER"],
    ):
        print(f"initialise failed: {mt5.last_error()}")
        return 1

    granularity = {
        "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15, "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1,
    }[args.timeframe]

    database = Database(os.environ["APEX_DATABASE_URL"])
    written = 0
    try:
        for canonical in args.symbols:
            venue = canonical.replace("_", "") + args.suffix
            mt5.symbol_select(venue, True)
            rates = None
            # MT5 refuses a request above the terminal's max-bars setting by
            # returning nothing at all rather than what it has, so ask for less
            # until it answers. Asking once and believing the empty result is
            # how a symbol with seven years of history reads as having none.
            # Two passes with a pause between them. A symbol selected a moment
            # ago has no history in the terminal yet and MT5 answers that with
            # None — the same answer it gives for a request above its max-bars
            # setting. One pass exported 1 of 19 pairs and looked like 18 empty
            # symbols.
            for attempt in range(2):
                for want in (100_000, 50_000, 20_000, 10_000, 5_000, 2_000):
                    rates = mt5.copy_rates_from_pos(venue, granularity, 0, want)
                    if rates is not None and len(rates) > 0:
                        break
                if rates is not None and len(rates) > 0:
                    break
                time.sleep(2)
            if rates is None or len(rates) == 0:
                print(f"{canonical:<10} no history from {venue} ({mt5.last_error()})")
                continue

            bars = [
                Bar(
                    timestamp=datetime.fromtimestamp(int(row[0]), UTC),
                    timeframe=timeframe,
                    open=Decimal(str(row[1])),
                    high=Decimal(str(row[2])),
                    low=Decimal(str(row[3])),
                    close=Decimal(str(row[4])),
                    # Tick volume: MT5 reports real volume only where the venue
                    # publishes it, which a CFD book does not.
                    volume=Decimal(str(row[5])),
                )
                for row in rates
            ]
            count = database.run_sync(
                lambda s=canonical, b=bars: BarRepository().upsert(s, b, source="mt5")
            ) if hasattr(database, "run_sync") else None
            if count is None:
                import asyncio

                count = asyncio.run(
                    database.run(
                        lambda s=canonical, b=bars: BarRepository().upsert(s, b, source="mt5")
                    )
                )
            written += count or 0
            print(
                f"{canonical:<10} {len(bars):>6} bars  "
                f"{bars[0].timestamp:%Y-%m-%d} -> {bars[-1].timestamp:%Y-%m-%d}  "
                f"({count} written)"
            )
    finally:
        mt5.shutdown()
    print(f"\n{written} bars written to {args.db}")
    return 0


raise SystemExit(main())

#!/usr/bin/env bash
# Which strategy works with which symbol — on Exness's own candles.
#
# Ten symbols (nine US stock CFDs and gold) against every strategy the codebase
# has, on FIVE non-overlapping windows each. Five windows because the bar has to
# survive the width of the search: with 140 strategy/symbol pairs under test, a
# worthless rule clears 3-of-3 about 12% of the time and would hand back
# seventeen false winners. It clears 5-of-5 about 3% of the time, so chance
# alone should still produce roughly FOUR clean sweeps here. Four is the number
# to beat, not zero.
#
# Data is Exness H1 via tools_export_mt5_bars.py, because Exness is where this
# would trade. The prior on all of it is poor: the same strategies over
# AAPL/MSFT/AMZN on OANDA candles went 0-for-42 pairs, never beating buy and
# hold in a single window, -$489,766 net.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/stocks-sweep/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/stocks.db"
cell(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 1800 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
for st in regime trend regime+trend breakout reversion patterns patterns2 smc smc2 \
          crt crt2 purepa purepa2 liquidity; do
  for sym in NVDA TSLA META GOOGL JPM XOM AAPL MSFT AMZN XAU_USD; do
    for skip in 0 1800 3600 5400 7200; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 9 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/stocks-sweep/done"

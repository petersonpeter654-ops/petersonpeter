#!/usr/bin/env bash
# Every strategy, every instrument, four sequential windows.
#
# The point is not the search — it is that each window is scored separately, so
# a cell that only works in one era is visible as such instead of being averaged
# into an edge that was never there.
set -uo pipefail
ROOT=/home/peterson/newpro
OUT="$ROOT/backtests/wf-20260822/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/matrix-20260822/bars-snapshot.db"
cell() {
  local st="$1" sym="$2" skip="$3"
  local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0
  cd "$ROOT" || return 1
  timeout 1200 .venv/bin/apex --config config/backtest-quiet.yaml backtest \
    --source db --symbol "$sym" --strategy "$st" --bars 7000 --skip-recent "$skip" \
    --warmup 900 --balance 100000 --min-score 0 > "$f.partial" 2>&1
  printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"
}
export -f cell; export ROOT OUT
for st in trend breakout reversion smc purepa purepa2 crt patterns rsi2 regime; do
  for sym in EUR_USD GBP_USD USD_JPY BTC_USD ETH_USD AAPL AMZN MSFT; do
    for skip in 0 7000 14000 21000; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 9 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/wf-20260822/done"

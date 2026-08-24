#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/peterson/newpro
OUT="$ROOT/backtests/final-20260822/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/matrix-20260822/bars-snapshot.db"
cell() {
  local sym="$1" mode="$2"
  local f="$OUT/regime__${sym}__${mode}.txt"
  [ -s "$f" ] && return 0
  cd "$ROOT" || return 1
  local extra=()
  [ "$mode" = "exp" ] && extra=(--target-exposure 0.5)
  timeout 1800 .venv/bin/apex --config config/backtest-quiet.yaml backtest \
    --source db --symbol "$sym" --strategy regime --bars 32000 --balance 100000 \
    --min-score 0 --warmup 900 "${extra[@]}" > "$f.partial" 2>&1
  printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"
}
export -f cell; export ROOT OUT
for y in EUR_USD GBP_USD USD_JPY BTC_USD ETH_USD AAPL AMZN MSFT; do
  for m in stop exp; do echo "$y $m"; done; done | xargs -P 8 -n 2 bash -c 'cell "$0" "$1"'
touch "$ROOT/backtests/final-20260822/done"

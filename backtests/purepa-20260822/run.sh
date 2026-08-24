#!/usr/bin/env bash
# Old pure price action against the rebuild, same bars, same settings.
set -uo pipefail
ROOT=/home/peterson/newpro
OUT="$ROOT/backtests/purepa-20260822/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/matrix-20260822/bars-snapshot.db"
cell() {
  local strat="$1" sym="$2"
  local f="$OUT/${strat}__${sym}.txt"
  [ -s "$f" ] && return 0
  cd "$ROOT" || return 1
  timeout 1800 .venv/bin/apex --config config/backtest-quiet.yaml backtest \
    --source db --symbol "$sym" --strategy "$strat" --bars 32000 --balance 100000 \
    > "$f.partial" 2>&1
  printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"
}
export -f cell; export ROOT OUT
for s in purepa purepa2; do for y in EUR_USD GBP_USD USD_JPY BTC_USD ETH_USD AAPL AMZN MSFT; do
  echo "$s $y"; done; done | xargs -P 8 -n 2 bash -c 'cell "$0" "$1"'
touch "$ROOT/backtests/purepa-20260822/done"

#!/usr/bin/env bash
# 128-cell backtest matrix: 8 strategies x 8 symbols x 2 score gates.
#
# Resumable: each cell writes one file, and a cell whose file already exists is
# skipped. A reboot mid-run costs only the cells that were in flight.
#
# Spread is left at the optimistic default on purpose. This pass is a screen,
# not a verdict: a strategy that loses money at 2.0bp cannot be rescued by a
# wider spread, so the cheap run is enough to kill it. Survivors get re-run at
# asset-appropriate realistic spreads afterwards.
set -uo pipefail

ROOT=/home/peterson/newpro
OUT="$ROOT/backtests/matrix-20260822/cells"
# A private snapshot, not the live file. Backtests only read historical bars,
# but sharing the database with the running trader made it lose cycles to
# "database is locked" — and five in a row halts live trading.
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/matrix-20260822/bars-snapshot.db"

STRATEGIES=(trend breakout reversion smc purepa crt patterns rsi2)
SYMBOLS=(EUR_USD GBP_USD USD_JPY BTC_USD ETH_USD AAPL AMZN MSFT)
GATES=(0 55)

run_cell() {
  local strat="$1" sym="$2" gate="$3"
  local f="$OUT/${strat}__${sym}__gate${gate}.txt"
  [ -s "$f" ] && return 0
  local tmp="$f.partial"
  cd "$ROOT" || return 1
  timeout 1800 .venv/bin/apex --config config/backtest-quiet.yaml backtest \
      --source db --symbol "$sym" --strategy "$strat" \
      --bars 32000 --balance 100000 --min-score "$gate" \
      > "$tmp" 2>&1
  local rc=$?
  printf '\nEXIT_CODE=%s\nCELL strategy=%s symbol=%s gate=%s\n' "$rc" "$strat" "$sym" "$gate" >> "$tmp"
  mv "$tmp" "$f"
}
export -f run_cell
export ROOT OUT

for s in "${STRATEGIES[@]}"; do
  for y in "${SYMBOLS[@]}"; do
    for g in "${GATES[@]}"; do
      echo "$s $y $g"
    done
  done
done | xargs -P 10 -n 3 bash -c 'run_cell "$0" "$1" "$2"'

touch "$ROOT/backtests/matrix-20260822/matrix.done"

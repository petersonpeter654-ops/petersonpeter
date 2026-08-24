#!/usr/bin/env bash
# Spread sensitivity across every instrument both live engines trade.
#
# The 128-cell matrix charged an optimistic 2.0bp half-spread. Real EURUSDm on
# this account is ~6.9bp, and crypto is wider still. This asks the only question
# that matters for going live: at what cost does each cell stop working?
#
# Run at the live score gate (--min-score omitted) so the answer describes the
# policy actually configured, not a research setting.
set -uo pipefail
ROOT=/home/peterson/newpro
OUT="$ROOT/backtests/spread-20260822/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/matrix-20260822/bars-snapshot.db"

STRATEGIES=(trend breakout)
SYMBOLS=(EUR_USD GBP_USD USD_JPY BTC_USD ETH_USD)
SPREADS=(2.0 5.0 6.9 10.0 15.0)

run_cell() {
  local strat="$1" sym="$2" sp="$3"
  local f="$OUT/${strat}__${sym}__sp${sp}.txt"
  [ -s "$f" ] && return 0
  cd "$ROOT" || return 1
  timeout 1800 .venv/bin/apex --config config/backtest-quiet.yaml backtest \
      --source db --symbol "$sym" --strategy "$strat" \
      --bars 32000 --balance 100000 --spread-bps "$sp" \
      > "$f.partial" 2>&1
  printf '\nEXIT_CODE=%s\nCELL strategy=%s symbol=%s spread=%s\n' "$?" "$strat" "$sym" "$sp" >> "$f.partial"
  mv "$f.partial" "$f"
}
export -f run_cell; export ROOT OUT

for s in "${STRATEGIES[@]}"; do for y in "${SYMBOLS[@]}"; do for p in "${SPREADS[@]}"; do
  echo "$s $y $p"
done; done; done | xargs -P 10 -n 3 bash -c 'run_cell "$0" "$1" "$2"'

touch "$ROOT/backtests/spread-20260822/spread.done"

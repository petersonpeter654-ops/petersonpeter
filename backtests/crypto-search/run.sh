#!/usr/bin/env bash
# Which strategy suits which coin: every candidate against every tradeable coin,
# scored on three held-out windows rather than one full-period number.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/crypto-search/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/crypto.db"
cell(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 1800 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 9000 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
for st in regime trend regime+trend breakout reversion patterns; do
  for sym in BTC_USD ETH_USD XRP_USD LTC_USD BCH_USD SOL_USD BNB_USD; do
    for skip in 0 9000 18000; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 9 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/crypto-search/done"

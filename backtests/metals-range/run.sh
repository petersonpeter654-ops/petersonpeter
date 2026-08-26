#!/usr/bin/env bash
# The three range-shaped rules on gold and silver.
#
# Metals were tested here before with trend rules only — regime, trend, tsmom,
# donchian — and all four lost to holding, because gold's own Calmar is 2.67 and
# there is little downside for a protection rule to protect against. That says
# nothing about counter-trend, which has never been tried on them.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/metals-range/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/metals.db"
cell(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 6000 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --min-reward 0.5 --spread-bps 2.0 \
    --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
for st in bollinger macd adx_trend regime trend; do
  for sym in XAU_USD XAG_USD; do
    for skip in 0 6000 12000 18000 24000; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 8 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/metals-range/done"

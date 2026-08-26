#!/usr/bin/env bash
# Every strategy against every metal the account can trade.
#
# Gold and silver were the only metals ever tested here, and both failed — but
# they are precious metals, which drift. Platinum, palladium, copper, aluminium,
# nickel, lead and zinc are INDUSTRIAL: cyclical, and closer in character to a
# ranging market than to gold's steady climb.
#
# That makes this a prediction rather than a sweep. Today's cross-market finding
# is that rule shape follows market character — counter-trend led on FX where
# prices range, trend led on gold where they drift. If it holds, bollinger and
# adx_trend should rank higher on the industrials than they did on gold, and if
# they do not, the finding was a coincidence.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/metals-all/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/metals.db"
cell(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 4000 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --min-reward 0.5 --spread-bps 3.0 \
    --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
for st in bollinger macd adx_trend regime trend breakout reversion; do
  for sym in XPT_USD XPD_USD XCU_USD XAL_USD XNI_USD XPB_USD XZN_USD XAU_USD XAG_USD; do
    for skip in 0 4000 8000; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 8 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/metals-all/done"

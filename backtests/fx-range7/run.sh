#!/usr/bin/env bash
# Rules shaped for a market that ranges, on the seven pairs that can be priced.
#
# The book's 17 strategies came to -0.089R over 48,779 FX trades. They are almost
# all trend rules and all long-only, which is a crypto shape: an asset that
# drifts violently upward rewards holding. Currencies do not drift, so this tests
# the opposite premise — two counter-trend rules and a trend rule that only fires
# while ADX says a trend exists — and all three take both sides.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/fx-range7/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/fx.db"
cell(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 6000 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --min-reward 0.5 --spread-bps 7.0 \
    --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
for st in bollinger macd adx_trend; do
  for sym in EUR_USD GBP_USD USD_JPY USD_CHF AUD_USD USD_CAD NZD_USD; do
    for skip in 0 6000 12000 18000 24000; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 8 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/fx-range7/done"

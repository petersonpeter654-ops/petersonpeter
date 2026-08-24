#!/usr/bin/env bash
# The powered version: native daily bars, and sized to hold the asset.
#
# Two things were wrong with the first attempt. It replayed H1 and resampled, so
# a 12-month lookback spent a year of hourly bars on warmup and left 173 days to
# trade — tsmom took five trades. And it sized by risk (0.25% at a 4xATR stop),
# holding perhaps a tenth of the account, while the benchmark held all of it.
# Against an asset that doubled, that comparison cannot be won by construction.
#
# --source-timeframe D1 gives 2,534 daily bars, eight years, four windows of 340
# trading days each after a 260-day warmup. --target-exposure 1.0 makes the
# strategy hold the asset when it is long, which is the only way "beat buy and
# hold" is a question about the RULE rather than about position size.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/metals3/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/metals.db"
cell(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --source-timeframe D1 --symbol "$sym" --strategy "$st" --bars 600 \
    --skip-recent "$skip" --warmup 260 --balance 100000 --min-score 0 \
    --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
for st in tsmom donchian regime trend; do
  for sym in XAU_USD XAG_USD BTC_USD ETH_USD; do
    for skip in 0 600 1200 1800; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 8 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/metals3/done"

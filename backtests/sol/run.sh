#!/usr/bin/env bash
# SOL under a harder bar: eight non-overlapping windows, not five.
#
# regime on SOL cleared 4/5, which happens by chance about 16% of the time and
# is therefore suggestive rather than proven. Eight windows drops the chance of
# a clean sweep to 0.4%. trend and regime+trend run alongside as controls: a
# real edge in regime should separate from them, and if all three move together
# the result is about SOL's price history rather than about the strategy.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/sol/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/crypto.db"
cell(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 1500 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 4000 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
for st in regime trend regime+trend; do for sym in SOL_USD; do
  for skip in 0 4000 8000 12000 16000 20000 24000 28000; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 9 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/sol/done"

#!/usr/bin/env bash
# The counter-trend family, tested for the first time.
#
# rsi2 generated 110 signals in a single window and had all 110 refused for
# poor_reward_risk. That is not a strategy losing; it is a strategy never being
# asked. `min_reward_risk: 1.5` is a trend-following assumption — a mean
# reversion rule targets a small snap-back against a stop and sits structurally
# below it — so every counter-trend rule in this book has been excluded from
# every sweep it appeared in.
#
# Run at --min-reward 0.5, which is the point of the exercise, alongside the
# same rules at 1.5 as a control so the difference is attributable.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/reversion/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/stocks.db"
cell(){ local st="$1" sym="$2" skip="$3" rr="$4"; local f="$OUT/${st}__${sym}__f${skip}_rr${rr}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 1800 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --min-reward "$rr" --target-exposure 1.0 \
    --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
: > /tmp/revjobs
for st in rsi2 reversion; do for sym in AAPL MSFT AMZN NVDA TSLA META GOOGL AVGO JPM XOM; do
  for skip in 0 1800 3600 5400 7200; do for rr in 0.5 1.5; do
    echo "$st $sym $skip $rr" >> /tmp/revjobs; done; done; done; done
xargs -P 8 -n 4 bash -c 'cell "$0" "$1" "$2" "$3"' < /tmp/revjobs
touch "$ROOT/backtests/reversion/done"

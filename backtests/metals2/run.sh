#!/usr/bin/env bash
# Two rules from outside this book, on daily bars.
#
# tsmom   — 12-month time-series momentum (Moskowitz, Ooi & Pedersen, JFE 2012:
#           positive for every one of 58 futures contracts over 25 years).
# donchian— 55-day channel entry, 20-day exit. The rule managed futures was
#           built on.
#
# regime and trend run beside them as controls: those already failed on metals
# (0/3 each), so if the new rules move with them the result is about gold, not
# about the rules.
#
# Daily bars only became reachable today — resample() required a bucket to hold
# exactly 24 hourly bars, and gold breaks for an hour a day, so every D1 series
# was empty and every daily strategy silently read nothing.
#
# Windows are 9,000 H1 bars (~375 days) with 6,200 of warmup, because a
# 12-month lookback needs a year of daily bars before it can speak. That allows
# three non-overlapping windows on gold's eight years, which is a weak bar —
# 3-of-3 happens by chance 12.5% of the time. Treat a sweep as suggestive, not
# proven.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/metals2/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/metals.db"
cell(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 1200 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 9000 --skip-recent "$skip" --warmup 6200 \
    --balance 100000 --min-score 0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
for st in tsmom donchian regime trend; do
  for sym in XAU_USD XAG_USD BTC_USD ETH_USD; do
    for skip in 0 9000 18000; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 8 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/metals2/done"

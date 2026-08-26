#!/usr/bin/env bash
# Every strategy against nineteen currency pairs, on the venue's own candles.
#
# Forex has been called dead here twice — apex's 128-cell matrix and V6's 10,600
# trades at -0.13R — but both predate this week's framework fixes, and both
# tested three pairs. This tests nineteen with the whole book, at consistent
# sizing, including the two daily rules from the literature (never tested on FX)
# and the counter-trend family at a reward:risk floor that does not refuse it
# before evaluation.
#
# JUDGED DIFFERENTLY FROM STOCKS. Equities drift upward, so buy-and-hold was a
# brutal benchmark there. Currencies do not drift — EUR/USD is roughly where it
# was years ago — so "beat buy and hold" is a weak claim on FX and close to
# meaningless. What matters here is positive expectancy per trade AFTER the
# spread, which is what the aggregation reports.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/fx-full/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/fx.db"
hourly(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 6000 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --min-reward 0.5 --spread-bps 1.0 \
    --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
daily(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__d${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --source-timeframe D1 --symbol "$sym" --strategy "$st" --bars 600 \
    --skip-recent "$skip" --warmup 260 --balance 100000 --min-score 0 \
    --min-reward 0.5 --spread-bps 1.0 --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f hourly daily; export ROOT OUT
SYMS=$(tr '\n' ' ' < /tmp/fxlist.txt)
: > /tmp/fxjobs
for st in trend breakout reversion smc purepa crt patterns rsi2 regime regime+trend \
          purepa2 liquidity smc2 crt2 patterns2; do
  for sym in $SYMS; do for skip in 0 6000 12000 18000 24000; do
    echo "hourly $st $sym $skip" >> /tmp/fxjobs; done; done; done
for st in tsmom donchian; do
  for sym in $SYMS; do for skip in 0 600 1200; do
    echo "daily $st $sym $skip" >> /tmp/fxjobs; done; done; done
wc -l < /tmp/fxjobs
xargs -P 8 -n 4 bash -c '"$0" "$1" "$2" "$3"' < /tmp/fxjobs
touch "$ROOT/backtests/fx-full/done"

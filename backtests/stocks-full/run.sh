#!/usr/bin/env bash
# Every strategy against every symbol in the stocks engine, on one basis.
#
# The earlier 700-cell sweep is not directly comparable to today's daily runs:
# it sized by RISK (a fraction of the account) while the benchmark held all of
# it, and it predates AVGO being in the book. This runs the whole matrix at
# --target-exposure 1.0, so "beat buy and hold" asks about the rule rather than
# about position size, and covers all ten symbols the live engine now watches.
#
# Hourly strategies get five non-overlapping windows of 1,800 H1 bars (~900
# trading days after warmup). The two daily rules get three windows of 510 daily
# bars from a daily source, because a 12-month lookback replayed from H1 would
# spend a year of hourly bars on warmup.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/stocks-full/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/stocks.db"
hourly(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 1800 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
daily(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --source-timeframe D1 --symbol "$sym" --strategy "$st" --bars 510 \
    --skip-recent "$skip" --warmup 260 --balance 100000 --min-score 0 \
    --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f hourly daily; export ROOT OUT
SYMS="AAPL MSFT AMZN NVDA TSLA META GOOGL AVGO JPM XOM"
: > /tmp/fulljobs
for st in trend breakout reversion smc purepa crt patterns rsi2 regime regime+trend \
          purepa2 liquidity smc2 crt2 patterns2; do
  for sym in $SYMS; do for skip in 0 1800 3600 5400 7200; do
    echo "hourly $st $sym $skip" >> /tmp/fulljobs; done; done; done
for st in tsmom donchian; do
  for sym in $SYMS; do for skip in 0 510 1020; do
    echo "daily $st $sym $skip" >> /tmp/fulljobs; done; done; done
wc -l < /tmp/fulljobs
xargs -P 8 -n 4 bash -c '"$0" "$1" "$2" "$3"' < /tmp/fulljobs
touch "$ROOT/backtests/stocks-full/done"

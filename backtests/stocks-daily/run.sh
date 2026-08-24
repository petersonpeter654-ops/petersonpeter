#!/usr/bin/env bash
# The two literature rules on stocks, which the 700-cell sweep never covered.
#
# tsmom and donchian trade daily bars, and until today a daily series could not
# be built for anything that does not trade 24 hours — resample() demanded 24
# hourly bars per bucket and an equity session is six and a half. So these were
# not merely untested on stocks; they were untestable.
#
# Daily source (1,619 bars, six years) rather than hourly-resampled, so a
# 12-month lookback spends 260 daily bars on warmup instead of a year of hourly
# ones. Three windows of ~250 trading days each. Sized to hold the asset, so
# "beat buy and hold" is a question about the rule and not about position size.
#
# crt2 runs alongside for a different reason: it is the ONE strategy in the old
# book that declares D1, so it is the one whose 700-cell result was distorted by
# the resample bug. It is run from H1 as before, now that D1 context actually
# materialises, to see whether the fix changes its verdict.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/stocks-daily/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/stocks.db"
daily(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --source-timeframe D1 --symbol "$sym" --strategy "$st" --bars 510 \
    --skip-recent "$skip" --warmup 260 --balance 100000 --min-score 0 \
    --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
hourly(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__h${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 900 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 1800 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f daily hourly; export ROOT OUT
for st in tsmom donchian; do for sym in AAPL MSFT AMZN NVDA TSLA META GOOGL JPM XOM; do
  for skip in 0 510 1020; do echo "daily $st $sym $skip"; done; done; done > /tmp/stockjobs
for sym in AAPL MSFT AMZN NVDA TSLA META GOOGL JPM XOM; do
  for skip in 0 1800 3600 5400 7200; do echo "hourly crt2 $sym $skip"; done; done >> /tmp/stockjobs
xargs -P 8 -n 4 bash -c '"$0" "$1" "$2" "$3"' < /tmp/stockjobs
touch "$ROOT/backtests/stocks-daily/done"

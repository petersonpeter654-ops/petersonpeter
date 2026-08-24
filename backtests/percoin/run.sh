#!/usr/bin/env bash
# Every strategy the codebase has, against every tradeable coin, on FIVE
# held-out windows.
#
# Five rather than three on purpose. With 98 strategy/coin pairs under test, a
# worthless rule clears 3-of-3 about 12% of the time and would produce a dozen
# false winners; it clears 5-of-5 about 3% of the time. The extra windows are
# what makes a pass mean something at this width.
set -uo pipefail
ROOT=/home/peterson/newpro; OUT="$ROOT/backtests/percoin/cells"
export APEX_DATABASE_URL="sqlite:///$ROOT/backtests/crypto.db"
cell(){ local st="$1" sym="$2" skip="$3"; local f="$OUT/${st}__${sym}__f${skip}.txt"
  [ -s "$f" ] && return 0; cd "$ROOT" || return 1
  timeout 1500 .venv/bin/apex --config config/backtest-quiet.yaml backtest --source db \
    --symbol "$sym" --strategy "$st" --bars 6000 --skip-recent "$skip" --warmup 900 \
    --balance 100000 --min-score 0 --target-exposure 1.0 --max-drawdown 0.60 \
    > "$f.partial" 2>&1; printf '\nEXIT_CODE=%s\n' "$?" >> "$f.partial"; mv "$f.partial" "$f"; }
export -f cell; export ROOT OUT
for st in regime trend regime+trend breakout reversion patterns patterns2 smc smc2 \
          purepa purepa2 crt crt2 liquidity; do
  for sym in BTC_USD ETH_USD XRP_USD LTC_USD BCH_USD SOL_USD BNB_USD; do
    for skip in 0 6000 12000 18000 24000; do echo "$st $sym $skip"; done; done; done \
  | xargs -P 9 -n 3 bash -c 'cell "$0" "$1" "$2"'
touch "$ROOT/backtests/percoin/done"

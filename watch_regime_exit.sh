#!/usr/bin/env bash
# Records the moment the crypto book's open position stops being open.
#
# regime_trend exits on a condition, not a price: it leaves when an H1 close
# falls back through its 800-period average. That average sits ~17% below spot
# as of 2026-08-24, so the event is days or weeks away and nothing that lives
# inside one shell session will still be watching when it happens.
#
# Transitions only. A heartbeat every fifteen minutes would bury the one line
# that matters.
set -uo pipefail
DB=/home/peterson/newpro/apex-exness.db
LOG=/home/peterson/bot_logs/apex_regime_exit.log
STATE=/home/peterson/bot_logs/.apex_regime_exit.state
Q() { sqlite3 -noheader "$DB" "$1" 2>/dev/null; }

open_now=$(Q "select count(*) from positions where engine='crypto' and is_open=1;")
trades_now=$(Q "select count(*) from trades where engine='crypto';")
[ -z "$open_now" ] && exit 0          # database unreadable; say nothing

if [ ! -f "$STATE" ]; then
  printf '%s %s\n' "$open_now" "$trades_now" > "$STATE"
  exit 0
fi
read -r open_was trades_was < "$STATE"
printf '%s %s\n' "$open_now" "$trades_now" > "$STATE"

[ "$open_now" = "$open_was" ] && [ "$trades_now" = "$trades_was" ] && exit 0

{
  printf '\n=== %s  positions %s->%s  trades %s->%s\n' \
    "$(date -u '+%Y-%m-%d %H:%M:%SZ')" "$open_was" "$open_now" "$trades_was" "$trades_now"
  if [ "$trades_now" -gt "$trades_was" ]; then
    Q "select '  CLOSED ' || symbol || ' ' || direction || ' ' || quantity ||
              '  ' || entry_price || ' -> ' || exit_price ||
              '  net ' || net_pnl || ' ' || currency ||
              '  (' || outcome || ', ' || exit_reason || ')  [' || strategy || ']' ||
              '  opened ' || opened_at || ' closed ' || closed_at
       from trades where engine='crypto' order by closed_at desc limit 1;"
  fi
  Q "select '  still open: ' || id || ' ' || symbol || ' ' || quantity ||
            ' @ ' || entry_price || ' [' || strategy || ']'
     from positions where engine='crypto' and is_open=1;"
} >> "$LOG"

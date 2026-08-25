#!/usr/bin/env bash
# Snapshot the stocks engine through a US session.
#
# The question is not "did it make money" — a rising market makes money for
# anything that is long. It is whether the engine beat simply holding the same
# ten shares. That needs a price baseline taken BEFORE it trades, which is what
# the first run of the day records.
set -uo pipefail
DB=/home/peterson/newpro/apex-exness.db
LOG=/home/peterson/bot_logs/apex_stocks_session.log
Q() { sqlite3 -noheader "$DB" "$1" 2>/dev/null; }

stamp=$(date -u '+%Y-%m-%d %H:%M:%SZ')
{
  printf '\n=== %s\n' "$stamp"
  printf '  open positions : %s\n' "$(Q "select coalesce(group_concat(symbol||' '||quantity||' @ '||entry_price||' ['||strategy||']', '; '),'none') from positions where engine='stocks' and is_open=1;")"
  printf '  closed trades  : %s\n' "$(Q "select count(*)||' , net '||coalesce(round(sum(cast(net_pnl as real)),2),0) from trades where engine='stocks';")"
  printf '  signals today  : %s\n' "$(Q "select coalesce(group_concat(strategy||'/'||outcome||'='||n, ' '),'none') from (select strategy,outcome,count(*) n from signals where engine='stocks' and created_at >= date('now') group by strategy,outcome);")"
  printf '  account        : balance %s equity %s\n' \
    "$(Q "select balance from account_snapshots order by rowid desc limit 1;")" \
    "$(Q "select equity from account_snapshots order by rowid desc limit 1;")"
} >> "$LOG"

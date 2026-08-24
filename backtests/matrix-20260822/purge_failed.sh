#!/usr/bin/env bash
# Delete cells that did not exit cleanly, so a re-run actually retries them.
#
# run_matrix.sh skips any cell whose file exists. That is what makes it survive
# a reboot, but it also means a cell that failed fast gets cached as "done" and
# is never retried. Run this before re-running the matrix.
set -euo pipefail
cd "$(dirname "$0")/cells"
n=0
for f in *.txt; do
  [ -e "$f" ] || continue
  if ! grep -q '^EXIT_CODE=0$' "$f"; then
    code=$(grep -o '^EXIT_CODE=[0-9]*' "$f" | head -1)
    echo "purging $f (${code:-no exit code recorded})"
    rm -f "$f"
    n=$((n + 1))
  fi
done
echo "purged $n failed cell(s); $(ls -1 *.txt 2>/dev/null | wc -l) clean cell(s) kept"

#!/usr/bin/env bash
# Restarts a resumable fetcher when its log shows no new line for STALL seconds (Google Drive sometimes throttles one connection
# to a few KB/s; a new connection gets full speed). Usage: tools/fetch_watchdog.sh <log> <command...>
# The command line of this script contains the fetcher's own arguments, so `pgrep -f` on them still matches while it restarts.
set -u
LOG=$1; shift; STALL=${STALL:-1200}
while true; do
  "$@" >> "$LOG" 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if [ $age -gt $STALL ]; then echo "$(date '+%F %T') watchdog: no progress for ${age}s, restarting" >> "$LOG"; kill $P; sleep 5; fi
  done
  wait $P; st=$?
  [ $st -eq 0 ] && { echo "$(date '+%F %T') watchdog: fetcher finished" >> "$LOG"; exit 0; }
  sleep 30
done

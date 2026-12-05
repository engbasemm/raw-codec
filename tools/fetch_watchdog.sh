#!/usr/bin/env bash
# Restarts a resumable fetcher when it exits with an error (after 10 min) and, if STALL is set, when its log shows no new line for
# STALL seconds after launch. 5 Dec: stall restarts did not help (Drive throttled the file, not one connection; each restart
# re-reads every finished file for the CRC check), so STALL is off by default. WAIT_PID: an already running fetcher to wait for
# first. Usage: [STALL=s] [WAIT_PID=p] tools/fetch_watchdog.sh <log> <command...>
# The command line of this script contains the fetcher's own arguments, so `pgrep -f` on them still matches while it restarts.
set -u
LOG=$1; shift; STALL=${STALL:-0}
if [ -n "${WAIT_PID:-}" ]; then while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done; fi
while true; do
  "$@" >> "$LOG" 2>&1 &
  P=$!; touch "$LOG"                                          # the stall clock starts at launch
  while kill -0 $P 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if [ $STALL -gt 0 ] && [ $age -gt $STALL ]; then echo "$(date '+%F %T') watchdog: no progress for ${age}s, restarting" >> "$LOG"; kill $P; sleep 5; fi
  done
  wait $P; st=$?
  [ $st -eq 0 ] && { echo "$(date '+%F %T') watchdog: fetcher finished" >> "$LOG"; exit 0; }
  sleep 600
done

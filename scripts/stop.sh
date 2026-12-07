#!/usr/bin/env bash
# STOP EVERYTHING: every Hy4 rank and memory guard on all 8 nodes, then show memory. Run on the hub.
# Safe to run at any time, any number of times. Exit 0 only when no rank is left anywhere.
source "$(dirname "$0")/common.sh"
for r in "${RANKS[@]}"; do
  run_on "$r" "pkill -f '[l]ocalguard.sh [0-9]'; pkill -TERM -f '$PAT'; true" &
done; wait
[ "${1:-}" = "--from-guard" ] || pkill -f '[g]uard.sh --hy4'
for _ in $(seq 1 25); do                       # TensorFold drains for up to 20 s
  left=0; for r in "${RANKS[@]}"; do run_on "$r" "pgrep -f '$PAT' >/dev/null" && left=1; done
  [ $left = 0 ] && break; sleep 1
done
for r in "${RANKS[@]}"; do run_on "$r" "pkill -KILL -f '$PAT'; true" & done; wait
sleep 2
bad=0
for r in "${RANKS[@]}"; do
  out=$(run_on "$r" "printf 'rank $r %s avail=%sGiB ranks=%s\n' \$(hostname -s) \$(free -g | awk '/Mem/{print \$7}') \$(pgrep -fc '$PAT')") ||
    out="rank $r ${NODE_NAMES[$r]} UNREACHABLE"
  echo "$out"; case "$out" in *ranks=0*) ;; *) bad=1;; esac
done
[ $bad = 0 ] && echo "stop: all clear" || { echo "stop: SOMETHING STILL RUNNING OR UNREACHABLE"; exit 1; }

#!/usr/bin/env bash
# Runs on EACH node beside its rank (started by rank.sh): localguard.sh <floor GiB>. No network needed.
# Kills the local rank if host MemAvailable falls below the floor: on GB10 the GPU allocates from the same 128 GB
# as the OS, and running it out can hard-lock the node instead of failing an allocation.
FLOOR_KB=$(( ${1:-6} * 1024 * 1024 ))
PAT='[t]ensorfold-native[-a-z0-9]* serve --backend cuda --tp 8'
LOG="$(cd "$(dirname "$0")" && pwd)/localguard.log"
sleep 5
while pgrep -f "$PAT" >/dev/null; do
  a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if [ "$a" -lt "$FLOOR_KB" ]; then
    echo "$(date -Is) MemAvailable ${a}kB < floor: killing local rank" >> "$LOG"
    pkill -KILL -f "$PAT"; exit 1
  fi
  sleep 1
done

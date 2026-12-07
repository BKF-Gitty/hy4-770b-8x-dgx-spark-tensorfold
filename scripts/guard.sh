#!/usr/bin/env bash
# Memory/liveness guard, started by start.sh on the hub for the whole run: guard.sh --hy4 <floor GiB>
# Stops ALL ranks (scripts/stop.sh) if: any node with a live rank drops below FLOOR GiB available, a rank dies while
# others live (3 checks in a row: orphans would hang in collectives), or a node misses 3 checks in a row (memory
# pressure freezes ssh before it kills anything).
source "$(dirname "$0")/common.sh"
[ "${1:-}" = --hy4 ] || { echo "usage: guard.sh --hy4 <floor GiB>"; exit 2; }
FLOOR=${2:-$GUARD_FLOOR_GIB}; RUN_TIMEOUT=6
declare -a miss=(0 0 0 0 0 0 0 0)
partial=0; seen=0; n=0
log() { echo "$(date -Is) $*" >> "$RUN/guard.log"; }
stop_all() { log "$1"; "$REPO/scripts/stop.sh" --from-guard >> "$RUN/guard.log" 2>&1; exit 1; }
log "guard start floor=${FLOOR}GiB"
while :; do
  alive=0; dead=0; line=""
  for r in "${RANKS[@]}"; do
    o=$(run_on "$r" "echo \$(( \$(awk '/MemAvailable/{print \$2}' /proc/meminfo) / 1048576 )) \$(pgrep -fc '$PAT')" 2>/dev/null)
    if [ -z "$o" ]; then miss[$r]=$((miss[r]+1)); line="$line r$r:?"; continue; fi
    miss[$r]=0; set -- $o; line="$line r$r:${1}G/$2"
    if [ "$2" -gt 0 ]; then alive=$((alive+1)); else dead=$((dead+1)); fi
    if [ "$2" -gt 0 ] && [ "$1" -lt "$FLOOR" ]; then stop_all "LOW MEMORY rank $r ${1}GiB:$line"; fi
  done
  for r in "${RANKS[@]}"; do
    [ "${miss[$r]}" -ge 3 ] && stop_all "rank $r unreachable 3x:$line"
  done
  if [ $alive -gt 0 ] && [ $dead -gt 0 ]; then
    partial=$((partial+1)); [ "$partial" -ge 3 ] && stop_all "PARTIAL ($alive alive, $dead dead):$line"
  else partial=0; fi
  if [ $alive = 0 ] && [ "$seen" = 1 ]; then log "all ranks gone, guard exits"; exit 0; fi
  [ $alive -gt 0 ] && seen=1
  n=$((n+1)); [ $((n % 12)) = 0 ] && log "ok:$line"
  sleep 5
done

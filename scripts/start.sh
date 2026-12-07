#!/usr/bin/env bash
# Launch Hy4 on TensorFold, TP8 over the 8 nodes in cluster.env, with memory guards. Run on the hub (rank 0's node).
#   scripts/start.sh [CONTEXT] [PORT]
# Environment: HY4_BIN (binary under ~/$HY4_DIR/bin), HY4_ENV (engine switches; default HY4_SERVE_ENV from
# cluster.env; may include HY4_MODEL=<dir> to override the checkpoint and HY4_NO_DRAFTS=1 for plain decode).
# There is NO auto-restart: if anything dies, guard.sh stops every rank. Stop by hand: scripts/stop.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
CONTEXT=${1:-$HY4_CONTEXT}; PORT=${2:-$HY4_PORT}
HY4_BIN=${HY4_BIN:-tensorfold-native}; HY4_ENV=${HY4_ENV-$HY4_SERVE_ENV}
MODEL=$HY4_MODEL; for kv in $HY4_ENV; do case $kv in HY4_MODEL=*) MODEL=${kv#HY4_MODEL=};; esac; done
[ -x "$HOME/$HY4_DIR/bin/$HY4_BIN" ] || { echo "no engine at ~/$HY4_DIR/bin/$HY4_BIN (run scripts/build.sh)"; exit 1; }

echo "preflight (need >= ${START_MIN_FREE_GIB} GiB available, no rank running, weights at $MODEL/rank<r>)..."
for r in "${RANKS[@]}"; do
  o=$(run_on "$r" "echo \$(free -g | awk '/Mem/{print \$7}') \$(pgrep -fc '$PAT') \$(test -f $MODEL/rank$r/model.safetensors.index.json && echo ok)") ||
    { echo "rank $r (${NODE_NAMES[$r]}) unreachable"; exit 1; }
  set -- $o; echo "  rank $r ${NODE_NAMES[$r]}: ${1}GiB avail, ranks=$2, weights=${3:-MISSING}"
  [ "$1" -ge "$START_MIN_FREE_GIB" ] && [ "$2" = 0 ] && [ "${3:-}" = ok ] ||
    { echo "refusing: rank $r not ready (free memory, a rank already running, or weights missing)"; exit 1; }
done
pgrep -f '[g]uard.sh --hy4' >/dev/null && { echo "refusing: a guard is already running (scripts/stop.sh first)"; exit 1; }

echo "syncing engine, lib, rank scripts and cluster.env..."
mkdir -p "$RUN"
cp -f "$REPO/scripts/rank.sh" "$REPO/scripts/localguard.sh" "$CLUSTER_ENV" "$RUN/"
[ "$(basename "$CLUSTER_ENV")" = cluster.env ] || mv -f "$RUN/$(basename "$CLUSTER_ENV")" "$RUN/cluster.env"
for r in 1 2 3 4 5 6 7; do
  run_on "$r" "mkdir -p ~/$HY4_DIR/bin ~/$HY4_DIR/lib ~/$HY4_DIR/run"
  copy_to "$r" "$HY4_DIR/bin" "$HOME/$HY4_DIR/bin/$HY4_BIN" &
  copy_to "$r" "$HY4_DIR/run" "$RUN/rank.sh" "$RUN/localguard.sh" "$RUN/cluster.env" &
  if compgen -G "$HOME/$HY4_DIR/lib/*" >/dev/null; then copy_to "$r" "$HY4_DIR/lib" "$HOME/$HY4_DIR/lib/"* & fi
done; wait

: > "$RUN/guard.log"
echo "launching bin=$HY4_BIN env=[$HY4_ENV] ctx=$CONTEXT port=$PORT reserve=${RESERVE_GIB}GiB"
for r in 7 6 5 4 3 2 1 0; do
  run_on "$r" "setsid nohup ~/$HY4_DIR/run/rank.sh $r $CONTEXT $PORT $HY4_BIN '$HY4_ENV' > /dev/null 2>&1 < /dev/null &"
done
setsid nohup "$REPO/scripts/guard.sh" --hy4 "$GUARD_FLOOR_GIB" > /dev/null 2>&1 < /dev/null &
echo "launched; guard pid $!. Watch: tail -f $RUN/rank0.log $RUN/guard.log   Stop: scripts/stop.sh"

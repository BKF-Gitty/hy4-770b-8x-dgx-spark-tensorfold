#!/usr/bin/env bash
# Runs on each node (started detached by start.sh from ~/$HY4_DIR/run): rank.sh <rank> <context> <port> [bin] [env]
R=$1; CONTEXT=$2; PORT=$3; HY4_BIN=${4:-tensorfold-native}; HY4_ENV=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=/dev/null
source "$HERE/cluster.env"
export NCCL_COMM_ID=${NODE_IPS[0]}:$NCCL_PORT NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_IB_HCA=$NCCL_IB_HCA_LIST NCCL_IB_ADDR_FAMILY=AF_INET \
  NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IF NCCL_CUMEM_ENABLE=0 NCCL_NVLS_ENABLE=0 NCCL_PROTO=^LL128 NCCL_BUFFSIZE=1048576 NCCL_LL128_BUFFSIZE=262144 \
  NCCL_MAX_NCHANNELS=8 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_DEBUG=WARN \
  TF_HY4_FP8=1 TENSORFOLD_MEMORY_RESERVE_GIB=$RESERVE_GIB
# the local memory guard: kills this node's rank if MemAvailable drops below LOCAL_FLOOR_GIB, no network needed
"$HERE/localguard.sh" "$LOCAL_FLOOR_GIB" > /dev/null 2>&1 < /dev/null &
MODEL=$HY4_MODEL
for kv in $HY4_ENV; do export "${kv?}"; case $kv in HY4_MODEL=*) MODEL=${kv#HY4_MODEL=};; esac; done
cd "$HOME/$HY4_DIR"
# HY4_NSYS=1 (rank 0 only): run under `nsys launch`; capture with `nsys start/stop --session=hy4`
PRE=(); if [ -n "${HY4_NSYS:-}" ] && [ "$R" = 0 ]; then PRE=(nsys launch --session-new=hy4 --trace=cuda,nvtx,osrt --cuda-graph-trace=node --wait=primary); fi
EXTRA=(); [ -n "${HY4_NO_DRAFTS:-}" ] && EXTRA+=(--no-drafts)   # HY4_ENV="HY4_NO_DRAFTS=1": plain one-token decode
[ -n "${HY4_THINK_BUDGET:-}" ] && EXTRA+=(--thinking-budget "$HY4_THINK_BUDGET")   # default thinking cap (tokens); a request's thinking_budget overrides it
[ -n "${HY4_LOOP_GUARD:-}" ] && EXTRA+=(--loop-guard)   # close the think block early when the reasoning starts repeating (off by default)
exec "${PRE[@]}" "$HOME/$HY4_DIR/bin/$HY4_BIN" serve --backend cuda --tp 8 --rank "$R" --host 0.0.0.0 --port "$PORT" \
  --context "$CONTEXT" --parallel 1 --max-inflight 4 --no-update-check --name hy4 "${EXTRA[@]}" \
  "$MODEL/rank$R" > "$HERE/rank$R.log" 2>&1 < /dev/null

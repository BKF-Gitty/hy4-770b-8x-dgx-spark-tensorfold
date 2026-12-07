#!/usr/bin/env bash
# Prefill A/B trial: restart Hy4 with a binary + switch set at the configured context, wait until it serves, warm up,
# then cold prefill (8K/60K), a 118K needle + depth decode, the 2048-crossing regression, quality and decode speed.
# Appends to $RUN/trials-prefill.txt.   scripts/prefill-ab.sh <label> <binary-name> "<ENV=val ...>"
# The warm-up matters: the first request after a start pays for CUDA graph capture and page cache, so timing it
# understates prefill by a wide margin. Needs HY4_CONTEXT >= 131072 for the 118K step.
set -uo pipefail
L=$1; export HY4_BIN=$2 HY4_ENV=${3:-}
D=$(cd "$(dirname "$0")" && pwd)
source "$D/common.sh"
T=$RUN/trials-prefill.txt; safe=${L//[^a-zA-Z0-9=+]/_}
export HY4_RANK0_LOG=$RUN/rank0.log HY4_PORT
"$D/stop.sh" < /dev/null > /dev/null 2>&1 || { echo "$L: stop failed" >> "$T"; exit 1; }
rm -f "$RUN/rank0.log"; "$D/start.sh" < /dev/null > /dev/null 2>&1 || { echo "$L: start refused" >> "$T"; exit 1; }
for _ in $(seq 1 60); do
  grep -q "serving hy4" "$RUN/rank0.log" 2>/dev/null && break
  grep -qE "LOW|PARTIAL|unreachable" "$RUN/guard.log" && break; sleep 10
done
grep -q "serving hy4" "$RUN/rank0.log" || { cp "$RUN/rank0.log" "$RUN/fail-$safe.rank0.log"; echo "$L: did not come up" >> "$T"; exit 1; }
{ echo "=== $L  bin=$HY4_BIN env=[$HY4_ENV]  $(date +%H:%M)"
  python3 "$D/bench.py" quality > /dev/null 2>&1   # warm-up
  python3 "$D/bench.py" prefill 2>&1 | grep -E "cold prefill|rror"
  python3 "$D/longctx.py" 118000 2>&1 | tail -n 4
  python3 "$D/cross2048.py" 2>&1 | tail -n 1
  grep -qE "ILLEGAL|CudaContextLost" "$RUN/rank0.log" && echo "ENGINE ERROR"
  python3 "$D/bench.py" quality | tail -n 1
  python3 "$D/bench.py" speed | grep -v "^=="
  echo "mem: $(tail -n 1 "$RUN/guard.log")"; } >> "$T" 2>&1
cp "$RUN/rank0.log" "$RUN/log-ab-$safe.rank0.log"

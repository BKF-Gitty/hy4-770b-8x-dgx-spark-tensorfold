#!/usr/bin/env bash
# One A/B trial: restart Hy4 with a binary + switch set, wait until it serves, run quality + speed, append to
# $RUN/trials.txt.   scripts/trial.sh <label> <binary-name> "<ENV=val ...>"
# Stops whatever is running first. Compare builds/switches by ms/round (printed per request from rank 0's log):
# prose tokens/round is noisy run to run.
set -uo pipefail
L=$1; export HY4_BIN=$2 HY4_ENV=${3:-}
D=$(cd "$(dirname "$0")" && pwd)
source "$D/common.sh"
T=$RUN/trials.txt; safe=${L//[^a-zA-Z0-9=+]/_}
export HY4_RANK0_LOG=$RUN/rank0.log HY4_PORT
"$D/stop.sh" < /dev/null > /dev/null 2>&1 || { echo "$L: stop failed" >> "$T"; exit 1; }
rm -f "$RUN/rank0.log"; "$D/start.sh" < /dev/null > /dev/null 2>&1 || { echo "$L: start refused" >> "$T"; exit 1; }
for _ in $(seq 1 60); do
  grep -q "serving hy4" "$RUN/rank0.log" 2>/dev/null && break
  grep -qE "LOW|PARTIAL|unreachable" "$RUN/guard.log" && break; sleep 10
done
if ! grep -q "serving hy4" "$RUN/rank0.log"; then
  cp "$RUN/rank0.log" "$RUN/fail-$safe.rank0.log"; cp "$RUN/guard.log" "$RUN/fail-$safe.guard.log"
  echo "$L: did not come up: $(grep -vE 'has no tensor|layer [0-9]+ of' "$RUN/rank0.log" | tail -2 | tr '\n' ' ' | cut -c1-300)" >> "$T"; exit 1
fi
{ echo "=== $L  bin=$HY4_BIN env=[$HY4_ENV]  $(date +%H:%M)"; grep -m1 "drafts=" "$RUN/rank0.log" | cut -c1-120
  python3 "$D/bench.py" quality | tail -1; python3 "$D/bench.py" speed | grep -v "^=="; } >> "$T" 2>&1
cp "$RUN/rank0.log" "$RUN/log-$safe.rank0.log"; python3 "$D/roundms.py" "$RUN/rank0.log" >> "$T"

#!/usr/bin/env bash
# Run on the hub after every node has converted its part (weights/convert-part.sh).
#  1. copies to each node the pieces it needs from every other node's part: progress.json, meta/, common/, and
#     the expert bucket for its own rank (TP8 rank r = bucket r). Every copy is relayed through the hub, so only the
#     hub needs ssh access to the other nodes.
#  2. builds each node's expert-parallel rank folder $HY4_EP_MODEL/rank<r> with hard links (no extra disk; the
#     parts dir and HY4_EP_MODEL must be on the same filesystem).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/scripts/common.sh"
P=$HY4_PARTS_DIR
stream_on() {  # like run_on but keeps stdin (for tar pipes) and has no timeout
  if [ "$1" = 0 ]; then bash -c "$2"; else ssh "${SSHOPT[@]}" "${NODE_USERS[$1]}@${NODE_IPS[$1]}" "$2"; fi
}

# 1. every part finished?
for x in "${RANKS[@]}"; do
  run_on "$x" "grep -q 'convert done' ~/$HY4_DIR/weights/convert-$x.log" || { echo "part $x not converted yet"; exit 1; }
done

# 2. copy pieces: source part x -> target y, relayed by the hub
copy() {
  local x=$1 y=$2
  stream_on "$y" "mkdir -p $P/part-$x"
  stream_on "$x" "tar -C $P/part-$x -cf - progress.json meta common rank$y" | stream_on "$y" "tar -C $P/part-$x -xf -"
  echo "part $x -> rank $y (${NODE_NAMES[$y]}) ok"
}
for y in "${RANKS[@]}"; do
  for x in "${RANKS[@]}"; do
    [ "$x" = "$y" ] && continue
    copy "$x" "$y" &
  done
  wait
done

# 3. build rank folders with hard links (merge needs only python3; no torch)
for y in "${RANKS[@]}"; do
  run_on "$y" "python3 -I ~/$HY4_DIR/weights/quantize_hy4_local.py merge --link --parts $P --world 8 --rank $y --dest $HY4_EP_MODEL/rank$y" &
done
wait
for y in "${RANKS[@]}"; do
  printf "rank %s (%s): " "$y" "${NODE_NAMES[$y]}"; run_on "$y" "du -shL $HY4_EP_MODEL/rank$y | cut -f1"
done
echo "swap and merge done: $HY4_EP_MODEL/rank{0..7}"

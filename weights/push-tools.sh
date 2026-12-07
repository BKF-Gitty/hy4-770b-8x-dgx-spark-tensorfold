#!/usr/bin/env bash
# Run on the hub: copy the weight tools, the upstream quantizer and cluster.env to ~/$HY4_DIR/weights on all 8 nodes.
#   weights/push-tools.sh       (run scripts/fetch-upstream.sh and weights/make-part-lists.py weights/lists first)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/scripts/common.sh"
Q=$REPO/upstream/recipe/scripts/quantize_hy4.py
[ -f "$Q" ] || { echo "missing $Q: run scripts/fetch-upstream.sh"; exit 1; }
compgen -G "$REPO/weights/lists/part-*.sha256" >/dev/null || { echo "missing weights/lists: run weights/make-part-lists.py weights/lists"; exit 1; }
FILES=("$REPO"/weights/{quantize_hy4_local.py,pull-part.sh,convert-part.sh} "$Q" "$CLUSTER_ENV" "$REPO"/weights/lists/part-*.sha256)
for r in "${RANKS[@]}"; do
  run_on "$r" "mkdir -p ~/$HY4_DIR/weights"
  if [ "$r" = 0 ]; then cp -f "${FILES[@]}" "$HOME/$HY4_DIR/weights/"; else copy_to "$r" "$HY4_DIR/weights" "${FILES[@]}"; fi
  [ "$(basename "$CLUSTER_ENV")" = cluster.env ] || run_on "$r" "mv -f ~/$HY4_DIR/weights/$(basename "$CLUSTER_ENV") ~/$HY4_DIR/weights/cluster.env"
  echo "rank $r (${NODE_NAMES[$r]}): tools in ~/$HY4_DIR/weights"
done

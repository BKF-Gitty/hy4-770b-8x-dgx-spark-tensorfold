#!/usr/bin/env bash
# Runs ON one node: convert that node's local eighth of Hy4-FP8 into 8-rank NVFP4 pieces on its own GPU, in the
# PyTorch container ($TORCH_IMAGE).   bash ~/$HY4_DIR/weights/convert-part.sh <part 0-7>
# The GPU and most of the node's memory must be free: never run this while Hy4 (or anything else big) is serving.
# Re-runnable: finished shards are recorded in progress.json and skipped.
set -euo pipefail
PART=${1:?part index required}
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=/dev/null
source "$HERE/cluster.env"
[ -f "$HERE/quantize_hy4.py" ] || { echo "missing $HERE/quantize_hy4.py (weights/push-tools.sh copies it)"; exit 1; }
mkdir -p "$HY4_PARTS_DIR"
docker rm -f hy4-convert >/dev/null 2>&1 || true
docker run --rm --name hy4-convert --gpus all --user "$(id -u):$(id -g)" \
  -v "$HY4_FP8_DIR:/src:ro" -v "$HY4_PARTS_DIR:/parts" -v "$HERE:/conv:ro" \
  "$TORCH_IMAGE" python3 /conv/quantize_hy4_local.py convert --world 8 --verify \
    --src /src --out "/parts/part-$PART" \
  2>&1 | tee "$HERE/convert-$PART.log"

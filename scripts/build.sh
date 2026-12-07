#!/usr/bin/env bash
# Build the patched engine on one node (any node; usually the hub) for GB10 (sm_121a) in the CUDA 13.3 container:
#   upstream TensorFold 3da0ab5b3 + spn259 patch 0001 (TP4 Hy4 port) + patches/0002-hy4-tp8-8x-spark.patch
# Output: ~/$HY4_DIR/bin/${OUT:-tensorfold-native}. start.sh copies it to the other nodes.
#   scripts/build.sh            build
#   scripts/build.sh --grammar  also build libtfgrammar (xgrammar v0.2.8) into ~/$HY4_DIR/lib. Optional: the Hy4
#                               path still refuses structured output (see README, Known limitations).
# Building takes a while and uses several GB of RAM: do not run it on a node that is serving near its memory floor.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/scripts/common.sh"
"$REPO/scripts/fetch-upstream.sh"
U=$REPO/upstream; B=$REPO/build; SRC=$B/TensorFold; OUT=${OUT:-tensorfold-native}
mkdir -p "$B" "$HOME/$HY4_DIR/bin" "$HOME/$HY4_DIR/lib"

if [ ! -f "$SRC/.hy4-tp8-applied" ]; then
  rm -rf "$SRC"
  git clone -q --no-checkout "$U/TensorFold" "$SRC"
  git -C "$SRC" checkout -q --detach 3da0ab5b3110360f7445167e657ac4eb03cb7603
  git -C "$SRC" apply "$U/recipe/patches/0001-hy4-770b-cuda-dsa-ring-tp4.patch"
  git -C "$SRC" apply "$REPO/patches/0002-hy4-tp8-8x-spark.patch"
  touch "$SRC/.hy4-tp8-applied"
  echo "patched tree: $SRC (0001 + 0002 applied)"
fi

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/src/.home -v "$U/zig:/zig:ro" -v "$SRC:/src" -w /src "$CUDA_IMAGE" \
  /zig/zig build native -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121a -Dnative-fp-decode=true
cp "$SRC/zig-out/native/bin/tensorfold-native" "$HOME/$HY4_DIR/bin/$OUT"
echo "built: $(ls -l "$HOME/$HY4_DIR/bin/$OUT")"

if [ "${1:-}" = --grammar ]; then
  [ -d "$U/xgrammar" ] || git clone -q --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar "$U/xgrammar"
  (cd "$SRC" && "$U/zig/zig" build grammar -Doptimize=ReleaseFast -Dxgrammar="$U/xgrammar")
  cp -v "$SRC"/zig-out/native/lib/libtfgrammar* "$HOME/$HY4_DIR/lib/"
fi

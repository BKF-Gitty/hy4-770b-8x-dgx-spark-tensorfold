#!/usr/bin/env bash
# Fetch the pinned upstream pieces this recipe builds on into ./upstream (git-ignored) and verify them:
#   upstream/TensorFold   atakann/TensorFold, branch hy4-flash, commit 3da0ab5b3 (Apache-2.0)
#   upstream/recipe       spn259/hy4-770b-4x-dgx-spark-tensorfold, commit cba92aa (patch 0001 + quantize_hy4.py)
#   upstream/zig          Zig 0.17.0 for aarch64 Linux
# Re-runnable. Nothing outside ./upstream is touched.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); U=$REPO/upstream
TF_URL=https://github.com/atakann/TensorFold.git
TF_COMMIT=3da0ab5b3110360f7445167e657ac4eb03cb7603          # hy4-flash, 2026-11-20
RECIPE_URL=https://github.com/spn259/hy4-770b-4x-dgx-spark-tensorfold.git
RECIPE_COMMIT=cba92aa8562c0c597690084e2cd00c6dbfe145cb      # 2026-11-21
P0001_SHA=549a9ed9d9300e30ff0697155e21cf88f04a78d82b718cd6233691082f6333d2
QUANT_SHA=cd1c1f73c5f681b7ccaf1891de9bbe2739f02e9dc8e84869f7647646640bab4c
ZIG_URL=https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz
ZIG_SHA=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
mkdir -p "$U"; cd "$U"

[ -d TensorFold/.git ] || git clone -q -b hy4-flash "$TF_URL" TensorFold
git -C TensorFold fetch -q origin "$TF_COMMIT" 2>/dev/null || true
[ -d recipe/.git ] || git clone -q "$RECIPE_URL" recipe
git -C recipe checkout -q "$RECIPE_COMMIT"
echo "$P0001_SHA  recipe/patches/0001-hy4-770b-cuda-dsa-ring-tp4.patch" | sha256sum -c --quiet -
echo "$QUANT_SHA  recipe/scripts/quantize_hy4.py" | sha256sum -c --quiet -

if [ ! -x zig/zig ]; then
  curl -sSfL -o zig.tar.xz "$ZIG_URL"
  echo "$ZIG_SHA  zig.tar.xz" | sha256sum -c --quiet -
  mkdir -p zig && tar -xJf zig.tar.xz -C zig --strip-components=1 && rm zig.tar.xz
fi
echo "upstream ready: TensorFold @${TF_COMMIT:0:9}, recipe @${RECIPE_COMMIT:0:7}, zig $(zig/zig version)"

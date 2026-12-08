#!/usr/bin/env bash
# Build (and optionally run) the GPU test harnesses against the patched tree from scripts/build.sh.
#   tests/build-tests.sh [--run] [test_attn_proj test_glue test_roce_fast test_head_fp8 test_dsa_select test_index_split sp_harness test_dsa_decode_v2 test_dfly_tokens test_dsa_select_split test_draft_head]
# Compiles inside the CUDA 13.3 container (host nvcc 13.0 can hang in ptxas on sm_121a), from
# build/TensorFold/zig/kernels/cuda so the harnesses #include the real patched kernels. Binaries go to tests/bin/.
# --run needs a free GPU: do not run these on a node that is serving.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/scripts/common.sh"
K=$REPO/build/TensorFold/zig/kernels/cuda
[ -f "$K/hy4_flash.cu" ] || { echo "no patched tree at $K: run scripts/build.sh first"; exit 1; }
RUNIT=0; [ "${1:-}" = --run ] && { RUNIT=1; shift; }
TESTS=("$@"); [ ${#TESTS[@]} = 0 ] && TESTS=(test_attn_proj test_glue test_roce_fast test_head_fp8 test_dsa_select test_index_split sp_harness test_dsa_decode_v2 test_dfly_tokens test_dsa_select_split test_draft_head)
mkdir -p "$REPO/tests/bin"
FLAGS="-O3 -std=c++20 --expt-relaxed-constexpr -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__"
for t in "${TESTS[@]}"; do
  if [ "$t" = test_head_fp8 ]; then   # standalone: carries its own copy of the (not adopted) FP8 lm_head kernels
    CMD="nvcc $FLAGS -gencode=arch=compute_121,code=sm_121 /t/$t.cu -o /t/bin/$t"
  elif [ "$t" = sp_harness ]; then    # declares the kernels extern and links them: relocatable device code
    RDC="-O3 -std=c++17 -arch=sm_121a -rdc=true"
    CMD="cd /k && nvcc $RDC -I. -c hy4_flash.cu -o /t/bin/hy4_flash.o && nvcc $RDC -I. -c moe_glue.cu -o /t/bin/moe_glue.o && nvcc $RDC -c /t/$t.cu -o /t/bin/$t.o && nvcc -arch=sm_121a -rdc=true /t/bin/$t.o /t/bin/hy4_flash.o /t/bin/moe_glue.o -o /t/bin/$t"
  else
    CMD="cd /k && nvcc $FLAGS -gencode=arch=compute_121a,code=sm_121a -I. -Icommon /t/$t.cu -o /t/bin/$t"
  fi
  echo "== $t"
  docker run --rm --user "$(id -u):$(id -g)" -v "$K:/k:ro" -v "$REPO/tests:/t" "$CUDA_IMAGE" bash -c "timeout 900 $CMD"
  if [ $RUNIT = 1 ]; then
    docker run --rm --gpus all -v "$REPO/tests/bin:/b:ro" "$CUDA_IMAGE" "/b/$t" | tail -40
  fi
done

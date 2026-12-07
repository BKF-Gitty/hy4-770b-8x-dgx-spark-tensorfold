# GPU test harnesses

Each harness compiles the **real** patched kernels (it `#include`s `hy4_flash.cu`, and where needed `qmmf.cu`,
`mla.cu` and `modelopt_pack.cu`, from the patched tree), so nothing in a test is a copy that can drift from
production. Each one compares the new kernels with the kernels the engine ran before, at the real Hy4 TP8 shapes.
It exits 0 only if every check passes.

| harness | switch it covers | what must hold | result on GB10 (tree where the change landed) |
|---|---|---|---|
| `test_attn_proj.cu` | `TF_HY4_ATTN_PROJ` | projections and norms bit-identical to qmmf + baseline norms, rows 1..8; sharded path = replicated path | PASS |
| `test_glue.cu` | `TF_HY4_GLUE` | hc+norm fusion, MLA glue, memset removal bit-identical; split-KV MLA within tolerance **and** batch-invariant across verify widths; side-stream capture smoke test | PASS, 477 checks |
| `test_roce_fast.cu` | `TF_HY4_ROCE_FAST` bit 1 | fused gather/rank-order sums bit-identical to gather + `rank_sum` (+ addb / hc_post), world 2 and 8, 1 and 2 HCAs, every rank, grids 1..48; graph replay; poison on a missing flag | 1,540 checks, 0 failed |
| `test_head_fp8.cu` | `TF_HY4_HEAD_FP8` (**not in patch 0002**) | accuracy and bandwidth of a per-row FP8 lm_head | kernel 2x faster; argmax agreement 98.4%: not lossless, not adopted |

`test_head_fp8.cu` is standalone: it carries its own copy of the FP8 lm_head kernels, which were tried and not adopted
(see `docs/CHANGES.md`). It is included as a record of that experiment.

## Build and run

From the repo root on a node with Docker and the NVIDIA container runtime, after `scripts/build.sh`:

```bash
tests/build-tests.sh            # compile all four into tests/bin/
tests/build-tests.sh --run      # compile and run (needs a free GPU: not on a serving node)
```

The compile line each one uses, run from `zig/kernels/cuda` of the patched tree inside
`nvidia/cuda:13.3.1-devel-ubuntu24.04` (host nvcc 13.0 can hang in ptxas on sm_121a):

```bash
nvcc -O3 -std=c++20 --expt-relaxed-constexpr -gencode=arch=compute_121a,code=sm_121a \
  -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
  -D__CUDA_NO_HALF2_OPERATORS__ -I. -Icommon <repo>/tests/test_glue.cu -o test_glue
```

(`test_head_fp8.cu` needs no `-I` and was built for `compute_121,code=sm_121`.)

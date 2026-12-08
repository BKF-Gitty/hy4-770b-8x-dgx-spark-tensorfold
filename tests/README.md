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
| `test_dsa_select.cu` | `TF_HY4_FAST_SELECT` | radix top-2048 select byte-identical to the old select on every row (untouched tails stay untouched), and equal to a host reference on sampled rows; random, tie-heavy, monotonic, recency-shaped and NaN/signed-zero scores, 8K-131K keys; then timings | ALL CHECKS PASSED; 4.7-4.9x faster at 64K+ keys |
| `test_index_split.cu` | `TF_HY4_INDEX_SPLIT` | the indexer's row-local kernels run block by block as the 8 ranks of a split step run them, into the all-gather's layout: every byte of lists, counts and scores equal to the whole-step path | ALL CASES PASSED (28) |
| `sp_harness.cu` | `TF_HY4_SEQ_PARALLEL`, `TF_HY4_COMBINE_FIX` | hc_post / hc_pre / norm on 8 simulated rank blocks equal to the replicated path (same fixed sum order); folded combine equal to combine + add | PASS, 0 mismatches |
| `test_dsa_decode_v2.cu` | `TF_HY4_DECODE_INDEX` | the 8-row tensor-core indexer scorer at decode shapes (1..8 rows) byte-identical to the one-CTA-per-row scorer, causal -inf included, sentinel-filled outputs; then timings | 288 checks, 0 failed; 719 -> 157 us at 118K keys x 7 rows |
| `test_dfly_tokens.cu` | always on (bug fix) | the drafter's per-row key list has the right contents **in snapshot order**, byte-identical across 20 launches | 1,200/1,200; the old atomicAdd slot grab failed 40 of 60 |
| `test_dsa_select_split.cu` | `TF_HY4_SELECT_SPLIT` | multi-CTA few-row top-2048 select byte-identical to `tf_hy4_dsa_select_fast` and a host reference on every row (rows 1..8, 2K-131K keys, ties, NaN, signed zeros, k in {1, 1000, 2047, 2048}), poisoned scratch, CUDA graph replay; then timings | 398 checks, 0 failed; ~2x faster (121 -> 62 us at 118K x 7 rows) |
| `test_draft_head.cu` | `TF_HY4_DRAFT_HEAD` | per-row FP8 quantizer bounds and edge rows; FP8 GEMV vs an FP64 host reference; argmax agreement vs BF16; 10-run and graph-replay determinism; timings | PASS; 0.758 -> 0.383 ms per call, argmax agreement 98.4% (drafts only, so output stays lossless) |
| `test_head_fp8.cu` | `TF_HY4_HEAD_FP8` (**not in patch 0002**) | accuracy and bandwidth of a per-row FP8 lm_head | kernel 2x faster; argmax agreement 98.4%: not lossless for the target, not adopted (now used for drafts only: `TF_HY4_DRAFT_HEAD`) |

`test_head_fp8.cu` is standalone: it carries its own copy of the FP8 lm_head kernels, which were tried for the target's
own head and not adopted (see `docs/CHANGES.md`). The same idea came back as `TF_HY4_DRAFT_HEAD`, which uses an FP8 head
only for the drafter's proposals: the target still verifies every token with its BF16 head, so output is unaffected.

## Build and run

From the repo root on a node with Docker and the NVIDIA container runtime, after `scripts/build.sh`:

```bash
tests/build-tests.sh            # compile all eleven into tests/bin/
tests/build-tests.sh --run      # compile and run (needs a free GPU: not on a serving node)
```

The compile line each one uses, run from `zig/kernels/cuda` of the patched tree inside
`nvidia/cuda:13.3.1-devel-ubuntu24.04` (host nvcc 13.0 can hang in ptxas on sm_121a):

```bash
nvcc -O3 -std=c++20 --expt-relaxed-constexpr -gencode=arch=compute_121a,code=sm_121a \
  -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
  -D__CUDA_NO_HALF2_OPERATORS__ -I. -Icommon <repo>/tests/test_glue.cu -o test_glue
```

(`test_head_fp8.cu` needs no `-I` and was built for `compute_121,code=sm_121`. `sp_harness.cu` declares the kernels
`extern` and links against `hy4_flash.cu` and `moe_glue.cu` compiled with `-rdc=true`; see `build-tests.sh`.)

`sp_harness` checks the row blocking only: the real collective's sum order (NCCL reduce-scatter vs all-reduce) is
outside it, which is why `TF_HY4_SEQ_PARALLEL` is listed as a numerics change, not bit-exact.

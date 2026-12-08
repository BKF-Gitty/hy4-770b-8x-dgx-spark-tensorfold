# What patch 0002 changes, and why

Patch `0002-hy4-tp8-8x-spark.patch` sits on top of TensorFold `3da0ab5b3` (hy4-flash) plus spn259's patch `0001`
(the Hy4 port written for TP4, which runs at TP8 unchanged). Everything below was measured on 8x DGX Spark (GB10) at
TP8, single stream, temperature 0, thinking off unless noted, with the prompts in `scripts/bench.py`. Speeds are
decode tokens/s from rank 0's log. "ms/round" is decode time divided by drafting rounds: it is the steadier number,
because prose tokens per round wander between runs (1.7 to 1.9 on the same build).

Most changes sit behind their own `TF_HY4_*` switch. All switches default off, so the default path matches
upstream + 0001 except for the few always-on changes listed first. Rank 0's value of every switch wins at
startup, and a malformed value on any rank stops all ranks together. Full numbers are in [RESULTS.md](RESULTS.md).

**Exactness** below means: *bit-exact*, the target model's output bytes are unchanged; *lossless*, it only changes
what the drafter proposes, and every draft is still verified by the target, so greedy output can differ only through
the verify-width effect described in the README; *numerics change*, results differ at the BF16-rounding level.

## Always on (no switch)

| change | what and why | measured effect | exactness |
|---|---|---|---|
| Hyper-connection kernels | `tf_hy4_hc_pre/post/head` used one CTA per row (7 of 48 SMs at decode) and every CTA re-read the 768 KiB mixing matrix. They are rewritten as vectorized, split, grid-wide kernels. | code 29.0 -> 29.0, prose 12.5 -> 13.2, json 27.0 -> 27.8; prefill 688 -> 700 tok/s | hc_post bit-exact; hc_pre/hc_head within 1 BF16 ULP (FP32 summation order) |
| BF16 tensor-parallel sums | Every partial being summed (attention o_proj, dense MLP, MoE, drafter FFN) was already BF16. The engine widened it to FP32, all-reduced it, and cast it straight back. It now sums in BF16, with fused BF16 add and cast kernels. | code 29.0 -> 33.8, prefill 700 -> 820 (8K), 508 -> 578 (60K) | numerics change. Quality 6/6 held. With `TF_HY4_ROCE8=1`, small sums use a strict rank-order FP32 sum with one BF16 rounding |
| Configurable draft count | `pub const drafts = 6` becomes `TF_HY4_DRAFTS` (default 6, as upstream). | see the draft-count table in RESULTS | default unchanged |
| Prefill scratch growth | The step scratch arena (`Model.take`) only walks forward through its blocks and never frees them, because captured graphs point into them. The indexer's score rows grow by one 2,048-row chunk each prompt pass, so every pass outgrew the existing blocks and stranded them: wasted memory grew with the square of the prompt length. A new block is now at least twice the largest one. | scratch after a 118K prompt: ~27 GiB -> 3.75 GiB; 128K context fits with 41 GiB free per node | bit-exact (allocation only) |
| Drafter crash at the 2,048-token crossing | DFly's draft layers share the target's attention code. Once a draft step's keys outgrew the indexer's top-k (2,048), a draft layer took the DSA-indexed path, although it has no indexer, and read the indexer's step scratch (`shared_tok` / `shared_cnt`): the last target step's lists, since overwritten by the drafter's own buffers. The result was `CUDA_ERROR_ILLEGAL_ADDRESS` and a dead engine; any request that started under 2,048 tokens and generated past it could hit it (in practice around 2,042-2,048). Draft layers now carry a `draft` flag and attend causally over all keys instead. | no more crash; `scripts/cross2048.py` passes; draft acceptance past 2,048 unchanged | the target model's output is unchanged; drafts are verified as before |
| Review fixes | (1) DFly graph replays no longer overwrite the target step's `hn` / `local`. (2) A malformed switch fails every rank together, not just one. (3) FP8 activation quantizer: a near-zero row max no longer makes NaN codes. (4) An FP8 activation cache keyed on a raw device pointer was removed (it could serve stale data). (5) An alignment check was added on the float4 path of `rank_sum`. | correctness | (1), (3) and (4) fix wrong results; the others change nothing measurable |
| Drafter key-list order | `tf_hy4_dfly_tokens` builds each draft row's key list from the target's indexer snapshot. It took slots with `atomicAdd`, so the keys landed in a different order on every run, and the drafter's attention summed them in that order. It now compacts with a warp ballot and a block prefix, in snapshot order. | removes one source of run-to-run differences past 2,048 tokens (another remains; see the README) | drafts only: lossless; `tests/test_dfly_tokens.cu` (1,200/1,200; the old kernel failed 40 of 60) |

## Behind switches, in the order they were added

### `TF_HY4_ROCE8=1`: small sums over RoCE writes on all 8 ranks
- **What:** TensorFold's one-shot RDMA all-gather (`roce.zig`) carried sums at world 2 only. It now also carries
  every sum of 512 KiB or less at world 8, FP32 and BF16. That covers every decode sum: 166 per round, about 172 KB
  each at 7 rows. Each rank gathers all shards, then sums them in rank order 0..7 in FP32. It also picks both
  ConnectX-7 rails on a Spark and prefers a routable IPv4 GID. `=ref` runs the same sum over an NCCL all-gather, as
  a reference to compare against. Large prefill sums stay on NCCL.
- **Why:** in the profile, NCCL ring all-reduce took 39.6 ms of a 154 ms round. With 8 ranks a ring makes 14
  sequential hops; the switch puts all 8 nodes one hop apart.
- **Effect:** about 10 to 15 ms/round (code 141 ms vs ~150 ms). Most of the remaining gather time turned out to be
  **straggler wait**: ranks idling until the busiest rank's experts finish. That led to `TF_HY4_MOE_TP`.
- **Exactness:** deterministic and identical on every rank (rank-order sum). Not bit-equal to NCCL's ring order.
- **Needs:** every pair of nodes reachable in one hop (a switch; rings are rejected and fall back to NCCL).

### `TF_HY4_DRAFTS=auto`: adaptive draft depth per round
- **What:** the DFly2 checkpoint ships a trained `confidence_head.proj` that the engine ignored. DFly runs in two
  stages: a block-parallel 5-layer pass, then a sequential loop of correction + lm_head per draft. The confidence
  head runs between the two (a 2 us kernel). Rank 0 then picks k from {1, 2, 4, 6} to maximize expected
  tokens / T(k), where T(k) = t0 + slope * k is a fixed, calibrated round-cost model (`TF_HY4_ROW_COST_MS`,
  default `102.5,9.62`). A scalar logit offset is calibrated online from observed acceptance. Without the head, or
  with `TF_HY4_DRAFTS_CONF=0`, it falls back to a censored-geometric EWMA. Each verify width (2, 3, 5, 7) gets its
  own CUDA graph.
- **Why:** no fixed count serves both workloads. Code wants 6 drafts (29.0 tok/s vs 22.0 at 2); prose wants 2
  (15.2 vs 12.5 at 6).
- **Effect** (on the hc build): prose 13.2 -> 17.3, code 29.0 -> 30.6; prose round 112.6 ms vs 137 ms for code.
- **Exactness:** lossless. The cost model is fixed, not timed live, so the same build and switches repeat exactly.
- Retuning `TF_HY4_ROW_COST_MS` later (70,9.1 / 55,7.5 / 47,5) made no measurable difference.

### `TF_HY4_PREFILL_V2=1`: prefill kernels
- **What:** tiled FlashMLA-style prompt attention, 128x128 W8A16 tensor-core prompt projections, and a
  tensor-core DSA indexer scoring kernel. `=2` adds W8A8 FP8 tensor-core projections.
- **Why:** the 2048-row prompt chunks were bound by scalar attention and indexer kernels and small GEMM tiles.
- **Effect** (on top of BF16 sums, RoCE8 and adaptive drafts): 8K cold prefill 820 -> 1,177 tok/s, 60K 578 -> 1,045.
  `=2` gave 1,223 / 1,080 but was not adopted (FP8 activations; the gain was small).
- **Exactness:** numerics change (BF16 noise level).

### `TF_HY4_SHARED_SPLIT=auto`: split-K for the shared expert and dense MLP gate-up
- **What:** at decode, the shared expert's gate-up (one expert, K = 6144) ran as a 192-step dependent chain per
  warp: latency-bound, not starved for SMs (`TF_NVFP4_DECODE_WARPS=1` changed nothing). It is now cut into K slices
  that run in parallel, then summed in fixed order with the same SwiGLU epilogue.
- **Effect:** code round 126.5 -> 113.8 ms, prose 98.1 -> 87.9; code 34.2 -> 36.4, prose 18.7 -> 20.9.
- **Exactness:** numerics change (FP32 reassociation of the K sum); deterministic, no atomics.

### `TF_HY4_MOE_TP=1`: tensor-parallel routed experts (needs resharded weights)
- **What:** with expert parallelism each rank holds 32 whole experts, and each layer waits for the rank that drew
  the most of the 8 active experts. Now every rank holds a 1/8 slice (of moe_intermediate) of all 256 experts, with
  an adaptive split-K kernel for the slices. The checkpoint must be resharded once with
  `weights/reshard_moe_tp.py`. Modes: `auto`/`1`, `nosplit`, or a fixed split from {2, 4, 6, 8, 12}.
- **Why:** an expert-pick log over 984 verify passes showed 24.6 distinct experts per MoE layer per round, a mean of
  3.07 per rank but a maximum of 5.56. That is about 192 extra expert-loads per round on the critical path, or
  about 18 ms. Rank shares were uniform (12.2-12.8%), so re-balancing would not help. Slicing removes the straggler.
- **Effect:** code 36.4 -> 42.8, prose 20.9 -> 26.4, json 35.3 -> 42.0; round 113.8 -> 97.9 ms (code);
  prefill 1,243 / 1,099 tok/s.
- **Exactness:** numerics change (each expert's down projection is summed across ranks).
- An earlier attempt, routed split-K on the EP layout (`TF_HY4_ROUTED_SPLIT`), gave only 2.5 to 4 ms/round and is
  not in this patch.

### `TF_HY4_ATTN_PROJ=1`: small-M tensor-core attention projections
- **What:** the attention projections for 1 to 8 rows ran through the generic qmmf lane kernel with a 16-row tile.
  New FP8 tensor-core kernels over the same FP8 weights, launched in the weight's own K slices, plus fused q/kv
  post-norms. `=2` (`shard`) also shards the replicated q_a / kv_a projections and all-gathers the results (needs
  `TF_HY4_ROCE8=1`): every rank had read the full q_a / kv_a weights (~16 MB per layer).
- **Effect:** about 5.5 ms/round; width-1 step 67.4 -> 62.8 ms. On the MoE-TP build: code 42.5 -> 44.2. `=2`, measured
  together with `TF_HY4_DECODE_INDEX`, is in that section.
- **Exactness:** **bit-exact.** All 10 bench output hashes matched with the switch on and off; the harness checks
  every output byte (`tests/test_attn_proj.cu`).

### `TF_HY4_FAST_ROUND=2`: drafter fixed costs
- **What:** the drafter's two big BF16 matrices (`eh_proj`, `hidden_correction`) were replicated in full on every
  rank; they are now sharded. Draft-head all-gathers are padded to 16 bytes. Round control calls are folded: the
  duplicate keep message is gone and uploads are async. `=2` also runs the drafter MLPs in FP8.
- **Effect:** about 14 ms/round on code (95.1 -> 81.0 ms), more than estimated. Code 44.1 -> 51.1, json 43.1 -> 50.7.
- **Exactness:** lossless (drafter only). The 6 quality outputs were identical across 0/1/2.

### `TF_HY4_GLUE=all`: decode glue kernels
- **What:** five parts, by bit. `hc` (0x02) fuses hyper-connection pre with RMSNorm. `memsets` (0x04) removes
  zero-fills that the next kernel overwrites anyway. `overlap` (0x08) runs the shared expert on a side stream,
  joined before the sum. `mla_glue` (0x10) fuses RoPE with the KV put and vectorizes absorb / expand. `mla` (0x01) is
  split-KV decode attention. `1`/`auto` turns on the four bit-exact parts (0x1e); `all` adds split-KV MLA (0x1f).
- **Effect:** auto: code 50.4 -> 52.3 (79.2 ms/round). all: code 55.6, prose 32.7, json 54.0 (78.8 / 57.1 ms).
- **Exactness:** auto parts are **bit-exact** (477 harness checks, `tests/test_glue.cu`). Split-KV MLA is
  **width-invariant** (a token's bits do not depend on how many rows share its verify pass) but not bit-equal to
  the old MLA. The first version did depend on width; review caught it, and the fix is in the harness.

### `TF_HY4_ROCE_FAST=3`: faster all-gathers
- **What:** bit 0 gives one pinned proxy thread per rail (CPUs from `TF_HY4_ROCE_CPUS`, or chosen from the
  process's allowed set), a conflict-free cyclic peer order, prebuilt work requests, selective signaling, and inline
  small writes. Bit 1 is one kernel that waits for the data and does the rank-order sum (plus the add or
  hyper-connection post where the call site has one), replacing gather + sum + epilogue.
- **Effect:** about 2.5 ms/round. Code 55.5 -> 57.4, prose 32.9 -> 34.2 (76.2 / 54.7 ms/round).
- **Exactness:** **bit-exact**: code/prose/json outputs had identical hashes across 0/1/3, and the GPU harness ran
  1,540 checks with 0 failures (`tests/test_roce_fast.cu`).

### `TF_HY4_INDEX_SPLIT=1`: the DSA indexer's rows split across ranks (prefill)
- **What:** in a prompt step of 64+ rows, rank r scores and selects top-2048 for rows `r*per .. r*per+per-1`
  (`per = ceil(n / 8)`), at its own device position, into a padded `8 * per` list buffer. One in-place NCCL
  all-gather then gives every rank the full lists. The 21 full indexer layers split; the shared layers reuse the
  gathered lists as before.
- **Why:** the indexer ran replicated on all 8 ranks, and its cost grows with depth: an nsys profile of a deep
  prefill put the scores and select at the top of the kernel list.
- **Effect** (with `FAST_SELECT`): 60K 1,102 -> 1,229 tok/s, 118K 957 -> 1,199.
- **Exactness:** **bit-exact**. `tests/test_index_split.cu` compares every byte of the lists and scores, block by
  block, against the whole-step path (odd block widths, short and empty last blocks, both scoring kernels).

### `TF_HY4_FAST_SELECT=1`: radix top-k select
- **What:** `tf_hy4_dsa_select_fast` finds each row's top 2,048 keys with a radix select over order-preserving keys
  in one read of the scores, then writes them in ascending index order, matching the old kernel's contract (NaN
  lowest, -0.0 below +0.0, ties to the lower index).
- **Effect:** 4.7-4.9x faster at 64K-128K keys; 0.5-0.7x below ~16K keys, which costs tenths of a ms.
- **Exactness:** **bit-exact**: `tests/test_dsa_select.cu` checks every byte of every row against the old kernel and
  sampled rows against a host reference, on random, tie-heavy, monotonic and recency-shaped scores.

### `TF_HY4_SEQ_PARALLEL=1`: sequence-parallel prefill sums
- **What:** in prompt steps of 1,024+ rows, each layer's attention and MoE sum becomes a reduce-scatter. Each rank
  then runs hc_post, hc_pre and the norm on its own `ceil(n / 8)` rows, and one all-gather rebuilds the full
  activations before the next layer's projections. The last pass broadcasts only the final row (it needs one row).
- **Why:** after the indexer split, the hyper-connection math (4 streams per row) and the full all-reduces were
  the largest replicated prefill work left.
- **Effect:** 8K 1,266 -> 1,480, 60K 1,229 -> 1,421, 118K 1,199 -> 1,388 tok/s.
- **Exactness:** **numerics change**: NCCL's reduce-scatter adds partials in a different order than its all-reduce.
  The row blocking itself is bit-exact (`tests/sp_harness.cu`, which uses one fixed sum order for both paths).
  Quality 6/6, needles 3/3, the 2,048 regression and the soak all passed.

### `TF_HY4_COMBINE_FIX=1`: folded MoE combine (prefill)
- **What:** the prompt MoE ran the shared expert through a one-expert "combine" (a copy) and then a separate add.
  The copy is skipped and the add is folded into the routed combine kernel.
- **Effect:** 8K 1,480 -> 1,519, 60K 1,421 -> 1,455, 118K 1,388 -> 1,411 tok/s.
- **Exactness:** **bit-exact** (`tests/sp_harness.cu`: 0 mismatches; the skipped copy differs only in the sign of
  zeros, which the add erases).

### `TF_HY4_DECODE_INDEX=1`: tensor-core indexer scores at decode
- **What:** `index.zig` used the 8-row tensor-core scorer (`tf_hy4_dsa_scores_v2`) only for steps of 8+ rows.
  Decode and verify steps (1-7 rows) ran `tf_hy4_dsa_scores`, one CTA per row, which re-reads every key for every
  row. The switch sends steps of 1+ rows to the v2 kernel.
- **Why:** nsys at 118K of context: the v1 scorer took 13.3 ms of an ~100 ms code round (6.2 ms for prose), the
  largest part of the decode slowdown at depth.
- **Effect** (with `TF_HY4_ATTN_PROJ=2`, `scripts/decab.py`): ms/round short code 73.8 -> 70.9, prose 55.1 -> 51.8;
  at 118K, code 97.8 -> 85.7, prose 66.3 -> 62.4. The kernel alone: 719 -> 157 us at 118K keys x 7 rows.
- **Exactness:** **bit-exact**: `tests/test_dsa_decode_v2.cu` checks every byte of the scores at 1-8 rows against
  v1 (288 checks), and short-prompt output hashes matched.

### `TF_HY4_SELECT_SPLIT=1`: few-row top-k select over many CTAs
- **What:** at decode the top-2,048 select ran one CTA per row, so a 1-7-row step used at most 7 of 48 SMs to read
  up to 3.3 MB of scores. The new path splits each row's keys into up to 48 chunks: per-chunk 11-bit histograms,
  one resolve pass that picks the threshold bucket, then either a direct scatter, a small candidate extraction, or
  two more radix passes for heavy ties. Ties are handed out by chunk and index, so the lists match the old
  kernel's contract exactly. Used for 1-16 rows at 8K+ keys; other shapes keep `TF_HY4_FAST_SELECT`.
- **Effect:** 121 -> 62 us per launch at 118K keys x 7 rows (Neon's analytical estimate was 5x; measured 2x). On the
  cluster: 118K code 86.1 -> 84.4, prose 62.1 -> 59.1 ms/round; short prompts unchanged.
- **Exactness:** **bit-exact**: `tests/test_dsa_select_split.cu` (398 checks against `tf_hy4_dsa_select_fast` and
  a host reference, with poisoned scratch and CUDA graph replay); short-prompt output hashes matched.

### `TF_HY4_DRAFT_HEAD=1`: FP8 lm_head for draft tokens only
- **What:** at load, each rank quantizes its lm_head shard (15,104 x 6,144) to FP8 E4M3 with one scale per row
  (+89 MiB per rank). The drafter's token proposals use it; the target's verify keeps the BF16 head.
- **Why:** each draft step read the 186 MB BF16 shard (~0.76 ms), about 4.6 ms of a code round.
- **Effect:** 0.758 -> 0.383 ms per call. On the cluster: short code 70.9 -> 68.0, prose 51.9 -> 50.2 ms/round; 118K
  code 86.1 -> 81.8; acceptance unchanged within noise (code 452 -> 453 of ~880 drafts).
- **Exactness:** **lossless**: it only changes what the drafter proposes (98.4% argmax agreement with BF16 in
  `tests/test_draft_head.cu`, which also checks the quantizer, the GEMV against an FP64 reference, determinism and
  graph replay).

### Rank agreement for the new switches
The prefill and decode switches added from `TF_HY4_INDEX_SPLIT` on share their own startup agreement word (bits 0-6:
`INDEX_SPLIT`, `FAST_SELECT`, `SEQ_PARALLEL`, `COMBINE_FIX`, `DECODE_INDEX`, `SELECT_SPLIT`, `DRAFT_HEAD`; bits
25-31 flag a malformed value), so they cannot collide with the older switches' bits, and rank 0's values win as
before.

## Tried and not included

| idea | result | why not included |
|---|---|---|
| FP8 lm_head (`TF_HY4_HEAD_FP8`) | kernel 0.79 -> 0.39 ms (2x), round only ~1 ms faster | not lossless: greedy output changed on 3 of 10 prompts (harness argmax agreement 98.4%). Adopted later for draft tokens only, where it is lossless (`TF_HY4_DRAFT_HEAD`). Harness kept in `tests/test_head_fp8.cu` |
| Width-1 "k=0" steps on low-confidence rounds | not adopted | a width-1 step cost 67 ms then (49.5 ms later), about 3/4 of a prose drafting round (88 ms), and that path is not CUDA-graphed |
| Routed split-K / TP experts on the EP layout (`TF_HY4_ROUTED_SPLIT`, `TF_HY4_ROUTED_TP`) | 2.5-4 ms/round; TP variant matched MOE_TP on decode | superseded by `TF_HY4_MOE_TP` (better prefill) |
| `TF_NVFP4_DECODE_WARPS=1` | no change (126.5 ms) | the shared gate-up was latency-bound; fixed by split-K instead |
| Retuned round-cost model | no measurable change | default kept |
| DFly snapshot of the full indexer layers (a fix variant for the 2,048 crash that let drafts use the indexed path) | no acceptance gain over the simple fix | more code and memory for nothing |

## How each change was made

From the shared-expert split onward, every change went through this pipeline and was adopted only after every
step passed. The earlier ones (hyper-connection kernels, BF16 sums, RoCE8, adaptive drafts, prefill V2) were
A/B-tested on the cluster first and reviewed afterwards; that review produced the "review fixes" above.

1. **Gemini** wrote the patch and a design note, working from nsys traces and the source.
2. **Claude** reviewed it against the tree, fixed what was wrong, and wrote a harness. The harness compiles the real
   patched kernels and compares them byte for byte with the old ones (or with a stated tolerance).
3. The harness ran on a GB10 GPU.
4. Cluster A/B on all 8 nodes: quality check (6/6), the speed prompts, and output hashes across switch settings.
5. 30-minute mixed soak with the memory guards on, before the build was promoted.

Real bugs the reviews caught:
- the first resharder took hosts from the command line with no allowlist, so it could have written to the wrong
  machines. It also needed numpy (not installed) and assumed every node could ssh to every other. It was
  rewritten (stdlib only, hosts only from config, hub relay, source read-only, new files only);
- a bit collision in the startup agreement word between two switches;
- split-KV MLA whose output depended on verify width, and which `GLUE=1` turned on by default;
- a send-queue overflow under selective signaling at world 2 and 4, plus a CPU-pinning edge case (both in `ROCE_FAST`);
- the DFly graph replay clobbering the target's hidden state, a NaN from the FP8 activation quantizer, and a stale
  pointer-keyed cache;
- undefined behaviour on a malformed agreement word (`ATTN_PROJ`);
- the 2,048-token drafter crash (first blamed on the loop guard; the crash log and a minimal repro showed the
  draft layers reading indexer scratch they never filled).

The reviews were checked as well. One review finding (a RoCE GID-type check) was wrong and was withdrawn. A
community survey's comparison numbers were found to be invented, so they were re-verified against the sources
before anyone relied on them.

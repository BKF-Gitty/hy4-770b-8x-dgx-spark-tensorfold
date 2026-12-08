# Results: every trial

**Setup.** 8x NVIDIA DGX Spark (GB10, sm_121, 128 GB LPDDR5x shared by CPU and GPU, per node), one rank per node. Each node has a
ConnectX-7 with two 200G RoCEv2 ports, and all 8 are on one switch. NCCL 2.31.2 on the host. TP8, `--parallel 1`
(single stream), 64K context (66,048-token cache; section 12 uses 128K), attention weights FP8 on load (`TF_HY4_FP8=1`), routed and shared
experts ModelOpt NVFP4, drafter BF16.

**Method.** `scripts/bench.py` (driven by `scripts/trial.sh`), temperature 0:
- *quality*: 6 short factual questions, scored as exact answers;
- *speed*: code, prose and JSON prompts with thinking off and `max_tokens` 700, plus one thinking-high prompt
  (`max_tokens` 1500);
- *prefill*: cold prompts of ~8K and ~60K random tokens.

Decode tok/s, rounds and timings come from rank 0's own per-request log line, so they exclude prefill and HTTP.
Every row below scored quality 6/6. "ms/round" = decode time / drafting rounds (`scripts/roundms.py`).

Builds are cumulative and named as in the trial logs:
- **cand** = drafts + hc + BF16 sums + RoCE8 + adaptive drafts + prefill V2 + shared split + review fixes;
- **stack2** = cand + MOE_TP + ATTN_PROJ;
- **stack3** = stack2 + FAST_ROUND;
- **stack4** = stack3 + GLUE;
- **stack5** = stack4 + ROCE_FAST;
- **stk6** = stack5 + prefill scratch fix (section 12); **stk7** = stk6 + the 2,048-crossing drafter fix;
  **stk8** = stk7 + INDEX_SPLIT + FAST_SELECT; **stk9** = stk8 + SEQ_PARALLEL + COMBINE_FIX;
- **stk10** = stk9 + DECODE_INDEX + `ATTN_PROJ=2`; **stk11** = stk10 + the drafter key-order fix;
  **stk12** = stk11 + SELECT_SPLIT + DRAFT_HEAD (section 14). Patch 0002 is stk12.

## 1. Starting point (upstream + 0001, 2026-12-06)

| workload | tok/s | tokens/round | ms/round | drafts accepted |
|---|---|---|---|---|
| code | 28.5 | 4.3 | 155 | 544/884 |
| json | 26.9 | | | 531/998 |
| prose | 12.5-14 | 2.1 | 154 | 231/1206 |
| thinking high | 24.2 | 3.8 | 155 | 556/1188 |

Drafts fixed at 6, verify width 7. Cold prefill 8K in 11.7 s (688 tok/s), 60K in 118 s (507 tok/s). 62 GiB of
weights per rank, ~35 GiB free at 60K.

Where a 154 ms round went (nsys, rank 0, per round):
- NVFP4 expert kernels 46.5 ms;
- NCCL ring all-reduce 39.6 ms (166 calls at ~239 us, 172 KB each);
- small qmmf GEMMs 38.8 ms;
- hyper-connection pre/post 12 ms (156 calls);
- everything else ~13 ms.

The host was not a bottleneck: the GPU was busy 12.07 s of 12.2 s.

Reference point on the same hardware class: GLM-5.3 (753B, ~40B active), 8x GB10 TP8 on TensorFold, published by
ciprianveg/gb10-tensorfold. It runs 45-50 ms rounds, with code 55.9 / prose 43.9 tok/s and prefill ~1,440 tok/s.

## 2. Draft count (fixed, `TF_HY4_DRAFTS`)

| drafts | code | prose | json | think-high |
|---|---|---|---|---|
| 6 | 29.0 (544/899) | 12.5 (311/1856) | 27.0 | 24.2 |
| 4 | 26.8 (517/717) | 14.0 (294/1269) | 25.4 | 21.2 |
| 3 | 25.5 (489/625) | 14.1 (293/1008) | 22.3 | 21.5 |
| 2 | 22.0 (436/523) | 15.2 (284/682) | 21.2 | 19.4 |

Code wants deep drafts and prose wants shallow ones, so no fixed count serves both. That is why `TF_HY4_DRAFTS=auto`
exists.

## 3. First variants (drafts=6 unless noted)

| variant | code | prose | json | think | 8K prefill | 60K prefill | ms/round code / prose |
|---|---|---|---|---|---|---|---|
| base (drafts configurable) | 29.0 | 12.5 | 27.0 | 24.2 | 688 | 507 | ~160 (est.) |
| + hc kernels | 29.0 | 13.2 | 27.8 | 24.7 | 700 | 508 | ~150 (est.) |
| + hc + BF16 sums | 33.8 | 13.2 | 28.4 | 25.4 | 820 | 578 | |
| + hc + RoCE8 | 31.8 | 14.1 | 30.4 | 22.8 | | | 141.0 / 139.9 |
| + hc + adaptive drafts (confidence head + calibration) | 30.6 | 17.3 | 29.8 | 25.4 | | | 137.0 / 112.6 |
| combined (BF16 + RoCE8 + adaptive + prefill V2), `ROCE8=1 DRAFTS=auto PREFILL_V2=1` | 34.2 | 18.7 | 30.9 | 27.5 | 1,177 | 1,045 | 126.4 / 97.5 |
| combined, `PREFILL_V2=2` | | | | | 1,223 | 1,080 | |
| combined, `TF_NVFP4_DECODE_WARPS=1` | | | | | | | 126.5 / - |

RoCE8 saved only 10-15 ms/round against 39.6 ms of NCCL GPU time. Most of the gather time was waiting for the
slowest rank.

## 4. cand and the expert-parallel straggler

| build / switches | code | prose | json | think | ms/round code / prose | prefill 8K / 60K |
|---|---|---|---|---|---|---|
| cand, `SHARED_SPLIT=0` | | | | | 126.5 / 98.1 | |
| cand, `SHARED_SPLIT=auto` | 36.4 | 20.9 | 35.3 | 30.7 | 113.8 / 87.9 | 1,181 / 1,010 |
| cand, `--no-drafts` (one token a step) | 14.8 tok/s for any prompt (67.4 ms per step) | | | | | |

From an expert-pick log over 984 verify passes, per MoE layer per round:
- 24.6 distinct experts active;
- 3.07 per rank on average, but 5.56 on the busiest rank;
- so about 192 extra expert-loads per round on the critical path, ~18 ms at ~94 us each (an estimate).

Rank shares were uniform (12.2-12.8%), so re-balancing would gain under 1 ms; slicing the experts removes the wait.

Where a 108.6 ms cand round went (nsys, drafting on, graphed, per round):
- RoCE gather 25.8 ms, mostly straggler wait (median 73 us a call);
- routed gate-up 19.8 ms and expert down 10.1 ms;
- attention projections 15.1 + 5.0 ms;
- BF16 lm_head 9.4 ms.

With drafting off the path is not CUDA-graphed: 2,724 kernel launches and 698 memsets per step.

## 5. FP8 lm_head (not adopted)

| `TF_HY4_HEAD_FP8` | code | prose | json | think | ms/round code / prose |
|---|---|---|---|---|---|
| 0 | 36.5 | 21.0 | 35.3 | 30.9 | 115.0 / 87.4 |
| 1 | 38.7 | 21.4 | 37.0 | 31.6 | 113.9 / 86.8 |

The kernel ran 0.79 -> 0.39 ms per call (236 GB/s). End to end that was ~1 ms/round; most of the code gain came from
a different trajectory (4.19 -> 4.40 tokens/round). It is not lossless: greedy output differed on 3 of 10 prompts,
and harness argmax agreement was 98.4% (max logit error 1.63).

## 6. Routed split-K on the EP layout (not adopted; superseded)

| `TF_HY4_ROUTED_SPLIT` | code | prose | json | think | ms/round code / prose |
|---|---|---|---|---|---|
| 0 | 36.3 | 21.0 | 34.9 | 30.1 | 115.5 / 87.6 |
| auto | 36.9 | 21.1 | 35.8 | 32.7 | 113.0 / 83.7 |
| 4 | 37.4 | 21.1 | 34.7 | 32.2 | 114.9 / 83.8 |

`--no-drafts` with `auto`: 64.3 ms/step (was 67.4).

## 7. Tensor-parallel routed experts (resharded weights)

Resharding took 357 s for all 8 nodes. Sources were untouched; the non-expert files were symlinked
(`--common symlink`).

| build / switches | code | prose | json | think | ms/round code / prose | width-1 | prefill 8K / 60K |
|---|---|---|---|---|---|---|---|
| routed-split build, `ROUTED_TP=1 ROUTED_SPLIT=auto` | 42.7 | 24.0 | 39.8 | 36.2 | 97.6 / 71.4 | 53.6 ms | 1,081 / 763 (\*) |
| same, `ROUTED_SPLIT=0` | 43.0 | 23.9 | 40.7 | 36.0 | 101.8 / 75.8 | | |
| **cand + MOE_TP**, `MOE_TP=1` | 42.8 | 26.4 | 42.0 | 37.3 | 97.9 / 73.4 | | 1,243 / 1,099 |

(\*) The run came right after the reshard, with a cold page cache. A later run of the same layout measured 1,178 / 1,042.

## 8. Attention projections (`TF_HY4_ATTN_PROJ`, EP layout)

| `ATTN_PROJ` | code | prose | json | think | ms/round code / prose | width-1 | prefill 8K / 60K |
|---|---|---|---|---|---|---|---|
| 0 | 36.6 | 20.5 | 34.8 | 29.8 | 115.9 / 89.7 | 67.4 ms (cand) | |
| 1 | 37.9 | 21.9 | 36.7 | 31.7 | 110.6 / 83.9 | 62.8 ms | 1,179 / 1,046 |

All 10 output hashes were identical between 0 and 1 (bit-exact).

## 9. Stacks

| build / switches | code | prose | json | think | ms/round code / prose | width-1 | prefill 8K / 60K |
|---|---|---|---|---|---|---|---|
| routed-split + ATTN_PROJ, EP | 38.8 | 22.4 | 37.6 | 34.3 | 107.3 / 79.9 | | 1,182 / 1,032 |
| routed-split + ATTN_PROJ, ROUTED_TP | 45.3 | 25.8 | 42.6 | 38.1 | 92.0 / 66.5 | | 1,178 / 1,042 |
| **stack2** `MOE_TP=1 ATTN_PROJ=1` | 44.2 | 26.9 | 41.9 | 38.1 | 94.9 / 66.3 | 49.5 ms | 1,247 / 1,102 |
| stack2, `ATTN_PROJ=0` | 42.5 | 26.2 | 41.7 | 36.9 | 98.5 / 73.7 | | |
| stack2, `ROW_COST_MS=70,9.1` | 45.5 | 27.9 | 42.8 | 40.5 | 90.4 / 66.5 | | |
| stack2, `ROW_COST_MS=55,7.5` | 43.9 | 27.4 | 42.9 | 39.5 | 90.5 / 66.1 | | |
| stack3, `FAST_ROUND=0` | 44.1 | 27.1 | 43.1 | 39.1 | 95.1 / 68.0 | | |
| stack3, `FAST_ROUND=1` | 50.3 | 28.5 | 48.5 | 43.7 | 83.8 / 62.4 | | |
| **stack3**, `FAST_ROUND=2` | 51.1 | 29.2 | 50.7 | 44.8 | 81.0 / 60.1 | | |
| stack4, `GLUE=0` | 50.4 | 31.8 | 49.9 | 44.3 | 82.2 / 62.0 | | |
| stack4, `GLUE=auto` (bit-exact parts) | 52.3 | 31.7 | 52.7 | 44.8 | 79.2 / 59.1 | | **1,254** / 1,043 |
| **stack4**, `GLUE=all` | 55.6 | 32.7 | 54.0 | 44.9 | 78.8 / 57.1 | | |
| stack4 `GLUE=all`, `ROW_COST_MS=47,5` | 55.1 | 33.3 | | | | | |
| stack5, `ROCE_FAST=0` | 55.5 | 32.9 | 53.9 | 42.5 | 78.9 / 56.8 | | |
| stack5, `ROCE_FAST=1` | 55.6 | 33.1 | 54.2 | 44.5 | 78.7 / 56.4 | | |
| **stack5**, `ROCE_FAST=3` (**final**) | **57.4** | **34.2** | **56.1** | **46.1** | **76.2 / 54.7** | | |

Final build, per request:

| workload | tokens | drafts accepted | rounds | tokens/round | ms/round |
|---|---|---|---|---|---|
| code | 700 | 539/956 | 160 | 4.38 | 76.2 |
| prose | 665 | 308/2136 | 356 | 1.87 | 54.7 |
| json | 700 | 532/989 | 167 | 4.19 | 74.7 |
| think-high | 959 | 661/1729 | 297 | 3.23 | 70.0 |

Output hashes:
- across `FAST_ROUND=0/1/2` the 6 quality outputs were identical. The 4 long speed generations differed whenever the
  drafter's choices differed: the target is not batch-invariant across verify widths, and this predates this work.
- across `GLUE` modes the quality outputs were identical.
- across `ROCE_FAST=0/1/3` the code, prose and JSON outputs were identical.
- reruns of the same build and switches were deterministic.

Prefill was measured on stack4 (`GLUE=auto`). Stack5 changes only the decode-size gathers; its soak's 60K requests
took 54.4-54.6 s (about 1,100 tok/s).

## 10. Soaks (30 minutes, mixed, memory guards on)

Mix: code, prose, a tool call (`tool_choice=auto`) and thinking-high, in rotation, plus a ~60K-token cold prompt
every 10 minutes (`scripts/soak.py`). The published `soak.py` names a different city in its tool prompt than the
measured run did.

| build | requests | errors | duration | min MemAvailable, any node | code | prose | tool | think | 60K prefill |
|---|---|---|---|---|---|---|---|---|---|
| stack4 `GLUE=all` | 135 | 0 | 1,805 s | 25 GiB | 55.1 (n=33) | 33.8 | 70.3 | 45.0 | 73 s first, then 55 s |
| stack5 `ROCE_FAST=3` | 147 | 0 | 1,811 s | 32 GiB | 57.8 (n=36) | 35.1 (n=36) | 73.0 (n=36) | 47.1 (n=36) | 72.1 s first, then 54.6 / 54.4 s |
| stk9, 128K context, 16K thinking budget | 147 | 0 | 1,809 s | 43 GiB | 57.9 (n=36) | 35.4 (n=36) | 72.9 (n=36) | 47.5 (n=36) | 63.6 s first, then 41.7 / 41.4 s |
| stk10 | 157 | 0 | 1,810 s | 43 GiB | 60.0 | 37.1 | 75.9 | 49.4 | |
| stk12 | 165 | 0 | 1,804 s | 42 GiB | 62.9 (n=41) | 37.9 (n=41) | 68.5 (n=40) | 53.6 (n=40) | 41.7 / 42.2 / 42.0 s |

The guard raised no alerts in any soak. stk12's tool replies were 29 tokens against stk10's 16 (the model's output
changed with the drafts), so its lower tool tok/s is reply length, not speed: 29 tokens in 1.1 s against 16 in 0.9 s. During the stack4 soak, a stack5 build ran on the hub at the same time.
At idle while serving stack5, every node had 33-34 GiB available.

## 11. GPU harnesses (on GB10)

| harness | result |
|---|---|
| `test_attn_proj` | PASS: every comparison bit-exact, rows 1..8 |
| `test_glue` | PASS: 477 checks |
| `test_roce_fast` | 1,540 checks passed, 0 failed |
| `test_head_fp8` | edge cases PASS; argmax agreement vs BF16 126/128 (98.4%) |
| `test_dsa_select` | ALL CHECKS PASSED: every byte vs the old select, sampled rows vs host; nk 8K-131K, k 1-2048, ties, NaN/signed zeros |
| `test_index_split` | ALL CASES PASSED: 28 cases (n 9-2048, short and empty blocks, V1/V2 scores, old/fast select) |
| `sp_harness` | PASS: SP rows n = 1,024 / 1,642 / 2,048, 0 mismatches; folded combine 0 mismatches |
| `test_dsa_decode_v2` | PASS: 288 checks, every byte of v2 scores vs v1 at 1-8 rows; 719 -> 157 us at 118K keys x 7 rows |
| `test_dfly_tokens` | PASS: 1,200/1,200 (contents and order vs host, 20 launches); the old kernel failed 40 of 60 |
| `test_dsa_select_split` | ALL CHECKS PASSED: 398 (rows 1-8, nk 2K-131K, k 1-2048, ties, NaN/signed zeros, poisoned scratch, graph replay) |
| `test_draft_head` | PASS: quantizer bounds, FP8 GEMV vs FP64 reference, argmax agreement 126/128, 10-run + graph determinism; 0.758 -> 0.383 ms |

`test_dsa_select` timings (2,048 rows, k 2,048, median of 9), old select vs radix select:

| keys | old ms | fast ms | speedup |
|---|---|---|---|
| 8,192 | 0.39 | 0.57-0.78 | 0.50-0.68x |
| 32,768 | 2.08 | 1.58-1.67 | 1.25-1.31x |
| 65,536 | 11.4 | 2.52-2.64 | 4.3-4.5x |
| 100,352 | 17.2 | 3.52-3.64 | 4.7-4.9x |
| 131,072 | 22.7 | 4.71-4.75 | 4.8x |

## 12. Long context (128K, prefill scratch fix)

The first 128K launch ran the stack5 binary unchanged. A 118K-token prompt drove every node to 7-9 GiB available,
and the guard stopped the cluster. The cause was the step scratch arena (`Model.take`): it only walks forward and
never frees blocks, while the indexer's score rows grow 16 MiB per 2,048-row prompt pass. So each pass stranded the
blocks before it, and waste grew with the square of the prompt length (~7 GiB at 60K, which is the slow drift in the
soaks above, and ~27 GiB at 118K). New blocks are now at least twice the largest. After the same 118K prompt, the
arena held 4 blocks (256 MiB + 512 MiB + 1 GiB + 2 GiB = 3.75 GiB).

Test (`--context 131072`, recommended switches): a ~118K-token prompt of random filler with three facts planted at
10%, 50% and 90% depth, then two follow-up turns in the same conversation.

| measure | result |
|---|---|
| GPU memory per node after load | 67.64 GiB (61.82 GiB at 64K: ~95 KB per token) |
| cold prefill, 118,064 tokens | 139.7 s (845 tok/s) |
| needle recall | 3/3 |
| follow-up turn, 118,104-token prompt | 118,078 tokens reused, 0.20 s to first token |
| decode at 118K depth | prose 25.3, code 41.5 tok/s |
| MemAvailable after the run, every node | 41-42 GiB |
| short-prompt bench afterwards | quality 6/6; code 55.0, prose 34.5, json 56.4, think 54.9 tok/s (one run each) |

The 30-minute soak at 128K is in section 10 (stk9).

## 13. Prefill A/B at 128K (stk7 -> stk9)

`scripts/prefill-ab.sh`: restart with the binary and switches, one warm-up request, then cold prompts of ~8K and
~60K, a 118K needle test with decode at depth, the 2,048 regression, quality and speed. All rows: needles 3/3,
2,048 regression ALL PASS, quality 6/6, 42-44 GiB available on every node afterwards.

| build + switches | 8K | 60K | 118K (ttft) | prose / code at 118K depth | code | prose | json | think |
|---|---|---|---|---|---|---|---|---|
| stk7 | (cold run, discarded) | 1,102 | 957 (123.4 s) | 24.8 / 44.2 | 53.0 | 34.6 | 56.4 | 55.3 |
| stk8 `INDEX_SPLIT` | (cold run) | 1,223 | 1,186 (99.6 s) | 25.0 / 41.0 | 55.2 | 34.6 | 56.6 | 54.8 |
| stk8 `INDEX_SPLIT` + `FAST_SELECT` | 1,266 | 1,229 | 1,199 (98.6 s) | 27.0 / 45.2 | 53.9 | 34.7 | 55.5 | 44.0 |
| stk9 + `SEQ_PARALLEL` | 1,480 | 1,421 | 1,388 (85.1 s) | 26.4 / 44.8 | 54.0 | 32.9 | 55.3 | 44.0 |
| **stk9 + `COMBINE_FIX` (final)** | **1,519** | **1,455** | **1,411 (83.7 s)** | 24.7 / 45.9 | 56.2 | 34.4 | 54.3 | 45.9 |

Before the warm-up step was added, the 8K prompt was the first request after startup and measured 398-494 tok/s
(graph capture and page cache), so those 8K cells are left out. "think" dropped from ~55 to ~45 tok/s on the
later rows because the model thought ~3x longer on the same prompt (1,235-1,345 tokens instead of ~440), and long
thinking has lower draft acceptance; the decode path is the same.

## 14. Decode at depth (stk9 -> stk12)

`scripts/decab.py`: the same fixed requests on every build: short code / prose / JSON, then follow-ups with ~30K
and ~118K tokens already in context (600 tokens each). ms/round = decode time / rounds. All builds: quality 6/6,
the 2,048 regression ALL PASS, 42+ GiB available on every node.

| build + switches | code | prose | json | 30K code | 30K prose | 118K code | 118K prose |
|---|---|---|---|---|---|---|---|
| stk9 | 73.8 | 55.1 | 74.8 | 85.5 | 63.7 | 97.8 | 66.3 |
| stk10 (`DECODE_INDEX`, `ATTN_PROJ=2`) | 70.9 | 51.9 | 72.0 | 79.6 | 59.2 | 86.1 | 62.1 |
| stk10 + `SELECT_SPLIT` | 70.8 | 52.0 | 72.0 | 80.0 | 57.3 | 84.4 | 59.1 |
| stk10 + `DRAFT_HEAD` | 68.0 | 50.2 | 68.4 | 77.3 | 55.8 | 81.8 | 61.6 |
| **stk12 (both + key-order fix)** | **68.3** | **50.3** | **68.6** | **76.6** | **56.7** | **81.2** | **60.0** |

Short-prompt output hashes were identical for stk9, stk10 and stk10 + `SELECT_SPLIT` (bit-exact changes);
`DRAFT_HEAD` changes the drafts, so its hashes differ (lossless). stk12 bench (`scripts/bench.py`): code 58.6, prose
35.6, JSON 57.9, think 50.1 tok/s; cold prefill 1,500 (8K) / 1,441 (60K) / 1,412 (118K) tok/s; 118K needles 3/3.

**Repeatability at depth.** Pairs of fresh starts with the same request sequence (`scripts/decab.py`'s 30K and 118K
follow-ups, 300 tokens):

| setting | 30K code | 30K prose | 118K code | 118K prose |
|---|---|---|---|---|
| recommended (`DRAFTS=auto`) | differ | differ | differ | differ |
| `HY4_NO_DRAFTS=1` | same | same | same | same |
| `TF_HY4_DRAFTS=6` | same | same | same | same |
| `TF_HY4_SEQ_PARALLEL=0` | differ | differ | differ | differ |
| `TF_HY4_DECODE_INDEX=0` | differ | differ | differ | differ |

So the variation enters through the adaptive draft depth: at a fixed depth the output is identical, but the number
of drafts the drafter proposes still differs slightly between runs, and in `auto` mode that changes the depth
choices and so the verify widths. The key-order race fixed in stk11 was one source; the rest is not found yet.


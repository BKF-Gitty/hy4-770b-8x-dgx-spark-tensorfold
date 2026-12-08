// TF_HY4_SELECT_SPLIT harness: multi-CTA split DSA top-k select (tf_hy4_dsa_select_split_*) against
// tf_hy4_dsa_select_fast (the single-CTA-per-row kernel) and an independent host reference, plus CUDA graph
// capture/replay verification and timings (median of 25).
// One translation unit built from the real, patched source: hy4_flash.cu is #included directly.
//
// Contract (row r of nk fp32 scores at device position pos[0]):
//   eligible keys are 0 .. limit-1 with limit = min(nk, pos[0] + r + 1);
//   limit <= k: tok[r][i] = i for i < limit, cnt[r] = limit, tok[r][limit..k) left untouched;
//   else: the k best keys by (order_key desc, index asc) -- NaN lowest, -0.0 below +0.0 -- written in
//   ascending index order, cnt[r] = k.
// Checks: every byte of tok (0xA5-sentinel-prefilled) and cnt matches tf_hy4_dsa_select_fast on every row,
// with scratch 0xDE-poisoned before every launch (proving zero reliance on pre-zeroed m.buf).
//
// Build: tests/build-tests.sh test_dsa_select_split
// Run:   tests/bin/test_dsa_select_split [--quick]  (exit 0 only if every check passes)

#include "hy4_flash.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK_CUDA(expr)                                                                                        \
  do {                                                                                                          \
    cudaError_t err_ = (expr);                                                                                  \
    if (err_ != cudaSuccess) {                                                                                  \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(2);                                                                                             \
    }                                                                                                           \
  } while (0)

enum class Pattern { RandomTies, HeavyTies, LlmRecency, MonotonicInc, MonotonicDec, ZeroSigns, Specials, AllNaN };

static const char* pattern_name(Pattern p) {
  switch (p) {
    case Pattern::RandomTies: return "random+ties";
    case Pattern::HeavyTies: return "heavy_ties";
    case Pattern::LlmRecency: return "llm_recency";
    case Pattern::MonotonicInc: return "monotonic_inc";
    case Pattern::MonotonicDec: return "monotonic_dec";
    case Pattern::ZeroSigns: return "+0/-0";
    case Pattern::Specials: return "nan/inf/denorm";
    case Pattern::AllNaN: return "all_nan";
  }
  return "?";
}

static __device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__global__ void fill_scores_kernel(float* scores, int64_t rows, int64_t nk, int pos0, Pattern pat, uint32_t seed) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * nk) return;
  const int64_t r = idx / nk, c = idx - r * nk;
  const uint32_t h = hash_u32(static_cast<uint32_t>(r * 1315423911ULL ^ c * 2654435761ULL) ^ hash_u32(seed));
  const float u01 = static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
  float v = 0.0f;
  switch (pat) {
    case Pattern::RandomTies: {
      const uint32_t b = (h >> 24) & 31u;
      if (b < 6u) v = 0.0f;
      else if (b < 14u) v = static_cast<float>(static_cast<int>((h >> 16) & 63u) - 16) * 0.25f;
      else v = u01 * 20.0f - 4.0f;
      // Sprinkle NaN and +-0.0 into every primary pattern.
      if ((h & 0x3FFu) == 0u) v = __int_as_float(0x7fc00000);
      else if ((h & 0x3FFu) == 1u) v = __int_as_float(0xffc00001);
      else if ((h & 0x3FFu) == 2u) v = -0.0f;
      else if ((h & 0x3FFu) == 3u) v = 0.0f;
      break;
    }
    case Pattern::HeavyTies: {
      const uint32_t b = (h >> 24) & 31u;
      v = (b < 16u) ? 0.0f : static_cast<float>(b - 15u) * 0.5f;
      if ((h & 0x1FFu) == 0u) v = __int_as_float(0x7fc00000);
      else if ((h & 0x1FFu) == 1u) v = -0.0f;
      else if ((h & 0x1FFu) == 2u) v = 0.0f;
      break;
    }
    case Pattern::LlmRecency: {
      v = ((h & 1u) == 0u) ? 0.0f : (u01 * u01 * 8.0f);
      if (c < 16) v += 12.0f;
      if (c >= static_cast<int64_t>(pos0) + r - 1024) v += 5.0f;
      if ((h & 0x7FFu) == 5u) v = __int_as_float(0x7fc00000);
      else if ((h & 0x7FFu) == 6u) v = -0.0f;
      else if ((h & 0x7FFu) == 7u) v = 0.0f;
      break;
    }
    case Pattern::MonotonicInc: {
      v = static_cast<float>(c) * 1e-3f + static_cast<float>(r & 7) * 1e-6f;
      if ((h & 0x7FFu) == 0u) v = __int_as_float(0x7fc00000);
      else if ((h & 0x7FFu) == 1u) v = -0.0f;
      else if ((h & 0x7FFu) == 2u) v = 0.0f;
      break;
    }
    case Pattern::MonotonicDec: {
      v = -static_cast<float>(c) * 1e-3f;
      if ((h & 0x7FFu) == 0u) v = __int_as_float(0xffc00005);
      else if ((h & 0x7FFu) == 1u) v = -0.0f;
      else if ((h & 0x7FFu) == 2u) v = 0.0f;
      break;
    }
    case Pattern::ZeroSigns: {
      v = ((h & 3u) == 0u) ? 0.0f : -0.0f;
      break;
    }
    case Pattern::Specials: {
      const uint32_t b = (h >> 24) & 15u;
      if (b == 0) v = __int_as_float(0x7fc00000);
      else if (b == 1) v = __int_as_float(0xffc00001);
      else if (b == 2) v = __int_as_float(0x7f800000);
      else if (b == 3) v = __int_as_float(0xff800000);
      else if (b == 4) v = __int_as_float(0x00000001 + (h & 7));
      else if (b == 5) v = __int_as_float(0x80000001 + (h & 7));
      else if (b == 6) v = -0.0f;
      else if (b == 7) v = 0.0f;
      else v = u01 * 2.0f - 1.0f;
      break;
    }
    case Pattern::AllNaN: {
      v = ((h & 1u) == 0u) ? __int_as_float(0x7fc00000) : __int_as_float(0xffc00001);
      break;
    }
  }
  scores[idx] = v;
}

static uint32_t host_order_key(float v) {
  if (std::isnan(v)) return 0u;
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static void host_select(const float* row, int64_t nk, int pos0, int64_t r, int k, std::vector<int>& tok, int& cnt) {
  const int64_t vis = static_cast<int64_t>(pos0) + r + 1;
  const int64_t limit = std::min(nk, vis);
  tok.clear();
  if (k <= 0) {
    cnt = 0;
    return;
  }
  if (limit <= k) {
    for (int64_t i = 0; i < limit; ++i) tok.push_back(static_cast<int>(i));
    cnt = static_cast<int>(limit);
    return;
  }
  std::vector<uint32_t> key(limit);
  for (int64_t i = 0; i < limit; ++i) key[i] = host_order_key(row[i]);
  std::vector<int> ids(limit);
  std::iota(ids.begin(), ids.end(), 0);
  std::nth_element(ids.begin(), ids.begin() + (k - 1), ids.end(), [&](int a, int b) {
    return key[a] != key[b] ? key[a] > key[b] : a < b;
  });
  tok.assign(ids.begin(), ids.begin() + k);
  std::sort(tok.begin(), tok.end());
  cnt = k;
}

// Mirrors cuda.zig dsaSelectSplits / dsaSelectScratchBytes (without the nk >= 8192 gate so nk=2049 is tested too).
static int default_splits(int rows, int64_t nk) {
  const int max_by_nk = std::max(1, static_cast<int>(nk / 1024));
  const int target = (96 + rows - 1) / rows;
  return std::min(48, std::min(target, max_by_nk));
}

static size_t split_scratch_bytes(int rows, int splits) {
  const size_t meta_raw = static_cast<size_t>(rows) * sizeof(hy4_dsa_sel_split::RowMeta);
  const size_t meta_bytes = (meta_raw + 255u) & ~size_t(255u);
  const size_t work_per_row = static_cast<size_t>(splits > 4 ? splits : 4) * 2048u * sizeof(uint32_t);
  return meta_bytes + static_cast<size_t>(rows) * work_per_row;
}

static void launch_split(const float* scores, int* tok, int* cnt, int64_t nk, const int* pos, int k,
                         int splits, int rows, void* scratch, cudaStream_t stream = nullptr) {
  const dim3 grid_split(static_cast<unsigned>(splits), static_cast<unsigned>(rows));
  tf_hy4_dsa_select_split_hist1<<<grid_split, 256, 0, stream>>>(scores, tok, cnt, nk, pos, k, splits, rows, scratch);
  tf_hy4_dsa_select_split_resolve1<<<static_cast<unsigned>(rows), 256, 0, stream>>>(nk, pos, k, splits, rows, scratch);
  tf_hy4_dsa_select_split_pass2<<<grid_split, 256, 0, stream>>>(scores, tok, cnt, nk, pos, k, splits, rows, scratch);
  tf_hy4_dsa_select_split_pass3<<<grid_split, 256, 0, stream>>>(scores, nk, pos, k, splits, rows, scratch);
  tf_hy4_dsa_select_split_scatter<<<grid_split, 256, 0, stream>>>(scores, tok, cnt, nk, pos, k, splits, rows, scratch);
}

struct Bufs {
  float* scores = nullptr;
  int *tok_fast = nullptr, *tok_split = nullptr;
  int *cnt_fast = nullptr, *cnt_split = nullptr;
  int* pos = nullptr;
  void* scratch = nullptr;
  size_t scratch_cap = 0;
};

static int g_failures = 0;
static int g_checks = 0;

static void fill(Bufs& b, int rows, int64_t nk, int pos0, Pattern pat, uint32_t seed) {
  const int64_t total = static_cast<int64_t>(rows) * nk;
  fill_scores_kernel<<<static_cast<unsigned>((total + 255) / 256), 256>>>(b.scores, rows, nk, pos0, pat, seed);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(b.pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
}

static void verify_case(Bufs& b, int rows, int64_t nk, int pos0, int k, int splits, Pattern pat, uint32_t seed,
                        bool check_host) {
  ++g_checks;
  const size_t sb = split_scratch_bytes(rows, splits);
  if (sb > b.scratch_cap) {
    std::fprintf(stderr, "Scratch buffer too small: need %zu, have %zu\n", sb, b.scratch_cap);
    std::exit(2);
  }
  fill(b, rows, nk, pos0, pat, seed);
  const size_t tok_bytes = static_cast<size_t>(rows) * static_cast<size_t>(k) * sizeof(int);
  const size_t cnt_bytes = static_cast<size_t>(rows) * sizeof(int);
  CHECK_CUDA(cudaMemset(b.tok_fast, 0xA5, tok_bytes));
  CHECK_CUDA(cudaMemset(b.tok_split, 0xA5, tok_bytes));
  CHECK_CUDA(cudaMemset(b.cnt_fast, 0xA5, cnt_bytes));
  CHECK_CUDA(cudaMemset(b.cnt_split, 0xA5, cnt_bytes));
  // Poison scratch with 0xDE to prove no uninitialized byte is ever read.
  CHECK_CUDA(cudaMemset(b.scratch, 0xDE, sb));

  tf_hy4_dsa_select_fast<<<static_cast<unsigned>(rows), 256>>>(b.scores, b.tok_fast, b.cnt_fast, nk, b.pos, k);
  CHECK_CUDA(cudaGetLastError());
  launch_split(b.scores, b.tok_split, b.cnt_split, nk, b.pos, k, splits, rows, b.scratch);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<int> tf(static_cast<size_t>(rows) * k), ts(static_cast<size_t>(rows) * k);
  std::vector<int> cf(rows), cs(rows);
  CHECK_CUDA(cudaMemcpy(tf.data(), b.tok_fast, tok_bytes, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(ts.data(), b.tok_split, tok_bytes, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(cf.data(), b.cnt_fast, cnt_bytes, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(cs.data(), b.cnt_split, cnt_bytes, cudaMemcpyDeviceToHost));

  const char* what = nullptr;
  int bad_r = -1, bad_j = -1;
  for (int r = 0; r < rows && !what; ++r) {
    if (cf[r] != cs[r]) { what = "cnt fast != split"; bad_r = r; break; }
    for (int j = 0; j < k; ++j) {
      if (tf[r * k + j] != ts[r * k + j]) { what = "tok fast != split"; bad_r = r; bad_j = j; break; }
    }
  }
  if (!what && check_host) {
    std::vector<float> row(nk);
    std::vector<int> ref;
    int ref_cnt = 0;
    for (int r = 0; r < rows && !what; ++r) {
      CHECK_CUDA(cudaMemcpy(row.data(), b.scores + static_cast<int64_t>(r) * nk, nk * sizeof(float), cudaMemcpyDeviceToHost));
      host_select(row.data(), nk, pos0, r, k, ref, ref_cnt);
      if (cs[r] != ref_cnt) { what = "cnt split != host"; bad_r = r; break; }
      for (int j = 0; j < ref_cnt; ++j) {
        if (ts[r * k + j] != ref[j]) { what = "tok split != host"; bad_r = r; bad_j = j; break; }
      }
      for (int j = ref_cnt; j < k && !what; ++j) {
        if (ts[r * k + j] != static_cast<int>(0xA5A5A5A5u)) { what = "tail slot written"; bad_r = r; bad_j = j; break; }
      }
    }
  }
  if (what) {
    ++g_failures;
    std::printf("  FAIL  rows=%d nk=%-6lld pos0=%-6d k=%-4d S=%-2d pat=%-14s %s at row %d j %d "
                "(cnt fast %d split %d; tok fast %d split %d)\n",
                rows, (long long)nk, pos0, k, splits, pattern_name(pat), what, bad_r, bad_j,
                cf[bad_r], cs[bad_r],
                bad_j >= 0 ? tf[bad_r * k + bad_j] : 0, bad_j >= 0 ? ts[bad_r * k + bad_j] : 0);
  }
}

static void verify_cuda_graph(Bufs& b) {
  ++g_checks;
  const int rows = 7, k = 2048;
  const int64_t nk = 118101;
  const int splits = default_splits(rows, nk);
  const size_t sb = split_scratch_bytes(rows, splits);
  const size_t tok_bytes = static_cast<size_t>(rows) * k * sizeof(int);
  const size_t cnt_bytes = static_cast<size_t>(rows) * sizeof(int);

  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
  launch_split(b.scores, b.tok_split, b.cnt_split, nk, b.pos, k, splits, rows, b.scratch, stream);
  CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
  CHECK_CUDA(cudaGraphInstantiateWithFlags(&exec, graph, 0));

  // Replay the same captured graph with two different pos0 values and different score patterns.
  const int pos_vals[2] = {static_cast<int>(nk - rows), static_cast<int>(nk - rows - 137)};
  const Pattern pats[2] = {Pattern::LlmRecency, Pattern::HeavyTies};
  bool ok = true;
  for (int step = 0; step < 2 && ok; ++step) {
    fill(b, rows, nk, pos_vals[step], pats[step], 5000u + step);
    CHECK_CUDA(cudaMemset(b.tok_fast, 0xA5, tok_bytes));
    CHECK_CUDA(cudaMemset(b.tok_split, 0xA5, tok_bytes));
    CHECK_CUDA(cudaMemset(b.cnt_fast, 0xA5, cnt_bytes));
    CHECK_CUDA(cudaMemset(b.cnt_split, 0xA5, cnt_bytes));
    CHECK_CUDA(cudaMemset(b.scratch, 0xDE, sb));
    CHECK_CUDA(cudaDeviceSynchronize());

    tf_hy4_dsa_select_fast<<<static_cast<unsigned>(rows), 256, 0, stream>>>(b.scores, b.tok_fast, b.cnt_fast, nk, b.pos, k);
    CHECK_CUDA(cudaGraphLaunch(exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<int> tf(static_cast<size_t>(rows) * k), ts(static_cast<size_t>(rows) * k);
    std::vector<int> cf(rows), cs(rows);
    CHECK_CUDA(cudaMemcpy(tf.data(), b.tok_fast, tok_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ts.data(), b.tok_split, tok_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(cf.data(), b.cnt_fast, cnt_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(cs.data(), b.cnt_split, cnt_bytes, cudaMemcpyDeviceToHost));
    if (tf != ts || cf != cs) ok = false;
  }

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  if (!ok) {
    ++g_failures;
    std::printf("  FAIL  CUDA graph capture/replay mismatch\n");
  } else {
    std::printf("  PASS  CUDA graph capture & multi-step replay (rows=%d nk=%lld S=%d)\n", rows, (long long)nk, splits);
  }
}

static float time_median25(bool split_mode, Bufs& b, int rows, int64_t nk, int k, int splits) {
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  auto run = [&]() {
    if (split_mode) {
      launch_split(b.scores, b.tok_split, b.cnt_split, nk, b.pos, k, splits, rows, b.scratch);
    } else {
      tf_hy4_dsa_select_fast<<<static_cast<unsigned>(rows), 256>>>(b.scores, b.tok_fast, b.cnt_fast, nk, b.pos, k);
    }
  };
  for (int i = 0; i < 5; ++i) run();
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> ms;
  ms.reserve(25);
  for (int i = 0; i < 25; ++i) {
    CHECK_CUDA(cudaEventRecord(e0));
    run();
    CHECK_CUDA(cudaEventRecord(e1));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float t = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&t, e0, e1));
    ms.push_back(t);
  }
  CHECK_CUDA(cudaGetLastError());
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

static void print_kernel_info(const char* label, const void* fn) {
  cudaFuncAttributes attr{};
  CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
  int occ = 0;
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, 0));
  std::printf("  %-10s: regs %2d, static smem %5zu B, local %zu B, %d CTAs/SM%s\n",
              label, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, occ,
              attr.localSizeBytes ? "  [WARN SPILL]" : "");
}

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s: sm_%d%d, %d SMs, %zu KiB smem/SM\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              prop.sharedMemPerMultiprocessor / 1024);
  print_kernel_info("fast", reinterpret_cast<const void*>(tf_hy4_dsa_select_fast));
  print_kernel_info("hist1", reinterpret_cast<const void*>(tf_hy4_dsa_select_split_hist1));
  print_kernel_info("resolve1", reinterpret_cast<const void*>(tf_hy4_dsa_select_split_resolve1));
  print_kernel_info("pass2", reinterpret_cast<const void*>(tf_hy4_dsa_select_split_pass2));
  print_kernel_info("pass3", reinterpret_cast<const void*>(tf_hy4_dsa_select_split_pass3));
  print_kernel_info("scatter", reinterpret_cast<const void*>(tf_hy4_dsa_select_split_scatter));

  constexpr int kMaxRows = 8;
  constexpr int64_t kMaxNk = 131072;
  constexpr int kTopK = 2048;

  Bufs b;
  b.scratch_cap = split_scratch_bytes(kMaxRows, 48);
  CHECK_CUDA(cudaMalloc(&b.scores, sizeof(float) * kMaxRows * kMaxNk));
  CHECK_CUDA(cudaMalloc(&b.tok_fast, sizeof(int) * kMaxRows * kTopK));
  CHECK_CUDA(cudaMalloc(&b.tok_split, sizeof(int) * kMaxRows * kTopK));
  CHECK_CUDA(cudaMalloc(&b.cnt_fast, sizeof(int) * kMaxRows));
  CHECK_CUDA(cudaMalloc(&b.cnt_split, sizeof(int) * kMaxRows));
  CHECK_CUDA(cudaMalloc(&b.pos, sizeof(int)));
  CHECK_CUDA(cudaMalloc(&b.scratch, b.scratch_cap));

  std::printf("\n=== correctness (every byte of tok & cnt vs tf_hy4_dsa_select_fast + host ref) ===\n");
  uint32_t seed = 2026;
  const Pattern primary[] = {Pattern::RandomTies, Pattern::HeavyTies, Pattern::LlmRecency,
                             Pattern::MonotonicInc, Pattern::MonotonicDec};
  const Pattern extra[] = {Pattern::ZeroSigns, Pattern::Specials, Pattern::AllNaN};

  std::vector<int64_t> nks = {2049, 8192, 65536, 100352, 118101, 131072};
  if (quick) nks = {2049, 8192, 118101};

  for (int64_t nk : nks) {
    const int fail_before = g_failures;
    for (int rows = 1; rows <= kMaxRows; ++rows) {
      const int splits = default_splits(rows, nk);
      const int pos_end = static_cast<int>(nk - rows);
      for (Pattern p : primary) {
        verify_case(b, rows, nk, pos_end, kTopK, splits, p, seed++, nk <= 8192 || rows == 1 || rows == 7);
      }
      // Gap cases: keys past the last row (limit < nk), plus crossing/below the k boundary.
      if (pos_end >= 300) {
        verify_case(b, rows, nk, pos_end - 300, kTopK, splits, Pattern::RandomTies, seed++, rows == 3);
      }
      if (pos_end >= 17) {
        verify_case(b, rows, nk, pos_end - 17, kTopK, splits, Pattern::LlmRecency, seed++, rows == 7);
      }
      if (rows == 1 || rows == 7 || rows == 8) {
        for (Pattern p : extra) {
          verify_case(b, rows, nk, pos_end, kTopK, splits, p, seed++, nk <= 8192);
        }
      }
    }
    std::printf("  %s  nk=%-6lld rows 1..8 x 5 primary patterns (+ gaps & specials)\n",
                g_failures == fail_before ? "PASS" : "FAIL", (long long)nk);
  }

  // Edge cases: limit crossing k=2048 within a batch (untouched tail check), all rows < k, empty chunks (S=48 on nk=2049),
  // S=1 boundary, and alternate top-k values (1, 1000, 2047).
  {
    const int fail_before = g_failures;
    verify_case(b, 8, 2055, 2044, kTopK, 48, Pattern::RandomTies, seed++, true);
    verify_case(b, 8, 2049, 2041, kTopK, 48, Pattern::LlmRecency, seed++, true);
    verify_case(b, 8, 4096, 0, kTopK, 4, Pattern::RandomTies, seed++, true);
    verify_case(b, 7, 16384, 16384 - 7, kTopK, 1, Pattern::HeavyTies, seed++, true);
    verify_case(b, 7, 16384, 16384 - 7, 1, default_splits(7, 16384), Pattern::ZeroSigns, seed++, true);
    verify_case(b, 7, 16384, 16384 - 7, 1000, default_splits(7, 16384), Pattern::HeavyTies, seed++, true);
    verify_case(b, 7, 16384, 16384 - 7, 2047, default_splits(7, 16384), Pattern::MonotonicInc, seed++, true);
    std::printf("  %s  edge cases (k-boundary tails, empty chunks S=48, S=1, k in {1,1000,2047})\n",
                g_failures == fail_before ? "PASS" : "FAIL");
  }

  verify_cuda_graph(b);
  std::printf("Total checks: %d, failures: %d\n", g_checks, g_failures);

  if (!quick) {
    std::printf("\n=== timings (median of 25): tf_hy4_dsa_select_fast (old) vs split (new), k=%d ===\n", kTopK);
    for (int64_t nk : {int64_t(32768), int64_t(65536), int64_t(118101), int64_t(131072)}) {
      for (int rows : {1, 3, 7}) {
        const int pos0 = static_cast<int>(nk - rows);
        const int splits = default_splits(rows, nk);
        for (Pattern pat : {Pattern::LlmRecency, Pattern::RandomTies}) {
          fill(b, rows, nk, pos0, pat, 9001);
          CHECK_CUDA(cudaDeviceSynchronize());
          const float old_ms = time_median25(false, b, rows, nk, kTopK, splits);
          const float new_ms = time_median25(true, b, rows, nk, kTopK, splits);
          const double bytes = static_cast<double>(rows) * static_cast<double>(nk) * 4.0;
          std::printf("  BENCH nk=%-6lld rows=%d S=%-2d pat=%-12s  old %7.1f us  new %7.1f us  (%.2fx; new %.0f GB/s)\n",
                      (long long)nk, rows, splits, pattern_name(pat),
                      old_ms * 1e3f, new_ms * 1e3f, old_ms / new_ms,
                      bytes / (new_ms * 1e-3) / 1e9);
        }
      }
    }
    // Also benchmark heavy-ties worst case (forces 3-pass radix + scatter) at production 118K.
    for (int rows : {1, 3, 7}) {
      const int64_t nk = 118101;
      const int pos0 = static_cast<int>(nk - rows);
      const int splits = default_splits(rows, nk);
      fill(b, rows, nk, pos0, Pattern::HeavyTies, 9002);
      CHECK_CUDA(cudaDeviceSynchronize());
      const float old_ms = time_median25(false, b, rows, nk, kTopK, splits);
      const float new_ms = time_median25(true, b, rows, nk, kTopK, splits);
      const double bytes = static_cast<double>(rows) * static_cast<double>(nk) * 4.0;
      std::printf("  BENCH nk=%-6lld rows=%d S=%-2d pat=%-12s  old %7.1f us  new %7.1f us  (%.2fx; new %.0f GB/s)\n",
                  (long long)nk, rows, splits, pattern_name(Pattern::HeavyTies),
                  old_ms * 1e3f, new_ms * 1e3f, old_ms / new_ms,
                  bytes / (new_ms * 1e-3) / 1e9);
    }
  }

  cudaFree(b.scores);
  cudaFree(b.tok_fast);
  cudaFree(b.tok_split);
  cudaFree(b.cnt_fast);
  cudaFree(b.cnt_split);
  cudaFree(b.pos);
  cudaFree(b.scratch);

  if (g_failures) {
    std::printf("\n%d CHECK(S) FAILED\n", g_failures);
    return 1;
  }
  std::printf("\nALL CHECKS PASSED\n");
  return 0;
}

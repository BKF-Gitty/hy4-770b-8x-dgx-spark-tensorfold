// TF_HY4_FAST_SELECT harness: tf_hy4_dsa_select_fast against tf_hy4_dsa_select (the kernel the engine runs today) and
// against an independent host reference, then timings. One translation unit built from the real, patched source:
// hy4_flash.cu is #included, so nothing below is a copy of a production kernel that could drift.
//
// What "identical" means here (the engine's contract for a row r of nk scores at device position pos[0]):
//   eligible keys are 0 .. limit-1 with limit = min(nk, pos[0] + r + 1);
//   limit <= k: tok[r][i] = i for i < limit, cnt[r] = limit, tok[r][limit..k) left untouched;
//   else: the k best keys by (order_key desc, index asc) -- order_key: NaN lowest, -0.0 below +0.0 -- written in
//   ascending index order, cnt[r] = k.
// Checks: every byte of tok (sentinel-filled, so untouched tails must stay untouched) and cnt equal between the two
// kernels, on every row; and both equal the host reference on sampled rows (all rows for small nk).
//
// Build: tests/build-tests.sh test_dsa_select (compiles from the patched tree's zig/kernels/cuda with the flags
// of the hy4_flash fatbin, inside the CUDA 13.3 container). Run: tests/bin/test_dsa_select
//   exit 0 = every check passed; --quick skips the 128K cases and timings
//
// Needs ~1.1 GiB of device memory (2048 x 131072 fp32 scores). Run it on an idle GPU (timings, and the cluster).

#include "hy4_flash.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK_CUDA(expr)                                                                                  \
  do {                                                                                                    \
    cudaError_t err_ = (expr);                                                                            \
    if (err_ != cudaSuccess) {                                                                            \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(2);                                                                                       \
    }                                                                                                     \
  } while (0)

enum class Pattern { RandomTies, HeavyTies, LlmRecency, MonotonicInc, MonotonicDec, ZeroSigns, Specials, CausalInf };

static const char* pattern_name(Pattern p) {
  switch (p) {
    case Pattern::RandomTies: return "random+ties";
    case Pattern::HeavyTies: return "heavy_ties";
    case Pattern::LlmRecency: return "llm_recency";
    case Pattern::MonotonicInc: return "monotonic_inc";
    case Pattern::MonotonicDec: return "monotonic_dec";
    case Pattern::ZeroSigns: return "+0/-0";
    case Pattern::Specials: return "nan/inf/denorm";
    case Pattern::CausalInf: return "causal_-inf";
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
      else if (b < 14u) v = static_cast<float>(static_cast<int>((h >> 16) & 63u) - 16) * 0.25f;  // discrete ties
      else v = u01 * 20.0f - 4.0f;
      break;
    }
    case Pattern::HeavyTies: {
      const uint32_t b = (h >> 24) & 31u;
      v = (b < 16u) ? 0.0f : static_cast<float>(b - 15u) * 0.5f;
      break;
    }
    case Pattern::LlmRecency: {  // sinks, a long low tail, a recency bump: the shape DSA scores tend to have
      v = ((h & 1u) == 0u) ? 0.0f : (u01 * u01 * 8.0f);
      if (c < 16) v += 12.0f;
      if (c >= static_cast<int64_t>(pos0) + r - 1024) v += 5.0f;
      break;
    }
    case Pattern::MonotonicInc: v = static_cast<float>(c) * 1e-3f + static_cast<float>(r & 7) * 1e-6f; break;  // worst case: every tile beats the list
    case Pattern::MonotonicDec: v = -static_cast<float>(c) * 1e-3f; break;  // best case: the first k win
    case Pattern::ZeroSigns: v = ((h & 3u) == 0u) ? 0.0f : -0.0f; break;
    case Pattern::Specials: {
      const uint32_t b = (h >> 24) & 15u;
      if (b == 0) v = __int_as_float(0x7fc00000);            // +qNaN
      else if (b == 1) v = __int_as_float(0xffc00001);       // -NaN with payload
      else if (b == 2) v = __int_as_float(0x7f800000);       // +inf
      else if (b == 3) v = __int_as_float(0xff800000);       // -inf
      else if (b == 4) v = __int_as_float(0x00000001 + (h & 7));  // +denormals
      else if (b == 5) v = __int_as_float(0x80000001 + (h & 7));  // -denormals
      else if (b == 6) v = -0.0f;
      else if (b == 7) v = 0.0f;
      else v = u01 * 2.0f - 1.0f;
      break;
    }
    case Pattern::CausalInf: {  // as the scorers write it: finite up to the row's own position, -inf after
      v = (c <= static_cast<int64_t>(pos0) + r) ? (u01 * 6.0f - 1.0f) : __int_as_float(0xff800000);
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

// The contract above, independently: k best by (key desc, index asc), then ascending index.
static void host_select(const float* row, int64_t nk, int pos0, int64_t r, int k, std::vector<int>& tok, int& cnt) {
  const int64_t vis = static_cast<int64_t>(pos0) + r + 1;
  const int64_t limit = std::min(nk, vis);
  tok.clear();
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

struct Bufs {
  float* scores = nullptr;
  int *tok_old = nullptr, *tok_new = nullptr, *cnt_old = nullptr, *cnt_new = nullptr, *pos = nullptr;
};

static int g_failures = 0;

static void fill(Bufs& b, int64_t rows, int64_t nk, int pos0, Pattern pat, uint32_t seed) {
  const int64_t total = rows * nk;
  fill_scores_kernel<<<static_cast<unsigned>((total + 255) / 256), 256>>>(b.scores, rows, nk, pos0, pat, seed);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(b.pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
}

static void launch_both(Bufs& b, int64_t rows, int64_t nk, int k) {
  tf_hy4_dsa_select<<<static_cast<unsigned>(rows), 256>>>(b.scores, b.tok_old, b.cnt_old, nk, b.pos, k);
  CHECK_CUDA(cudaGetLastError());
  tf_hy4_dsa_select_fast<<<static_cast<unsigned>(rows), 256>>>(b.scores, b.tok_new, b.cnt_new, nk, b.pos, k);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
}

static void verify_case(Bufs& b, int64_t rows, int64_t nk, int pos0, int k, Pattern pat, uint32_t seed) {
  fill(b, rows, nk, pos0, pat, seed);
  const size_t tok_bytes = static_cast<size_t>(rows) * k * sizeof(int), cnt_bytes = static_cast<size_t>(rows) * sizeof(int);
  CHECK_CUDA(cudaMemset(b.tok_old, 0xA5, tok_bytes));
  CHECK_CUDA(cudaMemset(b.tok_new, 0xA5, tok_bytes));
  CHECK_CUDA(cudaMemset(b.cnt_old, 0xA5, cnt_bytes));
  CHECK_CUDA(cudaMemset(b.cnt_new, 0xA5, cnt_bytes));
  launch_both(b, rows, nk, k);
  std::vector<int> to(rows * k), tn(rows * k), co(rows), cn(rows);
  CHECK_CUDA(cudaMemcpy(to.data(), b.tok_old, tok_bytes, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(tn.data(), b.tok_new, tok_bytes, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(co.data(), b.cnt_old, cnt_bytes, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(cn.data(), b.cnt_new, cnt_bytes, cudaMemcpyDeviceToHost));
  const char* what = nullptr;
  int64_t bad_r = -1;
  int bad_j = -1;
  for (int64_t r = 0; r < rows && !what; ++r) {
    if (co[r] != cn[r]) { what = "cnt old != fast"; bad_r = r; break; }
    for (int j = 0; j < k; ++j)
      if (to[r * k + j] != tn[r * k + j]) { what = "tok old != fast"; bad_r = r; bad_j = j; break; }
  }
  // the host reference on sampled rows: all of them for small cases, else the ends, the k boundary and a stride
  std::vector<int64_t> sample;
  if (rows * nk <= (int64_t)1 << 24) {
    for (int64_t r = 0; r < rows; ++r) sample.push_back(r);
  } else {
    for (int64_t r : {int64_t(0), int64_t(1), rows / 2, rows - 2, rows - 1}) sample.push_back(r);
    const int64_t edge = static_cast<int64_t>(k) - 1 - pos0;  // the row whose limit is k
    for (int64_t d = -1; d <= 1; ++d) if (edge + d >= 0 && edge + d < rows) sample.push_back(edge + d);
    for (int64_t r = 7; r < rows; r += rows / 24 + 1) sample.push_back(r);
  }
  std::vector<float> row(nk);
  std::vector<int> ref;
  int ref_cnt = 0;
  for (int64_t r : sample) {
    if (what) break;
    CHECK_CUDA(cudaMemcpy(row.data(), b.scores + r * nk, nk * sizeof(float), cudaMemcpyDeviceToHost));
    host_select(row.data(), nk, pos0, r, k, ref, ref_cnt);
    if (co[r] != ref_cnt) { what = "cnt != host reference"; bad_r = r; break; }
    for (int j = 0; j < ref_cnt; ++j)
      if (to[r * k + j] != ref[j]) { what = "tok != host reference"; bad_r = r; bad_j = j; break; }
    for (int j = ref_cnt; j < k && !what; ++j)
      if (to[r * k + j] != static_cast<int>(0xA5A5A5A5u)) { what = "tail slot written"; bad_r = r; bad_j = j; }
  }
  if (what) {
    ++g_failures;
    std::printf("  FAIL  nk=%-6lld pos0=%-6d k=%-4d pat=%-14s %s at row %lld j %d (cnt old %d fast %d; tok old %d fast %d)\n",
                (long long)nk, pos0, k, pattern_name(pat), what, (long long)bad_r, bad_j, co[bad_r], cn[bad_r],
                bad_j >= 0 ? to[bad_r * k + bad_j] : 0, bad_j >= 0 ? tn[bad_r * k + bad_j] : 0);
    return;
  }
  int short_rows = 0;
  for (int64_t r = 0; r < rows; ++r) short_rows += co[r] < k;
  std::printf("  PASS  nk=%-6lld pos0=%-6d k=%-4d pat=%-14s rows=%lld (%d with < k eligible), %zu rows vs host\n",
              (long long)nk, pos0, k, pattern_name(pat), (long long)rows, short_rows, sample.size());
}

static float time_kernel(bool fast, Bufs& b, int64_t rows, int64_t nk, int k) {
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  auto run = [&]() {
    if (fast) tf_hy4_dsa_select_fast<<<static_cast<unsigned>(rows), 256>>>(b.scores, b.tok_new, b.cnt_new, nk, b.pos, k);
    else tf_hy4_dsa_select<<<static_cast<unsigned>(rows), 256>>>(b.scores, b.tok_old, b.cnt_old, nk, b.pos, k);
  };
  for (int i = 0; i < 3; ++i) run();
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> ms;
  for (int i = 0; i < 9; ++i) {
    CHECK_CUDA(cudaEventRecord(e0));
    run();
    CHECK_CUDA(cudaEventRecord(e1));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float t = 0;
    CHECK_CUDA(cudaEventElapsedTime(&t, e0, e1));
    ms.push_back(t);
  }
  CHECK_CUDA(cudaGetLastError());
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

static void bench_case(Bufs& b, int64_t rows, int64_t nk, int pos0, int k, Pattern pat, uint32_t seed) {
  fill(b, rows, nk, pos0, pat, seed);
  CHECK_CUDA(cudaDeviceSynchronize());
  const float old_ms = time_kernel(false, b, rows, nk, k), fast_ms = time_kernel(true, b, rows, nk, k);
  double bytes = 0;
  for (int64_t r = 0; r < rows; ++r) bytes += 4.0 * std::min<int64_t>(nk, (int64_t)pos0 + r + 1);
  std::printf("  BENCH nk=%-6lld pos0=%-6d pat=%-14s old %8.3f ms  fast %8.3f ms  (%.2fx; fast reads scores at %.0f GB/s)\n",
              (long long)nk, pos0, pattern_name(pat), old_ms, fast_ms, old_ms / fast_ms, bytes / (fast_ms * 1e-3) / 1e9);
}

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s: sm_%d%d, %d SMs, %zu KiB smem/SM\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              prop.sharedMemPerMultiprocessor / 1024);
  cudaFuncAttributes ao{}, an{};
  CHECK_CUDA(cudaFuncGetAttributes(&ao, tf_hy4_dsa_select));
  CHECK_CUDA(cudaFuncGetAttributes(&an, tf_hy4_dsa_select_fast));
  int oo = 0, on = 0;
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&oo, tf_hy4_dsa_select, 256, 0));
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&on, tf_hy4_dsa_select_fast, 256, 0));
  std::printf("  old : regs %d, static smem %zu B, local %zu B, %d CTAs/SM\n", ao.numRegs, ao.sharedSizeBytes, ao.localSizeBytes, oo);
  std::printf("  fast: regs %d, static smem %zu B, local %zu B, %d CTAs/SM\n", an.numRegs, an.sharedSizeBytes, an.localSizeBytes, on);
  if (an.localSizeBytes != 0) std::printf("  WARN fast select spills to local memory\n");

  constexpr int64_t kRows = 2048, kMaxNk = 131072;
  constexpr int kTopK = 2048;
  Bufs b;
  CHECK_CUDA(cudaMalloc(&b.scores, sizeof(float) * kRows * kMaxNk));
  CHECK_CUDA(cudaMalloc(&b.tok_old, sizeof(int) * kRows * kTopK));
  CHECK_CUDA(cudaMalloc(&b.tok_new, sizeof(int) * kRows * kTopK));
  CHECK_CUDA(cudaMalloc(&b.cnt_old, sizeof(int) * kRows));
  CHECK_CUDA(cudaMalloc(&b.cnt_new, sizeof(int) * kRows));
  CHECK_CUDA(cudaMalloc(&b.pos, sizeof(int)));

  std::printf("\n=== correctness ===\n");
  uint32_t seed = 1001;
  const Pattern all[] = {Pattern::RandomTies, Pattern::HeavyTies, Pattern::LlmRecency, Pattern::MonotonicInc,
                         Pattern::MonotonicDec, Pattern::ZeroSigns, Pattern::Specials, Pattern::CausalInf};
  std::vector<int64_t> nks = {8192, 65536, 100352};
  if (!quick) nks.push_back(131072);
  for (int64_t nk : nks) {
    // a prompt chunk at the cache's end (the engine's nk is the step's keys rounded up to 512): limits nk-2047 .. nk
    const int deep = static_cast<int>(nk - kRows);
    for (Pattern p : all) verify_case(b, kRows, nk, deep, kTopK, p, seed++);
    verify_case(b, kRows, nk, deep - 300, kTopK, Pattern::RandomTies, seed++);  // keys past the last row: nk > limit
  }
  // the first sparse chunks: rows below, at and past k eligible keys (limit k-1, k, k+1 around row k-1-pos0)
  verify_case(b, kRows, 4096, 1024, kTopK, Pattern::RandomTies, seed++);
  verify_case(b, kRows, 4096, 2047, kTopK, Pattern::Specials, seed++);
  verify_case(b, kRows, 4096, 0, kTopK, Pattern::RandomTies, seed++);
  verify_case(b, 300, 2560, 2000, kTopK, Pattern::LlmRecency, seed++);
  // nk % 4 != 0 (rows not 16-byte aligned: the scalar loads), nk % 4 == 0 but not a 512 multiple
  verify_case(b, kRows, 8195, 6147, kTopK, Pattern::RandomTies, seed++);
  verify_case(b, kRows, 8196, 6148, kTopK, Pattern::MonotonicInc, seed++);
  verify_case(b, 512, 20001, 19000, kTopK, Pattern::Specials, seed++);
  // other k: odd (the seed's scalar path), small, one
  verify_case(b, 512, 16384, 15000, 2047, Pattern::RandomTies, seed++);
  verify_case(b, 512, 16384, 15000, 1000, Pattern::HeavyTies, seed++);
  verify_case(b, 512, 16384, 15000, 1000, Pattern::MonotonicInc, seed++);
  verify_case(b, 256, 8192, 100, 1, Pattern::RandomTies, seed++);
  verify_case(b, 256, 8192, 100, 1, Pattern::ZeroSigns, seed++);
  // decode / verify widths (one CTA a row: the width must not matter)
  verify_case(b, 1, 100352, 100351, kTopK, Pattern::LlmRecency, seed++);
  verify_case(b, 7, 100352, 100345, kTopK, Pattern::RandomTies, seed++);

  if (!quick) {
    std::printf("\n=== timings (rows %lld, k %d; median of 9) ===\n", (long long)kRows, kTopK);
    for (int64_t nk : {int64_t(8192), int64_t(32768), int64_t(65536), int64_t(100352), int64_t(131072)}) {
      const int deep = static_cast<int>(nk - kRows);
      bench_case(b, kRows, nk, deep, kTopK, Pattern::RandomTies, 777);
      bench_case(b, kRows, nk, deep, kTopK, Pattern::LlmRecency, 778);
    }
    bench_case(b, kRows, 100352, 100352 - kRows, kTopK, Pattern::HeavyTies, 779);
    bench_case(b, kRows, 100352, 100352 - kRows, kTopK, Pattern::MonotonicInc, 780);
    bench_case(b, kRows, 100352, 100352 - kRows, kTopK, Pattern::MonotonicDec, 781);
    bench_case(b, 256, 100352, 100352 - 256, kTopK, Pattern::LlmRecency, 782);  // one rank's block under TF_HY4_INDEX_SPLIT
  }

  cudaFree(b.scores);
  cudaFree(b.tok_old);
  cudaFree(b.tok_new);
  cudaFree(b.cnt_old);
  cudaFree(b.cnt_new);
  cudaFree(b.pos);
  if (g_failures) {
    std::printf("\n%d CHECK(S) FAILED\n", g_failures);
    return 1;
  }
  std::printf("\nALL CHECKS PASSED\n");
  return 0;
}

// TF_HY4_INDEX_SPLIT harness, one GPU: the DSA indexer's row-local kernels run for a whole prompt step (every rank's
// path today) and, block by block, as the 8 ranks of a split step run them (index.zig: blocks of per = ceil(n / 8)
// rows, block r at row r * per with its own device position pos[0] + lo), into one [8 * per] list buffer laid out
// as the in-place all-gather leaves it. Every byte of the first n rows of tok and cnt must match, and so must each
// block's scores against the whole step's rows (stronger than the lists: a score change the select happens to hide
// still fails). The launches copy cuda.zig / cuda/mla.zig exactly (grids, tiles_per_cta rule, scale), on the real
// kernels: hy4_flash.cu and mla.cu are #included.
//
// Covered: tf_hy4_cast, tf_mla_rope (in place, as dsaRecalled), tf_hy4_dsa_scores_v2 / tf_hy4_dsa_scores (chosen by
// the WHOLE step's n, as dsaRecalled does), tf_hy4_dsa_select and tf_hy4_dsa_select_fast. Blocks of any width,
// offsets not a multiple of 8 (V2's 8-row CTAs regroup), short and empty last blocks, V2's tiles_per_cta 1 vs 8.
// Not covered here: the two qmmf projections (ix.q, ix.hw: BF16 lane matmuls; their row-count invariance is qmmf's
// byte contract, checked by tf-cuda-test qmmf-prompt) and the NCCL all-gather itself (a byte copy).
//
// Build: tests/build-tests.sh test_index_split (compiles from the patched tree's zig/kernels/cuda, inside the
// CUDA 13.3 container). Run: tests/bin/test_index_split
//   exit 0 = every check passed; --deep adds n 2048 at ~100K keys (~1.7 GiB)

#include "hy4_flash.cu"
#include "mla.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr)                                                                                  \
  do {                                                                                                    \
    cudaError_t err_ = (expr);                                                                            \
    if (err_ != cudaSuccess) {                                                                            \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(2);                                                                                       \
    }                                                                                                     \
  } while (0)

constexpr int H = 32, D = 128, QW = H * D, TOPK = 2048, WORLD = 8;
constexpr float SCALE = 0.015625f;  // 1 / sqrt(32 * 128), as index.zig computes it (an exact power of two)

static __device__ __forceinline__ uint32_t mix(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
static __device__ __forceinline__ float unit(uint32_t h) {  // about N(0, 1): the sum of four uniforms, centred
  float s = 0.0f;
  for (int i = 0; i < 4; ++i) {
    h = mix(h + 0x9e3779b9u);
    s += static_cast<float>(h & 0xFFFFFFu) * (1.0f / 16777216.0f);
  }
  return (s - 2.0f) * 1.7320508f;
}
__global__ void fill_f32(float* p, int64_t n, float amp, uint32_t seed) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) p[i] = amp * unit(static_cast<uint32_t>(i) ^ mix(seed));
}
__global__ void fill_bf16(__nv_bfloat16* p, int64_t n, float amp, uint32_t seed) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) p[i] = __float2bfloat16_rn(amp * unit(static_cast<uint32_t>(i) ^ mix(seed)));
}

static unsigned blocks(int64_t n) { return static_cast<unsigned>((n + 255) / 256); }

struct Dev {
  float* qf;           // [n][4096] the ix.q projection's fp32 rows
  float* w;            // [n][32] the head weights (ix.hw's fp32 rows)
  __nv_bfloat16* kc;   // [nk][128] the indexer key cache
  float* inv_freq;     // [32]
  __nv_bfloat16* q;    // [n][4096] scratch
  float* scores;       // [n][nk] scratch
  int *tok, *cnt;      // whole step: [n] lists
  int *tok_s, *cnt_s;  // split: [WORLD * per] lists
  float* scores_s;     // a block's scores
  int* pos;            // [WORLD + 1] device positions: [0] the step's, [1 + r] block r's
};

// dsaRecalled's dsaRows for `rows` rows starting at row `lo` of the step's inputs, at device position `pos`.
static void rows_path(const Dev& d, int64_t lo, int64_t rows, int64_t nk, const int* pos, bool v2, bool fast,
                      float* scores, int* tok, int* cnt) {
  if (rows == 0) return;
  tf_hy4_cast<<<static_cast<unsigned>(rows), 256>>>(d.qf + lo * QW, QW, d.q + lo * QW, QW, QW);
  tf_mla_rope<<<dim3(static_cast<unsigned>(rows), H), 32>>>(d.q + lo * QW + 64, QW, D, d.q + lo * QW + 64, QW, D, pos,
                                                            d.inv_freq, 1.0f);
  const __nv_bfloat16* q = d.q + lo * QW;
  const float* w = d.w + lo * H;
  if (v2) {
    const int64_t grid_r = (rows + 7) / 8;
    const int tiles = grid_r * ((nk + 511) / 512) >= 96 ? 8 : 1;  // cuda.zig dsaScoresV2
    tf_hy4_dsa_scores_v2<<<dim3(static_cast<unsigned>(grid_r), static_cast<unsigned>((nk + tiles * 64 - 1) / (tiles * 64))), 256>>>(
        q, w, d.kc, pos, scores, rows, nk, SCALE, tiles);
  } else {
    tf_hy4_dsa_scores<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>((nk + 63) / 64)), 256>>>(q, w, d.kc, pos, scores, nk, SCALE);
  }
  if (fast) tf_hy4_dsa_select_fast<<<static_cast<unsigned>(rows), 256>>>(scores, tok, cnt, nk, pos, TOPK);
  else tf_hy4_dsa_select<<<static_cast<unsigned>(rows), 256>>>(scores, tok, cnt, nk, pos, TOPK);
  CHECK_CUDA(cudaGetLastError());
}

static int g_fail = 0;

static void run_case(int64_t n, int64_t p0, bool v2_gate, bool fast, uint32_t seed) {
  const int64_t nk = (p0 + n + 511) / 512 * 512;  // engine: round up to 512 (min with the context, which is larger)
  const bool v2 = v2_gate && n >= 8;              // the whole step's choice
  const int64_t per = (n + WORLD - 1) / WORLD;
  Dev d{};
  CHECK_CUDA(cudaMalloc(&d.qf, sizeof(float) * n * QW));
  CHECK_CUDA(cudaMalloc(&d.w, sizeof(float) * n * H));
  CHECK_CUDA(cudaMalloc(&d.kc, sizeof(__nv_bfloat16) * nk * D));
  CHECK_CUDA(cudaMalloc(&d.inv_freq, sizeof(float) * 32));
  CHECK_CUDA(cudaMalloc(&d.q, sizeof(__nv_bfloat16) * n * QW));
  CHECK_CUDA(cudaMalloc(&d.scores, sizeof(float) * n * nk));
  CHECK_CUDA(cudaMalloc(&d.scores_s, sizeof(float) * per * nk));
  CHECK_CUDA(cudaMalloc(&d.tok, sizeof(int) * n * TOPK));
  CHECK_CUDA(cudaMalloc(&d.cnt, sizeof(int) * n));
  CHECK_CUDA(cudaMalloc(&d.tok_s, sizeof(int) * WORLD * per * TOPK));
  CHECK_CUDA(cudaMalloc(&d.cnt_s, sizeof(int) * WORLD * per));
  CHECK_CUDA(cudaMalloc(&d.pos, sizeof(int) * (WORLD + 1)));
  fill_f32<<<blocks(n * QW), 256>>>(d.qf, n * QW, 0.5f, seed);
  fill_f32<<<blocks(n * H), 256>>>(d.w, n * H, 1.0f, seed + 1);  // signed head weights: scores take both signs
  fill_bf16<<<blocks(nk * D), 256>>>(d.kc, nk * D, 0.5f, seed + 2);
  float inv[32];
  for (int i = 0; i < 32; ++i) inv[i] = static_cast<float>(1.0 / std::pow(10000.0, 2.0 * i / 64.0));
  CHECK_CUDA(cudaMemcpy(d.inv_freq, inv, sizeof inv, cudaMemcpyHostToDevice));
  int pos_h[WORLD + 1];
  pos_h[0] = static_cast<int>(p0);
  for (int r = 0; r < WORLD; ++r) pos_h[1 + r] = static_cast<int>(p0 + std::min<int64_t>(n, r * per));  // inputs()
  CHECK_CUDA(cudaMemcpy(d.pos, pos_h, sizeof pos_h, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(d.tok, 0xA5, sizeof(int) * n * TOPK));
  CHECK_CUDA(cudaMemset(d.cnt, 0xA5, sizeof(int) * n));
  CHECK_CUDA(cudaMemset(d.tok_s, 0xA5, sizeof(int) * WORLD * per * TOPK));
  CHECK_CUDA(cudaMemset(d.cnt_s, 0xA5, sizeof(int) * WORLD * per));

  // whole step (q is cast and roped in place: the split pass below redoes it from qf, so run the whole step first)
  rows_path(d, 0, n, nk, d.pos, v2, fast, d.scores, d.tok, d.cnt);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> s_all(n * nk), s_blk(per * nk);
  CHECK_CUDA(cudaMemcpy(s_all.data(), d.scores, sizeof(float) * n * nk, cudaMemcpyDeviceToHost));

  const char* what = nullptr;
  int64_t bad_r = -1, bad_c = -1;
  int empty = 0, short_blk = 0;
  for (int r = 0; r < WORLD && !what; ++r) {
    const int64_t lo = std::min<int64_t>(n, r * per), rows = std::min<int64_t>(n, lo + per) - lo, at = r * per;
    empty += rows == 0;
    short_blk += rows > 0 && rows < per;
    rows_path(d, lo, rows, nk, d.pos + 1 + r, v2, fast, d.scores_s, d.tok_s + at * TOPK, d.cnt_s + at);
    CHECK_CUDA(cudaDeviceSynchronize());
    if (rows == 0) continue;
    CHECK_CUDA(cudaMemcpy(s_blk.data(), d.scores_s, sizeof(float) * rows * nk, cudaMemcpyDeviceToHost));
    for (int64_t i = 0; i < rows * nk; ++i)
      if (std::memcmp(&s_blk[i], &s_all[lo * nk + i], 4) != 0) { what = "scores"; bad_r = lo + i / nk; bad_c = i % nk; break; }
  }
  if (!what) {
    std::vector<int> t_all(n * TOPK), t_spl(n * TOPK), c_all(n), c_spl(n);
    CHECK_CUDA(cudaMemcpy(t_all.data(), d.tok, sizeof(int) * n * TOPK, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(t_spl.data(), d.tok_s, sizeof(int) * n * TOPK, cudaMemcpyDeviceToHost));  // rows 0..n of the gather
    CHECK_CUDA(cudaMemcpy(c_all.data(), d.cnt, sizeof(int) * n, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(c_spl.data(), d.cnt_s, sizeof(int) * n, cudaMemcpyDeviceToHost));
    for (int64_t r = 0; r < n && !what; ++r) {
      if (c_all[r] != c_spl[r]) { what = "cnt"; bad_r = r; break; }
      for (int j = 0; j < TOPK; ++j)
        if (t_all[r * TOPK + j] != t_spl[r * TOPK + j]) { what = "tok"; bad_r = r; bad_c = j; break; }
    }
    int short_rows = 0;
    for (int64_t r = 0; r < n; ++r) short_rows += c_all[r] < TOPK;
    if (!what)
      std::printf("  PASS  n=%-5lld p0=%-6lld nk=%-6lld per=%-4lld %s %s  (%d short, %d empty blocks; %d rows < 2048 eligible)\n",
                  (long long)n, (long long)p0, (long long)nk, (long long)per, v2 ? "v2" : "v1", fast ? "fast" : "old ",
                  short_blk, empty, short_rows);
  }
  if (what) {
    ++g_fail;
    std::printf("  FAIL  n=%-5lld p0=%-6lld nk=%-6lld %s %s: %s differ at row %lld col %lld\n", (long long)n, (long long)p0,
                (long long)nk, v2 ? "v2" : "v1", fast ? "fast" : "old ", what, (long long)bad_r, (long long)bad_c);
  }
  cudaFree(d.qf); cudaFree(d.w); cudaFree(d.kc); cudaFree(d.inv_freq); cudaFree(d.q); cudaFree(d.scores);
  cudaFree(d.scores_s); cudaFree(d.tok); cudaFree(d.cnt); cudaFree(d.tok_s); cudaFree(d.cnt_s); cudaFree(d.pos);
}

int main(int argc, char** argv) {
  const bool deep = argc > 1 && std::strcmp(argv[1], "--deep") == 0;
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s: sm_%d%d, %d SMs; world %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, WORLD);
  struct C { int64_t n, p0; };
  // full prompt chunks, the 1642-row tail (per 206: offsets not a multiple of 8), the first sparse chunk (rows below
  // and past 2048 eligible), small splits (per 8, 9 with a short last block), and widths the engine never splits
  // (n 9: empty blocks; n 20: V2 tiles_per_cta 1 for blocks, 8 for the step) to exercise the layout itself
  std::vector<C> cases = {{2048, 6144}, {2048, 30000}, {1642, 12000}, {2048, 1}, {100, 2000}, {64, 5000},
                          {67, 3001}, {9, 4000}, {20, 2500}, {513, 2047}};
  if (deep) cases.push_back({2048, 100352 - 2048});
  uint32_t seed = 7;
  for (const C& c : cases)
    for (int v2 = 1; v2 >= 0; --v2)
      for (int fast = 0; fast <= 1; ++fast) run_case(c.n, c.p0, v2 != 0, fast != 0, seed += 11);
  if (g_fail) {
    std::printf("\n%d CASE(S) FAILED\n", g_fail);
    return 1;
  }
  std::printf("\nALL CASES PASSED\n");
  return 0;
}

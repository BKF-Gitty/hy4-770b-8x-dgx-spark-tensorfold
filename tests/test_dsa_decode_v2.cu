// TF_HY4_DECODE_INDEX harness: the DSA indexer's scores at decode shapes (1..8 rows) from tf_hy4_dsa_scores_v2
// (8-row tensor-core CTAs, one read of each key tile for all rows) against tf_hy4_dsa_scores (one CTA per row, what
// the engine runs for steps under 8 rows today). Every byte of out[rows][nk] must match, including the -inf of the
// causal upper triangle; both outputs start sentinel-filled, so an unwritten element fails too. Then timings.
// One translation unit built from the real, patched source: hy4_flash.cu is #included.
// Build: tests/build-tests.sh test_dsa_decode_v2. Run: tests/bin/test_dsa_decode_v2 [--quick]  (exit 0 = all passed)
#include "hy4_flash.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static inline uint32_t next32() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 11); }
static inline float unif() { return (next32() & 0xffffff) / 16777216.0f * 2.0f - 1.0f; }
static inline uint16_t bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }

static void launch_v1(const __nv_bfloat16* q, const float* w, const __nv_bfloat16* kc, const int* pos, float* out, int rows, int64_t nk, float scale) {
  tf_hy4_dsa_scores<<<dim3(rows, (unsigned)((nk + 63) / 64)), 256>>>(q, w, kc, pos, out, nk, scale);
}
static void launch_v2(const __nv_bfloat16* q, const float* w, const __nv_bfloat16* kc, const int* pos, float* out, int rows, int64_t nk, float scale, int tpc) {
  const int grid_r = (rows + 7) / 8;
  if (tpc <= 0) tpc = (grid_r * ((nk + 511) / 512) >= 96) ? 8 : 1;  // dsaScoresV2's rule
  tf_hy4_dsa_scores_v2<<<dim3(grid_r, (unsigned)((nk + tpc * 64 - 1) / (tpc * 64))), 256>>>(q, w, kc, pos, out, rows, nk, scale, tpc);
}

int main(int argc, char** argv) {
  const bool quick = argc > 1 && !strcmp(argv[1], "--quick");
  const float scale = 1.0f / sqrtf(32.0f * 128.0f);
  const int64_t NK_MAX = 131072;
  // keys: bf16 in [-1,1); q: bf16 in [-1,1) with some heads scaled up; w: mixed signs (the head weights)
  std::vector<uint16_t> hk(NK_MAX * 128), hq(8 * 32 * 128);
  for (auto& v : hk) v = bf16(unif());
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = bf16(unif() * ((i / 128) % 5 == 0 ? 4.0f : 1.0f));
  std::vector<float> hw(8 * 32);
  for (auto& v : hw) v = unif() * 2.0f;
  __nv_bfloat16 *dk, *dq; float *dw, *o1, *o2; int* dpos;
  CK(cudaMalloc(&dk, hk.size() * 2)); CK(cudaMalloc(&dq, hq.size() * 2)); CK(cudaMalloc(&dw, hw.size() * 4));
  CK(cudaMalloc(&o1, 8 * NK_MAX * 4)); CK(cudaMalloc(&o2, 8 * NK_MAX * 4)); CK(cudaMalloc(&dpos, 4));
  CK(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
  std::vector<float> a(8 * NK_MAX), b(8 * NK_MAX);

  struct Case { int64_t nk; int64_t gap; };  // pos0 = nk - rows - gap (gap > 0: keys past the step, as a padded cache)
  std::vector<Case> cases = {{2049, 0}, {2050, 0}, {2056, 0}, {4100, 0}, {8192, 0}, {12345, 3}, {65536, 0}, {100352, 0},
                             {118101, 0}, {118113, 17}, {131072, 0}, {131072, 64}};
  if (quick) cases = {{2049, 0}, {8192, 0}, {118101, 0}};
  int fails = 0, checks = 0;
  for (const Case& c : cases) {
    for (int rows = 1; rows <= 8; ++rows) {
      for (int tpc : {0, 1, 8}) {
        const int p0 = (int)(c.nk - rows - c.gap);
        CK(cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(o1, 0x7f, rows * c.nk * 4)); CK(cudaMemset(o2, 0x7f, rows * c.nk * 4));  // sentinel 0x7f7f7f7f
        launch_v1(dq, dw, dk, dpos, o1, rows, c.nk, scale);
        launch_v2(dq, dw, dk, dpos, o2, rows, c.nk, scale, tpc);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(a.data(), o1, rows * c.nk * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), o2, rows * c.nk * 4, cudaMemcpyDeviceToHost));
        int64_t diff = 0, first = -1, sentinel = 0, finite = 0;
        for (int64_t i = 0; i < rows * c.nk; ++i) {
          uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
          if (ua == 0x7f7f7f7fu || ub == 0x7f7f7f7fu) ++sentinel;
          if (ua != ub) { if (first < 0) first = i; ++diff; }
          if (std::isfinite(a[i])) ++finite;
        }
        ++checks;
        const bool ok = diff == 0 && sentinel == 0 && finite > 0;
        if (!ok) {
          ++fails;
          printf("FAIL  nk=%-6lld rows=%d gap=%-3lld tpc=%d: %lld differing, %lld unwritten; first at row %lld key %lld (v1 %.9g v2 %.9g)\n",
                 (long long)c.nk, rows, (long long)c.gap, tpc, (long long)diff, (long long)sentinel,
                 first < 0 ? -1LL : (long long)(first / c.nk), first < 0 ? -1LL : (long long)(first % c.nk),
                 first < 0 ? 0.0 : a[first], first < 0 ? 0.0 : b[first]);
        }
      }
    }
    printf("%s nk=%-6lld gap=%-3lld rows 1..8 x tpc {rule,1,8}\n", fails ? "....." : "PASS ", (long long)c.nk, (long long)c.gap);
  }
  printf("%d checks, %d failed\n", checks, fails);

  if (!quick) {
    printf("\n=== timings (median of 25), decode at depth: v1 one CTA per row vs v2 8-row tensor-core CTAs ===\n");
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int64_t nk : {8192LL, 32768LL, 65536LL, 118101LL, 131072LL}) {
      for (int rows : {1, 2, 3, 5, 7}) {
        const int p0 = (int)(nk - rows);
        CK(cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice));
        float t[2];
        for (int which = 0; which < 2; ++which) {
          std::vector<float> ms;
          for (int it = 0; it < 26; ++it) {
            CK(cudaEventRecord(e0));
            if (which == 0) launch_v1(dq, dw, dk, dpos, o1, rows, nk, scale); else launch_v2(dq, dw, dk, dpos, o2, rows, nk, scale, 0);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float x; CK(cudaEventElapsedTime(&x, e0, e1)); if (it) ms.push_back(x);
          }
          std::sort(ms.begin(), ms.end()); t[which] = ms[ms.size() / 2];
        }
        printf("  nk=%-6lld rows=%d  v1 %7.1f us  v2 %7.1f us  (%.2fx; v2 reads keys at %.0f GB/s)\n", (long long)nk, rows,
               t[0] * 1e3, t[1] * 1e3, t[0] / t[1], nk * 256.0 / (t[1] * 1e-3) / 1e9);
      }
    }
  }
  return fails ? 1 : 0;
}

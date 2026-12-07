// Single-GPU bitwise harness for TF_HY4_SEQ_PARALLEL and TF_HY4_COMBINE_FIX.
// Build: tests/build-tests.sh sp_harness (relocatable-device-code link against hy4_flash.cu and moe_glue.cu).
// Run: tests/bin/sp_harness  (one GPU, ~2 GiB)
//
// SP check: the engine's replicated path (sum all rows -> hc_post -> hc_pre -> rmsnorm16) against 8 simulated
// ranks each running hc_post / hc_pre / rmsnorm16 on its block of ceil(n/8) rows (zero-padded), the block sum
// taken in the same rank order. The collective's own order (NCCL ring vs all-reduce) is outside this check: both
// paths use one fixed rank-order fp32 sum, so any mismatch here is a row-blocking bug (offsets, padding, post).
// Combine check: tf_moe_combine + tf_hy4_add_bf16 vs tf_hy4_combine_add (bitwise), and the one-expert combine at
// weight 1 vs y itself (bitwise except signed zeros, which are counted separately).
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>

extern "C" __global__ void tf_hy4_hc_pre(const __nv_bfloat16*, const float*, const float*, const float*, __nv_bfloat16*, float*, int64_t, int64_t, float, float, float);
extern "C" __global__ void tf_hy4_hc_post(__nv_bfloat16*, const __nv_bfloat16*, const float*, int64_t);
extern "C" __global__ void tf_hy4_rmsnorm16(const __nv_bfloat16*, int64_t, const __nv_bfloat16*, __nv_bfloat16*, int64_t, int64_t, float);
extern "C" __global__ void tf_hy4_add_bf16(__nv_bfloat16*, const __nv_bfloat16*, int64_t);
extern "C" __global__ void tf_hy4_combine_add(const __nv_bfloat16*, const float*, const __nv_bfloat16*, __nv_bfloat16*, int, int);
extern "C" __global__ void tf_moe_combine(const void*, int, const float*, void*, int, int, int);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

// out[r][d] = bf16(sum_w fp32(p[w][r][d])) in rank order; p rows `stride` apart per rank (the reduce's stand-in)
__global__ void rank_sum_rows(const __nv_bfloat16* p, int64_t rank_stride, int world, __nv_bfloat16* out, int64_t count) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float s = 0.f;
  for (int w = 0; w < world; ++w) s = __fadd_rn(s, __bfloat162float(p[w * rank_stride + i]));
  out[i] = __float2bfloat16_rn(s);
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float urand() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (float)((rng >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }
static std::vector<__nv_bfloat16> rbf(size_t n, float a) { std::vector<__nv_bfloat16> v(n); for (auto& x : v) x = __float2bfloat16(urand() * a); return v; }
static std::vector<float> rf(size_t n, float a, float b = 0.f) { std::vector<float> v(n); for (auto& x : v) x = urand() * a + b; return v; }
template <class T> static T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T) + 256)); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static T* zer(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T) + 256)); CK(cudaMemset(p, 0, n * sizeof(T) + 256)); return p; }
template <class T> static std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
static size_t diffs(const void* a, const void* b, size_t elems, size_t esz) {
  size_t d = 0; const char* x = (const char*)a; const char* y = (const char*)b;
  for (size_t i = 0; i < elems; ++i) d += memcmp(x + i * esz, y + i * esz, esz) != 0;
  return d;
}

static const int S = 4, W = 8;
static const float eps = 1e-5f, hc_eps = 1e-6f, mag = 2.f;

struct Hc { float *fn, *base, *scale; __nv_bfloat16* norm; };
static Hc mkHc(int64_t D) { return { up(rf(8 * S * D, 0.02f)), up(rf(8, 0.5f)), up(rf(2, 0.5f, 1.f)), up(rbf(D, 1.f)) }; }

// hc_pre + rmsnorm16 on `rows` rows of x into hn (and post), as engine.compute launches them (wide path, part 0)
static void preNorm(const __nv_bfloat16* x, const Hc& w, __nv_bfloat16* h, __nv_bfloat16* hn, float* post, int64_t rows, int64_t D) {
  tf_hy4_hc_pre<<<(unsigned)((rows + 3) / 4), 512>>>(x, w.fn, w.base, w.scale, h, post, rows, D, eps, hc_eps, mag);
  tf_hy4_rmsnorm16<<<(unsigned)rows, 256>>>(h, D, w.norm, hn, D, D, eps);
}
static void post(__nv_bfloat16* x, const __nv_bfloat16* f, const float* p, int64_t rows, int64_t D) {
  tf_hy4_hc_post<<<(unsigned)(rows * ((D + 1023) / 1024)), 128>>>(x, f, p, D);
}

static int spCheck(int64_t n, int64_t D) {
  const int64_t per = (n + W - 1) / W, n_pad = per * W;
  Hc a = mkHc(D), b = mkHc(D);
  auto hx = rbf(n * S * D, 1.f);
  std::vector<__nv_bfloat16> hp((size_t)W * n_pad * D, __float2bfloat16(0.f));  // rank partials, pad rows zero
  for (int w = 0; w < W; ++w) for (int64_t i = 0; i < n * D; ++i) hp[(size_t)w * n_pad * D + i] = __float2bfloat16(urand() * 0.3f);
  __nv_bfloat16* parts = up(hp);
  // replicated: every row on one "rank"
  __nv_bfloat16* x = up(hx);
  __nv_bfloat16 *h = zer<__nv_bfloat16>(n * D), *hn = zer<__nv_bfloat16>(n * D), *f = zer<__nv_bfloat16>(n * D), *hn2 = zer<__nv_bfloat16>(n * D);
  float *p1 = zer<float>(n * S), *p2 = zer<float>(n * S);
  preNorm(x, a, h, hn, p1, n, D);
  rank_sum_rows<<<(unsigned)((n * D + 255) / 256), 256>>>(parts, n_pad * D, W, f, n * D);
  post(x, f, p1, n, D);
  preNorm(x, b, h, hn2, p2, n, D);
  CK(cudaDeviceSynchronize());
  auto rx = down(x, n * S * D); auto rhn = down(hn, n * D); auto rhn2 = down(hn2, n * D); auto rp2 = down(p2, n * S);
  // 8 ranks, each its block
  __nv_bfloat16 *ghn = zer<__nv_bfloat16>(n_pad * D), *ghn2 = zer<__nv_bfloat16>(n_pad * D);
  std::vector<__nv_bfloat16> sx(n_pad * S * D); std::vector<float> sp2(n_pad * S);
  for (int r = 0; r < W; ++r) {
    const int64_t lo = r * per, mine = std::max<int64_t>(0, std::min<int64_t>(per, n - lo));
    std::vector<__nv_bfloat16> bx(per * S * D, __float2bfloat16(0.f));
    if (mine > 0) memcpy(bx.data(), hx.data() + lo * S * D, mine * S * D * sizeof(__nv_bfloat16));
    __nv_bfloat16* xb = up(bx);
    __nv_bfloat16 *hb = zer<__nv_bfloat16>(per * D), *fb = zer<__nv_bfloat16>(per * D);
    float *q1 = zer<float>(per * S), *q2 = zer<float>(per * S);
    preNorm(xb, a, hb, ghn + lo * D, q1, per, D);
    rank_sum_rows<<<(unsigned)((per * D + 255) / 256), 256>>>(parts + lo * D, n_pad * D, W, fb, per * D);  // reduce-scatter's block
    post(xb, fb, q1, per, D);
    preNorm(xb, b, hb, ghn2 + lo * D, q2, per, D);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(sx.data() + lo * S * D, xb, per * S * D * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sp2.data() + lo * S, q2, per * S * 4, cudaMemcpyDeviceToHost));
    cudaFree(xb); cudaFree(hb); cudaFree(fb); cudaFree(q1); cudaFree(q2);
  }
  auto shn = down(ghn, n * D); auto shn2 = down(ghn2, n * D);
  size_t dx = diffs(rx.data(), sx.data(), n * S * D, 2), dh = diffs(rhn.data(), shn.data(), n * D, 2),
         dh2 = diffs(rhn2.data(), shn2.data(), n * D, 2), dp = diffs(rp2.data(), sp2.data(), n * S, 4);
  // pad rows must stay finite (they are summed, normed and gathered, never read as real rows)
  size_t bad_pad = 0;
  for (int64_t i = n * S * D; i < n_pad * S * D; ++i) bad_pad += !std::isfinite(__bfloat162float(sx[i]));
  printf("SP n=%lld per=%lld: x %zu, hn %zu, hn2 %zu, post2 %zu mismatches; non-finite pad values %zu\n", (long long)n, (long long)per, dx, dh, dh2, dp, bad_pad);
  return (dx | dh | dh2 | dp | bad_pad) != 0;
}

static int combineCheck(int64_t n, int64_t D, int K) {
  auto y = up(rbf(n * K * D, 1.f)); auto sh = rbf(n * D, 1.f);
  for (size_t i = 0; i < sh.size(); i += 97) sh[i] = __float2bfloat16(-0.f);
  auto shared = up(sh);
  std::vector<float> w(n * K); for (auto& v : w) v = std::fabs(urand()); w[0] = 0.f;
  float* wts = up(w);
  __nv_bfloat16 *ref = zer<__nv_bfloat16>(n * D), *fused = zer<__nv_bfloat16>(n * D);
  dim3 g((unsigned)n, (unsigned)((D + 255) / 256));
  tf_moe_combine<<<g, 256>>>(y, 2, wts, ref, 2, K, (int)D);
  const int64_t n8 = n * D / 8;
  tf_hy4_add_bf16<<<(unsigned)((n8 + 127) / 128), 128>>>(ref, shared, n * D);
  tf_hy4_combine_add<<<g, 256>>>(y, wts, shared, fused, K, (int)D);
  // one expert at weight 1: combine vs y
  std::vector<float> ones(n, 1.f); float* o1 = up(ones);
  auto y1v = rbf(n * D, 1.f); for (size_t i = 0; i < y1v.size(); i += 89) y1v[i] = __float2bfloat16(-0.f);
  auto y1 = up(y1v); __nv_bfloat16* c1 = zer<__nv_bfloat16>(n * D);
  tf_moe_combine<<<g, 256>>>(y1, 2, o1, c1, 2, 1, (int)D);
  CK(cudaDeviceSynchronize());
  auto a = down(ref, n * D), b = down(fused, n * D), c = down(c1, n * D);
  size_t d_fold = diffs(a.data(), b.data(), n * D, 2), d_direct = 0, d_zero = 0;
  for (size_t i = 0; i < c.size(); ++i) {
    if (memcmp(&c[i], &y1v[i], 2) == 0) continue;
    if (__bfloat162float(c[i]) == 0.f && __bfloat162float(y1v[i]) == 0.f) ++d_zero; else ++d_direct;
  }
  printf("combine n=%lld K=%d: folded add %zu mismatches; one-expert direct %zu mismatches (+%zu signed-zero only)\n", (long long)n, K, d_fold, d_direct, d_zero);
  return (d_fold | d_direct) != 0;
}

int main() {
  const int64_t D = 6144;
  int fail = 0;
  fail |= spCheck(2048, D);
  fail |= spCheck(1642, D);  // a prompt's short last chunk: blocks of 206, the last rank 200 real rows
  fail |= spCheck(1024, D);
  fail |= combineCheck(2048, D, 8);
  fail |= combineCheck(1642, D, 8);
  printf(fail ? "FAIL\n" : "PASS\n");
  return fail;
}

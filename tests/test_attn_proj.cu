// TF_HY4_ATTN_PROJ harness: the patched production kernels against the production baseline, on the real Hy4 TP8
// shapes, rows 1..8. It compiles the patched hy4_flash.cu, qmmf.cu (the lane matmul the engine runs today, launched
// exactly as qmmf.zig's Lane.matmulOut does at decode: 16-row tile, the weight's own K slices met in a cluster) and
// modelopt_pack.cu (the packer weights.zig's linQ uses) into this one file, so nothing here is a copy that can drift.
//
// Every new output must be BIT-IDENTICAL to the baseline it replaces (the patch claims, and the engine relies on,
// exact equality): projections vs qmmf (+ tf_hy4_cast for q_b), norms vs tf_hy4_rmsnorm / tf_hy4_rmsnorm16 /
// tf_hy4_cast, the sharded path vs the replicated one. Then cold-L2 timings (48 MiB flush before each sample).
//
// Build on a Spark (in the cuda 13.3 container; same flags as the hy4_flash / qmmf fatbins, cuda_kernels.zig):
//   T=<patched TensorFold (0001 + 0002)>/zig/kernels/cuda
//   nvcc -O3 -std=c++20 --expt-relaxed-constexpr -gencode=arch=compute_121a,code=sm_121a \
//     -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
//     -D__CUDA_NO_HALF2_OPERATORS__ -I"$T" --ptxas-options=-v test_attn_proj.cu -o test_attn_proj
//   ./test_attn_proj            # exit 0 = every comparison bit-exact
// (-Xptxas -v: check tf_hy4_fp8_qkvg_m8 / tf_hy4_fp8_m8_* for spills and their registers a thread.)

#include "hy4_flash.cu"      // patched: tf_hy4_fp8_*, tf_hy4_qkv_postnorm*, tf_hy4_rmsnorm16_vec + the baseline norms
#include "qmmf.cu"           // tf_qmmf::qmmf_kernel<FP8, 16, 64, 1, 4, 4, F32, CLUSTER, false>
#include "modelopt_pack.cu"  // tf_pack_fp8_lane

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                         \
  do {                                                                                           \
    cudaError_t err_ = (expr);                                                                   \
    if (err_ != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

typedef __nv_bfloat16 bf16;

// ---------------------------------------------------------------------------------------------------------------
// Bench-only variants (not in the patch): what bit-exactness costs on o_proj (4 warps where qmmf has 2 slices) and
// whether two a-tiles a block (x read once per 16 columns) helps the fused q_a + kv_a + gate.
// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128) bench_o_wk4_rn2(const bf16* x, int ldx, const uint8_t* w, float s, void* y,
                                                       int M, int N, int K) {
  const int ga0 = blockIdx.x * 2;
  hy4_attn_proj::fp8_m8_tile<2, 4, true>(x, ldx, w, s, y, N, ga0, ga0 * 8, N, M, K);
}

__global__ void __launch_bounds__(256) bench_qkvg_rn2(const bf16* x, int ldx, const uint8_t* w_qa, float s_qa,
                                                      float* y_qa, int N_q, const uint8_t* w_kva, float s_kva,
                                                      float* y_kva, int N_kv, const uint8_t* w_g, float s_g,
                                                      float* y_g, int N_g, int M, int K) {
  const int b_q = N_q >> 4, b_kv = N_kv >> 4, bid = blockIdx.x;
  if (bid < b_q) {
    hy4_attn_proj::fp8_m8_tile<2, 8, false>(x, ldx, w_qa, s_qa, y_qa, N_q, bid * 2, bid * 16, N_q, M, K);
  } else if (bid < b_q + b_kv) {
    const int lb = bid - b_q;
    hy4_attn_proj::fp8_m8_tile<2, 8, false>(x, ldx, w_kva, s_kva, y_kva, N_kv, lb * 2, lb * 16, N_kv, M, K);
  } else {
    const int lb = bid - b_q - b_kv;
    hy4_attn_proj::fp8_m8_tile<2, 8, false>(x, ldx, w_g, s_g, y_g, N_g, lb * 2, lb * 16, N_g, M, K);
  }
}

__global__ void flush_l2_kernel(uint4* buf, int64_t n4, uint32_t seed) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    uint4 v = buf[i];
    v.x ^= seed;
    buf[i] = v;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Host: weights as weights.zig's linQ makes them (fp8.zig quantize: one scale amax/448, e4m3 round-to-nearest-even,
// saturating), packed on the device by the production tf_pack_fp8_lane into padded(n) = 128-row multiples.
// ---------------------------------------------------------------------------------------------------------------
static uint16_t f32_to_bf16_bits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_bits_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}

// fp8.zig encode
static uint8_t encode_e4m3(float x) {
  const uint8_t sign = (x < 0.0f || (x == 0.0f && std::signbit(x))) ? 0x80u : 0x00u;
  const float a = std::fabs(x);
  if (!(a < 448.0f)) return static_cast<uint8_t>(sign | 0x7Eu);
  if (a < 0.015625f) {
    const float v = a * 512.0f;
    float fl = std::floor(v);
    const float d = v - fl;
    if (d > 0.5f || (d == 0.5f && (static_cast<int>(fl) & 1) == 1)) fl += 1.0f;
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(fl));
  }
  uint32_t bits;
  std::memcpy(&bits, &a, 4);
  int ee = static_cast<int>(bits >> 23) - 127;
  const uint32_t mant = bits & 0x7FFFFFu;
  uint32_t m = mant >> 20;
  const uint32_t rest = mant & 0xFFFFFu;
  if (rest > 0x80000u || (rest == 0x80000u && (m & 1u) == 1u)) m += 1u;
  if (m == 8u) {
    m = 0u;
    ee += 1;
  }
  if (ee > 8 || (ee == 8 && m == 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
  return static_cast<uint8_t>(sign | static_cast<uint8_t>((ee + 7) << 3) | static_cast<uint8_t>(m));
}

// qmmf.zig splitK (a weight's K slices from its shape; the engine's weights are not pinned)
static int qmmf_slices(int n, int k) {
  const int tiles = (n + 63) / 64, groups = k / 64;
  int sk = 1;
  while (sk < 8 && tiles * sk < 192 && groups % (sk * 2) == 0 && groups / (sk * 2) >= 8) sk *= 2;
  return sk;
}

struct DevW {
  int N, K, npad, sk;
  float scale;
  uint8_t* codes;  // packed lane layout
};

static DevW make_weight(int N, int K, std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 0.05f);
  std::vector<float> vals(static_cast<size_t>(N) * K);
  float amax = 0.0f;
  for (auto& v : vals) {
    v = bf16_bits_to_f32(f32_to_bf16_bits(dist(rng)));
    amax = std::max(amax, std::fabs(v));
  }
  const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
  std::vector<uint8_t> raw(vals.size());
  for (size_t i = 0; i < vals.size(); ++i) raw[i] = encode_e4m3(vals[i] / scale);
  const int npad = (N + 127) / 128 * 128;
  uint8_t *d_raw = nullptr, *d_packed = nullptr;
  CHECK_CUDA(cudaMalloc(&d_raw, raw.size()));
  CHECK_CUDA(cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
  const long long total = static_cast<long long>(npad) * K;
  CHECK_CUDA(cudaMalloc(&d_packed, total));
  tf_pack_fp8_lane<<<static_cast<unsigned>((total + 255) / 256), 256>>>(d_raw, d_packed, N, K, total);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaFree(d_raw));
  return {N, K, npad, qmmf_slices(N, K), scale, d_packed};
}

// qmmf.zig Lane.matmulOut for an .fp8 weight at M <= 16 on sm_90+: qmmf_kernel<FP8, 16, 64, 1, 4, 4, F32, sk > 1, 0>,
// grid (ceil(N/64), 1, sk), 128 threads, sharedBytes(.fp8, 16) = 24 KiB, cluster (1, 1, sk), band 1, no partials.
template <bool F32>
static void run_qmmf(const DevW& w, const bf16* x, int ldx, void* y, int M) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((w.N + 63) / 64, 1, w.sk);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = 24576;
  cfg.stream = 0;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = w.sk;
  cfg.attrs = attr;
  cfg.numAttrs = w.sk > 1 ? 1 : 0;
  const int ld = M == 1 ? w.K : ldx;
  if (w.sk > 1) {
    CHECK_CUDA(cudaLaunchKernelEx(&cfg, tf_qmmf::qmmf_kernel<tf_qmmf::FP8, 16, 64, 1, 4, 4, F32, true, false>, x,
                                  (const unsigned char*)w.codes, (const uint8_t*)nullptr, w.scale, y, (float*)nullptr,
                                  M, w.N, w.K, w.sk, w.npad, ld, 1));
  } else {
    CHECK_CUDA(cudaLaunchKernelEx(&cfg, tf_qmmf::qmmf_kernel<tf_qmmf::FP8, 16, 64, 1, 4, 4, F32, false, false>, x,
                                  (const unsigned char*)w.codes, (const uint8_t*)nullptr, w.scale, y, (float*)nullptr,
                                  M, w.N, w.K, w.sk, w.npad, ld, 1));
  }
}

// cuda.zig fp8M8: tf_hy4_fp8_m8_wk{sk}_{f32,bf16}, grid N / (8 RN), sk * 32 threads (RN 2 when sk is 2)
static void run_m8(const DevW& w, int sk, const bf16* x, int ldx, void* y, int M, bool bf16_out) {
  const int rn = sk == 2 ? 2 : 1;
  const dim3 grid(w.N / (8 * rn)), block(sk * 32);
  const int ld = M == 1 ? w.K : ldx;
  const uint8_t* c = w.codes;
  if (sk == 2 && bf16_out) tf_hy4_fp8_m8_wk2_bf16<<<grid, block>>>(x, ld, c, w.scale, y, M, w.N, w.K);
  else if (sk == 2) tf_hy4_fp8_m8_wk2_f32<<<grid, block>>>(x, ld, c, w.scale, y, M, w.N, w.K);
  else if (sk == 4 && bf16_out) tf_hy4_fp8_m8_wk4_bf16<<<grid, block>>>(x, ld, c, w.scale, y, M, w.N, w.K);
  else if (sk == 4) tf_hy4_fp8_m8_wk4_f32<<<grid, block>>>(x, ld, c, w.scale, y, M, w.N, w.K);
  else if (sk == 8 && bf16_out) tf_hy4_fp8_m8_wk8_bf16<<<grid, block>>>(x, ld, c, w.scale, y, M, w.N, w.K);
  else if (sk == 8) tf_hy4_fp8_m8_wk8_f32<<<grid, block>>>(x, ld, c, w.scale, y, M, w.N, w.K);
  else {
    std::fprintf(stderr, "no tf_hy4_fp8_m8 kernel for %d slices\n", sk);
    std::exit(2);
  }
}

template <typename T>
static std::vector<T> download(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK_CUDA(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

static bool g_ok = true;

// Bitwise equality of n elements of T (fp32 or bf16 bits); prints mismatches and the largest difference.
template <typename T>
static void expect_same(const char* what, int M, const T* d_got, const T* d_ref, size_t n) {
  const std::vector<T> got = download(d_got, n), ref = download(d_ref, n);
  size_t bad = 0, first = 0;
  double worst = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (std::memcmp(&got[i], &ref[i], sizeof(T)) == 0) continue;
    if (bad++ == 0) first = i;
    double a, b;
    if constexpr (sizeof(T) == 2) {
      uint16_t ga, rb;
      std::memcpy(&ga, &got[i], 2);
      std::memcpy(&rb, &ref[i], 2);
      a = bf16_bits_to_f32(ga);
      b = bf16_bits_to_f32(rb);
    } else {
      float ga, rb;
      std::memcpy(&ga, &got[i], 4);
      std::memcpy(&rb, &ref[i], 4);
      a = ga;
      b = rb;
    }
    worst = std::max(worst, std::fabs(a - b));
  }
  if (bad) {
    g_ok = false;
    std::printf("  FAIL %-26s M=%d: %zu of %zu differ (first at %zu, max |diff| %.3e)\n", what, M, bad, n, first, worst);
  }
}

template <typename Fn>
static float time_cold_us(uint4* flush, int64_t flush_n4, Fn fn) {
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  const int fgrid = static_cast<int>((flush_n4 + 255) / 256);
  for (int i = 0; i < 3; ++i) {
    flush_l2_kernel<<<fgrid, 256>>>(flush, flush_n4, static_cast<uint32_t>(i + 1));
    fn();
  }
  std::vector<float> t(25);
  for (size_t i = 0; i < t.size(); ++i) {
    flush_l2_kernel<<<fgrid, 256>>>(flush, flush_n4, static_cast<uint32_t>(i + 101));
    CHECK_CUDA(cudaEventRecord(e0));
    fn();  // queued behind the flush, so the events see GPU time and inter-kernel gaps, not host launch latency
    CHECK_CUDA(cudaEventRecord(e1));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    t[i] = ms * 1000.0f;
  }
  CHECK_CUDA(cudaEventDestroy(e0));
  CHECK_CUDA(cudaEventDestroy(e1));
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

int main() {
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s sm_%d%d, %d SMs, L2 %.1f MiB\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              prop.l2CacheSize / 1048576.0);

  // Hy4 at TP8 (engine.attendList): hidden 6144, q_lora 2048, kv row 576 (512 + 64 rope), 8 local heads x 256
  constexpr int HD = 6144, QR = 2048, KV = 576, OIN = 8 * 256, MAXM = 8, WORLD = 8;
  constexpr float EPS = 1e-6f;

  std::mt19937 rng(12345);
  std::printf("quantizing and packing the five projections (tf_pack_fp8_lane)...\n");
  const DevW w_qa = make_weight(QR, HD, rng), w_kva = make_weight(KV, HD, rng), w_g = make_weight(OIN, HD, rng);
  const DevW w_qb = make_weight(OIN, QR, rng), w_o = make_weight(HD, OIN, rng);
  std::printf("qmmf K slices: q_a %d, kv_a %d, gate %d, q_b %d, o %d (the engine's fast path needs 8, 8, 8, then 2/4/8)\n",
              w_qa.sk, w_kva.sk, w_g.sk, w_qb.sk, w_o.sk);
  if (w_qa.sk != 8 || w_kva.sk != 8 || w_g.sk != 8 || (w_qb.sk != 2 && w_qb.sk != 4 && w_qb.sk != 8) ||
      (w_o.sk != 2 && w_o.sk != 4 && w_o.sk != 8)) {
    std::printf("FAIL: these shapes would not take the fast path\n");
    return 1;
  }

  std::normal_distribution<float> xd(0.0f, 1.0f);
  std::uniform_real_distribution<float> nw(0.5f, 1.5f);
  auto bf16_dev = [&](size_t n, bool norm_weight) {
    std::vector<uint16_t> h(n);
    for (auto& v : h) v = f32_to_bf16_bits(norm_weight ? nw(rng) : xd(rng));
    bf16* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * 2));
    CHECK_CUDA(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
    return d;
  };
  auto f32_buf = [](size_t n) {
    float* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * 4));
    CHECK_CUDA(cudaMemset(d, 0xFF, n * 4));  // NaN fill: an unwritten element can never compare equal
    return d;
  };
  auto bf16_buf = [](size_t n) {
    bf16* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * 2));
    CHECK_CUDA(cudaMemset(d, 0xFF, n * 2));
    return d;
  };

  bf16* h_in = bf16_dev(MAXM * HD, false);  // the layer's hyper-connection output, before in_norm
  bf16* w_in = bf16_dev(HD, true);
  bf16* w_qn = bf16_dev(QR, true);
  bf16* w_kvn = bf16_dev(512, true);
  bf16* o_in = bf16_dev(MAXM * OIN, false);  // the gated attention output, o_proj's input

  bf16 *hn_ref = bf16_buf(MAXM * HD), *hn_new = bf16_buf(MAXM * HD);
  float *qa_ref = f32_buf(MAXM * QR), *qa_new = f32_buf(MAXM * QR);
  float *kv_ref = f32_buf(MAXM * KV), *kv_new = f32_buf(MAXM * KV);
  float *g_ref = f32_buf(MAXM * OIN), *g_new = f32_buf(MAXM * OIN), *g_sep = f32_buf(MAXM * OIN);
  bf16 *qr_ref = bf16_buf(MAXM * QR), *qr_new = bf16_buf(MAXM * QR), *qr_sh = bf16_buf(MAXM * QR);
  bf16 *rows_ref = bf16_buf(MAXM * KV), *rows_new = bf16_buf(MAXM * KV), *rows_sh = bf16_buf(MAXM * KV);
  float* qf_ref = f32_buf(MAXM * OIN);
  bf16 *q_ref = bf16_buf(MAXM * OIN), *q_new = bf16_buf(MAXM * OIN);
  bf16 *po_ref = bf16_buf(MAXM * HD), *po_new = bf16_buf(MAXM * HD), *po_b4 = bf16_buf(MAXM * HD);
  float *qa_b2 = f32_buf(MAXM * QR), *kv_b2 = f32_buf(MAXM * KV), *g_b2 = f32_buf(MAXM * OIN);
  const int q_loc = QR / WORLD, kv_loc = KV / WORLD, loc_w = q_loc + kv_loc;  // 256 + 72 a rank
  float* all = f32_buf(static_cast<size_t>(WORLD) * MAXM * loc_w);

  std::printf("\n=== bit-exactness, rows 1..%d (each line below is a failure) ===\n", MAXM);
  for (int M = 1; M <= MAXM; ++M) {
    // in_norm: tf_hy4_rmsnorm16 vs the staged copy
    tf_hy4_rmsnorm16<<<M, 256>>>(h_in, HD, w_in, hn_ref, HD, HD, EPS);
    tf_hy4_rmsnorm16_vec<<<M, 256>>>(h_in, HD, w_in, hn_new, HD, HD, EPS);
    // q_a, kv_a, gate: qmmf x3 vs the fused launch, both on the baseline's hn
    run_qmmf<true>(w_qa, hn_ref, HD, qa_ref, M);
    run_qmmf<true>(w_kva, hn_ref, HD, kv_ref, M);
    run_qmmf<true>(w_g, hn_ref, HD, g_ref, M);
    tf_hy4_fp8_qkvg_m8<<<(QR + KV + OIN) / 8, 256>>>(hn_ref, HD, w_qa.codes, w_qa.scale, qa_new, QR,
                                                    w_kva.codes, w_kva.scale, kv_new, KV, w_g.codes, w_g.scale,
                                                    g_new, OIN, M, HD);
    run_m8(w_g, 8, hn_ref, HD, g_sep, M, false);  // the gate alone (=2)
    // norms after q_a / kv_a: rmsNorm + rmsNorm(512 of 576) + castRows(64) vs one launch
    tf_hy4_rmsnorm<<<M, 256>>>(qa_ref, QR, w_qn, qr_ref, QR, QR, EPS);
    tf_hy4_rmsnorm<<<M, 256>>>(kv_ref, KV, w_kvn, rows_ref, KV, 512, EPS);
    tf_hy4_cast<<<M, 256>>>(kv_ref + 512, KV, rows_ref + 512, KV, 64);
    tf_hy4_qkv_postnorm<<<2 * M, 256>>>(qa_ref, kv_ref, w_qn, w_kvn, qr_new, rows_new, M, QR, EPS);
    // =2: eight ranks' column cuts into [rank][M][328], then the sharded norms
    for (int r = 0; r < WORLD; ++r)
      tf_hy4_fp8_qakva_shard_m8<<<loc_w / 8, 256>>>(hn_ref, HD, w_qa.codes, w_qa.scale, r * q_loc, q_loc, w_kva.codes,
                                                     w_kva.scale, r * kv_loc, kv_loc,
                                                     all + static_cast<size_t>(r) * M * loc_w, M, HD);
    tf_hy4_qkv_postnorm_sharded<<<2 * M, 256>>>(all, w_qn, w_kvn, qr_sh, rows_sh, M, QR, q_loc, kv_loc, EPS);
    // q_b: qmmf fp32 + tf_hy4_cast vs bf16 straight out
    run_qmmf<true>(w_qb, qr_ref, QR, qf_ref, M);
    tf_hy4_cast<<<M, 256>>>(qf_ref, OIN, q_ref, OIN, OIN);
    run_m8(w_qb, w_qb.sk, qr_ref, QR, q_new, M, true);
    // o_proj: qmmf bf16 vs fp8M8 in o's own slices
    run_qmmf<false>(w_o, o_in, OIN, po_ref, M);
    run_m8(w_o, w_o.sk, o_in, OIN, po_new, M, true);
    // bench variants, checked too: RN 2 qkvg is still exact; o in 4 warps is not (qmmf sums o in 2 slices)
    bench_qkvg_rn2<<<(QR + KV + OIN) / 16, 256>>>(hn_ref, HD, w_qa.codes, w_qa.scale, qa_b2, QR, w_kva.codes,
                                                  w_kva.scale, kv_b2, KV, w_g.codes, w_g.scale, g_b2, OIN, M, HD);
    bench_o_wk4_rn2<<<HD / 16, 128>>>(o_in, OIN, w_o.codes, w_o.scale, po_b4, M, HD, OIN);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    expect_same("in_norm rmsnorm16_vec", M, hn_new, hn_ref, (size_t)M * HD);
    expect_same("q_a (fused)", M, qa_new, qa_ref, (size_t)M * QR);
    expect_same("kv_a (fused)", M, kv_new, kv_ref, (size_t)M * KV);
    expect_same("gate (fused)", M, g_new, g_ref, (size_t)M * OIN);
    expect_same("gate (alone, wk8)", M, g_sep, g_ref, (size_t)M * OIN);
    expect_same("qkv_postnorm qr", M, qr_new, qr_ref, (size_t)M * QR);
    expect_same("qkv_postnorm kv rows", M, rows_new, rows_ref, (size_t)M * KV);
    expect_same("sharded qr", M, qr_sh, qr_ref, (size_t)M * QR);
    expect_same("sharded kv rows", M, rows_sh, rows_ref, (size_t)M * KV);
    expect_same("q_b bf16", M, q_new, q_ref, (size_t)M * OIN);
    expect_same("o_proj bf16", M, po_new, po_ref, (size_t)M * HD);
    expect_same("bench qkvg RN2: q_a", M, qa_b2, qa_ref, (size_t)M * QR);
    expect_same("bench qkvg RN2: kv_a", M, kv_b2, kv_ref, (size_t)M * KV);
    expect_same("bench qkvg RN2: gate", M, g_b2, g_ref, (size_t)M * OIN);
    {  // informational: o_proj in 4 warps (first draft's choice) vs qmmf's 2 slices
      const auto a = download(po_b4, (size_t)M * HD), b = download(po_ref, (size_t)M * HD);
      size_t diff = 0;
      for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 2) != 0;
      std::printf("  info: o_proj in 4 warps differs from qmmf in %zu of %zu bf16 values at M=%d (expected: != 0)\n",
                  diff, a.size(), M);
    }
  }
  std::printf("bit-exactness: %s\n", g_ok ? "PASS (every comparison identical)" : "FAIL");

  constexpr int64_t FLUSH_BYTES = 48LL << 20;
  uint4* flush = nullptr;
  CHECK_CUDA(cudaMalloc(&flush, FLUSH_BYTES));
  CHECK_CUDA(cudaMemset(flush, 0, FLUSH_BYTES));
  const int64_t FN4 = FLUSH_BYTES / 16;
  const double mb_qkvg = double(QR + KV + OIN) * HD / 1e6, mb_qb = double(OIN) * QR / 1e6, mb_o = double(HD) * OIN / 1e6;

  std::printf("\n=== cold-L2 timings, median of 25 (us; GB/s on the weight bytes) ===\n");
  for (int M : {1, 2, 4, 7, 8}) {
    const float in_ref = time_cold_us(flush, FN4, [&] { tf_hy4_rmsnorm16<<<M, 256>>>(h_in, HD, w_in, hn_ref, HD, HD, EPS); });
    const float in_new = time_cold_us(flush, FN4, [&] { tf_hy4_rmsnorm16_vec<<<M, 256>>>(h_in, HD, w_in, hn_new, HD, HD, EPS); });
    const float p_ref = time_cold_us(flush, FN4, [&] {
      run_qmmf<true>(w_qa, hn_ref, HD, qa_ref, M);
      run_qmmf<true>(w_kva, hn_ref, HD, kv_ref, M);
      run_qmmf<true>(w_g, hn_ref, HD, g_ref, M);
    });
    const float p_new = time_cold_us(flush, FN4, [&] {
      tf_hy4_fp8_qkvg_m8<<<(QR + KV + OIN) / 8, 256>>>(hn_ref, HD, w_qa.codes, w_qa.scale, qa_new, QR, w_kva.codes,
                                                      w_kva.scale, kv_new, KV, w_g.codes, w_g.scale, g_new, OIN, M, HD);
    });
    const float p_rn2 = time_cold_us(flush, FN4, [&] {
      bench_qkvg_rn2<<<(QR + KV + OIN) / 16, 256>>>(hn_ref, HD, w_qa.codes, w_qa.scale, qa_b2, QR, w_kva.codes,
                                                    w_kva.scale, kv_b2, KV, w_g.codes, w_g.scale, g_b2, OIN, M, HD);
    });
    const float n_ref = time_cold_us(flush, FN4, [&] {
      tf_hy4_rmsnorm<<<M, 256>>>(qa_ref, QR, w_qn, qr_ref, QR, QR, EPS);
      tf_hy4_rmsnorm<<<M, 256>>>(kv_ref, KV, w_kvn, rows_ref, KV, 512, EPS);
      tf_hy4_cast<<<M, 256>>>(kv_ref + 512, KV, rows_ref + 512, KV, 64);
    });
    const float n_new = time_cold_us(flush, FN4, [&] {
      tf_hy4_qkv_postnorm<<<2 * M, 256>>>(qa_ref, kv_ref, w_qn, w_kvn, qr_new, rows_new, M, QR, EPS);
    });
    const float b_ref = time_cold_us(flush, FN4, [&] {
      run_qmmf<true>(w_qb, qr_ref, QR, qf_ref, M);
      tf_hy4_cast<<<M, 256>>>(qf_ref, OIN, q_ref, OIN, OIN);
    });
    const float b_new = time_cold_us(flush, FN4, [&] { run_m8(w_qb, w_qb.sk, qr_ref, QR, q_new, M, true); });
    const float o_ref = time_cold_us(flush, FN4, [&] { run_qmmf<false>(w_o, o_in, OIN, po_ref, M); });
    const float o_new = time_cold_us(flush, FN4, [&] { run_m8(w_o, w_o.sk, o_in, OIN, po_new, M, true); });
    const float o_b4 = time_cold_us(flush, FN4, [&] {
      bench_o_wk4_rn2<<<HD / 16, 128>>>(o_in, OIN, w_o.codes, w_o.scale, po_b4, M, HD, OIN);
    });
    const float sh = time_cold_us(flush, FN4, [&] {
      tf_hy4_fp8_qakva_shard_m8<<<loc_w / 8, 256>>>(hn_ref, HD, w_qa.codes, w_qa.scale, 0, q_loc, w_kva.codes,
                                                     w_kva.scale, 0, kv_loc, all, M, HD);
    });
    const float gs = time_cold_us(flush, FN4, [&] { run_m8(w_g, 8, hn_ref, HD, g_sep, M, false); });
    const float ref = in_ref + p_ref + n_ref + b_ref + o_ref, now = in_new + p_new + n_new + b_new + o_new;
    std::printf("M=%d\n", M);
    std::printf("  in_norm                 %7.1f -> %7.1f\n", in_ref, in_new);
    std::printf("  q_a+kv_a+gate %6.2f MB %7.1f -> %7.1f (%5.0f GB/s)   bench RN2 %7.1f\n", mb_qkvg, p_ref, p_new,
                mb_qkvg * 1e3 / p_new, p_rn2);
    std::printf("  q/kv norms + rope cast  %7.1f -> %7.1f\n", n_ref, n_new);
    std::printf("  q_b (+cast)   %6.2f MB %7.1f -> %7.1f (%5.0f GB/s)\n", mb_qb, b_ref, b_new, mb_qb * 1e3 / b_new);
    std::printf("  o_proj        %6.2f MB %7.1f -> %7.1f (%5.0f GB/s)   bench 4 warps (not exact) %7.1f\n", mb_o,
                o_ref, o_new, mb_o * 1e3 / o_new, o_b4);
    std::printf("  =2 compute: q_a+kv_a cut %7.1f + gate %7.1f (plus the 9 KiB-at-7-rows all-gather, not timed here)\n",
                sh, gs);
    std::printf("  layer total             %7.1f -> %7.1f  (x84 layers a round: %+.2f ms; isolated kernels, cold L2)\n",
                ref, now, (now - ref) * 84.0 / 1000.0);
  }
  std::printf("\nResult: %s\n", g_ok ? "PASS" : "FAIL");
  return g_ok ? 0 : 1;
}

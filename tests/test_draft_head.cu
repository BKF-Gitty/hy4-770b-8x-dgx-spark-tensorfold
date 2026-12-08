// TF_HY4_DRAFT_HEAD GPU verification & timing harness.
// Includes the real, patched hy4_flash.cu directly so nothing tested below can drift from production kernels.
//
// Verifies:
//   1. Quantizer (tf_hy4_quant_rows_fp8) on real shape (15104 x 6144, vectorized) and odd shape (37 x 6133, scalar):
//      - round-trip error bounds for every finite entry
//      - zero rows (+0.0, -0.0), ultra-tiny rows (1e-35 <= 1e-30 guard), tiny normal rows (1e-20),
//        huge rows (BF16 max ~3.39e38), single-impulse rows, non-finite sanitization (NaN/+-Inf)
//      - zero E4M3 NaN codes (0x7F/0xFF) anywhere, finite positive scales everywhere
//      - close agreement with independent host E4M3 encoder (matching fp8.zig)
//   2. FP8 GEMV/GEMM (tf_hy4_fp8_head_{m1,m4,m7}) + tf_hy4_argmax_local against FP64 host reference
//      computed from the GPU-quantized FP8 codes and scales (tight tolerance, sentinel-filled outputs).
//   3. Argmax agreement vs BF16 GEMV on realistic LLM unembedding + hidden-state distribution (128 rows, M=1).
//   4. Determinism across 10 runs (identical bytes of logits + argmax pairs), quantizer determinism (2 runs),
//      and CUDA graph capture + replay bitwise identity vs eager execution.
//   5. Timings (median of 25) BF16 vs FP8 at M=1 (N=15104, K=6144), plus one-time load quantizer timing.
//
// Build: tests/build-tests.sh test_draft_head
// Run:   tests/bin/test_draft_head [--quick]   (exit 0 only if every check passes)

#include "hy4_flash.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                                   \
  do {                                                                                                     \
    cudaError_t err_ = (expr);                                                                             \
    if (err_ != cudaSuccess) {                                                                             \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,                      \
                   cudaGetErrorString(err_));                                                              \
      std::exit(2);                                                                                        \
    }                                                                                                      \
  } while (0)

// ============================================================================
// BF16 reference GEMV/GEMM kernel (4-warp streaming structure, FP32 accumulation)
// ============================================================================
template <int BM>
__global__ void __launch_bounds__(128) test_bf16_head_ref_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, float* __restrict__ y,
    int M, int N, int K, int ldx) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = (int)blockIdx.x * 4 + warp;
  const int m0 = (int)blockIdx.y * BM;
  if (n >= N || m0 >= M) return;
  const int m_cnt = (M - m0 < BM) ? (M - m0) : BM;

  float acc[BM];
#pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  if ((K & 7) == 0 && (((uintptr_t)w | (uintptr_t)x) & 15) == 0) {
    const int k8_end = K >> 3;
    const uint4* wp = reinterpret_cast<const uint4*>(w + (int64_t)n * K);
    for (int k8 = lane; k8 < k8_end; k8 += 32) {
      const uint4 wr = hy4_fp8_head::ld_cs_u4(wp + k8);
      const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wr);
      float wf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wh[j]);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)(m0 + m) * ldx) + k8);
          const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xr);
          float a = acc[m];
#pragma unroll
          for (int j = 0; j < 8; ++j) a = __fmaf_rn(wf[j], __bfloat162float(xh[j]), a);
          acc[m] = a;
        }
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      const float wf = __bfloat162float(w[(int64_t)n * K + k]);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) acc[m] = __fmaf_rn(wf, __bfloat162float(x[(int64_t)(m0 + m) * ldx + k]), acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) y[(int64_t)(m0 + m) * N + n] = v;
    }
  }
}

static void launch_fp8_head_test(const __nv_bfloat16* d_x, const uint8_t* d_w, const float* d_scales, float* d_y,
                                 int M, int N, int K, int ldx, cudaStream_t stream = 0) {
  if (M == 1) {
    tf_hy4_fp8_head_m1<<<(N + 15) / 16, 128, 0, stream>>>(d_x, d_w, d_scales, d_y, M, N, K, K);
  } else if (M >= 5 && M <= 7) {
    tf_hy4_fp8_head_m7<<<(N + 7) / 8, 128, 0, stream>>>(d_x, d_w, d_scales, d_y, M, N, K, ldx);
  } else {
    dim3 grid((N + 15) / 16, (M + 3) / 4, 1);
    tf_hy4_fp8_head_m4<<<grid, 128, 0, stream>>>(d_x, d_w, d_scales, d_y, M, N, K, ldx);
  }
}

static void launch_bf16_ref_test(const __nv_bfloat16* d_x, const __nv_bfloat16* d_w, float* d_y,
                                 int M, int N, int K, int ldx, cudaStream_t stream = 0) {
  if (M == 1) {
    test_bf16_head_ref_kernel<1><<<(N + 3) / 4, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K, ldx);
  } else if (M <= 7) {
    test_bf16_head_ref_kernel<7><<<(N + 3) / 4, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K, ldx);
  } else {
    dim3 grid((N + 3) / 4, (M + 3) / 4, 1);
    test_bf16_head_ref_kernel<4><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K, ldx);
  }
}

// ============================================================================
// Independent host BF16 / E4M3 helpers (matching fp8.zig)
// ============================================================================
static inline uint16_t f32_to_bf16_bits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline float decode_e4m3_host(uint8_t c) {
  const int e = (c >> 3) & 0xF;
  const float m = static_cast<float>(c & 7);
  const float v = (e == 0) ? (m * (1.0f / 512.0f)) : ((1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7));
  return (c & 0x80u) ? -v : v;
}

static inline float rne_host(float v) {
  float f = std::floor(v);
  float d = v - f;
  if (d > 0.5f || (d == 0.5f && std::fmod(f, 2.0f) == 1.0f)) return f + 1.0f;
  return f;
}

static inline uint8_t encode_e4m3_host(float x) {
  const uint8_t sign = (x < 0.0f || (x == 0.0f && std::signbit(x))) ? 0x80u : 0x00u;
  const float a = std::fabs(x);
  if (!(a < 448.0f)) return sign | 0x7Eu;
  if (a < 0x1p-6f) return sign | static_cast<uint8_t>(rne_host(a * 512.0f));
  uint32_t bits;
  std::memcpy(&bits, &a, sizeof(bits));
  int ee = static_cast<int>(bits >> 23) - 127;
  const uint32_t mant = bits & 0x7FFFFFu;
  uint32_t m = mant >> 20;
  const uint32_t rest = mant & 0xFFFFFu;
  if (rest > 0x80000u || (rest == 0x80000u && (m & 1u))) m += 1u;
  if (m == 8u) {
    m = 0u;
    ee += 1;
  }
  if (ee > 8 || (ee == 8 && m == 7u)) return sign | 0x7Eu;
  return static_cast<uint8_t>(sign | ((ee + 7) << 3) | m);
}

// ============================================================================
// 1. Quantizer verification (tf_hy4_quant_rows_fp8)
// ============================================================================
static bool test_quantizer_shape(int N, int K, const char* label) {
  std::mt19937 rng(2026 + N + K);
  std::normal_distribution<float> nd(0.0f, 0.05f);
  std::vector<uint16_t> h_w((size_t)N * K);

  for (int r = 0; r < N; ++r) {
    uint16_t* row = &h_w[(size_t)r * K];
    if (r == 0) {
      // +0.0 zero row
      std::fill(row, row + K, static_cast<uint16_t>(0x0000u));
    } else if (r == 1) {
      // -0.0 zero row
      std::fill(row, row + K, static_cast<uint16_t>(0x8000u));
    } else if (r == 2) {
      // ultra-tiny row (<= 1e-30 guard -> quantizes to 0, scale=1.0)
      for (int c = 0; c < K; ++c) row[c] = f32_to_bf16_bits(nd(rng) * 1e-35f);
    } else if (r == 3) {
      // tiny normal row (> 1e-30 -> preserves signal)
      for (int c = 0; c < K; ++c) row[c] = f32_to_bf16_bits(nd(rng) * 1e-20f);
    } else if (r == 4) {
      // huge row near BF16 max (~3.3895e38f)
      for (int c = 0; c < K; ++c) {
        if (c == 0) row[c] = 0x7F7Fu;       // +BF16 max (~3.38953139e38)
        else if (c == 1) row[c] = 0xFF7Fu;  // -BF16 max
        else row[c] = f32_to_bf16_bits(nd(rng) * 1e37f);
      }
    } else if (r == 5) {
      // huge moderate row (1e20)
      for (int c = 0; c < K; ++c) row[c] = f32_to_bf16_bits(nd(rng) * 1e20f);
    } else if (r == 6) {
      // single impulse (exact representable peak)
      std::fill(row, row + K, static_cast<uint16_t>(0x0000u));
      row[K / 2] = f32_to_bf16_bits(1.0f);
    } else if (r == 7) {
      // defensive non-finite inputs (NaN, +Inf, -Inf mixed with normal weights)
      for (int c = 0; c < K; ++c) row[c] = f32_to_bf16_bits(nd(rng));
      row[0] = 0x7FC0u;  // +qNaN
      row[1] = 0x7F80u;  // +Inf
      row[2] = 0xFF80u;  // -Inf
      row[3] = 0xFFC1u;  // -NaN
    } else {
      const float rscale = (r % 17 == 0) ? 4.0f : 1.0f;
      for (int c = 0; c < K; ++c) row[c] = f32_to_bf16_bits(nd(rng) * rscale);
    }
  }

  __nv_bfloat16* d_w = nullptr;
  uint8_t* d_codes = nullptr;
  float* d_scales = nullptr;
  CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
  CHECK_CUDA(cudaMalloc(&d_codes, (size_t)N * K));
  CHECK_CUDA(cudaMalloc(&d_scales, (size_t)N * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  // Sentinel-fill outputs to detect any unwritten element
  CHECK_CUDA(cudaMemset(d_codes, 0x7F, (size_t)N * K));
  CHECK_CUDA(cudaMemset(d_scales, 0x7F, (size_t)N * sizeof(float)));

  tf_hy4_quant_rows_fp8<<<N, 256>>>(d_w, d_codes, d_scales, N, K);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<uint8_t> h_codes((size_t)N * K);
  std::vector<float> h_scales(N);
  CHECK_CUDA(cudaMemcpy(h_codes.data(), d_codes, h_codes.size(), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_scales.data(), d_scales, h_scales.size() * sizeof(float), cudaMemcpyDeviceToHost));

  // Determinism check on quantizer: second run with fresh sentinels must match byte-for-byte
  CHECK_CUDA(cudaMemset(d_codes, 0xAA, (size_t)N * K));
  CHECK_CUDA(cudaMemset(d_scales, 0xAA, (size_t)N * sizeof(float)));
  tf_hy4_quant_rows_fp8<<<N, 256>>>(d_w, d_codes, d_scales, N, K);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint8_t> h_codes2((size_t)N * K);
  std::vector<float> h_scales2(N);
  CHECK_CUDA(cudaMemcpy(h_codes2.data(), d_codes, h_codes2.size(), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_scales2.data(), d_scales, h_scales2.size() * sizeof(float), cudaMemcpyDeviceToHost));

  const bool det_ok = (std::memcmp(h_codes.data(), h_codes2.data(), h_codes.size()) == 0) &&
                      (std::memcmp(h_scales.data(), h_scales2.data(), h_scales.size() * sizeof(float)) == 0);

  int64_t nan_codes = 0;
  int64_t bad_scales = 0;
  int64_t bound_fails = 0;
  int64_t host_mismatch_gt1 = 0;
  int64_t zero_row_fails = 0;
  double max_rel_normal = 0.0;

  for (int r = 0; r < N; ++r) {
    const float sc = h_scales[r];
    if (!std::isfinite(sc) || !(sc > 0.0f)) {
      bad_scales++;
      continue;
    }
    const size_t base = (size_t)r * K;
    float amax = 0.0f;
    for (int c = 0; c < K; ++c) {
      const float v = bf16_bits_to_f32(h_w[base + c]);
      if (std::isfinite(v)) amax = std::fmax(amax, std::fabs(v));
    }

    if (amax <= 1e-30f) {
      if (sc != 1.0f) zero_row_fails++;
      for (int c = 0; c < K; ++c) {
        if (h_codes[base + c] != 0u) zero_row_fails++;
      }
      continue;
    }

    const float ref_sc = amax / 448.0f;
    if (std::fabs(sc - ref_sc) > 1e-6f * ref_sc) bad_scales++;

    const double inv_sc = 448.0 / (double)amax;
    const double sub_floor = (double)amax * (1.0 / (448.0 * 1024.0)) * 1.05;
    for (int c = 0; c < K; ++c) {
      const uint8_t code = h_codes[base + c];
      if ((code & 0x7Fu) == 0x7Fu) {
        nan_codes++;
        continue;
      }
      const float v = bf16_bits_to_f32(h_w[base + c]);
      const double deq = (double)decode_e4m3_host(code) * (double)sc;
      if (!std::isfinite(deq)) {
        bound_fails++;
        continue;
      }
      if (!std::isfinite(v)) {
        // Non-finite input must sanitize to 0
        if (code != 0u) bound_fails++;
        continue;
      }
      const double err = std::fabs(deq - (double)v);
      // Worst-case E4M3 normal half-ULP relative error is 1/17 (~5.8824%); allow 6.3% + subnormal floor
      const double lim = 0.063 * std::fabs((double)v) + sub_floor;
      if (err > lim) bound_fails++;
      if (std::fabs((double)v) >= 0.01 * (double)amax) {
        max_rel_normal = std::max(max_rel_normal, err / std::fabs((double)v));
      }
      // Compare against host E4M3 encoder on sampled rows (first 16 + last 8)
      if (r < 16 || r >= N - 8) {
        const uint8_t hc = encode_e4m3_host(static_cast<float>((double)v * inv_sc));
        const int mag_gpu = code & 0x7Fu;
        const int mag_host = hc & 0x7Fu;
        const bool sign_bad = (mag_gpu > 0 && mag_host > 0 && ((code ^ hc) & 0x80u) != 0);
        if (sign_bad || std::abs(mag_gpu - mag_host) > 1) host_mismatch_gt1++;
      }
    }
  }

  // Impulse row check (row 6): peak must decode to ~1.0
  bool impulse_ok = true;
  if (N > 6) {
    const float peak = decode_e4m3_host(h_codes[(size_t)6 * K + K / 2]) * h_scales[6];
    if (std::fabs(peak - 1.0f) > 1e-5f) impulse_ok = false;
  }

  const bool ok = det_ok && nan_codes == 0 && bad_scales == 0 && bound_fails == 0 &&
                  zero_row_fails == 0 && host_mismatch_gt1 == 0 && impulse_ok;
  std::printf("  %-34s: det=%d nan=%lld bad_sc=%lld bound_fail=%lld zero_fail=%lld host_gt1=%lld imp=%d max_rel=%.4f  %s\n",
              label, (int)det_ok, (long long)nan_codes, (long long)bad_scales, (long long)bound_fails,
              (long long)zero_row_fails, (long long)host_mismatch_gt1, (int)impulse_ok, max_rel_normal,
              ok ? "PASS" : "FAIL");

  CHECK_CUDA(cudaFree(d_w));
  CHECK_CUDA(cudaFree(d_codes));
  CHECK_CUDA(cudaFree(d_scales));
  return ok;
}

// ============================================================================
// 2. FP8 GEMV/GEMM + argmaxLocal exactness against FP64 host reference
// ============================================================================
static bool test_fp8_gemv_exactness() {
  std::printf("\n=== 2. FP8 GEMV/GEMM & argmaxLocal vs FP64 Host Reference ===\n");
  struct Case { int M, N, K; const char* desc; };
  const Case cases[] = {
      {1, 15104, 6144, "TP8 draft M=1 (tf_hy4_fp8_head_m1)"},
      {3, 15104, 6144, "TP8 M=3 (tf_hy4_fp8_head_m4)"},
      {7, 15104, 6144, "TP8 M=7 (tf_hy4_fp8_head_m7)"},
      {1, 259, 6133, "Edge M=1 odd N, non-mult-16 K (scalar)"},
  };
  std::mt19937 rng(12345);
  std::normal_distribution<float> nd(0.0f, 0.03f);
  bool all_ok = true;

  for (const auto& tc : cases) {
    std::vector<uint16_t> h_w_bf16((size_t)tc.N * tc.K);
    for (int r = 0; r < tc.N; ++r) {
      const float rscale = (r == 0) ? 0.0f : ((r == 1) ? 1e-35f : ((r == 2) ? 1e-18f : 1.0f));
      for (int c = 0; c < tc.K; ++c) h_w_bf16[(size_t)r * tc.K + c] = f32_to_bf16_bits(nd(rng) * rscale);
    }
    std::vector<uint16_t> h_x_bf16((size_t)tc.M * tc.K);
    for (auto& v : h_x_bf16) v = f32_to_bf16_bits(nd(rng) * 30.0f);

    __nv_bfloat16 *d_w_bf16 = nullptr, *d_x = nullptr;
    uint8_t* d_codes = nullptr;
    float *d_scales = nullptr, *d_y = nullptr;
    float2* d_pairs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_codes, (size_t)tc.N * tc.K));
    CHECK_CUDA(cudaMalloc(&d_scales, (size_t)tc.N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_y, (size_t)tc.M * tc.N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pairs, (size_t)tc.M * sizeof(float2)));

    CHECK_CUDA(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // Quantize on GPU with the production quantizer kernel
    tf_hy4_quant_rows_fp8<<<tc.N, 256>>>(d_w_bf16, d_codes, d_scales, tc.N, tc.K);
    CHECK_CUDA(cudaGetLastError());

    // Sentinel-fill logits output before GEMV
    CHECK_CUDA(cudaMemset(d_y, 0x7F, (size_t)tc.M * tc.N * sizeof(float)));
    launch_fp8_head_test(d_x, d_codes, d_scales, d_y, tc.M, tc.N, tc.K, tc.K);
    CHECK_CUDA(cudaGetLastError());

    const int64_t offset = 3LL * tc.N;
    tf_hy4_argmax_local<<<tc.M, 1024>>>(d_y, tc.N, offset, d_pairs);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_codes((size_t)tc.N * tc.K);
    std::vector<float> h_scales(tc.N);
    std::vector<float> h_y((size_t)tc.M * tc.N);
    std::vector<float2> h_pairs(tc.M);
    CHECK_CUDA(cudaMemcpy(h_codes.data(), d_codes, h_codes.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_scales.data(), d_scales, h_scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_pairs.data(), d_pairs, h_pairs.size() * sizeof(float2), cudaMemcpyDeviceToHost));

    int64_t non_finite = 0;
    for (float v : h_y) {
      if (!std::isfinite(v)) non_finite++;
    }

    // Check sampled rows (all rows if N <= 512, else first 32 + middle 16 + last 16)
    std::vector<int> check_rows;
    if (tc.N <= 512) {
      for (int r = 0; r < tc.N; ++r) check_rows.push_back(r);
    } else {
      for (int r = 0; r < 32; ++r) check_rows.push_back(r);
      for (int r = tc.N / 2 - 8; r < tc.N / 2 + 8; ++r) check_rows.push_back(r);
      for (int r = tc.N - 16; r < tc.N; ++r) check_rows.push_back(r);
    }

    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    int tol_fails = 0;
    for (int m = 0; m < tc.M; ++m) {
      for (int r : check_rows) {
        double acc = 0.0;
        for (int c = 0; c < tc.K; ++c) {
          acc += (double)bf16_bits_to_f32(h_x_bf16[(size_t)m * tc.K + c]) *
                 (double)decode_e4m3_host(h_codes[(size_t)r * tc.K + c]);
        }
        const double ref = acc * (double)h_scales[r];
        const double got = (double)h_y[(size_t)m * tc.N + r];
        const double err = std::fabs(got - ref);
        max_abs_err = std::max(max_abs_err, err);
        const double scale_denom = 1.0 + std::fabs(ref);
        max_rel_err = std::max(max_rel_err, err / scale_denom);
        if (err > 1e-4 * scale_denom) tol_fails++;
      }
    }

    // Verify tf_hy4_argmax_local exact match vs host scan
    int argmax_fails = 0;
    for (int m = 0; m < tc.M; ++m) {
      float bv = -INFINITY;
      int bi = 0x7fffffff;
      for (int r = 0; r < tc.N; ++r) {
        const float v = h_y[(size_t)m * tc.N + r];
        if (v > bv) {
          bv = v;
          bi = r;
        }
      }
      int got_idx = 0;
      std::memcpy(&got_idx, &h_pairs[m].y, sizeof(int));
      if (h_pairs[m].x != bv || got_idx != bi + (int)offset) argmax_fails++;
    }

    const bool ok = (non_finite == 0 && tol_fails == 0 && argmax_fails == 0);
    if (!ok) all_ok = false;
    std::printf("  %-40s: max_err=%.2e max_rel=%.2e non_fin=%lld argmax_fail=%d  %s\n",
                tc.desc, max_abs_err, max_rel_err, (long long)non_finite, argmax_fails,
                ok ? "PASS" : "FAIL");

    CHECK_CUDA(cudaFree(d_w_bf16));
    CHECK_CUDA(cudaFree(d_codes));
    CHECK_CUDA(cudaFree(d_scales));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_pairs));
  }
  return all_ok;
}

// ============================================================================
// 3. Argmax agreement vs BF16 + 4. Determinism (10 runs + CUDA graph) + 5. Timings (median of 25)
// ============================================================================
struct AccuracyStats {
  double max_abs_err = 0.0;
  double rms_err = 0.0;
  double rel_l2 = 0.0;
  int rows_tested = 0;
  int argmax_agree = 0;
  int gap_gt05_total = 0, gap_gt05_agree = 0;
  int gap_mid_total = 0, gap_mid_agree = 0;
  int gap_lt02_total = 0, gap_lt02_agree = 0;
  double avg_top5_overlap = 0.0;
};

static AccuracyStats compare_logits(const std::vector<float>& ref, const std::vector<float>& got, int M, int N) {
  AccuracyStats st;
  st.rows_tested = M;
  double sum_sq_err = 0.0, sum_sq_ref = 0.0;
  std::vector<int> idx_r(N), idx_g(N);
  for (int m = 0; m < M; ++m) {
    const float* r = &ref[(size_t)m * N];
    const float* g = &got[(size_t)m * N];
    for (int i = 0; i < N; ++i) {
      idx_r[i] = i;
      idx_g[i] = i;
      const double e = std::fabs((double)g[i] - (double)r[i]);
      if (e > st.max_abs_err) st.max_abs_err = e;
      sum_sq_err += e * e;
      sum_sq_ref += (double)r[i] * (double)r[i];
    }
    const int topk = std::min(5, N);
    std::partial_sort(idx_r.begin(), idx_r.begin() + topk, idx_r.end(),
                      [&](int a, int b) { return r[a] > r[b] || (r[a] == r[b] && a < b); });
    std::partial_sort(idx_g.begin(), idx_g.begin() + topk, idx_g.end(),
                      [&](int a, int b) { return g[a] > g[b] || (g[a] == g[b] && a < b); });
    const bool same = (idx_r[0] == idx_g[0]);
    if (same) st.argmax_agree++;
    const float gap = (N >= 2) ? (r[idx_r[0]] - r[idx_r[1]]) : 999.0f;
    if (gap > 0.5f) {
      st.gap_gt05_total++;
      if (same) st.gap_gt05_agree++;
    } else if (gap > 0.2f) {
      st.gap_mid_total++;
      if (same) st.gap_mid_agree++;
    } else {
      st.gap_lt02_total++;
      if (same) st.gap_lt02_agree++;
    }
    int overlap = 0;
    for (int i = 0; i < topk; ++i)
      for (int j = 0; j < topk; ++j)
        if (idx_r[i] == idx_g[j]) overlap++;
    st.avg_top5_overlap += (double)overlap / topk;
  }
  st.rms_err = std::sqrt(sum_sq_err / ((double)M * N));
  st.rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
  st.avg_top5_overlap /= std::max(1, M);
  return st;
}

int main(int argc, char** argv) {
  const bool quick = (argc > 1 && std::strcmp(argv[1], "--quick") == 0);
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device: %s (SM %d.%d, %d SMs)\n\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  bool all_pass = true;

  // 1. Quantizer checks
  std::printf("=== 1. Per-Row FP8 Quantizer Verification (tf_hy4_quant_rows_fp8) ===\n");
  all_pass &= test_quantizer_shape(15104, 6144, "real TP8 shard (15104 x 6144 vec)");
  all_pass &= test_quantizer_shape(37, 6133, "odd shape (37 x 6133 scalar)");

  // 2. FP8 GEMV/GEMM exactness vs host FP64 from FP8 codes
  all_pass &= test_fp8_gemv_exactness();

  // Real Hy4-770B TP8 lm_head shard: V_local = 120832 / 8 = 15104, K = 6144
  constexpr int N = 15104;
  constexpr int K = 6144;
  constexpr int M_ACC = 128;
  constexpr double GB10_PEAK_GBS = 273.0;

  std::printf("\n=== 3. Argmax Agreement vs BF16 on Realistic Distribution (N=%d, K=%d, %d M=1 rows) ===\n",
              N, K, M_ACC);
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  std::vector<float> row_mult(N);
  for (int r = 0; r < N; ++r) row_mult[r] = std::exp(0.35f * nd(rng));
  for (int r = 0; r < 8; ++r) row_mult[r * 128] = 8.0f;

  std::vector<uint16_t> h_w_bf16((size_t)N * K);
  for (int r = 0; r < N; ++r) {
    const float rs = 0.02f * row_mult[r];
    for (int c = 0; c < K; ++c) {
      const float cs = (c < 64) ? 5.0f : 1.0f;
      h_w_bf16[(size_t)r * K + c] = f32_to_bf16_bits(nd(rng) * rs * cs);
    }
  }

  std::vector<uint16_t> h_x_bf16((size_t)M_ACC * K);
  for (int m = 0; m < M_ACC; ++m) {
    const int target_v = (m * 97 + 13) % N;
    const float signal = (m < M_ACC / 2) ? 0.0f : (0.15f + 0.05f * (m % 8));
    for (int c = 0; c < K; ++c) {
      const float base = nd(rng);
      const float wv = bf16_bits_to_f32(h_w_bf16[(size_t)target_v * K + c]);
      h_x_bf16[(size_t)m * K + c] = f32_to_bf16_bits(base + signal * (wv / (0.02f * row_mult[target_v])));
    }
  }

  __nv_bfloat16 *d_x = nullptr, *d_w_bf16 = nullptr;
  uint8_t* d_w_fp8 = nullptr;
  float *d_scales = nullptr, *d_y_bf16 = nullptr, *d_y_fp8 = nullptr;
  float2* d_pair = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x, h_x_bf16.size() * sizeof(uint16_t)));
  CHECK_CUDA(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)));
  CHECK_CUDA(cudaMalloc(&d_w_fp8, (size_t)N * K));
  CHECK_CUDA(cudaMalloc(&d_scales, (size_t)N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_y_bf16, (size_t)M_ACC * N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_y_fp8, (size_t)M_ACC * N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_pair, sizeof(float2)));

  CHECK_CUDA(cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

  // Build FP8 draft weights on GPU (same path as Loader.linAndFp8Row)
  tf_hy4_quant_rows_fp8<<<N, 256>>>(d_w_bf16, d_w_fp8, d_scales, N, K);
  CHECK_CUDA(cudaGetLastError());

  // Run M=1 per row, matching dfly.zig bodyHead
  for (int m = 0; m < M_ACC; ++m) {
    launch_bf16_ref_test(d_x + (int64_t)m * K, d_w_bf16, d_y_bf16 + (int64_t)m * N, 1, N, K, K);
    launch_fp8_head_test(d_x + (int64_t)m * K, d_w_fp8, d_scales, d_y_fp8 + (int64_t)m * N, 1, N, K, K);
  }
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> h_y_bf16((size_t)M_ACC * N), h_y_fp8((size_t)M_ACC * N);
  CHECK_CUDA(cudaMemcpy(h_y_bf16.data(), d_y_bf16, h_y_bf16.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_y_fp8.data(), d_y_fp8, h_y_fp8.size() * sizeof(float), cudaMemcpyDeviceToHost));

  const AccuracyStats st = compare_logits(h_y_bf16, h_y_fp8, M_ACC, N);
  const double agree_all = 100.0 * st.argmax_agree / std::max(1, st.rows_tested);
  const double agree_gt05 = st.gap_gt05_total ? (100.0 * st.gap_gt05_agree / st.gap_gt05_total) : 100.0;
  const bool acc_ok = (st.rel_l2 < 0.05) && (agree_all >= 85.0) && (agree_gt05 >= 95.0);
  if (!acc_ok) all_pass = false;
  std::printf("  Max abs logit error     : %.4f\n", st.max_abs_err);
  std::printf("  RMS logit error         : %.4f (rel L2 = %.3f%%)\n", st.rms_err, st.rel_l2 * 100.0);
  std::printf("  Argmax agreement (all)  : %d/%d (%.1f%%)\n", st.argmax_agree, st.rows_tested, agree_all);
  std::printf("    gap > 0.50            : %d/%d (%.1f%%)\n", st.gap_gt05_agree, st.gap_gt05_total, agree_gt05);
  std::printf("    0.20 < gap <= 0.50    : %d/%d (%.1f%%)\n", st.gap_mid_agree, st.gap_mid_total,
              st.gap_mid_total ? 100.0 * st.gap_mid_agree / st.gap_mid_total : 100.0);
  std::printf("    gap <= 0.20           : %d/%d (%.1f%%)\n", st.gap_lt02_agree, st.gap_lt02_total,
              st.gap_lt02_total ? 100.0 * st.gap_lt02_agree / st.gap_lt02_total : 100.0);
  std::printf("  Top-5 set overlap       : %.2f%%\n", st.avg_top5_overlap * 100.0);
  std::printf("  Accuracy check          : %s\n", acc_ok ? "PASS" : "FAIL");

  // 4. Determinism across 10 runs (identical bytes) + CUDA graph capture/replay
  std::printf("\n=== 4. Determinism Across 10 Runs & CUDA Graph Capture ===\n");
  constexpr int DET_RUNS = 10;
  std::vector<uint8_t> ref_logits((size_t)N * sizeof(float)), cur_logits((size_t)N * sizeof(float));
  float2 ref_pair{}, cur_pair{};
  int det_byte_diffs = 0;

  for (int run = 0; run < DET_RUNS; ++run) {
    CHECK_CUDA(cudaMemset(d_y_fp8, 0x55 + run, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_pair, 0x55 + run, sizeof(float2)));
    launch_fp8_head_test(d_x, d_w_fp8, d_scales, d_y_fp8, 1, N, K, K);
    tf_hy4_argmax_local<<<1, 1024>>>(d_y_fp8, N, 0, d_pair);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(cur_logits.data(), d_y_fp8, cur_logits.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&cur_pair, d_pair, sizeof(float2), cudaMemcpyDeviceToHost));
    if (run == 0) {
      ref_logits = cur_logits;
      ref_pair = cur_pair;
    } else {
      if (std::memcmp(ref_logits.data(), cur_logits.data(), cur_logits.size()) != 0) det_byte_diffs++;
      if (std::memcmp(&ref_pair, &cur_pair, sizeof(float2)) != 0) det_byte_diffs++;
    }
  }

  // CUDA graph capture & replay check (non-blocking stream, matching Model.graphedSlot)
  cudaStream_t cap_stream = nullptr;
  CHECK_CUDA(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
  CHECK_CUDA(cudaMemsetAsync(d_y_fp8, 0x33, (size_t)N * sizeof(float), cap_stream));
  CHECK_CUDA(cudaMemsetAsync(d_pair, 0x33, sizeof(float2), cap_stream));
  CHECK_CUDA(cudaStreamSynchronize(cap_stream));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CHECK_CUDA(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed));
  launch_fp8_head_test(d_x, d_w_fp8, d_scales, d_y_fp8, 1, N, K, K, cap_stream);
  tf_hy4_argmax_local<<<1, 1024, 0, cap_stream>>>(d_y_fp8, N, 0, d_pair);
  CHECK_CUDA(cudaStreamEndCapture(cap_stream, &graph));
  CHECK_CUDA(cudaGraphInstantiateWithFlags(&exec, graph, 0));
  CHECK_CUDA(cudaGraphLaunch(exec, cap_stream));
  CHECK_CUDA(cudaStreamSynchronize(cap_stream));

  CHECK_CUDA(cudaMemcpy(cur_logits.data(), d_y_fp8, cur_logits.size(), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(&cur_pair, d_pair, sizeof(float2), cudaMemcpyDeviceToHost));
  const bool graph_ok = (std::memcmp(ref_logits.data(), cur_logits.data(), cur_logits.size()) == 0) &&
                        (std::memcmp(&ref_pair, &cur_pair, sizeof(float2)) == 0);
  CHECK_CUDA(cudaGraphExecDestroy(exec));
  CHECK_CUDA(cudaGraphDestroy(graph));
  CHECK_CUDA(cudaStreamDestroy(cap_stream));

  const bool det_all_ok = (det_byte_diffs == 0) && graph_ok;
  if (!det_all_ok) all_pass = false;
  std::printf("  10-run eager byte diffs : %d  %s\n", det_byte_diffs, det_byte_diffs == 0 ? "PASS" : "FAIL");
  std::printf("  CUDA graph replay match : %s\n", graph_ok ? "PASS" : "FAIL");

  // 5. Timings (median of 25) BF16 vs FP8 at M=1
  if (!quick) {
    std::printf("\n=== 5. Timing & Bandwidth (median of 25, M=1, N=%d, K=%d) ===\n", N, K);
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    constexpr int WARMUP = 10;
    constexpr int ITERS = 25;

    // One-time load quantizer timing
    for (int i = 0; i < 3; ++i) tf_hy4_quant_rows_fp8<<<N, 256>>>(d_w_bf16, d_w_fp8, d_scales, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> t_q(ITERS);
    for (int i = 0; i < ITERS; ++i) {
      CHECK_CUDA(cudaEventRecord(ev0));
      tf_hy4_quant_rows_fp8<<<N, 256>>>(d_w_bf16, d_w_fp8, d_scales, N, K);
      CHECK_CUDA(cudaEventRecord(ev1));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      CHECK_CUDA(cudaEventElapsedTime(&t_q[i], ev0, ev1));
    }
    std::sort(t_q.begin(), t_q.end());
    const double med_q = t_q[ITERS / 2];

    for (int i = 0; i < WARMUP; ++i) launch_bf16_ref_test(d_x, d_w_bf16, d_y_bf16, 1, N, K, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> t_bf16(ITERS);
    for (int i = 0; i < ITERS; ++i) {
      CHECK_CUDA(cudaEventRecord(ev0));
      launch_bf16_ref_test(d_x, d_w_bf16, d_y_bf16, 1, N, K, K);
      CHECK_CUDA(cudaEventRecord(ev1));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      CHECK_CUDA(cudaEventElapsedTime(&t_bf16[i], ev0, ev1));
    }

    for (int i = 0; i < WARMUP; ++i) launch_fp8_head_test(d_x, d_w_fp8, d_scales, d_y_fp8, 1, N, K, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> t_fp8(ITERS);
    for (int i = 0; i < ITERS; ++i) {
      CHECK_CUDA(cudaEventRecord(ev0));
      launch_fp8_head_test(d_x, d_w_fp8, d_scales, d_y_fp8, 1, N, K, K);
      CHECK_CUDA(cudaEventRecord(ev1));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      CHECK_CUDA(cudaEventElapsedTime(&t_fp8[i], ev0, ev1));
    }

    std::sort(t_bf16.begin(), t_bf16.end());
    std::sort(t_fp8.begin(), t_fp8.end());
    const double med_bf16 = t_bf16[ITERS / 2];
    const double med_fp8 = t_fp8[ITERS / 2];

    const double bytes_bf16 = (double)N * K * 2.0 + (double)K * 2.0 + (double)N * 4.0;
    const double bytes_fp8 = (double)N * K * 1.0 + (double)N * 4.0 + (double)K * 2.0 + (double)N * 4.0;
    const double bytes_q = (double)N * K * 2.0 + (double)N * K * 1.0 + (double)N * 4.0;
    const double gbs_bf16 = bytes_bf16 / (med_bf16 * 1e6);
    const double gbs_fp8 = bytes_fp8 / (med_fp8 * 1e6);
    const double gbs_q = bytes_q / (med_q * 1e6);

    std::printf("  Load quantizer (1x)     : %.3f ms (%.1f GB/s)\n", med_q, gbs_q);
    std::printf("  BF16 GEMV (M=1)         : %.3f ms (%.1f GB/s, %.1f%% of %.0f GB/s peak)\n",
                med_bf16, gbs_bf16, 100.0 * gbs_bf16 / GB10_PEAK_GBS, GB10_PEAK_GBS);
    std::printf("  FP8  GEMV (M=1)         : %.3f ms (%.1f GB/s, %.1f%% of %.0f GB/s peak)\n",
                med_fp8, gbs_fp8, 100.0 * gbs_fp8 / GB10_PEAK_GBS, GB10_PEAK_GBS);
    std::printf("  Speedup                 : %.2fx (save %.3f ms/call)\n", med_bf16 / med_fp8, med_bf16 - med_fp8);
    std::printf("  Projected round savings : %.2f ms/round (code, 4.8 calls), %.2f ms/round (prose, 1.9 calls)\n",
                4.8 * (med_bf16 - med_fp8), 1.9 * (med_bf16 - med_fp8));

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
  }

  CHECK_CUDA(cudaFree(d_x));
  CHECK_CUDA(cudaFree(d_w_bf16));
  CHECK_CUDA(cudaFree(d_w_fp8));
  CHECK_CUDA(cudaFree(d_scales));
  CHECK_CUDA(cudaFree(d_y_bf16));
  CHECK_CUDA(cudaFree(d_y_fp8));
  CHECK_CUDA(cudaFree(d_pair));

  std::printf("\nOVERALL: %s\n", all_pass ? "PASS" : "FAIL");
  return all_pass ? 0 : 1;
}

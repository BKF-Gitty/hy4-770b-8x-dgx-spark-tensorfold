// Standalone CUDA accuracy + bandwidth harness for the per-row FP8 E4M3 lm_head kernel (TF_HY4_HEAD_FP8=1).
// Compares tf_hy4_fp8_head_{m1,m4,m7} against a BF16 reference at real Hy4-770B TP8 shapes (N=15104, K=6144, M=1..7).
//
// Build on NVIDIA GB10 (sm_121):
//   nvcc -O3 -std=c++20 --expt-relaxed-constexpr \
//     -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
//     -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
//     -gencode=arch=compute_121,code=sm_121 \
//     tests/test_head_fp8.cu -o test_head_fp8
// Run:
//   ./test_head_fp8

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                   \
  do {                                                                                     \
    cudaError_t err_ = (expr);                                                             \
    if (err_ != cudaSuccess) {                                                             \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                   \
                   cudaGetErrorString(err_));                                              \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

// ============================================================================
// FP8 lm_head kernels as trialled (TF_HY4_HEAD_FP8; not adopted, not part of patch 0002)
// ============================================================================
namespace hy4_fp8_head {

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void cvt_e4m3x4_to_f32x4(uint32_t w4, float (&f)[4]) {
  const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w4 & 0xFFFFu), __NV_E4M3);
  const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w4 >> 16), __NV_E4M3);
  f[0] = __half2float(*reinterpret_cast<const __half*>(&h0.x));
  f[1] = __half2float(*reinterpret_cast<const __half*>(&h0.y));
  f[2] = __half2float(*reinterpret_cast<const __half*>(&h1.x));
  f[3] = __half2float(*reinterpret_cast<const __half*>(&h1.y));
}

__device__ __forceinline__ uint32_t u4_word(const uint4& v, int q) {
  return (q == 0) ? v.x : ((q == 1) ? v.y : ((q == 2) ? v.z : v.w));
}

template <int BM, int RN>
__device__ __forceinline__ void fp8_head_body(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ scales,
    float* __restrict__ y, int N, int K, int ldx) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n0 = ((int)blockIdx.x * 4 + warp) * RN;
  if (n0 >= N) return;

  float acc[RN][BM];
#pragma unroll
  for (int rn = 0; rn < RN; ++rn) {
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[rn][m] = 0.0f;
  }

  const bool vec_ok = ((K & 15) == 0) && ((BM == 1) || ((ldx & 3) == 0)) &&
                      ((((uintptr_t)w | (uintptr_t)x) & 15) == 0);
  if (vec_ok) {
    const int k16_end = K >> 4;
    if constexpr (BM == 1) {
      const uint4* x8 = reinterpret_cast<const uint4*>(x);
      for (int k16 = lane; k16 < k16_end; k16 += 32) {
        uint4 wr[RN];
#pragma unroll
        for (int rn = 0; rn < RN; ++rn) {
          if (n0 + rn < N) {
            const uint4* wp = reinterpret_cast<const uint4*>(w + (int64_t)(n0 + rn) * K);
            wr[rn] = ld_cs_u4(wp + k16);
          } else {
            wr[rn] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        const uint4 xr0 = __ldg(&x8[k16 * 2 + 0]);
        const uint4 xr1 = __ldg(&x8[k16 * 2 + 1]);
        const __nv_bfloat16* xh0 = reinterpret_cast<const __nv_bfloat16*>(&xr0);
        const __nv_bfloat16* xh1 = reinterpret_cast<const __nv_bfloat16*>(&xr1);
        float xf[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          xf[j] = __bfloat162float(xh0[j]);
          xf[8 + j] = __bfloat162float(xh1[j]);
        }
#pragma unroll
        for (int rn = 0; rn < RN; ++rn) {
          float a = acc[rn][0];
          float wf[4];
          cvt_e4m3x4_to_f32x4(wr[rn].x, wf);
          a = __fmaf_rn(wf[0], xf[0], a);
          a = __fmaf_rn(wf[1], xf[1], a);
          a = __fmaf_rn(wf[2], xf[2], a);
          a = __fmaf_rn(wf[3], xf[3], a);
          cvt_e4m3x4_to_f32x4(wr[rn].y, wf);
          a = __fmaf_rn(wf[0], xf[4], a);
          a = __fmaf_rn(wf[1], xf[5], a);
          a = __fmaf_rn(wf[2], xf[6], a);
          a = __fmaf_rn(wf[3], xf[7], a);
          cvt_e4m3x4_to_f32x4(wr[rn].z, wf);
          a = __fmaf_rn(wf[0], xf[8], a);
          a = __fmaf_rn(wf[1], xf[9], a);
          a = __fmaf_rn(wf[2], xf[10], a);
          a = __fmaf_rn(wf[3], xf[11], a);
          cvt_e4m3x4_to_f32x4(wr[rn].w, wf);
          a = __fmaf_rn(wf[0], xf[12], a);
          a = __fmaf_rn(wf[1], xf[13], a);
          a = __fmaf_rn(wf[2], xf[14], a);
          a = __fmaf_rn(wf[3], xf[15], a);
          acc[rn][0] = a;
        }
      }
    } else {
      const int64_t ldx4 = (int64_t)(ldx >> 2);
      const uint2* x4 = reinterpret_cast<const uint2*>(x);
      for (int k16 = lane; k16 < k16_end; k16 += 32) {
        uint4 wr[RN];
#pragma unroll
        for (int rn = 0; rn < RN; ++rn) {
          if (n0 + rn < N) {
            const uint4* wp = reinterpret_cast<const uint4*>(w + (int64_t)(n0 + rn) * K);
            wr[rn] = ld_cs_u4(wp + k16);
          } else {
            wr[rn] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float wf[RN][4];
#pragma unroll
          for (int rn = 0; rn < RN; ++rn) cvt_e4m3x4_to_f32x4(u4_word(wr[rn], q), wf[rn]);
          const int64_t xoff = (int64_t)k16 * 4 + q;
#pragma unroll
          for (int m = 0; m < BM; ++m) {
            const uint2 xr = __ldg(&x4[(int64_t)m * ldx4 + xoff]);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xr);
            const float x0 = __bfloat162float(xh[0]);
            const float x1 = __bfloat162float(xh[1]);
            const float x2 = __bfloat162float(xh[2]);
            const float x3 = __bfloat162float(xh[3]);
#pragma unroll
            for (int rn = 0; rn < RN; ++rn) {
              float a = acc[rn][m];
              a = __fmaf_rn(wf[rn][0], x0, a);
              a = __fmaf_rn(wf[rn][1], x1, a);
              a = __fmaf_rn(wf[rn][2], x2, a);
              a = __fmaf_rn(wf[rn][3], x3, a);
              acc[rn][m] = a;
            }
          }
        }
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      float wf[RN];
#pragma unroll
      for (int rn = 0; rn < RN; ++rn) {
        if (n0 + rn < N) {
          const __half_raw hr = __nv_cvt_fp8_to_halfraw(w[(int64_t)(n0 + rn) * K + k], __NV_E4M3);
          wf[rn] = __half2float(*reinterpret_cast<const __half*>(&hr));
        } else {
          wf[rn] = 0.0f;
        }
      }
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float xv = __bfloat162float(x[(int64_t)m * ldx + k]);
#pragma unroll
        for (int rn = 0; rn < RN; ++rn) acc[rn][m] = __fmaf_rn(wf[rn], xv, acc[rn][m]);
      }
    }
  }

#pragma unroll
  for (int rn = 0; rn < RN; ++rn) {
    const int n = n0 + rn;
    if (n < N) {
      const float sc = (lane == 0) ? scales[n] : 0.0f;
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        float v = acc[rn][m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[(int64_t)m * N + n] = __fmul_rn(v, sc);
      }
    }
  }
}

}  // namespace hy4_fp8_head

extern "C" __global__ void __launch_bounds__(128) tf_hy4_fp8_head_m1(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ scales,
    float* __restrict__ y, int M, int N, int K, int ldx) {
  (void)M;
  hy4_fp8_head::fp8_head_body<1, 4>(x, w, scales, y, N, K, ldx);
}

extern "C" __global__ void __launch_bounds__(128) tf_hy4_fp8_head_m4(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ scales,
    float* __restrict__ y, int M, int N, int K, int ldx) {
  const int m0 = (int)blockIdx.y * 4;
  const int rem = M - m0;
  if (rem <= 0) return;
  const __nv_bfloat16* xm = x + (int64_t)m0 * ldx;
  float* ym = y + (int64_t)m0 * N;
  if (rem == 1)
    hy4_fp8_head::fp8_head_body<1, 4>(xm, w, scales, ym, N, K, ldx);
  else if (rem == 2)
    hy4_fp8_head::fp8_head_body<2, 4>(xm, w, scales, ym, N, K, ldx);
  else if (rem == 3)
    hy4_fp8_head::fp8_head_body<3, 4>(xm, w, scales, ym, N, K, ldx);
  else
    hy4_fp8_head::fp8_head_body<4, 4>(xm, w, scales, ym, N, K, ldx);
}

extern "C" __global__ void __launch_bounds__(128) tf_hy4_fp8_head_m7(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ scales,
    float* __restrict__ y, int M, int N, int K, int ldx) {
  if (M == 5)
    hy4_fp8_head::fp8_head_body<5, 2>(x, w, scales, y, N, K, ldx);
  else if (M == 6)
    hy4_fp8_head::fp8_head_body<6, 2>(x, w, scales, y, N, K, ldx);
  else
    hy4_fp8_head::fp8_head_body<7, 2>(x, w, scales, y, N, K, ldx);
}

static void launch_fp8_head(const __nv_bfloat16* d_x, const uint8_t* d_w, const float* d_scales, float* d_y,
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

// ============================================================================
// BF16 reference kernel (same 4-warp streaming structure, FP32 accumulation)
// ============================================================================
template <int BM>
__global__ void __launch_bounds__(128) bf16_head_ref_kernel(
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

static void launch_bf16_ref(const __nv_bfloat16* d_x, const __nv_bfloat16* d_w, float* d_y,
                            int M, int N, int K, int ldx, cudaStream_t stream = 0) {
  if (M == 1) {
    bf16_head_ref_kernel<1><<<(N + 3) / 4, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K, ldx);
  } else if (M <= 7) {
    bf16_head_ref_kernel<7><<<(N + 3) / 4, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K, ldx);
  } else {
    dim3 grid((N + 3) / 4, (M + 3) / 4, 1);
    bf16_head_ref_kernel<4><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K, ldx);
  }
}

// ============================================================================
// Host E4M3 encoder/decoder (bit-exact match to fp8.zig)
// ============================================================================
static inline uint16_t f32_to_bf16_bits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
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

static inline float decode_e4m3_host(uint8_t c) {
  const int e = (c >> 3) & 0xF;
  const float m = static_cast<float>(c & 7);
  const float v = (e == 0) ? (m * (1.0f / 512.0f)) : ((1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7));
  return (c & 0x80u) ? -v : v;
}

static void quantize_rows_host(const std::vector<uint16_t>& w_bf16, int N, int K,
                               std::vector<uint8_t>& codes, std::vector<float>& scales) {
  codes.resize((size_t)N * K);
  scales.resize(N);
  for (int r = 0; r < N; ++r) {
    const size_t base = (size_t)r * K;
    float amax = 0.0f;
    for (int c = 0; c < K; ++c) amax = std::fmax(amax, std::fabs(bf16_bits_to_f32(w_bf16[base + c])));
    if (amax > 1e-30f) {
      const float sc = amax / 448.0f;
      scales[r] = sc;
      for (int c = 0; c < K; ++c) codes[base + c] = encode_e4m3_host(bf16_bits_to_f32(w_bf16[base + c]) / sc);
    } else {
      scales[r] = 1.0f;
      std::memset(&codes[base], 0, K);
    }
  }
}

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
  double max_top5_logprob_err = 0.0;
};

static AccuracyStats compare_logits(const std::vector<float>& ref, const std::vector<float>& got, int M, int N) {
  AccuracyStats st;
  st.rows_tested = M;
  double sum_sq_err = 0.0, sum_sq_ref = 0.0;
  for (int m = 0; m < M; ++m) {
    const float* r = &ref[(size_t)m * N];
    const float* g = &got[(size_t)m * N];
    // Top-5 indices in ref and got
    std::vector<int> idx_r(N), idx_g(N);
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

    // Log-softmax on top-5 reference tokens (stable logsumexp over full row)
    double mr = r[idx_r[0]], mg = g[idx_g[0]];
    double sr = 0.0, sg = 0.0;
    for (int i = 0; i < N; ++i) {
      sr += std::exp((double)r[i] - mr);
      sg += std::exp((double)g[i] - mg);
    }
    const double lse_r = mr + std::log(sr);
    const double lse_g = mg + std::log(sg);
    for (int i = 0; i < topk; ++i) {
      const int id = idx_r[i];
      const double lp_r = (double)r[id] - lse_r;
      const double lp_g = (double)g[id] - lse_g;
      st.max_top5_logprob_err = std::max(st.max_top5_logprob_err, std::fabs(lp_g - lp_r));
    }
  }
  st.rms_err = std::sqrt(sum_sq_err / ((double)M * N));
  st.rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
  st.avg_top5_overlap /= std::max(1, M);
  return st;
}

static void check_exactness_and_edges() {
  std::printf("=== 1. Kernel Exactness & Edge-Case Verification ===\n");
  struct Case { int M, N, K; const char* desc; };
  const Case cases[] = {
      {1, 15104, 6144, "real TP8 M=1 (vec)"},
      {3, 15104, 6144, "real TP8 M=3 (vec m4)"},
      {7, 15104, 6144, "real TP8 M=7 (vec m7)"},
      {11, 15105, 6144, "edge M=11 multi-tile, odd N"},
      {5, 259, 6136, "edge M=5, non-mult-16 K (scalar fallback)"},
  };
  std::mt19937 rng(12345);
  std::normal_distribution<float> nd(0.0f, 0.03f);
  for (const auto& tc : cases) {
    std::vector<uint16_t> h_w_bf16((size_t)tc.N * tc.K);
    for (int r = 0; r < tc.N; ++r) {
      const float rscale = (r == 0) ? 0.0f : ((r == 1) ? 1e-35f : 1.0f);  // test zero + tiny row guards
      for (int c = 0; c < tc.K; ++c) h_w_bf16[(size_t)r * tc.K + c] = f32_to_bf16_bits(nd(rng) * rscale);
    }
    std::vector<uint8_t> h_codes;
    std::vector<float> h_scales;
    quantize_rows_host(h_w_bf16, tc.N, tc.K, h_codes, h_scales);

    std::vector<uint16_t> h_x_bf16((size_t)tc.M * tc.K);
    for (auto& v : h_x_bf16) v = f32_to_bf16_bits(nd(rng) * 30.0f);

    // Host FP8-dequantized ground truth for the first 32 and last 16 vocab rows (exact kernel check)
    uint8_t* d_w = nullptr;
    float* d_s = nullptr;
    __nv_bfloat16* d_x = nullptr;
    float* d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_codes.size()));
    CHECK_CUDA(cudaMalloc(&d_s, h_scales.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_y, (size_t)tc.M * tc.N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_w, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    launch_fp8_head(d_x, d_w, d_s, d_y, tc.M, tc.N, tc.K, tc.K);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_y((size_t)tc.M * tc.N);
    CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_kernel_err = 0.0;
    int bad_nan = 0;
    for (float v : h_y) if (!std::isfinite(v)) bad_nan++;
    std::vector<int> check_rows;
    for (int r = 0; r < std::min(32, tc.N); ++r) check_rows.push_back(r);
    for (int r = std::max(32, tc.N - 16); r < tc.N; ++r) check_rows.push_back(r);
    for (int m = 0; m < tc.M; ++m) {
      for (int r : check_rows) {
        double acc = 0.0;
        for (int c = 0; c < tc.K; ++c) {
          acc += (double)bf16_bits_to_f32(h_x_bf16[(size_t)m * tc.K + c]) *
                 (double)decode_e4m3_host(h_codes[(size_t)r * tc.K + c]);
        }
        const double ref = acc * (double)h_scales[r];
        max_kernel_err = std::max(max_kernel_err, std::fabs((double)h_y[(size_t)m * tc.N + r] - ref));
      }
    }
    std::printf("  %-44s: max_err_vs_fp64_dequant=%.2e  non_finite=%d  %s\n",
                tc.desc, max_kernel_err, bad_nan, (max_kernel_err < 1e-4 && bad_nan == 0) ? "PASS" : "FAIL");
    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_s));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
  }
}

int main() {
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device: %s (SM %d.%d, %d SMs)\n\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  check_exactness_and_edges();

  // Real Hy4-770B TP8 lm_head shape per rank: V_local = 120832 / 8 = 15104, K = 6144
  constexpr int N = 15104;
  constexpr int K = 6144;
  constexpr int M_ACC = 128;  // 128 random hidden vectors for accuracy statistics
  constexpr double GB10_PEAK_GBS = 273.0;

  std::printf("\n=== 2. FP8 Per-Row vs BF16 Accuracy at Real Shape (N=%d, K=%d, %d tokens) ===\n", N, K, M_ACC);
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // Realistic LLM unembedding distribution:
  // - log-normal row-norm skew across vocabulary (sigma=0.35 -> ~5x norm range) + 8 outlier rows (8x norm)
  // - 1% outlier hidden channels (5x larger)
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
  std::vector<uint8_t> h_codes;
  std::vector<float> h_scales;
  quantize_rows_host(h_w_bf16, N, K, h_codes, h_scales);

  // Generate M_ACC hidden states: half pure random (tight top1-top2 gaps), half correlated with a target vocab row
  // (realistic peaked next-token distributions with top1-top2 gaps in 0.2..5.0).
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
  CHECK_CUDA(cudaMalloc(&d_x, h_x_bf16.size() * sizeof(uint16_t)));
  CHECK_CUDA(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)));
  CHECK_CUDA(cudaMalloc(&d_w_fp8, h_codes.size()));
  CHECK_CUDA(cudaMalloc(&d_scales, h_scales.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_y_bf16, (size_t)M_ACC * N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_y_fp8, (size_t)M_ACC * N * sizeof(float)));

  CHECK_CUDA(cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_w_fp8, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice));

  launch_bf16_ref(d_x, d_w_bf16, d_y_bf16, M_ACC, N, K, K);
  launch_fp8_head(d_x, d_w_fp8, d_scales, d_y_fp8, M_ACC, N, K, K);
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> h_y_bf16((size_t)M_ACC * N), h_y_fp8((size_t)M_ACC * N);
  CHECK_CUDA(cudaMemcpy(h_y_bf16.data(), d_y_bf16, h_y_bf16.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_y_fp8.data(), d_y_fp8, h_y_fp8.size() * sizeof(float), cudaMemcpyDeviceToHost));

  const AccuracyStats st = compare_logits(h_y_bf16, h_y_fp8, M_ACC, N);
  std::printf("  Max abs logit error     : %.4f\n", st.max_abs_err);
  std::printf("  RMS logit error         : %.4f (rel L2 = %.3f%%)\n", st.rms_err, st.rel_l2 * 100.0);
  std::printf("  Argmax agreement (all)  : %d/%d (%.1f%%)\n", st.argmax_agree, st.rows_tested,
              100.0 * st.argmax_agree / std::max(1, st.rows_tested));
  std::printf("    gap > 0.50            : %d/%d (%.1f%%)\n", st.gap_gt05_agree, st.gap_gt05_total,
              st.gap_gt05_total ? 100.0 * st.gap_gt05_agree / st.gap_gt05_total : 100.0);
  std::printf("    0.20 < gap <= 0.50    : %d/%d (%.1f%%)\n", st.gap_mid_agree, st.gap_mid_total,
              st.gap_mid_total ? 100.0 * st.gap_mid_agree / st.gap_mid_total : 100.0);
  std::printf("    gap <= 0.20           : %d/%d (%.1f%%)\n", st.gap_lt02_agree, st.gap_lt02_total,
              st.gap_lt02_total ? 100.0 * st.gap_lt02_agree / st.gap_lt02_total : 100.0);
  std::printf("  Top-5 set overlap       : %.2f%%\n", st.avg_top5_overlap * 100.0);
  std::printf("  Max top-5 logprob error : %.4f nats\n", st.max_top5_logprob_err);

  std::printf("\n=== 3. Timing & Bandwidth Benchmark (N=%d, K=%d, W_bf16=%.1f MB, W_fp8=%.1f MB) ===\n",
              N, K, (double)N * K * 2 / 1e6, (double)N * K / 1e6);
  std::printf("  %2s | %9s %8s | %9s %8s %7s | %7s | %10s\n",
              "M", "BF16 (ms)", "GB/s", "FP8 (ms)", "GB/s", "%273GBs", "Speedup", "Save (ms)");
  std::printf("  ---+--------------------+----------------------------+---------+-----------\n");

  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));
  constexpr int WARMUP = 10;
  constexpr int ITERS = 60;

  double fp8_m1_ms = 0.0, bf16_m1_ms = 0.0;
  for (int M : {1, 2, 3, 4, 5, 6, 7}) {
    for (int i = 0; i < WARMUP; ++i) launch_bf16_ref(d_x, d_w_bf16, d_y_bf16, M, N, K, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> t_bf16(ITERS);
    for (int i = 0; i < ITERS; ++i) {
      CHECK_CUDA(cudaEventRecord(ev0));
      launch_bf16_ref(d_x, d_w_bf16, d_y_bf16, M, N, K, K);
      CHECK_CUDA(cudaEventRecord(ev1));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      CHECK_CUDA(cudaEventElapsedTime(&t_bf16[i], ev0, ev1));
    }

    for (int i = 0; i < WARMUP; ++i) launch_fp8_head(d_x, d_w_fp8, d_scales, d_y_fp8, M, N, K, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> t_fp8(ITERS);
    for (int i = 0; i < ITERS; ++i) {
      CHECK_CUDA(cudaEventRecord(ev0));
      launch_fp8_head(d_x, d_w_fp8, d_scales, d_y_fp8, M, N, K, K);
      CHECK_CUDA(cudaEventRecord(ev1));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      CHECK_CUDA(cudaEventElapsedTime(&t_fp8[i], ev0, ev1));
    }

    std::sort(t_bf16.begin(), t_bf16.end());
    std::sort(t_fp8.begin(), t_fp8.end());
    const double med_bf16 = t_bf16[ITERS / 2];
    const double med_fp8 = t_fp8[ITERS / 2];
    if (M == 1) {
      bf16_m1_ms = med_bf16;
      fp8_m1_ms = med_fp8;
    }

    const double bytes_bf16 = (double)N * K * 2.0 + (double)M * K * 2.0 + (double)M * N * 4.0;
    const double bytes_fp8 = (double)N * K * 1.0 + (double)N * 4.0 + (double)M * K * 2.0 + (double)M * N * 4.0;
    const double gbs_bf16 = bytes_bf16 / (med_bf16 * 1e6);
    const double gbs_fp8 = bytes_fp8 / (med_fp8 * 1e6);
    std::printf("  %2d | %9.3f %8.1f | %9.3f %8.1f %6.1f%% | %6.2fx | %+9.3f\n",
                M, med_bf16, gbs_bf16, med_fp8, gbs_fp8, 100.0 * gbs_fp8 / GB10_PEAK_GBS,
                med_bf16 / med_fp8, med_bf16 - med_fp8);
  }

  std::printf("\n  Projected lm_head savings per draft token (M=1): %.3f ms (%.3f -> %.3f ms)\n",
              bf16_m1_ms - fp8_m1_ms, bf16_m1_ms, fp8_m1_ms);
  std::printf("  Projected lm_head savings per k=6 round (1 target + 6 draft): ~%.2f ms\n",
              7.0 * (bf16_m1_ms - fp8_m1_ms));

  CHECK_CUDA(cudaEventDestroy(ev0));
  CHECK_CUDA(cudaEventDestroy(ev1));
  CHECK_CUDA(cudaFree(d_x));
  CHECK_CUDA(cudaFree(d_w_bf16));
  CHECK_CUDA(cudaFree(d_w_fp8));
  CHECK_CUDA(cudaFree(d_scales));
  CHECK_CUDA(cudaFree(d_y_bf16));
  CHECK_CUDA(cudaFree(d_y_fp8));
  return 0;
}

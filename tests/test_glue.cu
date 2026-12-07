// TF_HY4_GLUE harness: the patched production kernels against the kernels the engine launches today,
// at the Hy4 TP8 decode shapes (hidden 6144, 8 heads a rank, 576-wide latent rows), one translation unit built from
// the real sources: the patched hy4_flash.cu and mla.cu (tf_mla_chunks_r16 and tf_mla_rope, exactly as
// cuda/mla.zig launches them). Nothing below is a copy of a production kernel that could drift.
//
// Bit-exact (every byte equal) — the patch claims, and TF_HY4_GLUE=1 relies on, exact equality:
//   hc       tf_hy4_hc_pre_apply_norm  vs tf_hy4_hc_pre_apply + tf_hy4_rmsnorm16 (hn and post), rows 1..8, 16..128
//            tf_hy4_hc_head_apply_norm vs tf_hy4_hc_head_apply + tf_hy4_rmsnorm16
//            tf_hy4_rmsnorm16_vec      vs tf_hy4_rmsnorm16 on DFly's cat layout (os = 2 hd, second half)
//   mla_glue tf_hy4_rope_put           vs tf_mla_rope(q) + tf_mla_rope(k) + tf_hy4_put, several positions
//            tf_hy4_absorb_q_192_vec   vs tf_hy4_absorb_q_192
//            tf_hy4_expand_v_256_vec   vs tf_hy4_expand_v_256
//   memsets  tf_hy4_bf16_to_f32        vs memset(0) + tf_hy4_addb (with -0.0 inputs)
//            tf_mla_chunks_r16 + tf_hy4_merge_sink on 0xFF-filled Partials vs zeroed Partials: dense nch 1..2 and a
//            short sparse list over 4 chunks (dead chunks must write o = 0, m = -inf, l = 0 themselves)
// Split-KV MLA (bit 0; new numerics, opt-in only):
//   tolerance vs tf_mla_chunks_r16 + tf_hy4_merge_sink; garbage-filled Partials give the same bits (no memsets);
//   BATCH INVARIANCE: a row's bits at width W equal the same token computed alone (width 1, its own position),
//   across 512-key buckets, dense and sparse — DFly's lossless verify needs this (the baseline has it; checked too).
// Then a side-stream fork/join capture smoke test (CUDA API pattern only) and cold-L2 timings.
//
// Build on a Spark (cuda 13.x container; the flags of the hy4_flash fatbin):
//   T=<patched TensorFold (0001 + 0002)>/zig/kernels/cuda; cd "$T"
//   nvcc -O3 -std=c++20 --expt-relaxed-constexpr -gencode=arch=compute_121a,code=sm_121a \
//     -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
//     -D__CUDA_NO_HALF2_OPERATORS__ -I. -Icommon --ptxas-options=-v <path>/test_glue.cu -o /tmp/test_glue
//   /tmp/test_glue     # exit 0 = every check passed

#include "hy4_flash.cu"  // patched: the new TF_HY4_GLUE kernels + every baseline hy4 kernel
#include "mla.cu"        // tf_mla_chunks_r16, tf_mla_rope (common/mla.cuh is #pragma once)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                            \
  do {                                                                                              \
    cudaError_t err_ = (expr);                                                                      \
    if (err_ != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(2);                                                                                 \
    }                                                                                               \
  } while (0)

typedef __nv_bfloat16 bf16;

__global__ void flush_l2_kernel(uint4* buf, int64_t n4, uint32_t seed) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    uint4 v = buf[i];
    v.x ^= seed;
    buf[i] = v;
  }
}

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

// glue.zig mlaSplits: the grid's z covers the most runs a row can have, min(kParts, ceil(tiles / kMinTiles)).
static int mla_splits(int max_keys) {
  const int tiles = (max_keys + 15) / 16;
  return std::max(1, std::min(hy4_glue::kParts, (tiles + hy4_glue::kMinTiles - 1) / hy4_glue::kMinTiles));
}

template <typename T>
static std::vector<T> download(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK_CUDA(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

static bool g_ok = true;
static int g_checks = 0;

template <typename T>
static void expect_exact(const char* what, int M, const T* d_got, const T* d_ref, size_t n) {
  ++g_checks;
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
    std::printf("  FAIL %-34s M=%d: %zu / %zu values differ (first=%zu, max|diff|=%.3e)\n", what, M, bad, n, first,
                worst);
  }
}

static void expect_mla_close(const char* what, int M, const bf16* d_got, const bf16* d_ref, size_t n,
                             double max_abs_tol) {
  ++g_checks;
  const std::vector<bf16> got = download(d_got, n), ref = download(d_ref, n);
  size_t exact = 0, bad_nan = 0;
  double max_abs = 0.0, sum_sq = 0.0;
  int max_ulp = 0;
  for (size_t i = 0; i < n; ++i) {
    uint16_t gb, rb;
    std::memcpy(&gb, &got[i], 2);
    std::memcpy(&rb, &ref[i], 2);
    const float gv = bf16_bits_to_f32(gb);
    const float rv = bf16_bits_to_f32(rb);
    if (!std::isfinite(gv) || !std::isfinite(rv)) {
      ++bad_nan;
      continue;
    }
    if (gb == rb) ++exact;
    const double d = std::fabs(double(gv) - double(rv));
    max_abs = std::max(max_abs, d);
    sum_sq += d * d;
    const int32_t go = (gb & 0x8000u) ? -static_cast<int32_t>(gb & 0x7FFFu) : static_cast<int32_t>(gb);
    const int32_t ro = (rb & 0x8000u) ? -static_cast<int32_t>(rb & 0x7FFFu) : static_cast<int32_t>(rb);
    max_ulp = std::max(max_ulp, std::abs(go - ro));
  }
  const double rms = std::sqrt(sum_sq / double(std::max<size_t>(1, n)));
  const bool pass = (bad_nan == 0) && (max_abs <= max_abs_tol);
  if (!pass) g_ok = false;
  std::printf("  %s %-30s M=%d: max|diff|=%.3e rms=%.3e max_bf16_ulp=%d exact=%.1f%% nan=%zu\n", pass ? "OK  " : "FAIL",
              what, M, max_abs, rms, max_ulp, 100.0 * double(exact) / double(n), bad_nan);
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
    fn();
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

  // cuda/mla.zig chunksSmem(heads_tile = 16): wide_smem<16, 64>() dynamic bytes
  constexpr int chunks_smem = glm_attn::wide_smem<16, 64>();
  CHECK_CUDA(cudaFuncSetAttribute(tf_mla_chunks_r16, cudaFuncAttributeMaxDynamicSharedMemorySize, chunks_smem));

  // Hy4 TP8 decode shapes
  constexpr int HD = 6144, S_HC = 4, HC_SPLITS = 48;  // hcSplits(6144) = min(48, 6144 / 128)
  constexpr int H = 8, Q_DIM = 256, Q_NOPE = 192, LW = 512, KVW = 576, MAXM = 8, HC_MAXM = 128;
  constexpr int CTX = 2560, LIST_W = 2048, MAX_NCH = 5;
  constexpr float EPS = 1e-6f, HC_EPS = 1e-6f, HC_MAG = 2.0f;
  const float MLA_SCALE = 1.0f / std::sqrt(256.0f);

  std::mt19937 rng(20261207);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::uniform_real_distribution<float> nw(0.5f, 1.5f);

  auto alloc_bf16_init = [&](size_t n, float scale, bool positive, bool inject_neg0 = false) {
    std::vector<uint16_t> h(n);
    for (size_t i = 0; i < n; ++i) {
      if (inject_neg0 && (i % 17 == 0))
        h[i] = 0x8000u;  // -0.0 in bf16
      else
        h[i] = f32_to_bf16_bits(positive ? nw(rng) : nd(rng) * scale);
    }
    bf16* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * 2));
    CHECK_CUDA(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
    return d;
  };
  auto alloc_f32_init = [&](size_t n, float scale) {
    std::vector<float> h(n);
    for (auto& v : h) v = nd(rng) * scale;
    float* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * 4));
    CHECK_CUDA(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
    return d;
  };
  auto alloc_bf16_nan = [](size_t n) {
    bf16* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * 2));
    CHECK_CUDA(cudaMemset(d, 0xFF, n * 2));
    return d;
  };
  auto alloc_f32_nan = [](size_t n) {
    float* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * 4));
    CHECK_CUDA(cudaMemset(d, 0xFF, n * 4));
    return d;
  };

  // HC + RMSNorm buffers (up to hc_split_max_rows = 128 rows: the fused kernel runs wherever hcPartBytes > 0)
  bf16* d_x_hc = alloc_bf16_init((size_t)HC_MAXM * S_HC * HD, 1.0f, false);
  float* d_hc_fn = alloc_f32_init((size_t)2 * S_HC * S_HC * HD, 0.02f);
  float* d_hc_base = alloc_f32_init(2 * S_HC, 0.5f);
  float* d_hc_scale = alloc_f32_init(2, 0.5f);
  bf16* d_norm_w = alloc_bf16_init(HD, 1.0f, true);
  float* d_hc_part = alloc_f32_nan((size_t)HC_SPLITS * HC_MAXM * (2 * S_HC + 1));
  float* d_head_part = alloc_f32_nan((size_t)HC_SPLITS * HC_MAXM * (S_HC + 1));
  bf16* d_hc_h = alloc_bf16_nan((size_t)HC_MAXM * HD);
  bf16* d_hn_ref = alloc_bf16_nan((size_t)HC_MAXM * HD);
  bf16* d_hn_new = alloc_bf16_nan((size_t)HC_MAXM * HD);
  float* d_post_ref = alloc_f32_nan((size_t)HC_MAXM * S_HC);
  float* d_post_new = alloc_f32_nan((size_t)HC_MAXM * S_HC);
  bf16* d_cat_ref = alloc_bf16_nan((size_t)2 * HD);
  bf16* d_cat_new = alloc_bf16_nan((size_t)2 * HD);

  // MLA + RoPE + absorb + expand buffers
  bf16* d_q = alloc_bf16_init((size_t)MAXM * H * Q_DIM, 1.0f, false);
  bf16* d_wk = alloc_bf16_init((size_t)H * Q_NOPE * LW, 0.1f, false);
  bf16* d_wv = alloc_bf16_init((size_t)H * Q_DIM * LW, 0.1f, false);
  bf16* d_kv_rows = alloc_bf16_init((size_t)MAXM * KVW, 1.0f, false);
  bf16* d_kv_rows_ref = alloc_bf16_nan((size_t)MAXM * KVW);
  bf16* d_cache = alloc_bf16_init((size_t)CTX * KVW, 0.5f, false);
  bf16* d_cache_ref = alloc_bf16_nan((size_t)CTX * KVW);
  bf16* d_cache_new = alloc_bf16_nan((size_t)CTX * KVW);
  bf16* d_qa_ref = alloc_bf16_nan((size_t)MAXM * H * KVW);
  bf16* d_qa_new = alloc_bf16_nan((size_t)MAXM * H * KVW);
  bf16* d_qa_mla = alloc_bf16_init((size_t)MAXM * H * KVW, 0.5f, false);
  bf16* d_qa_rep = alloc_bf16_nan((size_t)MAXM * H * KVW);  // every row = row 0 of d_qa_mla (invariance runs)
  for (int r = 0; r < MAXM; ++r)
    CHECK_CUDA(cudaMemcpy(d_qa_rep + (size_t)r * H * KVW, d_qa_mla, (size_t)H * KVW * 2, cudaMemcpyDeviceToDevice));
  bf16* d_ol_ref = alloc_bf16_nan((size_t)MAXM * H * LW);
  bf16* d_ol_ref2 = alloc_bf16_nan((size_t)MAXM * H * LW);
  bf16* d_ol_new = alloc_bf16_nan((size_t)MAXM * H * LW);
  bf16* d_ol_new2 = alloc_bf16_nan((size_t)MAXM * H * LW);
  bf16* d_ol_one = alloc_bf16_nan((size_t)H * LW);
  bf16* d_o_ref = alloc_bf16_nan((size_t)MAXM * H * Q_DIM);
  bf16* d_o_new = alloc_bf16_nan((size_t)MAXM * H * Q_DIM);
  float* d_sink = alloc_f32_init(H, 1.0f);

  std::vector<float> h_inv_freq(32);
  for (int i = 0; i < 32; ++i) h_inv_freq[i] = static_cast<float>(1.0 / std::pow(1e7, (2.0 * i) / 64.0));
  float* d_inv_freq = nullptr;
  CHECK_CUDA(cudaMalloc(&d_inv_freq, 32 * 4));
  CHECK_CUDA(cudaMemcpy(d_inv_freq, h_inv_freq.data(), 32 * 4, cudaMemcpyHostToDevice));

  // bf16_to_f32 buffers (with -0.0 inputs)
  bf16* d_b2f_in = alloc_bf16_init((size_t)MAXM * HD, 1.0f, false, true);
  float* d_b2f_ref = alloc_f32_nan((size_t)MAXM * HD);
  float* d_b2f_new = alloc_f32_nan((size_t)MAXM * HD);

  // Partials: kParts splits (split-KV) or MAX_NCH chunks (baseline), whichever is larger
  constexpr int MAX_SP = hy4_glue::kParts > MAX_NCH ? hy4_glue::kParts : MAX_NCH;
  float* d_po = alloc_f32_nan((size_t)MAX_SP * MAXM * H * LW);
  float* d_pm = alloc_f32_nan((size_t)MAX_SP * MAXM * H);
  float* d_pl = alloc_f32_nan((size_t)MAX_SP * MAXM * H);
  auto fill_partials = [&](int value, int splits, int M) {
    CHECK_CUDA(cudaMemset(d_po, value, (size_t)splits * M * H * LW * 4));
    CHECK_CUDA(cudaMemset(d_pm, value, (size_t)splits * M * H * 4));
    CHECK_CUDA(cudaMemset(d_pl, value, (size_t)splits * M * H * 4));
  };

  // device pos + sparse token lists
  int *d_pos = nullptr, *d_tok = nullptr, *d_cnt = nullptr, *d_tok1 = nullptr, *d_cnt1 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_pos, 4));
  CHECK_CUDA(cudaMalloc(&d_tok, (size_t)MAXM * LIST_W * 4));
  CHECK_CUDA(cudaMalloc(&d_cnt, MAXM * 4));
  CHECK_CUDA(cudaMalloc(&d_tok1, (size_t)LIST_W * 4));
  CHECK_CUDA(cudaMalloc(&d_cnt1, 4));
  std::vector<int> h_tok((size_t)MAXM * LIST_W, 0), h_cnt(MAXM, 0);

  auto upload_pos = [&](int p0) { CHECK_CUDA(cudaMemcpy(d_pos, &p0, 4, cudaMemcpyHostToDevice)); };
  // cnt_of(r): row r's list length (the window/recall kernels pad the rest of the row with token 0)
  auto upload_sparse = [&](int M, auto cnt_of) {
    std::uniform_int_distribution<int> kd(0, CTX - 1);
    std::fill(h_tok.begin(), h_tok.end(), 0);
    for (int r = 0; r < M; ++r) {
      h_cnt[r] = cnt_of(r);
      for (int j = 0; j < h_cnt[r]; ++j) h_tok[(size_t)r * LIST_W + j] = kd(rng);
    }
    CHECK_CUDA(cudaMemcpy(d_tok, h_tok.data(), (size_t)M * LIST_W * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), M * 4, cudaMemcpyHostToDevice));
  };

  // the engine's launches (cuda/mla.zig chunks / hy4 sparseChunks + cuda.zig mergeSink)
  auto ref_dense = [&](const bf16* qa, int M, int nch, bf16* out) {
    tf_mla_chunks_r16<<<dim3(M, (H + 15) / 16, nch), 256, chunks_smem>>>(qa, d_cache, d_pos, nullptr, nullptr, d_po,
                                                                          d_pm, d_pl, M, H, 0, MLA_SCALE, 0, nullptr, 0);
    tf_hy4_merge_sink<<<dim3(M, H), 128>>>(d_po, d_pm, d_pl, d_sink, out, M, H, nch);
  };
  auto ref_sparse = [&](const bf16* qa, const int* tok, const int* cnt, int M, bf16* out) {
    const int nch = (LIST_W + 511) / 512;
    tf_mla_chunks_r16<<<dim3(M, (H + 15) / 16, nch), 256, chunks_smem>>>(qa, d_cache, nullptr, tok, cnt, d_po, d_pm,
                                                                          d_pl, M, H, LIST_W, MLA_SCALE, 1, nullptr, 0);
    tf_hy4_merge_sink<<<dim3(M, H), 128>>>(d_po, d_pm, d_pl, d_sink, out, M, H, nch);
  };
  // the patch's launches (cuda.zig mlaDecodeCausalSplit / mlaDecodeSparseSplit + mlaDecodeMerge)
  auto new_dense = [&](const bf16* qa, int M, int max_keys, bf16* out) {
    const int sp = mla_splits(max_keys);
    tf_hy4_mla_decode_causal_split<<<dim3(M, (H + 7) / 8, sp), 128>>>(qa, d_cache, d_pos, d_po, d_pm, d_pl, M, H,
                                                                      MLA_SCALE);
    tf_hy4_mla_decode_merge<<<dim3(M, H), 128>>>(d_po, d_pm, d_pl, d_sink, out, M, H, sp);
  };
  auto new_sparse = [&](const bf16* qa, const int* tok, const int* cnt, int M, bf16* out) {
    const int sp = mla_splits(LIST_W);
    tf_hy4_mla_decode_sparse_split<<<dim3(M, (H + 7) / 8, sp), 128>>>(qa, d_cache, tok, cnt, d_po, d_pm, d_pl, M, H,
                                                                      LIST_W, MLA_SCALE);
    tf_hy4_mla_decode_merge<<<dim3(M, H), 128>>>(d_po, d_pm, d_pl, d_sink, out, M, H, sp);
  };
  auto bucket = [](int keys) { return ((keys + 511) / 512) * 512; };

  // =================================================================================================
  // 1. BIT-EXACT CHECKS
  // =================================================================================================
  std::printf("\n=== 1. Bit-exactness (any mismatch prints FAIL) ===\n");
  for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128}) {
    // 1a. hc_pre_apply_norm vs hc_pre_apply + rmsnorm16 (the engine's hcPre split path, then the norm)
    tf_hy4_hc_pre_mix<<<dim3(HC_SPLITS, (M + 7) / 8), 128>>>(d_x_hc, d_hc_fn, d_hc_part, M, HD);
    CHECK_CUDA(cudaMemset(d_hn_ref, 0xFF, (size_t)M * HD * 2));
    CHECK_CUDA(cudaMemset(d_hn_new, 0xFF, (size_t)M * HD * 2));
    CHECK_CUDA(cudaMemset(d_post_ref, 0xFF, (size_t)M * S_HC * 4));
    CHECK_CUDA(cudaMemset(d_post_new, 0xFF, (size_t)M * S_HC * 4));
    tf_hy4_hc_pre_apply<<<M * ((HD + 1023) / 1024), 128>>>(d_x_hc, d_hc_part, d_hc_base, d_hc_scale, d_hc_h,
                                                           d_post_ref, M, HD, HC_SPLITS, EPS, HC_EPS, HC_MAG);
    tf_hy4_rmsnorm16<<<M, 256>>>(d_hc_h, HD, d_norm_w, d_hn_ref, HD, HD, EPS);
    tf_hy4_hc_pre_apply_norm<<<M, 256>>>(d_x_hc, d_hc_part, d_hc_base, d_hc_scale, d_norm_w, d_hn_new, d_post_new,
                                         M, HD, HC_SPLITS, EPS, HC_EPS, HC_MAG);
    CHECK_CUDA(cudaDeviceSynchronize());
    expect_exact("hc_pre_apply_norm hn", M, d_hn_new, d_hn_ref, (size_t)M * HD);
    expect_exact("hc_pre_apply_norm post", M, d_post_new, d_post_ref, (size_t)M * S_HC);
    // the attention side's baseline norm when TF_HY4_ATTN_PROJ is on (n <= 8): the same bits again
    tf_hy4_rmsnorm16_vec<<<M, 256>>>(d_hc_h, HD, d_norm_w, d_hn_ref, HD, HD, EPS);
    CHECK_CUDA(cudaDeviceSynchronize());
    expect_exact("hc_pre_apply_norm vs rmsnorm16_vec", M, d_hn_new, d_hn_ref, (size_t)M * HD);

    // 1b. hc_head_apply_norm vs hc_head_apply + rmsnorm16
    tf_hy4_hc_head_mix<<<dim3(HC_SPLITS, (M + 7) / 8), 128>>>(d_x_hc, d_hc_fn, d_head_part, M, HD);
    CHECK_CUDA(cudaMemset(d_hn_ref, 0xFF, (size_t)M * HD * 2));
    CHECK_CUDA(cudaMemset(d_hn_new, 0xFF, (size_t)M * HD * 2));
    tf_hy4_hc_head_apply<<<M * ((HD + 1023) / 1024), 128>>>(d_x_hc, d_head_part, d_hc_base, d_hc_scale, d_hc_h, M,
                                                            HD, HC_SPLITS, EPS, HC_EPS);
    tf_hy4_rmsnorm16<<<M, 256>>>(d_hc_h, HD, d_norm_w, d_hn_ref, HD, HD, EPS);
    tf_hy4_hc_head_apply_norm<<<M, 256>>>(d_x_hc, d_head_part, d_hc_base, d_hc_scale, d_norm_w, d_hn_new, M, HD,
                                          HC_SPLITS, EPS, HC_EPS);
    CHECK_CUDA(cudaDeviceSynchronize());
    expect_exact("hc_head_apply_norm hn", M, d_hn_new, d_hn_ref, (size_t)M * HD);
    if (M > MAXM) continue;  // the rest are decode-width kernels

    // 1c. rope_put vs rope(q) + rope(k) + put, at several positions (cache rows outside p0.. stay untouched)
    for (int p0 : {0, 295, 2047, CTX - MAXM}) {
      upload_pos(p0);
      CHECK_CUDA(cudaMemcpy(d_kv_rows_ref, d_kv_rows, (size_t)M * KVW * 2, cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaMemset(d_qa_ref, 0x55, (size_t)M * H * KVW * 2));
      CHECK_CUDA(cudaMemset(d_qa_new, 0x55, (size_t)M * H * KVW * 2));
      CHECK_CUDA(cudaMemset(d_cache_ref, 0x77, (size_t)CTX * KVW * 2));
      CHECK_CUDA(cudaMemset(d_cache_new, 0x77, (size_t)CTX * KVW * 2));
      tf_mla_rope<<<dim3(M, H), 32>>>(d_q + Q_NOPE, H * Q_DIM, Q_DIM, d_qa_ref + LW, H * KVW, KVW, d_pos, d_inv_freq,
                                      1.0f);
      tf_mla_rope<<<dim3(M, 1), 32>>>(d_kv_rows_ref + LW, KVW, 0, d_kv_rows_ref + LW, KVW, 0, d_pos, d_inv_freq, 1.0f);
      tf_hy4_put<<<M, 256>>>(d_cache_ref, d_kv_rows_ref, d_pos, KVW);
      tf_hy4_rope_put<<<dim3(M, H + 1), 128>>>(d_q, d_qa_new, d_kv_rows, d_cache_new, d_pos, d_inv_freq, H);
      CHECK_CUDA(cudaDeviceSynchronize());
      expect_exact("rope_put qa", M, d_qa_new, d_qa_ref, (size_t)M * H * KVW);
      expect_exact("rope_put cache (whole)", M, d_cache_new, d_cache_ref, (size_t)CTX * KVW);
    }

    // 1d. absorb_q_192_vec vs absorb_q_192 (cuda.zig absorbQ's launch: rb = rows below 64)
    CHECK_CUDA(cudaMemset(d_qa_ref, 0x55, (size_t)M * H * KVW * 2));
    CHECK_CUDA(cudaMemset(d_qa_new, 0x55, (size_t)M * H * KVW * 2));
    tf_hy4_absorb_q_192<<<dim3(H, LW / 32, 1), 128>>>(d_q, d_wk, d_qa_ref, M, H, M, Q_DIM, KVW);
    tf_hy4_absorb_q_192_vec<<<dim3(H, LW / 32, 1), 128>>>(d_q, d_wk, d_qa_new, M, H, M, Q_DIM, KVW);
    CHECK_CUDA(cudaDeviceSynchronize());
    expect_exact("absorb_q_192_vec", M, d_qa_new, d_qa_ref, (size_t)M * H * KVW);

    // 1e. expand_v_256_vec vs expand_v_256
    CHECK_CUDA(cudaMemset(d_o_ref, 0xFF, (size_t)M * H * Q_DIM * 2));
    CHECK_CUDA(cudaMemset(d_o_new, 0xFF, (size_t)M * H * Q_DIM * 2));
    tf_hy4_expand_v_256<<<dim3(H, Q_DIM / 16, 1), 128>>>(d_qa_mla, d_wv, d_o_ref, M, H, M);
    tf_hy4_expand_v_256_vec<<<dim3(H, Q_DIM / 16, 1), 128>>>(d_qa_mla, d_wv, d_o_new, M, H, M);
    CHECK_CUDA(cudaDeviceSynchronize());
    expect_exact("expand_v_256_vec", M, d_o_new, d_o_ref, (size_t)M * H * Q_DIM);

    // 1f. bf16_to_f32 vs memset(0) + addb (-0.0 inputs must come out +0.0 as 0 + -0 does)
    CHECK_CUDA(cudaMemset(d_b2f_ref, 0, (size_t)M * HD * 4));
    tf_hy4_addb<<<(M * HD + 255) / 256, 256>>>(d_b2f_ref, d_b2f_in, (int64_t)M * HD);
    CHECK_CUDA(cudaMemset(d_b2f_new, 0xFF, (size_t)M * HD * 4));
    tf_hy4_bf16_to_f32<<<(M * HD + 255) / 256, 256>>>(d_b2f_new, d_b2f_in, (int64_t)M * HD);
    CHECK_CUDA(cudaDeviceSynchronize());
    expect_exact("bf16_to_f32 (w/ -0.0)", M, d_b2f_new, d_b2f_ref, (size_t)M * HD);

    // 1g. chunks without the Partials memsets: 0xFF-filled Partials give the zeroed run's bits
    for (int p0 : {300, 508}) {  // 508: rows past 511 live in chunk 1, the first rows' chunk 1 is dead
      upload_pos(p0);
      const int nch = (p0 + M + 511) / 512;
      fill_partials(0, nch, M);
      ref_dense(d_qa_mla, M, nch, d_ol_ref);
      fill_partials(0xFF, nch, M);
      ref_dense(d_qa_mla, M, nch, d_ol_ref2);
      CHECK_CUDA(cudaDeviceSynchronize());
      expect_exact(p0 == 300 ? "chunks no-memset dense nch=1" : "chunks no-memset dense p=508", M, d_ol_ref2,
                   d_ol_ref, (size_t)M * H * LW);
    }
    upload_sparse(M, [](int r) { return 137 + 61 * r; });  // < 512: chunks 1..3 of every row are dead
    fill_partials(0, 4, M);
    ref_sparse(d_qa_mla, d_tok, d_cnt, M, d_ol_ref);
    fill_partials(0xFF, 4, M);
    ref_sparse(d_qa_mla, d_tok, d_cnt, M, d_ol_ref2);
    CHECK_CUDA(cudaDeviceSynchronize());
    expect_exact("chunks no-memset sparse dead chunks", M, d_ol_ref2, d_ol_ref, (size_t)M * H * LW);
  }
  // 1h. DFly's two norms into cat (os = 2 hd, the second at cat + hd): rmsnorm16_vec vs rmsnorm16
  CHECK_CUDA(cudaMemset(d_cat_ref, 0xFF, (size_t)2 * HD * 2));
  CHECK_CUDA(cudaMemset(d_cat_new, 0xFF, (size_t)2 * HD * 2));
  tf_hy4_rmsnorm16<<<1, 256>>>(d_x_hc, HD, d_norm_w, d_cat_ref, 2 * HD, HD, EPS);
  tf_hy4_rmsnorm16<<<1, 256>>>(d_x_hc + HD, HD, d_norm_w, d_cat_ref + HD, 2 * HD, HD, EPS);
  tf_hy4_rmsnorm16_vec<<<1, 256>>>(d_x_hc, HD, d_norm_w, d_cat_new, 2 * HD, HD, EPS);
  tf_hy4_rmsnorm16_vec<<<1, 256>>>(d_x_hc + HD, HD, d_norm_w, d_cat_new + HD, 2 * HD, HD, EPS);
  CHECK_CUDA(cudaDeviceSynchronize());
  expect_exact("dfly cat rmsnorm16_vec", 1, d_cat_new, d_cat_ref, (size_t)2 * HD);

  // =================================================================================================
  // 2. SPLIT-KV DECODE MLA (bit 0): accuracy, no memsets, batch invariance
  // =================================================================================================
  std::printf("\n=== 2. Split-KV decode MLA (new reduction order: tolerance; garbage Partials; batch invariance) ===\n");
  for (int M = 1; M <= MAXM; ++M) {
    for (int p0 : {300, 1700}) {
      upload_pos(p0);
      const int nch = (p0 + M + 511) / 512;
      fill_partials(0, nch, M);
      ref_dense(d_qa_mla, M, nch, d_ol_ref);
      fill_partials(0xFF, MAX_SP, M);
      new_dense(d_qa_mla, M, nch * 512, d_ol_new);
      fill_partials(0xAA, MAX_SP, M);
      new_dense(d_qa_mla, M, nch * 512, d_ol_new2);
      CHECK_CUDA(cudaDeviceSynchronize());
      char label[64];
      std::snprintf(label, sizeof(label), "mla_causal p=%d S=%d", p0, mla_splits(nch * 512));
      expect_mla_close(label, M, d_ol_new, d_ol_ref, (size_t)M * H * LW, 2.5e-2);
      expect_exact("mla_causal garbage-Partials", M, d_ol_new2, d_ol_new, (size_t)M * H * LW);
    }
    for (int full : {1, 0}) {
      upload_sparse(M, [&](int r) { return full ? LIST_W : 137 + 211 * r; });
      fill_partials(0, 4, M);
      ref_sparse(d_qa_mla, d_tok, d_cnt, M, d_ol_ref);
      fill_partials(0xFF, MAX_SP, M);
      new_sparse(d_qa_mla, d_tok, d_cnt, M, d_ol_new);
      fill_partials(0xAA, MAX_SP, M);
      new_sparse(d_qa_mla, d_tok, d_cnt, M, d_ol_new2);
      CHECK_CUDA(cudaDeviceSynchronize());
      expect_mla_close(full ? "mla_sparse cnt=2048" : "mla_sparse short cnt", M, d_ol_new, d_ol_ref,
                       (size_t)M * H * LW, 2.5e-2);
      expect_exact("mla_sparse garbage-Partials", M, d_ol_new2, d_ol_new, (size_t)M * H * LW);
    }
  }
  // 2b. batch invariance: row r of a width-M run at p0 against the same query alone at p0 + r (its own bucket)
  for (int p0 : {290, 505, 1020}) {  // 505 and 1020: the width-M run's bucket is past some rows' own bucket
    for (int M = 1; M <= MAXM; ++M) {
      upload_pos(p0);
      new_dense(d_qa_rep, M, bucket(p0 + M), d_ol_new);
      fill_partials(0, MAX_NCH, M);
      ref_dense(d_qa_rep, M, (p0 + M + 511) / 512, d_ol_ref);
      CHECK_CUDA(cudaDeviceSynchronize());
      for (int r = 0; r < M; ++r) {
        upload_pos(p0 + r);
        new_dense(d_qa_rep, 1, bucket(p0 + r + 1), d_ol_one);
        CHECK_CUDA(cudaDeviceSynchronize());
        expect_exact("split dense invariance (row vs alone)", M, d_ol_new + (size_t)r * H * LW, d_ol_one,
                     (size_t)H * LW);
        fill_partials(0, MAX_NCH, 1);
        ref_dense(d_qa_rep, 1, (p0 + r + 1 + 511) / 512, d_ol_one);
        CHECK_CUDA(cudaDeviceSynchronize());
        expect_exact("baseline dense invariance", M, d_ol_ref + (size_t)r * H * LW, d_ol_one, (size_t)H * LW);
      }
    }
  }
  for (int M = 2; M <= MAXM; ++M) {
    upload_sparse(M, [](int r) { return 100 + 270 * r; });  // counts <= LIST_W
    new_sparse(d_qa_rep, d_tok, d_cnt, M, d_ol_new);
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int r = 0; r < M; ++r) {
      CHECK_CUDA(cudaMemcpy(d_tok1, d_tok + (size_t)r * LIST_W, (size_t)LIST_W * 4, cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaMemcpy(d_cnt1, d_cnt + r, 4, cudaMemcpyDeviceToDevice));
      new_sparse(d_qa_rep, d_tok1, d_cnt1, 1, d_ol_one);
      CHECK_CUDA(cudaDeviceSynchronize());
      expect_exact("split sparse invariance (row vs alone)", M, d_ol_new + (size_t)r * H * LW, d_ol_one,
                   (size_t)H * LW);
    }
  }

  // =================================================================================================
  // 3. SIDE-STREAM FORK/JOIN CAPTURE SMOKE TEST (the CUDA API pattern of the overlap bit, not its kernels)
  // =================================================================================================
  std::printf("\n=== 3. Side-stream graph fork/join capture & replay (API pattern) ===\n");
  {
    cudaStream_t s1, s2;
    cudaEvent_t ev_fork, ev_join;
    CHECK_CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
    constexpr int M = 7;
    bf16* d_a_ref = alloc_bf16_nan((size_t)M * HD);
    bf16* d_a_new = alloc_bf16_nan((size_t)M * HD);
    bf16* d_b_tmp = alloc_bf16_nan((size_t)M * HD);
    tf_hy4_hc_pre_mix<<<dim3(HC_SPLITS, 1), 128, 0, s1>>>(d_x_hc, d_hc_fn, d_hc_part, M, HD);
    tf_hy4_hc_pre_apply_norm<<<M, 256, 0, s1>>>(d_x_hc, d_hc_part, d_hc_base, d_hc_scale, d_norm_w, d_a_ref,
                                                d_post_ref, M, HD, HC_SPLITS, EPS, HC_EPS, HC_MAG);
    tf_hy4_rmsnorm16_vec<<<M, 256, 0, s1>>>(d_x_hc, HD, d_norm_w, d_b_tmp, HD, HD, EPS);
    tf_hy4_add_bf16<<<(M * HD / 8 + 127) / 128, 128, 0, s1>>>(d_a_ref, d_b_tmp, (int64_t)M * HD);
    CHECK_CUDA(cudaStreamSynchronize(s1));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
    for (int rep = 0; rep < 3; ++rep) {  // the same two events reused every layer, as engine.zig does
      tf_hy4_hc_pre_mix<<<dim3(HC_SPLITS, 1), 128, 0, s1>>>(d_x_hc, d_hc_fn, d_hc_part, M, HD);
      CHECK_CUDA(cudaEventRecord(ev_fork, s1));
      CHECK_CUDA(cudaStreamWaitEvent(s2, ev_fork, 0));
      tf_hy4_rmsnorm16_vec<<<M, 256, 0, s2>>>(d_x_hc, HD, d_norm_w, d_b_tmp, HD, HD, EPS);
      CHECK_CUDA(cudaEventRecord(ev_join, s2));
      tf_hy4_hc_pre_apply_norm<<<M, 256, 0, s1>>>(d_x_hc, d_hc_part, d_hc_base, d_hc_scale, d_norm_w, d_a_new,
                                                  d_post_new, M, HD, HC_SPLITS, EPS, HC_EPS, HC_MAG);
      CHECK_CUDA(cudaStreamWaitEvent(s1, ev_join, 0));
      tf_hy4_add_bf16<<<(M * HD / 8 + 127) / 128, 128, 0, s1>>>(d_a_new, d_b_tmp, (int64_t)M * HD);
    }
    CHECK_CUDA(cudaStreamEndCapture(s1, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < 3; ++replay) CHECK_CUDA(cudaGraphLaunch(exec, s1));
    CHECK_CUDA(cudaStreamSynchronize(s1));
    expect_exact("graph fork/join replay", M, d_a_new, d_a_ref, (size_t)M * HD);
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaEventDestroy(ev_join));
    CHECK_CUDA(cudaEventDestroy(ev_fork));
    CHECK_CUDA(cudaStreamDestroy(s2));
    CHECK_CUDA(cudaStreamDestroy(s1));
    CHECK_CUDA(cudaFree(d_a_ref));
    CHECK_CUDA(cudaFree(d_a_new));
    CHECK_CUDA(cudaFree(d_b_tmp));
  }

  std::printf("\nCorrectness: %s (%d checks)\n", g_ok ? "PASS" : "FAIL", g_checks);

  // =================================================================================================
  // 4. COLD-L2 TIMINGS (48 MiB flush before every sample, median of 25; isolated kernels)
  // =================================================================================================
  constexpr int64_t FLUSH_BYTES = 48LL << 20;
  uint4* flush = nullptr;
  CHECK_CUDA(cudaMalloc(&flush, FLUSH_BYTES));
  CHECK_CUDA(cudaMemset(flush, 0, FLUSH_BYTES));
  const int64_t FN4 = FLUSH_BYTES / 16;
  std::printf("\n=== 4. Cold-L2 timings, median of 25 (us) ===\n");
  for (int M : {1, 2, 3, 5, 7, 8}) {
    upload_pos(300);
    const float mla1_ref = time_cold_us(flush, FN4, [&] {
      CHECK_CUDA(cudaMemsetAsync(d_po, 0, (size_t)M * H * LW * 4, 0));
      CHECK_CUDA(cudaMemsetAsync(d_pm, 0, (size_t)M * H * 4, 0));
      CHECK_CUDA(cudaMemsetAsync(d_pl, 0, (size_t)M * H * 4, 0));
      ref_dense(d_qa_mla, M, 1, d_ol_ref);
    });
    const float mla1_new = time_cold_us(flush, FN4, [&] { new_dense(d_qa_mla, M, 512, d_ol_new); });
    upload_sparse(M, [](int) { return LIST_W; });
    const float mla4_ref = time_cold_us(flush, FN4, [&] {
      CHECK_CUDA(cudaMemsetAsync(d_po, 0, (size_t)4 * M * H * LW * 4, 0));
      CHECK_CUDA(cudaMemsetAsync(d_pm, 0, (size_t)4 * M * H * 4, 0));
      CHECK_CUDA(cudaMemsetAsync(d_pl, 0, (size_t)4 * M * H * 4, 0));
      ref_sparse(d_qa_mla, d_tok, d_cnt, M, d_ol_ref);
    });
    const float mla4_new = time_cold_us(flush, FN4, [&] { new_sparse(d_qa_mla, d_tok, d_cnt, M, d_ol_new); });
    tf_hy4_hc_pre_mix<<<dim3(HC_SPLITS, (M + 7) / 8), 128>>>(d_x_hc, d_hc_fn, d_hc_part, M, HD);
    CHECK_CUDA(cudaDeviceSynchronize());
    const float hc_mlp_ref = time_cold_us(flush, FN4, [&] {
      tf_hy4_hc_pre_apply<<<M * ((HD + 1023) / 1024), 128>>>(d_x_hc, d_hc_part, d_hc_base, d_hc_scale, d_hc_h,
                                                             d_post_ref, M, HD, HC_SPLITS, EPS, HC_EPS, HC_MAG);
      tf_hy4_rmsnorm16<<<M, 256>>>(d_hc_h, HD, d_norm_w, d_hn_ref, HD, HD, EPS);
    });
    const float hc_attn_ref = time_cold_us(flush, FN4, [&] {
      tf_hy4_hc_pre_apply<<<M * ((HD + 1023) / 1024), 128>>>(d_x_hc, d_hc_part, d_hc_base, d_hc_scale, d_hc_h,
                                                             d_post_ref, M, HD, HC_SPLITS, EPS, HC_EPS, HC_MAG);
      tf_hy4_rmsnorm16_vec<<<M, 256>>>(d_hc_h, HD, d_norm_w, d_hn_ref, HD, HD, EPS);
    });
    const float hc_new = time_cold_us(flush, FN4, [&] {
      tf_hy4_hc_pre_apply_norm<<<M, 256>>>(d_x_hc, d_hc_part, d_hc_base, d_hc_scale, d_norm_w, d_hn_new, d_post_new,
                                           M, HD, HC_SPLITS, EPS, HC_EPS, HC_MAG);
    });
    upload_pos(295);
    const float rp_ref = time_cold_us(flush, FN4, [&] {
      tf_mla_rope<<<dim3(M, H), 32>>>(d_q + Q_NOPE, H * Q_DIM, Q_DIM, d_qa_ref + LW, H * KVW, KVW, d_pos, d_inv_freq,
                                      1.0f);
      tf_mla_rope<<<dim3(M, 1), 32>>>(d_kv_rows_ref + LW, KVW, 0, d_kv_rows_ref + LW, KVW, 0, d_pos, d_inv_freq, 1.0f);
      tf_hy4_put<<<M, 256>>>(d_cache_ref, d_kv_rows_ref, d_pos, KVW);
    });
    const float rp_new = time_cold_us(flush, FN4, [&] {
      tf_hy4_rope_put<<<dim3(M, H + 1), 128>>>(d_q, d_qa_new, d_kv_rows, d_cache_new, d_pos, d_inv_freq, H);
    });
    const float abs_ref = time_cold_us(flush, FN4, [&] {
      tf_hy4_absorb_q_192<<<dim3(H, LW / 32, 1), 128>>>(d_q, d_wk, d_qa_ref, M, H, M, Q_DIM, KVW);
    });
    const float abs_new = time_cold_us(flush, FN4, [&] {
      tf_hy4_absorb_q_192_vec<<<dim3(H, LW / 32, 1), 128>>>(d_q, d_wk, d_qa_new, M, H, M, Q_DIM, KVW);
    });
    const float exp_ref = time_cold_us(flush, FN4, [&] {
      tf_hy4_expand_v_256<<<dim3(H, Q_DIM / 16, 1), 128>>>(d_qa_mla, d_wv, d_o_ref, M, H, M);
    });
    const float exp_new = time_cold_us(flush, FN4, [&] {
      tf_hy4_expand_v_256_vec<<<dim3(H, Q_DIM / 16, 1), 128>>>(d_qa_mla, d_wv, d_o_new, M, H, M);
    });
    std::printf("M=%d\n", M);
    std::printf("  mla causal p=300 (S=%2d)     %7.1f -> %7.1f  (ref incl. its 3 memsets)\n", mla_splits(512),
                mla1_ref, mla1_new);
    std::printf("  mla sparse cnt=2048 (S=%2d)  %7.1f -> %7.1f  (ref incl. its 3 memsets)\n", mla_splits(LIST_W),
                mla4_ref, mla4_new);
    std::printf("  hc_apply + rmsnorm16 (MLP)  %7.1f -> %7.1f\n", hc_mlp_ref, hc_new);
    std::printf("  hc_apply + rmsnorm16_vec    %7.1f -> %7.1f\n", hc_attn_ref, hc_new);
    std::printf("  rope(q) + rope(k) + put     %7.1f -> %7.1f\n", rp_ref, rp_new);
    std::printf("  absorb_q_192                %7.1f -> %7.1f\n", abs_ref, abs_new);
    std::printf("  expand_v_256                %7.1f -> %7.1f\n", exp_ref, exp_new);
  }

  std::printf("\nResult: %s\n", g_ok ? "PASS" : "FAIL");
  return g_ok ? 0 : 1;
}

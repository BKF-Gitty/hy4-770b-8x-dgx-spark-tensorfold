// TF_HY4_ROCE_FAST bit 1 harness: the fused RoCE kernels from the patched hy4_flash.cu against the kernels the engine
// launches today, on ONE GPU with no NIC. The test plays the seven peers: before each launch it writes their shards
// into region.recv[slot] and their flags (= the sequence the kernel will use) into region.flags[slot], exactly at the
// roce_layout.zig offsets, in a cudaHostAllocMapped region (what memory.HostBuffer.allocMapped gives roce.zig).
//
// Checks (every byte equal; this is what makes TF_HY4_ROCE_FAST=2/3 lossless):
//   tf_hy4_roce_sum_f32      vs tf_hy4_rank_sum           over the gathered [world][n] (Model.sum)
//   tf_hy4_roce_sum_bf16     vs tf_hy4_rank_sum_bf16                                   (Model.sumBf16)
//   tf_hy4_roce_sum_bf16+add vs tf_hy4_rank_sum_bf16 + tf_hy4_addb                     (Model.sumBf16Addb)
//   tf_hy4_roce_sum_hc_post  vs tf_hy4_rank_sum_bf16 + tf_hy4_hc_post                  (Model.sumBf16HcPost)
//   tf_hy4_roce_gather_fast  vs the expected rank-order all-gather                     (Gather.gather)
// and the protocol words: send[slot] holds this rank's shard, ctrl[c_nbytes + slot] its size, ctrl[c_seq] the sequence,
// counters.seq advances by one a launch (slots alternate); world 2 and 8, one and two HCAs, every rank, grids 1..48.
// Then: a 2-launch CUDA graph replayed twice (the sequence lives on the device, not in the graph), and a missing flag
// with a small spin limit: the kernel must poison (c_error = seq, c_hca/c_peer = the missing stripe) and every later
// launch must return without touching its output.
//
// Build on a Spark when the GPU is free (cuda 13.x; the flags of the hy4_flash fatbin, as test_glue.cu):
//   T=<patched TensorFold (0001 + 0002)>/zig/kernels/cuda; cd "$T"
//   nvcc -O3 -std=c++20 --expt-relaxed-constexpr -gencode=arch=compute_121a,code=sm_121a \
//     -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
//     -D__CUDA_NO_HALF2_OPERATORS__ -I. -Icommon <path>/test_roce_fast.cu -o /tmp/test_roce_fast
//   /tmp/test_roce_fast     # exit 0 = every check passed

#include "hy4_flash.cu"  // patched: tf_hy4_roce_* + every baseline hy4 kernel

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                   \
  do {                                                                                     \
    cudaError_t e_ = (expr);                                                               \
    if (e_ != cudaSuccess) {                                                               \
      std::fprintf(stderr, "CUDA %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,            \
                   cudaGetErrorString(e_));                                                \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

static int g_fail = 0, g_pass = 0;
static void check(bool ok, const char* what, int world, int n_hca, int rank, size_t n) {
  if (ok) {
    ++g_pass;
    return;
  }
  ++g_fail;
  std::printf("FAIL %s world=%d hcas=%d rank=%d n=%zu\n", what, world, n_hca, rank, n);
}

// roce_layout.zig: slots 2, flag_stride 128, verbs.max_hcas 2; ctrl words c_seq 0, c_nbytes 1 (+slot), c_error 3,
// c_hca 4, c_peer 5.
struct Layout {
  size_t slot_bytes, peers, recv, flags, send, ctrl, total;
  static Layout of(size_t max_bytes, int world) {
    Layout l{};
    l.peers = (size_t)world - 1;
    l.slot_bytes = (max_bytes + 4095) / 4096 * 4096;
    l.recv = 0;
    l.flags = 2 * l.peers * l.slot_bytes;
    l.send = l.flags + 2 * l.peers * 2 * 128;
    l.ctrl = l.send + 2 * l.slot_bytes;
    l.total = l.ctrl + 128;
    return l;
  }
  size_t recvAt(size_t slot, size_t p) const { return recv + (slot * peers + p) * slot_bytes; }
  size_t flagAt(size_t slot, size_t p, size_t h, size_t n_hca) const {
    return flags + ((slot * peers + p) * n_hca + h) * 128;
  }
};

struct Rig {
  int world, n_hca, rank;
  Layout l;
  uint8_t* host = nullptr;  // mapped
  uint8_t* dev = nullptr;   // its device address
  uint32_t* counters = nullptr;
  uint32_t seq = 0;  // the sequence the last launch used (counters.seq)
  Rig(int w, int h, int r, size_t max_bytes) : world(w), n_hca(h), rank(r), l(Layout::of(max_bytes, w)) {
    CHECK_CUDA(cudaHostAlloc((void**)&host, l.total, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(host, 0, l.total);
    CHECK_CUDA(cudaHostGetDevicePointer((void**)&dev, host, 0));
    CHECK_CUDA(cudaMalloc(&counters, 256));
    CHECK_CUDA(cudaMemset(counters, 0, 256));
  }
  ~Rig() {
    cudaFreeHost(host);
    cudaFree(counters);
  }
  uint32_t* ctrl() { return reinterpret_cast<uint32_t*>(host + l.ctrl); }
  // The peers' side of sequence s: every peer's shard of `bytes` from shards[r] into recv[slot][p], then each HCA's flag
  // (flags = s; skip one (p, h) to model a lost stripe).
  void peersSend(uint32_t s, const std::vector<std::vector<uint8_t>>& shards, size_t bytes, int skip_p = -1,
                 int skip_h = -1) {
    const size_t slot = s & 1u;
    for (int r = 0; r < world; ++r) {
      if (r == rank) continue;
      const size_t p = (size_t)(r < rank ? r : r - 1);
      std::memcpy(host + l.recvAt(slot, p), shards[r].data(), bytes);
    }
    for (size_t p = 0; p < l.peers; ++p)
      for (int h = 0; h < n_hca; ++h) {
        uint32_t* f = reinterpret_cast<uint32_t*>(host + l.flagAt(slot, p, h, n_hca));
        if ((int)p == skip_p && h == skip_h) continue;
        __atomic_store_n(f, s, __ATOMIC_RELEASE);
      }
  }
  bool protocolOk(uint32_t s, const uint8_t* own, size_t bytes) {
    const size_t slot = s & 1u;
    const uint32_t* c = ctrl();
    bool ok = c[0] == s && c[1 + slot] == (uint32_t)bytes && c[3] == 0;
    ok = ok && std::memcmp(host + l.send + slot * l.slot_bytes, own, bytes) == 0;
    uint32_t dseq = 0;
    CHECK_CUDA(cudaMemcpy(&dseq, counters, 4, cudaMemcpyDeviceToHost));
    return ok && dseq == s;
  }
};

static unsigned grid_of(size_t packs, unsigned cap) {
  size_t g = (packs + 127) / 128;
  return (unsigned)std::max<size_t>(1, std::min<size_t>(g, cap));
}

static uint16_t bf16_bits(float f) {  // round-to-nearest-even, finite inputs
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static std::mt19937 rng(1234);
static std::vector<uint8_t> rand_bf16(size_t n, float scale) {
  std::normal_distribution<float> nd(0.f, scale);
  std::vector<uint8_t> v(n * 2);
  for (size_t i = 0; i < n; ++i) {
    uint16_t b = bf16_bits(nd(rng));
    std::memcpy(&v[i * 2], &b, 2);
  }
  return v;
}
static std::vector<uint8_t> rand_f32(size_t n, float scale) {
  std::normal_distribution<float> nd(0.f, scale);
  std::vector<uint8_t> v(n * 4);
  for (size_t i = 0; i < n; ++i) {
    float f = nd(rng);
    std::memcpy(&v[i * 4], &f, 4);
  }
  return v;
}

template <class T>
static T* dupload(const std::vector<uint8_t>& v) {
  T* d = nullptr;
  CHECK_CUDA(cudaMalloc(&d, std::max<size_t>(v.size(), 16)));
  CHECK_CUDA(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice));
  return d;
}
static std::vector<uint8_t> download(const void* d, size_t bytes) {
  std::vector<uint8_t> v(bytes);
  CHECK_CUDA(cudaMemcpy(v.data(), d, bytes, cudaMemcpyDeviceToHost));
  return v;
}
// all [world][bytes] in rank order (what Gather.gather / NCCL would produce)
static std::vector<uint8_t> gathered(const std::vector<std::vector<uint8_t>>& shards, size_t bytes) {
  std::vector<uint8_t> all;
  for (auto& s : shards) all.insert(all.end(), s.begin(), s.begin() + bytes);
  return all;
}

constexpr uint32_t kSpin = 100000000u;  // roce.zig spin_limit
constexpr unsigned kCap = 48;            // engine roce_max_grid on GB10 (min(sms, 48))

// One rank's every fused kernel at element count n (bf16 n % 8 == 0; f32 n % 4 == 0).
static void run_case(Rig& g, size_t n_bf16, int rows, int D) {
  const int W = g.world;
  // ---- Model.sumBf16: in place
  {
    const size_t bytes = n_bf16 * 2, packs = bytes / 16;
    std::vector<std::vector<uint8_t>> sh(W);
    for (int r = 0; r < W; ++r) sh[r] = rand_bf16(n_bf16, 1.0f + r);
    auto all = gathered(sh, bytes);
    __nv_bfloat16* d_all = dupload<__nv_bfloat16>(all);
    __nv_bfloat16* d_ref = dupload<__nv_bfloat16>(sh[g.rank]);
    tf_hy4_rank_sum_bf16<<<(unsigned)std::min<size_t>((n_bf16 + 127) / 128, 4096), 128>>>(d_ref, d_all, (int64_t)n_bf16, W);
    __nv_bfloat16* d_io = dupload<__nv_bfloat16>(sh[g.rank]);
    const uint32_t s = g.seq + 1;
    g.peersSend(s, sh, bytes);
    tf_hy4_roce_sum_bf16<<<grid_of(packs, kCap), 128>>>(d_io, nullptr, (int)packs, g.rank, g.dev + g.l.recv,
                                                          (const uint32_t*)(g.dev + g.l.flags), g.dev + g.l.send,
                                                          (uint32_t*)(g.dev + g.l.ctrl), (int64_t)g.l.slot_bytes,
                                                          g.counters, kSpin, g.n_hca, W);
    CHECK_CUDA(cudaDeviceSynchronize());
    g.seq = s;
    check(download(d_io, bytes) == download(d_ref, bytes), "roce_sum_bf16 == rank_sum_bf16", W, g.n_hca, g.rank, n_bf16);
    check(g.protocolOk(s, sh[g.rank].data(), bytes), "roce_sum_bf16 protocol words", W, g.n_hca, g.rank, n_bf16);
    // ---- Model.sumBf16Addb: dst_f32 += bf16(sum)
    auto acc0 = rand_f32(n_bf16, 3.0f);
    float* d_acc_ref = dupload<float>(acc0);
    float* d_acc = dupload<float>(acc0);
    tf_hy4_addb<<<(unsigned)((n_bf16 + 255) / 256), 256>>>(d_acc_ref, d_ref, (int64_t)n_bf16);
    __nv_bfloat16* d_io2 = dupload<__nv_bfloat16>(sh[g.rank]);
    const uint32_t s2 = g.seq + 1;
    g.peersSend(s2, sh, bytes);
    tf_hy4_roce_sum_bf16<<<grid_of(packs, kCap), 128>>>(d_io2, d_acc, (int)packs, g.rank, g.dev + g.l.recv,
                                                          (const uint32_t*)(g.dev + g.l.flags), g.dev + g.l.send,
                                                          (uint32_t*)(g.dev + g.l.ctrl), (int64_t)g.l.slot_bytes,
                                                          g.counters, kSpin, g.n_hca, W);
    CHECK_CUDA(cudaDeviceSynchronize());
    g.seq = s2;
    check(download(d_acc, n_bf16 * 4) == download(d_acc_ref, n_bf16 * 4), "roce_sum_bf16+addb == rank_sum_bf16+addb", W,
          g.n_hca, g.rank, n_bf16);
    check(download(d_io2, bytes) == sh[g.rank], "roce_sum_bf16+addb leaves its input", W, g.n_hca, g.rank, n_bf16);
    check(g.protocolOk(s2, sh[g.rank].data(), bytes), "roce_sum_bf16+addb protocol words", W, g.n_hca, g.rank, n_bf16);
    // ---- Gather.gather
    __nv_bfloat16* d_send = dupload<__nv_bfloat16>(sh[g.rank]);
    uint8_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_out, W * bytes));
    CHECK_CUDA(cudaMemset(d_out, 0xA5, W * bytes));
    const uint32_t s3 = g.seq + 1;
    g.peersSend(s3, sh, bytes);
    const unsigned gg = (unsigned)std::max<size_t>(1, std::min<size_t>((packs + 127) / 128, 32));  // fast_max_blocks
    tf_hy4_roce_gather_fast<<<gg, 128>>>(d_send, d_out, (int)packs, g.rank, g.dev + g.l.recv,
                                         (const uint32_t*)(g.dev + g.l.flags), g.dev + g.l.send,
                                         (uint32_t*)(g.dev + g.l.ctrl), (int64_t)g.l.slot_bytes, g.counters, 0, kSpin,
                                         g.n_hca, W);
    CHECK_CUDA(cudaDeviceSynchronize());
    g.seq = s3;
    check(download(d_out, W * bytes) == all, "roce_gather_fast == all-gather", W, g.n_hca, g.rank, n_bf16);
    check(g.protocolOk(s3, sh[g.rank].data(), bytes), "roce_gather_fast protocol words", W, g.n_hca, g.rank, n_bf16);
    cudaFree(d_all), cudaFree(d_ref), cudaFree(d_io), cudaFree(d_acc_ref), cudaFree(d_acc), cudaFree(d_io2);
    cudaFree(d_send), cudaFree(d_out);
  }
  // ---- Model.sum (f32, in place), same element count as fp32
  {
    const size_t n = n_bf16 / 2 * 2, bytes = n * 4, packs = bytes / 16;
    if (bytes <= g.l.slot_bytes) {
      std::vector<std::vector<uint8_t>> sh(W);
      for (int r = 0; r < W; ++r) sh[r] = rand_f32(n, 1.0f + r);
      auto all = gathered(sh, bytes);
      float* d_all = dupload<float>(all);
      float* d_ref = dupload<float>(sh[g.rank]);
      tf_hy4_rank_sum<<<(unsigned)std::min<size_t>((n / 4 + 255) / 256 + 1, 4096), 256>>>(d_ref, d_all, (int64_t)n, W);
      float* d_io = dupload<float>(sh[g.rank]);
      const uint32_t s = g.seq + 1;
      g.peersSend(s, sh, bytes);
      tf_hy4_roce_sum_f32<<<grid_of(packs, kCap), 128>>>(d_io, (int)packs, g.rank, g.dev + g.l.recv,
                                                           (const uint32_t*)(g.dev + g.l.flags), g.dev + g.l.send,
                                                           (uint32_t*)(g.dev + g.l.ctrl), (int64_t)g.l.slot_bytes,
                                                           g.counters, kSpin, g.n_hca, W);
      CHECK_CUDA(cudaDeviceSynchronize());
      g.seq = s;
      check(download(d_io, bytes) == download(d_ref, bytes), "roce_sum_f32 == rank_sum", W, g.n_hca, g.rank, n);
      check(g.protocolOk(s, sh[g.rank].data(), bytes), "roce_sum_f32 protocol words", W, g.n_hca, g.rank, n);
      cudaFree(d_all), cudaFree(d_ref), cudaFree(d_io);
    }
  }
  // ---- Model.sumBf16HcPost: x [rows][4][D] += post_k * bf16(sum)
  if (rows > 0) {
    const size_t n = (size_t)rows * D, bytes = n * 2, packs = bytes / 16;
    std::vector<std::vector<uint8_t>> sh(W);
    for (int r = 0; r < W; ++r) sh[r] = rand_bf16(n, 0.5f + r);
    auto all = gathered(sh, bytes);
    auto x0 = rand_bf16((size_t)rows * 4 * D, 2.0f);
    auto post = rand_f32((size_t)rows * 4, 1.0f);
    __nv_bfloat16* d_all = dupload<__nv_bfloat16>(all);
    __nv_bfloat16* d_sum = dupload<__nv_bfloat16>(sh[g.rank]);
    __nv_bfloat16* d_xref = dupload<__nv_bfloat16>(x0);
    __nv_bfloat16* d_x = dupload<__nv_bfloat16>(x0);
    float* d_post = dupload<float>(post);
    tf_hy4_rank_sum_bf16<<<(unsigned)std::min<size_t>((n + 127) / 128, 4096), 128>>>(d_sum, d_all, (int64_t)n, W);
    tf_hy4_hc_post<<<(unsigned)(rows * ((D + 1023) / 1024)), 128>>>(d_xref, d_sum, d_post, (int64_t)D);
    __nv_bfloat16* d_send = dupload<__nv_bfloat16>(sh[g.rank]);
    const uint32_t s = g.seq + 1;
    g.peersSend(s, sh, bytes);
    tf_hy4_roce_sum_hc_post<<<grid_of(packs, kCap), 128>>>(d_x, d_send, d_post, (int)packs, D / 8, g.rank,
                                                             g.dev + g.l.recv, (const uint32_t*)(g.dev + g.l.flags),
                                                             g.dev + g.l.send, (uint32_t*)(g.dev + g.l.ctrl),
                                                             (int64_t)g.l.slot_bytes, g.counters, kSpin, g.n_hca, W);
    CHECK_CUDA(cudaDeviceSynchronize());
    g.seq = s;
    check(download(d_x, x0.size()) == download(d_xref, x0.size()), "roce_sum_hc_post == rank_sum_bf16+hc_post", W,
          g.n_hca, g.rank, n);
    check(g.protocolOk(s, sh[g.rank].data(), bytes), "roce_sum_hc_post protocol words", W, g.n_hca, g.rank, n);
    cudaFree(d_all), cudaFree(d_sum), cudaFree(d_xref), cudaFree(d_x), cudaFree(d_post), cudaFree(d_send);
  }
}

// Two fused launches captured once, replayed twice: each replay must use the device's next sequences and slots.
static void graph_case(int world, int n_hca, int rank) {
  const size_t n = 6144 * 3, bytes = n * 2, packs = bytes / 16;
  Rig g(world, n_hca, rank, 512 << 10);
  std::vector<std::vector<uint8_t>> sh(world);
  for (int r = 0; r < world; ++r) sh[r] = rand_bf16(n, 1.0f + r);
  auto all = gathered(sh, bytes);
  __nv_bfloat16* d_all = dupload<__nv_bfloat16>(all);
  __nv_bfloat16* d_ref = dupload<__nv_bfloat16>(sh[rank]);
  tf_hy4_rank_sum_bf16<<<(unsigned)((n + 127) / 128), 128>>>(d_ref, d_all, (int64_t)n, world);
  auto ref = download(d_ref, bytes);
  __nv_bfloat16 *a = dupload<__nv_bfloat16>(sh[rank]), *b = dupload<__nv_bfloat16>(sh[rank]);
  cudaStream_t st;
  CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  for (__nv_bfloat16* io : {a, b})
    tf_hy4_roce_sum_bf16<<<grid_of(packs, kCap), 128, 0, st>>>(io, nullptr, (int)packs, rank, g.dev + g.l.recv,
                                                                (const uint32_t*)(g.dev + g.l.flags), g.dev + g.l.send,
                                                                (uint32_t*)(g.dev + g.l.ctrl), (int64_t)g.l.slot_bytes,
                                                                g.counters, kSpin, n_hca, world);
  CHECK_CUDA(cudaStreamEndCapture(st, &graph));
  CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  for (int rep = 0; rep < 2; ++rep) {
    CHECK_CUDA(cudaMemcpy(a, sh[rank].data(), bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b, sh[rank].data(), bytes, cudaMemcpyHostToDevice));
    g.peersSend(g.seq + 1, sh, bytes);  // both slots ready before the replay
    g.peersSend(g.seq + 2, sh, bytes);
    CHECK_CUDA(cudaGraphLaunch(exec, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    g.seq += 2;
    check(download(a, bytes) == ref && download(b, bytes) == ref, "graph replay bits", world, n_hca, rank, n);
    check(g.protocolOk(g.seq, sh[rank].data(), bytes), "graph replay sequence on the device", world, n_hca, rank, n);
  }
  cudaGraphExecDestroy(exec), cudaGraphDestroy(graph), cudaStreamDestroy(st);
  cudaFree(d_all), cudaFree(d_ref), cudaFree(a), cudaFree(b);
}

// A stripe that never lands: poison words, then every later launch returns at once and leaves its output alone.
static void poison_case(int world, int n_hca, int rank, int miss_p, int miss_h) {
  const size_t n = 6144, bytes = n * 2, packs = bytes / 16;
  Rig g(world, n_hca, rank, 512 << 10);
  std::vector<std::vector<uint8_t>> sh(world);
  for (int r = 0; r < world; ++r) sh[r] = rand_bf16(n, 1.0f);
  __nv_bfloat16* io = dupload<__nv_bfloat16>(sh[rank]);
  const uint32_t s = 1;
  g.peersSend(s, sh, bytes, miss_p, miss_h);
  tf_hy4_roce_sum_bf16<<<grid_of(packs, kCap), 128>>>(io, nullptr, (int)packs, rank, g.dev + g.l.recv,
                                                        (const uint32_t*)(g.dev + g.l.flags), g.dev + g.l.send,
                                                        (uint32_t*)(g.dev + g.l.ctrl), (int64_t)g.l.slot_bytes,
                                                        g.counters, 20000u, n_hca, world);
  CHECK_CUDA(cudaDeviceSynchronize());
  const uint32_t* c = g.ctrl();
  const int sender = miss_p < rank ? miss_p : miss_p + 1;
  check(c[3] == s && c[4] == (uint32_t)miss_h && c[5] == (uint32_t)sender, "poison names seq/hca/peer", world, n_hca,
        rank, n);
  check(download(io, bytes) == sh[rank], "poisoned launch leaves its output", world, n_hca, rank, n);
  uint32_t cnt[4];
  CHECK_CUDA(cudaMemcpy(cnt, g.counters, 16, cudaMemcpyDeviceToHost));
  check(cnt[3] == 1u, "counters.poisoned set", world, n_hca, rank, n);
  // a later launch with every flag present must still refuse (fail-stop until the host's check())
  const uint32_t ctrl_seq = c[0];
  g.peersSend(s + 1, sh, bytes);
  auto other = rand_bf16(n, 1.0f);
  CHECK_CUDA(cudaMemcpy(io, other.data(), bytes, cudaMemcpyHostToDevice));
  tf_hy4_roce_sum_bf16<<<grid_of(packs, kCap), 128>>>(io, nullptr, (int)packs, rank, g.dev + g.l.recv,
                                                        (const uint32_t*)(g.dev + g.l.flags), g.dev + g.l.send,
                                                        (uint32_t*)(g.dev + g.l.ctrl), (int64_t)g.l.slot_bytes,
                                                        g.counters, kSpin, n_hca, world);
  CHECK_CUDA(cudaDeviceSynchronize());
  check(download(io, bytes) == other && c[0] == ctrl_seq, "after poison: no doorbell, output untouched", world, n_hca,
        rank, n);
  cudaFree(io);
}

int main() {
  // element counts (bf16): 8 (one pack), 64, 6144 (one hidden row), 3 and 7 rows, 7 rows fp32-sized, 512 KiB cap
  const size_t counts[] = {8, 64, 520, 6144, 6144 * 3, 6144 * 7, 6144 * 14, 256 * 1024};
  for (int world : {2, 8})
    for (int n_hca : {1, 2})
      for (int rank = 0; rank < world; ++rank) {
        Rig g(world, n_hca, rank, 512 << 10);
        for (size_t n : counts) {
          const int rows = (n % 6144 == 0 && n / 6144 <= 8) ? (int)(n / 6144) : 0;
          run_case(g, n, rows, 6144);
        }
      }
  graph_case(8, 2, 3);
  graph_case(2, 1, 1);
  poison_case(8, 2, 0, 6, 1);
  poison_case(8, 2, 5, 2, 0);
  poison_case(2, 1, 1, 0, 0);
  std::printf("%d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}

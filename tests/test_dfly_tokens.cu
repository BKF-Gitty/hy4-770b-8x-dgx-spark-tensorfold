// tf_hy4_dfly_tokens harness: each DFly block row r gets the kept target row's snapshot keys t (0 <= t < pos[0]) in
// snapshot order, then pos[0] .. pos[0] + r; cnt[r] = kept + r + 1. Checked against a host reference (contents AND
// order), and byte-identical across 20 launches (the old atomicAdd slot grab gave a run-dependent order).
// Build: tests/build-tests.sh test_dfly_tokens. Run: tests/bin/test_dfly_tokens  (exit 0 = all passed)
#include "hy4_flash.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)
int main() {
  const int W = 2048 + 8, ROWS = 7, SLOTS = 7;
  int fails = 0, checks = 0; uint32_t seed = 12345;
  auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
  int *dsnap, *dcnt, *dslot, *dpos, *dtok, *dout;
  CK(cudaMalloc(&dsnap, SLOTS * 2048 * 4)); CK(cudaMalloc(&dcnt, SLOTS * 4)); CK(cudaMalloc(&dslot, 4)); CK(cudaMalloc(&dpos, 4));
  CK(cudaMalloc(&dtok, ROWS * W * 4)); CK(cudaMalloc(&dout, ROWS * 4));
  for (int c = 0; c < 60; ++c) {
    const int n = (c % 6 == 0) ? 2048 : (c % 6 == 1) ? 0 : (c % 6 == 2) ? 1 : (int)(rnd() % 2049);
    const int p = 2049 + (int)(rnd() % 130000), slot = (int)(rnd() % SLOTS), rows = 1 + (int)(rnd() % ROWS);
    std::vector<int> snap(SLOTS * 2048, -7), cnts(SLOTS, 0);
    for (int i = 0; i < n; ++i) {  // ascending keys, some at/after p, some -1 (unused), as the select leaves them
      const int kind = rnd() % 10;
      snap[slot * 2048 + i] = kind == 0 ? -1 : kind == 1 ? p + (int)(rnd() % 50) : (int)((long long)i * p / 2048 + rnd() % 3);
    }
    cnts[slot] = n;
    CK(cudaMemcpy(dsnap, snap.data(), snap.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dcnt, cnts.data(), SLOTS * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dslot, &slot, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dpos, &p, 4, cudaMemcpyHostToDevice));
    std::vector<int> want(ROWS * W, 0x5a5a5a5a), wcnt(ROWS, 0x5a5a5a5a), kept;
    for (int i = 0; i < n; ++i) { const int t = snap[slot * 2048 + i]; if (t >= 0 && t < p) kept.push_back(t); }
    for (int r = 0; r < rows; ++r) {
      for (size_t j = 0; j < kept.size(); ++j) want[r * W + j] = kept[j];
      for (int j = 0; j <= r; ++j) want[r * W + kept.size() + j] = p + j;
      wcnt[r] = (int)kept.size() + r + 1;
    }
    std::vector<int> first;
    for (int rep = 0; rep < 20; ++rep) {
      CK(cudaMemset(dtok, 0x5a, ROWS * W * 4)); CK(cudaMemset(dout, 0x5a, ROWS * 4));
      tf_hy4_dfly_tokens<<<rows, 256>>>(dsnap, dcnt, dslot, dpos, dtok, dout, W);
      CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
      std::vector<int> got(ROWS * W), gcnt(ROWS);
      CK(cudaMemcpy(got.data(), dtok, got.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(gcnt.data(), dout, ROWS * 4, cudaMemcpyDeviceToHost));
      ++checks;
      if (got != want || gcnt != wcnt) { ++fails; if (fails < 5) printf("FAIL case %d rep %d: n=%d p=%d rows=%d kept=%zu\n", c, rep, n, p, rows, kept.size()); break; }
    }
  }
  printf("%d checks (60 cases x 20 launches), %d failed\n%s\n", checks, fails, fails ? "FAILED" : "ALL CHECKS PASSED");
  return fails ? 1 : 0;
}

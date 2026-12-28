// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DirectPush receive for a cooperative grid with one producer block per
// row followed by independent blocks consuming the whole normalized batch.
#pragma once

#include "comm/nvlink_comm_common.cuh"

namespace onecat::sm70::sandwich {

struct Mailbox {
  uint32_t* generation;
  uint32_t* done;
  uint4* first;
  uint4* second;
};

// Exactly Hidden / 8 threads. Keep the rounding points and both warp trees
// of the standalone sandwich kernel. No producer waits for a local block.
template <int Hidden>
__device__ __forceinline__ void receive_row(
    const comm::P2PDevTable* tbl, Mailbox mail, int self,
    const OnecatCommSandwichNormDesc& norm) {
  using namespace onecat::comm;
  static_assert(Hidden % 256 == 0 && Hidden <= 8192);
  __shared__ float post_sums[32], pre_sums[32];
  const int base = blockIdx.x * (Hidden / 8);
  const int t = threadIdx.x;
  const unsigned slot = (ld_global_cv_u32(mail.generation) + 1u) & 1u;
  auto* rx = slot ? mail.second : mail.first;
  auto* hidden = static_cast<uint4*>(norm.hidden_inout) + base;
  auto* residual = static_cast<uint4*>(norm.residual_inout) + base;
  // The input is overwritten here and consumed in this launch. Never put
  // the old partial in L1 or use a read-only load for the changing data.
  const uint4 own = push_escape_sentinel_u4(__ldcg(hidden + t));
  const uint4 skip = residual[t];
  const uint4 post = __ldg(static_cast<const uint4*>(norm.post_norm_weight) + t);
  float a, b, c, d, e, f, g, h;
  p2p_recv_reduce_and_reset_u4<4>(tbl, rx, (self + 1) & 3, (self + 2) & 3,
                                 (self + 3) & 3, base, t, own, a, b, c, d, e, f, g, h);
  const uint4 x = pack_f8_to_u4(a, b, c, d, e, f, g, h);
  const float sum1 = fast_block_reduce_sum(sum_sq_u4(x), post_sums);
  const float inv1 = rsqrtf(sum1 * (1.f / Hidden) + norm.post_eps);
  const uint4 pre = __ldg(static_cast<const uint4*>(norm.next_norm_weight) + t);
  const uint4 y = ll_ar_sum2<true>(skip, norm_scale_u4(x, post, inv1, 1.f));
  residual[t] = y;
  const float sum2 = fast_block_reduce_sum(sum_sq_u4(y), pre_sums);
  const float inv2 = rsqrtf(sum2 * (1.f / Hidden) + norm.next_eps);
  hidden[t] = norm_scale_u4(y, pre, inv2, 1.f);
  __syncthreads();
  if (!t) {
    asm volatile("atom.release.gpu.global.add.u32 _, [%0], 1;"
                 : : "l"(mail.done) : "memory");
  }
}

// Extra warps join the original 26-warp reductions with zero contributions.
template<int Width, int Ranks>
__device__ __forceinline__ void receive_padded(
    const comm::P2PDevTable* tbl, Mailbox mail, int self,
    const OnecatCommSandwichNormDesc& norm, float* scratch) {
  using namespace onecat::comm;
  constexpr int Vecs = Width / 8;
  static_assert(Ranks == 2 || Ranks == 4);
  static_assert(Width % 256 == 0 && Width <= 8192);
  auto* post_sums = scratch;
  auto* pre_sums = scratch + 32;
  const int base = blockIdx.x * (Width / 8);
  const int t = threadIdx.x;
  const unsigned slot = (ld_global_cv_u32(mail.generation) + 1u) & 1u;
  auto* rx = slot ? mail.second : mail.first;
  auto* hidden = static_cast<uint4*>(norm.hidden_inout) + base;
  auto* residual = static_cast<uint4*>(norm.residual_inout) + base;
  // The input is overwritten here and consumed in this launch. Never put
  // the old partial in L1 or use a read-only load for the changing data.
  uint4 x{}, skip{}, post{};
  if (t < Vecs) {
    const uint4 own = push_escape_sentinel_u4(__ldcg(hidden + t));
    skip = residual[t];
    post = __ldg(static_cast<const uint4*>(norm.post_norm_weight) + t);
    float a, b, c, d, e, f, g, h;
    p2p_recv_reduce_and_reset_u4<Ranks>(tbl, rx, (self + 1) & (Ranks - 1), (self + 2) & (Ranks - 1),
                                      (self + 3) & (Ranks - 1), base, t, own, a, b, c, d, e, f, g, h);
    x = pack_f8_to_u4(a, b, c, d, e, f, g, h);
  }
  const float sum1 = fast_block_reduce_sum(sum_sq_u4(x), post_sums);
  const float inv1 = rsqrtf(sum1 * (1.f / Width) + norm.post_eps);
  const uint4 pre = __ldg(static_cast<const uint4*>(norm.next_norm_weight) + (t < Vecs ? t : 0));
  const uint4 y = ll_ar_sum2<true>(skip, norm_scale_u4(x, post, inv1, 1.f));
  if (t < Vecs) residual[t] = y;
  const float sum2 = fast_block_reduce_sum(sum_sq_u4(y), pre_sums);
  const float inv2 = rsqrtf(sum2 * (1.f / Width) + norm.next_eps);
  if (t < Vecs) hidden[t] = norm_scale_u4(y, pre, inv2, 1.f);
  __syncthreads();
  if (!t) {
    asm volatile("atom.release.gpu.global.add.u32 _, [%0], 1;"
                 : : "l"(mail.done) : "memory");
  }
}

// done starts at zero. The first 'rows' increments publish complete rows.
// Only after an acquire has seen all of them may a consumer increment it.
// Thus a delayed block can see a count greater than 'rows', never a stale
// ready flag. One CTA barrier carries the acquire to every consuming lane.
__device__ __forceinline__ void await_rows(
    const comm::P2PDevTable* tbl, Mailbox mail, unsigned rows) {
  if (!threadIdx.x) {
    unsigned ready, misses = 0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                   : "=r"(ready) : "l"(mail.done) : "memory");
      if (ready >= rows) break;
      comm::spin_miss(tbl, misses);
    }
  }
  __syncthreads();
}

// Exactly one thread per consumer. The last arrival resets done atomically.
// The next DirectPush reads generation on the same stream after this grid.
__device__ __forceinline__ void finish_consumer(Mailbox mail) {
  if (atomicInc(mail.done, gridDim.x - 1) == gridDim.x - 1)
    comm::st_cg_u32(mail.generation, comm::ld_global_cv_u32(mail.generation) + 1u);
}

}  // namespace onecat::sm70::sandwich

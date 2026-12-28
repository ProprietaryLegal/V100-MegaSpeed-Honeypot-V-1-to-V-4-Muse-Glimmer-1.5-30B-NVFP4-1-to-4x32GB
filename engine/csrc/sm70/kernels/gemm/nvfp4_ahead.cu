// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// TP4 DirectPush receive with the next QPN2 split projection. The 72
// projection blocks can start their weight reads before any row is ready.
#include "kernels/common/sm70_common.cuh"
#include "nvfp4_qpn2_sota.cuh"
#include "push_sandwich_receive.cuh"
#include "runtime/mg_switch.hpp"

namespace onecat::sm70 {
namespace {

using nvfp4_detail::pack_h2_u32;
using sandwich::Mailbox;
const detail::MgSwitch aheadq("ONECAT_MG_AHEADQ");
constexpr int Width = 6656;
constexpr int Threads = Width / 8;
constexpr int Groups = Width / 16;
constexpr int Slices = 16;
constexpr int PerSlice = Groups / Slices;
constexpr int Ahead = 12;
constexpr int Tiles = 2304 / 32;
static_assert(PerSlice == 26 && Tiles + 8 == 80);

__device__ __forceinline__ void product8(uint4 a, unsigned q, half2 s,
                                         MmaAcc8& even, MmaAcc8& odd) {
  half2 b0, b1, b2, b3;
  nvfp4_detail::dequant_e2m1x8_qpn2_prmt(q, s, b0, b1, b2, b3);
  even.mma(a.x, a.y, pack_h2_u32(b0), pack_h2_u32(b1));
  odd.mma(a.z, a.w, pack_h2_u32(b2), pack_h2_u32(b3));
}

__global__ __launch_bounds__(Threads, 1) void nvfp4_ahead_kernel(
    const comm::P2PDevTable* tbl, Mailbox mail, int self,
    OnecatCommSandwichNormDesc norm, OnecatNvfp4Qpn2Split4Desc proj) {
  const int tile = int(blockIdx.x) - norm.num_tokens;
  if (tile < 0) {
    sandwich::receive_row<Width>(tbl, mail, self, norm);
    return;
  }
  // A full warp owns 32 columns instead of two half-warps owning 16.
  // Each column still gets the same sixteen slices of 26 groups, in order.
  constexpr int Workers = Slices * 32;
  const int t = threadIdx.x, warp = (t >> 5) & 15, lane = t & 31;
  const int group = warp * PerSlice;
  const int base = (tile * Groups + group) * 32 + lane;
  const auto* codes = static_cast<const uint2*>(proj.w_codes) + base;
  const auto* scales = static_cast<const uint8_t*>(proj.w_scales) + base;
  uint2 q[Ahead];
  unsigned s[Ahead];
  if (t < Workers) {
    // Force the evict-first requests ahead of the acquire. Reading all 26
    // groups here delays the much smaller mailbox reads on the same card.
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                   : "=r"(q[i].x), "=r"(q[i].y) : "l"(codes + i * 32));
      asm volatile("ld.global.cs.u8 %0, [%1];"
                   : "=r"(s[i]) : "l"(scales + i * 32));
    }
  }
  sandwich::await_rows(tbl, mail, norm.num_tokens);
  __shared__ float partials[Slices][8 * 32];
  if (t < Workers) {
    const int row = (lane & 3) + ((lane & 16) >> 2);
    const auto* a = static_cast<const uint4*>(norm.hidden_inout) +
                    (row < norm.num_tokens ? row : 0) * Threads + 2 * group;
    MmaAcc8 even, odd;
    even.zero();
    odd.zero();
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      const half2 scale = fp8_e4m3_to_half2_pow7_dup(s[i]);
      product8(__ldca(a + i * 2), q[i].x, scale, even, odd);
      product8(__ldca(a + i * 2 + 1), q[i].y, scale, even, odd);
    }
#pragma unroll 2
    for (int i = Ahead; i < PerSlice; ++i) {
      const uint2 word = __ldcs(codes + i * 32);
      const half2 scale = fp8_e4m3_to_half2_pow7_dup(__ldcs(scales + i * 32));
      product8(__ldca(a + i * 2), word.x, scale, even, odd);
      product8(__ldca(a + i * 2 + 1), word.y, scale, even, odd);
    }
    even.add(odd);
    even.store_smem_tile<32>(partials[warp], 0, lane);
  }
  __syncthreads();
  if (t < norm.num_tokens * 32) {
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Slices; ++i) sum += partials[i][t];
    auto* dst = static_cast<half*>(tile < 32 ? proj.out0 : tile < 64 ? proj.out1
                                             : tile < 68 ? proj.out2 : proj.out3);
    const int width = tile < 64 ? 1024 : 128;
    dst[warp * width + (tile * 32 % width) + lane] =
        __float2half_rn(sum * (proj.global_scale * 128.f));
  }
  if (t == Workers - 1) sandwich::finish_consumer(mail);
}

bool eligible(OnecatComm comm, const OnecatCommSandwichNormDesc& n,
              const OnecatNvfp4Qpn2Split4Desc& p) {
  return aheadq.on() && comm->backend == comm::CommBackend::LOCAL_P2P &&
         comm->p2p_group && comm->has_nvlink_p2p && comm->world_size == 4 &&
         n.num_tokens >= 1 && n.num_tokens <= 8 && n.hidden_size == Width &&
         n.recv_only && !n.k16_output && n.post_gemma_style && n.next_gemma_style &&
         p.a_fp16 == n.hidden_inout && !p.a_k16 && p.k == Width && p.m == n.num_tokens &&
         p.w0 == 1024 && p.w1 == 1024 && p.w2 == 128 && p.w3 == 128;
}
}  // namespace
}  // namespace onecat::sm70

extern "C" OnecatStatus onecat_nvfp4_push_sandwich_prepare(
    OnecatStream stream, bool* available) {
  using namespace onecat;
  if (!stream || !available) return ONECAT_ERR_INVALID_ARG;
  *available = false;
  if (!sm70::aheadq.configured()) return ONECAT_OK;
  const int device = detail::unwrap_stream_device(stream);
  detail::ScopedDevice guard(device);
  ONECAT_CUDA_CHECK(guard.err);
  int supported = 0;
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
  if (!supported) return ONECAT_OK;
  // Preload on each rank, including when the paired clock starts on arm zero.
  int resident = 0;
  ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident, sm70::nvfp4_ahead_kernel, sm70::Threads, 0));
  *available = resident >= 1;
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_nvfp4_push_sandwich_split4(
    OnecatComm comm, const OnecatCommSandwichNormDesc* n,
    const OnecatNvfp4Qpn2Split4Desc* p, OnecatStream stream) {
  if (!comm || !n || !p || !stream) return ONECAT_ERR_INVALID_ARG;
  if (n->num_tokens == 0) return ONECAT_OK;
  if (!onecat::sm70::eligible(comm, *n, *p)) return ONECAT_ERR_UNSUPPORTED;
  for (const void* addr : {p->a_fp16, static_cast<const void*>(n->residual_inout),
                           n->post_norm_weight, n->next_norm_weight, p->w_codes,
                           p->w_scales, static_cast<const void*>(p->out0),
                           static_cast<const void*>(p->out1), static_cast<const void*>(p->out2),
                           static_cast<const void*>(p->out3)}) {
    if (!addr || (reinterpret_cast<uintptr_t>(addr) & 15)) return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(comm->device_id);
  ONECAT_CUDA_CHECK(guard.err);
  int sms = 0;
  auto status = onecat::comm::query_onecat_stream_sm_count(comm->device_id, stream, &sms);
  if (status != ONECAT_OK) return status;
  const int blocks = onecat::sm70::Tiles + n->num_tokens;
  if (blocks > sms) return ONECAT_ERR_UNSUPPORTED;

  auto& group = *comm->p2p_group;
  int rank = comm->rank;
  auto* tbl = group.dev_tables[rank];
  onecat::sm70::Mailbox mail{group.push_gen[rank], group.push_done_counter[rank],
      static_cast<uint4*>(group.push_buf[0][rank]), static_cast<uint4*>(group.push_buf[1][rank])};
  auto norm = *n;
  auto proj = *p;
  void* args[] = {&tbl, &mail, &rank, &norm, &proj};
  ONECAT_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(onecat::sm70::nvfp4_ahead_kernel), blocks,
      onecat::sm70::Threads, args, 0, onecat::detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// One pass over the row, then two 32-column gate tiles per block and pass.
#include "kernels/common/sm70_common.cuh"
#include "nvfp4_qpn2_sota.cuh"
#include "push_sandwich_receive.cuh"
#include "runtime/mg_switch.hpp"

namespace onecat::sm70 {
namespace {
using sandwich::Mailbox;
using nvfp4_detail::pack_h2_u32;
constexpr int Width = 6656, Threads = 1024;
constexpr int Blocks = 80, ReceiveOnly = 2, Vecs = Width / 8;
constexpr int Groups = Width / 16, Slice = Groups / 8;
constexpr int Ahead = 6;
static_assert((Blocks - ReceiveOnly) * 2 * 32 == 4992);
static_assert(Slice == 52 && Vecs == 832);
const detail::MgSwitch aheadg("ONECAT_MG_AHEADG");

__device__ __forceinline__ void product(uint4 a, unsigned q, half2 scale,
                                        MmaAcc8& even, MmaAcc8& odd) {
  half2 b0, b1, b2, b3;
  nvfp4_detail::dequant_e2m1x8_qpn2_prmt(q, scale, b0, b1, b2, b3);
  even.mma(a.x, a.y, pack_h2_u32(b0), pack_h2_u32(b1));
  odd.mma(a.z, a.w, pack_h2_u32(b2), pack_h2_u32(b3));
}

template<int Ranks>
__global__ __launch_bounds__(Threads, 1) void gated_receive_kernel(
    const comm::P2PDevTable* tbl, Mailbox mail, int self, OnecatCommSandwichNormDesc n,
    const uint2* weights, const uint8_t* factors, half* output, float scale) {
  // Receive finishes with a block barrier before the storage is reused.
  __shared__ float parts[2][2][8][256];
  if (blockIdx.x < n.num_tokens)
    sandwich::receive_padded<Width, Ranks>(tbl, mail, self, n, parts[0][0][0]);
  // Blocks 2 through 79 also project. Each half of a block owns 32
  // columns of both gate and up. Eight warps keep each original K sum.
  if (blockIdx.x < ReceiveOnly) return;
  constexpr int Passes = 4 / Ranks;
  constexpr int Columns = 4992 * Passes;
  // On TP2 the same resident blocks take a second pair of tiles. All
  // consumers must have read their first partials before those are reused.
#pragma unroll 1
  for (int pass = 0; pass < Passes; ++pass) {
    const int unit = threadIdx.x / 512;
    const int tile = (blockIdx.x - ReceiveOnly + pass * (Blocks - ReceiveOnly)) * 2 + unit;
    const int t = threadIdx.x & 511, lane = t & 31, warp = (t >> 5) & 7;
    const int part = t >> 8;
    const int block = tile + part * (Columns / 32);
    const int base = (block * Groups + warp * Slice) * 32 + lane;
    const auto* codes = weights + base;
    const auto* scales = factors + base;
    uint2 q[Ahead];
    unsigned s[Ahead];
#pragma unroll
    for (int j = 0; j < Ahead; ++j) {
      asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                   : "=r"(q[j].x), "=r"(q[j].y) : "l"(codes + j * 32));
      asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(s[j]) : "l"(scales + j * 32));
    }
    if (!pass) sandwich::await_rows(tbl, mail, n.num_tokens);
    const int row = (lane & 3) + ((lane & 16) >> 2);
    const auto* a = static_cast<const uint4*>(n.hidden_inout) +
                    (row < n.num_tokens ? row : 0) * Vecs + warp * 2 * Slice;
    MmaAcc8 even, odd;
    even.zero();
    odd.zero();
    auto group = [&](int i, uint2 word, unsigned factor) {
      const auto sc = fp8_e4m3_to_half2_pow7_dup(factor);
      // Newly published activations, so no read-only cache here.
      product(a[2 * i], word.x, sc, even, odd);
      product(a[2 * i + 1], word.y, sc, even, odd);
    };
#pragma unroll
    for (int j = 0; j < Ahead; ++j) group(j, q[j], s[j]);
#pragma unroll 2
    for (int j = Ahead; j < Slice; ++j)
      group(j, __ldcs(codes + j * 32), __ldcs(scales + j * 32));
    auto& sums = parts[unit];
    even.add(odd);
    even.store_smem_tile<32>(sums[part][warp], 0, lane);
    __syncthreads();
    if (t < n.num_tokens * 32) {
      float gate = 0, up = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        gate += sums[0][i][t];
        up += sums[1][i][t];
      }
      float gs = scale * 128.f;
      output[(t >> 5) * Columns + tile * 32 + (t & 31)] =
          __float2half_rn(silu_f32(gate * gs) * (up * gs));
    }
    if (pass + 1 < Passes) __syncthreads();
  }
  // A block that receives and projects makes two arrivals. Only the
  // last of the 78 consumers resets done and advances the mailbox slot.
  unsigned last = gridDim.x - ReceiveOnly + n.num_tokens - 1;
  if (threadIdx.x == Threads - 1 && atomicInc(mail.done, last) == last)
    comm::st_cg_u32(mail.generation, comm::ld_global_cv_u32(mail.generation) + 1u);
}

bool eligible(OnecatComm comm, const OnecatCommSandwichNormDesc& n,
              const OnecatGemmNvfp4Desc& p) {
  return aheadg.on() && comm->backend == comm::CommBackend::LOCAL_P2P &&
         comm->p2p_group && comm->has_nvlink_p2p &&
         ((comm->world_size == 4 && p.n == 9984) || (comm->world_size == 2 && p.n == 19968)) &&
         n.num_tokens >= 1 && n.num_tokens <= 8 && n.hidden_size == Width &&
         n.recv_only && !n.k16_output && n.post_gemma_style && n.next_gemma_style &&
         p.input == n.hidden_inout && p.k == Width &&
         p.m == n.num_tokens && p.fuse_silu_mul && !p.bias && !p.global_scale &&
         p.layout == ONECAT_LAYOUT_NVFP4_QPN2;
}
}  // namespace
}  // namespace onecat::sm70

extern "C" OnecatStatus onecat_nvfp4_push_sandwich_gated_prepare(
    OnecatStream stream, bool* available) {
  using namespace onecat;
  if (!stream || !available) return ONECAT_ERR_INVALID_ARG;
  *available = false;
  if (!sm70::aheadg.configured()) return ONECAT_OK;
  const int device = detail::unwrap_stream_device(stream);
  detail::ScopedDevice guard(device);
  ONECAT_CUDA_CHECK(guard.err);
  int supported = 0;
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
  if (!supported) return ONECAT_ERR_UNSUPPORTED;
  int resident = 0;
  ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident, sm70::gated_receive_kernel<4>, sm70::Threads, 0));
  int pair{};
  ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &pair, sm70::gated_receive_kernel<2>, sm70::Threads, 0));
  int sms = 0;
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  if (resident < 1 || pair < 1 || sms < sm70::Blocks) return ONECAT_ERR_UNSUPPORTED;
  *available = true;
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_nvfp4_push_sandwich_gated(
    OnecatComm comm, const OnecatCommSandwichNormDesc* n,
    const OnecatGemmNvfp4Desc* p, OnecatStream stream) {
  using namespace onecat;
  if (!comm || !n || !p || !stream) return ONECAT_ERR_INVALID_ARG;
  if (!n->num_tokens) return ONECAT_OK;
  if (!sm70::eligible(comm, *n, *p)) return ONECAT_ERR_UNSUPPORTED;
  for (const void* ptr : {p->input, static_cast<const void*>(n->residual_inout),
                          n->post_norm_weight, n->next_norm_weight, p->weight_codes,
                          p->weight_scales, static_cast<const void*>(p->output)}) {
    if (!ptr || (reinterpret_cast<uintptr_t>(ptr) & 15)) return ONECAT_ERR_INVALID_ARG;
  }
  detail::ScopedDevice guard(comm->device_id);
  ONECAT_CUDA_CHECK(guard.err);
  int sms = 0;
  auto status = comm::query_onecat_stream_sm_count(comm->device_id, stream, &sms);
  if (status != ONECAT_OK) return status;
  constexpr int blocks = sm70::Blocks;
  if (blocks > sms) return ONECAT_ERR_UNSUPPORTED;
  auto& group = *comm->p2p_group;
  int rank = comm->rank;
  auto* tbl = group.dev_tables[rank];
  sm70::Mailbox mail{group.push_gen[rank], group.push_done_counter[rank],
      static_cast<uint4*>(group.push_buf[0][rank]), static_cast<uint4*>(group.push_buf[1][rank])};
  auto norm = *n;
  auto codes = static_cast<const uint2*>(p->weight_codes);
  auto scales = static_cast<const uint8_t*>(p->weight_scales);
  auto out = static_cast<half*>(p->output);
  float scale = p->global_scale_host;
  void* args[] = {&tbl, &mail, &rank, &norm, &codes, &scales, &out, &scale};
  auto kernel = comm->world_size == 2 ? sm70::gated_receive_kernel<2> : sm70::gated_receive_kernel<4>;
  ONECAT_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(kernel), blocks, sm70::Threads,
      args, 0, detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Four-output QPN2 projection for two eight-row tiles, with the same
// sixteen slices and even/odd accumulators as the one-row projection.
#pragma once

#include "nvfp4_qpn2_sota.cuh"
#include "runtime/mg_switch.hpp"
#include <cstdio>

namespace onecat::sm70::nvfp4_detail {
namespace {
const auto several = [] {
  detail::MgSwitch sw("ONECAT_MG_SEVERAL");
  if (sw.configured())
    std::fprintf(stderr, "ONECAT_MG_SEVERAL enabled for 9-16 row QPN2 split projections\n");
  return sw;
}();

bool use_split_rows(const OnecatNvfp4Qpn2Split4Desc& d) {
  return several.on() && d.m >= 9 && d.m <= 16 && d.k == 6656 &&
         d.w0 == 1024 && d.w1 == 1024 && d.w2 == 128 && d.w3 == 128;
}

// Decode once for both row tiles. Each branch of each accumulator visits
// K in exactly the order in qpn2_hmma_kloop_m8.
__device__ __forceinline__ void split_product(
    uint4 a, uint4 b, unsigned code, half2 scale, MmaAcc8& ae, MmaAcc8& ao,
    MmaAcc8& be, MmaAcc8& bo) {
  half2 w0, w1, w2, w3;
  dequant_e2m1x8_qpn2_prmt(code, scale, w0, w1, w2, w3);
  ae.mma(a.x, a.y, pack_h2_u32(w0), pack_h2_u32(w1));
  be.mma(b.x, b.y, pack_h2_u32(w0), pack_h2_u32(w1));
  ao.mma(a.z, a.w, pack_h2_u32(w2), pack_h2_u32(w3));
  bo.mma(b.z, b.w, pack_h2_u32(w2), pack_h2_u32(w3));
}

__global__ __launch_bounds__(512, 1) void nvfp4_split_rows_kernel(
    const uint4* __restrict__ packed, OnecatNvfp4Qpn2Split4Desc d) {
  constexpr int Groups = 6656 / 16, Slices = 16, Count = Groups / Slices;
  constexpr int Tile = 32, Rows = 8;
  static_assert(Count == 26);
  __shared__ float partial[2][Slices][Rows * Tile];
  const int t = threadIdx.x, tile = blockIdx.x, lane = t % 32, warp = t / 32;
  const int group = warp * Count;
  const int at = (tile * Groups + group) * Tile + lane;
  const auto* codes = static_cast<const uint2*>(d.w_codes) + at;
  const auto* scales = static_cast<const uint8_t*>(d.w_scales) + at;
  const int r0 = (lane & 3) + (lane & 16) / 4;
  const int r1 = r0 + Rows < d.m ? r0 + Rows : 0;
  const auto* a = packed + (group * d.m + r0) * 2;
  const auto* b = packed + (group * d.m + r1) * 2;
  MmaAcc8 ae, ao, be, bo;
  ae.zero();
  ao.zero();
  be.zero();
  bo.zero();
#pragma unroll 2
  for (int i = 0; i < Count; ++i) {
    const uint2 q = __ldcs(codes + i * Tile);
    const half2 s = fp8_e4m3_to_half2_pow7_dup(__ldcs(scales + i * Tile));
    const int offset = i * d.m * 2;
    split_product(__ldg(a + offset), __ldg(b + offset), q.x, s, ae, ao, be, bo);
    split_product(__ldg(a + offset + 1), __ldg(b + offset + 1), q.y, s, ae, ao, be, bo);
  }
  ae.add(ao);
  be.add(bo);
  ae.store_smem_tile<Tile>(partial[0][warp], 0, lane);
  be.store_smem_tile<Tile>(partial[1][warp], 0, lane);
  __syncthreads();
  if (warp < d.m) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < Slices; ++i)
      sum += partial[warp / Rows][i][t % (Rows * Tile)];
    auto* dst = static_cast<half*>(tile < 32 ? d.out0 : tile < 64 ? d.out1
                                           : tile < 68 ? d.out2 : d.out3);
    const int width = tile < 64 ? 1024 : 128;
    dst[warp * width + tile * Tile % width + lane] =
        __float2half_rn(sum * (d.global_scale * 128.f));
  }
}

OnecatStatus launch_split_rows(const OnecatNvfp4Qpn2Split4Desc& d,
                               const half* packed, cudaStream_t stream) {
  nvfp4_split_rows_kernel<<<72, 512, 0, stream>>>(
      reinterpret_cast<const uint4*>(packed), d);
  return check_kernel_launch("nvfp4_split_rows_kernel");
}
}  // namespace
}  // namespace onecat::sm70::nvfp4_detail

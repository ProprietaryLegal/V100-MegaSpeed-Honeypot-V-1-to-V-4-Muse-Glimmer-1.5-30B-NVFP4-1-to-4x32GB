// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Single-sequence causal FP16 prefill, eight Q heads and one KV head.
// Keep the 128 x 96 Volta tile. Stripe *absolute* key tiles across the
// same eight partials for every query, even at a ragged causal edge.
// Thus neither query position in the pass nor wave packing changes a sum.
#pragma once
#include "paged_attn_common.cuh"
#include <cfloat>
#include <type_traits>

namespace {
constexpr int kStripes = 8;
constexpr int kPromptKeys = 96;
constexpr int kPromptSmem = 128 * (136 + 40) * 2 + 2 * kPromptKeys * 128 * 2;
static_assert(kPromptSmem <= 96 * 1024);

// The two halves of a vector feed two different 8-column products.
// Reverse the permutation for the common split-KV join.
__device__ __forceinline__ void store_columns(const MmaTile8x32& a, const MmaTile8x32& b,
                                             float* dst, int col) {
  const MmaTile8x32 lo{a.v0, a.v1, a.v2, a.v3, b.v0, b.v1, b.v2, b.v3};
  const MmaTile8x32 hi{a.v4, a.v5, a.v6, a.v7, b.v4, b.v5, b.v6, b.v7};
  lo.store_fp32_global(dst, dst + 256, true, true, col, 1.f, 1.f);
  hi.store_fp32_global(dst, dst + 256, true, true, col + 8, 1.f, 1.f);
}

__global__ __launch_bounds__(256, 1) void fa2_prefill_d128_kernel_global(
    const uint4* __restrict__ q, const uint4* __restrict__ keys, const uint4* __restrict__ values,
    const int* __restrict__ table, const int* __restrict__ lengths, const int* __restrict__ starts,
    float* __restrict__ output, float* __restrict__ peaks, float* __restrict__ sums,
    int tokens, int capacity, float scale) {
  constexpr int stride = kPromptKeys * kStripes;
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int base = (gridDim.x - 1 - blockIdx.x) * 16;
  const int first = blockIdx.y * kPromptKeys;
  const int length = __ldg(lengths);
  const int prefix = max(0, length - (__ldg(starts + 1) - __ldg(starts)));
  const int end = min(length, prefix + min(tokens, base + 16));
  const int part = (blockIdx.y * tokens + base) * 8;
  if (first >= end) {
    if (t < 128 && base * 8 + t < tokens * 8) {
      peaks[part + t] = -FLT_MAX;
      sums[part + t] = 0;
    }
    return;
  }

  extern __shared__ __align__(16) uint4 tile[];
  uint4* sk = tile + 128 * 17;
  uint4* sv = sk + kPromptKeys * 16;
  auto* prob = reinterpret_cast<half*>(sv + kPromptKeys * 16);
  const int row = t / 16;
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    const int r = row + 16 * i;
    tile[r * 17 + t % 16] = base * 8 + r < tokens * 8
        ? __ldg(q + base * 128 + i * 256 + t) : uint4{};
  }

  // Each thread covers one 16-byte vector per page. Resolve the next
  // page table during PV and issue the actual loads before the next QK.
  int pages[6];
  uint4 k[6], v[6];
  unsigned active = 0;
  auto lookup = [&](int pos) {
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      int page = pos / 16 + j;
      pages[j] = pos + 16 * j < end && page < capacity ? __ldg(table + page) : -1;
    }
  };
  auto fetch = [&](int pos) {
    active = 0;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      int page = pages[j];
      active |= unsigned(page >= 0) << j;
      bool read = page >= 0 && pos + 16 * j + row < end;
      size_t index = size_t(page) * 256 + t;
      k[j] = read ? __ldg(keys + index) : uint4{};
      v[j] = read ? __ldg(values + index) : uint4{};
    }
  };
  lookup(first);
  fetch(first);
  lookup(first + stride);

  const int quad = (lane & 3) + (lane >> 4) * 4;
  const int group = (lane >> 2) & 3;
  const int qr = warp * 8 + quad, kr = group * 8 + quad;
  const int km = (kr & 3) ^ ((kr & 8) >> 1);
  const int re = warp * 8 + (lane >> 4) * 4 + (lane & 1);
  const int c = group * 8 + (lane & 2);
  const int limit = min(length, prefix + base + warp + 1);
  FlashOAccum<128> acc[2];
  acc[0].zero();
  acc[1].zero();
  float peak[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
  float sum[4] = {};
  for (int pos = first; pos < end; pos += stride) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      sk[(t + j * 256) ^ (row & 3) ^ ((row & 8) >> 1)] = k[j];
      sv[(t + j * 256) ^ (row & 1) ^ (row & 4)] = v[j];
    }
    __syncthreads();
    const unsigned valid = active;
    fetch(pos + stride);

    MmaTile8x32 score[2][3]{};
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      uint4 a = tile[qr * 17 + p], b = tile[(qr + 64) * 17 + p];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        uint4 x = sk[(kr + 32 * j) * 16 + (p ^ km)];
        score[0][j].mma_rc(a.x, a.y, x.x, x.y);
        score[1][j].mma_rc(b.x, b.y, x.x, x.y);
        score[0][j].mma_rc(a.z, a.w, x.z, x.w);
        score[1][j].mma_rc(b.z, b.w, x.z, x.w);
      }
    }
    lookup(pos + 2 * stride);

    auto step = [&](auto visible) {
      constexpr bool full = decltype(visible)::value;
      auto live = [&](int r, int col) {
        return ((valid >> (col / 16)) & 1u) && pos + col < limit + (r / 2) * 8;
      };
      auto scores = [&](int r, int j) {
        const auto& x = score[r / 2][j];
        return r & 1 ? make_float4(x.v2, x.v3, x.v6, x.v7) : make_float4(x.v0, x.v1, x.v4, x.v5);
      };
      float maxima[4];
      bool raised = false;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float high = -FLT_MAX;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const auto x = scores(r, j);
          if constexpr (full) {
            high = fmaxf(high, fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)));
          } else {
            const float a[] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int z = 0; z < 4; ++z)
              if (live(r, j * 32 + c + z + (z & 2))) high = fmaxf(high, a[z]);
          }
        }
        maxima[r] = high;
        raised |= high * scale > peak[r];
      }
      // Most interior tiles leave all four row maxima unchanged. A warp
      // vote can save twelve shuffles and four exponentials in that case.
      if (!full || __any_sync(0xffffffffu, raised)) {
        float alpha[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float high = row_reduce_max_8(maxima[r]);
          float now = high == -FLT_MAX ? peak[r] : fmaxf(peak[r], high * scale);
          alpha[r] = fast_exp2(peak[r] - now);
          peak[r] = now;
          sum[r] *= alpha[r];
        }
        acc[0].scale_rows(alpha[0], alpha[1]);
        acc[1].scale_rows(alpha[2], alpha[3]);
      }
#pragma unroll
      for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const auto x = scores(r, j);
          const float a[] = {x.x, x.y, x.z, x.w};
          float p[4];
#pragma unroll
          for (int z = 0; z < 4; ++z) {
            bool on = full || live(r, j * 32 + c + z + (z & 2));
            p[z] = on ? fast_exp2(fmaf(a[z], scale, -peak[r])) : 0.f;
          }
          sum[r] += (p[0] + p[1]) + (p[2] + p[3]);
          // Store 0,1,4,5 together and 2,3,6,7 together. The V read below
          // exchanges the same two row bits, so each key meets its value.
          const int pr = re + (r / 2) * 64 + (r & 1) * 2;
          const half2 lo = __floats2half2_rn(p[0], p[1]), hi = __floats2half2_rn(p[2], p[3]);
          *reinterpret_cast<uint2*>(prob + pr * 40 + c + (lane & 2)) =
              make_uint2(*reinterpret_cast<const unsigned*>(&lo),
                         *reinterpret_cast<const unsigned*>(&hi));
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
          uint2 a = *reinterpret_cast<const uint2*>(prob + qr * 40 + i);
          uint2 b = *reinterpret_cast<const uint2*>(prob + (qr + 64) * 40 + i);
          int vr = j * 32 + (i & ~4) + ((i & 4) >> 1) + (lane & 1) + ((lane & 2) << 1);
          int vc = (group * 2 + lane / 16) ^ (lane & 1) ^ ((lane & 2) << 1);
          uint4 lo = sv[vr * 16 + vc], hi = sv[vr * 16 + vc + 8];
          acc[0].t0.mma_rr(a.x, a.y, lo.x, lo.y);
          acc[1].t0.mma_rr(b.x, b.y, lo.x, lo.y);
          acc[0].t1.mma_rr(a.x, a.y, lo.z, lo.w);
          acc[1].t1.mma_rr(b.x, b.y, lo.z, lo.w);
          acc[0].t2.mma_rr(a.x, a.y, hi.x, hi.y);
          acc[1].t2.mma_rr(b.x, b.y, hi.x, hi.y);
          acc[0].t3.mma_rr(a.x, a.y, hi.z, hi.w);
          acc[1].t3.mma_rr(b.x, b.y, hi.z, hi.w);
        }
        __syncwarp();
      }
    };
    if (valid == 63u && pos + kPromptKeys <= limit) step(std::true_type{});
    else step(std::false_type{});
  }

#pragma unroll
  for (int g = 0; g < 2; ++g) {
    // A whole warp owns one token here. All lanes take the same branch.
    if (base + warp + 8 * g < tokens) {
      const int at = part + re + 64 * g;
      const int col = group * 16 + (lane & 2);
      store_columns(acc[g].t0, acc[g].t1, output + at * 128, col);
      store_columns(acc[g].t2, acc[g].t3, output + at * 128, col + 64);
      const float le = row_reduce_sum_8(sum[2 * g]), lo = row_reduce_sum_8(sum[2 * g + 1]);
      if (c == 0) {
        peaks[at] = peak[2 * g];
        peaks[at + 2] = peak[2 * g + 1];
        sums[at] = le;
        sums[at + 2] = lo;
      }
    }
  }
}
}  // namespace

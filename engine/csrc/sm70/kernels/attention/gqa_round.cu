// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Single-sequence GQA decode/verify. One warp owns eight heads of one
// query token. Tile ownership depends only on absolute key position, so a
// different set of neighbours never changes a live row's reduction tree.
#include "paged_attn_common.cuh"
#include "comm/nvlink_comm_common.cuh"
#include "runtime/mg_switch.hpp"
#include <cooperative_groups.h>
#include <math_constants.h>
#include <cstdio>
#include <type_traits>

namespace onecat::sm70 {
namespace {
const detail::MgSwitch round_switch("ONECAT_MG_ATTN1");
const detail::MgSwitch compact_switch("ONECAT_MG_COMPACT");
const detail::MgSwitch longkv_switch("ONECAT_MG_LONGKV");
constexpr int Threads = 256;
constexpr int GlobalParts = 160;
// A 2048-key window plus 7 more queries can touch 66 aligned key tiles.
constexpr int WindowParts = (2048 + 7 + 31 + 31) / 32;
constexpr int Head = 128;

struct Round {
  uint2* q;
  const uint2 *k, *v;
  const half* gate;
  const float* angles;
  const int *positions, *slots, *pages, *length;
  // Null: the rows are a chain. Else for each row the rows it descends from,
  // itself among them, in bits 0 to 7, and its depth above them.
  const int* family;
  uint2 *keys, *values;
  float* parts;
  half* out;
  int rows;
  float eps, scale;
};

// Same four terms per lane, warp tree, NeoX rotation and single conversion
// as the fast QK writer. This entry point is for unit norm weights.
template<bool Rotate>
__device__ __forceinline__ uint2 normalize(uint2 bits, const float* angles, float eps) {
  const int lane = threadIdx.x & 31;
  float2 u = __half22float2(*reinterpret_cast<half2*>(&bits.x));
  float2 v = __half22float2(*reinterpret_cast<half2*>(&bits.y));
  float x[] = {u.x, u.y, v.x, v.y};
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) ss = fmaf(x[j], x[j], ss);
  const float inv = rsqrtf(warp_reduce_sum(ss) * (1.f / Head) + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] *= inv;
  if constexpr (Rotate) {
    const int d = (lane & 15) * 4;
    const float4 a = __ldg(reinterpret_cast<const float4*>(angles + d));
    const float4 b = __ldg(reinterpret_cast<const float4*>(angles + d + 64));
    float cs[] = {a.x, a.y, a.z, a.w}, sn[] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float other = __shfl_xor_sync(0xffffffff, x[j], 16);
      x[j] = fmaf(x[j], cs[j], (lane < 16 ? -other : other) * sn[j]);
    }
  }
  const half2 lo = __floats2half2_rn(x[0], x[1]);
  const half2 hi = __floats2half2_rn(x[2], x[3]);
  return make_uint2(*reinterpret_cast<const unsigned*>(&lo),
                    *reinterpret_cast<const unsigned*>(&hi));
}

__device__ __forceinline__ void put_row(half* dst, int row, int col, uint2 x) {
  reinterpret_cast<uint2*>(dst)[row * 32 + swizzle_c4(row, col)] = x;
}

// Each eight-lane group of the 128-bit load uses four rows from each
// of two adjacent head tiles. The low column bits select distinct banks.
__device__ __forceinline__ int vector_index(int row, int col) {
  return row * 16 + (col ^ (row & 3) ^ ((row & 8) >> 1));
}

__device__ __forceinline__ void paired_qk(MmaTile8x32& s, const half* q, const half* k,
                                         int qr, int kr) {
#pragma unroll 8
  for (int j = 0; j < 16; ++j) {
    uint4 a = reinterpret_cast<const uint4*>(q)[vector_index(qr, j)];
    uint4 b = reinterpret_cast<const uint4*>(k)[vector_index(kr, j)];
    s.mma_rc(a.x, a.y, b.x, b.y);
    s.mma_rc(a.z, a.w, b.z, b.w);
  }
}

struct Fetch {
  uint4 k[2], v[2];
  static __device__ __forceinline__ int resolve(const Round& a, int tile, int first, int limit) {
    const int pos = tile + (threadIdx.x >> 3);
    return pos >= first && pos < limit ? __ldg(a.pages + (pos >> 4)) : -1;
  }
  template<int KvHeads>
  __device__ __forceinline__ void read(const Round& a, int page) {
    const int t = threadIdx.x, pos = t >> 3;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int col = i * 8 + (t & 7);
      int kv = KvHeads == 2 ? int(blockIdx.y) / 2 : 0;
      int vec = ((page * 16 + (pos & 15)) * KvHeads + kv) * 16 + col;
      k[i] = page >= 0 ? __ldcg(reinterpret_cast<const uint4*>(a.keys) + vec) : uint4{};
      v[i] = page >= 0 ? __ldcg(reinterpret_cast<const uint4*>(a.values) + vec) : uint4{};
    }
  }
  template<bool Paired>
  __device__ __forceinline__ void store(half* sk, half* sv) const {
    const int t = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int c = i * 16 + (t & 7) * 2;
      if constexpr (Paired) {
        reinterpret_cast<uint4*>(sk)[vector_index(t >> 3, c / 2)] = k[i];
      } else {
        put_row(sk, t >> 3, c, make_uint2(k[i].x, k[i].y));
        put_row(sk, t >> 3, c + 1, make_uint2(k[i].z, k[i].w));
      }
      put_row(sv, t >> 3, c, make_uint2(v[i].x, v[i].y));
      put_row(sv, t >> 3, c + 1, make_uint2(v[i].z, v[i].w));
    }
  }
};

struct Softmax {
  float peak = -FLT_MAX, sum = 0.f;
  __device__ __forceinline__ float update(float x, float y, float z, float w,
                                           half* p) {
    float m = fmaxf(peak, row_reduce_max_8(fmaxf(fmaxf(x, y), fmaxf(z, w))));
    float alpha = fast_exp2(peak - m);
    peak = m;
    x = fast_exp2(x - m);
    y = fast_exp2(y - m);
    z = fast_exp2(z - m);
    w = fast_exp2(w - m);
    // The numerator multiplies V by half probabilities. Sum exactly those
    // probabilities in FP32 so both sides use the same weights.
    const half2 lo = __floats2half2_rn(x, y);
    const half2 hi = __floats2half2_rn(z, w);
    *reinterpret_cast<half2*>(p) = lo;
    *reinterpret_cast<half2*>(p + 4) = hi;
    const float2 a = __half22float2(lo), b = __half22float2(hi);
    sum = sum * alpha + row_reduce_sum_8((a.x + a.y) + (b.x + b.y));
    return alpha;
  }
};

// FP32 has unit spacing around 0x4b408000. Adding this bias rounds
// [-32767,32767] to [1,65535] in the low halfword. The upper halfword
// stays 0x4b40. The join restores it before subtracting the same bias.
constexpr float Bias = 12615680.f;
template<bool Odd>
__device__ __forceinline__ float absmax(const MmaTile8x32& t) {
  if constexpr (Odd)
    return fmaxf(fmaxf(fabsf(t.v2), fabsf(t.v3)), fmaxf(fabsf(t.v6), fabsf(t.v7)));
  return fmaxf(fmaxf(fabsf(t.v0), fabsf(t.v1)), fmaxf(fabsf(t.v4), fabsf(t.v5)));
}

template<bool Odd>
__device__ __forceinline__ float quantize_scale(const FlashOAccum<128>& o) {
  float a = fmaxf(absmax<Odd>(o.t0), absmax<Odd>(o.t1));
  float b = fmaxf(absmax<Odd>(o.t2), absmax<Odd>(o.t3));
  return row_reduce_max_8(fmaxf(a, b)) * (1.f / 32767.f);
}

template<int Parts, bool Compact, int GroupsOfEight>
__device__ __forceinline__ void combine(const Round& a, const float2* stats, float* shared, int len) {
  // With half-size vectors a whole global head fits in one block. Read
  // the stats just once. Sum 20 parts per thread, then join eight groups.
  constexpr int Width = Parts == GlobalParts && !Compact ? 64 : 128;
  // Four groups have 40 blocks each. Two independent four-warp
  // reductions per block cover all 64 query rows in a group.
  constexpr int Halves = GroupsOfEight == 4 ? 2 : 1;
  constexpr int Team = Threads / Halves;
  constexpr int Groups = Team * 4 / Width;
  const int part_id = Halves == 1 ? 0 : threadIdx.x / Team;
  shared += part_id * 1024;
  const int h = blockIdx.x * Halves / (Head / Width) + part_id;
  const int offset = blockIdx.x % (Head / Width) * Width;
  const int t = Halves == 1 ? threadIdx.x : threadIdx.x % Team;
  const int lane = t & 31, warp = t >> 5;
  // Both halves always enter or leave together (8 heads per row).
  if (h >= a.rows * 8) return;
  float* peaks = shared + 256;
  float* sums = peaks + 8;
  float2 part = t < Parts ? __ldcg(stats + h * Parts + t) : make_float2(-FLT_MAX, 0.f);
  const float* scales = reinterpret_cast<const float*>(stats + a.rows * 8 * Parts);
  float step = Compact && t < Parts ? __ldcg(scales + h * Parts + t) : 1.f;
  const int head = GroupsOfEight == 1 ? h : (h / 8 * GroupsOfEight + blockIdx.y) * 8 + h % 8;
  const int dst = head * Head + offset + t;
  const float gate = t < Width ? __half2float(__ldg(a.gate + dst)) : 0.f;
  const int group = t / (Width / 4);
  using Vector = std::conditional_t<Compact, uint2, float4>;
  const auto* base = reinterpret_cast<const Vector*>(a.parts) + h * Parts * 32
                     + offset / 4 + t % (Width / 4);
  const int count = min(Parts, (len + 31) / 32);
  constexpr int Iter = (Parts + Groups - 1) / Groups;
  Vector values[Iter];
#pragma unroll
  for (int i = 0; i < Iter; ++i) {
    int s = group + i * Groups;
    // Window split numbers wrap. An empty tile has no vector to load.
    bool active = s < count;
    if constexpr (Parts == WindowParts) {
      const int first = max(0, len - a.rows - 2047) / 32;
      const int tile = first + (s + Parts - first % Parts) % Parts;
      active = s < Parts && tile * 32 < len;
    }
    values[i] = active ? __ldcg(base + s * 32) : Vector{};
  }
  float high = warp_reduce_max(part.x);
  if (!lane) peaks[warp] = high;
  __syncthreads();
  float peak = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < Team / 32; ++i) peak = fmaxf(peak, peaks[i]);
  const float weight = part.y > 0.f ? fast_exp2(part.x - peak) : 0.f;
  shared[t] = weight * step;
  float subtotal = warp_reduce_sum(weight * part.y);
  if (!lane) sums[warp] = subtotal;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < Team / 32; ++i) total += sums[i];
  float4 acc{};
#pragma unroll
  for (int i = 0; i < Iter; ++i) {
    float4 x;
    if constexpr (Compact) {
      const auto bits = values[i];
      x = make_float4(__uint_as_float(__byte_perm(bits.x, 0x4b400000u, 0x7610)) - Bias,
                      __uint_as_float(__byte_perm(bits.x, 0x4b400000u, 0x7632)) - Bias,
                      __uint_as_float(__byte_perm(bits.y, 0x4b400000u, 0x7610)) - Bias,
                      __uint_as_float(__byte_perm(bits.y, 0x4b400000u, 0x7632)) - Bias);
    } else {
      x = values[i];
    }
    const float w = shared[group + i * Groups];
    acc.x += x.x * w;
    acc.y += x.y * w;
    acc.z += x.z * w;
    acc.w += x.w * w;
  }
  float* red = shared + 288;
  reinterpret_cast<float4*>(red)[t] = acc;
  __syncthreads();
  if (t < Width) {
    float value = 0.f;
#pragma unroll
    for (int w = 0; w < Groups; ++w) value += red[w * Width + t];
    a.out[dst] = __float2half_rn(value * __frcp_rn(total) / (1.f + __expf(-gate)));
  }
}

template<bool Window, bool Compact = false, int GroupsOfEight = 1>
__global__ __launch_bounds__(Threads, 2) void gqa_round_kernel(Round a) {
  constexpr bool Long = !Window && Compact;
  // A full row has four groups, two per interleaved KV head.
  // Split the resident grid, with just one publisher for each head.
  constexpr int KvHeads = GroupsOfEight == 4 ? 2 : 1;
  constexpr int Parts = Window && KvHeads == 1 ? WindowParts : GlobalParts / GroupsOfEight;
  static_assert(Parts * GroupsOfEight <= GlobalParts && Parts >= 40);
  const int group = GroupsOfEight == 1 ? 0 : int(blockIdx.y);
  a.parts += group * a.rows * 8 * Parts * (Compact ? Head / 2 + 3 : Head + 2);
  __shared__ __align__(16) float scratch[64 * 128 + 64 * 20];
  auto* sq = reinterpret_cast<half*>(scratch);
  auto* sk = sq + 64 * Head;
  auto* sv = sk + 32 * Head;
  auto* sp = sv + 32 * Head;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int len = __ldg(a.length), prefix = len - a.rows;
  const int low = Window ? max(0, prefix - 2047) : 0;
  const int begin = low / 32;
  const int start = Window ? begin + (block + Parts - begin % Parts) % Parts : block;
  const bool live = warp < a.rows;
  const unsigned link = a.family && live ? unsigned(__ldg(a.family + warp))
                                         : (2u << warp) - 1u | unsigned(warp) << 8;
  const unsigned family = link & 255u;
  const int pos = prefix + int(link >> 8);
  const int row = warp * 8 + (lane >> 4) * 4 + (lane & 1);
  const int quad = (lane >> 2) & 3, col = quad * 8 + (lane & 2);
  const int sub = (lane & 3) + (lane >> 4) * 4;
  // [head][part][128] numerators, then FP32 pairs of log2 peak and
  // denominator. Compact uses 16-bit numerators and appends one FP32
  // step per pair. Empty parts have a zero denominator and step.
  auto* stats = reinterpret_cast<float2*>(a.parts + a.rows * 8 * Parts * (Compact ? Head / 2 : Head));
  Softmax even, odd;
  float es = 0.f, os = 0.f;
  FlashOAccum<128> o;
  o.zero();
  // While the history is in flight, produce the 64 normalized queries
  // and the new cache entries once. The tail waits to read its own slots.
  Fetch data;
  const int first_tile = start * 32;
  const int first_page = Fetch::resolve(a, first_tile, low, len);
  int page = Fetch::resolve(a, first_tile + Parts * 32, low, len);
  // Only the retained prefix can be read before the first grid barrier.
  // The ring may recycle older slots during this very launch.
  if (first_tile + 32 <= prefix) data.read<KvHeads>(a, first_page);
  if (block < a.rows) {
    const float* angles = nullptr;
    if constexpr (Window) angles = a.angles + __ldg(a.positions + block) * Head;
    auto dst = a.q + (block * GroupsOfEight + group) * 256 + tid;
    *dst = normalize<Window>(__ldcg(dst), angles, a.eps);
  }
  if (block == 8 && (KvHeads == 1 ? group == 0 : (group & 1) == 0) && live) {
    const float* angles = nullptr;
    if constexpr (Window) angles = a.angles + __ldg(a.positions + warp) * Head;
    int src = (warp * KvHeads + (KvHeads == 1 ? 0 : group / 2)) * 32 + lane;
    uint2 key = normalize<Window>(__ldg(a.k + src), angles, a.eps);
    uint2 val = __ldg(a.v + src);
    int slot = __ldg(a.slots + warp);
    if (slot >= 0) {
      int dst = (slot * KvHeads + (KvHeads == 1 ? 0 : group / 2)) * 32 + lane;
      a.keys[dst] = key;
      a.values[dst] = val;
    }
  }
  cooperative_groups::this_grid().sync();
  if (first_tile < len) {
    if (first_tile + 32 > prefix) data.read<KvHeads>(a, first_page);
    // Issue every live Q vector before consuming the first one.
    uint4 query[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int idx = i * Threads + tid;
      const int src = GroupsOfEight == 1 ? idx : (idx / 128 * GroupsOfEight + group) * 128 + idx % 128;
      query[i] = idx < a.rows * 128
          ? __ldcg(reinterpret_cast<const uint4*>(a.q) + src) : uint4{};
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int idx = i * Threads + tid;
      if constexpr (Long) {
        reinterpret_cast<uint4*>(sq)[vector_index(idx / 16, idx % 16)] = query[i];
      } else {
        put_row(sq, idx / 16, idx % 16 * 2, make_uint2(query[i].x, query[i].y));
        put_row(sq, idx / 16, idx % 16 * 2 + 1, make_uint2(query[i].z, query[i].w));
      }
    }
#pragma unroll 1
    for (int tile = first_tile; tile < len; tile += Parts * 32) {
      const int next = tile + Parts * 32;
      data.store<Long>(sk, sv);
      __syncthreads();
      if (next < len) {
        data.read<KvHeads>(a, page);
        page = Fetch::resolve(a, next + Parts * 32, low, len);
      }
      if (live) {
        MmaTile8x32 s;
        s.zero();
        if constexpr (Long)
          paired_qk(s, sq, sk, warp * 8 + sub, quad * 8 + sub);
        else
          qk_accumulate_chunk<Head, Head>(s, sq, sk, warp * 8 + sub, quad * 8 + sub, 0);
        // Bit c: this row sees key tile + c. History is seen by all rows of
        // the round, a key of the round only by its descendants.
        const int cut = prefix - tile;
        unsigned seen = cut > 31 ? ~0u : cut > 0 ? ~(~0u << cut) : 0u;
        seen |= cut >= 0 ? __funnelshift_lc(0u, family, cut) : family >> -cut;
        if constexpr (Window) {
          const int gone = pos - 2047 - tile;
          if (gone > 0) seen &= gone > 31 ? 0u : ~0u << gone;
        }
        seen >>= col;
        const auto score = [&](float v, int c) {
          return seen >> c & 1u ? v * a.scale : -CUDART_INF_F;
        };
        float u = even.update(score(s.v0, 0), score(s.v1, 1), score(s.v4, 4),
                              score(s.v5, 5), sp + row * 40 + col);
        float v = odd.update(score(s.v2, 0), score(s.v3, 1), score(s.v6, 4),
                             score(s.v7, 5), sp + (row + 2) * 40 + col);
        o.scale_rows(u, v);
        __syncwarp();
        pv_accumulate_4tiles<8>(o.t0, o.t1, o.t2, o.t3, sp + (warp * 8 + sub) * 40,
                                sv, quad * 2 + (lane >> 4), lane & 3);
      }
      __syncthreads();
    }
    if (live) {
      if constexpr (Compact) {
        es = quantize_scale<false>(o);
        os = quantize_scale<true>(o);
        o.store_fp32_global(scratch + row * Head, scratch + (row + 2) * Head, true, true,
                            col, es > 0.f ? __frcp_rn(es) : 0.f, os > 0.f ? __frcp_rn(os) : 0.f);
      } else {
        o.store_fp32_global(scratch + row * Head, scratch + (row + 2) * Head,
                            true, true, col, 1.f, 1.f);
      }
      __syncwarp();
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const int r = warp * 8 + h;
        float4 x = reinterpret_cast<float4*>(scratch)[r * 32 + lane];
        int i = (r * Parts + block) * 32 + lane;
        if constexpr (Compact) {
          reinterpret_cast<uint2*>(a.parts)[i] = make_uint2(
              __byte_perm(__float_as_uint(x.x + Bias), __float_as_uint(x.y + Bias), 0x5410),
              __byte_perm(__float_as_uint(x.z + Bias), __float_as_uint(x.w + Bias), 0x5410));
        } else {
          reinterpret_cast<float4*>(a.parts)[i] = x;
        }
      }
    }
  }
  if (live && !(lane & 14)) {
    if constexpr (Compact) {
      auto* scales = reinterpret_cast<float*>(stats + a.rows * 8 * Parts);
      scales[row * Parts + block] = es;
      scales[(row + 2) * Parts + block] = os;
    }
    stats[row * Parts + block] = make_float2(even.peak, even.sum);
    stats[(row + 2) * Parts + block] = make_float2(odd.peak, odd.sum);
  }
  cooperative_groups::this_grid().sync();
  combine<Parts, Compact, GroupsOfEight>(a, stats, scratch, len);
}

bool eligible(const OnecatQkNormRopeKvDesc& n, const OnecatPagedAttnDesc& p) {
  return round_switch.on() && p.num_seqs == 1 && p.num_tokens >= 1 && p.num_tokens <= 8 &&
      p.max_q_len == p.num_tokens && p.num_tokens == n.num_tokens && p.is_causal &&
      p.max_blocks_per_seq > 0 && p.max_kv_len >= p.num_tokens &&
      (((n.num_q_heads == 8 || n.num_q_heads == 16) && n.num_kv_heads == 1) ||
       (n.num_q_heads == 32 && n.num_kv_heads == 2)) &&
      p.num_q_heads == n.num_q_heads && p.num_kv_heads == n.num_kv_heads &&
      n.head_dim == Head && p.head_dim == Head && n.block_size == 16 && p.block_size == 16 &&
      n.kv_codec == ONECAT_KV_FP16 && p.kv_codec == ONECAT_KV_FP16 && !n.gemma_norm &&
      n.neox_style && n.q_norm_w && n.q_norm_w == n.k_norm_w && n.q == p.q &&
      n.k_cache == p.k_cache && n.v_cache == p.v_cache &&
      ((n.rotary_dim == Head && p.sliding_window == 2048) ||
       (n.rotary_dim == 0 && p.sliding_window == 0));
}
}  // namespace
}  // namespace onecat::sm70

extern "C" OnecatStatus onecat_gqa_round_prepare(OnecatStream stream, bool* available) {
  using namespace onecat;
  using namespace onecat::sm70;
  if (!stream || !available) return ONECAT_ERR_INVALID_ARG;
  *available = false;
  if (!round_switch.configured()) return ONECAT_OK;
  int device = detail::unwrap_stream_device(stream);
  detail::ScopedDevice guard(device);
  ONECAT_CUDA_CHECK(guard.err);
  int cooperative{}, w{}, g{};
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
  if (!cooperative) return ONECAT_OK;
  ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&w, gqa_round_kernel<true>, Threads, 0));
  ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&g, gqa_round_kernel<false>, Threads, 0));
  // Capture may begin on arm zero. Resolve both grid sizes before it starts.
  int w2{}, g2{};
  ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &w2, gqa_round_kernel<true, false, 2>, Threads, 0));
  ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &g2, gqa_round_kernel<false, false, 2>, Threads, 0));
  if (w2 < 2 || g2 < 2) return ONECAT_ERR_UNSUPPORTED;
  int full{};
  for (auto kernel : {gqa_round_kernel<true, false, 4>, gqa_round_kernel<false, false, 4>,
                      gqa_round_kernel<true, true, 4>, gqa_round_kernel<false, true, 4>}) {
    ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &full, kernel, Threads, 0));
    if (full < 2) return ONECAT_ERR_UNSUPPORTED;
  }
  if (compact_switch.configured()) {
    int cw{};
    ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &cw, gqa_round_kernel<true, true>, Threads, 0));
    if (cw < 1) return ONECAT_ERR_UNSUPPORTED;
    ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &cw, gqa_round_kernel<true, true, 2>, Threads, 0));
    if (cw < 2) return ONECAT_ERR_UNSUPPORTED;
    std::fprintf(stderr, "ONECAT_MG_COMPACT enabled for ATTN1 windows on device %d\n", device);
  }
  if (longkv_switch.configured()) {
    int lg{};
    ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &lg, gqa_round_kernel<false, true>, Threads, 0));
    if (lg < 2) return ONECAT_ERR_UNSUPPORTED;
    ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &lg, gqa_round_kernel<false, true, 2>, Threads, 0));
    if (lg < 2) return ONECAT_ERR_UNSUPPORTED;
    std::fprintf(stderr, "ONECAT_MG_LONGKV enabled for ATTN1 global on device %d\n", device);
  }
  *available = w >= 1 && g >= 2;
  return ONECAT_OK;
}

namespace onecat::sm70 {
namespace {
template<int Groups>
auto round_kernel(bool window) {
  if (window) return compact_switch.on() ? gqa_round_kernel<true, true, Groups>
                                         : gqa_round_kernel<true, false, Groups>;
  return longkv_switch.on() ? gqa_round_kernel<false, true, Groups>
                            : gqa_round_kernel<false, false, Groups>;
}
}  // namespace
}  // namespace onecat::sm70

extern "C" OnecatStatus onecat_gqa_round_fp16(
    const OnecatQkNormRopeKvDesc* n, const OnecatPagedAttnDesc* p,
    const void* gate, OnecatStream stream) {
  return onecat_gqa_round_tree_fp16(n, p, gate, nullptr, stream);
}

extern "C" OnecatStatus onecat_gqa_round_tree_fp16(
    const OnecatQkNormRopeKvDesc* n, const OnecatPagedAttnDesc* p,
    const void* gate, const int32_t* family, OnecatStream stream) {
  using namespace onecat;
  using namespace onecat::sm70;
  if (!n || !p || !stream) return ONECAT_ERR_INVALID_ARG;
  if (!eligible(*n, *p)) return ONECAT_ERR_UNSUPPORTED;
  const bool window = p->sliding_window > 0;
  const int groups = p->num_q_heads / 8;
  const int blocks = window && groups <= 2 ? WindowParts : GlobalParts / groups;
  if (p->workspace_bytes < size_t(p->num_tokens * p->num_q_heads * blocks * (Head + 2)) * sizeof(float))
    return ONECAT_ERR_UNSUPPORTED;
  if (!n->slot_mapping || !p->block_table || !p->seq_lens ||
      (window && (reinterpret_cast<uintptr_t>(n->cos_sin_cache) & 15)) ||
      (window && (!n->positions || !n->cos_sin_cache))) return ONECAT_ERR_INVALID_ARG;
  for (const void* addr : {p->q, static_cast<const void*>(n->k), n->v, gate, p->k_cache,
                           p->v_cache, static_cast<const void*>(p->output),
                           static_cast<const void*>(p->workspace)})
    if (!addr || (reinterpret_cast<uintptr_t>(addr) & 15)) return ONECAT_ERR_INVALID_ARG;
  int device = detail::unwrap_stream_device(stream);
  detail::ScopedDevice guard(device);
  ONECAT_CUDA_CHECK(guard.err);
  int sms{};
  auto st = comm::query_onecat_stream_sm_count(device, stream, &sms);
  if (st != ONECAT_OK) return st;
  if (sms < 80) return ONECAT_ERR_UNSUPPORTED;
  Round a{static_cast<uint2*>(n->q), static_cast<const uint2*>(n->k),
          static_cast<const uint2*>(n->v), static_cast<const half*>(gate),
          static_cast<const float*>(n->cos_sin_cache), n->positions, n->slot_mapping,
          p->block_table, p->seq_lens, family, static_cast<uint2*>(n->k_cache),
          static_cast<uint2*>(n->v_cache), static_cast<float*>(p->workspace),
          static_cast<half*>(p->output), n->num_tokens, n->rms_eps,
          p->softmax_scale * 1.4426950408889634f};
  void* args[] = {&a};
  auto kernel = groups == 1 ? round_kernel<1>(window)
                            : groups == 2 ? round_kernel<2>(window) : round_kernel<4>(window);
  ONECAT_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(kernel), dim3(blocks, groups), Threads, args, 0, detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

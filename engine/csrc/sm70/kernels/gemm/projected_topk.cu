// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Draft ranking only. Never use the projected logits as selector scores.
#include "kernels/common/sm70_common.cuh"
#include "nvfp4_qpn2_sota.cuh"
#include "projected_rank.cuh"

namespace onecat::sm70 {
namespace {
constexpr int Hidden = 6656, Words = 50560, Live = 202048;
constexpr int Stripes = 32, Threads = 256, Group = Hidden / 16;

// Rearrange the serving head once at load. Each quadpair reads its
// 52 groups in order, four adjacent slices form one 32-byte sector.
__global__ void by_word(const uint2* codes, const uint8_t* scales, uint2* dst) {
  const int word = blockIdx.x;
  const int mapped = (word & 3) + ((word >> 3) & 3) * 4 + (word & 4) * 4;
  for (int j = threadIdx.x; j < Group; j += blockDim.x) {
    const int i = ((word / 32) * Group + j % 8 * 52 + j / 8) * 32 + mapped;
    dst[word * Group + j] = codes[i];
    reinterpret_cast<uint8_t*>(dst + Words * Group)[word * Group + j] = scales[i];
  }
}

// One tile of eight directions. A quadpair traverses one in 32 vectors
// of each row. All active rows have the same sequence of products.
template<bool Batched>
__global__ __launch_bounds__(256, 4) void project_directions(
    const uint4* x, const uint4* basis, half* out, int m, int width) {
  if constexpr (Batched) {
    const int first = blockIdx.y * 8;
    x += first * (Hidden / 8);
    out += first * width;
    m -= first;
  }
  __shared__ float parts[8][8][32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = (lane & 3) + (lane >> 4) * 4;
  const int slice = warp * 4 + ((lane >> 2) & 3);
  const int col = blockIdx.x * 8 + row;
  MmaAcc8 acc;
  acc.zero();
#pragma unroll 2
  for (int i = slice; i < Hidden / 8; i += 32) {
    auto a = __ldg(x + (row < m ? row : 0) * (Hidden / 8) + i);
    auto b = __ldcs(basis + col * (Hidden / 8) + i);
    acc.mma(a.x, a.y, b.x, b.y);
    acc.mma(a.z, a.w, b.z, b.w);
  }
  acc.store_smem_tile<32>(&parts[warp][0][0], 0, lane);
  __syncthreads();
  float v = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) v += parts[i][warp][lane];
  v += __shfl_xor_sync(0xffffffff, v, 16);
  v += __shfl_xor_sync(0xffffffff, v, 8);
  if (warp < m && lane < 8)
    out[warp * width + blockIdx.x * 8 + lane] = __float2half_rn(v);
}

// Order a finite half and break ties by smaller local word ID.
__device__ __forceinline__ unsigned key(half v, int word) {
  unsigned bits = __half_as_ushort(v);
  if (bits == 0x8000u) bits = 0;
  bits ^= bits & 0x8000u ? 0xffffu : 0x8000u;
  return (bits << 16) | (65535 - word);
}
__device__ __forceinline__ unsigned best(unsigned v) {
#pragma unroll
  for (int i = 16; i; i >>= 1) v = max(v, __shfl_xor_sync(0xffffffff, v, i));
  return v;
}

// Interleave the vocabulary to separate related words. Keep the best four
// per warp, then the best count/32 in each stripe. Every ID occurs once.
__global__ __launch_bounds__(Threads, 4) void shortlist(
    const half* coarse, int* ids, int live, int count) {
  __shared__ unsigned winners[32];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  unsigned a = 0, b = 0, c = 0, d = 0;
  for (int j = t * Stripes + blockIdx.x; j < live; j += Stripes * Threads) {
    unsigned v = key(coarse[blockIdx.y * Words + j], j);
    d = max(d, min(c, v));
    c = max(c, min(b, v));
    b = max(b, min(a, v));
    a = max(a, v);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned first = best(a);
    if (!lane) winners[warp + i * 8] = first;
    if (a == first) {
      a = b;
      b = c;
      c = d;
    }
  }
  __syncthreads();
  if (warp == 0) {
    unsigned v = winners[lane];
    for (int i = 0; i < count / Stripes; ++i) {
      unsigned k = best(v);
      if (v == k) v = 0;
      if (!lane) ids[blockIdx.y * count + i * Stripes + blockIdx.x] = 65535 - (k & 65535);
    }
  }
}

// Eight independent 52-group sums exactly as in the full 32-column
// QPN2 projection. Each quadpair handles a slice of the same eight
// finalists. Replicating the input row avoids mixing different drafts.
__global__ __launch_bounds__(64, 8) void score_finalists(
    const half* x, const uint2* codes, const uint8_t* scales, const int* ids,
    unsigned* scored, int count, float scale) {
  __shared__ float parts[2][32];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int part = warp * 4 + (lane / 4) % 4;
  const int begin = blockIdx.y * count + blockIdx.x * 8;
  const int col = lane % 4 + (lane / 16) * 4;
  const int word = ids[begin + col];
  const int start = word * Group + part;
  MmaAcc8 a, b;
  a.zero();
  b.zero();
  nvfp4_detail::qpn2_hmma_kloop_m8<32, 8, true, 8>(
      codes + start, scales + start, x + blockIdx.y * Hidden + part * 832, 52, a, b);
  nvfp4_detail::qpn2_store_smem_row0<32>(parts[warp], a, b, lane);
  __syncthreads();
  if (t < 8) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += parts[i / 4][(i % 4) * 8 + t];
    const auto bits = __half_as_ushort(__float2half_rn(sum * (scale * 128.f)));
    scored[begin + t] = bits;
  }
}

__global__ __launch_bounds__(32, 8) void write_top16(const unsigned* scored,
    const int* ids, float* values, int* words, int count, int base) {
  const int lane = threadIdx.x, row = blockIdx.x;
  __shared__ unsigned keys[512];
  for (int i = lane; i < count; i += 32) {
    const int at = row * count + i;
    keys[i] = key(__ushort_as_half(scored[at]), ids[at]);
  }
  __syncwarp();
#pragma unroll 1
  for (int r = 0; r < 16; ++r) {
    unsigned v = 0;
    int idx = lane;
    for (int i = lane; i < count; i += 32) {
      unsigned cur = keys[i];
      if (cur > v) idx = i;
      v = max(cur, v);
    }
    if (v == best(v)) {
      const int at = row * count + idx;
      values[row * 16 + r] = __half2float(__ushort_as_half(scored[at]));
      words[row * 16 + r] = base + ids[at];
      keys[idx] = 0;
    }
    __syncwarp();
  }
}
}  // namespace
}  // namespace onecat::sm70

extern "C" OnecatStatus onecat_nvfp4_projected_pack(
    const OnecatGemmNvfp4Desc* h, void* dst, size_t bytes, OnecatStream stream) {
  using namespace onecat::sm70;
  if (!stream || !h || !h->weight_codes || !h->weight_scales || !dst ||
      ((uintptr_t(h->weight_codes) | uintptr_t(dst)) & 7) ||
      h->n != Words || h->k != Hidden || h->layout != ONECAT_LAYOUT_NVFP4_QPN2 ||
      bytes != Words * Group * 9)
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto st = onecat::detail::unwrap_stream(stream);
  by_word<<<Words, 128, 0, st>>>(static_cast<const uint2*>(h->weight_codes),
      static_cast<const uint8_t*>(h->weight_scales), static_cast<uint2*>(dst));
  return check_kernel_launch("by_word");
}

extern "C" OnecatStatus onecat_nvfp4_projected_topk(
    const OnecatGemmNvfp4Desc* h, const OnecatLmHeadQpnDesc* a, int32_t count,
    const void* exact, OnecatStream stream) {
  using namespace onecat::sm70;
  if (!stream || !h || !a || !h->input || !exact ||
      !h->workspace || !a->fp16_weight || !a->codes || !a->scales_f16 ||
      !a->out_vals || !a->out_ids || h->input != a->input ||
      !std::isfinite(h->global_scale_host) || h->global_scale_host <= 0.f ||
      ((uintptr_t(h->input) | uintptr_t(h->workspace) | uintptr_t(a->fp16_weight) |
        uintptr_t(a->codes)) & 15) || (uintptr_t(exact) & 7))
    return ONECAT_ERR_INVALID_ARG;
  const int m = h->m, width = a->k, base = a->vocab_offset;
  if (m < 1 || m > 56 || m != a->m || h->n != Words || a->n != Words ||
      h->k != Hidden || h->layout != ONECAT_LAYOUT_NVFP4_QPN2 ||
      h->global_scale || h->bias || h->fuse_silu_mul || width < 128 ||
      width > 2560 || width % 128 || base < 0 || base > 3 * Words || base % Words ||
      a->unpadded_vocab_size != Live || count < 32 || count > 512 || count % 32)
    return ONECAT_ERR_UNSUPPORTED;
  if (h->workspace_bytes < size_t(m) * (2 * width + 2 * Words + 8 * count))
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto st = onecat::detail::unwrap_stream(stream);
  auto* projected = static_cast<half*>(h->workspace);
  auto* coarse = projected + m * width;
  auto* ids = reinterpret_cast<int*>(coarse + m * Words);
  auto* scored = reinterpret_cast<unsigned*>(ids + m * count);
  const auto* x = static_cast<const uint4*>(h->input);
  const auto* basis = static_cast<const uint4*>(a->fp16_weight);
  if (m > 7)
    project_directions<true><<<dim3(width / 8, (m + 7) / 8), 256, 0, st>>>(
        x, basis, projected, m, width);
  else
    project_directions<false><<<width / 8, 256, 0, st>>>(x, basis, projected, m, width);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  void* out = coarse;
  OnecatGemmInt8Qpn8Desc rank{};
  rank.a = projected;
  rank.codes = a->codes;
  rank.scales_f16 = a->scales_f16;
  rank.outputs = &out;
  rank.n_list = &a->n;
  rank.num_outs = 1;
  rank.m = m;
  rank.k = width;
  rank.alpha = 1.f;
  auto rc = m > 7 ? rank_draft_rows(*a, projected, coarse, st)
                  : onecat_gemm_int4_qpn4_sm70(&rank, stream);
  if (rc != ONECAT_OK) return rc;
  shortlist<<<dim3(Stripes, m), Threads, 0, st>>>(coarse, ids,
      std::min(Words, Live - base), count);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  score_finalists<<<dim3(count / 8, m), 64, 0, st>>>(
      static_cast<const half*>(h->input), static_cast<const uint2*>(exact),
      static_cast<const uint8_t*>(exact) + Words * Group * 8, ids, scored, count, h->global_scale_host);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  write_top16<<<m, 32, 0, st>>>(scored, ids, a->out_vals, a->out_ids, count, base);
  return check_kernel_launch("write_top16");
}

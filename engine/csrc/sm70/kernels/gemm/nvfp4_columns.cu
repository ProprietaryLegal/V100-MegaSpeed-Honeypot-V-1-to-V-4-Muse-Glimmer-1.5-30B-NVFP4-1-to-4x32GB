// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Narrow QPN2 projections. Partition only output columns. The stock
// dispatch would change the reduction order if given the local width.
#include "kernels/common/sm70_common.cuh"
#include "nvfp4_qpn2_sota.cuh"

namespace onecat::sm70 {
namespace {
constexpr int Width = 6656;
constexpr int Input = Width * 5;

struct Projection {
  const uint2* codes;
  const uint8_t* scales;
  half* output;
  float scale;
};

template<int K, int Tile, int Slices, bool Many>
__device__ __forceinline__ void project(const half* a, Projection w, int rows,
                                        int n, int tile, int source) {
  static_assert(K % (16 * Slices) == 0 && Slices >= 8);
  if constexpr (Many) {
    const int first = 8 * blockIdx.y;
    a += first * K;
    w.output += first * n;
    rows = min(8, rows - first);
  }
  constexpr int groups = K / 16, count = groups / Slices;
  __shared__ float partials[Slices][8 * Tile];
  const int t = threadIdx.x, lane = t % 32;
  const int part = (t / 32) * (32 / Tile) + (lane % 16) / (Tile / 2);
  const int mapped = Tile == 32 ? lane : (lane & 23) + (source % 2) * 8;
  const int offset = ((source * Tile / 32) * groups + part * count) * 32 + mapped;
  const int row = (lane & 3) + (lane / 16) * 4;
  const half* x = a + (row < rows ? row : 0) * K + part * count * 16;
  MmaAcc8 even, odd;
  even.zero();
  odd.zero();
  nvfp4_detail::qpn2_hmma_kloop_m8<Tile, K == Input ? 8 : 2, true>(
      w.codes + offset, w.scales + offset, x, count, even, odd);
  even.add(odd);
  even.store_smem_tile<Tile>(partials[part], 0, lane);
  __syncthreads();
  if (t < rows * Tile) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < Slices; ++i) sum += partials[i][t];
    w.output[(t / Tile) * n + tile * Tile + t % Tile] =
        __float2half_rn(sum * (w.scale * 128.f));
  }
}

template<int Local, bool Many>
__global__ __launch_bounds__(256, 2) void project_columns(
    const half* a, Projection w, int rows, int first) {
  const int tile = blockIdx.x;
  project<Input, 32, 8, Many>(a, w, rows, Local, tile, first + tile);
}

constexpr int Pairs = 5;
struct Group {
  Projection matrices[2 * Pairs];
};

// One block per 16 output columns. Keep the original independent scales,
// output pointers, and sixteen-way accumulation order, even for one row.
template<int KvWidth, bool Many>
__global__ __launch_bounds__(256, 4) void project_context(
    const half* a, const __grid_constant__ Group group, int rows) {
  constexpr int tiles = KvWidth / 16;
  const int p = blockIdx.x / tiles, tile = blockIdx.x % tiles;
  project<Width, 16, 16, Many>(a, group.matrices[p], rows, KvWidth, tile, tile);
}

template<int KvWidth, bool Many>
__global__ __launch_bounds__(256, 4) void project_query(
    const half* a, const __grid_constant__ Group group, int rows) {
  constexpr int QueryWidth = 4 * KvWidth;
  constexpr int q = QueryWidth / 16, kv = KvWidth / 16;
  const int b = blockIdx.x;
  const int p = b < q ? 0 : 1 + (b - q) / kv;
  const int tile = b < q ? b : (b - q) % kv;
  const int n = b < q ? QueryWidth : KvWidth;
  project<Width, 16, 16, Many>(a, group.matrices[p], rows, n, tile, tile);
}

// [rank, row, column] -> [row, rank, column]. One vector per thread.
template<int Ranks>
__global__ __launch_bounds__(Width / Ranks / 8, 4) void join_columns(
    const uint4* __restrict__ x, uint4* __restrict__ y, int rows) {
  constexpr int Local = Width / Ranks;
  const int row = blockIdx.x, rank = blockIdx.y;
  y[(row * Ranks + rank) * (Local / 8) + threadIdx.x] =
      x[(rank * rows + row) * (Local / 8) + threadIdx.x];
}

bool valid(const OnecatNvfp4Qpn2ExDesc& d) {
  return d.a_fp16 && d.w_codes && d.w_scales && d.out_fp16 &&
      !d.a_k16 && !d.out_k16 && !d.fuse_silu_mul && d.global_scale > 0.f &&
      std::isfinite(d.global_scale) &&
      ((reinterpret_cast<uintptr_t>(d.a_fp16) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(d.w_codes) & 7) == 0);
}

Projection projection(const OnecatNvfp4Qpn2ExDesc& d, void* out) {
  return {static_cast<const uint2*>(d.w_codes), static_cast<const uint8_t*>(d.w_scales),
          static_cast<half*>(out), d.global_scale};
}
template<int Ranks>
OnecatStatus gather(OnecatComm comm, const OnecatNvfp4Qpn2ExDesc* d, OnecatStream stream) {
  constexpr int Local = Width / Ranks;
  const int rank = onecat_comm_rank(comm);
  if (d->m > 64 || d->k != Input || d->n != Width || rank < 0 || rank >= Ranks ||
      !onecat_comm_has_nvlink_p2p(comm))
    return ONECAT_ERR_UNSUPPORTED;
  const int count = d->m * Local;
  if (!valid(*d) || !d->workspace || d->workspace_bytes < (Ranks + 1) * count * sizeof(half) ||
      ((reinterpret_cast<uintptr_t>(d->workspace) |
        reinterpret_cast<uintptr_t>(d->out_fp16)) & 15)) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto st = onecat::detail::unwrap_stream(stream);
  auto* own = static_cast<half*>(d->workspace);
  auto* gathered = own + count;
  auto columns = d->m > 8 ? project_columns<Local, true> : project_columns<Local, false>;
  columns<<<dim3(Local / 32, (d->m + 7) / 8), 256, 0, st>>>(
      static_cast<const half*>(d->a_fp16), projection(*d, own), d->m, rank * (Local / 32));
  ONECAT_CUDA_CHECK(cudaGetLastError());
  auto status = onecat_comm_all_gather(comm, own, gathered, count, ONECAT_DTYPE_FP16, stream);
  if (status != ONECAT_OK) return status;
  join_columns<Ranks><<<dim3(d->m, Ranks), Local / 8, 0, st>>>(
      reinterpret_cast<const uint4*>(gathered), static_cast<uint4*>(d->out_fp16), d->m);
  return check_kernel_launch("join_columns");
}

template<int KvWidth>
OnecatStatus many(const OnecatNvfp4Qpn2ExDesc* ds, int32_t count, OnecatStream stream) {
  constexpr int QueryWidth = 4 * KvWidth;
  const int rows = ds[0].m;
  if (rows < 1 || rows > 64) return ONECAT_ERR_INVALID_ARG;
  Group group{};
  for (int i = 0; i < count; ++i) {
    const auto& d = ds[i];
    if (!valid(d) || d.a_fp16 != ds[0].a_fp16 || d.k != Width ||
        d.n != (count == 3 && i == 0 ? QueryWidth : KvWidth) ||
        d.m != rows || (reinterpret_cast<uintptr_t>(d.out_fp16) & 1))
      return ONECAT_ERR_INVALID_ARG;
    group.matrices[i] = projection(d, d.out_fp16);
  }
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto st = onecat::detail::unwrap_stream(stream);
  const int tiles = (rows + 7) / 8;
  if (count == 3) {
    auto query = rows > 8 ? project_query<KvWidth, true> : project_query<KvWidth, false>;
    query<<<dim3((QueryWidth + 2 * KvWidth) / 16, tiles), 256, 0, st>>>(
        static_cast<const half*>(ds[0].a_fp16), group, rows);
    return check_kernel_launch("project_query");
  }
  auto context = rows > 8 ? project_context<KvWidth, true> : project_context<KvWidth, false>;
  context<<<dim3(2 * Pairs * (KvWidth / 16), tiles), 256, 0, st>>>(
      static_cast<const half*>(ds[0].a_fp16), group, rows);
  return check_kernel_launch("project_context");
}
}  // namespace
}  // namespace onecat::sm70

extern "C" OnecatStatus onecat_nvfp4_column_gather(
    OnecatComm comm, const OnecatNvfp4Qpn2ExDesc* d, OnecatStream stream) {
  using namespace onecat::sm70;
  if (!d || !stream || !comm || d->m < 0) return ONECAT_ERR_INVALID_ARG;
  if (!d->m) return ONECAT_OK;
  switch (onecat_comm_world_size(comm)) {
    case 2: return gather<2>(comm, d, stream);
    case 4: return gather<4>(comm, d, stream);
    default: return ONECAT_ERR_UNSUPPORTED;
  }
}

extern "C" OnecatStatus onecat_nvfp4_project_many(
    const OnecatNvfp4Qpn2ExDesc* ds, int32_t count, OnecatStream stream) {
  using namespace onecat::sm70;
  if (!stream || !ds || (count != 3 && count != 2 * Pairs)) return ONECAT_ERR_INVALID_ARG;
  // Matrix 1 is K or V in both descriptor layouts.
  switch (ds[1].n) {
    case 512: return many<512>(ds, count, stream);
    case 256: return many<256>(ds, count, stream);
    default: return ONECAT_ERR_INVALID_ARG;
  }
}

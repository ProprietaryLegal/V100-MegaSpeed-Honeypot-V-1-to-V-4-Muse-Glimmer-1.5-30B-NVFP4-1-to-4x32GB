// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// After a tree of drafts: the K and V of the rows that were kept move to the
// places a chain would have written them to. One block a cache.
#include "onecat/ops_attention.h"
#include "runtime/internal.hpp"

#include <cuda_runtime.h>

namespace onecat::sm70 {
namespace {
// Most: every row of a tree at the 2,048 bytes that a row of the drafter has on
// one card (8 heads of 128, FP16).
constexpr int Caches = 96, Rows = 8, Threads = 128, Most = Rows * 2048;
constexpr int Turns = Most / 16 / Threads;

struct Keep {
  uint4* cache[Caches];
  int src[Rows], dst[Rows];
  int vectors, total;
};

__global__ __launch_bounds__(Threads) void kv_rows_keep_kernel(Keep a) {
  uint4* cache = a.cache[blockIdx.x];
  uint4 x[Turns];
#pragma unroll
  for (int i = 0; i < Turns; ++i) {
    const int at = i * Threads + threadIdx.x;
    if (at < a.total)
      x[i] = __ldcg(cache + size_t(a.src[at / a.vectors]) * a.vectors + at % a.vectors);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < Turns; ++i) {
    const int at = i * Threads + threadIdx.x;
    if (at < a.total)
      cache[size_t(a.dst[at / a.vectors]) * a.vectors + at % a.vectors] = x[i];
  }
}
}  // namespace
}  // namespace onecat::sm70

extern "C" OnecatStatus onecat_kv_rows_keep(void* const* caches, int32_t num_caches,
                                            int32_t row_bytes, const int32_t* src_slots,
                                            const int32_t* dst_slots, int32_t num_rows,
                                            OnecatStream stream) {
  using namespace onecat;
  using namespace onecat::sm70;
  if (!caches || !src_slots || !dst_slots || !stream || num_caches < 1 || num_caches > Caches ||
      num_rows < 1 || num_rows > Rows || row_bytes < 16 || row_bytes % 16 ||
      num_rows * row_bytes > Most)
    return ONECAT_ERR_INVALID_ARG;
  Keep a{};
  for (int i = 0; i < num_caches; ++i) {
    if (!caches[i] || reinterpret_cast<uintptr_t>(caches[i]) & 15) return ONECAT_ERR_INVALID_ARG;
    a.cache[i] = static_cast<uint4*>(caches[i]);
  }
  for (int i = 0; i < num_rows; ++i) {
    if (src_slots[i] < 0 || dst_slots[i] < 0) return ONECAT_ERR_INVALID_ARG;
    a.src[i] = src_slots[i];
    a.dst[i] = dst_slots[i];
  }
  a.vectors = row_bytes / 16;
  a.total = num_rows * a.vectors;
  int device = detail::unwrap_stream_device(stream);
  detail::ScopedDevice guard(device);
  ONECAT_CUDA_CHECK(guard.err);
  kv_rows_keep_kernel<<<num_caches, Threads, 0, detail::unwrap_stream(stream)>>>(a);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

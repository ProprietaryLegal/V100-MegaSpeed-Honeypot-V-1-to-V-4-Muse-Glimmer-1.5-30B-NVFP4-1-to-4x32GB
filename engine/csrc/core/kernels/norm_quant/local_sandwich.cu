// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include "onecat/comm.h"
#include "rmsnorm_vec.cuh"
#include "runtime/mg_switch.hpp"

namespace {
constexpr int Hidden = 6656;
constexpr int Threads = 256;
constexpr int Vectors = Hidden / 8;
static_assert(Vectors == 3 * Threads + 64);

const auto local_norm = [] {
  onecat::detail::MgSwitch mode("ONECAT_MG_ONENORM");
  if (mode.configured()) {
    std::fprintf(stderr, "ONECAT_MG_ONENORM enabled for TP1 only, width 6656%s\n",
                 mode.on() ? "" : " on arm 1");
  }
  return mode;
}();

// Reproduce the two 256-thread RMS reductions. Each warp repeats the
// final eight-way butterfly, omitting only the zero-padded lanes. Distinct
// shared arrays let each reduction finish with just one block barrier.
__device__ __forceinline__ float row_sum(float value, float* partial) {
  value = onecat::sm70::warp_reduce_sum(value);
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = value;
  __syncthreads();
  float total = partial[threadIdx.x & 7];
#pragma unroll
  for (int mask = 4; mask; mask >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, mask);
  }
  return total;
}

template <bool NextGemma>
__global__ __launch_bounds__(Threads, 2) void local_sandwich_kernel(
    uint4* __restrict__ hidden, uint4* __restrict__ residual,
    const uint4* __restrict__ post, const uint4* __restrict__ next,
    float post_eps, float next_eps) {
  const int t = threadIdx.x;
  const size_t base = size_t(blockIdx.x) * Vectors + t;
  __shared__ float sums[2][8];
  uint4 x[4], r[4], w[4], v[4];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < 3 || t < 64) {
      x[j] = hidden[base + j * Threads];
      r[j] = residual[base + j * Threads];
      w[j] = __ldg(post + t + j * Threads);
      v[j] = __ldg(next + t + j * Threads);
      ss += sum_sq_u4(x[j]);
    }
  }
  const float first = rsqrtf(row_sum(ss, sums[0]) / float(Hidden) + post_eps);
  ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < 3 || t < 64) {
      // Both half roundings are observable by the next layer.
      const uint4 scaled = scale_rms_u4<true>(x[j], w[j], first);
      r[j] = add_u4_f32_to_fp16(scaled, r[j]);
      residual[base + j * Threads] = r[j];
      ss += sum_sq_u4(r[j]);
    }
  }
  const float second = rsqrtf(row_sum(ss, sums[1]) / float(Hidden) + next_eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < 3 || t < 64) {
      hidden[base + j * Threads] = scale_rms_u4<NextGemma>(r[j], v[j], second);
    }
  }
}

bool aligned(const void* p) {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}
}  // namespace

extern "C" OnecatStatus onecat_local_sandwich_norm_fp16(
    const OnecatCommSandwichNormDesc* d, OnecatStream stream) {
  if (!local_norm.on()) return ONECAT_ERR_UNSUPPORTED;
  if (!d || d->hidden_size != Hidden || d->num_tokens <= 0 || !d->post_gemma_style ||
      d->recv_only || d->k16_output || !aligned(d->hidden_inout) ||
      !aligned(d->residual_inout) || d->hidden_inout == d->residual_inout ||
      !aligned(d->post_norm_weight) || !aligned(d->next_norm_weight) ||
      !(d->post_eps > 0) || !(d->next_eps > 0)) {
    onecat::detail::set_last_error("local sandwich norm needs aligned 6656-wide TP1 rows");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, "local norm");
  auto launch = [&]<bool Gemma>() {
    local_sandwich_kernel<Gemma><<<d->num_tokens, Threads, 0,
                                  onecat::detail::unwrap_stream(stream)>>>(
        static_cast<uint4*>(d->hidden_inout), static_cast<uint4*>(d->residual_inout),
        static_cast<const uint4*>(d->post_norm_weight),
        static_cast<const uint4*>(d->next_norm_weight), d->post_eps, d->next_eps);
  };
  if (d->next_gemma_style) launch.template operator()<true>();
  else launch.template operator()<false>();
  return onecat::sm70::check_kernel_launch("local_sandwich_kernel");
}

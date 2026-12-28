// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Same FP32 residual and two-stage reduction as the general DFlash2 path.
// Keep all 26 values assigned to each thread live through the reduction.
#include "kernels/common/sm70_common.cuh"

namespace onecat::sm70 {
namespace {
constexpr int Hidden = 6656;
constexpr int Threads = 256;
constexpr int Columns = Hidden / Threads;
static_assert(Columns * Threads == Hidden);

template<bool Add>
__global__ __launch_bounds__(Threads, 1) void draft_norm(
    const half* __restrict__ input, float* __restrict__ residual,
    const half* __restrict__ weight, half* __restrict__ out, float eps, float scale) {
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int at = blockIdx.x * Hidden + t;
  float v[Columns];
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < Columns; ++i) {
    const int c = at + i * Threads;
    float x = __half2float(input[c]);
    if constexpr (Add) x = round_f32_to_bf16_rne(fmaf(x, scale, residual[c]));
    residual[c] = v[i] = x;
    sq = fmaf(x, x, sq);
  }
  __shared__ float sums[Threads / 32];
  __shared__ float inv;
  sq = warp_reduce_sum(sq);
  if (lane == 0) sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float sum = warp_reduce_sum(lane < Threads / 32 ? sums[lane] : 0.f);
    if (lane == 0) inv = rsqrtf(sum / static_cast<float>(Hidden) + eps);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < Columns; ++i) {
    const float w = round_f32_to_bf16_rne(__half2float(weight[t + i * Threads]));
    out[at + i * Threads] = __float2half_rn(round_f32_to_bf16_rne(v[i] * inv * w));
  }
}
}  // namespace
}  // namespace onecat::sm70

extern "C" OnecatStatus onecat_spec_draft_norm(const OnecatSpecRmsNormResDesc* d,
                                               OnecatStream stream) {
  using namespace onecat::sm70;
  if (!stream || !d || !d->x || !d->residual_f32 || !d->weight || !d->out ||
      d->num_tokens < 1 || d->num_tokens > 8 || d->hidden_size != Hidden ||
      d->eps <= 0.f || !std::isfinite(d->eps) || !std::isfinite(d->residual_scale))
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto st = onecat::detail::unwrap_stream(stream);
  auto run = [&]<bool Add>() {
    draft_norm<Add><<<d->num_tokens, Threads, 0, st>>>(
        static_cast<const half*>(d->x), static_cast<float*>(d->residual_f32),
        static_cast<const half*>(d->weight), static_cast<half*>(d->out), d->eps, d->residual_scale);
  };
  if (d->has_residual) run.template operator()<true>();
  else run.template operator()<false>();
  return check_kernel_launch("draft_norm");
}

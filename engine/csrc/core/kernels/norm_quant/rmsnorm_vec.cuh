// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI, and by PLI Labs in 2026. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
#pragma once

#include "kernels/common/core_common.cuh"

namespace {
__device__ __forceinline__ float sum_sq_u4(uint4 v) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
  float s = fmaf(f0.x, f0.x, f0.y * f0.y);
  s = fmaf(f1.x, f1.x, s);
  s = fmaf(f1.y, f1.y, s);
  s = fmaf(f2.x, f2.x, s);
  s = fmaf(f2.y, f2.y, s);
  s = fmaf(f3.x, f3.x, s);
  s = fmaf(f3.y, f3.y, s);
  return s;
}

template <bool GemmaStyle>
__device__ __forceinline__ uint4 scale_rms_u4(uint4 xv, uint4 wv,
                                              float inv_rms) {
  auto proc_pair = [inv_rms](uint32_t xb, uint32_t wb) -> uint32_t {
    const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
    const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wb));
    const float w0 = GemmaStyle ? (1.0f + wf.x) : wf.x;
    const float w1 = GemmaStyle ? (1.0f + wf.y) : wf.y;
    const half2 o = __floats2half2_rn(xf.x * inv_rms * w0, xf.y * inv_rms * w1);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(proc_pair(xv.x, wv.x), proc_pair(xv.y, wv.y),
                    proc_pair(xv.z, wv.z), proc_pair(xv.w, wv.w));
}

__device__ __forceinline__ uint4 add_u4_f32_to_fp16(uint4 a, uint4 b) {
  auto add_pair = [](uint32_t ab, uint32_t bb) -> uint32_t {
    const float2 af = __half22float2(*reinterpret_cast<const half2*>(&ab));
    const float2 bf = __half22float2(*reinterpret_cast<const half2*>(&bb));
    const half2 o = __floats2half2_rn(af.x + bf.x, af.y + bf.y);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(add_pair(a.x, b.x), add_pair(a.y, b.y), add_pair(a.z, b.z),
                    add_pair(a.w, b.w));
}

}  // namespace

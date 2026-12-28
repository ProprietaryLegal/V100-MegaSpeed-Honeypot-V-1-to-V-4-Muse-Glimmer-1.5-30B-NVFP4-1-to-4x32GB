// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Eager test backend. Link with the serving backend and select with
// ONECAT_BACKEND_LIB. Run in an empty directory, without CUDA graphs.
#include "onecat/ops.h"
#include "runtime/internal.hpp"

#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" OnecatStatus onecat_local_argmax_fp16(
    const void* logits, float* values, int32_t* ids, int32_t rows,
    int32_t width, int32_t offset, OnecatStream stream) {
  static auto next = reinterpret_cast<decltype(&onecat_local_argmax_fp16)>(
      dlsym(RTLD_NEXT, "onecat_local_argmax_fp16"));
  if (!next) std::abort();
  static thread_local int count = 0;
  if (rows == 8 && width == 101120 && count < 16) {
    if (offset != 0 && offset != width) std::abort();
    onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
    auto s = onecat::detail::unwrap_stream(stream);
    std::vector<uint16_t> host(rows * width);
    if (dev.err != cudaSuccess ||
        cudaMemcpyAsync(host.data(), logits, host.size() * 2, cudaMemcpyDeviceToHost, s)
            != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) std::abort();
    FILE* f = std::fopen(offset ? "words1.bin" : "words0.bin", count ? "ab" : "wbx");
    if (!f || std::fwrite(host.data(), 2, host.size(), f) != host.size() ||
        std::fclose(f)) std::abort();
    ++count;
  }
  return next(logits, values, ids, rows, width, offset, stream);
}

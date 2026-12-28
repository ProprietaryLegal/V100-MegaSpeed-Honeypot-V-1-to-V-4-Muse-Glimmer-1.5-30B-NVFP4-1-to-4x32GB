// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Test-only shared library. Set ONECAT_BACKEND_LIB to its path for an eager
// writing request. Link against the unmodified backend and libcudart. The
// server owns all tensors. Copy only live rows, on the producing stream.
#include "onecat/ops.h"
#include "runtime/internal.hpp"

#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
using std::to_string;
template <typename T> T original(const char* symbol) {
  auto fn = reinterpret_cast<T>(dlsym(RTLD_NEXT, symbol));
  if (!fn) {
    std::fprintf(stderr, "%s\n", dlerror());
    std::abort();
  }
  return fn;
}

void capture(OnecatStream stream, const std::string& name, const void* ptr, size_t bytes) {
  const auto st = onecat::detail::unwrap_stream(stream);
  const auto id = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice guard(id);
  std::vector<unsigned char> data(bytes);
  if (guard.err != cudaSuccess ||
      cudaMemcpyAsync(data.data(), ptr, bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) std::abort();
  auto file = to_string(id) + "." + name;
  auto* out = std::fopen(file.c_str(), "wb");
  if (!out || std::fwrite(data.data(), 1, bytes, out) != bytes || std::fclose(out)) std::abort();
}
constexpr int h = 6656, rows = 8, bytes = rows * h * 2;
thread_local int syncs = 0, convs = 0, norms = 0;
}  // namespace

extern "C" OnecatStatus onecat_concat_5way_fp16(const OnecatConcat5WayDesc* d, OnecatStream st) {
  static auto fn = original<decltype(&onecat_concat_5way_fp16)>("onecat_concat_5way_fp16");
  auto rc = fn(d, st);
  if (rc == ONECAT_OK && d->num_rows == rows && d->cols_per_src == h && syncs < 2)
    capture(st, "cat" + to_string(syncs++), d->dst, bytes * 5);
  return rc;
}

extern "C" OnecatStatus onecat_spec_rmsnorm_f32_res(const OnecatSpecRmsNormResDesc* d, OnecatStream st) {
  static auto fn = original<decltype(&onecat_spec_rmsnorm_f32_res)>("onecat_spec_rmsnorm_f32_res");
  if (d->num_tokens != rows || d->hidden_size != h) return fn(d, st);
  if (!d->residual_f32 && syncs > 0 && syncs <= 2) {
    // The first two syncs are captured separately. The next one ends this sample.
    const auto key = "ctx" + to_string(syncs - 1);
    capture(st, key + ".fc", d->x, bytes);
    auto rc = fn(d, st);
    if (rc == ONECAT_OK) capture(st, key, d->out, bytes);
    if (syncs == 2) ++syncs;
    return rc;
  }
  if (d->residual_f32 && norms < 11) {
    const auto key = "norm" + to_string(norms++);
    capture(st, key + ".x", d->x, bytes);
    if (d->has_residual) capture(st, key + ".r", d->residual_f32, 2 * bytes);
    capture(st, key + ".w", d->weight, 2 * h);
    auto rc = fn(d, st);
    if (rc == ONECAT_OK) {
      capture(st, key + ".out", d->out, bytes);
      capture(st, key + ".res", d->residual_f32, 2 * bytes);
    }
    return rc;
  }
  return fn(d, st);
}

extern "C" OnecatStatus onecat_spec_grouped_conv_fp16(const OnecatSpecGroupedConvDesc* d, OnecatStream st) {
  static auto fn = original<decltype(&onecat_spec_grouped_conv_fp16)>("onecat_spec_grouped_conv_fp16");
  auto rc = fn(d, st);
  if (rc == ONECAT_OK && d->num_tokens == rows && d->hidden_size == h &&
      d->delta_side_offset == 0 && convs < 10) {
    const auto key = "conv" + to_string(convs++);
    capture(st, key, d->out, bytes);
    capture(st, key + ".delta", d->delta_full, 2 * rows * d->delta_row_stride);
  }
  return rc;
}

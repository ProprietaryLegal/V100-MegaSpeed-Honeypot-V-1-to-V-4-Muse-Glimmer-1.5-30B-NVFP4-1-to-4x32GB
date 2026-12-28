// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Independent dense FP64 products in logical order, no paged addressing,
// split, tensor core or online normalization shared with the tested path.
#pragma once
#include "gqa_round_capture.hpp"
#include <cublas_v2.h>

namespace prompt_test {
using namespace round_test;

struct Shape { int rows, end; };
constexpr Shape Timed[] = {{2048,8000}, {2048,30000}, {2048,60000}, {2048,100000},
    {768,30000}, {768,100000}, {300,30000}, {300,100000}, {1000,30000}, {1000,100000}};
constexpr Shape Extra[] = {{9,9}, {15,97}, {16,2048}, {17,2049}, {100,2100},
    {301,30001}, {767,65539}, {769,30000}, {1001,100000}, {2048,2048},
    {2048,120000}, {4096,4096}, {4096,60000}, {4096,124096}, {2047,100003},
    {1280,94000}, {100,30000}, {100,100000}, {2048,16384}, {2048,24576}, {2048,32000},
    {768,16384}, {1000,16384}, {300,16384}, {4096,16384}, {2048,122048}, {768,120768},
    {1000,121000}, {300,120300}, {100,120100}, {4096,30000}, {4096,24576},
    {4096,32768}, {2048,12288}, {2048,10000}, {768,12288}, {1000,12288},
    {300,12288}, {1280,16384}, {1280,30000}, {1536,16384}, {512,30000}, {512,100000}};
inline string name(int layer, Shape s) {
  return stem(0, layer) + "." + std::to_string(s.rows) + "-" + std::to_string(s.end);
}

inline Words slice(const string& file, size_t begin, size_t n) {
  std::ifstream in(file, std::ios::binary);
  Words r(n);
  REQUIRE(in.seekg(2 * begin));
  REQUIRE(in.read(reinterpret_cast<char*>(r.data()), 2 * n));
  return r;
}

__global__ void probabilities(double* p, int stride, int first, int window) {
  __shared__ double tmp[256];
  const int t = threadIdx.x, hi = first + blockIdx.x / 8 + 1;
  const int lo = window ? max(0, hi - window) : 0;
  double* row = p + blockIdx.x * stride;
  double peak = -INFINITY;
  for (int j = lo + t; j < hi; j += 256) peak = fmax(peak, row[j]);
  tmp[t] = peak;
  __syncthreads();
  for (int offset = 128; offset; offset >>= 1) {
    if (t < offset) tmp[t] = fmax(tmp[t], tmp[t + offset]);
    __syncthreads();
  }
  peak = tmp[0];
  __syncthreads();
  double sum = 0;
  for (int j = t; j < stride; j += 256) {
    const double w = j >= lo && j < hi ? exp(row[j] - peak) : 0.;
    row[j] = w;
    sum += w;
  }
  tmp[t] = sum;
  __syncthreads();
  for (int offset = 128; offset; offset >>= 1) {
    if (t < offset) tmp[t] += tmp[t + offset];
    __syncthreads();
  }
  for (int j = lo + t; j < hi; j += 256) row[j] /= tmp[0];
}

// Work in stripes so the largest case also fits on one card. Always include
// the final query and its right-hand causal boundary in the sanitizer run.
inline void reference_case(int layer, Shape s, bool edges) {
  Device dev(0);
  const auto path = stem(0, layer);
  const int base = layer ? 0 : std::max(0, s.end - s.rows + 1 - 2048);
  const int keys = s.end - base;
  auto upload64 = [&](const char* what, size_t begin, size_t n) {
    auto bits = slice(path + what, begin, n);
    vector<double> data(n);
    for (size_t i = 0; i < n; ++i) data[i] = __half2float(__half(__half_raw{bits[i]}));
    return dev.put(data);
  };
  auto* q = upload64(".q", (s.end - s.rows) * O, s.rows * O);
  auto* k = upload64(".k", base * Head, keys * Head);
  auto* v = upload64(".v", base * Head, keys * Head);
  constexpr int stripe = 64;
  auto* p = static_cast<double*>(dev.alloc(8ull * stripe * 8 * keys));
  auto* out = static_cast<double*>(dev.alloc(8ull * s.rows * O));
  const double scale = Scale / std::sqrt(128.f), one = 1., zero = 0.;
  cublasHandle_t handle{};
  REQUIRE(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
  REQUIRE(cublasSetStream(handle, dev.stream) == CUBLAS_STATUS_SUCCESS);
  for (int r = edges ? s.rows - 1 : 0; r < s.rows; r += stripe) {
    const int m = std::min(stripe, s.rows - r) * 8;
    REQUIRE(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, keys, m, Head, &scale,
                       k, Head, q + r * O, Head, &zero, p, keys) == CUBLAS_STATUS_SUCCESS);
    probabilities<<<m, 256, 0, dev.stream>>>(p, keys, s.end - s.rows + r - base,
                                           layer ? 0 : 2048);
    GPU(cudaGetLastError());
    REQUIRE(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, Head, m, keys, &one,
                       v, Head, p, keys, &zero, out + r * O, Head) == CUBLAS_STATUS_SUCCESS);
  }
  dev.sync();
  REQUIRE(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
  if (edges) return;
  vector<double> ref(s.rows * O);
  GPU(cudaMemcpy(ref.data(), out, ref.size() * sizeof(double), cudaMemcpyDeviceToHost));
  double norm = 0;
  size_t live = 0;
  for (double v : ref) { norm += v * v; live += v != 0; }
  REQUIRE(std::isfinite(norm) && norm > 0 && live);
  std::printf("FP64 %s live %zu/%zu norm %.10g\n", name(layer,s).c_str(), live, ref.size(),
              std::sqrt(norm));
  save(name(layer,s) + ".ref", ref);
}
}  // namespace prompt_test

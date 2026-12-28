// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "mapped_test_buffers.hpp"

namespace draft_test {
using namespace push_test;
using Words = vector<uint16_t>;
constexpr int Taps = 5, K = H * Taps, Shard = H / TP, KV = 1024 / TP;
constexpr int Layers = 5, Parts = 2 * Layers, Guard = 128;
constexpr int FC = 1, Context = 2, Query = 3;
constexpr char Projection[] = "dflash2.fc";
inline string attention(int i, const string& part) {
  return "dflash2.layers." + std::to_string(i) + ".self_attn." + part + "_proj";
}
inline double fp16(uint16_t w) {
  return __half2float(__half(__half_raw{w}));
}

// Decode the original 1cw rows, independently of QPN2 packing and HMMA.
// Products of a half and an E2M1 times E4M3 block are exact in double.
inline vector<double> sums(const Pack& p, const string& name, const Words& input, int n) {
  const int k = int(input.size()) / Rows;
  Raw w(p, name, n, k);
  vector<double> x(input.size()), y(Rows * n);
  std::transform(input.begin(), input.end(), x.begin(), fp16);
  constexpr double mag[] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
  for (int j = 0; j < n; ++j) {
    double dot[Rows]{};
    for (int g = 0; g < k; g += 16) {
      const int s = w.scales[(j * k + g) / 16], e = (s >> 3) & 15;
      const double a = (s & 128 ? -1 : 1) *
          (e ? std::ldexp(1. + (s & 7) / 8., e - 7) : (s & 7) / 512.);
      for (int i = g; i < g + 16; ++i) {
        int code = (w.codes[(j * k + i) / 2] >> (4 * (i & 1))) & 15;
        double v = mag[code & 7] * (code & 8 ? -a : a);
        for (int r = 0; r < Rows; ++r) dot[r] += v * x[r * k + i];
      }
    }
    for (int r = 0; r < Rows; ++r) y[r * n + j] = dot[r] * w.gs;
  }
  return y;
}

inline void compare(const string& name, const Words& got, const vector<double>& ref) {
  REQUIRE(got.size() == ref.size());
  size_t live = 0;
  double err = 0, norm = 0, peak = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    double y = fp16(got[i]), d = y - ref[i];
    REQUIRE(std::isfinite(d));
    live += y != 0;
    norm += ref[i] * ref[i];
    err += d * d;
    peak = std::max(peak, std::abs(d));
  }
  REQUIRE(live && norm > 0);
  std::printf("%s FP64 nonzero %zu/%zu max %.8g relative L2 %.8g\n",
              name.c_str(), live, got.size(), peak, std::sqrt(err / norm));
  // A sanity check on the captured *old* path. Candidate error must be
  // identical at every element, established by comparing the stored bits.
  REQUIRE(std::sqrt(err / norm) < 0.0005);
}

inline void reference(const string& path) {
  for (int which = 0; which < 2; ++which) {
    auto s = std::to_string(which);
    auto y = sums(Pack(path, 0), Projection, read<uint16_t>("0.cat" + s, Rows * K), H);
    compare("fc" + s, read<uint16_t>("0.ctx" + s + ".fc", Rows * H), y);
    save("fc" + s + ".fp64", y);
  }
  for (int rank = 0; rank < TP; ++rank) {
    Pack p(path, rank);
    const auto id = std::to_string(rank) + ".";
    auto ctx = read<uint16_t>(id + "ctx0", Rows * H);
    for (int i = 0; i < Layers; ++i) {
      auto x = read<uint16_t>(id + "conv" + std::to_string(2 * i), Rows * H);
      for (string part : {"q", "k", "v"}) {
        const auto name = attention(i, part);
        if (part != "q") save(id + name + ".ctx", sums(p, name, ctx, KV));
        save(id + name + ".query", sums(p, name, x, part == "q" ? O : KV));
      }
    }
  }
}

inline void addresses() {
  // The disjoint column intervals must cover every code block once.
  vector<uint8_t> seen(H * K / 16);
  for (int rank = 0; rank < TP; ++rank)
    for (int b = 0; b < Shard / 32; ++b)
      for (int t = 0; t < 256; ++t)
        for (int i = 0; i < K / 128; ++i) {
          size_t g = (rank * Shard / 32 + b) * (K / 16) + (t / 32) * (K / 128) + i;
          REQUIRE(!seen.at(g * 32 + t % 32)++);
        }
  REQUIRE(std::count(seen.begin(), seen.end(), 1) == int(seen.size()));
  for (int m = 1; m <= Rows; ++m) {
    vector<unsigned> out(m * H / 8);
    for (int rank = 0; rank < TP; ++rank)
      for (int row = 0; row < m; ++row)
        for (int v = 0; v < Shard / 8; ++v)
          out.at((row * TP + rank) * Shard / 8 + v) = 1 + ((rank * m + row) * Shard / 8 + v);
    for (int y = 0; y < m * H / 8; ++y)
      REQUIRE(out[y] == unsigned(1 + y / (H / 8) * (Shard / 8) +
                y % (Shard / 8) + (y / (Shard / 8) % TP) * m * (Shard / 8)));
  }
  std::printf("%zu weight groups, TP%d, rows 1..8, all addresses covered\n", seen.size(), TP);
}
}  // namespace draft_test

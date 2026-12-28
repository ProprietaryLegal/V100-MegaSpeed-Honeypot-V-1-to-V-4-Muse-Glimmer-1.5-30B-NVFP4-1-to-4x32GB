// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "gqa_round_test.hpp"

namespace gate_test {
using namespace round_test;
constexpr int ends[] = {2000, 30000, 100000};
constexpr int pool = Rows * std::size(ends);
constexpr char gate_name[] = "layers.0.mlp.gate_up_proj";

inline string stem_for(int rank) { return "gate" + std::to_string(rank); }

// Each consecutive block of 24 replays covers every input at every position.
// Different strides make the first 100 tuples distinct for each width >= 2.
inline int source(int step, int row) {
  constexpr int stride[] = {1, 5, 7, 11, 13};
  return (step + row * stride[step / pool]) % pool;
}

inline void addresses() {
  constexpr int passes = 4 / TP;
  static_assert(passes * 78 * 2 * 32 == D);
  vector<uint8_t> weights(2 * D * H / 16);
  for (int block = 2; block < 2 + passes * 78; ++block)
    for (int t = 0; t < 1024; ++t) {
      int tile = (block - 2) * 2 + t / 512;
      int group = (tile + (t / 256 % 2) * (D / 32)) * 416 + (t / 32 % 8) * 52;
      for (int j = 0; j < 52; ++j) REQUIRE(!weights.at((group + j) * 32 + t % 32)++);
    }
  REQUIRE(std::count(weights.begin(), weights.end(), 1) == int(weights.size()));
  for (int m = 1; m <= Rows; ++m) {
    vector<uint8_t> words(m * D), vectors(m * H / 8), visits(m * pool);
    for (int r = 0; r < m; ++r) {
      for (int t = 0; t < 1024; ++t)
        if (t < H / 8) REQUIRE(!vectors.at(r * (H / 8) + t)++);
      for (int step = 0; step < pool; ++step) REQUIRE(!visits.at(r * pool + source(step, r))++);
    }
    for (int b = 2; b < 2 + passes * 78; ++b)
      for (int t = 0; t < 1024; ++t) {
        int tile = (b - 2) * 2 + t / 512, offset = t % 512;
        if (offset < m * 32)
          REQUIRE(!words.at((offset / 32) * D + tile * 32 + offset % 32)++);
      }
    for (const auto& v : {words, vectors, visits})
      REQUIRE(std::count(v.begin(), v.end(), 1) == int(v.size()));
    if (m > 1) {
      vector<bool> seen(pool * pool);
      for (int step = 0; step < 100; ++step) {
        int key = source(step, 0) * pool + source(step, 1);
        REQUIRE(!seen.at(key));
        seen.at(key) = true;
      }
    }
  }
  std::printf("addressed %zu groups, 1 to 8 rows, every position\n", weights.size());
}

inline void compare_fp64(const char* what, int rank, const Words& actual,
                         const vector<double>& expected, int width, double limit) {
  REQUIRE(actual.size() == expected.size() && int(actual.size()) == width * pool);
  double worst = 0, largest = 0;
  int live = 0;
  for (int row = 0; row < pool; ++row) {
    double err = 0, norm = 0;
    int before = live;
    for (int j = 0; j < width; ++j) {
      int i = row * width + j;
      double y = half_value(actual[i]), x = expected[i];
      REQUIRE(std::isfinite(y) && std::isfinite(x));
      norm += x * x;
      err += (y - x) * (y - x);
      largest = std::max(largest, std::abs(y - x));
      live += y != 0;
    }
    REQUIRE(norm > 0 && live > before);
    worst = std::max(worst, std::sqrt(err / norm));
  }
  std::printf("rank %d %s nonzero %d/%zu worst row relative L2 %.8g max abs %.8g\n",
              rank, what, live, actual.size(), worst, largest);
  REQUIRE(worst < limit);
}

// Verify both sides of the FP16 boundary independently. Use the actual
// FP16 input for the dot products so that normalization error is isolated.
inline void reference(const string& path, int rank) {
  const Pack pack(path, rank);
  const auto id = stem_for(rank);
  auto weights = [&](string key) {
    auto bytes = pack.tensor("layers.0." + key + ".weight", H * 2);
    Words w(H);
    std::memcpy(w.data(), bytes.data(), bytes.size());
    return unpack(w);
  };
  auto post = weights("post_attention_layernorm"), pre = weights("pre_feedforward_layernorm");
  auto skip = unpack(read<uint16_t>(id + ".skip", pool * H));
  vector<double> x(pool * H), res(x.size());
  for (int p = 0; p < TP; ++p) {
    auto partial = unpack(read<uint16_t>(stem_for(p) + ".part", x.size()));
    for (size_t i = 0; i < x.size(); ++i) x[i] += partial[i];
  }
  auto round = [](double z) { return double(__half2float(__double2half(z))); };
  for (int i = 0; i < int(x.size()); i += H) {
    double ss = 0;
    for (int j = i; j < i + H; ++j) {
      x[j] = round(x[j]);
      ss += x[j] * x[j];
    }
    double rms = std::sqrt(ss / H + 1.e-8);
    ss = 0;
    for (int j = i; j < i + H; ++j) {
      res[j] = round(skip[j] + round(x[j] * (1. + post[j - i]) / rms));
      ss += res[j] * res[j];
    }
    rms = std::sqrt(ss / H + 1.e-5);
    for (int j = i; j < i + H; ++j) x[j] = res[j] * (1. + pre[j - i]) / rms;
  }
  auto hidden = read<uint16_t>(id + ".norm", x.size());
  compare_fp64("skip", rank, read<uint16_t>(id + ".res", x.size()), res, H, 0.001);
  compare_fp64("input", rank, hidden, x, H, 0.001);
  vector<double> inputs(H * pool), sums(pool * D);
  for (int i = 0; i < H; ++i)
    for (int r = 0; r < pool; ++r) inputs[i * pool + r] = half_value(hidden[r * H + i]);
  const Raw w(pack, gate_name, 2 * D, H);
  constexpr double lut[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
  for (int col = 0; col < 2 * D; ++col) {
    double dot[pool]{};
    for (int pos = 0; pos < H; pos += 16) {
      int s = w.scales[(col * H + pos) / 16], exp = (s >> 3) & 15;
      double scale = (s & 128 ? -1 : 1) *
           (exp ? std::ldexp(1. + (s & 7) / 8., exp - 7) : (s & 7) / 512.);
      for (int i = pos; i < pos + 16; ++i) {
        int q = w.codes[(col * H + i) / 2] >> (4 * (i & 1));
        double weight = lut[q & 7] * (q & 8 ? -scale : scale);
        for (int r = 0; r < pool; ++r) dot[r] += weight * inputs[i * pool + r];
      }
    }
    for (int r = 0; r < pool; ++r) {
      double v = w.gs * dot[r];
      auto& y = sums[r * D + col % D];
      if (col < D) y = v / (1 + std::exp(-v));
      else y *= v;
    }
  }
  compare_fp64("SwiGLU", rank, read<uint16_t>(id + ".mid", sums.size()), sums, D, 0.001);
  save(id + ".fp64", sums);
}
}  // namespace gate_test

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "gqa_round_capture.hpp"
#include <bit>

namespace round_test {
inline double half_value(uint16_t w) { return __half2float(__half(__half_raw{w})); }

inline vector<float> unpack(const Words& bits) {
  vector<float> a(bits.size());
  std::transform(bits.begin(), bits.end(), a.begin(), half_value);
  for (auto v : a) REQUIRE(std::isfinite(v));
  return a;
}

// Independent dot products on the FP16 operands *at the attention boundary*.
// Check the boundary too, including positions and the two NeoX half-vectors.
inline void check_norm(const Words& raw, const uint16_t* got, int heads, int end, bool rope) {
  for (int r = 0; r < Rows * heads; ++r) {
    double x[Head], ss = 0;
    for (int j = 0; j < Head; ++j) {
      x[j] = half_value(raw.at(r * Head + j));
      ss += x[j] * x[j];
    }
    double inv = 1. / std::sqrt(ss / Head + 1.e-5);
    for (int j = 0; j < Head; ++j) {
      double angle = rope ? (end - Rows + r / heads) / std::pow(500000., (j % 64) / 64.) : 0.;
      double ref = inv * (std::cos(angle) * x[j] +
                         (j < 64 ? -1. : 1.) * std::sin(angle) * x[j ^ 64]);
      double diff = std::abs(ref - half_value(got[r * Head + j]));
      REQUIRE(diff <= 0.00049 * std::abs(ref) + 0.000004);
    }
  }
}

inline void reference(int rank, int layer) {
  auto base = stem(rank, layer);
  const auto keys = read<uint16_t>(base + ".k", Length * Head);
  const auto values = read<uint16_t>(base + ".v", Length * Head);
  const auto k = unpack(keys), v = unpack(values);
  for (int end : Stops) {
    auto file = tap(rank, layer, end);
    auto q_bits = read<uint16_t>(file + ".q", Rows * O);
    auto q = unpack(q_bits), g = unpack(read<uint16_t>(file + ".1", Rows * O));
    check_norm(read<uint16_t>(file + ".0", Rows * O), q_bits.data(), QueryHeads, end, layer == 0);
    check_norm(read<uint16_t>(file + ".2", Rows * Head),
               keys.data() + (end - Rows) * Head, 1, end, layer == 0);
    auto raw_v = read<uint16_t>(file + ".3", Rows * Head);
    REQUIRE(std::equal(raw_v.begin(), raw_v.end(), values.begin() + (end - Rows) * Head));
    vector<double> ref(Rows * O);
    double norm = 0.;
    int live = 0;
    for (int h = 0; h < Rows * QueryHeads; ++h) {
      const int hi = end - Rows + h / QueryHeads + 1;
      const int lo = layer ? 0 : std::max(0, hi - 2048);
      vector<double> scores(hi - lo);
      for (int t = lo; t < hi; ++t) {
        double dot = 0.;
        for (int j = 0; j < Head; ++j)
          dot += double(q[h * Head + j]) * k[t * Head + j];
        scores[t - lo] = dot * double(Scale / std::sqrt(128.f));
      }
      const double peak = *std::max_element(scores.begin(), scores.end());
      double denom = 0., acc[Head]{};
      for (int t = lo; t < hi; ++t) {
        const double w = std::exp(scores[t - lo] - peak);
        denom += w;
        for (int j = 0; j < Head; ++j) acc[j] += w * v[t * Head + j];
      }
      REQUIRE(denom >= 1. && std::isfinite(denom));
      for (int j = 0; j < Head; ++j) {
        int at = h * Head + j;
        double y = acc[j] / denom / (1. + std::exp(-double(g[at])));
        ref[at] = y;
        norm += y * y;
        live += y != 0.;
      }
    }
    REQUIRE(norm > 0 && std::isfinite(norm) && live);
    std::printf("FP64 %s nonzero %d/%zu norm %.9g\n", file.c_str(), live, ref.size(), std::sqrt(norm));
    save(file + ".fp64", ref);
  }
}

struct Error {
  double worst{}, sum{}, norm{}, squared{};
  int live{};
  Error(const Words& values, const vector<double>& ref) {
    REQUIRE(!values.empty() && values.size() == ref.size());
    for (size_t j = 0; j < values.size(); ++j) {
      const double y = half_value(values[j]), d = std::abs(y - ref[j]);
      REQUIRE(std::isfinite(d));
      worst = std::max(worst, d);
      sum += d;
      squared += d * d;
      norm += ref[j] * ref[j];
      live += y != 0;
    }
    REQUIRE(live && norm > 0);
  }
  void print(const char* name, size_t n) const {
    std::printf(" %s %d/%zu max %.10g mean %.10g relative_L2 %.7g",
                name, live, n, worst, sum / n, std::sqrt(squared / norm));
  }
};

// Exercise the tile, page, slot and reduction mappings on exact-size buffers
// before a GPU launch. In particular the union of eight windows can need 66
// tiles when the low end and high end are both cut through.
inline void addresses() {
  // Paired QK reads. Check the writer permutation, the original logical
  // fragment coordinates, and each eight-lane shared-memory transaction.
  for (int height : {32, 64}) {
    vector<int> source(height * 16, -1);
    for (int i = 0; i < height * 16; ++i) {
      int row = i / 16;
      int& entry = source.at(i ^ (row % 4) ^ (row / 8 % 2 * 4));
      REQUIRE(entry == -1);
      entry = i;
    }
    for (int warp = 0; warp < 8; ++warp)
      for (int col = 0; col < 16; ++col)
        for (int base = 0; base < 32; base += 8) {
          int banks[8];
          std::fill_n(banks, 8, -1);
          for (int lane = base; lane < base + 8; ++lane) {
            int row = (height == 32 ? lane / 4 % 4 : warp) * 8 + lane % 4 + lane / 16 * 4;
            int index = row * 16 + (col ^ (row & 3) ^ ((row & 8) >> 1));
            REQUIRE(source.at(index) == row * 16 + col);
            int& bank = banks[index % 8];
            REQUIRE(bank == -1 || bank == index);
            bank = index;
          }
        }
  }
  // The low half of a biased, rounded float must encode the signed
  // numerator exactly, including both extrema and a zero vector.
  for (int n = -32767; n <= 32767; ++n) {
    uint16_t packed = uint16_t(std::bit_cast<uint32_t>(12615680.f + n));
    REQUIRE(int(packed) == n + 32768);
    REQUIRE(std::bit_cast<float>(0x4b400000u | packed) - 12615680.f == n);
  }
  size_t keys = 0;
  for (int rows = 1; rows <= 8; ++rows) {
    // Each group of eight heads sees strided rows. No group may read
    // its neighbour's Q or leave a hole in the gated output.
    vector<int> heads(rows * QueryHeads);
    for (int group = 0; group < QueryHeads / 8; ++group)
      for (int h = 0; h < rows * 8; ++h)
        REQUIRE(!heads.at((h / 8) * QueryHeads + group * 8 + h % 8)++);
    REQUIRE(std::count(heads.begin(), heads.end(), 1) == int(heads.size()));
    // The compact global join covers a whole head. ATTN1 splits the
    // same global head over two blocks, each reading half its vectors.
    for (auto [parts, width] : {std::pair{66, 128}, std::pair{160, 64}, std::pair{160, 128}}) {
      // Eight heads per warp. Each lane writes four consecutive values.
      vector<int> partials(rows * 8 * parts * Head / 4);
      vector<int> scales(rows * 8 * parts);
      for (int part = 0; part < parts; ++part)
        for (int warp = 0; warp < rows; ++warp)
          for (int lane = 0; lane < 32; ++lane) {
            for (int h = 0; h < 8; ++h)
              REQUIRE(!partials.at(((8 * warp + h) * parts + part) * 32 + lane)++);
            if (!(lane & 14)) {
              const int row = warp * 8 + (lane >> 4) * 4 + (lane & 1);
              for (int h : {row, row + 2}) REQUIRE(!scales.at(h * parts + part)++);
            }
          }
      REQUIRE(std::count(scales.begin(), scales.end(), 1) == int(scales.size()));
      for (int block = 0; block < rows * 8 * (Head / width); ++block)
        for (int t = 0; t < 256; ++t) {
          int h = block / (Head / width), d = block % (Head / width) * width;
          for (int p = t / (width / 4); p < parts; p += 256 * 4 / width) {
            int i = (h * parts + p) * 32 + d / 4 + t % (width / 4);
            REQUIRE(partials.at(i)-- == 1);
          }
        }
      REQUIRE(std::count(partials.begin(), partials.end(), 0) == int(partials.size()));
    }
    vector<int> cover(rows * O);
    for (int w = 0; w < rows * (QueryHeads / 8); ++w)
      for (int l = 0; l < 32; ++l)
        for (int r : {0, 2})
          for (int c : {0, 1, 4, 5})
            for (int d = 0; d < Head; d += 32) {
              int h = w * 8 + (l >> 4) * 4 + (l & 1) + r;
              int x = d + (l / 4 % 4) * 8 + (l & 2) + c;
              REQUIRE(!cover.at(h * Head + x)++);
            }
    REQUIRE(std::count(cover.begin(), cover.end(), 1) == rows * O);
    for (int end : {100, 2000, 2048, 2049, 2055, 6161, 6176, 30000, 60000, 65539, 100000, Length})
      for (int window : {0, 2048}) {
        const int count = window ? 66 : 160;
        const int pages = window ? RingPages : (end + 15) / 16;
        const int prefix = end - rows;
        const int first = window ? std::max(0, prefix + 1 - window) : 0;
        vector<int> hits(pages * Block);
        for (int b = 0; b < count; ++b) {
          int start = first / 32;
          int tile = start + (b + count - start % count) % count;
          for (; tile * 32 < end; tile += count)
            for (int p = tile * 32; p < std::min(end, tile * 32 + 32); ++p) {
              if (p < first) continue;
              int addr = p / Block % pages * Block + p % Block;
              REQUIRE(!hits.at(addr)++);
              if (p >= prefix) REQUIRE(p - prefix < rows);
              ++keys;
            }
        }
        REQUIRE(std::count(hits.begin(), hits.end(), 1) == end - first);
      }
  }
  std::printf("covered %zu key slots, all row counts and fragment coordinates\n", keys);
}
}  // namespace round_test

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "draft_reference.hpp"

namespace head_test {
using namespace push_test;
using draft_test::fp16;
using draft_test::Words;
constexpr int N = 50560, V = 202048, K = 7, Top = 16;
constexpr int Shards = 4, PerRank = Shards / TP;
// Tables and exact products use the same word boundaries for both layouts.
inline Pack partition(const string& path, int shard) {
  Pack p(path, shard / PerRank);
  for (auto& [name, entry] : p.index) {
    if (name == "dflash2.candidate_selector.hidden_projection.weight") continue;
    REQUIRE(entry.bytes % PerRank == 0);
    entry.bytes /= PerRank;
    entry.offset += shard % PerRank * entry.bytes;
  }
  return p;
}
constexpr float Mult = 0.19611613f;
struct Record {
  int32_t anchor, draft[K], verify[K + 1], ids[K][Top];
  float scores[K][Top];
  uint16_t projected[K][256], input[K][H];
};
static_assert(sizeof(Record) == 97728);

struct Basis {
  int d;
  Words a;
  std::ifstream in;
  explicit Basis(const string& path) : in(path, std::ios::binary) {
    int h[32];
    REQUIRE(in.read((char*)h, sizeof(h)));
    d = h[1];
    REQUIRE(h[0] == 0x3148474d && h[2] == H && h[3] == N * PerRank && h[4] == V && h[5] == TP);
    REQUIRE(d > 0 && d <= 2560 && d % 128 == 0);
    a.resize(d * H);
    REQUIRE(in.read((char*)a.data(), 2 * a.size()));
  }
};

inline vector<Record> records(const string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  REQUIRE(size > 0 && size % sizeof(Record) == 0);
  vector<Record> rows(size / sizeof(Record));
  REQUIRE(in.seekg(0).read((char*)rows.data(), size));
  return rows;
}

inline void reference(const string& path, const string& file, const Record& r) {
  Basis basis(file);
  double err = 0, norm = 0;
  int count = 0;
  Words x(Rows * H);
  std::memcpy(x.data(), r.input, sizeof(r.input));
  std::copy_n(x.data(), H, x.data() + K * H);
  for (int rank = 0; rank < Shards; ++rank) {
    auto y = draft_test::sums(partition(path, rank), "lm_head", x, N);
    for (auto& v : y) v *= Mult;
    for (int row = 0; row < K; ++row)
      for (int t = 0; t < Top; ++t) {
        const int id = r.ids[row][t];
        REQUIRE(id >= 0 && id < V);
        if (id / N != rank) continue;
        double want = y[row * N + id % N], delta = want - r.scores[row][t];
        norm += want * want;
        err += delta * delta;
        ++count;
      }
    save("original." + std::to_string(rank), y);
  }
  std::printf("Captured full head vs independent FP64 %d scores relL2 %.8g\n",
              count, std::sqrt(err / norm));
  REQUIRE(count == K * Top && norm > 0 && std::sqrt(err / norm) < .0006);
  vector<double> y(K * basis.d);
  for (int row = 0; row < K; ++row)
    for (int j = 0; j < basis.d; ++j)
      for (int i = 0; i < H; ++i)
        y[row * basis.d + j] += fp16(r.input[row][i]) * fp16(basis.a[j * H + i]);
  save(file + ".ref", y);
}

inline void addresses() {
  for (int base : {0, 3 * N}) {
    int live = std::min(N, V - base);
    vector<int> used(live);
    for (int block = 0; block < 32; ++block)
      for (int t = 0; t < 256; ++t)
        for (int i = t * 32 + block; i < live; i += 8192)
          REQUIRE(++used.at(i) == 1);
    REQUIRE(std::count(used.begin(), used.end(), 1) == live);
  }
  vector<int> covered(H / 16);
  for (int part = 0; part < 8; ++part)
    for (int i = 0; i < 52; ++i)
      REQUIRE(++covered.at(part * 52 + i) == 1);
  REQUIRE(std::count(covered.begin(), covered.end(), 1) == H / 16);
  std::printf("address coverage %d groups, %d words and padded tail\n", H / 16, V);
}
}  // namespace head_test

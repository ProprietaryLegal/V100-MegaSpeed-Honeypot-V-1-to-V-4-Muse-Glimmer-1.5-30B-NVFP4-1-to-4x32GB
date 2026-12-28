// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// External tests use the same token stream and rank TSVs as test_gqa_round.
// Run capture PACK on four ranks, then reference and stock separately from
// check and laps. The default CTest exercises the layout on the host.
#include "gqa_round_test.hpp"
#include "prompt_reference.cuh"
#include <random>

namespace prompt_test {
constexpr int Work = (256 << 20) - 2 * H * (2304 + O);

void layout() {
  // In each group of eight, the probability store exchanges bits 1 and 2.
  // Its V fragment must visit the same logical row and undo the bank XOR.
  vector<int> p(128 * 32, -1);
  for (int t = 0; t < 256; ++t) {
    const int lane = t % 32;
    for (int r = 0; r < 4; ++r) {
      const int row = t / 32 * 8 + lane / 16 * 4 + lane % 2 + r / 2 * 64 + r % 2 * 2;
      for (int j = 0; j < 4; ++j) {
        const int group = lane / 4 % 4 * 8;
        int& cell = p.at(row * 32 + group + (lane & 2) * 2 + j);
        REQUIRE(cell == -1);
        cell = group + (lane & 2) + j + (j & 2);
      }
    }
  }
  for (int i = 0; i < 32; i += 4) {
    for (int lane = 0; lane < 32; ++lane) {
      const int r = (i & ~4) + ((i & 4) >> 1) + (lane & 1) + (lane & 2) * 2;
      const int col = 2 * (lane / 4 % 4) + lane / 16;
      const int vc = col ^ (lane & 1) ^ ((lane & 2) << 1);
      REQUIRE(r < 32 && (vc ^ (r & 1) ^ (r & 4)) == col);
      for (int j = 0; j < 128; ++j) REQUIRE(p.at(j * 32 + i + lane % 4) == r);
    }
  }
  int n = 0;
  for (Shape s : Extra) {
    REQUIRE(size_t(130) * 4 * 8 * s.rows * 8 <= Work);
    vector<int> reads(s.end);
    for (int part = 0; part < 8; ++part) {
      for (int tile = 96 * part; tile < s.end; tile += 96 * 8) {
        for (int page = 0; page < 6; ++page) {
          for (int tid = 0; tid < 256; ++tid) {
            int pos = tile + 16 * page + tid / 16;
            if (pos < s.end) ++reads.at(pos);
          }
        }
      }
    }
    REQUIRE(std::count(reads.begin(), reads.end(), 16) == s.end);
    for (int tile = 0; tile < s.rows; tile += 16) {
      vector<int> counts(std::min(16, s.rows - tile) * O);
      for (int tid = 0; tid < 256; ++tid) {
        const int lane = tid % 32;
        for (int r = 0; r < 4; ++r) {
          int row = tid / 32 * 8 + lane / 16 * 4 + lane % 2 + r / 2 * 64 + r % 2 * 2;
          if (tile + row / 8 >= s.rows) continue;
          for (int half = 0; half < 2; ++half) {
            int col = half * 64 + lane / 4 % 4 * 16 + (lane & 2);
            for (int j = 0; j < 8; ++j) ++counts.at(row * Head + col + 4 * (j / 2) + j % 2);
          }
        }
      }
      REQUIRE(std::all_of(counts.begin(), counts.end(), [](int v) { return v == 1; }));
      n += counts.size();
    }
  }
  std::printf("CPU checked %d output coordinates\n", n);
}

struct Input {
  Device& dev;
  int layer;
  Shape s;
  int pages;
  EndMapping q, gate, k, v, table, length, starts;
  Guarded out;
  Guarded& work;
  OnecatPagedAttnDesc a;
  vector<int> index;
  Input(Device& d, Guarded& w, int l, Shape sh, bool shuffle = true)
      : dev(d), layer(l), s(sh), pages((s.end + Block - 1) / Block),
        q(2 * s.rows * O), gate(2 * s.rows * O), k(2 * pages * Block * Head),
        v(2 * pages * Block * Head), table(pages * 4), length(4), starts(8),
        out(s.rows * O), work(w), index(pages) {
    REQUIRE(s.end <= Length && s.rows <= s.end && s.rows > 8);
    std::iota(index.begin(), index.end(), 0);
    if (shuffle) {
      std::mt19937 order(s.end);
      std::shuffle(index.begin(), index.end(), order);
    }
    auto path = stem(0, layer);
    auto put = [&](void* dst, const auto& data) {
      GPU(cudaMemcpyAsync(dst, data.data(), data.size() * sizeof(data[0]),
                          cudaMemcpyHostToDevice, d.stream));
      d.sync();
    };
    put(q.data, slice(path + ".q", (s.end - s.rows) * O, s.rows * O));
    put(gate.data, slice(path + ".gate", (s.end - s.rows) * O, s.rows * O));
    for (bool key : {true, false}) {
      auto logical = slice(path + (key ? ".k" : ".v"), 0, s.end * Head);
      Words physical(pages * Block * Head, Poison);
      for (int i = 0; i < s.end; ++i)
        std::copy_n(logical.data() + i * Head, Head,
                    &physical.at((index.at(i / Block) * Block + i % Block) * Head));
      put(key ? k.data : v.data, physical);
    }
    put(table.data, index);
    put(length.data, vector<int>{s.end});
    put(starts.data, vector<int>{0, s.rows});
    a = {q.data, k.data, v.data, nullptr, nullptr, reinterpret_cast<int*>(table.data),
         reinterpret_cast<int*>(length.data), reinterpret_cast<int*>(starts.data),
         out.data, w.data, size_t(w.words) * 2, 1, s.rows, s.rows, s.end, pages, 8, 1, Head,
         Block, layer ? 0 : 2048, Scale / std::sqrt(128.f), ONECAT_KV_FP16, true};
  }
  void run(int arm, bool gated) {
    OP(onecat_mg_arm_set(arm));
    if (gated) OP(onecat_paged_attention_gated_fp16(dev.sess, &a, gate.data, dev.st));
    else OP(onecat_paged_attention(dev.sess, &a, dev.st));
  }
  Words result() {
    auto y = dev.back(out.data, s.rows * O);
    out.inspect(dev);
    work.inspect(dev);
    REQUIRE(std::none_of(y.begin(), y.end(), [](uint16_t w) {return (w & 0x7c00) == 0x7c00;}));
    return y;
  }
  Words once(int arm, bool gated = false) {
    GPU(cudaMemsetAsync(out.data, 0xff, 2 * out.words, dev.stream));
    run(arm, gated);
    return result();
  }
  void check(bool stock) {
    auto ref = read<double>(name(layer, s) + ".ref", s.rows * O);
    for (bool gated : {false, true}) {
      if (gated) {
        auto gates = slice(stem(0, layer) + ".gate", (s.end - s.rows) * O, s.rows * O);
        for (size_t j = 0; j < ref.size(); ++j) ref[j] /= 1. + std::exp(-half_value(gates[j]));
      }
      auto old = once(0, gated);
      Error before(old, ref);
      REQUIRE(before.squared < 1.e-4 * before.norm);
      std::printf("%s %s", name(layer, s).c_str(), gated ? "gate" : "raw");
      before.print("old", ref.size());
      if (stock) { std::puts(""); continue; }
      auto now = once(1, gated);
      Error after(now, ref);
      after.print("new", ref.size());
      std::printf(" changed %d\n", std::inner_product(old.begin(), old.end(), now.begin(),
                  0, std::plus<int>(), std::not_equal_to<uint16_t>()));
      if (layer == 3 && s.rows == 2048 && s.end == 60000) REQUIRE(old != now);
      REQUIRE(after.worst <= before.worst && after.sum <= before.sum);
    }
  }
};

// Use exactly the same absolute query, keys and gates when its position
// changes. Later rows are not visible to it, even in the same 96-key tile.
void placement(Device& d, Guarded& w, int layer, int arm, int width = 2048) {
  Shape full{width, 100000};
  auto expected = Input(d, w, layer, full).once(arm);
  int n = 0;
  for (int rows : {300, 768, 1000, 2048}) {
    for (int offset : {0, 1, 15, 64, 299}) {
      if (offset + rows > full.rows) continue;
      auto y = Input(d, w, layer, {rows, full.end - full.rows + offset + rows}, false).once(arm);
      const auto diff = std::inner_product(y.begin(), y.end(), expected.begin() + offset * O,
                                 0, std::plus<int>(), std::not_equal_to<uint16_t>());
      std::printf("placement layer %d width %d offset %d changed %d/%zu\n",
                  layer, rows, offset, diff, y.size());
      REQUIRE(!diff);
      n += y.size();
    }
  }
  REQUIRE(n > 0);
  std::printf("placement words %d\n", n);
}

// Keep three absolute queries in place while their neighbours change.
// Replay a recorded graph after replacing the input, then compare every
// word with an ordinary launch on that same changed input.
void neighbours(Device& d, Guarded& w, int layer) {
  Input x(d, w, layer, {768, 30000});
  const auto before = x.once(1, true);
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
  x.run(1, true);
  GPU(cudaStreamEndCapture(d.stream, &graph));
  GPU(cudaGraphInstantiate(&exec, graph, 0));
  auto q = d.back(x.q.data, before.size());
  auto changed = slice(stem(0, layer) + ".q", 0, before.size());
  for (int row : {0, 383, 767})
    std::copy_n(q.begin() + row * O, O, changed.begin() + row * O);
  GPU(cudaMemcpyAsync(x.q.data, changed.data(), 2 * changed.size(),
                      cudaMemcpyHostToDevice, d.stream));
  const auto after = x.once(1, true);
  REQUIRE(before != after);
  for (int row : {0, 383, 767})
    REQUIRE(std::equal(before.begin() + row * O, before.begin() + (row + 1) * O,
                       after.begin() + row * O));
  for (int i = 0; i < 20; ++i) {
    GPU(cudaMemsetAsync(x.out.data, 0xff, 2 * x.out.words, d.stream));
    GPU(cudaGraphLaunch(exec, d.stream));
    REQUIRE(x.result() == after);
  }
  GPU(cudaGraphExecDestroy(exec));
  GPU(cudaGraphDestroy(graph));
  std::printf("neighbours layer %d held 3 rows, 20 graph replays matched\n", layer);
}
}  // namespace prompt_test

#include "prompt_timing.hpp"

int main(int argc, char** argv) {
  using namespace prompt_test;
  setbuf(stdout, nullptr);
  if (argc == 1) { layout(); return 0; }
  string mode = argv[1];
  if (mode == "capture" && argc == 3) { capture(argv[2], true); return 0; }
  if (mode == "reference" || mode == "reference-edges") {
    if (mode == "reference-edges") {
      for (Shape s : {Shape{9, 9}, Shape{4096, 124096}}) reference_case(3, s, true);
      return 0;
    }
    for (int layer : {0, 3}) {
      for (Shape s : Timed) reference_case(layer, s, false);
      for (Shape s : Extra) reference_case(layer, s, false);
    }
    return 0;
  }
  Device dev(0);
  Guarded work(Work / 2);
  if ((mode == "layer" || mode == "control") && argc == 3) {
    Input x(dev, work, 3, {2048, 60000}, false);
    laps(x, argv[2], mode == "control");
  } else if (mode == "laps" && argc >= 5 && argc % 2 == 1) {
    for (int j = 3; j < argc; j += 2) {
      Input x(dev, work, std::stoi(argv[2]), {std::stoi(argv[j]), std::stoi(argv[j+1])}, false);
      laps(x, nullptr, false);
    }
  } else if (mode == "stock" || mode == "check") {
    for (int layer : {0, 3}) {
      for (Shape s : Timed) Input(dev, work, layer, s).check(mode == "stock");
      for (Shape s : Extra) Input(dev, work, layer, s).check(mode == "stock");
    }
  } else if (mode == "placement") {
    for (int layer : {3, 0}) placement(dev, work, layer, 1);
  } else if (mode == "selected") {
    for (int width : {2048, 4096}) placement(dev, work, 3, 1, width);
    for (int layer : {3, 0}) neighbours(dev, work, layer);
  } else if (mode == "tiny") {
    // Only the unrestricted diagnostic build can exercise the fast kernel
    // at this size. Do not count racecheck if it reached the stock kernel.
    Input x(dev, work, 3, {9, 769});
    const char* symbol{};
    GPU(cudaFuncGetName(&symbol, identify(x, 1)));
    REQUIRE(string(symbol).find("fa2_prefill_d128_kernel_global") != string::npos);
  } else if (mode == "off" || mode == "on" || mode == "ab") {
    auto verify = [&](int layer, Shape shape, bool eligible) {
      Input x(dev, work, layer, shape);
      for (int arm : {0, 1}) {
        const char* symbol{};
        GPU(cudaFuncGetName(&symbol, identify(x, arm)));
        const bool expected = eligible && (mode == "on" || (mode == "ab" && arm == 1));
        REQUIRE((string(symbol).find("fa2_prefill_d128_kernel_global") != string::npos) == expected);
      }
      if (!eligible || mode != "ab") REQUIRE(x.once(0, true) == x.once(1, true));
    };
    for (auto s : Timed) verify(3, s, s.end != 8000);
    verify(3, {300, 16384}, true);
    verify(3, {768, 12288}, false);
    verify(3, {1536, 16384}, false);
    verify(3, {4096, 124096}, true);
    verify(3, {4096, 16384}, false);
    verify(3, {300, 120300}, false);
    verify(3, {512, 100000}, false);
    verify(3, {100, 30000}, false);
    verify(0, {2048, 60000}, false);
    verify(0, {768, 100000}, false);
  } else if (mode == "edges" || mode == "fault") {
    for (Shape s : {Shape{300, 16384}, Shape{4096, 124096}}) {
      Guarded exact(8 * 8 * 130 * s.rows * 2);
      Input(dev, exact, 3, s).once(1);
    }
    if (mode == "fault") {
      Input(dev, work, 3, {300, 30000}).check(false);
    } else {
      for (int layer : {0, 3}) Input(dev, work, layer, {9, 9}).once(1);
      Input(dev, work, 0, {4096, 124096}).once(1);
    }
  } else fail("unknown mode");
  return 0;
}

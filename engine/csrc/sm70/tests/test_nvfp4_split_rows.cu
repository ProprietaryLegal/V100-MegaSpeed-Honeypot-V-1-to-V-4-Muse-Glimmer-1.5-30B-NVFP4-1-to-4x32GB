// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// CTest checks the address space. For live checks, in a capture directory
// from gqa_round_capture.hpp run "reference PACK" on the CPU, then run
// "edges PACK" under memcheck and "check PACK" with the switch set to ab.
#include "mapped_test_buffers.hpp"

namespace {
using namespace push_test;
using Words = vector<uint16_t>;
constexpr int N = 2304, Samples = 32, Guard = 128;
constexpr int Width[] = {O, O, 128, 128};
constexpr int Context[] = {100, 2000, 30000, 100000};
constexpr int First = 9, Last = 16;
constexpr uint16_t Poison = 0xffff;

void addresses() {
  vector<uint8_t> weights(N * H / 16);
  for (int tile = 0; tile < N / 32; ++tile)
    for (int t = 0; t < 512; ++t)
      for (int g = 0; g < 26; ++g)
        REQUIRE(!weights.at(((tile * 416 + t / 32 * 26 + g) * 32) + t % 32)++);
  REQUIRE(std::count(weights.begin(), weights.end(), 1) == int(weights.size()));
  for (int m = First; m <= Last; ++m) {
    vector<uint8_t> input(m * H / 8), out(m * N);
    for (int t = 0; t < 512; ++t) {
      for (int half = 0; half < 2; ++half) {
        const int r = (t & 3) + (t & 16) / 4 + half * 8;
        const int safe = r < m ? r : 0;
        for (int j = 0; j < 52; ++j) {
          int piece = (t / 32) * 52 + j;
          input.at((piece / 2 * m + safe) * 2 + piece % 2) = 1;
        }
      }
      if (t / 32 >= m) continue;
      int offset = 0;
      for (int w : Width) {
        for (int tile = 0; tile < w; tile += 32)
          REQUIRE(!out.at(offset + t / 32 * w + tile + t % 32)++);
        offset += m * w;
      }
    }
    for (const auto& x : {input, out})
      REQUIRE(std::count(x.begin(), x.end(), 1) == int(x.size()));
  }
  std::printf("covered %zu weight groups, both tiles and all four destinations\n",
              weights.size());
}

double value(uint16_t bits) { return __half2float(__half(__half_raw{bits})); }

struct Sample {
  string id, name;
  Words input, single;
  Sample(int rank, int layer)
      : id(std::to_string(rank) + "." + std::to_string(layer)),
        name("layers." + std::to_string(layer) + ".self_attn.qkvg_proj"),
        single(Samples * N) {
    for (int ctx : Context) {
      string prefix = id + "." + std::to_string(ctx) + ".";
      auto a = read<uint16_t>(prefix + "h", Rows * H);
      int base = int(input.size()) / H;
      input.insert(input.end(), a.begin(), a.end());
      int col = 0;
      for (int i = 0; i < 4; ++i) {
        auto y = read<uint16_t>(prefix + std::to_string(i), Rows * Width[i]);
        for (int r = 0; r < Rows; ++r)
          std::copy_n(y.data() + r * Width[i], Width[i], single.data() + (base + r) * N + col);
        col += Width[i];
      }
    }
    REQUIRE(input.size() == Samples * H);
  }
};

// Independent row-major 1cw decoding. No QPN2, MMA or device scale conversion.
void reference(const Sample& s, const Pack& p) {
  const Raw w(p, s.name, N, H);
  constexpr double levels[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
  vector<double> a(Samples * H), ref(Samples * N);
  for (int i = 0; i < H; ++i)
    for (int r = 0; r < Samples; ++r)
      a[i * Samples + r] = value(s.input[r * H + i]);
  double err = 0, norm = 0;
  int live = 0;
  for (int col = 0; col < N; ++col) {
    double dot[Samples]{}, mag[Samples]{};
    for (int i = 0; i < H; ++i) {
      int j = col * H + i, scale = w.scales[j / 16], e = scale >> 3 & 15;
      double factor = e ? std::ldexp(1. + (scale & 7) / 8., e - 7) : (scale & 7) / 512.;
      int code = w.codes[j / 2] >> (4 * (i & 1));
      double weight = factor * levels[code & 7] * ((code & 8) == (scale & 128) / 16 ? 1 : -1);
      for (int r = 0; r < Samples; ++r) {
        double v = a[i * Samples + r] * weight;
        dot[r] += v;
        mag[r] += std::abs(v);
      }
    }
    for (int r = 0; r < Samples; ++r) {
      int idx = r * N + col;
      double x = ref[idx] = dot[r] * w.gs, y = value(s.single[idx]);
      REQUIRE(std::isfinite(x) && std::isfinite(y));
      REQUIRE(std::abs(y - x) <= 4.91e-4 * std::abs(x) + 4.8e-7 * mag[r] * w.gs + 3.e-8);
      norm += x * x;
      err += (x - y) * (x - y);
      live += y != 0;
    }
  }
  REQUIRE(norm > 0 && live > 0);
  std::printf("%s nonzero %d/%zu single relative L2 %.10g\n", s.id.c_str(), live,
              ref.size(), std::sqrt(err / norm));
  save(s.id + ".split64", ref);
}

struct Output {
  int size;
  EndMapping mapping;
  explicit Output(int words) : size(words), mapping(2 * (size + 2 * Guard)) {}
  void* data() { return mapping.data + 2 * Guard; }
  void clear(cudaStream_t st) {
    GPU(cudaMemsetAsync(mapping.data, 0xff, 2 * (size + 2 * Guard), st));
  }
  Words get(const Device& dev) const {
    auto w = dev.back(mapping.data, size + 2 * Guard);
    for (int i = 0; i < Guard; ++i)
      REQUIRE(w[i] == Poison && w[Guard + size + i] == Poison);
    return Words(w.begin() + Guard, w.end() - Guard);
  }
};

struct Error {
  double norm{}, stock{}, single{};
  size_t count{}, changed{};
  void add(double ref, uint16_t a, uint16_t b) {
    const double x = value(a), y = value(b);
    REQUIRE(std::isfinite(x) && std::isfinite(y) && std::isfinite(ref));
    norm += ref * ref;
    stock += (ref - x) * (ref - x);
    single += (ref - y) * (ref - y);
    changed += a != b;
    ++count;
  }
  void report() const {
    REQUIRE(count && norm > 0);
    std::printf("%zu values, %zu differ, relative L2 old %.12g single %.12g\n",
                count, changed, std::sqrt(stock / norm), std::sqrt(single / norm));
  }
};

struct Trial {
  const Device& dev;
  const Weight& w;
  int m;
  EndMapping a, k16;
  Output out[4];
  cudaGraphExec_t exec[2]{};
  Trial(const Device& d, const Weight& weight, int rows)
      : dev(d), w(weight), m(rows), a(2 * H * m), k16(2 * H * m),
        out{Output(m * O), Output(m * O), Output(m * 128), Output(m * 128)} {}
  ~Trial() {
    for (auto graph : exec)
      if (graph) GPU(cudaGraphExecDestroy(graph));
  }

  void stage(const Sample& s, int shift) {
    Words x(m * H), packed(m * H);
    for (int r = 0; r < m; ++r) {
      const auto* row = s.input.data() + ((r + shift) % Samples) * H;
      std::copy_n(row, H, x.data() + r * H);
      for (int j = 0; j < H / 16; ++j)
        std::copy_n(row + 16 * j, 16, packed.data() + (j * m + r) * 16);
    }
    GPU(cudaMemcpyAsync(a.data, x.data(), x.size() * 2, cudaMemcpyHostToDevice, dev.stream));
    GPU(cudaMemcpyAsync(k16.data, packed.data(), packed.size() * 2,
                        cudaMemcpyHostToDevice, dev.stream));
    dev.sync();
  }

  void record(int arm, bool packed, bool expect_selected) {
    OP(onecat_mg_arm_set(arm));
    cudaGraph_t graph{};
    GPU(cudaStreamBeginCapture(dev.stream, cudaStreamCaptureModeThreadLocal));
    OnecatNvfp4Qpn2Split4Desc split{
        packed ? nullptr : a.data, packed ? k16.data : nullptr, w.codes, w.scales,
        w.gs, out[0].data(), out[1].data(), out[2].data(), out[3].data(),
        O, O, 128, 128, packed ? nullptr : k16.data, size_t(m * H * 2), m, H};
    OP(onecat_nvfp4_gemm_qpn2_split4(dev.sess, &split, dev.st));
    GPU(cudaStreamEndCapture(dev.stream, &graph));
    size_t n{};
    GPU(cudaGraphGetNodes(graph, nullptr, &n));
    REQUIRE(n > 0);
    vector<cudaGraphNode_t> nodes(n);
    GPU(cudaGraphGetNodes(graph, nodes.data(), &n));
    int selected = 0;
    for (auto node : nodes) {
      cudaKernelNodeParams p{};
      GPU(cudaGraphKernelNodeGetParams(node, &p));
      const char* name{};
      GPU(cudaFuncGetName(&name, p.func));
      if (string(name).find("nvfp4_split_rows") == string::npos) continue;
      cudaFuncAttributes attr{};
      int resident{};
      GPU(cudaFuncGetAttributes(&attr, p.func));
      GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &resident, p.func, p.blockDim.x, p.sharedMemBytes));
      REQUIRE(!attr.localSizeBytes && attr.numRegs <= 128 && resident > 0);
      std::printf("selected m=%d grid=%u block=%u regs=%d smem=%zu resident=%d\n",
                  m, p.gridDim.x, p.blockDim.x, attr.numRegs, attr.sharedSizeBytes, resident);
      ++selected;
    }
    REQUIRE(selected == int(expect_selected));
    GPU(cudaGraphInstantiate(&exec[arm], graph, 0));
    GPU(cudaGraphDestroy(graph));
    GPU(cudaGraphUpload(exec[arm], dev.stream));
    dev.sync();
  }

  Words run(int arm) {
    for (auto& y : out) y.clear(dev.stream);
    GPU(cudaGraphLaunch(exec[arm], dev.stream));
    Words result(m * N);
    int col = 0;
    for (int i = 0; i < 4; ++i) {
      auto y = out[i].get(dev);
      for (int r = 0; r < m; ++r)
        std::copy_n(y.data() + r * Width[i], Width[i], result.data() + r * N + col);
      col += Width[i];
    }
    return result;
  }
};

void exercise(const Sample& s, Device& d, const Weight& w, const string& mode,
              Error& error) {
  auto ref = read<double>(s.id + ".split64", Samples * N);
  const bool quick = mode == "edges";
  const bool control = mode == "stock";
  for (int m = 1; m <= Last + 1; ++m) {
    bool eligible = m >= First && m <= Last;
    if (quick && m != First && m != Last) continue;
    if (!eligible && m != 1 && m != 8 && m != Last + 1) continue;
    for (bool packed : {true, false}) {
      if (packed && m < First) continue;
      Trial test(d, w, m);
      test.record(0, packed, false);
      test.record(1, packed, eligible && !control);
      const int changes = quick ? 1 : Samples;
      const int repeats = quick || control || !eligible ? 0 : 20;
      for (int i = 0; i < changes + repeats; ++i) {
        const int shift = i < changes ? i : 0;
        test.stage(s, shift);
        Words stock = test.run(0);
        Words candidate = test.run(1);
        if (!eligible || control) REQUIRE(candidate == stock);
        for (int j = 0; j < m * N; ++j) {
          int at = (shift * N + j) % (Samples * N);
          if (eligible && i < changes) error.add(ref[at], stock[j], s.single[at]);
          if ((eligible && !control) || m <= 8) {
            if (candidate[j] != s.single[at]) {
              std::fprintf(stderr, "m=%d pos=%d shift=%d col=%d got=%04x single=%04x\n",
                           m, j / N, shift, j % N, candidate[j], s.single[at]);
              fail("different from single row");
            }
          }
        }
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  addresses();
  if (argc == 1) return 0;
  REQUIRE(argc == 3);
  const string mode = argv[1];
  REQUIRE(mode == "reference" || mode == "stock" || mode == "check" || mode == "edges");
  Error total;
  for (int rank = 0; rank < (mode == "edges" ? 1 : TP); ++rank) {
    const Pack pack(argv[2], rank);
    for (int layer : {0, 3}) {
      const Sample sample(rank, layer);
      if (mode == "reference") {
        reference(sample, pack);
        continue;
      }
      Device dev(0);
      EndMapping code(N * H / 2), scales(N * H / 16);
      Weight weight(dev, pack, sample.name, N, H, code.data, scales.data);
      exercise(sample, dev, weight, mode, total);
      std::printf("checked %s\n", sample.id.c_str());
      if (mode == "edges") break;
    }
  }
  if (mode != "reference") {
    total.report();
    if (mode == "check") REQUIRE(total.single <= total.stock);
  }
}

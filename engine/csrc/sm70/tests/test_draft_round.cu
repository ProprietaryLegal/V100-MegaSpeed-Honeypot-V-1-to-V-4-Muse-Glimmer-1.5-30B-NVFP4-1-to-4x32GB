// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// CTest: exact-size address walk. Real tests: draft_taps.cpp, rank*.tsv
// (see nvfp4_ahead_fixture.hpp), then reference PACK on the CPU before
// edges/check/laps PACK on two or four ranks with eager module loading.
#include "draft_reference.hpp"
#include <dlfcn.h>
#include <thread>

namespace draft_test {
template<class F> F symbol(const char* name) {
  auto f = reinterpret_cast<F>(dlsym(RTLD_DEFAULT, name));
  if (!f) fail(dlerror());
  return f;
}
using Gather = OnecatStatus (*)(OnecatComm, const OnecatNvfp4Qpn2ExDesc*, OnecatStream);
using Many = OnecatStatus (*)(const OnecatNvfp4Qpn2ExDesc*, int, OnecatStream);

struct Target {
  int words;
  EndMapping memory;
  uint16_t* data;
  explicit Target(int n) : words(n), memory(2 * (n + Guard * 2)),
      data(reinterpret_cast<uint16_t*>(memory.data) + Guard) {}
  void clear(Device& dev) {
    GPU(cudaMemsetAsync(memory.data, 0xff, 2 * (words + Guard * 2), dev.stream));
  }
  Words get(Device& dev) const {
    auto x = dev.back(memory.data, words + Guard * 2);
    for (int i = 0; i < Guard; ++i)
      REQUIRE(x[i] == 0xffff && x[Guard + words + i] == 0xffff);
    return Words(x.begin() + Guard, x.end() - Guard);
  }
  void check(Device& dev, const Words& want, const string& which) const {
    const auto got = get(dev);
    REQUIRE(got.size() == want.size());
    for (int i = 0; i < words; ++i)
      if (got[i] != want[i]) {
        std::fprintf(stderr, "%s rank %d word %d got %04x want %04x\n",
                     which.c_str(), dev.id, i, got[i], want[i]);
        fail("bits differ");
      }
  }
};

struct Matrix {
  EndMapping codes, scales;
  Weight w;
  Matrix(Device& d, const Pack& p, const string& name, int n, int k)
      : codes(n * k / 2), scales(n * k / 16), w(d, p, name, n, k, codes.data, scales.data) {}
  OnecatNvfp4Qpn2ExDesc desc(int m, const void* x, void* y) const {
    return {x, nullptr, w.codes, w.scales, w.gs, y, nullptr, nullptr, 0, m, w.n, w.k, false};
  }
  void stock(Device& dev, int m, const void* x, void* y) const {
    OnecatGemmNvfp4Desc d{x, w.codes, w.scales, nullptr, w.gs, nullptr, y, nullptr, 0,
                          m, w.n, w.k, ONECAT_LAYOUT_NVFP4_QPN2, false};
    OP(onecat_gemm_nvfp4(dev.sess, &d, dev.st));
  }
};

Words rotate(const Words& x, int m, int shift) {
  int n = int(x.size()) / Rows;
  Words y(m * n);
  for (int r = 0; r < m; ++r)
    std::copy_n(x.data() + (r + shift) % Rows * n, n, y.data() + r * n);
  return y;
}

void upload(Device& d, void* dst, const Words& x) {
  GPU(cudaMemcpyAsync(dst, x.data(), x.size() * 2, cudaMemcpyHostToDevice, d.stream));
  d.sync();
}

struct Rank {
  Device dev;
  Pack pack;
  string id;
  OnecatComm comm{};
  std::unique_ptr<Matrix> fc;
  std::array<std::unique_ptr<Matrix>, Parts> weights;
  const void* norm;
  const void* kn[Layers]{};
  void* rope;
  int* idx;
  Gather gather{};
  Many many{};
  Rank(const string& path, int r, int part)
      : dev(r), pack(path, r), id(std::to_string(r) + ".") {
    if (part > Query) return;
    if (part < Query) fc = std::make_unique<Matrix>(dev, pack, Projection, H, K);
    if (part >= FC && part <= Query) gather = symbol<Gather>("onecat_nvfp4_column_gather");
    if (part >= Context && part <= Query) many = symbol<Many>("onecat_nvfp4_project_many");
    norm = dev.put(pack.tensor("dflash2.hidden_norm.weight", H * 2));
    for (int i = 0; i < Layers; ++i) {
      kn[i] = dev.put(pack.tensor("dflash2.layers." + std::to_string(i) +
                                  ".self_attn.k_norm.weight", 256));
      for (int j : {0, 1})
        weights[2 * i + j] = std::make_unique<Matrix>(dev, pack, attention(i, j ? "v" : "k"), KV, H);
    }
    rope = dev.alloc(Rows * 128 * 4);
    OP(onecat_rope_init_fp64_cache(rope, Rows, 128, 500000., 1., dev.st));
    vector<int> positions(Rows);
    std::iota(positions.begin(), positions.end(), 0);
    idx = dev.put(positions);
    dev.sync();
  }
};

struct Graph {
  Rank& r;
  Device& dev;
  int m;
  cudaGraphExec_t exec[2]{};
  cudaEvent_t start{}, done{};
  Graph(Rank& rank, int rows) : r(rank), dev(rank.dev), m(rows) {
    GPU(cudaEventCreate(&start));
    GPU(cudaEventCreate(&done));
  }
  virtual ~Graph() {
    for (auto g : exec) if (g) GPU(cudaGraphExecDestroy(g));
    GPU(cudaEventDestroy(start));
    GPU(cudaEventDestroy(done));
  }
  virtual void select(int which, int shift) = 0;
  virtual void clear() = 0;
  virtual void run(int version) = 0;
  virtual void stock(bool oracle) = 0;
  virtual void verify() = 0;
  void record(int version, int arm) {
    cudaGraph_t graph{};
    GPU(cudaStreamBeginCapture(dev.stream, cudaStreamCaptureModeThreadLocal));
    run(version);
    GPU(cudaStreamEndCapture(dev.stream, &graph));
    size_t nodes{};
    GPU(cudaGraphGetNodes(graph, nullptr, &nodes));
    REQUIRE(nodes >= 1 + Layers);
    GPU(cudaGraphInstantiate(&exec[arm], graph, nullptr, nullptr, 0));
    GPU(cudaGraphDestroy(graph));
  }
  double replay(int arm, int count) {
    clear();
    GPU(cudaEventRecord(start, dev.stream));
    for (int i = 0; i < count; ++i) GPU(cudaGraphLaunch(exec[arm], dev.stream));
    GPU(cudaEventRecord(done, dev.stream));
    dev.sync();
    float ms{};
    GPU(cudaEventElapsedTime(&ms, start, done));
    REQUIRE(ms > 0);
    verify();
    return 1000. * ms / count;
  }
};

struct Replay final : Graph {
  EndMapping taps, scratch;
  Target cat, projected, hidden, kv, cache;
  Words expected, normed, products, written;
  Replay(Rank& rank, int rows)
      : Graph(rank, rows), taps(m * K * 2), scratch(m * Shard * (TP + 1) * 2),
        cat(m * K), projected(m * H), hidden(m * H), kv(m * Parts * KV), cache(m * Parts * KV) {}
  void select(int which, int shift) override {
    string s = std::to_string(which);
    auto x = rotate(read<uint16_t>(r.id + "cat" + s, Rows * K), m, shift);
    Words grouped(m * K);
    for (int row = 0; row < m; ++row)
      for (int t = 0; t < Taps; ++t)
        std::copy_n(x.data() + row * K + t * H, H, grouped.data() + (t * m + row) * H);
    upload(dev, taps.data, grouped);
    expected = rotate(read<uint16_t>(r.id + "ctx" + s + ".fc", Rows * H), m, shift);
    normed = rotate(read<uint16_t>(r.id + "ctx" + s, Rows * H), m, shift);
  }
  void clear() override {
    for (auto* x : {&cat, &projected, &hidden, &kv, &cache}) x->clear(dev);
  }
  void run(int version) override {
    auto tap = [&](int i) { return taps.data + i * m * H * 2; };
    OnecatConcat5WayDesc concat{tap(0), tap(1), tap(2), tap(3), tap(4), cat.data, m, H};
    OP(onecat_concat_5way_fp16(&concat, dev.st));
    if (version >= FC) {
      auto d = r.fc->desc(m, cat.data, projected.data);
      d.workspace = scratch.data;
      d.workspace_bytes = m * Shard * (TP + 1) * 2;
      OP(r.gather(r.comm, &d, dev.st));
    } else {
      r.fc->stock(dev, m, cat.data, projected.data);
    }
    OnecatSpecRmsNormResDesc rms{projected.data, nullptr, r.norm, hidden.data, m, H, 1.e-5f, 1.f, false};
    OP(onecat_spec_rmsnorm_f32_res(&rms, dev.st));
    OnecatNvfp4Qpn2ExDesc ds[Parts]{};
    for (int p = 0; p < Parts; ++p)
      ds[p] = r.weights[p]->desc(m, hidden.data, kv.data + m * KV * p);
    if (version >= Context) OP(r.many(ds, Parts, dev.st));
    for (int i = 0; i < Layers; ++i) {
      if (version < Context)
        for (int p : {2 * i, 2 * i + 1})
          r.weights[p]->stock(dev, m, hidden.data, ds[p].out_fp16);
      auto* dst = cache.data + 2 * i * m * KV;
      OnecatQkNormRopeKvDesc d{nullptr, ds[2*i].out_fp16, ds[2*i+1].out_fp16,
          nullptr, r.kn[i], r.rope, r.idx, r.idx, dst, dst + m * KV, nullptr, nullptr,
          m, 0, KV / 128, 128, 128, Block, 1.e-5f, false, true, ONECAT_KV_FP16};
      OP(onecat_qk_norm_rope_kv_write(&d, dev.st));
    }
  }
  void stock(bool oracle) override {
    clear();
    run(0);
    projected.check(dev, expected, "stock fc");
    hidden.check(dev, normed, "stock norm");
    products = kv.get(dev);
    written = cache.get(dev);
    if (oracle) {
      for (int p = 0; p < Parts; ++p) {
        const auto name = r.id + attention(p / 2, p % 2 ? "v" : "k") + ".ctx";
        r.weights[p]->stock(dev, m, hidden.data, kv.data);
        compare(name, dev.back(kv.data, m * KV), read<double>(name, m * KV));
      }
    }
  }
  void verify() override {
    cat.get(dev);
    projected.check(dev, expected, "fc");
    hidden.check(dev, normed, "norm");
    kv.check(dev, products, "context products");
    cache.check(dev, written, "stored cache");
  }
};

// All five attention inputs. Test each product before normalization and
// again with the real grouped convolution and cache write bracketing it.
// The convolution has two taps and two sides for each group of 16.
constexpr int Delta = 2 * 2 * (H / 16);
struct QueryLayer {
  Rank& r;
  Device& dev;
  int m, layer;
  string prefix;
  Matrix q;
  const void *base, *qn;
  EndMapping input, delta;
  Target conv, query, key, value, cache;
  Words qc, kc, vc, cc, captured;

  QueryLayer(Rank& rank, int rows, int i)
      : r(rank), dev(rank.dev), m(rows), layer(i),
        prefix("dflash2.layers." + std::to_string(i) + "."),
        q(dev, r.pack, attention(i, "q"), O, H),
        base(dev.put(r.pack.tensor(prefix + "attention_conv.base_kernel", H * 8))),
        qn(dev.put(r.pack.tensor(prefix + "self_attn.q_norm.weight", 256))),
        input(m * H * 2), delta(m * Delta * 2),
        conv(m * H), query(m * O), key(m * KV), value(m * KV), cache(m * KV * 2) {}

  void select(int shift) {
    auto j = std::to_string(2 * layer);
    auto read_rows = [&](const string& name, int n) {
      return rotate(read<uint16_t>(r.id + name, Rows * n), m, shift);
    };
    upload(dev, input.data, read_rows("norm" + j + ".out", H));
    upload(dev, delta.data, read_rows("conv" + j + ".delta", Delta));
    captured = read_rows("conv" + j, H);
  }
  void clear() {
    for (auto* t : {&conv, &query, &key, &value, &cache}) t->clear(dev);
  }
  void projections(bool combined) {
    Matrix& k = *r.weights[2 * layer];
    Matrix& v = *r.weights[2 * layer + 1];
    if (combined) {
      const OnecatNvfp4Qpn2ExDesc ds[]{q.desc(m, conv.data, query.data),
          k.desc(m, conv.data, key.data), v.desc(m, conv.data, value.data)};
      OP(r.many(ds, 3, dev.st));
    } else {
      q.stock(dev, m, conv.data, query.data);
      k.stock(dev, m, conv.data, key.data);
      v.stock(dev, m, conv.data, value.data);
    }
  }
  void run(bool combined) {
    OnecatSpecGroupedConvDesc c{input.data, delta.data, base, conv.data, nullptr,
        m, H, m, H / 16, 16, 2, Delta, 0, 1.f, 1.f};
    OP(onecat_spec_grouped_conv_fp16(&c, dev.st));
    projections(combined);
    OnecatQkNormRopeKvDesc d{query.data, key.data, value.data, qn, r.kn[layer],
        r.rope, r.idx, r.idx, cache.data, cache.data + m * KV, nullptr, nullptr,
        m, O / 128, KV / 128, 128, 128, Block, 1.e-5f, false, true, ONECAT_KV_FP16};
    OP(onecat_qk_norm_rope_kv_write(&d, dev.st));
  }
  void stock(bool oracle) {
    clear();
    upload(dev, conv.data, captured);
    projections(false);
    qc = query.get(dev);
    kc = key.get(dev);
    vc = value.get(dev);
    if (oracle) {
      auto compare_product = [&](const string& part, const Words& y) {
        const string file = r.id + attention(layer, part) + ".query";
        compare(file, y, read<double>(file, y.size()));
      };
      compare_product("q", qc);
      compare_product("k", kc);
      compare_product("v", vc);
    }
    for (auto* t : {&query, &key, &value}) t->clear(dev);
    projections(true);
    query.check(dev, qc, "raw Q");
    key.check(dev, kc, "raw K");
    value.check(dev, vc, "raw V");
    run(false);
    if (oracle) conv.check(dev, captured, "server convolution");
    qc = query.get(dev);
    kc = key.get(dev);
    vc = value.get(dev);
    cc = cache.get(dev);
  }
  void verify() {
    conv.get(dev);
    query.check(dev, qc, "normalized Q");
    key.check(dev, kc, "K");
    value.check(dev, vc, "V");
    cache.check(dev, cc, "K/V slots");
  }
};

struct QueryReplay final : Graph {
  std::array<std::unique_ptr<QueryLayer>, Layers> layers;
  QueryReplay(Rank& r, int m) : Graph(r, m) {
    for (int i = 0; i < Layers; ++i) layers[i] = std::make_unique<QueryLayer>(r, m, i);
  }
  void select(int, int shift) override { for (auto& l : layers) l->select(shift); }
  void clear() override { for (auto& l : layers) l->clear(); }
  void run(int version) override { for (auto& l : layers) l->run(version >= Query); }
  void stock(bool oracle) override { for (auto& l : layers) l->stock(oracle); }
  void verify() override { for (auto& l : layers) l->verify(); }
};

constexpr int Norm = 4;
using NormOp = decltype(&onecat_spec_rmsnorm_f32_res);
struct NormReplay final : Graph {
  static constexpr int Steps = 2 * Layers + 1;
  const NormOp fast = symbol<NormOp>("onecat_spec_draft_norm");
  EndMapping inputs, weights, deltas;
  Target outputs, residual, prepared;
  const void* base[Steps - 1]{};
  Words expected, last, reference;

  NormReplay(Rank& rank, int rows)
      : Graph(rank, rows), inputs(2 * m * H * Steps), weights(2 * H * Steps),
        deltas(2 * m * Delta * (Steps - 1)),
        outputs(m * H * Steps), residual(m * H * 2), prepared(m * H * (Steps - 1)) {
    for (int i = 0; i < Steps; ++i) {
      upload(dev, weights.data + 2 * H * i, read<uint16_t>(name(i) + ".w", H));
      if (i == Steps - 1) break;
      const string key = "dflash2.layers." + std::to_string(i / 2) +
          (i % 2 ? ".mlp_conv." : ".attention_conv.") + "base_kernel";
      base[i] = dev.put(r.pack.tensor(key, H * 8));
    }
  }
  string name(int i) const { return r.id + "norm" + std::to_string(i); }
  void select(int, int shift) override {
    expected.clear();
    for (int i = 0; i < Steps; ++i) {
      auto read_rows = [&](const string& file, int n) {
        return rotate(read<uint16_t>(file, Rows * n), m, shift);
      };
      auto x = read_rows(name(i) + ".x", H);
      upload(dev, inputs.data + 2 * i * m * H, x);
      auto out = read_rows(name(i) + ".out", H);
      expected.insert(expected.end(), out.begin(), out.end());
      if (i > 0) REQUIRE(last == read_rows(name(i) + ".r", H * 2));
      last = read_rows(name(i) + ".res", H * 2);
      if (i < Steps - 1)
        upload(dev, deltas.data + 2 * i * m * Delta,
               read_rows(r.id + "conv" + std::to_string(i) + ".delta", Delta));
    }
  }
  void clear() override { for (auto* t : {&outputs, &residual, &prepared}) t->clear(dev); }
  void run(int version) override {
    for (int i = 0; i < Steps; ++i) {
      auto* out = outputs.data + i * m * H;
      OnecatSpecRmsNormResDesc d{inputs.data + 2 * i * m * H, residual.data,
          weights.data + 2 * i * H, out, m, H, 1.e-5f, i && !(i % 2) ? 256.f : 1.f, i > 0};
      OP((version == Norm ? fast : onecat_spec_rmsnorm_f32_res)(&d, dev.st));
      if (i == Steps - 1) break;
      OnecatSpecGroupedConvDesc c{out, deltas.data + 2 * i * m * Delta, base[i],
          prepared.data + i * m * H, nullptr, m, H, m, H / 16, 16, 2, Delta, 0,
          i % 2 ? 1.f / 32.f : 1.f, 1.f};
      OP(onecat_spec_grouped_conv_fp16(&c, dev.st));
    }
  }
  void stock(bool oracle) override {
    clear();
    run(0);
    reference = prepared.get(dev);
    if (oracle)
      for (int i = 0; i < Steps - 1; ++i) {
        auto orig = read<uint16_t>(r.id + "conv" + std::to_string(i), m * H);
        REQUIRE(std::equal(orig.begin(), orig.end(), reference.begin() + i * m * H));
      }
    verify();
  }
  void verify() override {
    outputs.check(dev, expected, "normalized rows");
    residual.check(dev, last, "final FP32 residual");
    prepared.check(dev, reference, "convolution after norm");
  }
};

struct BoardTest {
  std::unique_ptr<Rank> ranks[TP];
  BoardTest(const string& path, int part) {
    OnecatSession sessions[TP]{};
    OnecatComm comms[TP]{};
    for (int i = 0; i < TP; ++i) {
      ranks[i] = std::make_unique<Rank>(path, i, part);
      sessions[i] = ranks[i]->dev.sess;
    }
    if (part >= Query) return;
    OP(onecat_comm_create_local_p2p(sessions, TP, comms));
    for (int i = 0; i < TP; ++i) ranks[i]->comm = comms[i];
  }
  ~BoardTest() {
    for (auto& r : ranks) {
      r->dev.bind();
      if (r->comm) onecat_comm_destroy(r->comm);
    }
    for (auto& r : ranks) { r->dev.bind(); r.reset(); }
  }
  void test(int m, const string& mode, int part) {
    std::unique_ptr<Graph> tests[TP];
    auto each = [&](auto f) {
      for (int i = 0; i < TP; ++i) { ranks[i]->dev.bind(); f(i); }
    };
    each([&](int i) {
      if (part == Norm) tests[i] = std::make_unique<NormReplay>(*ranks[i], m);
      else if (part == Query) tests[i] = std::make_unique<QueryReplay>(*ranks[i], m);
      else tests[i] = std::make_unique<Replay>(*ranks[i], m);
    });
    auto together = [&](auto f) {
      std::thread workers[TP];
      for (int i = 0; i < TP; ++i) workers[i] = std::thread([&, i] {
        ranks[i]->dev.bind();
        f(*tests[i], i);
      });
      for (auto& w : workers) w.join();
    };
    auto launch = [&](int arm, int count) {
      double times[TP]{};
      together([&](Graph& t, int i) { times[i] = t.replay(arm, count); });
      return *std::max_element(times, times + TP);
    };
    auto setup = [&](int which, int shift) {
      together([&](Graph& t, int) {
        t.select(which, shift);
        t.stock(m == Rows && which == 0 && shift == 0 && mode == "check");
      });
    };
    setup(0, 0);
    if (part > 0) {
      for (int arm : {0, 1})
        together([&](Graph& t, int) { t.record(part - 1 + arm, arm); });
      launch(1, 1);
      if (mode == "check") {
        for (int shift = 1; shift <= Rows; ++shift) {
          setup(shift == Rows, shift % Rows);
          launch(1, 1);
        }
        launch(1, 32);
        for (int i = 0; i < 20; ++i) launch(1, 1);
      }
      if (mode == "laps") {
        launch(0, 32);
        launch(1, 32);
        for (int lap = 0; lap < 5; ++lap) {
          setup(lap % 2, lap);
          double us[2]{};
          for (int s : {0, 1}) {
            int arm = s ^ (lap % 2);
            us[arm] = launch(arm, 1536);
          }
          std::printf("pair %d %d %.6f %.6f\n", m, lap, us[0], us[1]);
        }
      }
    }
    each([&](int i) { tests[i].reset(); });
    std::printf("checked TP%d part=%d m=%d\n", TP, part, m);
  }
};

// Real draft rows only. Shift each successive tile as well, so that a
// repeated first tile cannot pass just because the capture has eight rows.
struct ManyError {
  double before{}, after{}, norm{};
  size_t words{}, changed{};
  void add(uint16_t old, uint16_t got, double sum) {
    const double a = fp16(old) - sum, b = fp16(got) - sum;
    REQUIRE(std::isfinite(a) && std::isfinite(b));
    before += a * a;
    after += b * b;
    norm += sum * sum;
    ++words;
    changed += old != got;
  }
};

void many_product(Rank& r, int m, int shift, int repeat, const string& source,
                  const vector<Matrix*>& matrices, const vector<string>& refs,
                  ManyError& error) {
  Device& dev = r.dev;
  const int k = matrices.front()->w.k;
  const bool gather = k == K;
  auto index = [&](int row) { return (row + row / Rows + shift) % Rows; };
  const auto x = read<uint16_t>(r.id + source, Rows * k);
  Words a(m * k);
  for (int row = 0; row < m; ++row)
    std::copy_n(x.data() + index(row) * k, k, a.data() + row * k);
  EndMapping in(a.size() * 2), scratch(gather ? m * Shard * 5 * 2 : 16);
  upload(dev, in.data, a);
  vector<std::unique_ptr<Target>> out;
  vector<OnecatNvfp4Qpn2ExDesc> ds;
  vector<Words> before, expected;
  for (auto* w : matrices) {
    const int n = w->w.n;
    out.push_back(std::make_unique<Target>(m * n));
    auto& dst = *out.back();
    ds.push_back(w->desc(m, in.data, dst.data));
    dst.clear(dev);
    w->stock(dev, m, in.data, dst.data);
    before.push_back(dst.get(dev));
    dst.clear(dev);
    w->stock(dev, Rows, in.data, dst.data);
    auto first = dst.get(dev);
    Words want(m * n);
    for (int row = 0; row < m; ++row)
      std::copy_n(first.data() + (row + row / Rows) % Rows * n, n, want.data() + row * n);
    expected.push_back(std::move(want));
  }
  if (gather) {
    ds[0].workspace = scratch.data;
    ds[0].workspace_bytes = m * Shard * 5 * 2;
  }
  for (int i = 0; i < repeat; ++i) {
    for (auto& dst : out) dst->clear(dev);
    if (gather) {
      OP(r.gather(r.comm, ds.data(), dev.st));
    } else {
      OP(r.many(ds.data(), int(ds.size()), dev.st));
    }
    for (size_t j = 0; j < ds.size(); ++j)
      out[j]->check(dev, expected[j], refs[j]);
  }
  for (size_t j = 0; j < ds.size(); ++j) {
    const int n = ds[j].n;
    const auto ref = read<double>(refs[j], Rows * n);
    for (int i = 0; i < m * n; ++i)
      error.add(before[j][i], expected[j][i], ref[index(i / n) * n + i % n]);
  }
}

void many_rank(Rank& r, bool edges, ManyError (&errors)[3]) {
  r.dev.bind();
  vector<Matrix*> ctx;
  vector<string> ctx_refs;
  std::unique_ptr<Matrix> q[Layers];
  for (int i = 0; i < Layers; ++i) {
    q[i] = std::make_unique<Matrix>(r.dev, r.pack, attention(i, "q"), O, H);
    for (int j : {0, 1}) {
      ctx.push_back(r.weights[2 * i + j].get());
      ctx_refs.push_back(r.id + attention(i, j ? "v" : "k") + ".ctx");
    }
  }
  for (int m = 9; m <= 64; ++m) {
    if (edges && m != 9 && m != 64) continue;
    const bool full = !edges && (m == 16 || m == 32 || m == 64);
    for (int shift = 0; shift < (full ? Rows : 1); ++shift) {
      const int repeat = full && !shift ? 20 : 1;
      many_product(r, m, shift, repeat, "cat0", {r.fc.get()}, {"fc0.fp64"}, errors[0]);
      many_product(r, m, shift, repeat, "ctx0", ctx, ctx_refs, errors[1]);
      for (int i = 0; i < Layers; ++i) {
        auto name = [&](const char* part) { return r.id + attention(i, part) + ".query"; };
        many_product(r, m, shift, repeat, "conv" + std::to_string(2 * i),
                     {q[i].get(), r.weights[2*i].get(), r.weights[2*i+1].get()},
                     {name("q"), name("k"), name("v")}, errors[2]);
      }
    }
    if (!r.dev.id) std::printf("many m=%d exact to eight-row capture order\n", m);
  }
}

void many_test(BoardTest& b, bool edges) {
  std::thread workers[TP];
  ManyError errors[TP][3]{};
  for (int i = 0; i < TP; ++i)
    workers[i] = std::thread([&, i] { many_rank(*b.ranks[i], edges, errors[i]); });
  for (auto& t : workers) t.join();
  double old = 0, now = 0, energy = 0;
  for (int j = 0; j < 3; ++j) {
    ManyError e;
    for (const auto& rank : errors) {
      e.before += rank[j].before;
      e.after += rank[j].after;
      e.norm += rank[j].norm;
      e.words += rank[j].words;
      e.changed += rank[j].changed;
    }
    REQUIRE(e.norm > 0 && e.words > 0 && std::sqrt(e.after / e.norm) < .0005);
    std::printf("part %d %zu words %zu changed, FP64 relL2 %.13g -> %.13g\n",
                j, e.words, e.changed, std::sqrt(e.before / e.norm), std::sqrt(e.after / e.norm));
    old += e.before;
    now += e.after;
    energy += e.norm;
  }
  std::printf("all FP64 relL2 %.13g -> %.13g\n", std::sqrt(old / energy), std::sqrt(now / energy));
  if (!edges) REQUIRE(now <= old);
}
}  // namespace draft_test

int main(int argc, char** argv) {
  using namespace draft_test;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc == 1) { addresses(); return 0; }
  REQUIRE(argc >= 3);
  const string mode = argv[1], path = argv[2];
  if (mode == "reference") { reference(path); return 0; }
  if (mode == "many-edges" || mode == "many") {
    BoardTest board(path, Context);
    many_test(board, mode == "many-edges");
    return 0;
  }
  REQUIRE(argc == 4);
  const int part = std::stoi(argv[3]);
  REQUIRE(part >= 0 && part <= Norm);
  if (mode == "probe") {
    if (part == Norm) { symbol<NormOp>("onecat_spec_draft_norm"); return 0; }
    symbol<Gather>("onecat_nvfp4_column_gather");
    if (part >= Context) symbol<Many>("onecat_nvfp4_project_many");
    return 0;
  }
  BoardTest board(path, part);
  if (mode == "edges") { for (int m : {1, Rows}) board.test(m, mode, part); }
  else if (mode == "laps") { for (int m : {8, 5, 3, 2}) board.test(m, mode, part); }
  else if (mode == "check") { for (int m = 1; m <= Rows; ++m) board.test(m, mode, part); }
  else fail(mode);
}

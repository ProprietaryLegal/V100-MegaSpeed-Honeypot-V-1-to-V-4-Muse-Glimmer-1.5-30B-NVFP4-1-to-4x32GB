// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// One card, full-width QKVG, 2 interleaved KV heads, real rank-zero pack.
// rank0.tsv covers the first four layers, tokens is a tokenized long prompt.
#include "gqa_round_test.hpp"

namespace local {
using namespace push_test;
using round_test::Words;
using round_test::Guarded;
using round_test::upload;
using round_test::half_value;
using round_test::Error;
using round_test::Launch;
constexpr int Q = 4096, KV = 256, F = 19968, Head = 128, Width = 8704, Max = 60000;
constexpr int Ends[] = {100, 2000, 2049, 6161, 30000, Max};
constexpr float Scale = 3.87f;
string key(int layer, int end) { return std::to_string(layer) + "-" + std::to_string(end); }
string name(int layer) { return "layers." + std::to_string(layer) + "."; }

void project(Device& dev, const Weight& w, int m, const void* h, void* const* split,
             void* work) {
  const int widths[] = {Q, Q, KV, KV};
  OnecatDenseLinearExDesc d{};
  d.a_fp16 = h;
  d.w_codes = &w.codes;
  d.w_scales = &w.scales;
  d.global_scales = &w.gs;
  d.w_n_list = &w.n;
  d.out_n_list = widths;
  d.outputs = split;
  d.workspace = work;
  d.workspace_bytes = Scratch;
  d.num_weights = 1;
  d.num_outs = 4;
  d.m = m;
  d.k = H;
  d.weight_dtype = ONECAT_DTYPE_NVFP4_E2M1;
  d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  OP(onecat_dense_linear_ex(dev.sess, &d, dev.st));
}

// Replay three full local layers, recording the attention boundary of the
// first sliding layer and the first global layer.
void capture(const Pack& pack) {
  Device dev(0);
  constexpr int M = 512;
  std::ifstream file("tokens");
  vector<int> ids(Max), positions(Max + 1), bounds;
  for (int& id : ids) REQUIRE(file >> id);
  std::iota(positions.begin(), positions.end(), 0);
  for (int i = 0; i <= M; ++i) bounds.insert(bounds.end(), {0, i});
  auto* embed = dev.put(pack.embed(ids));
  auto* pos = dev.put(positions);
  auto* starts = dev.put(bounds);
  auto* ones = dev.put(Words(H, 0x3c00));
  auto* rope = dev.alloc(Max * Head * 4);
  auto* work = dev.alloc(Scratch);
  auto buf = [&](int cols) { return dev.alloc(M * cols * 2); };
  void *x = buf(H), *r = buf(H), *a = buf(Q), *mid = buf(F);
  void* split[] = {buf(Q), buf(Q), buf(KV), buf(KV)};
  OP(onecat_rope_init_fp64_cache(rope, Max, Head, 500000., 1., dev.st));
  struct Weights {
    Weight qkv, out, gate, down;
    void *kc, *vc;
    Weights(Device& d, const Pack& p, int i)
        : qkv(d, p, name(i) + "self_attn.qkvg_proj", Width, H),
          out(d, p, name(i) + "self_attn.o_proj", H, Q),
          gate(d, p, name(i) + "mlp.gate_up_proj", 2 * F, H),
          down(d, p, name(i) + "mlp.down_proj", H, F),
          kc(d.alloc(Max * KV * 2)), vc(d.alloc(Max * KV * 2)) {}
  };
  std::array<std::unique_ptr<Weights>, 4> layers;
  void* norms[4][4]{};
  for (int i = 0; i < 4; ++i) {
    layers[i] = std::make_unique<Weights>(dev, pack, i);
    int j = 0;
    for (auto n : {"input", "post_attention", "pre_feedforward", "post_feedforward"})
      norms[i][j++] = dev.put(pack.tensor(name(i) + n + "_layernorm.weight", H * 2));
  }
  int offset = 0;
  for (int end : Ends) {
    while (offset < end) {
      int m = offset == end - Rows ? Rows : std::min(M, end - Rows - offset);
      REQUIRE(m > 0);
      OnecatRmsNormDesc pre{embed + offset * H, nullptr, nullptr, nullptr,
                            ones, r, m, 0, H, 1.e-5f, false};
      OP(onecat_rms_norm_fp16(&pre, dev.st));
      pre.input = r;
      pre.output = x;
      pre.weight = norms[0][0];
      pre.gemma_style = true;
      OP(onecat_rms_norm_fp16(&pre, dev.st));
      for (int i = 0; i < 4; ++i) {
        auto& w = *layers[i];
        project(dev, w.qkv, m, x, split, work);
        bool take = offset + m == end && (i == 0 || i == 3);
        if (take) {
          save(key(i, end) + ".h", dev.back(x, m * H));
          for (int j = 0; j < 4; ++j)
            save(key(i, end) + "." + std::to_string(j), dev.back(split[j], m * (j < 2 ? Q : KV)));
        }
        OnecatQkNormRopeKvDesc write{split[0], split[2], split[3], ones, ones, rope,
            pos + offset, pos + offset, w.kc, w.vc, nullptr, nullptr, m, 32, 2,
            Head, i == 3 ? 0 : Head, Block, 1.e-5f, false, true, ONECAT_KV_FP16};
        OP(onecat_qk_norm_rope_kv_write(&write, dev.st));
        if (take) save(key(i, end) + ".q", dev.back(split[0], m * Q));
        if (i == 3) break;
        OnecatPagedAttnDesc attn{split[0], w.kc, w.vc, nullptr, nullptr, pos, pos + offset + m,
            starts + 2 * m, a, work, Scratch, 1, m, m, offset + m, Max / Block, 32, 2,
            Head, Block, 2048, Scale / std::sqrt(128.f), ONECAT_KV_FP16, true};
        OP(onecat_paged_attention_gated_fp16(dev.sess, &attn, split[1], dev.st));
        auto norm = [&](void* post, void* next) {
          OnecatRmsNormDesc d{x, nullptr, nullptr, nullptr, post, x, m, 0, H, 1.e-8f, true};
          OP(onecat_rms_norm_fp16(&d, dev.st));
          d.hidden_inout = x;
          d.residual_inout = r;
          d.weight = next;
          d.eps = 1.e-5f;
          OP(onecat_fused_add_rms_norm_fp16(&d, dev.st));
        };
        w.out.run(dev, m, a, x, nullptr, false, nullptr, work);
        norm(norms[i][1], norms[i][2]);
        w.gate.run(dev, m, x, mid, nullptr, true, nullptr, work);
        w.down.run(dev, m, mid, x, nullptr, false, nullptr, work);
        norm(norms[i][3], norms[i + 1][0]);
      }
      offset += m;
    }
    std::printf("captured through %d\n", end);
  }
  for (int i : {0, 3}) {
    save(name(i) + "k", dev.back(layers[i]->kc, Max * KV));
    save(name(i) + "v", dev.back(layers[i]->vc, Max * KV));
  }
}

void reference(int i) {
  auto k = round_test::unpack(read<uint16_t>(name(i) + "k", Max * KV));
  auto v = round_test::unpack(read<uint16_t>(name(i) + "v", Max * KV));
  for (int end : Ends) {
    auto id = key(i, end);
    auto q = round_test::unpack(read<uint16_t>(id + ".q", Rows * Q));
    auto g = round_test::unpack(read<uint16_t>(id + ".1", Rows * Q));
    vector<double> ref(Rows * Q);
    for (int h = 0; h < Rows * 32; ++h) {
      int hi = end - Rows + h / 32 + 1;
      int lo = i ? 0 : std::max(0, hi - 2048);
      int kv = (h % 32 / 16) * Head;
      vector<double> score(hi - lo);
      for (int t = lo; t < hi; ++t) {
        double dot = 0;
        for (int j = 0; j < Head; ++j) dot += double(q[h * Head + j]) * k[t * KV + kv + j];
        score[t - lo] = dot * double(Scale / std::sqrt(128.f));
      }
      double peak = *std::max_element(score.begin(), score.end());
      double acc[Head]{}, den = 0.;
      for (int t = lo; t < hi; ++t) {
        double w = std::exp(score[t - lo] - peak);
        den += w;
        for (int j = 0; j < Head; ++j) acc[j] += w * v[t * KV + kv + j];
      }
      REQUIRE(den >= 1. && std::isfinite(den));
      for (int j = 0; j < Head; ++j) {
        int at = h * Head + j;
        ref[at] = acc[j] / den / (1. + std::exp(-double(g[at])));
      }
    }
    save(id + ".fp64", ref);
    std::printf("FP64 %s\n", id.c_str());
  }
}

struct Sample {
  Device& dev;
  int m, layer, end, pages;
  EndMapping q, g, k, v, pos, slots, table, seq, starts, rope, ones;
  Guarded kc, vc, out, scratch;
  OnecatQkNormRopeKvDesc write;
  OnecatPagedAttnDesc attn;
  Words input[4], k0, v0, normalized;
  vector<double> ref;

  Sample(Device& d, int i, int stop, int rows)
      : dev(d), m(rows), layer(i), end(stop), pages(i ? (end + 15) / 16 : 385),
        q(m * Q * 2), g(m * Q * 2), k(m * KV * 2), v(m * KV * 2),
        pos(4 * m), slots(4 * m), table(4 * ((end + 15) / 16)), seq(4), starts(8),
        rope(end * Head * 4), ones(Head * 2), kc(pages * Block * KV),
        vc(pages * Block * KV), out(m * Q), scratch(m * 32 * 160 * (Head + 2) * 2),
        k0(kc.words, 0xffff), v0(vc.words, 0xffff) {
    string id = key(i, end);
    normalized = read<uint16_t>(id + ".q", Rows * Q);
    ref = read<double>(id + ".fp64", Rows * Q);
    for (int j = 0; j < 4; ++j)
      input[j] = read<uint16_t>(id + "." + std::to_string(j), Rows * (j < 2 ? Q : KV));
    vector<int> indices((end + 15) / 16);
    for (int j = 0; j < int(indices.size()); ++j) indices[j] = physical(16 * j) / 16;
    upload(table.data, indices.data(), indices.size());
    upload(starts.data, vector<int>{0, m}.data(), 2);
    upload(ones.data, Words(Head, 0x3c00).data(), Head);
    OP(onecat_rope_init_fp64_cache(rope.data, end, Head, 500000., 1., dev.st));
    for (bool keys : {true, false}) {
      auto source = read<uint16_t>(name(i) + (keys ? "k" : "v"), Max * KV);
      auto& dst = keys ? k0 : v0;
      for (int t = std::max(0, end - 16 * pages); t < end; ++t)
        std::copy_n(source.data() + t * KV, KV, dst.data() + physical(t) * KV);
      upload(keys ? kc.data : vc.data, dst.data(), dst.size());
    }
    write = {q.data, k.data, v.data, ones.data, ones.data, rope.data,
             reinterpret_cast<int*>(pos.data), reinterpret_cast<int*>(slots.data),
             kc.data, vc.data, nullptr, nullptr, m, 32, 2, Head, i ? 0 : Head,
             Block, 1.e-5f, false, true, ONECAT_KV_FP16};
    attn = {q.data, kc.data, vc.data, nullptr, nullptr,
            reinterpret_cast<int*>(table.data), reinterpret_cast<int*>(seq.data),
            reinterpret_cast<int*>(starts.data), out.data, scratch.data, size_t(scratch.words) * 2,
            1, m, m, Max, int(indices.size()), 32, 2, Head, Block, i ? 0 : 2048,
            Scale / std::sqrt(128.f), ONECAT_KV_FP16, true};
    dev.sync();
  }
  int physical(int t) const { return (pages - 1 - t / 16 % pages) * 16 + t % 16; }
  void stage(int first) {
    dev.sync();
    int prefix = end - Rows + first, len = prefix + m;
    vector<int> p(m), s(m);
    for (int j = 0; j < m; ++j) {
      p[j] = prefix + j;
      s[j] = physical(p[j]);
      for (auto dst : {kc.data, vc.data}) GPU(cudaMemset(dst + s[j] * KV, 0xff, 2 * KV));
    }
    upload(pos.data, p.data(), m);
    upload(slots.data, s.data(), m);
    upload(seq.data, &len, 1);
    upload(q.data, input[0].data() + first * Q, m * Q);
    upload(g.data, input[1].data() + first * Q, m * Q);
    upload(k.data, input[2].data() + first * KV, m * KV);
    upload(v.data, input[3].data() + first * KV, m * KV);
    GPU(cudaMemset(out.data, 0xff, 2 * m * Q));
    GPU(cudaStreamSynchronize(nullptr));
  }
  void apply(Launch fn) {
    if (fn) {
      OP(fn(&write, &attn, g.data, dev.st));
    } else {
      OP(onecat_qk_norm_rope_kv_write(&write, dev.st));
      OP(onecat_paged_attention_gated_fp16(dev.sess, &attn, g.data, dev.st));
    }
  }
  Words run(Launch fn, int first, bool all) {
    stage(first);
    apply(fn);
    auto y = dev.back(out.data, m * Q);
    auto new_q = dev.back(q.data, m * Q);
    REQUIRE(std::equal(new_q.begin(), new_q.end(), normalized.begin() + first * Q));
    for (auto* ptr : {&out, &kc, &vc, &scratch}) ptr->inspect(dev);
    if (all) {
      REQUIRE(dev.back(kc.data, kc.words) == k0 && dev.back(vc.data, vc.words) == v0);
    } else {
      for (int j = 0; j < m; ++j) {
        int at = physical(end - Rows + first + j) * KV;
        auto got = dev.back(kc.data + at, KV);
        REQUIRE(std::equal(got.begin(), got.end(), k0.begin() + at));
        got = dev.back(vc.data + at, KV);
        REQUIRE(std::equal(got.begin(), got.end(), v0.begin() + at));
      }
    }
    return y;
  }
};

void compare(Device& dev, Launch fn, int layer, int end, int m, bool neighbors) {
  Sample s(dev, layer, end, m);
  int first = Rows - m;
  auto orig = s.run(nullptr, first, true);
  vector<double> ref(s.ref.begin() + first * Q, s.ref.end());
  Error before(orig, ref);
  REQUIRE(before.squared < 1e-4 * before.norm);
  std::printf("%s m=%d", key(layer, end).c_str(), m);
  before.print("old", ref.size());
  if (!fn) { std::puts(""); return; }
  auto got = s.run(fn, first, true);
  Error after(got, ref);
  after.print("new", ref.size());
  std::puts("");
  REQUIRE(after.worst <= before.worst && after.sum <= before.sum);
  if (neighbors) {
    REQUIRE(m == Rows);
    for (int count = 1; count <= Rows; ++count) {
      Sample other(dev, layer, end, count);
      for (int i = 0; i <= Rows - count; ++i) {
        auto y = other.run(fn, i, false);
        REQUIRE(std::equal(y.begin(), y.end(), got.begin() + i * Q));
      }
    }
    for (int j = 0; j < 20; ++j) REQUIRE(s.run(fn, 0, false) == got);
  }
}

// Capture the actual projection on either side of attention. The input is
// restored by QKVG on every replay and the O projection consumes every head.
void laps(const string& path, int layer, int m, int end) {
  REQUIRE((layer == 0 || layer == 3) && m >= 1 && m <= Rows);
  REQUIRE(std::find(std::begin(Ends), std::end(Ends), end) != std::end(Ends));
  Device dev(0);
  Pack pack(path, 0);
  Weight qkv(dev, pack, name(layer) + "self_attn.qkvg_proj", Width, H);
  Weight out(dev, pack, name(layer) + "self_attn.o_proj", H, Q);
  auto* work = dev.alloc(Scratch);
  auto* y = dev.alloc(m * H * 2);
  Sample s(dev, layer, end, m);
  auto input = read<uint16_t>(key(layer, end) + ".h", Rows * H);
  auto* h = dev.put(input) + (Rows - m) * H;
  void* split[] = {s.q.data, s.g.data, s.k.data, s.v.data};
  bool ready{};
  OP(round_test::symbol<round_test::Prepare>("onecat_gqa_round_prepare")(dev.st, &ready));
  REQUIRE(ready);
  cudaGraphExec_t exec[2]{};
  Words expected[2];
  for (int arm : {0, 1}) {
    Launch fn = arm ? round_test::candidate() : nullptr;
    expected[arm] = s.run(fn, Rows - m, true);
    s.stage(Rows - m);
    auto launch = [&] {
      project(dev, qkv, m, h, split, work);
      s.apply(fn);
      out.run(dev, m, s.out.data, y, nullptr, false, nullptr, work);
    };
    launch();
    REQUIRE(dev.back(s.out.data, m * Q) == expected[arm]);
    GPU(cudaStreamBeginCapture(dev.stream, cudaStreamCaptureModeThreadLocal));
    launch();
    cudaGraph_t graph{};
    GPU(cudaStreamEndCapture(dev.stream, &graph));
    size_t nodes{};
    GPU(cudaGraphGetNodes(graph, nullptr, &nodes));
    std::printf("arm %d graph %zu nodes\n", arm, nodes);
    REQUIRE(nodes == (arm ? 3 : 5));
    GPU(cudaGraphInstantiate(&exec[arm], graph, 0));
    GPU(cudaGraphDestroy(graph));
  }
  auto measure = [&](int arm) {
    Mark start, stop;
    constexpr int count = 2048;
    GPU(cudaEventRecord(start.event, dev.stream));
    for (int t = 0; t < count; ++t) GPU(cudaGraphLaunch(exec[arm], dev.stream));
    GPU(cudaEventRecord(stop.event, dev.stream));
    dev.sync();
    REQUIRE(dev.back(s.out.data, m * Q) == expected[arm]);
    return start.until(stop) / count;
  };
  measure(0);
  measure(1);
  for (int i = 0; i < 5; ++i) {
    double us[2]{};
    for (int arm : {i % 2, 1 - i % 2}) us[arm] = measure(arm);
    std::printf("lap %d old %.6f new %.6f us\n", i, us[0], us[1]);
  }
  for (auto e : exec) GPU(cudaGraphExecDestroy(e));
}

void addresses() {
  for (int m = 1; m <= Rows; ++m) {
    vector<int> seen(m * 32);
    for (int group = 0; group < 4; ++group) {
      for (int b = 0; b < 40; ++b) {
        for (int j = 0; j < 2; ++j) {
          int h = b * 2 + j;
          if (h >= m * 8) continue;
          int dest = (h / 8 * 4 + group) * 8 + h % 8;
          REQUIRE(!seen.at(dest)++);
          REQUIRE(dest % 32 / 16 == group / 2);
        }
      }
    }
    REQUIRE(std::count(seen.begin(), seen.end(), 1) == m * 32);
  }
}
}  // namespace local

int main(int argc, char** argv) {
  using namespace local;
  setbuf(stdout, nullptr);
  if (argc == 1) { addresses(); return 0; }
  string mode = argv[1];
  if (mode == "laps") {
    REQUIRE(argc == 6);
    laps(argv[2], std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]));
  } else if (mode == "capture") {
    REQUIRE(argc == 3);
    capture(Pack(argv[2], 0));
  } else if (mode == "reference") {
    for (int i : {0, 3}) reference(i);
  } else {
    Device dev(0);
    auto fn = mode == "stock" ? nullptr : round_test::candidate();
    if (mode == "edges") {
      for (int i : {0, 3}) for (int m : {1, 8}) compare(dev, fn, i, m == 1 ? 100 : Max, m, false);
    } else if (mode == "small") {
      for (int i : {0, 3}) compare(dev, fn, i, 2049, 8, false);
    } else {
      REQUIRE(mode == "check" || mode == "stock");
      for (int i : {0, 3}) for (int end : Ends) for (int m : {3, 8})
        compare(dev, fn, i, end, m, m == Rows && (end == 2000 || end == 6161 || end == Max));
    }
  }
  std::printf("PASS %s\n", mode.c_str());
}

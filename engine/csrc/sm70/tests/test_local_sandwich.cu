// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Rank-zero TSV and prompt format as in nvfp4_ahead_fixture.hpp, for TP1.
// capture PACK writes operator inputs and stock outputs. reference checks
// them independently on the host. edges, small, check exercise the candidate.
// laps PACK compares complete graph replays of the same layer in one process.
#include "gqa_round_test.hpp"

namespace {
using namespace push_test;
using round_test::half_value;
using round_test::Words;
using Launch = OnecatStatus (*)(const OnecatCommSandwichNormDesc*, OnecatStream);
constexpr int Q = 4096, KV = 256, F = 19968, Width = 2 * (Q + KV);
constexpr size_t Count = Rows * H;
constexpr const char* Cases[] = {"attn", "ffn", "last"};

void stock(const OnecatCommSandwichNormDesc& s, OnecatStream stream) {
  OnecatRmsNormDesc post{s.hidden_inout, nullptr, nullptr, nullptr, s.post_norm_weight,
                         s.hidden_inout, s.num_tokens, 0, H, s.post_eps, true};
  OP(onecat_rms_norm_fp16(&post, stream));
  OnecatRmsNormDesc pre{};
  pre.hidden_inout = s.hidden_inout;
  pre.residual_inout = s.residual_inout;
  pre.weight = s.next_norm_weight;
  pre.num_tokens = s.num_tokens;
  pre.hidden_size = H;
  pre.eps = s.next_eps;
  pre.gemma_style = s.next_gemma_style;
  OP(onecat_fused_add_rms_norm_fp16(&pre, stream));
}

struct FullLayer {
  Device dev{0};
  Pack p;
  Weight qkv, out, gate, down;
  void *q, *g, *k, *v, *h, *r, *a, *mid, *source, *initial;
  OnecatQkNormRopeKvDesc write;
  OnecatPagedAttnDesc attn;
  OnecatCommSandwichNormDesc norms[3];

  explicit FullLayer(const string& dir)
      : p(dir, 0), qkv(dev, p, "layers.0.self_attn.qkvg_proj", Width, H),
        out(dev, p, "layers.0.self_attn.o_proj", H, Q),
        gate(dev, p, "layers.0.mlp.gate_up_proj", F * 2, H),
        down(dev, p, "layers.0.mlp.down_proj", H, F) {
    constexpr int len = 2000;
    std::ifstream file("tokens");
    vector<int> ids(len);
    for (int& id : ids) REQUIRE(file >> id);
    auto weight = [&](string name) { return dev.put(p.tensor(name + ".weight", H * 2)); };
    auto buf = [&](int n) { return dev.alloc(2 * Rows * n); };
    q = buf(Q);
    g = buf(Q);
    k = buf(KV);
    v = buf(KV);
    h = buf(H);
    r = buf(H);
    a = buf(Q);
    mid = buf(F);
    norms[0] = {h, r, weight("layers.0.post_attention_layernorm"),
                weight("layers.0.pre_feedforward_layernorm"),
                nullptr, Rows, H, 1e-8f, 1e-5f, true, true, false};
    norms[1] = {h, r, weight("layers.0.post_feedforward_layernorm"),
                weight("layers.1.input_layernorm"),
                nullptr, Rows, H, 1e-8f, 1e-5f, true, true, false};
    norms[2] = norms[1];
    norms[2].next_norm_weight = weight("norm");
    norms[2].next_gemma_style = false;
    auto* embeds = dev.put(p.embed(ids));
    auto* all = static_cast<uint16_t*>(dev.alloc(2 * len * H));
    auto* ones = dev.put(Words(H, 0x3c00));
    OnecatRmsNormDesc rms{embeds, nullptr, nullptr, nullptr, ones,
                          embeds, len, 0, H, 1e-5f, false};
    OP(onecat_rms_norm_fp16(&rms, dev.st));
    rms.weight = weight("layers.0.input_layernorm");
    rms.output = all;
    rms.gemma_style = true;
    OP(onecat_rms_norm_fp16(&rms, dev.st));
    initial = embeds + (len - Rows) * H;
    source = all + (len - Rows) * H;
    auto* rope = dev.alloc(len * 128 * sizeof(float));
    OP(onecat_rope_init_fp64_cache(rope, len, 128, 500000., 1., dev.st));
    void *kc = dev.alloc(2 * len * KV), *vc = dev.alloc(2 * len * KV);
    vector<int> index(len);
    std::iota(index.begin(), index.end(), 0);
    auto* pos = dev.put(index);
    for (int i = 0; i < len; i += Rows) {
      write = {q, k, v, ones, ones, rope, pos + i, pos + i, kc, vc, nullptr, nullptr,
               Rows, 32, 2, 128, 128, Block, 1e-5f, false, true, ONECAT_KV_FP16};
      project(all + i * H);
    }
    attn = {q, kc, vc, nullptr, nullptr, pos, dev.put(vector<int>{len}),
            dev.put(vector<int>{0, Rows}), a, dev.alloc(Scratch), Scratch,
            1, Rows, Rows, len, len / Block, 32, 2, 128, Block, 2048,
            3.87f / std::sqrt(128.f), ONECAT_KV_FP16, true};
  }

  void project(const void* x) {
    const int widths[] = {Q, Q, KV, KV};
    void* outputs[] = {q, g, k, v};
    OnecatDenseLinearExDesc d{};
    d.a_fp16 = x;
    d.w_codes = &qkv.codes;
    d.w_scales = &qkv.scales;
    d.global_scales = &qkv.gs;
    d.w_n_list = &qkv.n;
    d.out_n_list = widths;
    d.outputs = outputs;
    d.num_weights = 1;
    d.num_outs = 4;
    d.m = Rows;
    d.k = H;
    d.weight_dtype = ONECAT_DTYPE_NVFP4_E2M1;
    d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    OP(onecat_dense_linear_ex(dev.sess, &d, dev.st));
    OP(onecat_qk_norm_rope_kv_write(&write, dev.st));
  }

  void run(Launch fn, int last = 1, bool capture = false) {
    GPU(cudaMemcpyAsync(r, initial, Count * 2, cudaMemcpyDeviceToDevice, dev.stream));
    project(source);
    OP(onecat_paged_attention_gated_fp16(dev.sess, &attn, g, dev.st));
    out.run(dev, Rows, a, h);
    for (int i : {0, last}) {
      const auto& s = norms[i];
      const string name = Cases[i];
      if (capture) {
        save(name + ".x", dev.back(h, Count));
        save(name + ".r", dev.back(r, Count));
        save(name + ".w", dev.back(s.post_norm_weight, H));
        save(name + ".v", dev.back(s.next_norm_weight, H));
      }
      if (fn) {
        OP(fn(&s, dev.st));
      } else {
        stock(s, dev.st);
      }
      if (capture) {
        save(name + ".hidden", dev.back(h, Count));
        save(name + ".residual", dev.back(r, Count));
      }
      if (!i) {
        gate.run(dev, Rows, h, mid, nullptr, true);
        down.run(dev, Rows, mid, h);
      }
    }
  }
};

struct Inputs {
  Words x, r, w, v, hidden, residual;
  explicit Inputs(const string& name)
      : x(read<uint16_t>(name + ".x", Count)), r(read<uint16_t>(name + ".r", Count)),
        w(read<uint16_t>(name + ".w", H)), v(read<uint16_t>(name + ".v", H)),
        hidden(read<uint16_t>(name + ".hidden", Count)),
        residual(read<uint16_t>(name + ".residual", Count)) {}
};

double inv(const uint16_t* x, double eps) {
  double sum = 0;
  for (int j = 0; j < H; ++j) sum += half_value(x[j]) * half_value(x[j]);
  REQUIRE(sum > 0 && std::isfinite(sum));
  return 1. / std::sqrt(sum / H + eps);
}

void reference() {
  for (int i = 0; i < 3; ++i) {
    Inputs a(Cases[i]);
    double err[2]{}, total[2]{};
    for (int row = 0; row < Rows; ++row) {
      int base = row * H;
      double post = inv(&a.x[base], 1.e-8);
      double pre = inv(&a.residual[base], 1.e-5);
      for (int j = 0; j < H; ++j) {
        int t = base + j;
        double scaled = half_value(a.x[t]) * post * (1. + half_value(a.w[j]));
        double ref[] = {half_value(a.r[t]) + scaled,
                        half_value(a.residual[t]) * pre * ((i != 2) + half_value(a.v[j]))};
        double actual[] = {half_value(a.residual[t]), half_value(a.hidden[t])};
        for (int b = 0; b < 2; ++b) {
          double diff = actual[b] - ref[b];
          // Two half roundings for residual, one for hidden. Allow cancellation.
          REQUIRE(std::abs(diff) <= .00050 * (std::abs(ref[b]) +
                                    (b ? 0. : std::abs(scaled))) + 1.e-7);
          err[b] += diff * diff;
          total[b] += ref[b] * ref[b];
        }
      }
    }
    REQUIRE(total[0] > 0 && total[1] > 0);
    std::printf("%s FP64 relative L2 residual %.9g hidden %.9g\n", Cases[i],
                std::sqrt(err[0] / total[0]), std::sqrt(err[1] / total[1]));
  }
}

struct Edged {
  int n, guard;
  EndMapping mem;
  uint16_t* data;
  Edged(int words, bool end) : n(words), guard(end ? 0 : 128),
      mem(2 * (n + 128 + guard)), data(reinterpret_cast<uint16_t*>(mem.data) + 128) {
    GPU(cudaMemset(mem.data, 0xff, 2 * (n + 128 + guard)));
  }
  void verify(Device& dev, const Words& want) {
    REQUIRE(dev.back(data - 128, 128) == Words(128, 0xffff));
    if (guard) REQUIRE(dev.back(data + n, guard) == Words(guard, 0xffff));
    auto got = dev.back(data, n);
    auto mismatch = std::mismatch(got.begin(), got.end(), want.begin());
    if (mismatch.first != got.end()) {
      std::fprintf(stderr, "word %zu got %04x vs %04x\n", size_t(mismatch.first - got.begin()),
                   *mismatch.first, *mismatch.second);
      fail("bits");
    }
  }
};

void compare(Device& dev, Launch fn, int m, bool end, int repeats, int i) {
  Inputs bank(Cases[i]);
  Edged x(m * H, end), r(m * H, end);
  EndMapping post(2 * H), next(2 * H);
  OnecatCommSandwichNormDesc s{x.data, r.data, post.data, next.data, nullptr,
                              m, H, 1.e-8f, 1.e-5f, true, i != 2, false};
  round_test::upload(post.data, bank.w.data(), H);
  round_test::upload(next.data, bank.v.data(), H);
  for (int rep = 0; rep < repeats; ++rep) {
    auto arrange = [&](const Words& data) {
      Words z(m * H);
      for (int row = 0; row < m; ++row) {
        int src = (3 * row + rep) % Rows;
        std::copy_n(data.data() + src * H, H, z.data() + row * H);
      }
      return z;
    };
    round_test::upload(x.data, arrange(bank.x).data(), m * H);
    round_test::upload(r.data, arrange(bank.r).data(), m * H);
    GPU(cudaStreamSynchronize(nullptr));
    OP(fn(&s, dev.st));
    x.verify(dev, arrange(bank.hidden));
    r.verify(dev, arrange(bank.residual));
  }
}

struct Replay {
  FullLayer& layer;
  cudaGraphExec_t exec{};
  Replay(FullLayer& l, Launch fn) : layer(l) {
    layer.run(fn);
    layer.dev.sync();
    GPU(cudaStreamBeginCapture(layer.dev.stream, cudaStreamCaptureModeThreadLocal));
    layer.run(fn);
    cudaGraph_t graph{};
    GPU(cudaStreamEndCapture(layer.dev.stream, &graph));
    GPU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    GPU(cudaGraphDestroy(graph));
  }
  ~Replay() { GPU(cudaGraphExecDestroy(exec)); }
  double measure() {
    Mark begin, end;
    GPU(cudaEventRecord(begin.event, layer.dev.stream));
    constexpr int count = 4096;
    for (int t = 0; t < count; ++t) GPU(cudaGraphLaunch(exec, layer.dev.stream));
    GPU(cudaEventRecord(end.event, layer.dev.stream));
    layer.dev.sync();
    return begin.until(end) / count;
  }
};

void laps(Launch fn, const string& path) {
  FullLayer layer(path);
  OP(onecat_mg_arm_set(0));
  Replay old(layer, nullptr);
  OP(onecat_mg_arm_set(1));
  Replay candidate(layer, fn);
  old.measure();
  auto h = layer.dev.back(layer.h, Count), r = layer.dev.back(layer.r, Count);
  candidate.measure();
  REQUIRE(h == layer.dev.back(layer.h, Count) && r == layer.dev.back(layer.r, Count));
  for (int i = 0; i < 5; ++i) {
    double before{}, after{};
    if (i % 2 == 0) {
      before = old.measure();
      after = candidate.measure();
    } else {
      after = candidate.measure();
      before = old.measure();
    }
    REQUIRE(h == layer.dev.back(layer.h, Count) && r == layer.dev.back(layer.r, Count));
    std::printf("lap %d old %.6f new %.6f us\n", i, before, after);
  }
}

void addresses() {
  for (int rows : {1, 8, 4096}) {
    vector<unsigned char> seen(rows * H);
    for (int r = 0; r < rows; ++r)
      for (int t = 0; t < 256; ++t)
        for (int j = 0; j < 4; ++j)
          if (j < 3 || t < 64)
            for (int e = 0; e < 8; ++e)
              REQUIRE(!seen.at(r * H + 8 * (t + 256 * j) + e)++);
    REQUIRE(std::count(seen.begin(), seen.end(), 1) == rows * H);
  }
}
}  // namespace

int main(int argc, char** argv) {
  const string mode = argc > 1 ? argv[1] : "addresses";
  if (mode == "addresses") {
    addresses();
  } else if (mode == "capture") {
    REQUIRE(argc == 3);
    FullLayer layer(argv[2]);
    layer.run(nullptr, 1, true);
    layer.run(nullptr, 2, true);
  } else if (mode == "reference") {
    reference();
  } else {
    Launch fn = round_test::symbol<Launch>("onecat_local_sandwich_norm_fp16");
    if (mode == "laps") {
      REQUIRE(argc == 3);
      laps(fn, argv[2]);
    } else {
      Device dev(0);
      for (int i = 0; i < 3; ++i) {
        if (mode == "small") {
          compare(dev, fn, 8, false, 2, i);
        } else if (mode == "edges") {
          for (int m : {1, 4096})
            for (bool end : {true, false}) compare(dev, fn, m, end, 1, i);
        } else {
          REQUIRE(mode == "check");
          for (int m = 1; m <= 16; ++m) compare(dev, fn, m, false, 20, i);
          for (int m : {32, 63, 64, 65, 128, 512, 2048, 4095, 4096})
            compare(dev, fn, m, false, 1, i);
        }
      }
    }
  }
  std::printf("PASS %s\n", mode.c_str());
}

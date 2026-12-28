// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// No arguments: CPU bounds and placement checks. TP2 or TP4: in a directory with
// the real GQA fixtures (layer 0, ends in gated_receive_reference.hpp), run
// capture PACK with the old engine, reference PACK without GPUs, stock PACK,
// then edges/check/laps PACK. Use the same enabled attention and AHEADQ.
#include "gated_receive_reference.hpp"

namespace gate_test {
using Gated = OnecatStatus (*)(OnecatComm, const OnecatCommSandwichNormDesc*,
                              const OnecatGemmNvfp4Desc*, OnecatStream);

Gated gated() { return symbol<Gated>("onecat_nvfp4_push_sandwich_gated"); }

struct Rank {
  Device dev;
  int m;
  string id;
  Pack pack;
  EndMapping codes{D * H}, scales{D * H / 8}, post{2 * H}, pre{2 * H}, attn;
  Weight gate, out;
  Guarded residual, hidden, mid;
  OnecatComm comm{};
  Mailbox peers;
  uint32_t gen{};
  cudaGraphExec_t exec{};
  std::map<string, Words> inputs;

  Rank(const string& path, int i, int n)
      : dev(i), m(n), id(stem_for(i)), pack(path, i), attn(2 * m * O),
        gate(dev, pack, gate_name, 2 * D, H, codes.data, scales.data),
        out(dev, pack, matrix(O), H, O), residual(m * H), hidden(m * H), mid(m * D) {
    upload(post.data, pack.tensor("layers.0.post_attention_layernorm.weight", H * 2).data(), H * 2);
    upload(pre.data, pack.tensor("layers.0.pre_feedforward_layernorm.weight", H * 2).data(), H * 2);
    GPU(cudaStreamSynchronize(nullptr));
  }
  void clear() {
    if (exec) GPU(cudaGraphExecDestroy(exec));
    exec = nullptr;
  }
  void send() { out.run(dev, m, attn.data, hidden.data, &peers); }
  OnecatCommSandwichNormDesc norm() {
    return {hidden.data, residual.data, post.data, pre.data, nullptr,
            m, H, 1.e-8f, 1.e-5f, true, true, true};
  }
  OnecatGemmNvfp4Desc projection() {
    return {hidden.data, codes.data, scales.data, nullptr, gate.gs, nullptr, mid.data,
            nullptr, 0, m, 2 * D, H, ONECAT_LAYOUT_NVFP4_QPN2, true};
  }
  void receive(Gated fn) {
    auto n = norm();
    if (fn) {
      auto p = projection();
      OP(fn(comm, &n, &p, dev.st));
    } else {
      OP(onecat_comm_1stage_push_sandwich_norm_fp16(comm, &n, dev.st));
      gate.run(dev, m, hidden.data, mid.data, nullptr, true);
    }
  }
  void append(const string& name, const Words& data) {
    auto& buf = inputs[name];
    buf.insert(buf.end(), data.begin(), data.end());
  }
  void load() {
    for (const auto* name : {".attn", ".skip", ".norm", ".res", ".mid"}) {
      int width = string(name) == ".attn" ? O : string(name) == ".mid" ? D : H;
      inputs[name] = read<uint16_t>(id + name, pool * width);
    }
    compare_fp64("stock", dev.id, inputs.at(".mid"), read<double>(id + ".fp64", pool * D),
                 D, .001);
  }
  Words rows(const string& name, int step) const {
    const auto& data = inputs.at(name);
    int width = int(data.size()) / pool;
    Words result(m * width);
    for (int r = 0; r < m; ++r)
      std::copy_n(&data.at(width * source(step, r)), width, result.data() + r * width);
    return result;
  }
  void verify_gen() {
    uint32_t now{};
    GPU(cudaMemcpy(&now, peers.gen, sizeof(now), cudaMemcpyDeviceToHost));
    REQUIRE(now == gen);
  }
  void verify(const string& name, const uint16_t* got, int step) const {
    auto want = rows(name, step);
    auto diff = std::mismatch(want.begin(), want.end(), got);
    if (diff.first != want.end()) {
      std::fprintf(stderr, "rank %d m%d replay %d %s word %td got %04x expected %04x\n",
          dev.id, m, step, name.c_str(), diff.first - want.begin(), *diff.second, *diff.first);
      fail("result differs");
    }
  }
};

struct Team {
  void workers(auto fn) {
    std::array<std::thread, TP> threads;
    for (int i = 0; i < TP; ++i)
      threads[i] = std::thread([&, i] {
        auto& r = *ranks[i];
        r.dev.bind();
        fn(r);
        r.dev.sync();
      });
    for (auto& t : threads) t.join();
  }
  void mail() {
    each([](Rank& r) { r.verify_gen(); });
    for (auto& r : ranks)
      for (int p = 0; p < TP - 1; ++p) {
        auto& dst = ranks[(r->dev.id + p + 1) % TP]->dev;
        for (auto& slot : r->peers.slot) {
          auto words = dst.back(slot[p], r->m * H);
          REQUIRE(std::all_of(words.begin(), words.end(), [](uint16_t v) { return v == 0x7f7f; }));
        }
      }
  }
  void record(bool fused, int calls, auto fn) {
    each([&](Rank& r) {
      r.clear();
      auto stream = r.dev.stream;
      cudaGraph_t g{};
      GPU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      fn(r);
      GPU(cudaStreamEndCapture(stream, &g));
      size_t n{};
      GPU(cudaGraphGetNodes(g, nullptr, &n));
      vector<cudaGraphNode_t> nodes(n);
      GPU(cudaGraphGetNodes(g, nodes.data(), &n));
      int combined = 0, gates = 0;
      for (auto node : nodes) {
        cudaGraphNodeType type;
        GPU(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{};
        GPU(cudaGraphKernelNodeGetParams(node, &p));
        const char* name{};
        GPU(cudaFuncGetName(&name, p.func));
        constexpr auto stock = TP == 2 ? "nvfp4_qpn2_gated_proj_m8_sm70_kernel" : "gated_qpsplit_m8";
        if (string(name).find(stock) != string::npos) ++gates;
        if (string(name).find("gated_receive_kernel") == string::npos) continue;
        if (++combined == 1) {
          cudaFuncAttributes attr{};
          int active{};
          GPU(cudaFuncGetAttributes(&attr, p.func));
          GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &active, p.func, p.blockDim.x, p.sharedMemBytes));
          REQUIRE(!attr.localSizeBytes && attr.numRegs <= 128 && active > 0);
          REQUIRE(p.gridDim.x <= 80u * active);
          if (!r.dev.id) std::printf("m %d grid %u block %u registers %d shared %zu resident %d\n",
              r.m, p.gridDim.x, p.blockDim.x, attr.numRegs, attr.sharedSizeBytes, active);
        }
      }
      REQUIRE(combined == (fused ? calls : 0) && gates == (fused ? 0 : calls));
      GPU(cudaGraphInstantiate(&r.exec, g, 0));
      GPU(cudaGraphDestroy(g));
      GPU(cudaGraphUpload(r.exec, stream));
      r.dev.sync();
    });
  }
  void check(Gated fn, bool edge) {
    OP(onecat_mg_arm_set(fn != nullptr));
    int m = ranks[0]->m;
    const int changes = m == 1 ? pool : 100, count = edge ? 2 : changes + 20;
    const int width = m * (2 * H + D) + 6 * Guard;
    struct Buffers { uint16_t *a, *res, *history; };
    Buffers data[TP]{};
    each([&](Rank& r) {
      r.load();
      Words a, res;
      for (int i = 0; i < count; ++i) {
        int step = i < changes ? i : 0;
        auto x = r.rows(".attn", step), y = r.rows(".skip", step);
        a.insert(a.end(), x.begin(), x.end());
        res.insert(res.end(), y.begin(), y.end());
      }
      data[r.dev.id] = {r.dev.put(a), r.dev.put(res),
                        static_cast<uint16_t*>(r.dev.alloc(size_t(2) * count * width))};
    });
    auto stage = [&](Rank& r, int i) {
      const auto& buf = data[r.dev.id];
      auto st = r.dev.stream;
      GPU(cudaMemcpyAsync(r.attn.data, buf.a + i * m * O, 2 * m * O, cudaMemcpyDeviceToDevice, st));
      GPU(cudaMemcpyAsync(r.residual.data, buf.res + i * m * H, 2 * m * H, cudaMemcpyDeviceToDevice, st));
      GPU(cudaMemsetAsync(r.hidden.data, 0xff, 2 * m * H, st));
      GPU(cudaMemsetAsync(r.mid.data, 0xff, 2 * m * D, st));
    };
    // Under the checkers submit every push before any receive. The long
    // test below instead replays both together, without any host barrier.
    record(fn != nullptr, 1, [&](Rank& r) {
      if (!edge) r.send();
      r.receive(fn);
    });
    auto replay = [&](Rank& r, int i) {
      auto st = r.dev.stream;
      GPU(cudaGraphLaunch(r.exec, st));
      ++r.gen;
      auto* dst = data[r.dev.id].history + size_t(i) * width;
      for (auto* output : {&r.hidden, &r.residual, &r.mid}) {
        size_t words = output->words + 2 * Guard;
        GPU(cudaMemcpyAsync(dst, output->allocation.data, 2 * words, cudaMemcpyDeviceToDevice, st));
        dst += words;
      }
    };
    if (edge) {
      for (int i = 0; i < count; ++i) {
        each([&](Rank& r) { stage(r, i); r.send(); });
        each([](Rank& r) { r.dev.sync(); });
        workers([&](Rank& r) { replay(r, i); });
      }
    } else {
      workers([&](Rank& r) {
        for (int i = 0; i < count; ++i) {
          stage(r, i);
          replay(r, i);
        }
      });
    }
    mail();
    each([&](Rank& r) {
      auto got = r.dev.back(data[r.dev.id].history, size_t(count) * width);
      const auto* p = got.data();
      for (int i = 0; i < count; ++i)
        for (const auto* name : {".norm", ".res", ".mid"}) {
          int n = m * (string(name) == ".mid" ? D : H);
          for (int j = 0; j < Guard; ++j) REQUIRE(p[j] == Poison && p[Guard + n + j] == Poison);
          r.verify(name, p + Guard, i < changes ? i : 0);
          p += n + 2 * Guard;
        }
      REQUIRE(p == got.data() + got.size());
      r.clear();
    });
    std::printf("m %d exact %d words in %d replays, guards, generation, both slots\n",
                m, TP * m * (H * 2 + D) * count, count);
  }
  std::array<std::unique_ptr<Rank>, TP> ranks;
  void each(auto fn) {
    for (auto& r : ranks) {
      r->dev.bind();
      fn(*r);
    }
  }
  Team(const string& path, int m) {
    OnecatSession sessions[TP]{};
    OnecatComm comms[TP]{};
    for (int i = 0; i < TP; ++i) {
      ranks[i] = std::make_unique<Rank>(path, i, m);
      sessions[i] = ranks[i]->dev.sess;
    }
    OP(onecat_comm_create_local_p2p(sessions, TP, comms));
    each([&](Rank& r) {
      r.comm = comms[r.dev.id];
      r.peers.get(r.comm, r.dev.id);
      GPU(cudaMemcpy(&r.gen, r.peers.gen, sizeof(r.gen), cudaMemcpyDeviceToHost));
    });
  }
  ~Team() {
    each([](Rank& r) { r.dev.sync(); r.clear(); });
    each([](Rank& r) { onecat_comm_destroy(r.comm); });
    each([](Rank& r) {
      for (int j = 0; j < TP; ++j)
        if (j != r.dev.id) GPU(cudaDeviceDisablePeerAccess(j));
    });
    for (auto& rank : ranks) {
      rank->dev.bind();
      rank.reset();
    }
  }
  void capture() {
    for (int end : ends) {
      each([&](Rank& r) {
        bool ready{};
        OP(onecat_gqa_round_prepare(r.dev.st, &ready));
        REQUIRE(ready);
        Sample s(r.dev, r.dev.id, 0, Rows, Length);
        Sample::Case data(s, end);
        s.load(data);
        auto a = s.run(candidate(), data, 0);
        auto skip = read<uint16_t>(data.id + ".res", Rows * H);
        r.append(".attn", a);
        r.append(".skip", skip);
        upload(r.attn.data, a.data(), a.size());
        upload(r.residual.data, skip.data(), skip.size());
        GPU(cudaStreamSynchronize(nullptr));
        r.send();
        r.append(".part", r.dev.back(r.hidden.data, Rows * H));
      });
      each([](Rank& r) {
        r.receive(nullptr);
        r.append(".norm", r.dev.back(r.hidden.data, Rows * H));
        r.append(".res", r.dev.back(r.residual.data, Rows * H));
        r.append(".mid", r.dev.back(r.mid.data, Rows * D));
      });
      std::printf("captured all ranks behind %d tokens\n", end);
    }
    each([](Rank& r) {
      for (const auto& [name, data] : r.inputs) save(r.id + name, data);
    });
  }
};
// Keep the real work on both sides of the interval. The next exchange
// includes the next layer's four projections, with or without AHEADQ.
constexpr int Calls = 64;
struct Interval { Mark start, end; };
struct LayerReplay {
  Rank& r;
  Sample attention;
  Sample::Case prompt;
  Weight qkv, down, next;
  void *input, *skip, *post, *pre;
  Guarded q, g, k, v;
  Interval clock[Calls];
  bool ahead{};
  Words expected;
  LayerReplay(Rank& rank)
      : r(rank), attention(r.dev, r.dev.id, 0, r.m, Length), prompt(attention, ends[0]),
        qkv(r.dev, r.pack, "layers.0.self_attn.qkvg_proj", SplitWidth, H),
        down(r.dev, r.pack, matrix(D), H, D),
        next(r.dev, r.pack, "layers.1.self_attn.qkvg_proj", SplitWidth, H),
        q(r.m * O), g(r.m * O), k(r.m * Head), v(r.m * Head) {
    bool ready{};
    OP(onecat_gqa_round_prepare(r.dev.st, &ready));
    REQUIRE(ready);
    OP(onecat_nvfp4_push_sandwich_prepare(r.dev.st, &ahead));
    REQUIRE(TP == 2 || ahead);
    r.load();
    input = r.dev.put(read<uint16_t>(prompt.id + ".h", Rows * H));
    skip = r.dev.put(r.rows(".skip", 0));
    post = r.dev.put(r.pack.tensor("layers.0.post_feedforward_layernorm.weight", 2 * H));
    pre = r.dev.put(r.pack.tensor("layers.1.input_layernorm.weight", 2 * H));
    attention.load(prompt);
    attention.stage(prompt, 0);
  }
  void issue(Gated fn) {
    auto st = r.dev.stream;
    auto launch = candidate();
    for (int i = -1; i < Calls; ++i) {
      GPU(cudaMemcpyAsync(r.residual.data, skip, r.m * H * 2, cudaMemcpyDeviceToDevice, st));
      void* split[]{attention.q.data, attention.gate.data, attention.k.data, attention.v.data};
      qkv.run(r.dev, r.m, input, nullptr, nullptr, false, split);
      attention.apply(launch);
      r.out.run(r.dev, r.m, attention.out.data, r.hidden.data, &r.peers);
      if (i >= 0) clock[i].start.record(st);
      r.receive(fn);
      down.run(r.dev, r.m, r.mid.data, r.hidden.data, &r.peers);
      OnecatCommSandwichNormDesc n{r.hidden.data, r.residual.data, post, pre, nullptr,
                                  r.m, H, 1.e-8f, 1.e-5f, true, true, true};
      OnecatNvfp4Qpn2Split4Desc p{r.hidden.data, nullptr, next.codes, next.scales, next.gs,
          q.data, g.data, k.data, v.data, O, O, Head, Head, nullptr, 0, r.m, H};
      if (ahead) {
        OP(onecat_nvfp4_push_sandwich_split4(r.comm, &n, &p, r.dev.st));
      } else {
        OP(onecat_comm_1stage_push_sandwich_norm_fp16(r.comm, &n, r.dev.st));
        void* outputs[]{q.data, g.data, k.data, v.data};
        next.run(r.dev, r.m, r.hidden.data, nullptr, nullptr, false, outputs);
      }
      if (i >= 0) clock[i].end.record(st);
    }
  }
  void verify() {
    r.verify(".attn", attention.result(prompt, 0, false).data(), 0);
    r.mid.inspect(r.dev);
    r.verify(".mid", r.dev.back(r.mid.data, r.mid.words).data(), 0);
    Words current;
    for (auto* output : {&r.hidden, &r.residual, &q, &g, &k, &v}) {
      output->inspect(r.dev);
      auto words = r.dev.back(output->data, output->words);
      for (auto x : words) REQUIRE(std::isfinite(half_value(x)));
      REQUIRE(std::any_of(words.begin(), words.end(), [](uint16_t x) { return x & 0x7fff; }));
      current.insert(current.end(), words.begin(), words.end());
    }
    if (expected.empty()) expected = current;  // stock warm-up, before alternating
    REQUIRE(expected == current);
  }
};

void laps(const string& path, int m, Gated fn, bool screen) {
  Team team(path, m);
  std::array<std::unique_ptr<LayerReplay>, TP> replay;
  team.each([&](Rank& r) { replay[r.dev.id] = std::make_unique<LayerReplay>(r); });
  auto measure = [&](Gated arm, int batches) {
    OP(onecat_mg_arm_set(arm != nullptr));
    team.record(arm != nullptr, Calls + 1, [&](Rank& r) { replay[r.dev.id]->issue(arm); });
    double us = 0;
    for (int i = -1; i < batches; ++i) {
      team.workers([](Rank& r) {
        GPU(cudaGraphLaunch(r.exec, r.dev.stream));
        r.gen += 2 * (Calls + 1);
      });
      if (i < 0) continue;
      double last[Calls]{};
      team.each([&](Rank& r) {
        for (int j = 0; j < Calls; ++j) {
          const auto& t = replay[r.dev.id]->clock[j];
          last[j] = std::max(last[j], t.start.until(t.end));
        }
      });
      us += std::accumulate(last, last + Calls, 0.);
    }
    team.mail();
    team.each([&](Rank& r) { replay[r.dev.id]->verify(); });
    return us / (batches * Calls);
  };
  for (auto arm : {Gated{}, fn}) measure(arm, screen ? 16 : 64);
  int batches = screen ? 12 : 128;
  for (int lap = 0; lap < (screen ? 3 : 5); ++lap) {
    for (int j = 0; j < 2; ++j) {
      const bool on = (lap + j) % 2;
      double value = measure(on ? fn : nullptr, batches);
      std::printf("m %d lap %d %s us %.6f calls %d\n", m, lap + 1,
                  on ? "new" : "old", value, batches * Calls);
    }
  }
  team.each([&](Rank& r) {
    r.clear();
    replay[r.dev.id].reset();
  });
}
}  // namespace gate_test

int main(int argc, char** argv) {
  using namespace gate_test;
  std::setbuf(stdout, nullptr);
  if (argc == 1) {
    gate_test::addresses();
    return 0;
  }
  REQUIRE(argc == 3);
  const string mode = argv[1], path = argv[2];
  if (mode == "capture") Team(path, Rows).capture();
  else if (mode == "reference") {
    for (int rank = 0; rank < TP; ++rank) gate_test::reference(path, rank);
  } else if (mode == "screen" || mode == "control" || mode == "laps" || mode == "laps5") {
    laps(path, mode == "laps5" ? 5 : Rows, mode == "control" ? nullptr : gated(),
         mode == "control" || mode == "screen");
  } else if (mode == "off" || mode == "paired") {
    auto fn = gated();
    auto prepare = symbol<Prepare>("onecat_nvfp4_push_sandwich_gated_prepare");
    Team team(path, Rows);
    team.each([&](Rank& r) {
      bool active{};
      OP(prepare(r.dev.st, &active));
      REQUIRE(active == (mode == "paired"));
      auto n = r.norm();
      auto p = r.projection();
      auto reject = [&] { REQUIRE(fn(r.comm, &n, &p, r.dev.st) == ONECAT_ERR_UNSUPPORTED); };
      OP(onecat_mg_arm_set(0));
      reject();
      OP(onecat_mg_arm_set(1));
      if (!active) reject();
      n.recv_only = false;
      reject();
      n.recv_only = true;
      n.num_tokens = p.m = 9;
      reject();
      n.num_tokens = p.m = 16;
      reject();
    });
    team.check(nullptr, true);
    if (mode == "paired") team.check(fn, true);
    OP(onecat_mg_arm_set(0));
  } else if (mode == "stock" || mode == "edges" || mode == "check") {
    auto fn = mode == "stock" ? nullptr : gated();
    for (int m = 1; m <= Rows; ++m)
      if (mode != "edges" || m == 1 || m == Rows) Team(path, m).check(fn, mode == "edges");
  } else {
    fail("unknown mode " + mode);
  }
}

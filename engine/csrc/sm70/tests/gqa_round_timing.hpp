// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "gqa_round_test.hpp"

namespace round_test {
constexpr int Calls = 128;
struct Interval { Mark begin, pushed, received, end; };
enum class Compare { Maker, Merged };
enum class Clock { Layer, Stages, Screen };
struct TimedRank {
  Device dev;
  Sample sample;
  Pack pack;
  string prefix;
  Weight qkv;
  Compare comparison;
  std::unique_ptr<Weight> out, gate_up;
  std::unique_ptr<Guarded> mid;
  OnecatComm comm{};
  Mailbox mb;
  std::array<Interval, Calls> clock;
  cudaGraphExec_t exec{};
  void* attention[2]{};
  void *h, *y{}, *skip{}, *residual{}, *post{}, *pre{};
  Words expected[2], projected[2], activated[2];
  std::unique_ptr<Sample::Case> data;

  TimedRank(const string& path, int rank, int layer, int rows, bool push, Compare compare)
      : dev(rank), sample(dev, rank, layer, rows, Length), pack(path, rank),
        prefix("layers." + std::to_string(layer) + "."),
        qkv(dev, pack, prefix + "self_attn.qkvg_proj", SplitWidth, H), comparison(compare) {
    h = dev.alloc(rows * H * 2);
    if (push) {
      out = std::make_unique<Weight>(dev, pack, prefix + "self_attn.o_proj", H, O);
      y = dev.alloc(rows * H * 2);
      gate_up = std::make_unique<Weight>(dev, pack, prefix + "mlp.gate_up_proj", D * 2, H);
      mid = std::make_unique<Guarded>(rows * D);
      residual = dev.alloc(rows * H * 2);
      skip = dev.alloc(rows * H * 2);
      post = dev.put(pack.tensor(prefix + "post_attention_layernorm.weight", H * 2));
      pre = dev.put(pack.tensor(prefix + "pre_feedforward_layernorm.weight", H * 2));
    }
  }
  void select(int end, bool control) {
    data = std::make_unique<Sample::Case>(sample, end);
    const int first = Rows - sample.rows;
    const auto input = read<uint16_t>(data->id + ".h", Rows * H);
    upload(h, input.data() + first * H, sample.rows * H);
    if (comm) {
      const auto res = read<uint16_t>(data->id + ".res", Rows * H);
      upload(residual, res.data() + first * H, sample.rows * H);
    }
    sample.load(*data);
    for (int i = 0; i <= int(!control); ++i) {
      OP(onecat_mg_arm_set(i));
      expected[i] = sample.run(i || comparison != Compare::Maker ? candidate() : nullptr,
                               *data, first);
      projected[i].clear();
      activated[i].clear();
    }
    if (control) expected[1] = expected[0];
    sample.stage(*data, first);
  }
  void clear() {
    if (exec) GPU(cudaGraphExecDestroy(exec));
    exec = nullptr;
  }
  void record(int arm, bool control, bool report, Clock timer) {
    clear();
    attention[arm] = nullptr;
    OP(onecat_mg_arm_set(arm));
    Launch fn = comparison != Compare::Maker || (arm && !control) ? candidate() : nullptr;
    cudaGraph_t graph{};
    GPU(cudaStreamBeginCapture(dev.stream, cudaStreamCaptureModeThreadLocal));
    const int m = sample.rows;
    // The first receive absorbs the skew between host submissions to peers.
    // All measured iterations then have a preceding real exchange.
    for (int i = comm ? -1 : 0; i < Calls; ++i) {
      auto& tick = clock[std::max(i, 0)];
      if (comm) GPU(cudaMemcpyAsync(skip, residual, 2 * H * m, cudaMemcpyDeviceToDevice, dev.stream));
      void* split[] = {sample.q.data, sample.gate.data, sample.k.data, sample.v.data};
      qkv.run(dev, m, h, nullptr, nullptr, false, split);
      if (i >= 0) tick.begin.record(dev.stream);
      sample.apply(fn);
      if (out) out->run(dev, m, sample.out.data, y, comm ? &mb : nullptr);
      if (comm) {
        if (i >= 0 && timer == Clock::Stages) tick.pushed.record(dev.stream);
        OnecatCommSandwichNormDesc n{y, skip, post, pre, nullptr, m, H, 1.e-8f,
                                     1.e-5f, true, true, true};
        OP(onecat_comm_1stage_push_sandwich_norm_fp16(comm, &n, dev.st));
        if (i >= 0 && timer == Clock::Stages) tick.received.record(dev.stream);
        gate_up->run(dev, m, y, mid->data, nullptr, true);
      }
      if (i >= 0) tick.end.record(dev.stream);
    }
    GPU(cudaStreamEndCapture(dev.stream, &graph));
    size_t count{};
    GPU(cudaGraphGetNodes(graph, nullptr, &count));
    vector<cudaGraphNode_t> nodes(count);
    GPU(cudaGraphGetNodes(graph, nodes.data(), &count));
    int kernels = 0;
    const int per_call = (fn ? 2 : 4) + 3 * int(bool(comm));
    for (auto node : nodes) {
      cudaGraphNodeType kind{};
      GPU(cudaGraphNodeGetType(node, &kind));
      if (kind != cudaGraphNodeTypeKernel) continue;
      if (++kernels > per_call || dev.id || !report) continue;
      cudaKernelNodeParams p{};
      GPU(cudaGraphKernelNodeGetParams(node, &p));
      cudaFuncAttributes attr{};
      GPU(cudaFuncGetAttributes(&attr, p.func));
      const char* name{};
      GPU(cudaFuncGetName(&name, p.func));
      int resident{};
      GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &resident, p.func, p.blockDim.x, p.sharedMemBytes));
      if (string(name).find("gqa_round_kernel") != string::npos) {
        attention[arm] = p.func;
        REQUIRE(!attr.localSizeBytes);
        REQUIRE(int(p.gridDim.x * p.gridDim.y * p.gridDim.z) <= 80 * resident);
      }
      std::printf("%s blocks %u threads %u regs %d local %zu shared %zu resident %d\n",
          name, p.gridDim.x * p.gridDim.y * p.gridDim.z, p.blockDim.x, attr.numRegs,
          attr.localSizeBytes, attr.sharedSizeBytes, resident);
    }
    if (comparison == Compare::Merged && !dev.id && report) {
      REQUIRE(attention[arm]);
      if (arm) REQUIRE(attention[0] != attention[1]);
    }
    REQUIRE(kernels == (Calls + int(bool(comm))) * per_call);
    GPU(cudaGraphInstantiate(&exec, graph, 0));
    GPU(cudaGraphDestroy(graph));
    GPU(cudaGraphUpload(exec, dev.stream));
    dev.sync();
  }
  void verify(int arm) {
    REQUIRE(sample.result(*data, Rows - sample.rows, false) == expected[arm]);
    if (out) {
      auto result = dev.back(y, sample.rows * H);
      for (auto word : result) REQUIRE(std::isfinite(half_value(word)));
      if (projected[arm].empty()) projected[arm] = result;
      REQUIRE(projected[arm] == result);
    }
    if (mid) {
      mid->inspect(dev);
      auto result = dev.back(mid->data, mid->words);
      int live = 0;
      for (auto word : result) {
        REQUIRE(std::isfinite(half_value(word)));
        live += half_value(word) != 0.;
      }
      REQUIRE(live);
      if (activated[arm].empty()) activated[arm] = result;
      REQUIRE(activated[arm] == result);
    }
  }
};

struct Group {
  vector<std::unique_ptr<TimedRank>> ranks;
  void each(auto f) {
    for (auto& r : ranks) { r->dev.bind(); f(*r); }
  }
  Group(const string& path, int layer, int rows, bool push, bool control,
        Compare compare = Compare::Maker) {
    OnecatSession sessions[TP]{};
    OnecatComm comms[TP]{};
    for (int i = 0; i < (push ? TP : 1); ++i) {
      ranks.emplace_back(std::make_unique<TimedRank>(path, i, layer, rows, push, compare));
      sessions[i] = ranks.back()->dev.sess;
      if (!control) {
        bool ready = false;
        OP(symbol<Prepare>("onecat_gqa_round_prepare")(ranks.back()->dev.st, &ready));
        REQUIRE(ready);
      }
    }
    if (!push) return;
    OP(onecat_comm_create_local_p2p(sessions, TP, comms));
    each([&](TimedRank& r) {
      r.comm = comms[r.dev.id];
      r.mb.get(r.comm, r.dev.id);
    });
  }
  ~Group() {
    each([](TimedRank& r) { r.clear(); if (r.comm) onecat_comm_destroy(r.comm); });
    if (ranks.size() > 1) each([](TimedRank& r) {
      for (int peer = 0; peer < TP; ++peer)
        if (peer != r.dev.id) GPU(cudaDeviceDisablePeerAccess(peer));
    });
    for (auto& r : ranks) { r->dev.bind(); r.reset(); }
  }
  void launch() {
    // Submitting a graph with external events may block on its first
    // receive. Submit independently, as in the TP4 server and AHEADQ test.
    std::array<std::thread, TP> workers;
    for (size_t i = 0; i < ranks.size(); ++i) {
      workers[i] = std::thread([&, i] {
        auto& r = *ranks[i];
        r.dev.bind();
        GPU(cudaGraphLaunch(r.exec, r.dev.stream));
        r.dev.sync();
      });
    }
    for (size_t i = 0; i < ranks.size(); ++i) workers[i].join();
  }
  void laps(int end, bool control, Clock timer = Clock::Layer) {
    auto& s = ranks[0]->sample;
    each([&](TimedRank& r) { r.select(end, control); });
    const bool screen = ranks.size() == 1 || timer == Clock::Screen;
    const int batches = screen ? 6 : !s.layer || end == 2000 ? 72 : end == 30000 ? 56 : 40;
    for (int lap = 0; lap < (screen ? 3 : 5); ++lap) {
      double times[2]{};
      for (int side = 0; side < 2; ++side) {
        const int arm = side ^ (lap & 1);
        each([&](TimedRank& r) { r.record(arm, control, !lap, timer); });
        launch();
        each([&](TimedRank& r) { r.verify(arm); });
        double us = 0., pushed = 0., received = 0., gate = 0.;
        for (int b = 0; b < batches; ++b) {
          launch();
          std::array<double, Calls> worst{};
          each([&](TimedRank& r) {
            for (int i = 0; i < Calls; ++i) {
              auto& t = r.clock[i];
              worst[i] = std::max(worst[i], t.begin.until(t.end));
              if (timer == Clock::Stages) {
                pushed += t.begin.until(t.pushed);
                received += t.pushed.until(t.received);
                gate += t.received.until(t.end);
              }
            }
          });
          us += std::accumulate(worst.begin(), worst.end(), 0.);
        }
        REQUIRE(screen || us >= 500000.);
        times[arm] = us / (Calls * batches);
        if (timer == Clock::Stages) {
          double count = TP * Calls * batches;
          std::printf("stages %d %d %d %d %d %.6f %.6f %.6f\n", s.layer, s.rows, end, lap,
                      arm, pushed / count, received / count, gate / count);
        }
        each([&](TimedRank& r) { r.verify(arm); r.clear(); });
      }
      std::printf("pair %d %d %d %d %d %.7f %.7f\n", s.layer, s.rows, end, lap,
                  Calls * batches, times[0], times[1]);
    }
  }
};
}  // namespace round_test

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Included after Input. Match the second half of a long prompt pass, where
// the first half has already unpacked both weights into the workspace.
#pragma once
#include <nvml.h>

namespace prompt_test {
struct Replay {
  Input& x;
  Device& d;
  void* y;
  Pack pack;
  Weight qkvg, projection;
  OnecatGemmNvfp4Desc first, last;
  OnecatSplit4WayDesc split;
  OnecatQkNormRopeKvDesc norm;

  Replay(Input& in, const string& path)
      : x(in), d(x.dev), y(d.alloc(x.s.rows * H * 2)), pack(path, 0),
        qkvg(d, pack,"layers.3.self_attn.qkvg_proj", 2304, H),
        projection(d, pack,"layers.3.self_attn.o_proj", H, O) {
    const int m = x.s.rows;
    REQUIRE(m == 2048 && x.layer == 3 && x.s.end == 60000);
    void* input = d.put(read<uint16_t>("prompt.h", m * H));
    void* tmp = d.alloc(m * 2304 * 2);
    auto product = [&](const Weight& w, const void* src, void* dst) {
      const size_t bytes = size_t(w.n) * w.k * 2;
      return OnecatGemmNvfp4Desc{src, w.codes, w.scales, nullptr, w.gs, nullptr, dst,
          d.alloc(bytes), bytes, m, w.n, w.k, ONECAT_LAYOUT_NVFP4_QPN2, false};
    };
    first = product(qkvg, input, tmp);
    last = product(projection, x.out.data, y);
    split = {tmp, x.q.data, x.gate.data, d.alloc(m * Head * 2), d.alloc(m * Head * 2),
             m, O, O, Head, Head};
    vector<int> pos(m), slots(m);
    for (int r = 0; r < m; ++r) {
      pos[r] = x.s.end - m + r;
      slots[r] = x.index.at(pos[r] / Block) * Block + pos[r] % Block;
    }
    void* ones = d.put(Words(Head, 0x3c00));
    void* rope = d.alloc(x.s.end * Head * sizeof(float));
    OP(onecat_rope_init_fp64_cache(rope, x.s.end, Head, 500000., 1., d.st));
    norm = {split.out0, split.out2, split.out3, ones, ones, rope, d.put(pos), d.put(slots),
            x.k.data, x.v.data, nullptr, nullptr, m, 8, 1, Head, 0, Block,
            1.e-5f, false, true, ONECAT_KV_FP16};
    // Verify the kept-weight projection against the TP4 capture before timing.
    const auto expected_q = d.back(x.q.data, m * O);
    const auto expected_gate = d.back(x.gate.data, m * O);
    auto* k = reinterpret_cast<uint16_t*>(x.k.data) + slots.front() * Head;
    auto* v = reinterpret_cast<uint16_t*>(x.v.data) + slots.front() * Head;
    REQUIRE(slots.back() - slots.front() == m - 1 && std::is_sorted(slots.begin(), slots.end()));
    const auto expected_k = d.back(k, m * Head);
    const auto expected_v = d.back(v, m * Head);
    run(0, false);
    REQUIRE(d.back(x.q.data, m * O) == expected_q);
    REQUIRE(d.back(x.gate.data, m * O) == expected_gate);
    REQUIRE(d.back(k, m * Head) == expected_k);
    REQUIRE(d.back(v, m * Head) == expected_v);
    std::puts("layer projection reproduced Q, gate, K and V");
  }
  void run(int arm, bool unpacked = true) {
    OP(onecat_gemm_nvfp4_keep(d.sess, &first, unpacked, d.st));
    OP(onecat_split_4way_fp16(&split, d.st));
    OP(onecat_qk_norm_rope_kv_write(&norm, d.st));
    x.run(arm, true);
    OP(onecat_gemm_nvfp4_keep(d.sess, &last, unpacked, d.st));
  }
};

// Inspect the actual launched graph, including the split and combine.
// Time ordinary launches below, as in the prompt pass.
inline const void* identify(Input& x, int arm) {
  auto& d = x.dev;
  x.once(arm, true);
  cudaGraph_t graph{};
  GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
  x.run(arm, true);
  GPU(cudaStreamEndCapture(d.stream, &graph));
  size_t n{};
  GPU(cudaGraphGetNodes(graph, nullptr, &n));
  vector<cudaGraphNode_t> nodes(n);
  GPU(cudaGraphGetNodes(graph, nodes.data(), &n));
  const void* fn = nullptr;
  REQUIRE(n >= 2);
  for (auto node : nodes) {
    cudaKernelNodeParams p{};
    GPU(cudaGraphKernelNodeGetParams(node, &p));
    const char* symbol{};
    GPU(cudaFuncGetName(&symbol, p.func));
    cudaFuncAttributes attr{};
    GPU(cudaFuncGetAttributes(&attr, p.func));
    int resident = 0;
    GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, p.func, p.blockDim.x, p.sharedMemBytes));
    REQUIRE(attr.localSizeBytes == 0 && resident > 0);
    if (string(symbol).find("fa2_prefill_d128_kernel") != string::npos) fn = p.func;
    std::printf("arm %d grid %ux%u regs %d shared %u resident %d %s\n", arm,
                p.gridDim.x, p.gridDim.y, attr.numRegs, p.sharedMemBytes, resident, symbol);
  }
  GPU(cudaGraphDestroy(graph));
  REQUIRE(fn);
  return fn;
}

// NVML comes with the installed driver. Resolve it only for hardware timings.
struct Meter {
  void* lib;
  nvmlDevice_t card{};
  decltype(&nvmlDeviceGetTotalEnergyConsumption) energy{};
  decltype(&nvmlDeviceGetClockInfo) clock{};
  template<class F> F get(const char* name) {
    auto f = reinterpret_cast<F>(dlsym(lib, name));
    REQUIRE(f);
    return f;
  }
  Meter() : lib(dlopen("libnvidia-ml.so.1", RTLD_NOW)) {
    REQUIRE(lib);
    REQUIRE(get<decltype(&nvmlInit_v2)>("nvmlInit_v2")() == NVML_SUCCESS);
    char bus[32];
    GPU(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));
    auto lookup = get<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>("nvmlDeviceGetHandleByPciBusId_v2");
    REQUIRE(lookup(bus, &card) == NVML_SUCCESS);
    energy = get<decltype(energy)>("nvmlDeviceGetTotalEnergyConsumption");
    clock = get<decltype(clock)>("nvmlDeviceGetClockInfo");
  }
  unsigned long long millijoules() const {
    unsigned long long value{};
    REQUIRE(energy(card, &value) == NVML_SUCCESS);
    return value;
  }
  ~Meter() {
    REQUIRE(get<decltype(&nvmlShutdown)>("nvmlShutdown")() == NVML_SUCCESS);
    REQUIRE(dlclose(lib) == 0);
  }
};

inline void laps(Input& x, const char* path, bool control) {
  auto& d = x.dev;
  const auto a = identify(x, 0), b = identify(x, 1);
  std::printf("route %s %s\n", name(x.layer, x.s).c_str(), a == b ? "same" : "distinct");
  REQUIRE((a == b) == control);
  Meter meter;
  std::unique_ptr<Replay> layer;
  if (path) layer = std::make_unique<Replay>(x, path);
  auto run = [&](int arm) {
    if (layer) layer->run(arm);
    else x.run(arm, true);
  };
  auto check = [&]() {
    auto out = x.result();
    if (layer) {
      auto y = d.back(layer->y, x.s.rows * H);
      REQUIRE(std::any_of(y.begin(), y.end(), [](uint16_t v) { return (v & 0x7fff) != 0; }));
      REQUIRE(std::none_of(y.begin(), y.end(), [](uint16_t v) { return (v & 0x7c00) == 0x7c00; }));
      out.insert(out.end(), y.begin(), y.end());
    }
    return out;
  };
  Words expected[2];
  for (int arm : {0, 1}) { run(arm); expected[arm] = check(); }
  Mark lo, hi;
  const int n = layer ? 48 : x.layer == 0 ? 512 :
      std::max(20, int(3000000000LL / (int64_t(x.s.rows) * x.s.end)));
  for (int i = 0; i < n * 2; ++i) run(i % 2);
  d.sync();
  for (int lap = 0; lap < 5; ++lap) {
    for (int i : {0, 1}) {
      const int arm = i ^ (lap & 1);
      GPU(cudaMemsetAsync(x.out.data, 0xff, 2 * x.out.words, d.stream));
      d.sync();
      auto start = meter.millijoules();
      GPU(cudaEventRecord(lo.event, d.stream));
      for (int r = 0; r < n; ++r) run(arm);
      GPU(cudaEventRecord(hi.event, d.stream));
      d.sync();
      const auto energy = meter.millijoules() - start;
      unsigned mhz{};
      REQUIRE(meter.clock(meter.card, NVML_CLOCK_SM, &mhz) == NVML_SUCCESS);
      REQUIRE(check() == expected[arm]);
      const double us = lo.until(hi);
      std::printf("LAP %s %s %d %d %.6f us n %d %u MHz %.2f W %.3f mJ\n",
          layer ? "layer" : "attention", name(x.layer, x.s).c_str(), lap, arm, us / n, n, mhz,
          1000. * energy / us, double(energy) / n);
    }
  }
}
}  // namespace prompt_test

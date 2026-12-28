// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Replay both ways of finishing a two-card greedy verification. Record logits
// with word_record.cpp. CPU checks include ties between shards and within one.
#include "mapped_test_buffers.hpp"

namespace words {
using namespace push_test;
constexpr int N = 101120, V = 202048, Recorded = 128, Limit = 512;
using Bits = vector<uint16_t>;
struct Scores {
  Bits shard[2];
  Scores() {
    for (int r : {0, 1})
      shard[r] = read<uint16_t>("words" + std::to_string(r) + ".bin", Recorded * N);
  }
};

struct Answer {
  float score = -INFINITY;
  int id = 0;
  void visit(float value, int candidate) {
    if (value > score) {
      score = value;
      id = candidate;
    }
  }
};
struct Batch {
  int m;
  Bits a[2];
  vector<Answer> expected;
  Batch(const Scores& x, int rows, int first, bool tie = false)
      : m(rows), expected(rows) {
    for (int rank : {0, 1}) {
      a[rank].resize(m * N);
      for (int j = 0; j < m; ++j) {
        auto* p = &a[rank][j * N];
        auto* in = &x.shard[tie ? 0 : rank][((first + j) % Recorded) * N];
        std::copy_n(in, N, p);
        if (tie) {
          // Repeat the same 8192 scores on either side of a warp boundary.
          std::copy_n(in, 8192, p + 8192);
          std::fill(p + 16384, p + N, 0xfc00);
        }
        for (int t = 0; t < N && rank * N + t < V; ++t)
          expected[j].visit(__half2float(__ushort_as_half(p[t])), rank * N + t);
        if (rank) REQUIRE(std::isfinite(expected[j].score));
      }
    }
  }
};

struct Output {
  size_t bytes;
  EndMapping storage;
  uint8_t* data;
  explicit Output(size_t len) : bytes(len), storage(bytes + 256), data(storage.data + 128) {
    GPU(cudaMemset(storage.data, 0xa5, bytes + 256));
  }
  template <class T> T* as() { return reinterpret_cast<T*>(data); }
  void check(Device& d) {
    REQUIRE(d.back(storage.data, 64) == Bits(64, 0xa5a5));
    REQUIRE(d.back(data + bytes, 64) == Bits(64, 0xa5a5));
  }
};
struct Run {
  Device& d;
  OnecatComm comm;
  int m;
  EndMapping a, map{4 * N};
  Output vals, ids, vv, ii, packed, answer;
  cudaGraphExec_t exec[2]{};
  Mark begin, end;
  Run(Device& device, OnecatComm c, int rows, bool broken)
      : d(device), comm(c), m(rows), a(2 * m * N), vals(4 * m), ids(4 * m),
        vv(8 * m), ii(8 * m), packed(8 * m), answer(4 * m) {
    vector<int32_t> index(N);
    std::iota(index.begin(), index.end(), broken ? 1 : d.id * N);
    GPU(cudaMemcpy(map.data, index.data(), 4 * N, cudaMemcpyHostToDevice));
    GPU(cudaStreamSynchronize(nullptr));
  }
  ~Run() {
    for (auto graph : exec) if (graph) GPU(cudaGraphExecDestroy(graph));
  }
  void load(const Batch& b) {
    GPU(cudaMemcpyAsync(a.data, b.a[d.id].data(), m * N * 2, cudaMemcpyHostToDevice, d.stream));
    GPU(cudaMemsetAsync(answer.data, 0xff, 4 * m, d.stream));
    d.sync();
  }
  void run(bool single) {
    if (d.id) {
      OnecatLogitSoftcapDesc tail{a.data, m, N, N, V, 0, false};
      OP(onecat_logit_softcap_mask_fp16(&tail, d.st));
    }
    if (single) {
      OP(onecat_local_argmax_remap_fp16(a.data, reinterpret_cast<int32_t*>(map.data),
                                          packed.data, m, N, d.st));
      OP(onecat_comm_top1x_argmax(comm, packed.data, answer.as<int32_t>(), m, d.st));
    } else {
      OP(onecat_local_argmax_fp16(a.data, vals.as<float>(), ids.as<int32_t>(), m, N, d.id * N, d.st));
      OP(onecat_comm_all_gather(comm, vals.data, vv.data, m, ONECAT_DTYPE_FP32, d.st));
      OP(onecat_comm_all_gather(comm, ids.data, ii.data, m, ONECAT_DTYPE_INT32, d.st));
      OP(onecat_reduce_local_argmax(vv.as<float>(), ii.as<int32_t>(), answer.as<int32_t>(), 2, m, d.st));
    }
  }
  void verify(const Batch& b) {
    d.sync();
    vector<int> out(m);
    GPU(cudaMemcpy(out.data(), answer.data, 4 * m, cudaMemcpyDeviceToHost));
    for (int j = 0; j < m; ++j) {
      if (out[j] != b.expected[j].id)
        fail("rank " + std::to_string(d.id) + " row " + std::to_string(j) +
             " expected " + std::to_string(b.expected[j].id) + " got " + std::to_string(out[j]));
    }
    for (auto buf : {&vals, &ids, &vv, &ii, &packed, &answer}) buf->check(d);
  }
  void record(bool single) {
    cudaGraph_t graph{};
    GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 32; ++i) run(single);
    GPU(cudaStreamEndCapture(d.stream, &graph));
    GPU(cudaGraphInstantiate(&exec[single], graph, 0));
    GPU(cudaGraphDestroy(graph));
  }
};
struct Team {
  Device d[2]{Device(0), Device(1)};
  OnecatComm comm[2]{};
  std::unique_ptr<Run> runs[2];
  Team() {
    OnecatSession sess[] = {d[0].sess, d[1].sess};
    OP(onecat_comm_create_local_p2p(sess, 2, comm));
  }
  ~Team() {
    for (int r : {0, 1}) {
      d[r].bind();
      runs[r].reset();
      onecat_comm_destroy(comm[r]);
    }
  }
  template <class F> void each(F fn) {
    for (int r : {0, 1}) {
      d[r].bind();
      fn(*runs[r]);
    }
  }
  void test(const Scores& x, int m, const string& mode) {
    for (int r : {0, 1}) {
      d[r].bind();
      runs[r] = std::make_unique<Run>(d[r], comm[r], m, mode == "broken");
    }
    int count = mode == "check" ? (m <= 8 ? 8 : 2) : 1;
    for (int i = 0; i <= count; ++i) {
      Batch b(x, m, i < count ? Recorded - i : 0, i == count);
      for (bool single : {false, true}) {
        each([&](Run& r) { r.load(b); });
        each([&](Run& r) { r.run(single); });
        each([&](Run& r) { r.verify(b); });
      }
    }
    std::printf("%d rows, both ranks agree with CPU, including ties\n", m);
    if (mode != "laps") return;
    Batch b(x, m, 0);
    each([&](Run& r) { r.load(b); r.record(false); r.record(true); });
    constexpr int Repeat = 64;
    for (int lap = 0; lap <= 5; ++lap) {
      double time[2]{};
      for (int arm : {lap % 2, 1 - lap % 2}) {
        each([](Run& r) { GPU(cudaEventRecord(r.begin.event, r.d.stream)); });
        for (int i = 0; i < Repeat; ++i)
          each([&](Run& r) { GPU(cudaGraphLaunch(r.exec[arm], r.d.stream)); });
        each([](Run& r) { GPU(cudaEventRecord(r.end.event, r.d.stream)); });
        each([&](Run& r) {
          r.verify(b);
          time[arm] = std::max(time[arm], r.begin.until(r.end) / (Repeat * 32));
        });
      }
      if (lap) std::printf("pair %d %d %.5f %.5f\n", m, lap, time[0], time[1]);
    }
  }
};
}  // namespace words

int main(int argc, char** argv) {
  using namespace words;
  if (argc == 1) {
    REQUIRE(2 * N - V == 192 && N % 8 == 0);
    Answer a;
    a.visit(-5.f, 7);
    a.visit(-2.f, N - 1);
    a.visit(-2.f, N);
    REQUIRE(a.id == N - 1);
    return 0;
  }
  REQUIRE(argc == 2);
  const string mode(argv[1]);
  Scores x;
  if (mode == "reference") {
    Batch b(x, Recorded, 0);
    int upper = 0;
    for (const auto& a : b.expected) upper += a.id >= N;
    REQUIRE(upper > 0 && upper < Recorded);
    std::printf("CPU, rank 0 won %d, rank 1 won %d\n", Recorded - upper, upper);
    return 0;
  }
  Team t;
  if (mode == "edges") {
    t.test(x, 1, mode);
    t.test(x, Limit, mode);
  } else if (mode == "check") {
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, Limit}) t.test(x, m, mode);
  } else if (mode == "laps" || mode == "broken") {
    t.test(x, 8, mode);
  } else fail("unknown test");
}

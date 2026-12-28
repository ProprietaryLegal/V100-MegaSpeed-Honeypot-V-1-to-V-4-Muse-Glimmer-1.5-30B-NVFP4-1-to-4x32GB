// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// CTest runs the address checks. For the TP4 test run "capture PACK" on
// stock, "reference PACK" on the CPU, then "edges", "check" and "laps".
// Use the TSV indexes and prompt described in nvfp4_ahead_fixture.hpp.
#include "nvfp4_ahead_fixture.hpp"
#include "mapped_test_buffers.hpp"

#include <dlfcn.h>
#include <thread>

namespace {
using namespace push_test;
constexpr int N = 2304;
constexpr int widths[] = {O, O, 128, 128};
constexpr char projection[] = "layers.1.self_attn.qkvg_proj";
using Fused = OnecatStatus (*)(OnecatComm, const OnecatCommSandwichNormDesc*,
                                const OnecatNvfp4Qpn2Split4Desc*, OnecatStream);

Fused candidate() {
  auto fn = reinterpret_cast<Fused>(dlsym(RTLD_DEFAULT, "onecat_nvfp4_push_sandwich_split4"));
  if (!fn) fail(dlerror());
  return fn;
}

using Words = vector<uint16_t>;

double fp16(uint16_t word) {
  return __half2float(__half(__half_raw{word}));
}

void addresses() {
  vector<uint8_t> weights(N * H / 16);
  for (int tile = 0; tile < N / 32; ++tile)
    for (int t = 0; t < 512; ++t)
      for (int i = 0; i < 26; ++i) {
        int at = ((tile * 416 + (t / 32) * 26 + i) * 32) + t % 32;
        REQUIRE(!weights.at(at)++);
        int c = 32 * tile + (t % 16 / 4) * 8 + t % 4 + (t % 32 / 16) * 4;
        REQUIRE(c >= 32 * tile && c < 32 * (tile + 1));
      }
  REQUIRE(std::count(weights.begin(), weights.end(), 1) == int(weights.size()));
  for (int m = 1; m <= Rows; ++m) {
    vector<uint8_t> hidden(m * H / 8), output(m * N);
    for (int row = 0; row < m; ++row)
      for (int t = 0; t < 512; ++t)
        for (int j = t; j < 832; j += 512)
          REQUIRE(!hidden.at(row * 832 + j)++);
    int base = 0;
    for (int w : widths) {
      for (int b = 0; b < w / 32; ++b)
        for (int e = 0; e < m * 32; ++e)
          REQUIRE(!output.at(base + e / 32 * w + b * 32 + e % 32)++);
      base += m * w;
    }
    for (auto& v : {hidden, output})
      REQUIRE(std::count(v.begin(), v.end(), 1) == int(v.size()));
  }
  std::printf("%zu weights, 1 to 8 rows, 4 outputs, all addresses covered\n", weights.size());
}

// Decode row-major E2M1 and E4M3 directly, independently of the pack
// permutation, tensor cores, reduction tree and FP16 scaling trick.
void reference(const string& path, int rank) {
  const Pack pack(path, rank);
  const Raw w(pack, projection, N, H);
  const string id = std::to_string(rank);
  auto input = read<uint16_t>(id + ".hidden", Rows * H);
  vector<double> a(input.size());
  std::transform(input.begin(), input.end(), a.begin(), fp16);
  vector<double> sums(Rows * N);
  constexpr double lut[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
  int col = 0;
  for (int part = 0; part < 4; ++part) {
    const int width = widths[part];
    auto old = read<uint16_t>(id + ".part" + std::to_string(part), Rows * width);
    double norm = 0, err = 0;
    size_t live = 0;
    for (int j = 0; j < width; ++j, ++col) {
      double dot[Rows]{}, magnitude[Rows]{};
      for (int i = 0; i < H; i += 16) {
        int s = w.scales[(col * H + i) / 16], e = (s >> 3) & 15;
        double scale = (s & 128 ? -1 : 1) *
            (e ? std::ldexp(1. + (s & 7) / 8., e - 7) : (s & 7) / 512.);
        for (int t = i; t < i + 16; ++t) {
          int x = w.codes[(col * H + t) / 2] >> (4 * (t & 1));
          double weight = lut[x & 7] * (x & 8 ? -scale : scale);
          for (int r = 0; r < Rows; ++r) {
            double v = a[r * H + t] * weight;
            dot[r] += v;
            magnitude[r] += std::abs(v);
          }
        }
      }
      for (int r = 0; r < Rows; ++r) {
        double y = fp16(old[r * width + j]), ref = dot[r] * w.gs;
        sums[r * N + col] = ref;
        const double bound = std::abs(ref) * (4.9e-4 + 2e-7)
                             + magnitude[r] * w.gs * 4.8e-7 + 3e-8;
        REQUIRE(std::isfinite(y) && std::isfinite(ref) && std::abs(y - ref) <= bound);
        norm += ref * ref;
        err += (y - ref) * (y - ref);
        live += y != 0;
      }
    }
    REQUIRE(norm > 0 && live);
    std::printf("rank %d part %d FP64 nonzero %zu/%zu relative L2 %.8g\n",
                rank, part, live, old.size(), std::sqrt(err / norm));
  }
  REQUIRE(col == N);
  save(id + ".fp64", sums);
}

constexpr int Guard = 128;
constexpr uint16_t Poison = 0xffff;
struct Target {
  EndMapping storage;
  uint8_t* data;
  int count;
  explicit Target(int n) : storage(2 * (n + 2 * Guard)),
                           data(storage.data + 2 * Guard), count(n) {}
  void clear(cudaStream_t st) {
    GPU(cudaMemsetAsync(storage.data, 0xff, 2 * (count + 2 * Guard), st));
  }
  void check(Device& dev, const vector<uint16_t>& want, bool active) const {
    const auto buf = dev.back(storage.data, count + 2 * Guard);
    for (int i = -Guard; i < count + Guard; ++i) {
      const bool inside = i >= 0 && i < count;
      const uint16_t expected = active && inside ? want.at(i) : Poison;
      if (buf[i + Guard] != expected) {
        std::fprintf(stderr, "word %d got %04x expected %04x\n",
                     i, buf[i + Guard], expected);
        fail(inside ? "output or mailbox differs" : "guard changed");
      }
    }
  }
};
Words rotate(const Words& x, int m, int shift) {
  int n = int(x.size()) / Rows;
  Words y(m * n);
  for (int row = 0; row < m; ++row)
    std::copy_n(x.data() + ((row + shift) % Rows) * n, n, y.data() + row * n);
  return y;
}

__global__ void delay_rank(unsigned ns) {
  unsigned long long start, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - start < ns);
}

// Bind the device before constructing *or destroying* its mappings and events.
struct Rank {
  Device dev;
  int m;
  string id;
  Pack pack;
  EndMapping codes{N * H / 2}, scales{N * H / 16}, mid, initial;
  EndMapping post{2 * H}, pre{2 * H};
  Weight next, down;
  Target hidden, residual;
  Target out[4];
  OnecatComm comm{};
  Mailbox mb;
  OnecatQkNormRopeKvDesc kv{};
  Words activations, residual_in, hidden_out, residual_out, parts[4];
  vector<double> oracle;
  uint32_t generation{};
  cudaGraphExec_t exec{};
  size_t checked{};

  Rank(const string& path, int rank, int rows)
      : dev(rank), m(rows), id(std::to_string(rank)), pack(path, rank),
        mid(m * D * 2), initial(m * H * 2),
        next(dev, pack, projection, N, H, codes.data, scales.data),
        down(dev, pack, matrix(D), H, D), hidden(m * H), residual(m * H),
        out{Target(m * O), Target(m * O), Target(m * 128), Target(m * 128)},
        activations(read<uint16_t>(id + ".mid", Rows * D)),
        residual_in(read<uint16_t>(id + ".res", Rows * H)),
        hidden_out(read<uint16_t>(id + ".hidden", Rows * H)),
        residual_out(read<uint16_t>(id + ".updated", Rows * H)),
        oracle(read<double>(id + ".fp64", Rows * N)) {
    int col = 0;
    for (int i = 0; i < 4; ++i) {
      const int width = widths[i];
      parts[i] = read<uint16_t>(id + ".part" + std::to_string(i), Rows * width);
      double norm = 0, error = 0;
      for (int j = 0; j < Rows * width; ++j) {
        const double f = oracle[(j / width) * N + col + j % width];
        double diff = fp16(parts[i][j]) - f;
        norm += f * f;
        error += diff * diff;
      }
      REQUIRE(norm > 0 && std::sqrt(error / norm) < 0.0005);
      col += width;
    }
    auto upload = [&](EndMapping& where, const string& key) {
      auto w = pack.tensor(key + ".weight", H * 2);
      GPU(cudaMemcpyAsync(where.data, w.data(), w.size(), cudaMemcpyHostToDevice, dev.stream));
      dev.sync();
    };
    upload(post, "layers.0.post_feedforward_layernorm");
    upload(pre, "layers.1.input_layernorm");
    std::ifstream file("tokens");
    vector<int> ids(std::istream_iterator<int>{file}, {});
    int len = int(ids.size());
    REQUIRE(file.eof() && len >= Rows);
    vector<int> pos(m), slots(m);
    std::iota(pos.begin(), pos.end(), len - Rows);
    std::iota(slots.begin(), slots.end(), 0);
    auto* ones = dev.put(Words(128, 0x3c00));
    auto* rope = dev.alloc(len * 128 * sizeof(float));
    OP(onecat_rope_init_fp64_cache(rope, len, 128, 500000., 1., dev.st));
    kv = {out[0].data, out[2].data, out[3].data, ones, ones, rope, dev.put(pos), dev.put(slots),
          dev.alloc(Block * 128 * 2), dev.alloc(Block * 128 * 2), nullptr, nullptr,
          m, 8, 1, 128, 128, Block, 1e-5f, false, true, ONECAT_KV_FP16};
    stage(0);
  }

  void stage(int shift) {
    auto a = rotate(activations, m, shift), r = rotate(residual_in, m, shift);
    GPU(cudaMemcpyAsync(mid.data, a.data(), a.size() * 2, cudaMemcpyHostToDevice, dev.stream));
    GPU(cudaMemcpyAsync(initial.data, r.data(), r.size() * 2, cudaMemcpyHostToDevice, dev.stream));
    hidden.clear(dev.stream);
    residual.clear(dev.stream);
    for (auto& p : out) p.clear(dev.stream);
    dev.sync();
  }

  void reset() {
    GPU(cudaMemcpyAsync(residual.data, initial.data, m * H * 2, cudaMemcpyDeviceToDevice, dev.stream));
  }

  void project() { down.run(dev, m, mid.data, hidden.data, &mb); }

  void check_switch(bool configured) {
    using Prepare = OnecatStatus (*)(OnecatStream, bool*);
    auto prepare = reinterpret_cast<Prepare>(dlsym(RTLD_DEFAULT, "onecat_nvfp4_push_sandwich_prepare"));
    if (!prepare) fail(dlerror());
    bool enabled = false;
    OP(prepare(dev.st, &enabled));
    REQUIRE(enabled == configured);
  }

  void pair(Fused fn) {
    OnecatCommSandwichNormDesc norm{hidden.data, residual.data, post.data, pre.data,
                                    nullptr, m, H, 1e-8f, 1e-5f, true, true, true};
    if (fn) {
      OnecatNvfp4Qpn2Split4Desc split{hidden.data, nullptr, codes.data, scales.data,
          next.gs, out[0].data, out[1].data, out[2].data, out[3].data,
          O, O, 128, 128, nullptr, 0, m, H};
      OP(fn(comm, &norm, &split, dev.st));
    } else {
      OP(onecat_comm_1stage_push_sandwich_norm_fp16(comm, &norm, dev.st));
      void* split[] = {out[0].data, out[1].data, out[2].data, out[3].data};
      next.run(dev, m, hidden.data, nullptr, nullptr, false, split);
    }
  }

  void verify(int shift, bool after_kv) {
    uint32_t gen{};
    GPU(cudaMemcpy(&gen, mb.gen, sizeof(gen), cudaMemcpyDeviceToHost));
    REQUIRE(gen == generation);
    hidden.check(dev, rotate(hidden_out, m, shift), true);
    residual.check(dev, rotate(residual_out, m, shift), true);
    checked += m * H * 2;
    for (int i = 0; i < 4; ++i) {
      if (after_kv && (i == 0 || i == 2)) continue;
      out[i].check(dev, rotate(parts[i], m, shift), true);
      checked += m * widths[i];
    }
  }

  Words final_words() {
    Words result;
    for (void* p : {kv.q, kv.k, kv.k_cache, kv.v_cache}) {
      const auto w = dev.back(p, m * (p == kv.q ? O : 128));
      REQUIRE(std::any_of(w.begin(), w.end(), [](uint16_t x) { return x & 0x7fff; }));
      for (auto x : w) REQUIRE(std::isfinite(fp16(x)));
      result.insert(result.end(), w.begin(), w.end());
    }
    return result;
  }
};

struct Team {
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
      r.mb.get(r.comm, r.dev.id);
      GPU(cudaMemcpy(&r.generation, r.mb.gen, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    });
  }
  void clear() {
    each([](Rank& r) {
      if (r.exec) GPU(cudaGraphExecDestroy(r.exec));
      r.exec = nullptr;
    });
  }
  ~Team() {
    clear();
    each([](Rank& r) { onecat_comm_destroy(r.comm); });
    // Each shape owns its own group. Undo its process-local peer grants
    // before the next group calls cudaDeviceEnablePeerAccess.
    each([](Rank& r) {
      for (int peer = 0; peer < TP; ++peer)
        if (peer != r.dev.id) GPU(cudaDeviceDisablePeerAccess(peer));
    });
    for (auto& r : ranks) {
      r->dev.bind();
      r.reset();
    }
  }

  void record(int launches, auto body) {
    clear();
    each([&](Rank& r) {
      cudaGraph_t graph{};
      GPU(cudaStreamBeginCapture(r.dev.stream, cudaStreamCaptureModeThreadLocal));
      body(r);
      GPU(cudaStreamEndCapture(r.dev.stream, &graph));
      size_t n{};
      GPU(cudaGraphGetNodes(graph, nullptr, &n));
      vector<cudaGraphNode_t> nodes(n);
      GPU(cudaGraphGetNodes(graph, nodes.data(), &n));
      int kernels = 0;
      for (auto node : nodes) {
        cudaGraphNodeType type;
        GPU(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        ++kernels;
        if (launches != 1 || r.dev.id) continue;
        cudaKernelNodeParams p{};
        GPU(cudaGraphKernelNodeGetParams(node, &p));
        cudaFuncAttributes attr{};
        GPU(cudaFuncGetAttributes(&attr, p.func));
        int resident{};
        GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, p.func, p.blockDim.x, p.sharedMemBytes));
        const char* name{};
        GPU(cudaFuncGetName(&name, p.func));
        std::printf("m %d %s blocks %u threads %u regs %d smem %zu local %zu resident %d\n",
                    r.m, name, p.gridDim.x, p.blockDim.x, attr.numRegs,
                    attr.sharedSizeBytes, attr.localSizeBytes, resident);
        REQUIRE(!attr.localSizeBytes && attr.numRegs <= 128 && resident > 0);
        REQUIRE(p.gridDim.x <= 80u * resident);
      }
      REQUIRE(kernels == launches);
      GPU(cudaGraphInstantiate(&r.exec, graph, 0));
      GPU(cudaGraphDestroy(graph));
      GPU(cudaGraphUpload(r.exec, r.dev.stream));
      r.dev.sync();
    });
  }

  void launch(int calls) {
    std::array<std::thread, TP> workers;
    for (int i = 0; i < TP; ++i) {
      workers[i] = std::thread([&, i] {
        auto& r = *ranks[i];
        r.dev.bind();
        GPU(cudaGraphLaunch(r.exec, r.dev.stream));
        r.dev.sync();
        r.generation += calls;
      });
    }
    for (auto& w : workers) w.join();
  }

  void mail() {
    for (auto& r : ranks)
      for (int p = 0; p < TP - 1; ++p) {
        auto& peer = ranks[(r->dev.id + p + 1) % TP]->dev;
        for (auto& slot : r->mb.slot) {
          const auto data = peer.back(slot[p], r->m * H);
          REQUIRE(std::all_of(data.begin(), data.end(), [](uint16_t x){ return x == 0x7f7f; }));
        }
      }
  }

  void check(Fused fn, bool quick) {
    // Send from all four devices before the first receiver, including under
    // memcheck. The timed chain below exercises overlapping send and receive.
    OP(onecat_mg_arm_set(fn ? 1 : 0));
    record(fn ? 1 : 2, [&](Rank& r) { r.pair(fn); });
    for (int i = 0; i < (quick ? 1 : Rows + 20); ++i) {
      int shift = i < Rows ? i : 0;
      each([&](Rank& r) { r.stage(shift); r.reset(); r.project(); });
      each([](Rank& r) { r.dev.sync(); });
      launch(1);
      each([&](Rank& r) { r.verify(shift, false); });
      mail();
    }
    size_t count = 0;
    each([&](Rank& r) { count += r.checked; });
    std::printf("m %d exact %zu words, guards, both mailbox slots, generation\n", ranks[0]->m, count);
  }
};

constexpr int Calls = 128;
struct Interval { Mark start, end; };
struct Timing {
  Team& team;
  std::array<std::unique_ptr<std::array<Interval, Calls>>, TP> marks;
  std::array<Words, TP> expected;
  Timing(Team& t) : team(t) {
    team.each([&](Rank& r) {
      marks[r.dev.id] = std::make_unique<std::array<Interval, Calls>>();
    });
  }
  ~Timing() {
    team.clear();
    team.each([&](Rank& r) { marks[r.dev.id].reset(); });
  }

  // Different topology precludes GraphExecUpdate. Reuse the events, with
  // only one graph instantiated at a time. Control records stock both ways.
  void prepare(Fused fn, bool late, bool screen) {
    const int kernels = (fn ? 2 : 3) + int(late) + int(!screen);
    OP(onecat_mg_arm_set(fn ? 1 : 0));
    team.record(3 + Calls * kernels, [&](Rank& r) {
      auto st = r.dev.stream;
      r.reset();
      r.project();
      r.pair(nullptr);  // bring the four ranks together, outside the clocks
      for (auto& s : *marks[r.dev.id]) {
        r.reset();
        if (late) delay_rank<<<1, 1, 0, st>>>(r.dev.id == TP - 1 ? 5000 : 0);
        s.start.record(st);
        r.project();
        r.pair(fn);
        if (!screen) OP(onecat_qk_norm_rope_kv_write(&r.kv, r.dev.st));
        s.end.record(st);
      }
    });
    team.launch(Calls + 1);
    verify(screen);
  }

  void verify(bool screen) {
    team.each([&](Rank& r) {
      r.verify(0, !screen);
      if (!screen) {
        auto& want = expected[r.dev.id];
        auto words = r.final_words();
        if (want.empty()) want = words;
        REQUIRE(want == words);
      }
    });
    team.mail();
  }

  double measure(int batches, bool screen) {
    double time = 0;
    for (int b = 0; b < batches; ++b) {
      team.launch(Calls + 1);
      std::array<double, Calls> worst{};
      team.each([&](Rank& r) {
        for (int i = 0; i < Calls; ++i) {
          const auto& s = (*marks[r.dev.id])[i];
          worst[i] = std::max(worst[i], s.start.until(s.end));
        }
      });
      time += std::accumulate(worst.begin(), worst.end(), 0.);
    }
    verify(screen);
    return time / (Calls * batches);
  }
};

void compare(const string& path, int m, bool late, bool screen, Fused fn) {
  Team team(path, m);
  Timing timer(team);
  for (auto arm : {Fused{}, fn}) {
    timer.prepare(arm, late, screen);
    for (int i = 0; i < 64; ++i) team.launch(Calls + 1);
  }
  const int batches = screen ? 6 : 104;
  for (int i = 0; i < (screen ? 3 : 5); ++i) {
    for (int j = 0; j < 2; ++j) {
      bool on = (i + j) % 2;
      timer.prepare(on ? fn : nullptr, late, screen);
      const double us = timer.measure(batches, screen);
      const double sec = us * Calls * batches * 1e-6;
      std::printf("m %d late %d lap %d %s us %.6f elapsed_s %.6f calls %d\n",
                  m, late ? 5 : 0, i + 1, on ? "new" : "old", us, sec, batches * Calls);
      std::fflush(stdout);
      REQUIRE(screen || sec >= 0.5);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  using namespace push_test;
  if (argc == 1) {
    addresses();
    return 0;
  }
  REQUIRE(argc == 3);
  const string mode = argv[1], path = argv[2];
  if (mode == "capture") {
    Board board(path, Rows);
    board.capture();
    std::puts("captured down inputs, residuals, partials and layer 1 projections");
  } else if (mode == "reference") {
    for (int r = 0; r < TP; ++r) reference(path, r);
  } else if (mode == "off" || mode == "paired") {
    Team team(path, Rows);
    auto fn = candidate();
    team.each([&](Rank& r) {
      r.check_switch(mode == "paired");
      OnecatCommSandwichNormDesc n{r.hidden.data, r.residual.data, r.post.data, r.pre.data,
          nullptr, Rows, H, 1e-8f, 1e-5f, true, true, true};
      OnecatNvfp4Qpn2Split4Desc p{r.hidden.data, nullptr, r.codes.data, r.scales.data,
          r.next.gs, r.out[0].data, r.out[1].data, r.out[2].data, r.out[3].data,
          O, O, 128, 128, nullptr, 0, Rows, H};
      OP(onecat_mg_arm_set(0));
      REQUIRE(fn(r.comm, &n, &p, r.dev.st) == ONECAT_ERR_UNSUPPORTED);
      OP(onecat_mg_arm_set(1));
      if (mode == "off") REQUIRE(fn(r.comm, &n, &p, r.dev.st) == ONECAT_ERR_UNSUPPORTED);
      n.recv_only = false;
      REQUIRE(fn(r.comm, &n, &p, r.dev.st) == ONECAT_ERR_UNSUPPORTED);
      n.recv_only = true;
      n.num_tokens = p.m = Rows + 1;
      REQUIRE(fn(r.comm, &n, &p, r.dev.st) == ONECAT_ERR_UNSUPPORTED);
    });
    team.check(nullptr, true);
    if (mode == "paired") team.check(fn, true);
    OP(onecat_mg_arm_set(0));
  } else if (mode == "stock" || mode == "edges" || mode == "check") {
    auto fn = mode == "stock" ? nullptr : candidate();
    for (int m = 1; m <= Rows; ++m)
      if (mode != "edges" || m == 1 || m == Rows)
        Team(path, m).check(fn, mode == "edges");
  } else if (mode == "screen" || mode == "control") {
    compare(path, Rows, false, true, mode == "screen" ? candidate() : nullptr);
  } else if (mode == "laps" || mode == "late") {
    for (int m : {Rows, 1}) compare(path, m, mode == "late", false, candidate());
  } else {
    fail("unknown mode " + mode);
  }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// See tools/v2/draft_head.cc. Run reference on CPU with one recorded file,
// edges under memcheck, check and replay against the raw pack. One device
// evaluates each shard in order. Only the live server judges round time.
#include "head_reference.hpp"
#include <dlfcn.h>

namespace head_test {
using Op = OnecatStatus (*)(const OnecatGemmNvfp4Desc*, const OnecatLmHeadQpnDesc*,
                             int32_t, const void*, OnecatStream);
Op load() {
  auto f = reinterpret_cast<Op>(dlsym(RTLD_DEFAULT, "onecat_nvfp4_projected_topk"));
  if (!f) fail(dlerror());
  return f;
}

struct Buffer {
  size_t bytes;
  EndMapping mem;
  uint8_t* p;
  explicit Buffer(size_t size) : bytes(size), mem(bytes + 256), p(mem.data + 128) {}
  void clear(Device& d) {
    GPU(cudaMemsetAsync(mem.data, 255, bytes + 256, d.stream));
  }
  void guards(Device& d) const {
    auto lo = d.back(mem.data, 64), hi = d.back(p + bytes, 64);
    REQUIRE(lo == Words(64, 65535) && hi == lo);
  }
  template <class T> T* at() const { return reinterpret_cast<T*>(p); }
};

void upload(Device& d, void* p, const void* x, size_t bytes) {
  GPU(cudaMemcpyAsync(p, x, bytes, cudaMemcpyHostToDevice, d.stream));
}

struct Shard {
  int offset;
  EndMapping codes{N * H / 2}, scales{N * H / 16};
  EndMapping q, sc;
  EndMapping exact{N * (H / 16) * 9};
  float scale;
  Shard(Device& d, const Pack& src, Basis& b, int rank)
      : offset(rank * N), q(N * b.d / 2), sc(N * b.d / 32) {
    Raw raw(src, "lm_head", N, H);
    scale = raw.gs * Mult;
    OP(onecat_repack_nvfp4_to_qpn2(d.sess, d.put(raw.codes), d.put(raw.scales),
                                    codes.data, scales.data, N, H, d.st));
    using PackOp = OnecatStatus (*)(const OnecatGemmNvfp4Desc*, void*, size_t, OnecatStream);
    auto pack = reinterpret_cast<PackOp>(dlsym(RTLD_DEFAULT, "onecat_nvfp4_projected_pack"));
    if (!pack) fail(dlerror());
    OnecatGemmNvfp4Desc src_head{};
    src_head.weight_codes = codes.data;
    src_head.weight_scales = scales.data;
    src_head.n = N;
    src_head.k = H;
    src_head.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    OP(pack(&src_head, exact.data, N * (H / 16) * 9, d.st));
    vector<uint8_t> table(N * b.d / 2);
    REQUIRE(b.in.read((char*)table.data(), table.size()));
    upload(d, q.data, table.data(), table.size());
    d.sync();
    REQUIRE(b.in.read((char*)table.data(), table.size() / 16));
    upload(d, sc.data, table.data(), table.size() / 16);
    d.sync();
  }
};

struct Test {
  Device dev{0};
  Basis basis;
  EndMapping projection;
  std::unique_ptr<Shard> shards[Shards];
  void* pred = dev.alloc(Shards * N * 512);
  void* succ = dev.alloc(Shards * N * 512);
  Op op;
  int count;
  Test(const string& path, const string& side, int n, bool old, bool edges)
      : basis(side), projection(basis.a.size() * 2), op(old ? nullptr : load()), count(n) {
    REQUIRE(count == 32 || count == 64 || count == 128 || count == 256 || count == 512);
    upload(dev, projection.data, basis.a.data(), basis.a.size() * 2);
    for (int i = 0; i < Shards; ++i) {
      if (edges && i != 3) {
        REQUIRE(basis.in.seekg(N * (basis.d / 32) * 17, std::ios::cur));
        continue;
      }
      auto p = partition(path, i);
      shards[i] = std::make_unique<Shard>(dev, p, basis, i);
      auto book = [&](void* dst, const string& name) {
        auto x = p.tensor("dflash2.candidate_selector." + name + "_codebook", N * 512);
        upload(dev, (uint8_t*)dst + i * N * 512, x.data(), x.size());
        dev.sync();
      };
      book(pred, "predecessor");
      book(succ, "successor");
    }
    REQUIRE(basis.in.peek() == EOF);
  }
};

struct Result {
  int32_t ids[K][Top], draft[K];
  float scores[K][Top];
};

struct Call {
  Test& test;
  Device& dev;
  int rows, width;
  EndMapping x, anchor{4}, projected;
  Buffer vals, ids, scratch, full, packed, joined, result, scores;
  Call(Test& t, int n) : test(t), dev(t.dev), rows(n), width(t.basis.d),
      x(rows * H * 2), projected(rows * 512), vals(rows * Top * 4), ids(rows * Top * 4),
      scratch(rows * (width * 2 + N * 2 + 8 * t.count)), full(rows * N * 2),
      packed(Shards * rows * Top * 8), joined(TP * rows * Top * 8),
      result(sizeof(Result)), scores(rows * Top * Top * 4) {}
  void clear() {
    for (auto b : {&vals,&ids,&scratch,&full,&packed,&joined,&result,&scores}) b->clear(dev);
  }
  void input(const Record& r) {
    upload(dev, x.data, r.input, rows * H * 2);
    upload(dev, anchor.data, &r.anchor, 4);
    upload(dev, projected.data, r.projected, rows * 512);
  }
  void local(int i, bool reduced) {
    auto& w = *test.shards[i];
    OnecatGemmNvfp4Desc h{x.data, w.codes.data, w.scales.data, nullptr, w.scale,
                         nullptr, full.p, scratch.p, scratch.bytes, rows, N, H,
                         ONECAT_LAYOUT_NVFP4_QPN2, false};
    if (reduced) {
      OnecatLmHeadQpnDesc a{x.data, w.q.data, w.sc.data, test.projection.data, nullptr,
                           vals.at<float>(), ids.at<int>(), rows, N, width, w.offset, V};
      OP(test.op(&h, &a, test.count, w.exact.data, dev.st));
    } else {
      OP(onecat_gemm_nvfp4(dev.sess, &h, dev.st));
      const int live = std::min(N, V - w.offset);
      if (live != N) {
        OnecatLogitSoftcapDesc tail{full.p, rows, N, w.offset, V, 0, false};
        OP(onecat_logit_softcap_mask_fp16(&tail, dev.st));
      }
      OnecatLocalTopkDesc a{};
      a.logits = full.p;
      a.out_topk_vals = vals.at<float>();
      a.out_topk_ids = ids.at<int>();
      a.num_rows = rows;
      a.local_vocab_size = N;
      a.vocab_offset = w.offset;
      a.k = Top;
      a.rows_per_seq = 1;
      OP(onecat_local_topk_fp16(&a, dev.st));
    }
    OP(onecat_spec_topk_pack_pairs_u64(vals.at<float>(), ids.at<int>(),
          packed.at<uint64_t>() + i * rows * Top, rows * Top, dev.st));
  }
  void run(bool reduced, bool direct = false) {
    for (int i = 0; i < Shards; ++i) local(i, reduced);
    auto* pairs = packed.at<uint64_t>();
    if (PerRank == 2 && !direct) {
      for (int rank = 0; rank < TP; ++rank) {
        OP(onecat_spec_topk_merge_packed_u64(pairs + rank * PerRank * rows * Top,
            vals.at<float>(), ids.at<int>(), PerRank, rows, Top, dev.st));
        OP(onecat_spec_topk_pack_pairs_u64(vals.at<float>(), ids.at<int>(),
            joined.at<uint64_t>() + rank * rows * Top, rows * Top, dev.st));
      }
      pairs = joined.at<uint64_t>();
    }
    auto r = result.at<Result>();
    OP(onecat_spec_topk_merge_packed_u64(pairs, &r->scores[0][0],
                                        &r->ids[0][0], direct ? Shards : TP, rows, Top, dev.st));
    OnecatSpecSelectorDesc desc{projected.data, &r->scores[0][0], nullptr, test.pred,
        test.succ, &r->ids[0][0], (int*)anchor.data, nullptr, scores.at<float>(),
        r->draft, 1, rows, Top, 256, V, 0, Shards * N, 1};
    OP(onecat_spec_selector_score_and_walk_greedy(&desc, dev.st));
  }
  Result get() {
    Result r;
    GPU(cudaMemcpyAsync(&r, result.p, sizeof(r), cudaMemcpyDeviceToHost, dev.stream));
    dev.sync();
    for (auto b : {&vals,&ids,&scratch,&full,&packed,&joined,&result,&scores}) b->guards(dev);
    return r;
  }
  void check(int shard, const string& side) {
    clear();
    local(shard, false);
    auto old = dev.back(full.p, N * rows);
    local(shard, true);
    auto tmp = dev.back(scratch.p, scratch.bytes / 2);
    auto proj = read<double>(side + ".ref", width * K);
    auto sums = read<double>("original." + std::to_string(shard), Rows * N);
    double err = 0, norm = 0, diff = 0, ref = 0;
    for (int i = 0; i < rows * width; ++i) {
      double delta = fp16(tmp[i]) - proj[i];
      err += delta * delta;
      norm += proj[i] * proj[i];
    }
    REQUIRE(norm > 0 && std::sqrt(err / norm) < .0006);
    auto* list = tmp.data() + rows * (width + N);
    int count = test.count;
    for (int r = 0; r < rows; ++r) {
      vector<int> seen(N);
      for (int j = 0; j < count; ++j) {
        int i = r * count + j;
        const int word = list[2 * i];
        REQUIRE(list[2 * i + 1] == 0 && word < N && shard * N + word < V &&
                ++seen.at(word) == 1);
        int pos = r * N + word;
        uint16_t got = list[2 * rows * count + 2 * i];
        REQUIRE(got == old[pos] && list[2 * rows * count + 2 * i + 1] == 0);
        double delta = fp16(got) - sums[pos];
        diff += delta * delta;
        ref += sums[pos] * sums[pos];
      }
    }
    REQUIRE(ref > 0 && std::sqrt(diff / ref) < .0006);
    get();
    std::printf("rank %d rows %d projection relL2 %.8g, %d exact finalists, FP64 relL2 %.8g\n",
                shard, rows, std::sqrt(err / norm), rows * count, std::sqrt(diff / ref));
  }
};
// Compare the entire ranking pipeline, including discarded words. The
// reference above checks single-chat logits against independent FP64 sums.
// Use eight different recorded rounds and move their rows across tile edges.
void several(Test& t, const string& side, const vector<Record>& data, bool edges) {
  constexpr int Max = 8 * K;
  REQUIRE(data.size() >= 8);
  for (int rank = edges ? TP - 1 : 0; rank < TP; ++rank) {
    Call original(t, K);
    original.input(data.front());
    original.check(rank, side);
    Call one(t, 1);
    vector<Words> ref;
    auto capture = [&](Call& c) {
      c.clear();
      c.local(rank, true);
      Words tmp = t.dev.back(c.scratch.p, c.scratch.bytes / 2);
      for (auto* b : {&c.vals, &c.ids}) {
        auto w = t.dev.back(b->p, b->bytes / 2);
        tmp.insert(tmp.end(), w.begin(), w.end());
      }
      c.get();
      return tmp;
    };
    for (int i = 0; i < Max; ++i) {
      upload(t.dev, one.x.data, data[i / K].input[i % K], H * 2);
      ref.push_back(capture(one));
    }
    for (int m = 8; m <= Max; ++m) {
      if (edges && m != 8 && m != 9 && m != 17 && m != 25 && m != Max) continue;
      Call c(t, m);
      Words input(m * H);
      const int repeats = edges ? 1 : (m == 14 || m == 28 || m == Max ? m + 20 : 1);
      for (int pass = 0; pass < repeats; ++pass) {
        const int start = pass < m ? pass : 0;
        for (int row = 0; row < m; ++row) {
          const int i = (row + start) % m;
          std::copy_n(data[i / K].input[i % K], H, input.data() + row * H);
        }
        upload(t.dev, c.x.data, input.data(), input.size() * 2);
        const auto got = capture(c);
        size_t offset = 0;
        for (int width : {c.width, N, t.count * 2, t.count * 2, Top * 2, Top * 2}) {
          for (int row = 0; row < m; ++row) {
            const auto* expected = ref[(row + start) % m].data() + offset;
            const auto* found = got.data() + m * offset + row * width;
            if (!std::equal(expected, expected + width, found)) {
              std::fprintf(stderr, "rank %d m %d pass %d row %d field %zu\n",
                           rank, m, pass, row, offset);
              fail("multi-chat head differs from single row");
            }
          }
          offset += width;
        }
        REQUIRE(offset * m == got.size() && offset == ref.front().size());
      }
      std::printf("rank %d m %d checks %d exact\n", rank, m, repeats);
    }
  }
}

void replay(Test& t, const vector<Record>& data, bool old) {
  Call c(t, K);
  int top_misses = 0, affected = 0, changes = 0, missing = 0, kept = 0, lost = 0;
  for (const Record& r : data) {
    c.clear();
    c.input(r);
    c.run(!old);
    auto result = c.get();
    bool same = true, accepting = true;
    for (int j = 0; j < K; ++j) {
      int before = top_misses;
      const auto* ids = result.ids[j];
      REQUIRE(std::find(ids, ids + Top, result.draft[j]) != ids + Top);
      for (int k = 0; k < Top; ++k) {
        REQUIRE(ids[k] >= 0 && ids[k] < V && std::isfinite(result.scores[j][k]));
        REQUIRE(std::count(ids, ids + Top, ids[k]) == 1);
        const int which = std::find(ids, ids + Top, r.ids[j][k]) - ids;
        if (which == Top) ++top_misses;
        else REQUIRE(result.scores[j][which] == r.scores[j][k]);
        if (old) REQUIRE(which == k);
      }
      affected += before != top_misses;
      missing += std::find(ids, ids + Top, r.draft[j]) == ids + Top;
      changes += result.draft[j] != r.draft[j];
      same &= result.draft[j] == r.draft[j];
      accepting &= r.draft[j] == r.verify[j];
      kept += accepting;
      lost += accepting && !same;
    }
    if (old) REQUIRE(same);
  }
  REQUIRE(kept > 0);
  std::printf("width %d pool %d baseline %d rounds %zu rows %zu missed %d/%zu affected %d "
              "missing drafted %d changed %d kept %d gross lost %d\n", t.basis.d, t.count,
              old, data.size(), data.size() * K, top_misses, data.size() * K * Top,
              affected, missing, changes, kept, lost);
}

void check(Test& t, const string& side, const Record& r, bool edges) {
  for (int m = 1; m <= K; ++m) {
    if (edges && m != 1 && m != K) continue;
    Call c(t, m);
    c.input(r);
    for (int rank = edges ? Shards - 1 : 0; rank < Shards; ++rank) c.check(rank, side);
    if (edges) continue;
    c.run(true);
    auto first = c.get();
    if (PerRank == 2) {
      c.run(true, true);
      auto flat = c.get();
      REQUIRE(!std::memcmp(&flat, &first, sizeof(Result)));
    }
    cudaGraph_t g;
    cudaGraphExec_t exec;
    GPU(cudaStreamBeginCapture(t.dev.stream, cudaStreamCaptureModeThreadLocal));
    c.run(true);
    GPU(cudaStreamEndCapture(t.dev.stream, &g));
    GPU(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    GPU(cudaGraphDestroy(g));
    for (int rep = 0; rep < 20; ++rep) {
      c.clear();
      GPU(cudaGraphLaunch(exec, t.dev.stream));
      auto again = c.get();
      REQUIRE(!std::memcmp(&again, &first, m * Top * 4));
      REQUIRE(!std::memcmp(again.scores, first.scores, m * Top * 4));
      REQUIRE(!std::memcmp(again.draft, first.draft, m * 4));
    }
    Call one(t, 1);
    for (int shift = 0; shift < K; ++shift) {
      Record rotated = r;
      for (int j = 0; j < m; ++j)
        std::copy_n(r.input[(j + shift) % K], H, rotated.input[j]);
      c.input(rotated);
      GPU(cudaGraphLaunch(exec, t.dev.stream));
      auto many = c.get();
      for (int j = 0; j < m; ++j) {
        std::copy_n(rotated.input[j], H, rotated.input[0]);
        one.clear();
        one.input(rotated);
        one.run(true);
        auto single = one.get();
        REQUIRE(!std::memcmp(many.ids[j], single.ids[0], Top * 4));
        REQUIRE(!std::memcmp(many.scores[j], single.scores[0], Top * 4));
      }
    }
    GPU(cudaGraphExecDestroy(exec));
  }
}

// One card, all four shards in sequence. Includes mask, pair packing,
// merge and selector with the recorded hidden projection. Only server
// rounds include the drafter, actual NVLink transfers and verifier.
void laps(Test& t, const vector<Record>& data) {
  auto& d = t.dev;
  REQUIRE(data.size() >= 5);
  for (int m : {7, 4, 2, 1}) {
    Call c(t, m);
    c.clear();
    c.input(data.front());
    c.run(false);
    c.run(true);
    d.sync();
    cudaGraphExec_t exec[2];
    for (int arm = 0; arm < 2; ++arm) {
      cudaGraph_t g;
      GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
      c.run(arm);
      GPU(cudaStreamEndCapture(d.stream, &g));
      GPU(cudaGraphInstantiate(&exec[arm], g, nullptr, nullptr, 0));
      GPU(cudaGraphDestroy(g));
    }
    cudaEvent_t start, end;
    GPU(cudaEventCreate(&start));
    GPU(cudaEventCreate(&end));
    constexpr int Replays = 256;
    for (int lap = 0; lap < 5; ++lap) {
      float ms[2];
      const auto& r = data[lap];
      c.input(r);
      for (int order = 0; order < 2; ++order) {
        const int arm = order ^ (lap & 1);
        c.clear();
        c.run(arm);
        auto want = c.get();
        if (!arm) {
          REQUIRE(!std::memcmp(want.ids, r.ids, m * Top * 4));
          REQUIRE(!std::memcmp(want.scores, r.scores, m * Top * 4));
          REQUIRE(!std::memcmp(want.draft, r.draft, m * 4));
        }
        c.clear();
        GPU(cudaEventRecord(start, d.stream));
        for (int j = 0; j < Replays; ++j) GPU(cudaGraphLaunch(exec[arm], d.stream));
        GPU(cudaEventRecord(end, d.stream));
        d.sync();
        GPU(cudaEventElapsedTime(ms + arm, start, end));
        auto got = c.get();
        REQUIRE(!std::memcmp(&got, &want, sizeof(Result)));
      }
      std::printf("m %d lap %d us %.3f %.3f\n", m, lap, ms[0] * 1000 / Replays,
                  ms[1] * 1000 / Replays);
    }
    for (auto g : exec) GPU(cudaGraphExecDestroy(g));
    GPU(cudaEventDestroy(start));
    GPU(cudaEventDestroy(end));
  }
}
}  // namespace head_test

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  using namespace head_test;
  if (argc == 1) {
    addresses();
    return 0;
  }
  REQUIRE(argc == 6);
  const string mode(argv[1]), pack(argv[2]), side(argv[3]);
  const auto data = records(argv[4]);
  if (mode == "reference") {
    reference(pack, side, data.front());
    return 0;
  }
  Test t(pack, side, std::stoi(argv[5]), mode == "baseline",
         mode == "edges" || mode == "many-edges");
  if (mode == "edges" || mode == "check") check(t, side, data.front(), mode == "edges");
  else if (mode == "many" || mode == "many-edges") several(t, side, data, mode == "many-edges");
  else if (mode == "laps") laps(t, data);
  else if (mode == "baseline" || mode == "replay") replay(t, data, mode == "baseline");
  else fail("expected reference, baseline, edges, check, many-edges, many, laps or replay");
}

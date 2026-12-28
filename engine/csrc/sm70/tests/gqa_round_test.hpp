// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "gqa_round_reference.hpp"
#include "mapped_test_buffers.hpp"
#include <dlfcn.h>

namespace round_test {
using Launch = OnecatStatus (*)(const OnecatQkNormRopeKvDesc*, const OnecatPagedAttnDesc*,
                                const void*, OnecatStream);
using Prepare = OnecatStatus (*)(OnecatStream, bool*);

template<class F> F symbol(const char* name) {
  auto f = reinterpret_cast<F>(dlsym(RTLD_DEFAULT, name));
  if (!f) fail(dlerror());
  return f;
}
inline Launch candidate() { return symbol<Launch>("onecat_gqa_round_fp16"); }

constexpr int Guard = 128;
constexpr uint16_t Poison = 0xffff;

struct Guarded {
  int words;
  EndMapping allocation;
  uint16_t* data;
  explicit Guarded(int n) : words(n), allocation(2 * (n + 2 * Guard)),
      data(reinterpret_cast<uint16_t*>(allocation.data) + Guard) {
    GPU(cudaMemset(allocation.data, 0xff, 2 * (n + 2 * Guard)));
  }
  void inspect(Device& dev) const {
    for (auto ptr : {data - Guard, data + words})
      REQUIRE(dev.back(ptr, Guard) == Words(Guard, Poison));
  }
};

template<class T> void upload(void* dst, const T* src, size_t count) {
  GPU(cudaMemcpy(dst, src, sizeof(T) * count, cudaMemcpyHostToDevice));
}

// Words of one position in a card's keys (or values): one card holds both heads.
constexpr int KvHeads = TP == 1 ? 2 : 1, KvWidth = KvHeads * Head;
constexpr int KvLength = TP == 1 ? 60000 : Length;

// One allocation per input with its last word against the unmapped page.
// The page order is reversed to expose logical/physical address mistakes.
struct Sample {
  Device& dev;
  int rank, layer, rows, pages, capacity;
  EndMapping q, k, v, gate, table, positions, slots, seq, starts, rope, ones;
  Guarded kc, vc, out, scratch;
  OnecatQkNormRopeKvDesc norm;
  OnecatPagedAttnDesc attn;
  Sample(Device& device, int file_rank, int i, int m, int cap)
      : dev(device), rank(file_rank), layer(i), rows(m),
        pages(i ? (cap + Block - 1) / Block : RingPages), capacity(cap),
        q(2 * O * m), k(2 * KvWidth * m), v(2 * KvWidth * m), gate(2 * O * m),
        table(4 * ((cap + Block - 1) / Block)), positions(4 * m), slots(4 * m),
        seq(4), starts(8), rope(cap * Head * 4), ones(Head * 2),
        kc(pages * Block * KvWidth), vc(pages * Block * KvWidth), out(m * O),
        scratch(2 * m * QueryHeads * 160 * (Head + 2)) {
    vector<int> indices((cap + Block - 1) / Block);
    for (int b = 0; b < int(indices.size()); ++b) indices[b] = pages - 1 - b % pages;
    upload(table.data, indices.data(), indices.size());
    upload(starts.data, vector<int>{0, m}.data(), 2);
    upload(ones.data, Words(Head, 0x3c00).data(), Head);
    OP(onecat_rope_init_fp64_cache(rope.data, cap, Head, 500000., 1., dev.st));
    dev.sync();
    norm = {q.data, k.data, v.data, ones.data, ones.data, rope.data,
            reinterpret_cast<int*>(positions.data), reinterpret_cast<int*>(slots.data),
            kc.data, vc.data, nullptr, nullptr, m, QueryHeads, KvHeads, Head, i ? 0 : Head, Block,
            1.e-5f, false, true, ONECAT_KV_FP16};
    attn = {q.data, kc.data, vc.data, nullptr, nullptr, reinterpret_cast<int*>(table.data),
            reinterpret_cast<int*>(seq.data), reinterpret_cast<int*>(starts.data), out.data,
            scratch.data, size_t(scratch.words) * 2, 1, m, m, GraphLimit, int(indices.size()),
            QueryHeads, KvHeads, Head, Block, i ? 0 : 2048, Scale / std::sqrt(128.f), ONECAT_KV_FP16, true};
  }
  int physical(int t) const { return (pages - 1 - (t / Block) % pages) * Block + t % Block; }
  struct Case {
    string id;
    int end;
    Words key, val, qkv[4], normalized;
    vector<double> ref;
    Case(const Sample& s, int stop)
        : id(tap(s.rank, s.layer, stop)), end(stop),
          key(s.kc.words, Poison), val(s.vc.words, Poison),
          normalized(read<uint16_t>(id + ".q", Rows * O)), ref(read<double>(id + ".fp64", Rows * O)) {
      REQUIRE(end <= s.capacity);
      for (int i = 0; i < 4; ++i)
        qkv[i] = read<uint16_t>(id + "." + std::to_string(i), Rows * (i < 2 ? O : KvWidth));
      auto file = stem(s.rank, s.layer);
      for (bool is_k : {true, false}) {
        auto data = read<uint16_t>(file + (is_k ? ".k" : ".v"), KvLength * KvWidth);
        auto& dst = is_k ? key : val;
        for (int t = std::max(0, end - s.pages * Block); t < end; ++t)
          std::copy_n(data.data() + t * KvWidth, KvWidth, dst.data() + s.physical(t) * KvWidth);
      }
    }
  };
  void load(const Case& c) {
    dev.sync();
    upload(kc.data, c.key.data(), c.key.size());
    upload(vc.data, c.val.data(), c.val.size());
  }
  void stage(const Case& c, int first) {
    REQUIRE(first >= 0 && first + rows <= Rows);
    dev.sync();
    const int prefix = c.end - Rows + first;
    vector<int> pos(rows), slot(rows);
    for (int i = 0; i < rows; ++i) {
      pos[i] = prefix + i;
      slot[i] = physical(pos[i]);
      for (auto buf : {kc.data, vc.data})
        GPU(cudaMemsetAsync(buf + slot[i] * KvWidth, 0xff, 2 * KvWidth, dev.stream));
    }
    GPU(cudaMemsetAsync(out.data, 0xff, 2 * out.words, dev.stream));
    dev.sync();
    upload(positions.data, pos.data(), rows);
    upload(slots.data, slot.data(), rows);
    int len = prefix + rows;
    upload(seq.data, &len, 1);
    upload(q.data, c.qkv[0].data() + first * O, rows * O);
    upload(gate.data, c.qkv[1].data() + first * O, rows * O);
    upload(k.data, c.qkv[2].data() + first * KvWidth, rows * KvWidth);
    upload(v.data, c.qkv[3].data() + first * KvWidth, rows * KvWidth);
    GPU(cudaStreamSynchronize(nullptr));
  }
  void apply(Launch fn) {
    if (fn) {
      OP(fn(&norm, &attn, gate.data, dev.st));
    } else {
      OP(onecat_qk_norm_rope_kv_write(&norm, dev.st));
      OP(onecat_paged_attention_gated_fp16(dev.sess, &attn, gate.data, dev.st));
    }
  }
  Words result(const Case& c, int first, bool entire) {
    auto got = dev.back(out.data, out.words);
    auto normalized = dev.back(q.data, rows * O);
    REQUIRE(std::equal(normalized.begin(), normalized.end(), c.normalized.begin() + first * O));
    for (auto* buf : {&kc, &vc, &out, &scratch}) buf->inspect(dev);
    for (bool is_k : {true, false}) {
      auto* buf = is_k ? kc.data : vc.data;
      const auto& want = is_k ? c.key : c.val;
      if (entire) {
        REQUIRE(dev.back(buf, want.size()) == want);
      } else {
        for (int i = 0; i < rows; ++i) {
          int at = physical(c.end - Rows + first + i) * KvWidth;
          auto actual = dev.back(buf + at, KvWidth);
          REQUIRE(std::equal(actual.begin(), actual.end(), want.begin() + at));
        }
      }
    }
    return got;
  }
  Words run(Launch fn, const Case& c, int first, bool entire = true) {
    stage(c, first);
    apply(fn);
    return result(c, first, entire);
  }
  Words compare(Launch fn, const Case& c, int first) {
    load(c);
    vector<double> ref(c.ref.begin() + first * O, c.ref.begin() + (first + rows) * O);
    auto stock = run(nullptr, c, first);
    Error before(stock, ref);
    std::printf("%s rows %d", c.id.c_str(), rows);
    before.print("old", ref.size());
    REQUIRE(before.squared < 1.e-4 * before.norm);
    if (!fn) { std::puts(""); return stock; }
    auto result = run(fn, c, first);
    Error after(result, ref);
    after.print("new", ref.size());
    std::puts("");
    REQUIRE(after.worst <= before.worst && after.sum <= before.sum);
    return result;
  }
};

inline void verify_groups(Device& dev, Launch fn, int layer, int end) {
  Sample full(dev, 0, layer, Rows, end);
  Sample::Case c(full, end);
  auto expected = full.compare(fn, c, 0);
  int checked = 0;
  for (int m = 1; m <= Rows; ++m) {
    Sample test(dev, 0, layer, m, end);
    test.load(c);
    for (int first = 0; first <= Rows - m; ++first) {
      auto got = test.run(fn, c, first, false);
      REQUIRE(std::equal(got.begin(), got.end(), expected.begin() + first * O));
      checked += int(got.size());
    }
    REQUIRE(dev.back(test.kc.data, c.key.size()) == c.key);
    REQUIRE(dev.back(test.vc.data, c.val.size()) == c.val);
  }
  std::printf("%s all placements %d identical words\n", c.id.c_str(), checked);
}

// The same graph must follow live lengths, including a shorter pass after
// speculative rejection. Poison all new slots just before each replay.
inline void verify_route(Device& dev, Launch fn, bool paired) {
  bool ready{};
  OP(symbol<Prepare>("onecat_gqa_round_prepare")(dev.st, &ready));
  REQUIRE(ready == paired);
  for (int layer : {0, 3}) {
    Sample s(dev, 0, layer, Rows, Length);
    for (int arm : {0, 1}) {
      OP(onecat_mg_arm_set(arm));
      const bool enabled = paired && arm;
      cudaGraph_t graph{};
      GPU(cudaStreamBeginCapture(dev.stream, cudaStreamCaptureModeThreadLocal));
      OnecatPagedAttnDesc unsupported = s.attn;
      unsupported.num_seqs = 2;
      REQUIRE(fn(&s.norm, &unsupported, s.gate.data, dev.st) == ONECAT_ERR_UNSUPPORTED);
      unsupported = s.attn;
      unsupported.workspace_bytes = 0;
      REQUIRE(fn(&s.norm, &unsupported, s.gate.data, dev.st) == ONECAT_ERR_UNSUPPORTED);
      if (enabled) {
        s.apply(fn);
      } else {
        REQUIRE(fn(&s.norm, &s.attn, s.gate.data, dev.st) == ONECAT_ERR_UNSUPPORTED);
        s.apply(nullptr);
      }
      GPU(cudaStreamEndCapture(dev.stream, &graph));
      size_t count{};
      GPU(cudaGraphGetNodes(graph, nullptr, &count));
      REQUIRE(count == (enabled ? 1 : 3));
      cudaGraphExec_t exe{};
      GPU(cudaGraphInstantiate(&exe, graph, 0));
      GPU(cudaGraphDestroy(graph));
      for (int end : {2000, 30000, 100000, Length, 6161, 100}) {
        Sample::Case c(s, end);
        auto want = s.compare(enabled ? fn : nullptr, c, 0);
        s.stage(c, 0);
        GPU(cudaGraphLaunch(exe, dev.stream));
        REQUIRE(s.result(c, 0, true) == want);
      }
      GPU(cudaGraphExecDestroy(exe));
      std::printf("layer %d arm %d graph %zu nodes, six live lengths verified\n",
                  layer, arm, count);
    }
  }
  OP(onecat_mg_arm_set(0));
}
}  // namespace round_test

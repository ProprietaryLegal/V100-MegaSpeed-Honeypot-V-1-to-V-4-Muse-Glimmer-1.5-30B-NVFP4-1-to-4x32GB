// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// A round whose rows are a tree of drafts. Runs in a folder that
// test_gqa_round's capture and reference have filled (real Q, K and V).
//   chain   the table of a chain gives the words of a round without a table
//   trees   random trees against FP64 sums over each row's own ancestors, and
//           against the same path sent as a chain
//   digest  one number for the words of rounds without a table
//   keep    kept rows move, nothing else does (no captured files needed)
#include "gqa_round_test.hpp"
#include <random>
#include <set>

using namespace round_test;
using TreeLaunch = OnecatStatus (*)(const OnecatQkNormRopeKvDesc*, const OnecatPagedAttnDesc*,
                                    const void*, const int32_t*, OnecatStream);

// The lengths that were captured: on one card up to 60,000.
#ifdef ONECAT_TEST_ONE
constexpr int Ends[] = {100, 2000, 2049, 6161, 30000, 60000}, TreeEnds[] = {100, 2049, 6161, 30000, 60000};
#else
constexpr int Ends[] = {100, 2000, 2049, 6161, 30000, 65539, 100000}, TreeEnds[] = {100, 2049, 6161, 30000, 100000};
#endif

struct Tree {
  vector<int> parent, depth, family;
  explicit Tree(vector<int> p) : parent(std::move(p)) {
    for (int r = 0; r < int(parent.size()); ++r) {
      depth.push_back(r ? depth[parent[r]] + 1 : 0);
      family.push_back((r ? family[parent[r]] : 0) | 1 << r);
    }
  }
  vector<int> words() const {
    vector<int> w;
    for (size_t r = 0; r < parent.size(); ++r) w.push_back(family[r] | depth[r] << 8);
    return w;
  }
  vector<int> path(int row) const {
    vector<int> p;
    for (int r = 0; r <= row; ++r) if (family[row] >> r & 1) p.push_back(r);
    return p;
  }
};

// Rows of the case in any order at any depth, slots by row.
static Words launch(Sample& s, const Sample::Case& c, const vector<int>& rows, const vector<int>& depth,
                    TreeLaunch tree, const int* table) {
  const int prefix = c.end - Rows, m = int(rows.size());
  REQUIRE(m == s.rows);
  s.dev.sync();
  vector<int> pos(m), slot(m);
  for (int i = 0; i < m; ++i) {
    pos[i] = prefix + depth[i];
    slot[i] = s.physical(prefix + i);
    upload(s.q.data + 2 * i * O, c.qkv[0].data() + rows[i] * O, O);
    upload(s.gate.data + 2 * i * O, c.qkv[1].data() + rows[i] * O, O);
    upload(s.k.data + 2 * i * KvWidth, c.qkv[2].data() + rows[i] * KvWidth, KvWidth);
    upload(s.v.data + 2 * i * KvWidth, c.qkv[3].data() + rows[i] * KvWidth, KvWidth);
    for (auto buf : {s.kc.data, s.vc.data}) GPU(cudaMemset(buf + slot[i] * KvWidth, 0xff, 2 * KvWidth));
  }
  upload(s.positions.data, pos.data(), m);
  upload(s.slots.data, slot.data(), m);
  const int len = prefix + m;
  upload(s.seq.data, &len, 1);
  GPU(cudaMemset(s.out.data, 0xff, 2 * s.out.words));
  GPU(cudaStreamSynchronize(nullptr));
  if (tree) {
    OP(tree(&s.norm, &s.attn, s.gate.data, table, s.dev.st));
  } else {
    OP(candidate()(&s.norm, &s.attn, s.gate.data, s.dev.st));
  }
  auto got = s.dev.back(s.out.data, s.out.words);
  for (auto* buf : {&s.kc, &s.vc, &s.out, &s.scratch}) buf->inspect(s.dev);
  return got;
}

// FP64 over the FP16 operands the kernel has left: its normalized queries, the
// history and the keys and values of the row's own path.
static vector<double> exact(Sample& s, const Sample::Case& c, const vector<int>& path, int row, int drop = -1) {
  const int prefix = c.end - Rows, depth = int(path.size()) - 1;
  auto q = unpack(s.dev.back(s.q.data + 2 * row * O, O)), g = unpack(s.dev.back(s.gate.data + 2 * row * O, O));
  const int lo = s.layer ? 0 : std::max(0, prefix + depth - 2047);
  vector<vector<float>> keys, values;
  for (int t : path) {
    if (t == drop) continue;
    keys.push_back(unpack(s.dev.back(s.kc.data + s.physical(prefix + t) * KvWidth, KvWidth)));
    values.push_back(unpack(s.dev.back(s.vc.data + s.physical(prefix + t) * KvWidth, KvWidth)));
  }
  vector<double> ref(O);
  vector<std::thread> jobs;
  for (int h = 0; h < QueryHeads; ++h) jobs.emplace_back([&, h] {
    vector<double> scores;
    const int own = h / (QueryHeads / KvHeads) * Head;
    auto dot = [&](auto key) {
      double x = 0.;
      for (int j = 0; j < Head; ++j) x += double(q[h * Head + j]) * key(j);
      return x * double(Scale / std::sqrt(128.f));
    };
    for (int t = lo; t < prefix; ++t) {
      const auto* k = c.key.data() + s.physical(t) * KvWidth + own;
      scores.push_back(dot([&](int j) { return half_value(k[j]); }));
    }
    for (auto& k : keys) scores.push_back(dot([&](int j) { return double(k[own + j]); }));
    const double peak = *std::max_element(scores.begin(), scores.end());
    double denom = 0., acc[Head]{};
    for (size_t i = 0; i < scores.size(); ++i) {
      const double w = std::exp(scores[i] - peak);
      denom += w;
      const int t = lo + int(i);
      for (int j = 0; j < Head; ++j)
        acc[j] += w * (t < prefix ? half_value(c.val[s.physical(t) * KvWidth + own + j])
                                  : double(values[t - prefix][own + j]));
    }
    for (int j = 0; j < Head; ++j)
      ref[h * Head + j] = acc[j] / denom / (1. + std::exp(-double(g[h * Head + j])));
  });
  for (auto& j : jobs) j.join();
  return ref;
}

static void chain(Device& dev, TreeLaunch fn) {
  size_t same = 0;
  for (int layer : {0, 3})
    for (int end : Ends)
      for (int m = 1; m <= Rows; ++m) {
        Sample s(dev, 0, layer, m, end);
        Sample::Case c(s, end);
        s.load(c);
        vector<int> parent(m), rows(m);
        for (int i = 0; i < m; ++i) parent[i] = i - 1, rows[i] = i;
        Tree t(parent);
        EndMapping table(4 * Rows);
        auto words = t.words();
        words.resize(Rows, 0);
        upload(table.data, words.data(), Rows);
        auto plain = launch(s, c, rows, t.depth, nullptr, nullptr);
        auto k = dev.back(s.kc.data, s.kc.words), v = dev.back(s.vc.data, s.vc.words);
        REQUIRE(launch(s, c, rows, t.depth, fn, reinterpret_cast<int*>(table.data)) == plain);
        REQUIRE(launch(s, c, rows, t.depth, fn, nullptr) == plain);
        REQUIRE(dev.back(s.kc.data, s.kc.words) == k && dev.back(s.vc.data, s.vc.words) == v);
        same += plain.size();
      }
  std::printf("chain: %zu words identical with the table of a chain, without one and as before\n", same);
}

// The words of a round without a table, to be set beside another library's.
static void digest(Device& dev) {
  uint64_t hash = 14695981039346656037ull;
  for (int layer : {0, 3})
    for (int end : Ends)
      for (int m = 1; m <= Rows; ++m) {
        Sample s(dev, 0, layer, m, end);
        Sample::Case c(s, end);
        s.load(c);
        vector<int> rows(m);
        std::iota(rows.begin(), rows.end(), 0);
        for (uint16_t w : launch(s, c, rows, rows, nullptr, nullptr)) hash = (hash ^ w) * 1099511628211ull;
      }
  std::printf("digest %016llx\n", static_cast<unsigned long long>(hash));
}

// Keys that ask for themselves: each row's key is its own query, so in the global layers, too, a row
// looks at its ancestors. With the captured keys these weigh nothing there behind a long text.
static void plant(Sample::Case& c) {
  for (int i = 0; i < Rows; ++i)
    for (int kv = 0; kv < KvHeads; ++kv)
      std::copy_n(c.qkv[0].begin() + i * O + kv * (QueryHeads / KvHeads) * Head, Head,
                  c.qkv[2].begin() + i * KvWidth + kv * Head);
}

static void trees(Device& dev, TreeLaunch fn, int count) {
  std::mt19937 rng(1228);
  for (int planted : {0, 1}) for (int layer : {0, 3})
    for (int end : TreeEnds) {
      double tree_sum = 0, chain_sum = 0, tree_worst = 0, chain_worst = 0, norm = 0, right = 0, off = 0, apart = 0;
      size_t n = 0;
      Sample full(dev, 0, layer, Rows, end);
      Sample::Case c(full, end);
      if (planted) plant(c);
      EndMapping table(4 * Rows);
      const int tries = end > 30000 ? std::max(1, count / 4) : count;
      for (int turn = 0; turn < tries; ++turn) {
        vector<int> parent{-1}, rows(Rows);
        for (int r = 1; r < Rows; ++r) parent.push_back(rng() % r);
        std::iota(rows.begin(), rows.end(), 0);
        Tree t(parent);
        auto words = t.words();
        upload(table.data, words.data(), Rows);
        full.load(c);
        auto got = launch(full, c, rows, t.depth, fn, reinterpret_cast<int*>(table.data));
        for (int r = 0; r < Rows; ++r) {
          auto path = t.path(r);
          auto ref = exact(full, c, path, r);
          Words mine(got.begin() + r * O, got.begin() + (r + 1) * O);
          Error a(mine, ref);
          // The same path as a chain: today's kernel on the same operands.
          Sample line(dev, 0, layer, int(path.size()), end);
          line.load(c);
          vector<int> depth(path.size());
          std::iota(depth.begin(), depth.end(), 0);
          auto straight = launch(line, c, path, depth, nullptr, nullptr);
          Words last(straight.end() - O, straight.end());
          Error b(last, ref);
          tree_sum += a.sum, chain_sum += b.sum, norm += a.norm, n += O;
          tree_worst = std::max(tree_worst, a.worst), chain_worst = std::max(chain_worst, b.worst);
          for (int j = 0; j < O; ++j) apart = std::max(apart, std::abs(half_value(mine[j]) - half_value(last[j])));
          // Would a wrong family show? Without one ancestor the sums must be far
          // off, taken together: to a single row an ancestor may mean nothing.
          if (path.size() > 1) {
            Error wrong(mine, exact(full, c, path, r, path[path.size() - 2]));
            right += a.sum, off += wrong.sum;
          }
        }
      }
      std::printf("%s keys, layer %d behind %d: %d trees, mean error to FP64 tree %.4g chain %.4g, worst %.4g / %.4g, "
                  "tree to chain at most %.4g, with an ancestor missing x %.1f\n",
                  planted ? "planted" : "captured", layer, end - Rows, tries, tree_sum / n, chain_sum / n, tree_worst, chain_worst, apart, off / right);
      REQUIRE(tree_sum <= chain_sum * 1.02 && tree_worst <= chain_worst * 1.25);
      if (planted || layer == 0) REQUIRE(off > 2. * right);
    }
}

static void keep(Device& dev) {
  int moves = 0;
  std::mt19937 rng(7);
  auto fn = symbol<decltype(&onecat_kv_rows_keep)>("onecat_kv_rows_keep");
  for (int bytes : {16, 256, 512, 1024, 2048})
    for (int turn = 0; turn < 40; ++turn) {
      const int caches = turn ? 1 + rng() % 96 : 96, slots = 64, w = bytes / 2;
      vector<std::unique_ptr<Guarded>> bufs;
      vector<Words> want;
      vector<void*> ptrs;
      for (int i = 0; i < caches; ++i) {
        bufs.push_back(std::make_unique<Guarded>(slots * w));
        Words x(slots * w);
        for (auto& v : x) v = uint16_t(rng());
        upload(bufs.back()->data, x.data(), x.size());
        ptrs.push_back(bufs.back()->data);
        want.push_back(std::move(x));
      }
      // Slots of a ring: the places wrap, the rows are any rising set.
      const int first = rng() % slots;
      vector<int> src, dst;
      int row = 0;
      for (int d = 1; d < 8 && row < 7; ++d) {
        // The first turn moves as many rows as a tree of eight can: six.
        row += turn ? 1 + rng() % 2 : 1 + (d == 1);
        if (row > 7) break;
        if (row != d) src.push_back((first + row) % slots), dst.push_back((first + d) % slots);
      }
      if (src.empty()) continue;
      for (auto& x : want) {
        const Words before = x;
        for (size_t i = 0; i < src.size(); ++i)
          std::copy_n(before.begin() + src[i] * w, w, x.begin() + dst[i] * w);
      }
      OP(fn(ptrs.data(), caches, bytes, src.data(), dst.data(), int(src.size()), dev.st));
      ++moves;
      for (int i = 0; i < caches; ++i) {
        REQUIRE(dev.back(bufs[i]->data, want[i].size()) == want[i]);
        bufs[i]->inspect(dev);
      }
    }
  int slot[9]{};
  void* p = &slot;
  REQUIRE(fn(&p, 97, 256, slot, slot, 1, dev.st) == ONECAT_ERR_INVALID_ARG);
  REQUIRE(fn(&p, 1, 4096, slot, slot, 8, dev.st) == ONECAT_ERR_INVALID_ARG);
  std::printf("keep: %d moves, every cache as wanted\n", moves);
}

int main(int argc, char** argv) {
  setbuf(stdout, nullptr);
  if (argc < 2) { addresses(); return 0; }
  Device dev(0);
  const string mode = argv[1];
  if (mode == "digest") { digest(dev); return 0; }
  auto fn = symbol<TreeLaunch>("onecat_gqa_round_tree_fp16");
  if (mode == "keep") keep(dev);
  else if (mode == "chain") chain(dev, fn);
  else if (mode == "trees") trees(dev, fn, argc > 2 ? std::stoi(argv[2]) : 12);
  else fail("chain, trees [N], keep or digest");
}

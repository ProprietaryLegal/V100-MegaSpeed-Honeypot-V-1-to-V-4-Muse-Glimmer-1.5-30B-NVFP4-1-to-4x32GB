// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// First layer of a TP2 or TP4 Muse Glimmer pack. The fixture is external. Each rank's
// TSV lists tensor name, file rank, absolute byte offset, byte count and scale
// from the 1cw header. Replicated tensors live in rank 0. "tokens" is a prompt
// encoded with the pack's tokenizer, one integer per token.
#pragma once

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "runtime/internal.hpp"

#include <cuda.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace push_test {

#ifdef ONECAT_TEST_TP2
constexpr int TP = 2;
#elif defined(ONECAT_TEST_ONE)
constexpr int TP = 1;
#else
constexpr int TP = 4;
#endif
constexpr int H = 6656, O = 4096 / TP, D = 19968 / TP, Rows = 8;
constexpr int QueryHeads = 32 / TP, SplitWidth = 2 * O + 2 * 128;
constexpr int Block = 16;
constexpr size_t Scratch = 64 << 20;
using std::string;
using std::vector;

[[noreturn]] inline void fail(const string& why) {
  std::fprintf(stderr, "FAIL %s\n", why.c_str());
  // Other ranks can still be issuing CUDA calls. Do not race them with
  // the runtime's process-exit handlers when a worker detects a failure.
  std::fflush(stderr);
  std::_Exit(1);
}

#define REQUIRE(x) do { if (!(x)) fail(#x); } while (0)
#define GPU(x) do { auto rc_ = (x); if (rc_ != cudaSuccess) \
  fail(string(#x " ") + cudaGetErrorString(rc_)); } while (0)
#define OP(x) do { if ((x) != ONECAT_OK) fail(string(#x " ") + onecat_last_error()); } while (0)

template <class T>
void save(const string& name, const vector<T>& x) {
  std::ofstream out(name, std::ios::binary);
  REQUIRE(out.write(reinterpret_cast<const char*>(x.data()), x.size() * sizeof(T)));
  REQUIRE(out.flush());
}

template <class T>
vector<T> read(const string& name, size_t count) {
  vector<T> x(count);
  std::ifstream in(name, std::ios::binary);
  REQUIRE(in.read(reinterpret_cast<char*>(x.data()), count * sizeof(T)));
  REQUIRE(in.peek() == EOF);
  return x;
}

struct Entry {
  int rank;
  size_t offset, bytes;
  float scale;
};

struct Pack {
  string path;
  std::map<string, Entry> index;
  Pack(string dir, int r) : path(dir + "/rank") {
    std::ifstream in("rank" + std::to_string(r) + ".tsv");
    string name;
    Entry t{};
    while (in >> name >> t.rank >> t.offset >> t.bytes >> t.scale) {
      REQUIRE(t.rank == 0 || t.rank == r);
      REQUIRE(t.scale > 0 && std::isfinite(t.scale));
      REQUIRE(index.emplace(name, t).second);
    }
    REQUIRE(in.eof() && !index.empty());
  }
  std::ifstream file(Entry t) const {
    std::ifstream f(path + std::to_string(t.rank) + ".1cw", std::ios::binary);
    REQUIRE(f.seekg(t.offset));
    return f;
  }
  vector<uint8_t> tensor(const string& key, size_t bytes) const {
    auto t = index.at(key);
    REQUIRE(t.bytes == bytes);
    auto in = file(t);
    vector<uint8_t> data(bytes);
    REQUIRE(in.read(reinterpret_cast<char*>(data.data()), bytes));
    return data;
  }
  vector<uint16_t> embed(const vector<int>& ids) const {
    auto t = index.at("embed_tokens.weight");
    auto in = file(t);
    vector<uint16_t> data(ids.size() * H);
    for (size_t i = 0; i < ids.size(); ++i) {
      REQUIRE(ids[i] >= 0 && size_t(ids[i] + 1) * 2 * H <= t.bytes);
      REQUIRE(in.seekg(t.offset + size_t(ids[i]) * 2 * H));
      REQUIRE(in.read(reinterpret_cast<char*>(&data[i * H]), 2 * H));
    }
    return data;
  }
};

inline string matrix(int k) {
  REQUIRE(k == O || k == D);
  return k == O ? "layers.0.self_attn.o_proj" : "layers.0.mlp.down_proj";
}


struct Raw {
  vector<uint8_t> codes, scales;
  float gs;
  Raw(const Pack& pack, const string& name, int n, int k)
      : codes(pack.tensor(name + ".weight_packed", size_t(n) * k / 2)),
        scales(pack.tensor(name + ".weight_scale", size_t(n) * k / 16)),
        gs(pack.index.at(name + ".weight_packed").scale) {
    REQUIRE(gs == pack.index.at(name + ".weight_scale").scale);
    for (auto s : scales) REQUIRE((s & 127) != 127);
  }
};

struct Device {
  int id;
  OnecatSession sess{};
  OnecatStream st{};
  cudaStream_t stream{};
  vector<void*> allocs;

  void bind() const { GPU(cudaSetDevice(id)); }
  explicit Device(int rank) : id(rank) {
    bind();
    OP(onecat_session_create(id, &sess));
    st = onecat_session_compute_stream(sess);
    stream = onecat::detail::unwrap_stream(st);
  }
  Device(const Device&) = delete;
  ~Device() {
    bind();
    for (void* p : allocs) GPU(cudaFree(p));
    onecat_session_destroy(sess);
  }
  void sync() const {
    bind();
    GPU(cudaStreamSynchronize(stream));
  }
  void* alloc(size_t bytes) {
    void* p{};
    GPU(cudaMalloc(&p, bytes));
    allocs.push_back(p);
    return p;
  }
  template <class T>
  T* put(const vector<T>& x) {
    const size_t bytes = x.size() * sizeof(T);
    auto* p = static_cast<T*>(alloc(bytes));
    // The session uses a nonblocking stream. A default-stream copy from a
    // pageable vector may return as soon as the host staging copy completes.
    GPU(cudaMemcpyAsync(p, x.data(), bytes, cudaMemcpyHostToDevice, stream));
    sync();
    return p;
  }
  vector<uint16_t> back(const void* p, size_t words) const {
    sync();
    vector<uint16_t> x(words);
    GPU(cudaMemcpy(x.data(), p, words * 2, cudaMemcpyDeviceToHost));
    return x;
  }
};

struct Mailbox {
  void* slot[2][3]{};
  uint32_t* gen{};
  void get(OnecatComm comm, int rank) {
    int world{}, self{};
    int64_t capacity{};
    OP(onecat_comm_get_direct_push_mailbox(comm, slot[0], slot[1], &gen,
                                             &world, &self, &capacity));
    REQUIRE(world == TP && self == rank && capacity >= H * Rows);
  }
};

struct Weight {
  int n, k;
  float gs;
  const void *codes, *scales;
  Weight(Device& dev, const Pack& pack, const string& name, int cols, int width,
         void* packed = nullptr, void* factors = nullptr) : n(cols), k(width) {
    const Raw w(pack, name, n, k);
    gs = w.gs;
    if (!packed) packed = dev.alloc(w.codes.size());
    if (!factors) factors = dev.alloc(w.scales.size());
    auto* raw = dev.put(w.codes);
    auto* raw_s = dev.put(w.scales);
    OP(onecat_repack_nvfp4_to_qpn2(dev.sess, raw, raw_s, packed, factors,
                                    n, k, dev.st));
    codes = packed;
    scales = factors;
    dev.sync();
    vector<uint8_t> uploaded(w.scales.size());
    GPU(cudaMemcpy(uploaded.data(), raw_s, uploaded.size(), cudaMemcpyDeviceToHost));
    REQUIRE(uploaded == w.scales);
    verify_pack(w);
  }
  void verify_pack(const Raw& w) const {
    vector<uint8_t> code(w.codes.size()), scale(w.scales.size());
    GPU(cudaMemcpy(code.data(), codes, code.size(), cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(scale.data(), scales, scale.size(), cudaMemcpyDeviceToHost));
    for (int col = 0; col < n; ++col) {
      int lane = col % 4 + 16 * (col / 4 % 2) + 4 * (col / 8 % 4);
      for (int g = 0; g < k / 16; ++g) {
        int dst = (col / 32 * (k / 16) + g) * 32 + lane;
        int src = col * (k / 16) + g;
        if (scale[dst] != w.scales[src]) {
          std::fprintf(stderr, "N %d K %d g %d src %d dst %d got %u expected %u\n",
                       n, k, g, src, dst, scale[dst], w.scales[src]);
          fail("repacked scale at column " + std::to_string(col));
        }
        for (int i = 0; i < 8; ++i) {
          int p = 8 * (i / 4) + 4 * (i % 2) + (i / 2 % 2);
          int lo = w.codes[src * 8 + p / 2] >> (4 * (p & 1));
          int hi = w.codes[src * 8 + p / 2 + 1] >> (4 * (p & 1));
          if (code[dst * 8 + i] != ((lo & 15) | ((hi & 15) << 4)))
            fail("repacked code at column " + std::to_string(col));
        }
      }
    }
  }
  void run(const Device& dev, int m, const void* a, void* out,
           const Mailbox* mb = nullptr, bool gated = false,
           void* const* split = nullptr, void* workspace = nullptr) const {
    int widths[] = {O, O, 128, 128};
    const int cols = gated ? n / 2 : n;
    OnecatDenseLinearExDesc d{};
    d.a_fp16 = a;
    d.workspace = workspace;
    d.workspace_bytes = workspace ? Scratch : 0;
    d.w_codes = &codes;
    d.w_scales = &scales;
    d.global_scales = &gs;
    d.w_n_list = &n;
    d.out_n_list = split ? widths : &cols;
    d.outputs = split ? split : &out;
    d.num_weights = 1;
    d.num_outs = split ? 4 : 1;
    d.m = m;
    d.k = k;
    d.weight_dtype = ONECAT_DTYPE_NVFP4_E2M1;
    d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    d.fuse_silu_mul = gated;
    if (mb) {
      d.push_gen = mb->gen;
      d.push_world_size = TP;
      d.slot0_peer0 = mb->slot[0][0];
      d.slot0_peer1 = mb->slot[0][1];
      d.slot0_peer2 = mb->slot[0][2];
      d.slot1_peer0 = mb->slot[1][0];
      d.slot1_peer1 = mb->slot[1][1];
      d.slot1_peer2 = mb->slot[1][2];
    }
    OP(onecat_dense_linear_ex(dev.sess, &d, dev.st));
  }
};

// Build the KV prefix once using the same row-count path as the final tokens.
// The last m queries attend to the complete prompt on every replay.
struct Layer {
  Device dev;
  Pack pack;
  Weight qkvg, out, gate, down;
  OnecatComm comm{};
  Mailbox mb;
  void *q, *g, *key, *v, *attn, *mid, *hidden, *residual, *original;
  void *post_a, *pre_f, *post_f, *pre_next;
  OnecatPagedAttnDesc pa{};
  int m;

  Layer(const string& path, int r, int rows, const vector<int>& ids)
      : dev(r), pack(path, r),
        qkvg(dev, pack, "layers.0.self_attn.qkvg_proj", SplitWidth, H),
        out(dev, pack, matrix(O), H, O),
        gate(dev, pack, "layers.0.mlp.gate_up_proj", D * 2, H),
        down(dev, pack, matrix(D), H, D), m(rows) {
    REQUIRE(ids.size() >= Rows && ids.size() <= 2048);
    const int len = int(ids.size()), blocks = (len + Block - 1) / Block;
    auto norm = [&](const string& key) { return dev.put(pack.tensor(key + ".weight", H * 2)); };
    auto* pre = norm("layers.0.input_layernorm");
    post_a = norm("layers.0.post_attention_layernorm");
    pre_f = norm("layers.0.pre_feedforward_layernorm");
    post_f = norm("layers.0.post_feedforward_layernorm");
    pre_next = norm("layers.1.input_layernorm");
    auto* ones = dev.put(vector<uint16_t>(H, 0x3c00));
    q = dev.alloc(Rows * O * 2);
    g = dev.alloc(Rows * O * 2);
    key = dev.alloc(Rows * 128 * 2);
    v = dev.alloc(Rows * 128 * 2);
    hidden = dev.alloc(m * H * 2);
    attn = dev.alloc(m * O * 2);
    mid = dev.alloc(m * D * 2);
    residual = dev.alloc(m * H * 2);
    auto* embeddings = dev.put(pack.embed(ids));
    auto* all_hidden = dev.alloc(len * H * 2);
    OnecatRmsNormDesc rms{embeddings, nullptr, nullptr, nullptr, ones,
                          embeddings, len, 0, H, 1e-5f, false};
    OP(onecat_rms_norm_fp16(&rms, dev.st));
    rms.output = all_hidden;
    rms.weight = pre;
    rms.gemma_style = true;
    OP(onecat_rms_norm_fp16(&rms, dev.st));
    original = embeddings + (len - m) * H;
    auto* rope = dev.alloc(len * 128 * sizeof(float));
    auto* kc = dev.alloc(blocks * Block * 128 * 2);
    auto* vc = dev.alloc(blocks * Block * 128 * 2);
    vector<int> indices(len);
    std::iota(indices.begin(), indices.end(), 0);
    auto* pos = dev.put(indices);
    auto* seq = dev.put(vector<int>{len});
    auto* start = dev.put(vector<int>{0, m});
    OP(onecat_rope_init_fp64_cache(rope, len, 128, 500000., 1., dev.st));
    void* split[] = {q, g, key, v};
    for (int i = 0; i < len;) {
      const int take = i == len - m ? m : std::min(Rows, len - m - i);
      REQUIRE(take > 0);
      qkvg.run(dev, take, static_cast<uint16_t*>(all_hidden) + i * H,
               nullptr, nullptr, false, split);
      OnecatQkNormRopeKvDesc write{q, key, v, ones, ones, rope, pos + i, pos + i,
          kc, vc, nullptr, nullptr, take, QueryHeads, 1, 128, 128, Block, 1e-5f,
          false, true, ONECAT_KV_FP16};
      OP(onecat_qk_norm_rope_kv_write(&write, dev.st));
      i += take;
    }
    pa = {q, kc, vc, nullptr, nullptr, pos, seq, start, attn, dev.alloc(Scratch),
          Scratch, 1, m, m, len, blocks, QueryHeads, 1, 128, Block, 2048,
          3.87f / std::sqrt(128.f), ONECAT_KV_FP16, true};
    dev.sync();
  }
  void attention() {
    GPU(cudaMemcpyAsync(residual, original, 2 * m * H, cudaMemcpyDeviceToDevice, dev.stream));
    OP(onecat_paged_attention_gated_fp16(dev.sess, &pa, g, dev.st));
  }
  void project(int k) {
    (k == O ? out : down).run(dev, m, k == O ? attn : mid, hidden, &mb);
  }
  void exchange(int k) {
    OnecatCommSandwichNormDesc norm{hidden, residual, k == O ? post_a : post_f,
        k == O ? pre_f : pre_next, nullptr, m, H, 1e-8f, 1e-5f, true, true, true};
    OP(onecat_comm_1stage_push_sandwich_norm_fp16(comm, &norm, dev.st));
  }
  void swiglu() { gate.run(dev, m, hidden, mid, nullptr, true); }
};

struct Board {
  std::array<std::unique_ptr<Layer>, TP> layers;
  Board(const string& path, int m) {
    std::ifstream file("tokens");
    vector<int> tokens(std::istream_iterator<int>{file}, {});
    REQUIRE(file.eof() && !tokens.empty());
    OnecatSession sessions[TP]{};
    OnecatComm comms[TP]{};
    for (int i = 0; i < TP; ++i) {
      layers[i] = std::make_unique<Layer>(path, i, m, tokens);
      sessions[i] = layers[i]->dev.sess;
    }
    OP(onecat_comm_create_local_p2p(sessions, TP, comms));
    for (int i = 0; i < TP; ++i) {
      auto& l = *layers[i];
      l.dev.bind();
      l.comm = comms[i];
      l.mb.get(l.comm, i);
    }
  }
  ~Board() {
    for (auto& l : layers) l->dev.sync();
    for (auto& l : layers) onecat_comm_destroy(l->comm);
  }
  template <class F>
  void each(F fn) {
    for (auto& l : layers) {
      l->dev.bind();
      fn(*l);
    }
  }
  // Launch all senders before any receiver on first use. Store the two
  // actual inputs to the layer boundary for independent replay on each rank.
  void capture() {
    each([](Layer& l) { l.attention(); l.project(O); });
    each([](Layer& l) { l.exchange(O); });
    each([](Layer& l) {
      l.swiglu();
      auto stem = std::to_string(l.dev.id);
      save(stem + ".mid", l.dev.back(l.mid, l.m * D));
      save(stem + ".res", l.dev.back(l.residual, l.m * H));
      l.project(D);
    });
    each([](Layer& l) {
      auto stem = std::to_string(l.dev.id);
      save(stem + ".partial", l.dev.back(l.hidden, l.m * H));
    });
    each([](Layer& l) { l.exchange(D); });
    each([](Layer& l) {
      auto stem = std::to_string(l.dev.id);
      save(stem + ".hidden", l.dev.back(l.hidden, l.m * H));
      save(stem + ".updated", l.dev.back(l.residual, l.m * H));
      Weight next(l.dev, l.pack, "layers.1.self_attn.qkvg_proj", SplitWidth, H);
      void* split[] = {l.q, l.g, l.key, l.v};
      next.run(l.dev, l.m, l.hidden, nullptr, nullptr, false, split);
      for (int i = 0; i < 4; ++i)
        save(stem + ".part" + std::to_string(i),
             l.dev.back(split[i], l.m * (i < 2 ? O : 128)));
    });
  }
};

}  // namespace push_test

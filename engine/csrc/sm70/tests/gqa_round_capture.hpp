// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Produce inputs with the unmodified operators, from embeddings through
// the first global attention layer. As in nvfp4_ahead_fixture, the external
// TSVs index the 1cw packs (here layers 0..3), and tokens holds real IDs.
#pragma once
#include "nvfp4_ahead_fixture.hpp"
#include <thread>

namespace round_test {
using namespace push_test;
using Words = vector<uint16_t>;
constexpr int Length = 131072, Chunk = 512, Head = 128;
constexpr int GraphLimit = 1048576, RingPages = 385;
constexpr int Stops[] = {100, 2000, 2049, 6161, 30000, 60000, 65539, 100000, Length};
constexpr float Scale = 3.87f;  // divided by sqrt(128) in FP32 below

inline string stem(int rank, int layer) {
  return std::to_string(rank) + "." + std::to_string(layer);
}

inline string tap(int rank, int layer, int end) {
  return stem(rank, layer) + "." + std::to_string(end);
}

struct Stage {
  Weight qkv;
  std::unique_ptr<Weight> out, gate, down;
  void *kc, *vc, *post{}, *ffn{}, *after{}, *next{};
  Stage(Device& dev, const Pack& p, int i)
      : qkv(dev, p, "layers." + std::to_string(i) + ".self_attn.qkvg_proj", SplitWidth, H),
        kc(dev.alloc(Length * Head * 2)), vc(dev.alloc(Length * Head * 2)) {
    if (i == 3) return;
    auto base = "layers." + std::to_string(i) + ".";
    auto norm = [&](string name) { return dev.put(p.tensor(name + ".weight", 2 * H)); };
    post = norm(base + "post_attention_layernorm");
    ffn = norm(base + "pre_feedforward_layernorm");
    after = norm(base + "post_feedforward_layernorm");
    next = norm("layers." + std::to_string(i + 1) + ".input_layernorm");
    out = std::make_unique<Weight>(dev, p, base + "self_attn.o_proj", H, O);
    gate = std::make_unique<Weight>(dev, p, base + "mlp.gate_up_proj", D * 2, H);
    down = std::make_unique<Weight>(dev, p, base + "mlp.down_proj", H, D);
  }
};

struct Reader {
  Device dev;
  Pack pack;
  const bool prompt;
  const int chunk;
  std::array<std::unique_ptr<Stage>, 4> stages;
  int *ids, *pos, *starts;
  void *embedding, *residual, *hidden, *pre, *ones, *rope, *work, *attn, *mid;
  void* split[4];
  void* qkvg{};
  OnecatComm comm{};
  Reader(const string& path, int rank, const vector<int>& tokens, const Words& table,
         bool for_prompt)
      : dev(rank), pack(path, rank), prompt(for_prompt), chunk(prompt ? 2048 : Chunk) {
    for (int i = 0; i < 4; ++i) stages[i] = std::make_unique<Stage>(dev, pack, i);
    vector<int> positions(Length + 1), bounds;
    std::iota(positions.begin(), positions.end(), 0);
    for (int i = 0; i <= chunk; ++i) bounds.insert(bounds.end(), {0, i});
    pos = dev.put(positions);
    starts = dev.put(bounds);
    ids = dev.put(tokens);
    embedding = dev.put(table);
    residual = dev.alloc(chunk * H * 2);
    hidden = dev.alloc(chunk * H * 2);
    pre = dev.put(pack.tensor("layers.0.input_layernorm.weight", 2 * H));
    ones = dev.put(Words(H, 0x3c00));
    rope = dev.alloc(Length * Head * sizeof(float));
    work = dev.alloc(Scratch);
    attn = dev.alloc(chunk * O * 2);
    mid = dev.alloc(chunk * D * 2);
    if (prompt) qkvg = dev.alloc(chunk * SplitWidth * 2);
    for (int i = 0; i < 4; ++i) split[i] = dev.alloc(chunk * (i < 2 ? O : Head) * 2);
    OP(onecat_rope_init_fp64_cache(rope, Length, Head, 500000., 1., dev.st));
    dev.sync();
  }
  void run(int vocab) {
    dev.bind();
    int offset = 0;
    // The prompt test also needs the neighbours of each eight-row sample.
    // Keep rank zero's full input to the two attention calls, plus the
    // input to the preceding projection for one layer replay.
    const bool record = prompt && dev.id == 0;
    Words queries[2], gates[2], layer_input;
    auto append = [&](Words& dst, const void* src, int n) {
      auto words = dev.back(src, n);
      dst.insert(dst.end(), words.begin(), words.end());
    };
    // Keep the measured prompt pass intact. The eight-row GEMV used at
    // the end of a writing sample rounds differently from prompt GEMM.
    const auto ends = prompt ? vector<int>{60000 - chunk, 60000, Length}
                             : vector<int>(std::begin(Stops), std::end(Stops));
    for (int end : ends) {
      while (offset < end) {
        const int m = prompt ? std::min(chunk, end - offset)
                             : offset == end - Rows ? Rows : std::min(chunk, end - Rows - offset);
        REQUIRE(m > 0);
        OP(onecat_embedding_lookup_fp16(ids + offset, embedding, residual, m, H, vocab, dev.st));
        OnecatRmsNormDesc rms{residual, nullptr, nullptr, nullptr, ones,
                              residual, m, 0, H, 1.e-5f, false};
        OP(onecat_rms_norm_fp16(&rms, dev.st));
        rms.output = hidden;
        rms.weight = pre;
        rms.gemma_style = true;
        OP(onecat_rms_norm_fp16(&rms, dev.st));
        for (int i = 0; i < 4; ++i) {
          Stage& s = *stages[i];
          if (prompt) {
            // Prompt GEMM produces one matrix. The fused four-output
            // projection used for a writing sample supports up to 512 rows.
            s.qkv.run(dev, m, hidden, qkvg, nullptr, false, nullptr, work);
            OnecatSplit4WayDesc parts{qkvg, split[0], split[1], split[2], split[3],
                                      m, O, O, Head, Head};
            OP(onecat_split_4way_fp16(&parts, dev.st));
          } else {
            s.qkv.run(dev, m, hidden, nullptr, nullptr, false, split, work);
          }
          if (record && i == 3 && end == 60000) {
            REQUIRE(m == 2048);
            append(layer_input, hidden, m * H);
          }
          const bool capture = !prompt && offset + m == end && (i == 0 || i == 3);
          string file = tap(dev.id, i, end);
          if (capture) {
            REQUIRE(m == Rows);
            save(file + ".h", dev.back(hidden, m * H));
            save(file + ".res", dev.back(residual, m * H));
            for (int j = 0; j < 4; ++j)
              save(file + "." + std::to_string(j), dev.back(split[j], m * (j < 2 ? O : Head)));
          }
          OnecatQkNormRopeKvDesc kv{split[0], split[2], split[3], ones, ones, rope,
              pos + offset, pos + offset, s.kc, s.vc, nullptr, nullptr, m, QueryHeads, 1,
              Head, i == 3 ? 0 : Head, Block, 1.e-5f, false, true, ONECAT_KV_FP16};
          OP(onecat_qk_norm_rope_kv_write(&kv, dev.st));
          if (record && (i == 0 || i == 3)) {
            append(queries[i / 3], split[0], m * O);
            append(gates[i / 3], split[1], m * O);
          }
          if (capture) save(file + ".q", dev.back(split[0], m * O));
          if (i == 3) break;
          OnecatPagedAttnDesc pa{split[0], s.kc, s.vc, nullptr, nullptr, pos, pos + offset + m,
              starts + 2 * m, attn, work, Scratch, 1, m, m, offset + m, Length / Block,
              QueryHeads, 1, Head, Block, 2048, Scale / std::sqrt(128.f), ONECAT_KV_FP16, true};
          OP(onecat_paged_attention_gated_fp16(dev.sess, &pa, split[1], dev.st));
          auto reduce = [&](void* post, void* next) {
            OnecatCommSandwichNormDesc n{hidden, residual, post, next, nullptr,
                m, H, 1.e-8f, 1.e-5f, true, true, false};
            if (m > 64) {
              OP(onecat_comm_prefill_sandwich_norm_fp16(comm, &n, dev.st));
            } else {
              OP(onecat_comm_1stage_push_sandwich_norm_fp16(comm, &n, dev.st));
            }
          };
          s.out->run(dev, m, attn, hidden, nullptr, false, nullptr, work);
          reduce(s.post, s.ffn);
          s.gate->run(dev, m, hidden, mid, nullptr, true, nullptr, work);
          s.down->run(dev, m, mid, hidden, nullptr, false, nullptr, work);
          reduce(s.after, s.next);
        }
        offset += m;
      }
      dev.sync();
      if (!dev.id) std::printf("captured through %d\n", end);
    }
    if (prompt && !record) return;
    if (record) {
      REQUIRE(layer_input.size() == 2048 * H);
      save("prompt.h", layer_input);
    }
    for (int i : {0, 3}) {
      auto file = stem(dev.id, i);
      if (record) {
        REQUIRE(queries[i / 3].size() == Length * O && gates[i / 3].size() == Length * O);
        save(file + ".q", queries[i / 3]);
        save(file + ".gate", gates[i / 3]);
      }
      save(file + ".k", dev.back(stages[i]->kc, Length * Head));
      save(file + ".v", dev.back(stages[i]->vc, Length * Head));
    }
  }
};

inline void capture(const string& path, bool prompt = false) {
  std::ifstream f("tokens");
  vector<int> ids(std::istream_iterator<int>{f}, {});
  REQUIRE(f.eof() && ids.size() == Length);
  // Upload just the distinct embedding rows, with unchanged words.
  vector<int> original;
  std::map<int, int> index;
  for (int& id : ids) {
    auto [it, inserted] = index.emplace(id, int(index.size()));
    if (inserted) original.push_back(id);
    id = it->second;
  }
  auto table = Pack(path, 0).embed(original);
  std::array<std::unique_ptr<Reader>, TP> ranks;
  OnecatSession sessions[TP]{};
  OnecatComm comms[TP]{};
  for (int i = 0; i < TP; ++i) {
    ranks[i] = std::make_unique<Reader>(path, i, ids, table, prompt);
    sessions[i] = ranks[i]->dev.sess;
  }
  OP(onecat_comm_create_local_p2p(sessions, TP, comms));
  std::array<std::thread, TP> workers;
  for (int i = 0; i < TP; ++i) {
    ranks[i]->comm = comms[i];
    workers[i] = std::thread([&, i] { ranks[i]->run(int(original.size())); });
  }
  for (auto& w : workers) w.join();
  for (auto& rank : ranks) {
    rank->dev.bind();
    onecat_comm_destroy(rank->comm);
  }
}
}  // namespace round_test

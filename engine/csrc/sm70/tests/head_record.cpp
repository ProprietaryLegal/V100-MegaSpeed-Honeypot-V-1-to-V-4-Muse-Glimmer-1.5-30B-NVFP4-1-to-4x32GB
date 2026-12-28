// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Eager test backend for recording single-chat drafts from the real server.
// Link to the serving backend and select this .so with ONECAT_BACKEND_LIB.
// Rename rounds.bin between requests. Never used during a timing run.
#include "onecat/comm.h"
#include "onecat/ops.h"
#include "runtime/internal.hpp"

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace {
template <typename F> F original(const char* name) {
  auto fn = reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
  if (!fn) {
    std::fprintf(stderr, "%s\n", dlerror());
    std::abort();
  }
  return fn;
}
constexpr int K = 7;
struct Record {
  int32_t anchor, draft[K], verify[K + 1];
  int32_t ids[K][16];
  float scores[K][16];
  uint16_t projected[K][256];
  uint16_t input[K][6656];
};
thread_local Record record;
enum class Phase { Idle, Head, Selected };
thread_local Phase phase = Phase::Idle;
template <typename T> void copy(OnecatStream stream, T& host, const void* src) {
  onecat::detail::ScopedDevice device(onecat::detail::unwrap_stream_device(stream));
  auto st = onecat::detail::unwrap_stream(stream);
  if (device.err != cudaSuccess ||
      cudaMemcpyAsync(&host, src, sizeof(T), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) std::abort();
}
void finish(OnecatStream st, int rows, const void* out) {
  if (phase != Phase::Selected || rows != K + 1) return;
  copy(st, record.verify, out);
  FILE* f = std::fopen("rounds.bin", "ab");
  if (!f || std::fwrite(&record, sizeof(record), 1, f) != 1 || std::fclose(f)) std::abort();
  phase = Phase::Idle;
}
}  // namespace

extern "C" OnecatStatus onecat_gemm_nvfp4(OnecatSession s, const OnecatGemmNvfp4Desc* d,
                                          OnecatStream st) {
  static auto fn = original<decltype(&onecat_gemm_nvfp4)>("onecat_gemm_nvfp4");
  auto rc = fn(s, d, st);
  if (rc == ONECAT_OK && d->m == K && (d->n == 50560 || d->n == 101120) && d->k == 6656 &&
      onecat::detail::unwrap_stream_device(st) == 0) {
    if (phase != Phase::Idle) std::abort();
    copy(st, record.input, d->input);
    phase = Phase::Head;
  }
  return rc;
}

extern "C" OnecatStatus onecat_spec_selector_score_and_walk_greedy(
    const OnecatSpecSelectorDesc* d, OnecatStream st) {
  static auto fn = original<decltype(&onecat_spec_selector_score_and_walk_greedy)>(
      "onecat_spec_selector_score_and_walk_greedy");
  auto rc = fn(d, st);
  if (rc == ONECAT_OK && d->batch_size == 1 && d->steps == K &&
      onecat::detail::unwrap_stream_device(st) == 0) {
    if (phase != Phase::Head || d->top_k != 16 || d->rank_dim != 256) std::abort();
    copy(st, record.anchor, d->anchor_ids);
    copy(st, record.draft, d->out_draft_ids);
    copy(st, record.ids, d->candidate_ids);
    copy(st, record.scores, d->unary_logits);
    copy(st, record.projected, d->hidden_proj);
    phase = Phase::Selected;
  }
  return rc;
}

extern "C" OnecatStatus onecat_p2p_ll_top1x(void* h, const void* vals, const int32_t* ids,
    int32_t* out, void* packed, int32_t rows, OnecatStream st) {
  static auto fn = original<decltype(&onecat_p2p_ll_top1x)>("onecat_p2p_ll_top1x");
  auto rc = fn(h, vals, ids, out, packed, rows, st);
  if (rc == ONECAT_OK) finish(st, rows, out);
  return rc;
}
extern "C" OnecatStatus onecat_reduce_local_argmax(const float* vals, const int32_t* ids,
    int32_t* out, int32_t world, int32_t rows, OnecatStream st) {
  static auto fn = original<decltype(&onecat_reduce_local_argmax)>("onecat_reduce_local_argmax");
  auto rc = fn(vals, ids, out, world, rows, st);
  if (rc == ONECAT_OK) finish(st, rows, out);
  return rc;
}

// draft_head PACK_DIR CUT PROJECTION OUT : makes the drafter's small word table, once, from the model's own head.
//
// For every draft the drafter ranks 202,048 words with all 6,656 columns of the head. This writes the same words with 1,536
// columns in 4 bits: table = (head - mean word) * up. The engine multiplies a hidden state by `down` first, ranks with the
// table, and gives the best 256 words of a card their exact scores from the full head. Drafts are proposals; the model's
// own full head checks every one of them.
//
// PACK_DIR is what `onecat pack` wrote for CUT cards (1, 2 or 4); its files are only read. PROJECTION holds `down` and then
// `up`, each 1,536 x 6,656 in FP16. engine/tools/v2/draft_head.cc fitted them on the drafter's states while the model
// answered config/draft-head-prompts.txt. OUT: 185 MB, with the marks of the pack, so that it fits this pack only.
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {
constexpr int kColumns = 6656, kWidth = 1536, kWords = 202048, kPart = 50560, kParts = 4, kBlock = 64;

[[noreturn]] void stop(const std::string& why) {
  std::fprintf(stderr, "draft_head: %s\n", why.c_str());
  std::exit(1);
}

template <class T>
void read(std::ifstream& f, T* to, size_t n, const std::string& what) {
  if (!f.read(reinterpret_cast<char*>(to), static_cast<std::streamsize>(n * sizeof(T)))) stop("cannot read " + what);
}

template <class T>
void write(std::ofstream& f, const T* from, size_t n) {
  if (!f.write(reinterpret_cast<const char*>(from), static_cast<std::streamsize>(n * sizeof(T)))) stop("cannot write: is the disk full?");
}

/// The value behind "name": in the text that begins at `at`.
double number(const std::string& text, size_t at, const std::string& name) {
  const size_t i = text.find("\"" + name + "\":", at);
  if (i == std::string::npos) stop("the pack's list has no " + name);
  return std::strtod(text.c_str() + i + name.size() + 3, nullptr);
}

struct Head {
  std::vector<uint8_t> codes, scales;  // 4 bits a weight; one E4M3 scale for 16 of them
  std::vector<uint64_t> marks;         // one a card
  float scale = 0;
};

Head load(const std::string& pack, int cut) {
  Head h;
  const size_t rows = size_t(kPart) * kParts / cut;
  h.codes.resize(rows * cut * kColumns / 2);
  h.scales.resize(rows * cut * kColumns / 16);
  for (int card = 0; card < cut; ++card) {
    const std::string name = pack + "/rank" + std::to_string(card) + ".1cw";
    std::ifstream f(name, std::ios::binary);
    uint64_t top[10];
    read(f, top, 10, name);
    const size_t start = top[2], length = top[3], base = top[4];
    if (top[0] != 0x3130303030574331 || length > 100'000'000) stop(name + " is no packed weight file");
    h.marks.push_back(top[6]);
    std::string list(length, '\0');
    f.seekg(static_cast<std::streamoff>(start));
    read(f, list.data(), length, name);
    const auto skipped = static_cast<size_t>(number(list, 0, "file_data_offset_in_arena"));
    auto get = [&](const std::string& what, uint8_t* to, size_t bytes) {
      const size_t at = list.find("{\"name\":\"" + what + "\"");
      if (at == std::string::npos) stop(name + " has no " + what);
      if (static_cast<size_t>(number(list, at, "nbytes")) != bytes) stop(what + " has another size");
      h.scale = static_cast<float>(number(list, at, "global_scale"));
      f.seekg(static_cast<std::streamoff>(static_cast<size_t>(number(list, at, "offset")) - skipped + base));
      read(f, to, bytes, name);
    };
    get("lm_head.weight_packed", h.codes.data() + card * rows * kColumns / 2, rows * kColumns / 2);
    get("lm_head.weight_scale", h.scales.data() + card * rows * kColumns / 16, rows * kColumns / 16);
  }
  if (!(h.scale > 0)) stop("the head has no scale");
  return h;
}

void unpack(const Head& h, size_t word, float* to) {
  static constexpr float size[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int g = 0; g < kColumns / 16; ++g) {
    const int s = h.scales[word * (kColumns / 16) + g], e = s >> 3;
    const float block = h.scale * (e ? std::ldexp(1 + (s & 7) / 8.f, e - 7) : (s & 7) / 512.f);
    for (int j = 0; j < 16; ++j) {
      const int c = (h.codes[word * (kColumns / 2) + 8 * g + j / 2] >> (4 * (j % 2))) & 15;
      to[16 * g + j] = size[c & 7] * (c < 8 ? block : -block);
    }
  }
}

/// One word's row as the kernel reads it: groups of 64 share a scale, 32 words lie in one tile.
void pack_word(const float* row, int word, uint32_t* codes, _Float16* scales) {
  const int lane = (word & 3) | ((word & 24) >> 1) | ((word & 4) << 2);
  for (int g = 0; g < kWidth; g += 64) {
    float peak = 0;
    for (int j = 0; j < 64; ++j) peak = std::max(peak, std::fabs(row[g + j]));
    if (!(peak < 65504.f * 7)) stop("a weight is not finite");
    scales[size_t(g / 64) * kPart + word] = static_cast<_Float16>(peak / 7);
    const float inverse = peak > 0 ? 7 / peak : 0;
    for (int j = 0; j < 64; j += 8) {
      uint32_t u = 0;
      for (int t = 0; t < 8; ++t) u |= uint32_t(std::lrint(row[g + j + t] * inverse) + 8) << ((t % 2) * 16 + (t / 2) * 4);
      codes[(size_t(word / 32) * (kWidth / 32) + (g + j) / 32) * 128 + lane * 4 + (j % 32) / 8] = u;
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  const int cut = argc == 5 ? std::atoi(argv[2]) : 0;
  if (cut != 1 && cut != 2 && cut != 4) stop("usage: draft_head PACK_DIR 1|2|4 PROJECTION OUT");
  std::vector<uint16_t> down(size_t(kWidth) * kColumns), up16(down.size());
  std::ifstream projection(argv[3], std::ios::binary);
  read(projection, down.data(), down.size(), "the projection");
  read(projection, up16.data(), up16.size(), "the projection");
  std::vector<float> up(up16.size());  // turned: a row for every column of the head
  for (int w = 0; w < kWidth; ++w)
    for (int c = 0; c < kColumns; ++c) up[size_t(c) * kWidth + w] = _cvtsh_ss(up16[size_t(w) * kColumns + c]);

  const Head head = load(argv[1], cut);
  std::vector<double> sum(kColumns, 0);
#pragma omp parallel
  {
    std::vector<double> mine(kColumns, 0);
    std::vector<float> row(kColumns);
#pragma omp for schedule(static)
    for (int word = 0; word < kWords; ++word) {
      unpack(head, word, row.data());
      for (int c = 0; c < kColumns; ++c) mine[c] += row[c];
    }
#pragma omp critical
    for (int c = 0; c < kColumns; ++c) sum[c] += mine[c];
  }
  std::vector<float> mean(kColumns);
  for (int c = 0; c < kColumns; ++c) mean[c] = float(sum[c] / kWords);

  std::ofstream out(argv[4], std::ios::binary);
  const int32_t shape[8] = {0x3148474d, kWidth, kColumns, kPart * kParts / cut, kWords, cut, 1, 1};
  std::vector<uint64_t> marks = head.marks;
  marks.resize(4, 0);
  write(out, shape, 8);
  write(out, marks.data(), 4);
  write(out, std::string(64, '0').data(), 64);  // where the fit of the engine's own tool names its recording
  write(out, down.data(), down.size());
  for (int part = 0; part < kParts; ++part) {
    std::vector<uint32_t> codes(size_t(kPart) * kWidth / 8);
    std::vector<_Float16> scales(size_t(kPart) * kWidth / 64);
#pragma omp parallel for schedule(dynamic, 4)
    for (int block = 0; block < kPart / kBlock; ++block) {
      // 64 words by 64 columns at a time: that piece of `up` stays in the processor's cache.
      std::vector<float> in(size_t(kBlock) * kColumns), rows(size_t(kBlock) * kWidth, 0.f);
      for (int w = 0; w < kBlock; ++w) {
        float* x = in.data() + size_t(w) * kColumns;
        unpack(head, size_t(part) * kPart + block * kBlock + w, x);
        for (int c = 0; c < kColumns; ++c) x[c] -= mean[c];
      }
      for (int tile = 0; tile < kColumns; tile += kBlock)
        for (int w = 0; w < kBlock; ++w) {
          float* o = rows.data() + size_t(w) * kWidth;
          for (int c = tile; c < tile + kBlock; c += 4) {
            const float* x = in.data() + size_t(w) * kColumns + c;
            const float* u = up.data() + size_t(c) * kWidth;
#pragma omp simd
            for (int j = 0; j < kWidth; ++j) o[j] += x[0] * u[j] + x[1] * u[kWidth + j] + x[2] * u[2 * kWidth + j] + x[3] * u[3 * kWidth + j];
          }
        }
      for (int w = 0; w < kBlock; ++w) pack_word(rows.data() + size_t(w) * kWidth, block * kBlock + w, codes.data(), scales.data());
    }
    write(out, codes.data(), codes.size());
    write(out, scales.data(), scales.size());
  }
  out.close();
  if (!out) stop("cannot write: is the disk full?");
}

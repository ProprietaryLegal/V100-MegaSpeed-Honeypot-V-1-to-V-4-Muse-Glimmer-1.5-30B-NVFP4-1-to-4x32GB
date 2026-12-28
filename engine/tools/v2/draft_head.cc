// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Offline TP4 calibration.
// In a scratch folder, with the system BLAS/LAPACK and a raw NVFP4 pack:
// g++ -march=native -O3 -std=c++20 draft_head.cc -lopenblas -o head
// bash draft_head_index.sh PACK
// ./head basis PACK
// Concatenate whole fit records from head_record.cpp (never the test set).
// ./head fit 1536 fit.bin "$(sha256sum fit.bin | cut -d' ' -f1)" PACK.head
// The sidecar goes beside the pack directory. No .1cw file is modified.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using Vec = std::vector<float>;
extern "C" void cblas_sgemm(int, int, int, int, int, int, float, const float*,
                            int, const float*, int, float, float*, int);
extern "C" void cblas_ssyrk(int, int, int, int, int, float, const float*, int,
                            float, float*, int);
extern "C" void ssyevd_(const char*, const char*, int*, float*, int*, float*,
                        float*, int*, int*, int*, int*);
constexpr int H = 6656, V = 202048, N = 50560, B = 2528, S = H * H;
static void req(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
template <class T>
void put(std::ofstream& f, const std::vector<T>& a) {
  req(bool(f.write((char*)a.data(), a.size() * sizeof(T))), "write");
}
template <class T>
void get(std::ifstream& f, std::vector<T>& a) {
  req(bool(f.read((char*)a.data(), a.size() * sizeof(T))), "read");
}
Vec eig(Vec& a) {
  int n = H, l = 2 * S + 6 * H + 1, j = 5 * H + 3, ok;
  Vec t(l), w(n);
  std::vector<int> k(j);
  ssyevd_("V", "U", &n, a.data(), &n, w.data(), t.data(), &l, k.data(), &j,
          &ok);
  req(ok == 0, "eigensolver failed");
  std::cerr << "eigenvalues " << w.front() << " ... " << w.back() << std::endl;
  return w;
}
void compute_basis(const std::string& path) {
  Vec cov(S), mu(H), a(B * H);
  std::vector<double> accum(H);
  std::vector<uint8_t> q(N * H / 2), sc(N * H / 16);
  std::ofstream f("head.f32", std::ios::binary);
  std::ofstream tags("manifest.bin", std::ios::binary);
  for (int rank = 0; rank < 4; ++rank) {
    const std::string stem = "rank" + std::to_string(rank);
    std::ifstream in(path + "/" + stem + ".1cw", std::ios::binary);
    uint64_t tag;
    req(bool(in.seekg(48).read(reinterpret_cast<char*>(&tag), 8)), "manifest");
    put(tags, std::vector<uint64_t>{tag});
    std::ifstream index(stem + ".tsv");
    int src;
    size_t offset, bytes;
    float scale, gs = 0;
    bool codes = false, scales = false;
    std::string name;
    while (index >> name >> src >> offset >> bytes >> scale) {
      if (name != "lm_head.weight_packed" && name != "lm_head.weight_scale") continue;
      req(src == rank && std::isfinite(scale) && scale > 0 &&
              (gs == 0 || gs == scale), "bad weight scale");
      gs = scale;
      req(bool(in.seekg(offset)), "tensor offset");
      if (name == "lm_head.weight_packed") {
        req(!codes && bytes == q.size(), "codes");
        get(in, q);
        codes = true;
      } else {
        req(!scales && bytes == sc.size(), "scales");
        get(in, sc);
        scales = true;
      }
    }
    req(codes && scales && index.eof(), "missing raw NVFP4 head");
    constexpr float mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    for (int b = 0; b < N; b += B) {
      const int live = std::min(B, V - rank * N - b);
      for (int g = 0; g < B * H / 16; ++g) {
        const int idx = b * (H / 16) + g;
        const int s = sc[idx], e = s >> 3;
        req(s < 127, "bad E4M3 scale");
        const float block = gs * (e ? std::ldexp(1 + (s & 7) / 8.f, e - 7)
                                    : (s & 7) / 512.f);
        for (int j = 0; j < 16; ++j) {
          const int c = (q[8 * idx + j / 2] >> (4 * (j % 2))) & 15;
          const float w = mag[c & 7] * (c < 8 ? block : -block);
          a[16 * g + j] = w;
          if (g < live * H / 16) accum[(16 * g + j) % H] += w;
        }
      }
      put(f, a);
      cblas_ssyrk(102, 121, 111, H, live, 1.f / V, a.data(), H, 1, cov.data(), H);
    }
    std::cerr << "Read rank " << rank << std::endl;
  }
  tags.close();
  f.close();
  req(bool(tags) && bool(f), "saving raw head");
  for (int i = 0; i < H; i++) {
    mu[i] = accum[i] / V;
    for (int j = 0; j <= i; j++) cov[i * H + j] -= mu[j] * mu[i];
  }
  auto val = eig(cov);
  std::ofstream o("basis.f32", std::ios::binary);
  put(o, mu);
  put(o, val);
  put(o, cov);
  o.close();
  req(bool(o), "failed to write basis");
}
extern "C" void sgeqrf_(int*, int*, float*, int*, float*, float*, int*, int*);
extern "C" void sorgqr_(int*, int*, int*, float*, int*, float*, float*, int*,
                        int*);
struct Record {
  int32_t anchor, draft[7], verify[8], ids[7][16];
  float scores[7][16];
  _Float16 projected[7][256], h[7][H];
};
static_assert(sizeof(Record) == 97728);
void multiply(const float* a, const float* b, float* c, int m, int n, int k,
              bool t = false) {
  cblas_sgemm(102, t ? 112 : 111, 111, m, n, k, 1, a, t ? k : m, b, k, 0, c, m);
}
std::vector<_Float16> halves(const Vec& v) {
  std::vector<_Float16> out(v.size());
  for (size_t j = 0; j < v.size(); j++) {
    req(std::isfinite(v[j]) && std::abs(v[j]) < 65504.f,
        "bad projection value");
    out[j] = static_cast<_Float16>(v[j]);
  }
  return out;
}
// QPN4 groups of 64 weights, low nibbles even, high nibbles odd.
// Store each 32-word tile in SM70 HMMA fragment order.
void pack(const Vec& table, int d, int start, std::vector<uint32_t>& codes,
          std::vector<_Float16>& scales) {
  for (int i = 0; i < B; ++i) {
    const int word = start + i;
    const int lane = (word & 3) | ((word & 24) >> 1) | ((word & 4) << 2);
    for (int g = 0; g < d; g += 64) {
      const float* x = table.data() + i * d + g;
      float peak = 0;
      for (int j = 0; j < 64; ++j) {
        req(std::isfinite(x[j]), "non-finite projected weight");
        peak = std::max(peak, std::abs(x[j]));
      }
      const float scale = peak / 7;
      req(scale < 65504, "scale overflow");
      scales[(g / 64) * N + word] = static_cast<_Float16>(scale);
      float inv = peak ? 7 / peak : 0;
      for (int j = 0; j < 64; j += 8) {
        uint32_t u = 0;
        for (int t = 0; t < 8; ++t) {
          int q = std::lrint(x[j + t] * inv);
          req(q >= -7 && q <= 7, "bad code");
          u |= uint32_t(q + 8) << ((t % 2) * 16 + (t / 2) * 4);
        }
        codes[(((word / 32) * (d / 32) + (g + j) / 32) * 32 + lane) * 4 +
              (j % 32) / 8] = u;
      }
    }
  }
}

void fit(int d, const char* input, const std::string& hash, const char* path) {
  req(d % 128 == 0 && d >= 128 && d <= 2560, "bad rank");
  req(hash.size() == 64 && hash.find_first_not_of("0123456789abcdef") ==
          std::string::npos, "pass the calibration file SHA256");
  Vec mu(H), sigma(H), base(S);
  std::ifstream basis("basis.f32", std::ios::binary);
  get(basis, mu);
  get(basis, sigma);
  get(basis, base);
  Vec x;
  std::ifstream rows(input, std::ios::binary);
  Record r;
  while (rows.read((char*)&r, sizeof(r)))
    for (auto& h : r.h)
      for (float f : h) x.push_back(f);
  req(x.size() < 2147483648ULL, "calibration set too large");
  int n = x.size() / H;
  req(rows.eof() && !rows.gcount() && n >= 7, "missing rows");
  std::cerr << "Fitting on " << n << " states\n";
  // Center the word weights but do not center the recorded inputs. In the
  // whitened word coordinates use 90% empirical second moment plus 10%
  // isotropic mass. Retain the directions with greatest score energy.
  double trace = std::inner_product(x.begin(), x.end(), x.begin(), 0.);
  Vec y(x.size()), cov(S);
  float floor = 0.1 * trace / (double(n) * H);
  for (int i = 0; i < H; i++) {
    sigma[i] = std::max(sigma[i], sigma.back() * 1e-9f);
    for (int j = 0; j < H; j++) base[H * i + j] *= std::sqrt(sigma[i]);
  }
  multiply(base.data(), x.data(), y.data(), H, n, H, true);
  cblas_ssyrk(102, 121, 111, H, n, 0.9f / n, y.data(), H, 0, cov.data(), H);
  for (int i = 0; i < H; i++) cov[i * H + i] += floor * sigma[i];
  auto eval = eig(cov);
  std::cerr << "energy fraction "
            << std::accumulate(eval.end() - d, eval.end(), 0.) /
                   std::accumulate(eval.begin(), eval.end(), 0.)
            << "\n";
  // A common rotation preserves the low-rank product and spreads outlier
  // channels across quantization groups. Scale both factors reciprocally.
  Vec rotation(d * d), tmp(d * H), z(d * H), down(d * H), up(d * H), tau(d);
  std::mt19937 gen(1);
  std::normal_distribution<float> normal;
  for (auto& v : rotation) v = normal(gen);
  int scratch = tmp.size(), ok;
  sgeqrf_(&d, &d, rotation.data(), &d, tau.data(), tmp.data(), &scratch, &ok);
  req(ok == 0, "QR");
  sorgqr_(&d, &d, &d, rotation.data(), &d, tau.data(), tmp.data(), &scratch,
          &ok);
  req(ok == 0, "orthogonal rotation");
  multiply(cov.data() + H * (H - d), rotation.data(), z.data(), H, d, d);
  multiply(base.data(), z.data(), down.data(), H, d, H);
  for (int c = 0; c < H; c++)
    for (int j = 0; j < H; j++) base[c * H + j] /= sigma[c];
  multiply(base.data(), z.data(), up.data(), H, d, H);
  multiply(down.data(), x.data(), y.data(), d, n, H, true);
  double rms = std::sqrt(
      std::inner_product(y.begin(), y.begin() + d * n, y.begin(), 0.) /
      (double(d) * n));
  req(rms > 0, "empty state");
  for (auto& v : down) v *= 8 / rms;
  for (auto& v : up) v *= rms / 8;
  auto mat = halves(down);
  Vec a(H * B), table(d * B);
  std::ifstream weights("head.f32", std::ios::binary);
  std::ifstream tags("manifest.bin", std::ios::binary);
  std::vector<uint64_t> manifests(4);
  get(tags, manifests);
  std::ofstream out(path, std::ios::binary);
  put(out, std::vector<int32_t>{0x3148474d, d, H, N, V, 4, 1, n});
  put(out, manifests);
  req(bool(out.write(hash.data(), hash.size())), "writing input digest");
  put(out, mat);
  for (int rank = 0; rank < 4; rank++) {
    std::vector<uint32_t> codes(N * d / 8);
    std::vector<_Float16> scales(N * d / 64);
    for (int i = 0; i < N; i += B) {
      get(weights, a);
      for (int j = 0; j < H * B; j++) a[j] -= mu[j % H];
      multiply(up.data(), a.data(), table.data(), d, B, H, true);
      pack(table, d, i, codes, scales);
    }
    put(out, codes);
    put(out, scales);
    std::cerr << "wrote rank " << rank << std::endl;
  }
  out.close();
  req(bool(out), "save failed");
}

int main(int argc, char** argv) try {
  if (argc == 3 && std::string(argv[1]) == "basis") {
    compute_basis(argv[2]);
  } else if (argc == 6 && std::string(argv[1]) == "fit") {
    size_t end = 0;
    int width = std::stoi(argv[2], &end);
    req(end == std::strlen(argv[2]), "invalid width");
    fit(width, argv[3], argv[4], argv[5]);
  } else {
    throw std::runtime_error("basis PACK or fit WIDTH TRAIN_FILE SHA256 OUTPUT");
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

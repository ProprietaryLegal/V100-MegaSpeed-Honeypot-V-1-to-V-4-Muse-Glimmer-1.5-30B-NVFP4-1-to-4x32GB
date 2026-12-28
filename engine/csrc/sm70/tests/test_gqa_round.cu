// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// CTest checks addressing. With external TP4 packs run capture PACK, then
// reference (no GPU), stock, edges under memcheck and check. For TP4 use
// laps PACK LAYER ROWS against the maker, merged-laps against ATTN1.
// The measured interval includes the projection, receive and gate/up.
// stages adds intermediate events for diagnosis. Both screens are short.
#include "gqa_round_timing.hpp"

int main(int argc, char** argv) {
  using namespace round_test;
  setbuf(stdout, nullptr);
  if (argc == 1) { addresses(); return 0; }
  string mode = argv[1];
  if (mode == "reference") {
    std::array<std::thread, TP> jobs;
    for (int i = 0; i < TP; ++i) jobs[i] = std::thread([i] { for (int l : {0, 3}) reference(i, l); });
    for (auto& j : jobs) j.join();
  } else if (mode == "capture" && argc == 3) {
    capture(argv[2]);
  } else if (mode == "probe") {
    REQUIRE(argc == 3);
    for (int m : {3, 8}) {
      for (int i : {0, 3}) {
        Group g(argv[2], i, m, false, false);
        for (int len : {2000, 30000, 100000}) g.laps(len, false);
      }
    }
  } else if (mode == "screen" || mode == "control") {
    REQUIRE(argc == 3);
    for (int i : {0, 3}) {
      Group g(argv[2], i, Rows, false, mode == "control");
      g.laps(i ? 60000 : 2000, mode == "control");
    }
  } else if (mode == "laps" || mode == "merged-laps" ||
             mode == "stages" || mode == "merged-stages" || mode == "layer-screen" ||
             mode == "merged-screen") {
    REQUIRE(argc == 5 || argc == 6);
    Compare compare = mode.starts_with("merged-") ? Compare::Merged : Compare::Maker;
    Clock timer = mode.ends_with("stages") ? Clock::Stages :
                  mode.ends_with("screen") ? Clock::Screen : Clock::Layer;
    Group g(argv[2], std::stoi(argv[3]), std::stoi(argv[4]), true, false, compare);
    if (argc == 6) g.laps(std::stoi(argv[5]), false, timer);
    else for (int len : {2000, 30000, 100000}) g.laps(len, false, timer);
  } else {
    auto fn = mode == "stock" ? nullptr : candidate();
    Device dev(0);
    if (mode == "off" || mode == "paired") {
      verify_route(dev, fn, mode == "paired");
    } else if (mode == "edges" || mode == "small") {
      for (int layer : {0, 3}) {
        for (int m : {1, Rows}) {
          const int end = m == 1 ? 100 : mode == "edges" ? Length : 6161;
          Sample s(dev, 0, layer, m, end);
          s.compare(fn, Sample::Case(s, end), Rows - m);
        }
      }
    } else if (mode == "stock" || mode == "check") {
      for (int layer : {0, 3}) {
        // Stock has a different maximum error for short draft groups.
        // Check each deployed width against its own stock result.
        for (int m : {3, Rows}) {
          for (int rank = 0; rank < TP; ++rank) {
            Sample s(dev, rank, layer, m, Length);
            for (int end : {2000, 30000, 60000, 100000})
              s.compare(fn, Sample::Case(s, end), Rows - m);
          }
        }
        if (fn) for (int end : {2000, 2049, 6161, 60000, 65539})
          verify_groups(dev, fn, layer, end);
      }
    } else {
      fail("unknown mode");
    }
  }
}

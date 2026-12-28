// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include "runtime/mg_switch.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "onecat/runtime.h"

namespace {
thread_local int32_t g_arm = 0;
}  // namespace

namespace onecat::detail {

MgSwitch::MgSwitch(const char* name) {
  const char* v = std::getenv(name);
  if (v == nullptr || std::strcmp(v, "0") == 0) return;
  if (std::strcmp(v, "1") == 0) {
    mode_ = Mode::kOn;
  } else if (std::strcmp(v, "ab") == 0) {
    mode_ = Mode::kByArm;
  } else {
    std::fprintf(stderr, "%s=%s: 0, 1 or ab\n", name, v);
    std::abort();
  }
}

bool MgSwitch::on() const noexcept {
  return mode_ == Mode::kOn || (mode_ == Mode::kByArm && g_arm == 1);
}

}  // namespace onecat::detail

extern "C" OnecatStatus onecat_mg_arm_set(int32_t arm) {
  if (arm != 0 && arm != 1) return ONECAT_ERR_INVALID_ARG;
  g_arm = arm;
  return ONECAT_OK;
}

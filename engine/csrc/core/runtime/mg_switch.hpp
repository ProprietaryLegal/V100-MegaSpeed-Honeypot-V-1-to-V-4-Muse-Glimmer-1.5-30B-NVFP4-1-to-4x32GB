// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// The switches of this build's own Muse Glimmer kernels, ONECAT_MG_<NAME>.
//   unset or 0   the maker's kernel
//   1            ours
//   ab           ours in what a thread launches or records while it stands on arm 1 (onecat_mg_arm_set): the server
//                then records every writing round twice and runs both by turns, to compare them in one process
#ifndef ONECAT_MG_SWITCH_HPP
#define ONECAT_MG_SWITCH_HPP

namespace onecat::detail {

class MgSwitch {
 public:
  // Reads the environment once; ends the program on a value it does not know.
  explicit MgSwitch(const char* name);
  // Both arms must be ready before the first graph is captured.
  bool configured() const noexcept { return mode_ != Mode::kOff; }
  bool on() const noexcept;

 private:
  enum class Mode { kOff, kOn, kByArm };
  Mode mode_ = Mode::kOff;
};

}  // namespace onecat::detail

#endif  // ONECAT_MG_SWITCH_HPP

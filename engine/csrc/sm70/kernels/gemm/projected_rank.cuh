// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once

#include "kernels/common/sm70_common.cuh"

namespace onecat::sm70 {
// Only for validated, aligned QPN4 ranking calls. Keep the same eight
// interleaved sums as one draft row, even when several share a tile.
OnecatStatus rank_draft_rows(const OnecatLmHeadQpnDesc& d, const half* input,
                             half* output, cudaStream_t stream);
}  // namespace onecat::sm70

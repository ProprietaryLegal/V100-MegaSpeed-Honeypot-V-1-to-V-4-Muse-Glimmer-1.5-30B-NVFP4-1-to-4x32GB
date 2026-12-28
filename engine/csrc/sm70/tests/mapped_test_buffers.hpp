// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "nvfp4_ahead_fixture.hpp"

namespace push_test {
// Reserve one extra granule but never map it. Base allocations followed by
// cudaFree of a neighbouring buffer cannot guarantee a hole in the VA space.
class EndMapping {
  CUdeviceptr base{};
  size_t mapped{}, reserved{};
 public:
  uint8_t* data;
  explicit EndMapping(size_t bytes) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    GPU(cudaGetDevice(&prop.location.id));
    size_t granule{};
    REQUIRE(cuMemGetAllocationGranularity(&granule, &prop,
        CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS);
    mapped = ((bytes + granule - 1) / granule) * granule;
    reserved = mapped + granule;
    REQUIRE(cuMemAddressReserve(&base, reserved, 0, 0, 0) == CUDA_SUCCESS);
    CUmemGenericAllocationHandle h{};
    REQUIRE(cuMemCreate(&h, mapped, &prop, 0) == CUDA_SUCCESS);
    REQUIRE(cuMemMap(base, mapped, 0, h, 0) == CUDA_SUCCESS);
    REQUIRE(cuMemRelease(h) == CUDA_SUCCESS);
    CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    REQUIRE(cuMemSetAccess(base, mapped, &access, 1) == CUDA_SUCCESS);
    data = reinterpret_cast<uint8_t*>(base + mapped - bytes);
  }
  EndMapping(const EndMapping&) = delete;
  ~EndMapping() {
    REQUIRE(cuMemUnmap(base, mapped) == CUDA_SUCCESS);
    REQUIRE(cuMemAddressFree(base, reserved) == CUDA_SUCCESS);
  }
};

struct Mark {
  cudaEvent_t event{};
  Mark() { GPU(cudaEventCreate(&event)); }
  ~Mark() { GPU(cudaEventDestroy(event)); }
  Mark(const Mark&) = delete;
  void record(cudaStream_t stream) const {
    GPU(cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal));
  }
  double until(const Mark& end) const {
    float ms{};
    GPU(cudaEventElapsedTime(&ms, event, end.event));
    REQUIRE(ms > 0);
    return ms * 1000.;
  }
};
}  // namespace push_test

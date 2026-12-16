#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace tqllm {

inline bool has_mma_m16n8() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        return false;
    }
    return major >= 8;
}

inline void require_mma(const char * what) {
    if (!has_mma_m16n8()) {
        throw std::runtime_error(std::string(what) + " requires sm_80 or newer");
    }
}

} // namespace tqllm

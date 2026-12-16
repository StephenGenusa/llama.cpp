#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "device_caps.hpp"

#include <cstddef>
#include <cstdint>

namespace tqllm {

struct WeightFormat;

struct Mat {
    const void *         p      = nullptr;
    uint32_t             type   = 0;
    int                  rows   = 0;
    int                  cols   = 0;
    const void *         aux    = nullptr;
    const WeightFormat * fmt    = nullptr;
    const void *         meta   = nullptr;
    uint32_t             layout = 0;
};

enum class A8OutMode : uint8_t { F32, BF16, BF16AsF32, F16FromBf16 };

struct A8Act {
    int8_t * q    = nullptr;
    float *  amax = nullptr;
    int *    sum  = nullptr;
};

struct A8ExpertRoutes {
    const int * slots        = nullptr;
    const int * counts       = nullptr;
    const int * assignments  = nullptr;
    int         tokens       = 0;
    int         topk         = 0;
    int         slot_count   = 0;
    int         list_stride  = 0;
    const int * dedup        = nullptr;
    int         dedup_groups = 0;
    int         size() const { return tokens * topk; }
};

struct A8ExpertOutput {
    void * values = nullptr;
    int *  dots   = nullptr;
};

} // namespace tqllm

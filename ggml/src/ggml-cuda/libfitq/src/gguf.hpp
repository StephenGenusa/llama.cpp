#pragma once

#include <cstdint>

namespace tqllm {

// Match ggml.h frozen FITQ enum IDs (v1: 50..60, v2: 61..75)
constexpr uint32_t GGML_FITQ_T2        = 50;
constexpr uint32_t GGML_FITQ_T2P5      = 51;
constexpr uint32_t GGML_FITQ_T3        = 52;
constexpr uint32_t GGML_FITQ_T3P5      = 53;
constexpr uint32_t GGML_FITQ_T4        = 54;
constexpr uint32_t GGML_FITQ_T5        = 55;
constexpr uint32_t GGML_FITQ_T6        = 56;
constexpr uint32_t GGML_FITQ_PLAIN8    = 57;
constexpr uint32_t GGML_FITQ_INT8ROW   = 58;
constexpr uint32_t GGML_FITQ_PACKEDROW = 59;
constexpr uint32_t GGML_FITQ_EXPS      = 60;
constexpr uint32_t GGML_FITQ_FQ0P5     = 61;
constexpr uint32_t GGML_FITQ_FQ0P75    = 62;
constexpr uint32_t GGML_FITQ_FQ1       = 63;
constexpr uint32_t GGML_FITQ_FQ1P25    = 64;
constexpr uint32_t GGML_FITQ_FQ1P5     = 65;
constexpr uint32_t GGML_FITQ_FQ1P75    = 66;
constexpr uint32_t GGML_FITQ_FQ2       = 67;
constexpr uint32_t GGML_FITQ_FQ2P5     = 68;
constexpr uint32_t GGML_FITQ_FQ3       = 69;
constexpr uint32_t GGML_FITQ_FQ3P5     = 70;
constexpr uint32_t GGML_FITQ_FQ4       = 71;
constexpr uint32_t GGML_FITQ_FQ4P5     = 72;
constexpr uint32_t GGML_FITQ_FQ5       = 73;
constexpr uint32_t GGML_FITQ_FQ5P5     = 74;
constexpr uint32_t GGML_FITQ_FQ6       = 75;

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int fitq_ggml_type_to_code(uint32_t type) {
    if (type >= GGML_FITQ_T2 && type <= GGML_FITQ_PLAIN8) {
        return int(type - GGML_FITQ_T2);
    }
    if (type >= GGML_FITQ_FQ0P5 && type <= GGML_FITQ_FQ6) {
        return 8 + int(type - GGML_FITQ_FQ0P5);
    }
    return -1;
}

} // namespace tqllm

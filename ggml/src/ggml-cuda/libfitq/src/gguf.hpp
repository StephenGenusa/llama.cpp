#pragma once

#include <cstdint>

namespace tqllm {

// Match ggml.h frozen FITQ enum IDs (50..60)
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

} // namespace tqllm

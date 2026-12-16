#pragma once

#include "common-context.cuh"

// FITQ CUDA ops (GGML_OP_FITQ, GGML_OP_FITQ_ID, GGML_OP_FITQ_GET_ROWS) via libfitq

bool ggml_cuda_fitq_supported(const ggml_tensor * op);
bool ggml_cuda_fitq_id_supported(const ggml_tensor * op);
bool ggml_cuda_fitq_get_rows_supported(const ggml_tensor * op);

void ggml_cuda_op_fitq(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_fitq_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_fitq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

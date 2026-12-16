#pragma once

#include "ggml-cpu-impl.h"

// CPU FITQ ops (GGML_OP_FITQ, GGML_OP_FITQ_ID, GGML_OP_FITQ_GET_ROWS)

#ifdef __cplusplus
extern "C" {
#endif

size_t ggml_compute_forward_fitq_work_size(const struct ggml_tensor * dst, int n_tasks);
void   ggml_compute_forward_fitq(const struct ggml_compute_params * params, struct ggml_tensor * dst);

size_t ggml_compute_forward_fitq_id_work_size(const struct ggml_tensor * dst, int n_tasks);
void   ggml_compute_forward_fitq_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);

void   ggml_compute_forward_fitq_get_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif

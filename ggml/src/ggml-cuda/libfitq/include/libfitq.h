#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace libfitq {

struct dense_desc {
    const void * w_data;      // column-tile-major packed streams (t2..t6, fq0p5..fq6) or row-major u8 (plain8)
    const void * meta_data;   // [FitqMat (64B) | in_signs | s_row (fp16 or fp32)[N] | out_signs]
    int          ggml_type;   // GGML_TYPE_FTQ_T2..FTQ_PLAIN8 (50..57) or GGML_TYPE_FTQ_FQ0P5..FTQ_FQ6 (61..75)
    int          rows;        // N
    int          cols;        // K
    int          rot_in_log2;
    int          rot_out_log2;
    int          sign_bytes;
};

struct expert_desc {
    const void * bank_data;   // [n_experts][slot_bytes], each slot starts with FitqMat
    int          rows;        // N
    int          cols;        // K
    uint32_t     slot_bytes;  // 64B-aligned slot stride
};

// Workspace query and execution for GGML_OP_FITQ (F32 in, F32 out).
size_t dense_workspace_bytes(const dense_desc & d, int tokens);
int    dense_matmul_f32(const dense_desc & d, const float * x, float * y, int tokens, void * workspace, cudaStream_t stream);

// Workspace query and execution for GGML_OP_FITQ_ID (F32 in, F32 out).
// ids is [tokens][topk] int32 expert indices on device.
// per_assignment = false -> x is [tokens][cols]; per_assignment = true -> x is [tokens * topk][cols].
size_t expert_workspace_bytes(const expert_desc & d, int tokens, int topk, size_t * act_bytes_out, size_t * extra_bytes_out);
int    expert_matmul_f32(const expert_desc & d, const float * x, const int32_t * ids, int tokens, int topk,
                         bool per_assignment, float * y, void * workspace, cudaStream_t stream);

// Execution for GGML_OP_FITQ_GET_ROWS (int8row or packedrow -> F32).
int    get_rows_f32(int ggml_type, const void * w_data, const void * meta_data, const int32_t * ids,
                    int K, int N, int code, int n_rows, float * out, cudaStream_t stream);

const char * last_error();

} // namespace libfitq

#include "fitq.cuh"
#include "common-arch.cuh"

#ifdef GGML_CUDA_FITQ
#include "libfitq.h"

#include <cstdint>

static char * fitq_align256(char * p) {
    return (char *) (((uintptr_t) p + 255u) & ~(uintptr_t) 255u);
}

bool ggml_cuda_fitq_supported(const ggml_tensor * op) {
    const ggml_tensor * w    = op->src[0];
    const ggml_tensor * x    = op->src[1];
    const ggml_tensor * meta = op->src[2];
    if (!w || !x || !meta) {
        return false;
    }
    if (!ggml_is_fitq_mat_type(w->type) || x->type != GGML_TYPE_F32 || meta->type != GGML_TYPE_I8) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    const int64_t T = x->ne[1] * x->ne[2] * x->ne[3];
    if (K <= 0 || N <= 0 || (K % 16) != 0 || (w->type != GGML_TYPE_FTQ_PLAIN8 && (N % 16) != 0)) {
        return false;
    }
    if (T < 0 || T > 65535) {
        return false;
    }
    const int32_t rot_in_log2  = ggml_get_op_params_i32(op, 0);
    const int32_t rot_out_log2 = ggml_get_op_params_i32(op, 1);
    if (rot_in_log2 < 0 || rot_in_log2 > 13 || rot_out_log2 < 0 || rot_out_log2 > 12) {
        return false;
    }
    if (K > 8192) {
        // Large K (> 8192) uses the zero-smem two-pass register activation path (requires rot_in <= 128 and K % 128 == 0)
        if (rot_in_log2 > 7 || (K % 128) != 0) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_fitq_id_supported(const ggml_tensor * op) {
    const ggml_tensor * bank = op->src[0];
    const ggml_tensor * x    = op->src[1];
    const ggml_tensor * ids  = op->src[2];
    if (!bank || !x || !ids) {
        return false;
    }
    if (bank->type != GGML_TYPE_FTQ_EXPS || x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(ids) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (bank->ne[0] <= 0 || (bank->ne[0] % 64) != 0) {
        return false;
    }
    const int32_t K = ggml_get_op_params_i32(op, 0);
    const int32_t N = ggml_get_op_params_i32(op, 1);
    if (K <= 0 || K > 8192 || (K % 16) != 0 || N <= 0 || (N % 16) != 0) {
        return false;
    }
    return true;
}

bool ggml_cuda_fitq_get_rows_supported(const ggml_tensor * op) {
    const ggml_tensor * w    = op->src[0];
    const ggml_tensor * ids  = op->src[1];
    const ggml_tensor * meta = op->src[2];
    if (!w || !ids || !meta) {
        return false;
    }
    if ((w->type != GGML_TYPE_FTQ_INT8ROW && w->type != GGML_TYPE_FTQ_PACKEDROW) ||
        ids->type != GGML_TYPE_I32 || meta->type != GGML_TYPE_I8) {
        return false;
    }
    if (!ggml_is_contiguous(ids) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int32_t K = ggml_get_op_params_i32(op, 0);
    const int32_t code = ggml_get_op_params_i32(op, 1);
    if (K <= 0 || (w->type == GGML_TYPE_FTQ_PACKEDROW && ((K % 32) != 0 || ((code == 8 || code == 9) && (K % 64) != 0)))) {
        return false;
    }
    return true;
}

void ggml_cuda_op_fitq(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * meta = dst->src[2];

    libfitq::dense_desc d{};
    d.w_data       = w->data;
    d.meta_data    = meta->data;
    d.ggml_type    = (int) w->type;
    d.rows         = (int) w->ne[1];
    d.cols         = (int) w->ne[0];
    d.rot_in_log2  = ggml_get_op_params_i32(dst, 0);
    d.rot_out_log2 = ggml_get_op_params_i32(dst, 1);
    d.sign_bytes   = ggml_get_op_params_i32(dst, 2);

    const int tokens = (int) (x->ne[1] * x->ne[2] * x->ne[3]);
    if (tokens <= 0) {
        return;
    }
    const size_t wsb = libfitq::dense_workspace_bytes(d, tokens);
    ggml_cuda_pool_alloc<char> wbuf(ctx.pool());
    void * ws = nullptr;
    if (wsb > 0) {
        wbuf.alloc(wsb + 256u);
        ws = fitq_align256(wbuf.ptr);
    }

    const int rc = libfitq::dense_matmul_f32(d, (const float *) x->data, (float *) dst->data, tokens, ws, ctx.stream());
    if (rc != 0) {
        GGML_ABORT("fitq: dense_matmul_f32 failed: %s", libfitq::last_error());
    }
}

void ggml_cuda_op_fitq_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * bank = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    libfitq::expert_desc d{};
    d.bank_data  = bank->data;
    d.cols       = ggml_get_op_params_i32(dst, 0);
    d.rows       = ggml_get_op_params_i32(dst, 1);
    d.slot_bytes = (uint32_t) bank->ne[0];

    const int topk   = (int) ids->ne[0];
    const int tokens = (int) ids->ne[1];
    if (topk <= 0 || tokens <= 0) {
        return;
    }
    const bool per_assignment = (x->ne[1] == topk && topk > 1);

    const size_t wsb = libfitq::expert_workspace_bytes(d, tokens, topk, nullptr, nullptr);
    ggml_cuda_pool_alloc<char> wbuf(ctx.pool());
    void * ws = nullptr;
    if (wsb > 0) {
        wbuf.alloc(wsb + 256u);
        ws = fitq_align256(wbuf.ptr);
    }

    const int rc = libfitq::expert_matmul_f32(
        d, (const float *) x->data, (const int32_t *) ids->data,
        tokens, topk, per_assignment, (float *) dst->data, ws, ctx.stream());
    if (rc != 0) {
        GGML_ABORT("fitq: expert_matmul_f32 failed: %s", libfitq::last_error());
    }
}

void ggml_cuda_op_fitq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * ids  = dst->src[1];
    const ggml_tensor * meta = dst->src[2];

    const int K      = ggml_get_op_params_i32(dst, 0);
    const int code   = ggml_get_op_params_i32(dst, 1);
    const int N      = (int) w->ne[1];
    const int n_rows = (int) ggml_nelements(ids);
    if (n_rows <= 0) {
        return;
    }

    const int rc = libfitq::get_rows_f32(
        (int) w->type, w->data, meta->data, (const int32_t *) ids->data,
        K, N, code, n_rows, (float *) dst->data, ctx.stream());
    if (rc != 0) {
        GGML_ABORT("fitq: get_rows_f32 failed: %s", libfitq::last_error());
    }
}

#else

bool ggml_cuda_fitq_supported(const ggml_tensor * op) {
    GGML_UNUSED(op);
    return false;
}

bool ggml_cuda_fitq_id_supported(const ggml_tensor * op) {
    GGML_UNUSED(op);
    return false;
}

bool ggml_cuda_fitq_get_rows_supported(const ggml_tensor * op) {
    GGML_UNUSED(op);
    return false;
}

void ggml_cuda_op_fitq(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fitq: built without libfitq");
}

void ggml_cuda_op_fitq_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fitq: built without libfitq");
}

void ggml_cuda_op_fitq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fitq: built without libfitq");
}

#endif

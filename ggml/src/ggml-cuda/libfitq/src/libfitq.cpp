#include "libfitq.h"
#include "fitq.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <string>

namespace libfitq {
namespace {

using namespace tqllm;
using namespace tqllm::fitq;

thread_local std::string g_last_error;

constexpr Mma kMmas[kFitqCodeCount] = {
    mma_t2, mma_t2p5, mma_t3, mma_t3p5, mma_t4, mma_t5, mma_t6, mma_p8,
    mma_fq0p5, mma_fq0p75, mma_fq1, mma_fq1p25, mma_fq1p5, mma_fq1p75,
    mma_fq2, mma_fq2p5, mma_fq3, mma_fq3p5, mma_fq4, mma_fq4p5,
    mma_fq5, mma_fq5p5, mma_fq6,
};

char * align_ptr(char * p, size_t align) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    return p + ((align - (u & (align - 1u))) & (align - 1u));
}

Mat make_dense_mat(const dense_desc & d) {
    Mat m{};
    m.p      = d.w_data;
    m.type   = uint32_t(d.ggml_type);
    m.rows   = d.rows;
    m.cols   = d.cols;
    m.meta   = d.meta_data;
    m.aux    = static_cast<const uint8_t *>(d.meta_data) + sizeof(FitqMat) + size_t(d.sign_bytes);
    m.layout = uint32_t(d.rot_in_log2) | (uint32_t(d.rot_out_log2) << 8);
    return m;
}

bool use_i8_cublas(const Mat & m, int n) {
    // cublasLt INT8 GEMM applies a single whole-token scale; reserve it for legacy FITQ v1 trellis codes (t2..t6).
    // FITQ 2.0 codes (fq0p5..fq6) and plain8 run through fitq_mma_k / p8_gemv which handle block-128 A8 natively.
    return m.type >= GGML_FITQ_T2 && m.type <= GGML_FITQ_T6 &&
           block_in(m.layout) > 1 && n >= 64 && (m.rows & 3) == 0 && (m.cols & 3) == 0 &&
           size_t(m.rows) * size_t(m.cols) <= (64ULL << 20);
}

} // namespace

const char * last_error() {
    return g_last_error.c_str();
}

size_t dense_workspace_bytes(const dense_desc & d, int tokens) {
    if (tokens <= 0) return 0;
    const Mat m = make_dense_mat(d);
    if (block_in(m.layout) == 1) {
        return 16u + fitq_align16(size_t(m.rows) * size_t(m.cols) * sizeof(float));
    }
    if (use_i8_cublas(m, tokens)) {
        const int cap = i8_chunk_size(m.rows, tokens);
        return 16u + fitq_align16(size_t(m.rows) * size_t(m.cols)) + 256u + kLtWsBytes +
               fitq_act_buf_bytes(m.cols, cap) +
               fitq_align16(size_t(cap) * size_t(m.rows) * sizeof(int));
    }
    const bool plain8    = m.type == GGML_FITQ_PLAIN8;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(m.p) & 15u) == 0;
    return dense_mma_workspace_bytes(m.rows, m.cols, tokens, plain8, aligned16, block_out(m.layout) == 1, false);
}

int dense_matmul_f32(const dense_desc & d, const float * x, float * y, int tokens, void * workspace, cudaStream_t stream) {
    try {
        if (tokens <= 0) return 0;
        const Mat m = make_dense_mat(d);
        const size_t need = dense_workspace_bytes(d, tokens);
        Scratch scratch(workspace, need, stream);
        char * ws = scratch.as<char>();

        if (block_in(m.layout) == 1) {
            matmul_original(m, x, y, false, A8OutMode::F32, tokens, stream, align_ptr(ws, 16u));
            scratch.release();
            return 0;
        }

        if (use_i8_cublas(m, tokens)) {
            const int cap = i8_chunk_size(m.rows, tokens);
            char * p = align_ptr(ws, 16u);
            auto * w8 = reinterpret_cast<int8_t *>(p);
            p += fitq_align16(size_t(m.rows) * size_t(m.cols));
            p = align_ptr(p, 256u);
            void * lt_ws = p;
            p += kLtWsBytes;
            const A8Act local_act = make_act_view(p, m.cols, cap);
            p += fitq_act_buf_bytes(m.cols, cap);
            auto * accum = reinterpret_cast<int *>(p);
            dequant_s8(m, w8, stream);
            const int ldx = act_stride(m.cols);
            const int code = fitq_ggml_type_to_code(m.type);
        if (code < 0 || code >= kFitqCodeCount) throw std::runtime_error("FITQ: invalid dense ggml type");
            for (int b = 0; b < tokens; b += cap) {
                const int count = std::min(cap, tokens - b);
                activate(m, x + size_t(b) * m.cols, count, local_act, stream);
                if (!gemm_i8_cublas(w8, local_act.q, m.rows, m.cols, ldx, count, accum, lt_ws, kLtWsBytes, stream)) {
                    kMmas[code](m, local_act, count, 32, 1, accum, stream);
                }
                epilogue_mode(m, local_act, accum, y + size_t(b) * m.rows, A8OutMode::F32, count, 1, stream);
            }
            scratch.release();
            return 0;
        }

        const auto plan = plan_dense_mma(m.rows, m.cols, tokens, m.type == GGML_FITQ_PLAIN8,
                                         (reinterpret_cast<uintptr_t>(m.p) & 15u) == 0, block_out(m.layout) == 1);
        char * p = ws ? align_ptr(ws, 16u) : nullptr;
        const A8Act local_act = make_act_view(p, m.cols, plan.cap);
        p += fitq_act_buf_bytes(m.cols, plan.cap);
        auto * accum = plan.fused_p8 ? nullptr : reinterpret_cast<int *>(p);
        const int code = fitq_ggml_type_to_code(m.type);
        if (code < 0 || code >= kFitqCodeCount) throw std::runtime_error("FITQ: invalid dense ggml type");

        if (plan.use_p8_gemv) {
            activate(m, x, tokens, local_act, stream);
            p8_gemv(m, local_act, tokens, accum, y, A8OutMode::F32, plan.fused_p8, stream);
            if (!plan.fused_p8) {
                epilogue_mode(m, local_act, accum, y, A8OutMode::F32, tokens, 1, stream);
            }
        } else {
            for (int b = 0; b < tokens; b += plan.cap) {
                const int count = std::min(plan.cap, tokens - b);
                activate(m, x + size_t(b) * m.cols, count, local_act, stream);
                kMmas[code](m, local_act, count, plan.tile, plan.splits, accum, stream);
                epilogue_mode(m, local_act, accum, y + size_t(b) * m.rows, A8OutMode::F32, count, plan.splits, stream);
            }
        }
        scratch.release();
        return 0;
    } catch (const std::exception & e) {
        g_last_error = e.what();
        return -1;
    }
}

size_t expert_workspace_bytes(const expert_desc & d, int tokens, int topk, size_t * act_bytes_out, size_t * extra_bytes_out) {
    if (tokens <= 0 || topk <= 0) {
        if (act_bytes_out) *act_bytes_out = 0;
        if (extra_bytes_out) *extra_bytes_out = 0;
        return 0;
    }
    const int a = tokens * topk;
    const size_t act_b = fitq_align16(fitq_act_buf_bytes(d.cols, a));
    A8ExpertRoutes routes{};
    routes.tokens = tokens;
    routes.topk   = topk;
    const size_t extra_b = fitq_align16(expert_extra_bytes(d.rows, d.cols, routes, false));
    if (act_bytes_out) *act_bytes_out = act_b;
    if (extra_bytes_out) *extra_bytes_out = extra_b;
    return 16u + act_b + extra_b;
}

int expert_matmul_f32(const expert_desc & d, const float * x, const int32_t * ids, int tokens, int topk,
                      bool per_assignment, float * y, void * workspace, cudaStream_t stream) {
    try {
        if (tokens <= 0 || topk <= 0) return 0;
        Mat bank{};
        bank.p      = d.bank_data;
        bank.type   = GGML_FITQ_EXPS;
        bank.rows   = d.rows;
        bank.cols   = d.cols;
        bank.layout = d.slot_bytes;

        A8ExpertRoutes routes{};
        routes.slots  = ids;
        routes.tokens = tokens;
        routes.topk   = topk;

        size_t act_b = 0, extra_b = 0;
        const size_t need = expert_workspace_bytes(d, tokens, topk, &act_b, &extra_b);
        Scratch scratch(workspace, need, stream);
        char * base     = align_ptr(scratch.as<char>(), 16u);
        void * act_ws   = base;
        void * extra_ws = base + act_b;

        expert_single_f32(bank, d.rows, x, routes, y, per_assignment, stream, act_ws, extra_ws);
        scratch.release();
        return 0;
    } catch (const std::exception & e) {
        g_last_error = e.what();
        return -1;
    }
}

int get_rows_f32(int ggml_type, const void * w_data, const void * meta_data, const int32_t * ids,
                 int K, int N, int code, int n_rows, float * out, cudaStream_t stream) {
    try {
        launch_get_rows_f32(ggml_type, w_data, meta_data, ids, K, N, code, n_rows, out, stream);
        return 0;
    } catch (const std::exception & e) {
        g_last_error = e.what();
        return -1;
    }
}

} // namespace libfitq

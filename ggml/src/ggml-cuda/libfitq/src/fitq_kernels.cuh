#pragma once

#include "fitq.hpp"
#include "fitq_codes.cuh"

namespace tqllm::fitq {

__device__ __forceinline__ const uint8_t * in_signs(const FitqSlot & h) {
    return reinterpret_cast<const uint8_t *>(&h + 1);
}

__device__ __forceinline__ const uint8_t * out_signs(const FitqSlot & h) {
    return in_signs(h) + h.sign_bytes + h.row_scale_bytes;
}

__device__ __forceinline__ float signed_value(float x, const uint8_t * bits, int i) {
    return (bits[i / 8] >> (i % 8)) & 1 ? -x : x;
}

// Plain8 slices advance the weight and scale pointers; the sign table is
// still indexed in the original matrix's rows.
__device__ __forceinline__ int output_sign_row(const Mat & m, const FitqSlot & h, int row) {
    const auto * scales = in_signs(h) + h.sign_bytes;
    const size_t elem = (h.flags & kFitqFlagSrowF32) ? sizeof(float) : sizeof(__half);
    return row + int((static_cast<const uint8_t *>(m.aux) - scales) / elem);
}

__device__ __forceinline__ float load_row_scale(const FitqSlot & h, const void * aux, int row) {
    if (h.flags & kFitqFlagSrowF32) {
        return __ldg(static_cast<const float *>(aux) + row);
    }
    return __half2float(__ldg(static_cast<const __half *>(aux) + row));
}

__device__ __forceinline__ void load_row_scales4(const FitqSlot & h, const void * aux, int r0, float (&sc)[4]) {
    if (h.flags & kFitqFlagSrowF32) {
        const auto * p = static_cast<const float *>(aux) + r0;
        sc[0] = __ldg(p + 0);
        sc[1] = __ldg(p + 1);
        sc[2] = __ldg(p + 2);
        sc[3] = __ldg(p + 3);
    } else {
        const auto * p = static_cast<const __half *>(aux) + r0;
        const __half2 h0 = *reinterpret_cast<const __half2 *>(p);
        const __half2 h1 = *reinterpret_cast<const __half2 *>(p + 2);
        sc[0] = __low2float(h0);
        sc[1] = __high2float(h0);
        sc[2] = __low2float(h1);
        sc[3] = __high2float(h1);
    }
}

// Bit-exact warp-register FWHT for block == 128 (zero branches, zero smem, zero barriers).
__device__ __forceinline__ void fwht_warp_128(float & v0, float & v1, float & v2, float & v3, int lane) {
    float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1);
    float a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
    v0 = __fadd_rn(a0, a2); v2 = __fsub_rn(a0, a2);
    v1 = __fadd_rn(a1, a3); v3 = __fsub_rn(a1, a3);
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, m);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, m);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, m);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, m);
        const bool hi = (lane & m) != 0;
        v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
        v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
        v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
        v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
    }
}

// Bit-exact warp-register FWHT for power-of-two block sizes up to 128.
// Lane l holds elements 4*l + 0..3 of a 128-element segment.
// Uses the exact Sylvester radix-2 order (step = 1, 2, 4, 8, 16, 32, 64) with __fadd_rn / __fsub_rn.
__device__ __forceinline__ void fwht_warp_le128(float & v0, float & v1, float & v2, float & v3, int lane, int block) {
    if (block == 128) {
        fwht_warp_128(v0, v1, v2, v3, lane);
        return;
    }
    if (block >= 2) {
        const float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1);
        const float a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    if (block >= 4) {
        const float a0 = __fadd_rn(v0, v2), a2 = __fsub_rn(v0, v2);
        const float a1 = __fadd_rn(v1, v3), a3 = __fsub_rn(v1, v3);
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    #pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
        if (block >= (m << 3)) {
            const float p0 = __shfl_xor_sync(0xffffffffu, v0, m);
            const float p1 = __shfl_xor_sync(0xffffffffu, v1, m);
            const float p2 = __shfl_xor_sync(0xffffffffu, v2, m);
            const float p3 = __shfl_xor_sync(0xffffffffu, v3, m);
            const bool hi = (lane & m) != 0;
            v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
            v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
            v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
            v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
        }
    }
}

// Each CTA owns complete rotation blocks. Bitwise indexing avoids runtime integer division.
__device__ inline void fwht_from(float * data, int count, int block, int start_step) {
    for (int step = start_step; step < block; step <<= 1) {
        const int mask = step - 1;
        for (int pair = threadIdx.x; pair < count / 2; pair += blockDim.x) {
            const int a = ((pair & ~mask) << 1) | (pair & mask);
            const float x = data[a], y = data[a + step];
            data[a] = __fadd_rn(x, y);
            data[a + step] = __fsub_rn(x, y);
        }
        __syncthreads();
    }
}

__device__ inline void fwht(float * data, int count, int block) {
    fwht_from(data, count, block, 1);
}

template<int Code>
__device__ __forceinline__ uint32_t weight4(const Mat & m, int row, int col) {
    const auto * w = static_cast<const uint32_t *>(m.p);
    if constexpr (Code == 7) {
        return w[(size_t(row) * m.cols + col) / 4];
    } else {
        const auto tile = size_t(col / 16) * (m.rows / 16) + row / 16;
        return decode4<Code, 256>(w + tile * fitq_tile_words(Code), 4 * (row % 16) + (col % 16) / 4);
    }
}

__device__ __forceinline__ void store_out(void * out, size_t idx, float value, A8OutMode mode) {
    switch (mode) {
        case A8OutMode::F32:         static_cast<float *>(out)[idx] = value; break;
        case A8OutMode::BF16:        static_cast<__nv_bfloat16 *>(out)[idx] = __float2bfloat16_rn(value); break;
        case A8OutMode::BF16AsF32:   static_cast<float *>(out)[idx] = __bfloat162float(__float2bfloat16_rn(value)); break;
        case A8OutMode::F16FromBf16: static_cast<__half *>(out)[idx] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(value))); break;
    }
}

__device__ inline float scaled_dot(const FitqSlot & h, int acc, int total, float step, float row_scale) {
    if (h.code == 7) return __fmul_rn(__fmul_rn(float(acc), step), row_scale);
    const int centre = __float2int_rn(__fmul_rn(__fsub_rn(h.centre, 128.f), 256.f));
    const int64_t numerator = int64_t(acc) * 256 - int64_t(centre) * total;
    const float scaled_num = __fmul_rn(float(numerator), 1.f / 256.f);
    return __fmul_rn(__fmul_rn(__fmul_rn(scaled_num, step), h.unit), row_scale);
}

__device__ __forceinline__ float block_scaled_centered(int acc, int sum_a, int c256, float step, bool is_plain8) {
    if (is_plain8) {
        return __fmul_rn(float(acc), step);
    }
    const int64_t numerator = int64_t(acc) * 256 - int64_t(c256) * int64_t(sum_a);
    return __fmul_rn(__fmul_rn(float(numerator), 1.f / 256.f), step);
}

__device__ __forceinline__ float scaled_dot_f(const FitqSlot & h, float acc_f, float row_scale) {
    if (h.code == 7) return __fmul_rn(acc_f, row_scale);
    return __fmul_rn(__fmul_rn(acc_f, h.unit), row_scale);
}

} // namespace tqllm::fitq

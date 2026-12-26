#pragma once

#include "fitq_mat.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace tqllm::fitq {

struct DeviceCode { int mode, V, state, coarse, fine, mul_coarse, mul_fine, tile_words; };

__host__ __device__ constexpr DeviceCode device_code(int code) {
    const auto p = fitq_code_params(code);
    return {p.mode_id, p.V, p.state_bits, p.coarse_bits, p.fine_bits, p.coarse_scale, p.fine_scale, p.tile_words};
}

__host__ __device__ constexpr int fitq_tile_words(int code) {
    return device_code(code).tile_words;
}

template<int State, int Ring = 0>
__device__ __forceinline__ uint32_t window(const uint32_t * words, int bits, int end) {
    if constexpr (Ring == 256) {
        // Full matrix tiles have a whole number of coarse words (except fq1p75: 64*7=448 = 14*32, also whole!).
        const uint32_t ubits = uint32_t(bits);
        const uint32_t wc = ubits >> 5;
        uint32_t first = uint32_t(end) + (ubits - uint32_t(State));
        if (first >= ubits) first -= ubits;
        const uint32_t word = first >> 5;
        const uint32_t shift = first & 31u;
        uint32_t word1 = word + 1u;
        if (word1 == wc) word1 = 0u;
        const uint32_t w0 = __ldg(words + word);
        const uint32_t w1 = shift ? __ldg(words + word1) : 0u;
        return __funnelshift_l(w1, w0, shift) >> (32 - State);
    } else {
        // Short rings can wrap inside a word, before its zero padding.
        const int first = (end + bits - State) % bits;
        uint32_t v = 0;
        int pos = first;
        for (int left = State; left > 0;) {
            const int count = min(left, min(bits - pos, 32 - pos % 32));
            const uint32_t chunk = (words[pos / 32] << (pos % 32)) >> (32 - count);
            v = count == 32 ? chunk : (v << count) | chunk;
            left -= count;
            pos += count;
            if (pos == bits) pos = 0;
        }
        return v;
    }
}

template<int Fine>
__device__ __forceinline__ uint32_t fine_lanes(const uint32_t * words, int step) {
    if constexpr (Fine == 3) {
        const uint32_t g = 3u * (uint32_t(step) >> 3), i = uint32_t(step) & 7u;
        if (i < 6u) return (__ldg(words + g + (i >> 1)) >> (3u * (i & 1u))) & 0x07070707u;
        if (i == 6u) return ((__ldg(words + g) >> 6) & 0x03030303u) | ((__ldg(words + g + 1u) >> 4) & 0x04040404u);
        return ((__ldg(words + g + 1u) >> 7) & 0x01010101u) | ((__ldg(words + g + 2u) >> 5) & 0x06060606u);
    } else {
        constexpr uint32_t per_word = 8u / uint32_t(Fine);
        const uint32_t mask = ((1u << Fine) - 1u) * 0x01010101u;
        return (__ldg(words + uint32_t(step) / per_word) >> (uint32_t(Fine) * (uint32_t(step) % per_word))) & mask;
    }
}

template<int Mode>
__device__ __forceinline__ uint32_t eval_coarse_quad(uint32_t state, uint32_t k0, uint32_t k1, uint32_t q) {
    if constexpr (Mode == 0) {
        const uint32_t x = state * k0;
        return x + (x & 0x87878787u) * 17u;
    } else if constexpr (Mode == 1) {
        const uint32_t X = (q == 0u) ? (state * k0) : (state * k1);
        return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (Mode == 2) {
        const uint32_t A = state * k0;
        const uint32_t B = state * k1;
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else if constexpr (Mode == 3) {
        const uint32_t A = state * k0;
        const uint32_t B = state * k1;
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    } else if constexpr (Mode == 16) {
        const uint32_t A = state * k0;
        return (q == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (Mode == 17) {
        const uint32_t A = state * k0;
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2u * q)) & 0x03030303u;
    } else { // Mode == 19
        const uint32_t A = state * k0;
        return (A >> (2u * q)) & 0x03030303u;
    }
}

// Four decoded weights in byte lanes at quad index `quad_idx` (elements 4*quad_idx .. 4*quad_idx+3).
// Works uniformly for V=4, V=8, and V=16 codes across v1 (0..6) and v2 (8..22).
template<int Code, int Ring = 0>
__device__ __forceinline__ uint32_t decode4(const uint32_t * words, int quad_idx, int count = Ring) {
    constexpr auto dc = device_code(Code);
    constexpr int nq = dc.V / 4;
    const int step = quad_idx / nq;
    const uint32_t q = uint32_t(quad_idx % nq);
    const int n_steps = count / dc.V;
    const int bits = n_steps * dc.coarse;
    const uint32_t state = window<dc.state, Ring>(words, bits, (step + 1) * dc.coarse);
    const uint32_t phase = uint32_t(step) & 3u;
    const uint32_t k0 = (dc.mode == 0) ? fitq_mix(phase) : fitq_split_lo(phase);
    const uint32_t k1 = (dc.mode == 0) ? 0u : fitq_split_hi(phase);
    const uint32_t cw = eval_coarse_quad<dc.mode>(state, k0, k1, q);
    if constexpr (dc.mode == 0) {
        return cw;
    } else if constexpr (dc.fine == 0) {
        return uint32_t(dc.mul_coarse) * cw;
    } else {
        const uint32_t fl = fine_lanes<dc.fine>(words + (bits + 31) / 32, step);
        return uint32_t(dc.mul_coarse) * cw + uint32_t(dc.mul_fine) * fl;
    }
}

// Warp-cooperative 16x16 tile decoder (all 32 lanes active), supporting V=4, V=8, and V=16.
// Lane l decodes byte-quad l (rows 0..7) and byte-quad l+32 (rows 8..15), matching mma_s8's A layout:
// g = lane / 4 (row within 8), t = lane % 4 (4 consecutive cols).
template<int Code>
struct WarpTileDecoder {
    static constexpr auto dc = device_code(Code);
    static constexpr int mode = dc.mode;
    static constexpr int V = dc.V;
    static constexpr int state = dc.state;
    static constexpr int coarse = dc.coarse;
    static constexpr int fine = dc.fine;
    static constexpr int mul_coarse = dc.mul_coarse;
    static constexpr int mul_fine = dc.mul_fine;
    static constexpr uint32_t n_steps = 256u / uint32_t(V);
    static constexpr uint32_t bits = n_steps * uint32_t(coarse);
    static constexpr uint32_t wc = bits / 32u;
    static constexpr uint32_t wf = uint32_t(dc.tile_words) - wc;
    static constexpr bool single_load = (fine == 0) || (wc + wf <= 32u);

    uint32_t w0_lo, w1_lo, sh_lo;
    uint32_t w0_hi, w1_hi, sh_hi;
    uint32_t k0, k1;
    uint32_t quad;
    uint32_t f_idx0_a, f_idx0_b, f_idx1_a, f_idx1_b;
    uint32_t f_sh_a, f_sh_b, f_msk_a, f_msk_b;

    static __device__ __forceinline__ void init_win(uint32_t step, uint32_t & w0, uint32_t & w1, uint32_t & sh) {
        uint32_t first = (step + 1u) * uint32_t(coarse) + (bits - uint32_t(state));
        if (first >= bits) first -= bits;
        w0 = first >> 5;
        w1 = w0 + 1u;
        if (w1 == wc) w1 = 0u;
        sh = first & 31u;
    }

    __device__ __forceinline__ explicit WarpTileDecoder(uint32_t lane) {
        uint32_t step_lo, step_hi;
        if constexpr (V == 4) {
            step_lo = lane;
            step_hi = lane + 32u;
            quad = 0u;
        } else if constexpr (V == 8) {
            step_lo = lane >> 1;
            step_hi = (lane >> 1) + 16u;
            quad = lane & 1u;
        } else { // V == 16
            step_lo = lane >> 2;
            step_hi = (lane >> 2) + 8u;
            quad = lane & 3u;
        }
        init_win(step_lo, w0_lo, w1_lo, sh_lo);
        init_win(step_hi, w0_hi, w1_hi, sh_hi);

        const uint32_t phase = step_lo & 3u;
        if constexpr (mode == 0) {
            k0 = fitq_mix(phase);
            k1 = 0u;
        } else {
            k0 = fitq_split_lo(phase);
            k1 = fitq_split_hi(phase);
            if constexpr (fine == 1) {
                constexpr uint32_t fbase = single_load ? wc : 0u;
                f_idx0_a = fbase + (lane >> 3);
                f_idx1_a = fbase + ((lane + 32u) >> 3);
                f_sh_a = lane & 7u;
            } else if constexpr (fine == 2) {
                constexpr uint32_t fbase = single_load ? wc : 0u;
                f_idx0_a = fbase + (lane >> 2);
                f_idx1_a = fbase + ((lane + 32u) >> 2);
                f_sh_a = 2u * (lane & 3u);
            } else if constexpr (fine == 4) {
                f_idx0_a = lane >> 1;
                f_idx1_a = (lane >> 1) + 16u;
                f_sh_a = 4u * (lane & 1u);
            } else if constexpr (fine == 3) {
                const uint32_t g0 = 3u * (lane >> 3);
                const uint32_t g1 = g0 + 12u;
                const uint32_t i = lane & 7u;
                const uint32_t oa = i < 6u ? (i >> 1) : (i == 6u ? 0u : 1u);
                const uint32_t ob = i == 6u ? 1u : 2u;
                f_idx0_a = g0 + oa; f_idx0_b = g0 + ob;
                f_idx1_a = g1 + oa; f_idx1_b = g1 + ob;
                f_sh_a = i < 6u ? 3u * (i & 1u) : (i == 6u ? 6u : 7u);
                f_sh_b = i == 6u ? 4u : 5u;
                f_msk_a = i < 6u ? 0x07070707u : (i == 6u ? 0x03030303u : 0x01010101u);
                f_msk_b = i < 6u ? 0u : (i == 6u ? 0x04040404u : 0x06060606u);
            }
        }
    }

    // Decodes 8 weights per lane (4 for row g, 4 for row g+8) from one 16x16 tile.
    // XorSign=true yields signed int8 weights (q ^ 0x80 == q - 128) ready for mma_s8 / cublasLt I8.
    template<bool XorSign = true>
    __device__ __forceinline__ void decode_tile(const uint32_t * __restrict__ tile, uint32_t lane,
                                                uint32_t & q_lo, uint32_t & q_hi) const {
        uint32_t cw, fw;
        if constexpr (fine == 0) {
            cw = lane < wc ? __ldg(tile + lane) : 0u;
            fw = 0u;
        } else if constexpr (single_load) {
            constexpr uint32_t tw = wc + wf;
            const uint32_t w = (tw == 32u || lane < tw) ? __ldg(tile + lane) : 0u;
            cw = w;
            fw = w;
        } else {
            cw = lane < wc ? __ldg(tile + lane) : 0u;
            fw = (wf == 32u || lane < wf) ? __ldg(tile + wc + lane) : 0u;
        }

        const uint32_t s_lo = __funnelshift_l(__shfl_sync(0xffffffffu, cw, w1_lo),
                                              __shfl_sync(0xffffffffu, cw, w0_lo), sh_lo) >> (32 - state);
        const uint32_t s_hi = __funnelshift_l(__shfl_sync(0xffffffffu, cw, w1_hi),
                                              __shfl_sync(0xffffffffu, cw, w0_hi), sh_hi) >> (32 - state);

        const uint32_t c0 = eval_coarse_quad<mode>(s_lo, k0, k1, quad);
        const uint32_t c1 = eval_coarse_quad<mode>(s_hi, k0, k1, quad);

        if constexpr (mode == 0) {
            q_lo = c0;
            q_hi = c1;
        } else if constexpr (fine == 0) {
            q_lo = uint32_t(mul_coarse) * c0;
            q_hi = uint32_t(mul_coarse) * c1;
        } else {
            uint32_t fl0, fl1;
            if constexpr (fine == 1) {
                fl0 = (__shfl_sync(0xffffffffu, fw, f_idx0_a) >> f_sh_a) & 0x01010101u;
                fl1 = (__shfl_sync(0xffffffffu, fw, f_idx1_a) >> f_sh_a) & 0x01010101u;
            } else if constexpr (fine == 2) {
                fl0 = (__shfl_sync(0xffffffffu, fw, f_idx0_a) >> f_sh_a) & 0x03030303u;
                fl1 = (__shfl_sync(0xffffffffu, fw, f_idx1_a) >> f_sh_a) & 0x03030303u;
            } else if constexpr (fine == 4) {
                fl0 = (__shfl_sync(0xffffffffu, fw, f_idx0_a) >> f_sh_a) & 0x0f0f0f0fu;
                fl1 = (__shfl_sync(0xffffffffu, fw, f_idx1_a) >> f_sh_a) & 0x0f0f0f0fu;
            } else {
                fl0 = ((__shfl_sync(0xffffffffu, fw, f_idx0_a) >> f_sh_a) & f_msk_a) |
                      ((__shfl_sync(0xffffffffu, fw, f_idx0_b) >> f_sh_b) & f_msk_b);
                fl1 = ((__shfl_sync(0xffffffffu, fw, f_idx1_a) >> f_sh_a) & f_msk_a) |
                      ((__shfl_sync(0xffffffffu, fw, f_idx1_b) >> f_sh_b) & f_msk_b);
            }
            q_lo = uint32_t(mul_coarse) * c0 + uint32_t(mul_fine) * fl0;
            q_hi = uint32_t(mul_coarse) * c1 + uint32_t(mul_fine) * fl1;
        }
        if constexpr (XorSign) {
            q_lo ^= 0x80808080u;
            q_hi ^= 0x80808080u;
        }
    }
};

} // namespace tqllm::fitq

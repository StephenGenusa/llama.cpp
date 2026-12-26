// Host helpers for FITQ v1 (GGML_TYPE_FTQ_T2..FTQ_EXPS) and FITQ 2.0
// (GGML_TYPE_FTQ_FQ0P5..FTQ_FQ6): ring/tile decode, Sylvester FWHT, header
// validation, and dequantization.
// Based on Morrowmake/fitq FORMAT.md (v1 & v2) and turbo-tan/tqllm (Apache-2.0).

#include "ggml.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// mode_id:
//   0  = v1 syav (t2..t3)
//   1  = Q2 (t3p5, fq1p25, fq1p5, fq1p75, fq3, fq3p5)
//   2  = Q3 (t4, t5, t6, fq2, fq2p5, fq4, fq4p5, fq5, fq5p5)
//   3  = Q4 (fq6)
//   16 = U4_V8 (fq1)
//   17 = V16_TERN (fq0p75)
//   19 = V16_LIN (fq0p5)
struct fitq_code_params {
    uint8_t mode_id;
    uint8_t V;
    uint8_t state_bits;
    uint8_t coarse_bits;
    uint8_t fine_bits;
    uint8_t coarse_scale;
    uint8_t fine_scale;
    uint8_t tile_words;
    float   centre;
};

constexpr fitq_code_params k_fitq_codes[GGML_FITQ_CODE_COUNT] = {
    // FITQ v1 (0..6)
    {  0,  4, 32,  8, 0, 0, 0, 16, 126.35546875f }, //  0: t2
    {  0,  4, 32, 10, 0, 0, 0, 20, 126.35546875f }, //  1: t2p5
    {  0,  4, 32, 12, 0, 0, 0, 24, 126.35546875f }, //  2: t3
    {  1,  4, 24,  6, 2, 1, 4, 28,  21.0f        }, //  3: t3p5
    {  2,  4, 32,  8, 2, 1, 4, 32,  28.5f        }, //  4: t4
    {  2,  4, 32,  8, 3, 4, 7, 40, 114.5f        }, //  5: t5
    {  2,  4, 32,  8, 4, 4, 3, 48, 112.5f        }, //  6: t6
    // plain8 sentinel (7)
    {  0,  4,  0,  0, 0, 0, 0, 64, 128.0f        }, //  7: plain8
    // FITQ 2.0 (8..22)
    { 19, 16, 32,  8, 0, 1, 0,  4,   1.5f        }, //  8: fq0p5
    { 17, 16, 32, 12, 0, 1, 0,  6,   1.0f        }, //  9: fq0p75
    { 16,  8, 32,  8, 0, 1, 0,  8,   7.5f        }, // 10: fq1
    {  1,  8, 32, 10, 0, 1, 0, 10,  15.0f        }, // 11: fq1p25
    {  1,  8, 32, 12, 0, 1, 0, 12,  15.0f        }, // 12: fq1p5
    {  1,  4, 32,  7, 0, 1, 0, 14,  15.0f        }, // 13: fq1p75
    {  2,  4, 32,  8, 0, 1, 0, 16,  22.5f        }, // 14: fq2
    {  2,  4, 32, 10, 0, 1, 0, 20,  22.5f        }, // 15: fq2p5
    {  1,  4, 32,  8, 1, 1, 8, 24,  19.0f        }, // 16: fq3
    {  1,  4, 24,  6, 2, 1, 4, 28,  21.0f        }, // 17: fq3p5
    {  2,  4, 32,  8, 2, 1, 4, 32,  28.5f        }, // 18: fq4
    {  2,  4, 32, 10, 2, 1, 4, 36,  28.5f        }, // 19: fq4p5
    {  2,  4, 32,  8, 3, 4, 7, 40, 114.5f        }, // 20: fq5
    {  2,  4, 24,  6, 4, 3, 4, 44,  97.5f        }, // 21: fq5p5
    {  3,  4, 32,  8, 4, 3, 4, 48, 120.0f        }, // 22: fq6
};

constexpr uint32_t k_mix[4]      = { 0x229c08b7u, 0x1721c301u, 0x1cbe79b1u, 0xef93fdedu };
constexpr uint32_t k_split_lo[4] = { 0xa4b0a0d3u, 0x56a38bfbu, 0x67bc822du, 0xed744423u };
constexpr uint32_t k_split_hi[4] = { 0xca260199u, 0xe0a3bae7u, 0x30541ca5u, 0x6764aa37u };

static inline bool fitq_is_packed_code(int code) {
    return (code >= 0 && code < GGML_FITQ_CODE_PLAIN8) ||
           (code >= GGML_FITQ_CODE_V2_FIRST && code < GGML_FITQ_CODE_COUNT);
}

static inline uint16_t load_le16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

static inline uint32_t load_le32(const uint8_t * p) {
    return (uint32_t) p[0]
        | ((uint32_t) p[1] << 8)
        | ((uint32_t) p[2] << 16)
        | ((uint32_t) p[3] << 24);
}

static inline float load_le_f32(const uint8_t * p) {
    const uint32_t u = load_le32(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline size_t fitq_sign_bytes(size_t count) {
    return ((count + 31u) / 32u) * 4u;
}

static inline bool fitq_zero_sign_padding(const uint8_t * bits, size_t n_bytes, size_t count) {
    if (count % 32u == 0) {
        return true;
    }
    if (n_bytes < 4u) {
        return false;
    }
    return (load_le32(bits + n_bytes - 4u) >> (count % 32u)) == 0;
}

static inline bool fitq_valid_half_scale(uint16_t h) {
    return (h & 0x7fffu) != 0 && (h & 0x7c00u) != 0x7c00u;
}

static inline bool fitq_valid_f32_scale(float f) {
    return std::isfinite(f) && std::fabs(f) >= 1.17549435e-38f;
}

static inline float fitq_decode_valid_half(uint16_t h) {
    const int exp = (h >> 10) & 31;
    const unsigned frac = h & 1023u;
    const float val = exp ? std::ldexp((float) (1024u + frac), exp - 25) : std::ldexp((float) frac, -24);
    return (h & 0x8000u) ? -val : val;
}

static inline void fitq_ring_word_counts(const fitq_code_params & c, size_t n_steps, size_t & wc, size_t & wf) {
    wc = (n_steps * (size_t) c.coarse_bits + 31u) / 32u;
    if (c.fine_bits == 0) {
        wf = 0;
    } else if (c.fine_bits == 1) {
        wf = (n_steps + 7u) / 8u;
    } else if (c.fine_bits == 2) {
        wf = n_steps / 4u;
    } else if (c.fine_bits == 3) {
        wf = (3u * n_steps + 7u) / 8u;
    } else {
        wf = n_steps / 2u;
    }
}

static inline bool fitq_valid_ring_len(const fitq_code_params & c, size_t values) {
    if (values == 0 || values > 256u || (values % 32u) != 0) {
        return false;
    }
    if (c.V == 16u && (values % 64u) != 0) {
        return false;
    }
    const size_t n_steps = values / (size_t) c.V;
    if ((n_steps % 4u) != 0 || n_steps * (size_t) c.coarse_bits < (size_t) c.state_bits) {
        return false;
    }
    return true;
}

static inline bool fitq_zero_ring_padding(const fitq_code_params & c, const uint8_t * stream, size_t values) {
    const size_t n_steps = values / (size_t) c.V;
    size_t wc = 0, wf = 0;
    fitq_ring_word_counts(c, n_steps, wc, wf);
    const size_t cbits = n_steps * (size_t) c.coarse_bits;
    const size_t cpad = 32u * wc - cbits;
    if (cpad > 0) {
        const uint32_t word = load_le32(stream + 4u * (wc - 1u));
        if ((word & ((1u << cpad) - 1u)) != 0u) {
            return false;
        }
    }
    if (c.fine_bits == 1u && (n_steps % 8u) == 4u) {
        if ((load_le32(stream + 4u * (wc + wf - 1u)) & 0xF0F0F0F0u) != 0u) {
            return false;
        }
    } else if (c.fine_bits == 3u && (n_steps % 8u) == 4u) {
        const uint32_t u0 = load_le32(stream + 4u * (wc + wf - 2u));
        const uint32_t u1 = load_le32(stream + 4u * (wc + wf - 1u));
        if (((u0 | u1) & 0xC0C0C0C0u) != 0u) {
            return false;
        }
    }
    return true;
}

static inline uint32_t fitq_state_window(const uint8_t * stream, unsigned bits, unsigned end, unsigned state_bits) {
    unsigned pos = (end + bits - state_bits) % bits;
    if ((bits & 31u) == 0 && bits >= 32u) {
        const unsigned wc = bits >> 5;
        const unsigned w0 = pos >> 5;
        const unsigned w1 = (w0 + 1u == wc) ? 0u : (w0 + 1u);
        const unsigned sh = pos & 31u;
        const uint32_t lo = load_le32(stream + 4u * w0);
        const uint32_t combined = sh ? ((lo << sh) | (load_le32(stream + 4u * w1) >> (32u - sh))) : lo;
        return combined >> (32u - state_bits);
    }
    uint32_t state = 0;
    for (unsigned i = 0; i < state_bits; ++i) {
        const uint32_t word = load_le32(stream + 4u * (pos / 32u));
        state = (state << 1) | ((word >> (31u - (pos % 32u))) & 1u);
        if (++pos == bits) {
            pos = 0;
        }
    }
    return state;
}

static inline uint32_t fitq_syav(uint32_t state, unsigned phase) {
    const uint32_t mixed = state * k_mix[phase];
    return (mixed & 0x87878787u) * 0x11u + mixed;
}

static inline uint32_t fitq_fine_word(const uint8_t * fine, unsigned step, unsigned bits, unsigned n_steps) {
    if (bits != 3u) {
        const unsigned steps_per_word = 8u / bits;
        const unsigned shift = (step % steps_per_word) * bits;
        const uint32_t mask = ((1u << bits) - 1u) * 0x01010101u;
        return (load_le32(fine + 4u * (step / steps_per_word)) >> shift) & mask;
    }
    const unsigned group = 3u * (step / 8u);
    const unsigned index = step % 8u;
    if (index < 6u) {
        return (load_le32(fine + 4u * (group + index / 2u)) >> (3u * (index % 2u))) & 0x07070707u;
    }
    (void) n_steps;
    const uint32_t middle = load_le32(fine + 4u * (group + 1u));
    if (index == 6u) {
        return ((load_le32(fine + 4u * group) >> 6) & 0x03030303u) | ((middle >> 4) & 0x04040404u);
    }
    return ((middle >> 7) & 0x01010101u) | ((load_le32(fine + 4u * (group + 2u)) >> 5) & 0x06060606u);
}

static void fitq_decode_ring_impl(const fitq_code_params & c, const uint8_t * stream, size_t length, uint8_t * values) {
    const unsigned n_steps = (unsigned) (length / (size_t) c.V);
    const unsigned bits = n_steps * (unsigned) c.coarse_bits;
    const uint8_t * fine = stream + 4u * ((bits + 31u) / 32u);
    const unsigned nq = (unsigned) c.V / 4u;

    for (unsigned step = 0; step < n_steps; ++step) {
        const uint32_t state = fitq_state_window(stream, bits, (step + 1u) * (unsigned) c.coarse_bits, c.state_bits);
        const unsigned phase = step & 3u;
        if (c.mode_id == 0u) {
            const uint32_t word = fitq_syav(state, phase);
            values[4u * step + 0u] = (uint8_t) (word);
            values[4u * step + 1u] = (uint8_t) (word >> 8);
            values[4u * step + 2u] = (uint8_t) (word >> 16);
            values[4u * step + 3u] = (uint8_t) (word >> 24);
            continue;
        }
        const uint32_t A = state * k_split_lo[phase];
        const uint32_t B = state * k_split_hi[phase];
        const uint32_t fw = c.fine_bits ? fitq_fine_word(fine, step, c.fine_bits, n_steps) : 0u;
        for (unsigned q = 0; q < nq; ++q) {
            uint32_t cw = 0;
            if (c.mode_id == 1u) {
                const uint32_t X = (q == 0u) ? A : B;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == 2u) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
            } else if (c.mode_id == 3u) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
            } else if (c.mode_id == 16u) {
                cw = (q == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == 17u) {
                const uint32_t S = A - ((A >> 1) & 0x55555555u);
                cw = (S >> (2u * q)) & 0x03030303u;
            } else if (c.mode_id == 19u) {
                cw = (A >> (2u * q)) & 0x03030303u;
            }
            const uint32_t word = (c.fine_bits > 0u && q == 0u)
                ? ((uint32_t) c.coarse_scale * cw + (uint32_t) c.fine_scale * fw)
                : ((uint32_t) c.coarse_scale * cw);
            const size_t base = (size_t) step * (size_t) c.V + 4u * (size_t) q;
            values[base + 0u] = (uint8_t) (word);
            values[base + 1u] = (uint8_t) (word >> 8);
            values[base + 2u] = (uint8_t) (word >> 16);
            values[base + 3u] = (uint8_t) (word >> 24);
        }
    }
}

static inline void fitq_apply_signs_f64(double * values, const uint8_t * sign_bits, size_t offset, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const size_t idx = offset + i;
        if ((sign_bits[idx >> 3] >> (idx & 7u)) & 1u) {
            values[i] = -values[i];
        }
    }
}

static bool fitq_validate_mat_header(const struct ggml_fitq_mat & hdr, int expected_code, bool expert,
                                     size_t payload_bytes, int64_t K, int64_t N) {
    if (hdr.magic != GGML_FITQ_MAGIC) {
        return false;
    }
    if (hdr.code >= GGML_FITQ_CODE_COUNT) {
        return false;
    }
    if (!expert && (int) hdr.code != expected_code) {
        return false;
    }
    const bool plain8 = hdr.code == GGML_FITQ_CODE_PLAIN8;
    if (K <= 0 || N <= 0 || hdr.cols != (uint32_t) K || hdr.rows != (uint32_t) N) {
        return false;
    }
    if (K % 16 != 0 || ((!plain8 || expert) && N % 16 != 0)) {
        return false;
    }
    if (hdr.rot_in_log2 > 13 || hdr.rot_out_log2 > 12) {
        return false;
    }
    const size_t rot_in  = (size_t) 1u << hdr.rot_in_log2;
    const size_t rot_out = (size_t) 1u << hdr.rot_out_log2;
    if ((size_t) K % rot_in != 0 || (size_t) N % rot_out != 0) {
        return false;
    }
    const bool srow_f32 = (hdr.flags & GGML_FITQ_FLAG_SROW_F32) != 0;
    const bool a8_blk   = (hdr.flags & GGML_FITQ_FLAG_A8_BLK) != 0;
    if (a8_blk) {
        const uint32_t bs = hdr.reserved[0];
        if (bs != 0u && (bs < 16u || (bs & (bs - 1u)) != 0u)) {
            return false;
        }
    } else if (hdr.reserved[0] != 0u) {
        return false;
    }
    for (int i = 1; i < 5; ++i) {
        if (hdr.reserved[i] != 0u) {
            return false;
        }
    }
    const uint8_t exp_flags = (uint8_t) (
        (rot_in  > 1u ? GGML_FITQ_FLAG_ROT_IN   : 0u) |
        (rot_out > 1u ? GGML_FITQ_FLAG_ROT_OUT  : 0u) |
        (srow_f32     ? GGML_FITQ_FLAG_SROW_F32 : 0u) |
        (a8_blk       ? GGML_FITQ_FLAG_A8_BLK   : 0u));
    if (hdr.flags != exp_flags) {
        return false;
    }
    const size_t exp_in_signs  = rot_in  > 1u ? fitq_sign_bytes((size_t) K) : 0u;
    const size_t exp_out_signs = rot_out > 1u ? fitq_sign_bytes((size_t) N) : 0u;
    const size_t exp_scales    = (size_t) N * (srow_f32 ? 4u : 2u);
    if (hdr.sign_bytes != exp_in_signs || hdr.out_sign_bytes != exp_out_signs || hdr.row_scale_bytes != exp_scales) {
        return false;
    }
    if (!std::isfinite(hdr.unit) || hdr.unit <= 0.0f || (plain8 && hdr.unit != 1.0f)) {
        return false;
    }
    if (!std::isfinite(hdr.centre) || hdr.centre != ggml_fitq_code_centre(hdr.code)) {
        return false;
    }
    const uint64_t exp_streams = plain8
        ? (uint64_t) N * (uint64_t) K
        : ((uint64_t) N / 16u) * ((uint64_t) K / 16u) * (uint64_t) ggml_fitq_tile_bytes(hdr.code);
    if ((uint64_t) hdr.stream_bytes != exp_streams) {
        return false;
    }
    const uint64_t meta_end = sizeof(hdr) + (uint64_t) hdr.sign_bytes + hdr.row_scale_bytes + hdr.out_sign_bytes;
    if (expert) {
        if (hdr.slot_bytes == 0 || hdr.slot_bytes % 64u != 0 || hdr.slot_bytes != payload_bytes) {
            return false;
        }
        const uint64_t stream_off = (meta_end + 15u) & ~(uint64_t) 15u;
        if (stream_off + hdr.stream_bytes > payload_bytes) {
            return false;
        }
    } else {
        if (hdr.slot_bytes != 0 || payload_bytes < meta_end) {
            return false;
        }
    }
    return true;
}

static bool fitq_dequant_common(const struct ggml_fitq_mat & hdr, const uint8_t * meta_base, const uint8_t * stream_base,
                                float * out) {
    const size_t N = hdr.rows;
    const size_t K = hdr.cols;
    const size_t rot_in  = (size_t) 1u << hdr.rot_in_log2;
    const size_t rot_out = (size_t) 1u << hdr.rot_out_log2;
    const bool srow_f32  = (hdr.flags & GGML_FITQ_FLAG_SROW_F32) != 0;

    const uint8_t * in_signs  = meta_base + sizeof(hdr);
    const uint8_t * scales    = in_signs + hdr.sign_bytes;
    const uint8_t * out_signs = scales + hdr.row_scale_bytes;

    if (rot_in > 1u && !fitq_zero_sign_padding(in_signs, hdr.sign_bytes, K)) {
        return false;
    }
    if (rot_out > 1u && !fitq_zero_sign_padding(out_signs, hdr.out_sign_bytes, N)) {
        return false;
    }

    std::vector<float> row_scales(N);
    if (srow_f32) {
        for (size_t r = 0; r < N; ++r) {
            const float f = load_le_f32(scales + 4u * r);
            if (!fitq_valid_f32_scale(f)) {
                return false;
            }
            row_scales[r] = f;
        }
    } else {
        for (size_t r = 0; r < N; ++r) {
            const uint16_t h = load_le16(scales + 2u * r);
            if (!fitq_valid_half_scale(h)) {
                return false;
            }
            row_scales[r] = fitq_decode_valid_half(h);
        }
    }

    if (hdr.code == GGML_FITQ_CODE_PLAIN8) {
        for (size_t r = 0; r < N; ++r) {
            const float sc = row_scales[r];
            const uint8_t * src = stream_base + r * K;
            float * dst = out + r * K;
            for (size_t c = 0; c < K; ++c) {
                dst[c] = ((float) src[c] - hdr.centre) * hdr.unit * sc;
            }
        }
    } else {
        const fitq_code_params & cp = k_fitq_codes[hdr.code];
        const size_t tile_bytes = ggml_fitq_tile_bytes(hdr.code);
        const size_t nt = N / 16u;
        const size_t kt = K / 16u;
        uint8_t tile[256];
        // Column-tile-major (input_major) order: tile_idx = kti * nt + rti
        for (size_t kti = 0; kti < kt; ++kti) {
            for (size_t rti = 0; rti < nt; ++rti) {
                const uint8_t * tptr = stream_base + (kti * nt + rti) * tile_bytes;
                fitq_decode_ring_impl(cp, tptr, 256u, tile);
                for (size_t i = 0; i < 16u; ++i) {
                    const size_t r = rti * 16u + i;
                    const float sc = row_scales[r];
                    float * dst = out + r * K + kti * 16u;
                    for (size_t j = 0; j < 16u; ++j) {
                        dst[j] = ((float) tile[16u * i + j] - hdr.centre) * hdr.unit * sc;
                    }
                }
            }
        }
    }

    if (rot_in > 1u || rot_out > 1u) {
        std::vector<double> scratch(rot_out * K);
        std::vector<double> col_buf(rot_out);
        for (size_t base = 0; base < N; base += rot_out) {
            for (size_t i = 0; i < rot_out * K; ++i) {
                scratch[i] = (double) out[base * K + i];
            }
            if (rot_in > 1u) {
                for (size_t r = 0; r < rot_out; ++r) {
                    double * row_ptr = scratch.data() + r * K;
                    ggml_fitq_fwht_f64(row_ptr, K, rot_in);
                    fitq_apply_signs_f64(row_ptr, in_signs, 0u, K);
                }
            }
            if (rot_out > 1u) {
                for (size_t c = 0; c < K; ++c) {
                    for (size_t r = 0; r < rot_out; ++r) {
                        col_buf[r] = scratch[r * K + c];
                    }
                    ggml_fitq_fwht_f64(col_buf.data(), rot_out, rot_out);
                    fitq_apply_signs_f64(col_buf.data(), out_signs, base, rot_out);
                    for (size_t r = 0; r < rot_out; ++r) {
                        scratch[r * K + c] = col_buf[r];
                    }
                }
            }
            for (size_t i = 0; i < rot_out * K; ++i) {
                out[base * K + i] = (float) scratch[i];
            }
        }
    }

    return true;
}

} // namespace

size_t ggml_fitq_ring_bytes(int code, size_t values) {
    if (!fitq_is_packed_code(code)) {
        return 0;
    }
    const fitq_code_params & cp = k_fitq_codes[code];
    if (!fitq_valid_ring_len(cp, values)) {
        return 0;
    }
    size_t wc = 0, wf = 0;
    fitq_ring_word_counts(cp, values / (size_t) cp.V, wc, wf);
    return 4u * (wc + wf);
}

size_t ggml_fitq_row_stream_bytes(int code, size_t width) {
    if (!fitq_is_packed_code(code) || width == 0 || (width % 32u) != 0) {
        return 0;
    }
    const fitq_code_params & cp = k_fitq_codes[code];
    if (cp.V == 16u && (width % 64u) != 0) {
        return 0;
    }
    const size_t full = ggml_fitq_ring_bytes(code, 256u);
    const size_t tail = width % 256u;
    if (tail != 0) {
        const size_t tb = ggml_fitq_ring_bytes(code, tail);
        if (tb == 0) {
            return 0;
        }
        return (width / 256u) * full + tb;
    }
    return (width / 256u) * full;
}

uint32_t ggml_fitq_tile_bytes(int code) {
    if (fitq_is_packed_code(code)) {
        return (uint32_t) k_fitq_codes[code].tile_words * 4u;
    }
    return code == GGML_FITQ_CODE_PLAIN8 ? 256u : 0u;
}

float ggml_fitq_code_centre(int code) {
    if (fitq_is_packed_code(code)) {
        return k_fitq_codes[code].centre;
    }
    return 128.0f;
}

bool ggml_fitq_decode_ring(int code, const uint8_t * stream, size_t stream_bytes, uint8_t * values, size_t n_values) {
    if (!fitq_is_packed_code(code) || !stream || !values) {
        return false;
    }
    const size_t expected = ggml_fitq_ring_bytes(code, n_values);
    if (expected == 0 || stream_bytes != expected) {
        return false;
    }
    const fitq_code_params & cp = k_fitq_codes[code];
    if (!fitq_zero_ring_padding(cp, stream, n_values)) {
        return false;
    }
    fitq_decode_ring_impl(cp, stream, n_values, values);
    return true;
}

void ggml_fitq_fwht_f64(double * values, size_t n, size_t block) {
    if (block <= 1u || n == 0) {
        return;
    }
    const double divisor = std::sqrt((double) block);
    for (size_t start = 0; start < n; start += block) {
        double * x = values + start;
        for (size_t half = 1u; half < block; half <<= 1) {
            for (size_t base = 0; base < block; base += 2u * half) {
                for (size_t j = base; j < base + half; ++j) {
                    const double a = x[j];
                    const double b = x[j + half];
                    x[j]        = a + b;
                    x[j + half] = a - b;
                }
            }
        }
        for (size_t j = 0; j < block; ++j) {
            x[j] /= divisor;
        }
    }
}

bool ggml_fitq_dequantize_mat(enum ggml_type type, const void * w_data, const void * meta_data, size_t meta_bytes,
                              int64_t K, int64_t N, float * out) {
    if (!ggml_is_fitq_mat_type(type) || !w_data || !meta_data || !out || meta_bytes < sizeof(struct ggml_fitq_mat)) {
        return false;
    }
    struct ggml_fitq_mat hdr;
    std::memcpy(&hdr, meta_data, sizeof(hdr));
    const int expected_code = ggml_fitq_type_to_code(type);
    if (expected_code < 0 || !fitq_validate_mat_header(hdr, expected_code, false, meta_bytes, K, N)) {
        return false;
    }
    return fitq_dequant_common(hdr, (const uint8_t *) meta_data, (const uint8_t *) w_data, out);
}

bool ggml_fitq_dequantize_slot(const void * slot_data, size_t slot_bytes, int64_t K, int64_t N, float * out) {
    if (!slot_data || !out || slot_bytes < sizeof(struct ggml_fitq_mat)) {
        return false;
    }
    struct ggml_fitq_mat hdr;
    std::memcpy(&hdr, slot_data, sizeof(hdr));
    if (!fitq_validate_mat_header(hdr, 0, true, slot_bytes, K, N)) {
        return false;
    }
    const uint64_t meta_end   = sizeof(hdr) + (uint64_t) hdr.sign_bytes + hdr.row_scale_bytes + hdr.out_sign_bytes;
    const uint64_t stream_off = (meta_end + 15u) & ~(uint64_t) 15u;
    const uint8_t * base = (const uint8_t *) slot_data;
    return fitq_dequant_common(hdr, base, base + stream_off, out);
}

bool ggml_fitq_decode_row(enum ggml_type type, const void * w_data, const void * meta_data, size_t meta_bytes,
                          int64_t K, int64_t N, int64_t row, float * out) {
    if ((type != GGML_TYPE_FTQ_INT8ROW && type != GGML_TYPE_FTQ_PACKEDROW) || !w_data || !meta_data || !out) {
        return false;
    }
    if (K <= 0 || N <= 0 || row < 0 || row >= N || meta_bytes < sizeof(struct ggml_fitq_mat) + (size_t) N * 2u) {
        return false;
    }
    struct ggml_fitq_mat hdr;
    std::memcpy(&hdr, meta_data, sizeof(hdr));
    if (hdr.magic != GGML_FITQ_MAGIC || hdr.rows != (uint32_t) N || hdr.cols != (uint32_t) K ||
        hdr.row_scale_bytes != (uint32_t) N * 2u || hdr.sign_bytes != 0 || hdr.out_sign_bytes != 0 ||
        !std::isfinite(hdr.unit) || hdr.unit <= 0.0f || !std::isfinite(hdr.centre)) {
        return false;
    }
    const uint8_t * scales = (const uint8_t *) meta_data + sizeof(hdr);
    const uint16_t sh = load_le16(scales + 2u * (size_t) row);
    if (!fitq_valid_half_scale(sh)) {
        return false;
    }
    const float sc = fitq_decode_valid_half(sh);

    if (type == GGML_TYPE_FTQ_INT8ROW) {
        if (hdr.code != GGML_FITQ_CODE_PLAIN8) {
            return false;
        }
        const uint8_t * src = (const uint8_t *) w_data + (size_t) row * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            out[c] = ((float) src[c] - hdr.centre) * hdr.unit * sc;
        }
        return true;
    }

    // FTQ_PACKEDROW (supports both v1 0..6 and v2 8..22)
    if (!fitq_is_packed_code(hdr.code)) {
        return false;
    }
    const size_t stride = ggml_fitq_row_stream_bytes(hdr.code, (size_t) K);
    if (stride == 0) {
        return false;
    }
    const fitq_code_params & cp = k_fitq_codes[hdr.code];
    const uint8_t * packed = (const uint8_t *) w_data + (size_t) row * stride;
    const size_t tail = (size_t) K % 256u;
    if (tail != 0) {
        const size_t tail_bytes = ggml_fitq_ring_bytes(hdr.code, tail);
        if (!fitq_zero_ring_padding(cp, packed + stride - tail_bytes, tail)) {
            return false;
        }
    }
    uint8_t vals[256];
    size_t off = 0;
    for (size_t col = 0; col < (size_t) K; col += 256u) {
        const size_t count = std::min<size_t>(256u, (size_t) K - col);
        const size_t bytes = ggml_fitq_ring_bytes(hdr.code, count);
        fitq_decode_ring_impl(cp, packed + off, count, vals);
        for (size_t i = 0; i < count; ++i) {
            out[col + i] = ((float) vals[i] - hdr.centre) * hdr.unit * sc;
        }
        off += bytes;
    }
    return true;
}

// Host helpers for FITQ types (GGML_TYPE_FTQ_T2..FTQ_EXPS, FORMAT.md):
// ring/tile decode, Sylvester FWHT, header validation, and dequantization.
// Based on Morrowmake/fitq FORMAT.md and turbo-tan/tqllm (Apache-2.0).

#include "ggml.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct fitq_code_params {
    uint8_t state_bits;
    uint8_t step_bits;
    uint8_t fine_bits;
    uint8_t coarse_scale;
    uint8_t fine_scale;
    float   centre;
};

constexpr fitq_code_params k_fitq_codes[7] = {
    { 32,  8, 0, 0, 0, 126.35546875f }, // 0: t2
    { 32, 10, 0, 0, 0, 126.35546875f }, // 1: t2p5
    { 32, 12, 0, 0, 0, 126.35546875f }, // 2: t3
    { 24, 14, 2, 1, 4,  21.0f        }, // 3: t3p5
    { 32, 16, 2, 1, 4,  28.5f        }, // 4: t4
    { 32, 20, 3, 4, 7, 114.5f        }, // 5: t5
    { 32, 24, 4, 4, 3, 112.5f        }, // 6: t6
};

constexpr uint32_t k_mix[4]      = { 0x229c08b7u, 0x1721c301u, 0x1cbe79b1u, 0xef93fdedu };
constexpr uint32_t k_split_lo[4] = { 0xa4b0a0d3u, 0x56a38bfbu, 0x67bc822du, 0xed744423u };
constexpr uint32_t k_split_hi[4] = { 0xca260199u, 0xe0a3bae7u, 0x30541ca5u, 0x6764aa37u };

static inline uint16_t load_le16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

static inline uint32_t load_le32(const uint8_t * p) {
    return (uint32_t) p[0]
        | ((uint32_t) p[1] << 8)
        | ((uint32_t) p[2] << 16)
        | ((uint32_t) p[3] << 24);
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

static inline float fitq_decode_valid_half(uint16_t h) {
    const int exp = (h >> 10) & 31;
    const unsigned frac = h & 1023u;
    const float val = exp ? std::ldexp((float) (1024u + frac), exp - 25) : std::ldexp((float) frac, -24);
    return (h & 0x8000u) ? -val : val;
}

static inline bool fitq_zero_ring_padding(const fitq_code_params & c, const uint8_t * stream, size_t values) {
    const size_t bits = (values / 4u) * (size_t) (c.step_bits - 4u * c.fine_bits);
    const size_t used = bits % 32u;
    if (used == 0) {
        return true;
    }
    const uint32_t word = load_le32(stream + 4u * (bits / 32u));
    return (word & (UINT32_MAX >> used)) == 0;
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

static inline uint32_t fitq_fine_word(const uint8_t * fine, unsigned step, unsigned bits) {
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
    const uint32_t middle = load_le32(fine + 4u * (group + 1u));
    if (index == 6u) {
        return ((load_le32(fine + 4u * group) >> 6) & 0x03030303u) | ((middle >> 4) & 0x04040404u);
    }
    return ((middle >> 7) & 0x01010101u) | ((load_le32(fine + 4u * (group + 2u)) >> 5) & 0x06060606u);
}

static inline uint32_t fitq_split_word(const fitq_code_params & c, uint32_t state, unsigned step, const uint8_t * fine) {
    constexpr uint32_t nibbles = 0x0f0f0f0fu;
    const unsigned phase = step & 3u;
    const uint32_t a = state * k_split_lo[phase];
    uint32_t coarse = (a & nibbles) + ((a >> 4) & nibbles);
    if (c.state_bits == 32u) {
        coarse += (state * k_split_hi[phase]) & nibbles;
    }
    return (uint32_t) c.coarse_scale * coarse + (uint32_t) c.fine_scale * fitq_fine_word(fine, step, c.fine_bits);
}

static void fitq_decode_steps(const fitq_code_params & c, const uint8_t * stream, size_t length, size_t first_step,
                              uint8_t * values, size_t n_values) {
    const unsigned coarse_step = (unsigned) (c.step_bits - 4u * c.fine_bits);
    const unsigned bits = (unsigned) (length / 4u) * coarse_step;
    const uint8_t * fine = stream + 4u * ((bits + 31u) / 32u);
    for (size_t i = 0; i < n_values / 4u; ++i) {
        const unsigned step = (unsigned) (first_step + i);
        const uint32_t state = fitq_state_window(stream, bits, (step + 1u) * coarse_step, c.state_bits);
        const uint32_t word = c.fine_bits ? fitq_split_word(c, state, step, fine) : fitq_syav(state, step & 3u);
        values[4u * i + 0u] = (uint8_t) (word);
        values[4u * i + 1u] = (uint8_t) (word >> 8);
        values[4u * i + 2u] = (uint8_t) (word >> 16);
        values[4u * i + 3u] = (uint8_t) (word >> 24);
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
    if (hdr.code > GGML_FITQ_CODE_PLAIN8) {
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
    for (int i = 0; i < 5; ++i) {
        if (hdr.reserved[i] != 0) {
            return false;
        }
    }
    if (hdr.flags != (uint8_t) (2u * (rot_in > 1u) + (rot_out > 1u))) {
        return false;
    }
    const size_t exp_in_signs  = rot_in  > 1u ? fitq_sign_bytes((size_t) K) : 0u;
    const size_t exp_out_signs = rot_out > 1u ? fitq_sign_bytes((size_t) N) : 0u;
    const size_t exp_scales    = (size_t) N * 2u;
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
    for (size_t r = 0; r < N; ++r) {
        const uint16_t h = load_le16(scales + 2u * r);
        if (!fitq_valid_half_scale(h)) {
            return false;
        }
        row_scales[r] = fitq_decode_valid_half(h);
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
        // Column-tile-major order: tile_idx = kti * nt + rti
        for (size_t kti = 0; kti < kt; ++kti) {
            for (size_t rti = 0; rti < nt; ++rti) {
                const uint8_t * tptr = stream_base + (kti * nt + rti) * tile_bytes;
                fitq_decode_steps(cp, tptr, 256u, 0u, tile, 256u);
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
    if (code < 0 || code >= 7 || values == 0 || values > 256u || (values % 32u) != 0) {
        return 0;
    }
    return (((values / 4u) * (size_t) k_fitq_codes[code].step_bits + 31u) / 32u) * 4u;
}

size_t ggml_fitq_row_stream_bytes(int code, size_t width) {
    if (code < 0 || code >= 7 || width == 0 || (width % 32u) != 0) {
        return 0;
    }
    const size_t tail = width % 256u;
    return (width / 256u) * ggml_fitq_ring_bytes(code, 256u) + (tail ? ggml_fitq_ring_bytes(code, tail) : 0u);
}

uint32_t ggml_fitq_tile_bytes(int code) {
    if (code >= 0 && code < 7) {
        return (uint32_t) k_fitq_codes[code].step_bits * 8u;
    }
    return code == GGML_FITQ_CODE_PLAIN8 ? 256u : 0u;
}

float ggml_fitq_code_centre(int code) {
    if (code >= 0 && code < 7) {
        return k_fitq_codes[code].centre;
    }
    return 128.0f;
}

bool ggml_fitq_decode_ring(int code, const uint8_t * stream, size_t stream_bytes, uint8_t * values, size_t n_values) {
    if (code < 0 || code >= 7 || !stream || !values) {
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
    fitq_decode_steps(cp, stream, n_values, 0u, values, n_values);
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
    const int expected_code = (int) type - (int) GGML_TYPE_FTQ_T2;
    if (!fitq_validate_mat_header(hdr, expected_code, false, meta_bytes, K, N)) {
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

    // FTQ_PACKEDROW
    if (hdr.code >= 7 || (K % 32) != 0) {
        return false;
    }
    const fitq_code_params & cp = k_fitq_codes[hdr.code];
    const size_t stride = ggml_fitq_row_stream_bytes(hdr.code, (size_t) K);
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
        fitq_decode_steps(cp, packed + off, count, 0u, vals, count);
        for (size_t i = 0; i < count; ++i) {
            out[col + i] = ((float) vals[i] - hdr.centre) * hdr.unit * sc;
        }
        off += bytes;
    }
    return true;
}

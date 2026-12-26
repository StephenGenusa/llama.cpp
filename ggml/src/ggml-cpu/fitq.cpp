#include "fitq.h"
#include "ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

static inline uint16_t fitq_cpu_le16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

static inline float fitq_cpu_half(const uint8_t * p) {
    return GGML_COMPUTE_FP16_TO_FP32((ggml_fp16_t) fitq_cpu_le16(p));
}

static inline float fitq_cpu_row_scale(const struct ggml_fitq_mat & hdr, const uint8_t * scales, size_t r) {
    if (hdr.flags & GGML_FITQ_FLAG_SROW_F32) {
        float f = 0.0f;
        std::memcpy(&f, scales + 4u * r, sizeof(f));
        return f;
    }
    return fitq_cpu_half(scales + 2u * r);
}

static inline void fitq_cpu_rotate_in(const float * x, size_t K, size_t rot_in, const uint8_t * in_signs,
                                      double * tmp, float * x_rot) {
    if (rot_in <= 1u) {
        std::memcpy(x_rot, x, K * sizeof(float));
        return;
    }
    for (size_t c = 0; c < K; ++c) {
        double v = (double) x[c];
        if ((in_signs[c >> 3] >> (c & 7u)) & 1u) {
            v = -v;
        }
        tmp[c] = v;
    }
    ggml_fitq_fwht_f64(tmp, K, rot_in);
    for (size_t c = 0; c < K; ++c) {
        x_rot[c] = (float) tmp[c];
    }
}

static inline void fitq_cpu_rotate_out(float * y, size_t N, size_t rot_out, const uint8_t * out_signs, double * tmp) {
    if (rot_out <= 1u) {
        return;
    }
    for (size_t r = 0; r < N; ++r) {
        tmp[r] = (double) y[r];
    }
    ggml_fitq_fwht_f64(tmp, N, rot_out);
    for (size_t r = 0; r < N; ++r) {
        double v = tmp[r];
        if ((out_signs[r >> 3] >> (r & 7u)) & 1u) {
            v = -v;
        }
        y[r] = (float) v;
    }
}

// Multiply rotated W (stored in column-tile-major order for code 0..6 or row-major for plain8)
// against rotated inputs x_rot (T rows of K) for rows [r0, r1).
static void fitq_cpu_matvec_rows(const struct ggml_fitq_mat & hdr, const uint8_t * streams, const uint8_t * scales,
                                 const float * x_rot, int64_t T, int64_t r0, int64_t r1, float * y_rot) {
    const int64_t K = hdr.cols;
    const int64_t N = hdr.rows;
    const float unit = hdr.unit;
    const float centre = hdr.centre;

    if (hdr.code == GGML_FITQ_CODE_PLAIN8) {
        for (int64_t r = r0; r < r1; ++r) {
            const float sc = fitq_cpu_row_scale(hdr, scales, (size_t) r);
            const uint8_t * w_row = streams + (size_t) r * (size_t) K;
            for (int64_t t = 0; t < T; ++t) {
                const float * xr = x_rot + (size_t) t * (size_t) K;
                double acc = 0.0;
                for (int64_t c = 0; c < K; ++c) {
                    acc += ((double) w_row[c] - (double) centre) * (double) xr[c];
                }
                y_rot[(size_t) t * (size_t) N + (size_t) r] = (float) (acc * (double) unit * (double) sc);
            }
        }
        return;
    }

    const int64_t nt = N / 16;
    const int64_t kt = K / 16;
    const size_t tile_bytes = ggml_fitq_tile_bytes(hdr.code);
    uint8_t tile[256];

    // r0 and r1 are aligned to 16-row tiles for packed codes
    for (int64_t rt = r0 / 16; rt < r1 / 16; ++rt) {
        float sc[16];
        for (int i = 0; i < 16; ++i) {
            sc[i] = fitq_cpu_row_scale(hdr, scales, (size_t) (rt * 16 + i));
        }
        for (int64_t t = 0; t < T; ++t) {
            for (int i = 0; i < 16; ++i) {
                y_rot[(size_t) t * (size_t) N + (size_t) (rt * 16 + i)] = 0.0f;
            }
        }
        for (int64_t kti = 0; kti < kt; ++kti) {
            const uint8_t * tptr = streams + ((size_t) kti * (size_t) nt + (size_t) rt) * tile_bytes;
            const bool ok = ggml_fitq_decode_ring(hdr.code, tptr, tile_bytes, tile, 256u);
            GGML_ASSERT(ok);
            for (int64_t t = 0; t < T; ++t) {
                const float * xr = x_rot + (size_t) t * (size_t) K + (size_t) (kti * 16);
                float * yr = y_rot + (size_t) t * (size_t) N + (size_t) (rt * 16);
                for (int i = 0; i < 16; ++i) {
                    double acc = 0.0;
                    const uint8_t * trow = tile + 16 * i;
                    for (int j = 0; j < 16; ++j) {
                        acc += ((double) trow[j] - (double) centre) * (double) xr[j];
                    }
                    yr[i] += (float) acc;
                }
            }
        }
        for (int64_t t = 0; t < T; ++t) {
            float * yr = y_rot + (size_t) t * (size_t) N + (size_t) (rt * 16);
            for (int i = 0; i < 16; ++i) {
                yr[i] *= unit * sc[i];
            }
        }
    }
}

size_t ggml_compute_forward_fitq_work_size(const struct ggml_tensor * dst, int n_tasks) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * x = dst->src[1];
    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    const int64_t T = x->ne[1] * x->ne[2] * x->ne[3];
    if (T <= 0) {
        return 0;
    }
    const size_t x_rot_bytes = (size_t) T * (size_t) K * sizeof(float);
    const size_t tmp_per_thr = ((size_t) std::max(K, N) + 16u) * sizeof(double);
    return x_rot_bytes + 64u + (size_t) n_tasks * tmp_per_thr;
}

void ggml_compute_forward_fitq(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * w    = dst->src[0];
    const struct ggml_tensor * x    = dst->src[1];
    const struct ggml_tensor * meta = dst->src[2];

    struct ggml_fitq_mat hdr;
    std::memcpy(&hdr, meta->data, sizeof(hdr));
    GGML_ASSERT(hdr.magic == GGML_FITQ_MAGIC);
    GGML_ASSERT((int64_t) hdr.cols == w->ne[0] && (int64_t) hdr.rows == w->ne[1]);

    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    const int64_t T = x->ne[1] * x->ne[2] * x->ne[3];
    if (T <= 0) {
        return;
    }
    const size_t rot_in  = (size_t) 1u << hdr.rot_in_log2;
    const size_t rot_out = (size_t) 1u << hdr.rot_out_log2;

    const uint8_t * meta_bytes = (const uint8_t *) meta->data;
    const uint8_t * in_signs   = meta_bytes + sizeof(hdr);
    const uint8_t * scales     = in_signs + hdr.sign_bytes;
    const uint8_t * out_signs  = scales + hdr.row_scale_bytes;

    const size_t x_rot_bytes = (size_t) T * (size_t) K * sizeof(float);
    float * x_rot = (float *) params->wdata;
    const size_t tmp_stride = (size_t) std::max(K, N) + 16u;
    double * tmp_base = (double *) (((uintptr_t) ((char *) params->wdata + x_rot_bytes + 63u)) & ~(uintptr_t) 63u);
    double * tmp = tmp_base + (size_t) params->ith * tmp_stride;

    // Phase 1: rotate inputs into x_rot
    const size_t x_nb1 = x->nb[1];
    for (int64_t t = params->ith; t < T; t += params->nth) {
        const float * xt = (const float *) ((const char *) x->data + (size_t) t * x_nb1);
        fitq_cpu_rotate_in(xt, (size_t) K, rot_in, in_signs, tmp, x_rot + (size_t) t * (size_t) K);
    }
    ggml_barrier(params->threadpool);

    // Phase 2: multiply rotated rows across threads (tile-aligned for packed codes)
    float * y_out = (float *) dst->data;
    if (hdr.code == GGML_FITQ_CODE_PLAIN8) {
        const int64_t dr = (N + params->nth - 1) / params->nth;
        const int64_t r0 = std::min(N, dr * params->ith);
        const int64_t r1 = std::min(N, r0 + dr);
        if (r0 < r1) {
            fitq_cpu_matvec_rows(hdr, (const uint8_t *) w->data, scales, x_rot, T, r0, r1, y_out);
        }
    } else {
        const int64_t nt = N / 16;
        const int64_t dt = (nt + params->nth - 1) / params->nth;
        const int64_t t0 = std::min(nt, dt * params->ith);
        const int64_t t1 = std::min(nt, t0 + dt);
        if (t0 < t1) {
            fitq_cpu_matvec_rows(hdr, (const uint8_t *) w->data, scales, x_rot, T, t0 * 16, t1 * 16, y_out);
        }
    }
    ggml_barrier(params->threadpool);

    // Phase 3: apply output inverse Hadamard + out_signs
    if (rot_out > 1u) {
        for (int64_t t = params->ith; t < T; t += params->nth) {
            fitq_cpu_rotate_out(y_out + (size_t) t * (size_t) N, (size_t) N, rot_out, out_signs, tmp);
        }
    }
}

size_t ggml_compute_forward_fitq_id_work_size(const struct ggml_tensor * dst, int n_tasks) {
    const int64_t K = ggml_get_op_params_i32(dst, 0);
    const int64_t N = ggml_get_op_params_i32(dst, 1);
    const size_t per_thr = ((size_t) K + 16u) * sizeof(float) + ((size_t) std::max(K, N) + 16u) * sizeof(double) + 64u;
    return (size_t) n_tasks * per_thr;
}

void ggml_compute_forward_fitq_id(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * bank = dst->src[0];
    const struct ggml_tensor * x    = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];

    const int64_t K = ggml_get_op_params_i32(dst, 0);
    const int64_t N = ggml_get_op_params_i32(dst, 1);
    const int64_t slot_bytes = bank->ne[0];
    const int64_t n_experts  = bank->ne[1];
    const int64_t topk       = ids->ne[0];
    const int64_t n_tokens   = ids->ne[1];
    const int64_t total_a    = topk * n_tokens;
    if (total_a <= 0) {
        return;
    }
    const bool per_assign    = x->ne[1] == topk && topk > 1;

    const size_t per_thr_bytes = ((size_t) K + 16u) * sizeof(float) + ((size_t) std::max(K, N) + 16u) * sizeof(double) + 64u;
    char * thr_buf = (char *) params->wdata + (size_t) params->ith * per_thr_bytes;
    float * x_rot = (float *) (((uintptr_t) thr_buf + 15u) & ~(uintptr_t) 15u);
    double * tmp  = (double *) (((uintptr_t) (x_rot + K + 16) + 15u) & ~(uintptr_t) 15u);

    const uint8_t * bank_base = (const uint8_t *) bank->data;

    for (int64_t a = params->ith; a < total_a; a += params->nth) {
        const int64_t tok = a / topk;
        const int64_t k   = a % topk;
        const int32_t slot = *(const int32_t *) ((const char *) ids->data + (size_t) tok * ids->nb[1] + (size_t) k * ids->nb[0]);
        GGML_ASSERT(slot >= 0 && slot < n_experts);

        const uint8_t * sptr = bank_base + (size_t) slot * (size_t) slot_bytes;
        struct ggml_fitq_mat hdr;
        std::memcpy(&hdr, sptr, sizeof(hdr));
        GGML_ASSERT(hdr.magic == GGML_FITQ_MAGIC && (int64_t) hdr.cols == K && (int64_t) hdr.rows == N);

        const size_t rot_in  = (size_t) 1u << hdr.rot_in_log2;
        const size_t rot_out = (size_t) 1u << hdr.rot_out_log2;
        const uint8_t * in_signs  = sptr + sizeof(hdr);
        const uint8_t * scales    = in_signs + hdr.sign_bytes;
        const uint8_t * out_signs = scales + hdr.row_scale_bytes;
        const uint64_t meta_end   = sizeof(hdr) + (uint64_t) hdr.sign_bytes + hdr.row_scale_bytes + hdr.out_sign_bytes;
        const uint64_t stream_off = (meta_end + 15u) & ~(uint64_t) 15u;
        const uint8_t * streams   = sptr + stream_off;

        const int64_t x1 = per_assign ? k : 0;
        const float * xt = (const float *) ((const char *) x->data + (size_t) tok * x->nb[2] + (size_t) x1 * x->nb[1]);
        float * yt = (float *) ((char *) dst->data + (size_t) tok * dst->nb[2] + (size_t) k * dst->nb[1]);

        fitq_cpu_rotate_in(xt, (size_t) K, rot_in, in_signs, tmp, x_rot);
        fitq_cpu_matvec_rows(hdr, streams, scales, x_rot, 1, 0, N, yt);
        fitq_cpu_rotate_out(yt, (size_t) N, rot_out, out_signs, tmp);
    }
}

void ggml_compute_forward_fitq_get_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * w    = dst->src[0];
    const struct ggml_tensor * ids  = dst->src[1];
    const struct ggml_tensor * meta = dst->src[2];

    const int64_t K = ggml_get_op_params_i32(dst, 0);
    const int64_t N = w->ne[1];
    const int64_t n0 = ids->ne[0];
    const int64_t n1 = ids->ne[1];
    const int64_t n2 = ids->ne[2];
    const int64_t total = n0 * n1 * n2;
    const size_t meta_bytes = ggml_nbytes(meta);

    for (int64_t idx = params->ith; idx < total; idx += params->nth) {
        const int64_t i2 = idx / (n0 * n1);
        const int64_t rem = idx % (n0 * n1);
        const int64_t i1 = rem / n0;
        const int64_t i0 = rem % n0;
        const int32_t row = *(const int32_t *) ((const char *) ids->data + (size_t) i2 * ids->nb[2] + (size_t) i1 * ids->nb[1] + (size_t) i0 * ids->nb[0]);
        GGML_ASSERT(row >= 0 && row < N);
        float * out = (float *) ((char *) dst->data + (size_t) i2 * dst->nb[3] + (size_t) i1 * dst->nb[2] + (size_t) i0 * dst->nb[1]);
        const bool ok = ggml_fitq_decode_row(w->type, w->data, meta->data, meta_bytes, K, N, row, out);
        GGML_ASSERT(ok);
    }
}

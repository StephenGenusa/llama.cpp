// FITQ unit tests: FORMAT.md section 6.8 ring vectors + CPU/CUDA parity for
// GGML_OP_FITQ (all 8 codes, rotations, batch sizes, K > 8192), GGML_OP_FITQ_ID
// (mixed-bit MoE expert bank), and GGML_OP_FITQ_GET_ROWS (int8row + packedrow).

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint32_t xorshift32(uint32_t & x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static float bits_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

static void store_le32(uint8_t * dst, uint32_t v) {
    dst[0] = (uint8_t) (v);
    dst[1] = (uint8_t) (v >> 8);
    dst[2] = (uint8_t) (v >> 16);
    dst[3] = (uint8_t) (v >> 24);
}

static void store_le16(uint8_t * dst, uint16_t v) {
    dst[0] = (uint8_t) (v);
    dst[1] = (uint8_t) (v >> 8);
}

static uint16_t f32_to_f16(float v) {
    return (uint16_t) ggml_fp32_to_fp16(v);
}

static void fail(const char * msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

static void check_true(bool cond, const char * msg) {
    if (!cond) {
        fail(msg);
    }
}

// -----------------------------------------------------------------------------
// 1. All 19 FORMAT.md section 6.8 ring test vectors
// -----------------------------------------------------------------------------

struct ring_vec {
    int      code;
    size_t   ring;
    uint32_t unit_bits;
    uint16_t srow_bits;
    uint32_t sum;
    uint32_t check;
    bool     has_w;
    uint32_t w8[8];
    const uint32_t * custom_words; // NULL => first W words of xorshift32(0x12345678)
    size_t   custom_nwords;
};

static void test_spec_vectors() {
    // Custom word sequences for t2p5 ring 160 / 32, t3 ring 160, t3p5 ring 160 / 32
    static const uint32_t t2p5_160[] = {
        0xF41BFF65u, 0xF514495Eu, 0xFBC95F61u, 0xD487F913u, 0x5F1414E1u, 0x6C831E85u, 0xE5249CACu, 0xA095D974u,
        0x6CD1C189u, 0xC8F9B4D9u, 0x323F96E8u, 0xDCBC25B9u, 0x596E0000u
    };
    static const uint32_t t2p5_32[] = {
        0x87985AA5u, 0x155B24A3u, 0x48200000u
    };
    static const uint32_t t3_160[] = {
        0xECDB3505u, 0xC501D738u, 0x0333B1ABu, 0xD5DB8E28u, 0x27C558C7u, 0x17622B89u, 0x10777280u, 0x3AC6BFF3u,
        0x4A2D848Fu, 0xAD3F23F1u, 0x6165CD71u, 0xC1BBA394u, 0x0CE65770u, 0x070EBAF4u, 0xDA5A095Cu
    };
    static const uint32_t t3p5_160[] = {
        0x87985AA5u, 0x155B24A3u, 0x4820F4C4u, 0x81B3AC98u, 0x703A0788u, 0x29A8E24Du, 0x89CA4F1Du, 0xC5180000u,
        0xD37862A7u, 0x3AB14B11u, 0x69BF3DF8u, 0x4E0F25F8u, 0xFCBE64A0u, 0x3565EA15u, 0x8CC6CEC6u, 0xF6DAAD69u,
        0xCD8C4692u, 0xEE9AA39Du
    };
    static const uint32_t t3p5_32[] = {
        0x87985AA5u, 0x155B0000u, 0x4820F4C4u, 0x81B3AC98u
    };

    const ring_vec vecs[] = {
        // 7 full 256-value tiles
        { 0, 256, 0x3C99E99Bu, 0x3555u, 32953u, 0x0043D88Eu, true,
          { 0xBF2DADD8u, 0x3E824B99u, 0xBD6FEDC0u, 0x3E045C8Cu, 0xBF240FD8u, 0x3F014321u, 0xBDEB5EDDu, 0xBE87C7B6u }, nullptr, 0 },
        { 1, 256, 0x3CA84241u, 0x3555u, 31815u, 0x003F11F1u, true,
          { 0x3E17B545u, 0xBE8D6D5Du, 0xBD9F2EBEu, 0xBE0EAC46u, 0xBE7ED16Fu, 0xBE9EF32Bu, 0x3F22568Au, 0x3E876E60u }, nullptr, 0 },
        { 2, 256, 0x3CAB35F1u, 0x3555u, 33981u, 0x0040FF36u, true,
          { 0x3F5553CDu, 0x3EA2C4EEu, 0x3F38CC96u, 0x3E21806Du, 0xBC8664F3u, 0x3DC2A06Bu, 0x3E1A5E9Fu, 0xBE1F70A7u }, nullptr, 0 },
        { 3, 256, 0x3E14F4B8u, 0x3555u,  5395u, 0x000A6906u, true,
          { 0xBF3A2642u, 0xBEADBD4Fu, 0x3E14EB69u, 0x00000000u, 0xBEC68F36u, 0xBEC68F36u, 0x3F5F611Du, 0x3EF83304u }, nullptr, 0 },
        { 4, 256, 0x3DF62ACFu, 0x3555u,  7444u, 0x000E8E63u, true,
          { 0x3E0F8FFFu, 0x3DCD16DAu, 0xBEAE536Du, 0x3E99D124u, 0xBF002E49u, 0x3DCD16DAu, 0x3F2932DAu, 0x3F14B092u }, nullptr, 0 },
        { 5, 256, 0x3D073D59u, 0x3555u, 29464u, 0x00395CEAu, true,
          { 0xBD4ACF58u, 0x3E5BB5F4u, 0xBD92794Eu, 0x3F089D72u, 0xBECDA073u, 0xBD92794Eu, 0x3E8A05FFu, 0x3E39E8BBu }, nullptr, 0 },
        { 6, 256, 0x3D16A4F8u, 0x3555u, 29236u, 0x0038D490u, true,
          { 0xBE03C81Cu, 0xBCFB0341u, 0x3D2FB57Bu, 0x3F2B009Eu, 0xBE86EB59u, 0x3DBC4270u, 0x3F087CF8u, 0x3F1509EFu }, nullptr, 0 },
        // 12 short rings (160 and 32 for t2p5, t3, t3p5, t4, t5, t6)
        { 1, 160, 0, 0, 20388u, 0x00199276u, false, {}, t2p5_160, 13 },
        { 1,  32, 0, 0,  3584u, 0x0000DE96u, false, {}, t2p5_32,  3 },
        { 2, 160, 0, 0, 20040u, 0x0018BCCDu, false, {}, t3_160,   15 },
        { 2,  32, 0, 0,  4353u, 0x00011CC9u, false, {}, nullptr,  0 },
        { 3, 160, 0, 0,  3394u, 0x00042672u, false, {}, t3p5_160, 18 },
        { 3,  32, 0, 0,   633u, 0x00002C29u, false, {}, t3p5_32,  4 },
        { 4, 160, 0, 0,  4656u, 0x0005B47Du, false, {}, nullptr,  0 },
        { 4,  32, 0, 0,   879u, 0x000039F6u, false, {}, nullptr,  0 },
        { 5, 160, 0, 0, 18894u, 0x00173B1Bu, false, {}, nullptr,  0 },
        { 5,  32, 0, 0,  3459u, 0x0000DCD3u, false, {}, nullptr,  0 },
        { 6, 160, 0, 0, 18658u, 0x0016F249u, false, {}, nullptr,  0 },
        { 6,  32, 0, 0,  3540u, 0x0000E2CDu, false, {}, nullptr,  0 },
    };

    for (size_t vi = 0; vi < sizeof(vecs) / sizeof(vecs[0]); ++vi) {
        const ring_vec & v = vecs[vi];
        const size_t nbytes = ggml_fitq_ring_bytes(v.code, v.ring);
        const size_t nwords = nbytes / 4u;
        std::vector<uint8_t> stream(nbytes);
        if (v.custom_words) {
            check_true(v.custom_nwords == nwords, "custom vector word count mismatch");
            for (size_t i = 0; i < nwords; ++i) {
                store_le32(stream.data() + 4u * i, v.custom_words[i]);
            }
        } else {
            uint32_t rng = 0x12345678u;
            for (size_t i = 0; i < nwords; ++i) {
                store_le32(stream.data() + 4u * i, xorshift32(rng));
            }
        }

        std::vector<uint8_t> q(v.ring, 0);
        check_true(ggml_fitq_decode_ring(v.code, stream.data(), stream.size(), q.data(), q.size()),
                   "ggml_fitq_decode_ring failed");

        uint32_t sum = 0;
        uint32_t chk = 0;
        for (size_t p = 0; p < v.ring; ++p) {
            sum += q[p];
            chk += (uint32_t) (p + 1u) * (uint32_t) q[p];
        }
        if (sum != v.sum || chk != v.check) {
            std::fprintf(stderr, "FAIL: vector %zu (code=%d ring=%zu): got sum=%u check=%08X, want sum=%u check=%08X\n",
                         vi, v.code, v.ring, sum, chk, v.sum, v.check);
            std::exit(1);
        }

        if (v.has_w) {
            const float unit   = bits_f32(v.unit_bits);
            const float centre = ggml_fitq_code_centre(v.code);
            const float srow   = ggml_fp16_to_fp32((ggml_fp16_t) v.srow_bits);
            for (int i = 0; i < 8; ++i) {
                const float w = ((float) q[i] - centre) * unit * srow;
                if (f32_bits(w) != v.w8[i]) {
                    std::fprintf(stderr, "FAIL: vector %zu w[%d] got %08X want %08X\n",
                                 vi, i, f32_bits(w), v.w8[i]);
                    std::exit(1);
                }
            }
        }
    }

    // All-zero invariant + non-zero pad rejection on t2p5 ring 32
    {
        std::vector<uint8_t> z(12, 0), q(32, 1);
        check_true(ggml_fitq_decode_ring(1, z.data(), z.size(), q.data(), q.size()), "all-zero ring");
        for (uint8_t b : q) check_true(b == 0, "all-zero invariant violated");
        z[8] = 1; // low pad bit in word 2 of t2p5 ring 32
        check_true(!ggml_fitq_decode_ring(1, z.data(), z.size(), q.data(), q.size()), "non-zero pad must be rejected");
    }

    std::printf("PASS: 19/19 FORMAT.md section 6.8 test vectors + pad checks\n");
}

// -----------------------------------------------------------------------------
// Helpers to synthesize valid FITQ matrices, expert slots, and row tables
// -----------------------------------------------------------------------------

static float default_unit(int code) {
    static const uint32_t bits[8] = {
        0x3C99E99Bu, 0x3CA84241u, 0x3CAB35F1u, 0x3E14F4B8u,
        0x3DF62ACFu, 0x3D073D59u, 0x3D16A4F8u, 0x3F800000u
    };
    return bits_f32(bits[code]);
}

static size_t sign_bytes_for(int n) {
    return ((size_t) n + 31u) / 32u * 4u;
}

static void fill_sign_bits(uint8_t * dst, int n, uint32_t & rng) {
    const size_t nb = sign_bytes_for(n);
    std::memset(dst, 0, nb);
    for (int i = 0; i < n; ++i) {
        if (xorshift32(rng) & 1u) {
            dst[i >> 3] |= (uint8_t) (1u << (i & 7));
        }
    }
}

static void make_dense_fitq(int code, int K, int N, int rot_in_log2, int rot_out_log2, uint32_t seed,
                            std::vector<uint8_t> & w_bytes, std::vector<uint8_t> & meta_bytes) {
    uint32_t rng = seed;
    const bool plain8 = (code == 7);
    const size_t sb = rot_in_log2  > 0 ? sign_bytes_for(K) : 0u;
    const size_t ob = rot_out_log2 > 0 ? sign_bytes_for(N) : 0u;
    const size_t rb = (size_t) N * 2u;
    const size_t stream_b = plain8
        ? (size_t) N * (size_t) K
        : (size_t) (N / 16) * (size_t) (K / 16) * (size_t) ggml_fitq_tile_bytes(code);

    struct ggml_fitq_mat hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic           = GGML_FITQ_MAGIC;
    hdr.code            = (uint8_t) code;
    hdr.rot_in_log2     = (uint8_t) rot_in_log2;
    hdr.rot_out_log2    = (uint8_t) rot_out_log2;
    hdr.flags           = (uint8_t) (2 * (rot_in_log2 > 0) + (rot_out_log2 > 0));
    hdr.rows            = (uint32_t) N;
    hdr.cols            = (uint32_t) K;
    hdr.sign_bytes      = (uint32_t) sb;
    hdr.row_scale_bytes = (uint32_t) rb;
    hdr.out_sign_bytes  = (uint32_t) ob;
    hdr.stream_bytes    = (uint32_t) stream_b;
    hdr.slot_bytes      = 0;
    hdr.unit            = default_unit(code);
    hdr.centre          = ggml_fitq_code_centre(code);

    meta_bytes.assign(sizeof(hdr) + sb + rb + ob, 0);
    std::memcpy(meta_bytes.data(), &hdr, sizeof(hdr));
    if (sb) fill_sign_bits(meta_bytes.data() + sizeof(hdr), K, rng);
    for (int r = 0; r < N; ++r) {
        const float sc = 0.05f + 0.005f * (float) (xorshift32(rng) % 40u);
        store_le16(meta_bytes.data() + sizeof(hdr) + sb + 2u * (size_t) r, f32_to_f16(sc));
    }
    if (ob) fill_sign_bits(meta_bytes.data() + sizeof(hdr) + sb + rb, N, rng);

    w_bytes.resize(stream_b);
    for (size_t i = 0; i < stream_b; i += 4u) {
        const uint32_t v = xorshift32(rng);
        for (size_t b = 0; b < 4u && i + b < stream_b; ++b) {
            w_bytes[i + b] = (uint8_t) (v >> (8u * b));
        }
    }
}

static void make_expert_slot(int code, int K, int N, int rot_in_log2, int rot_out_log2, size_t slot_bytes,
                             uint32_t seed, uint8_t * dst_slot) {
    std::vector<uint8_t> w_bytes, meta_bytes;
    make_dense_fitq(code, K, N, rot_in_log2, rot_out_log2, seed, w_bytes, meta_bytes);
    struct ggml_fitq_mat hdr;
    std::memcpy(&hdr, meta_bytes.data(), sizeof(hdr));
    hdr.slot_bytes = (uint32_t) slot_bytes;
    const size_t stream_off = (meta_bytes.size() + 15u) & ~size_t(15u);
    check_true(stream_off + w_bytes.size() <= slot_bytes, "expert slot_bytes too small");
    std::memset(dst_slot, 0, slot_bytes);
    std::memcpy(dst_slot, &hdr, sizeof(hdr));
    std::memcpy(dst_slot + sizeof(hdr), meta_bytes.data() + sizeof(hdr), meta_bytes.size() - sizeof(hdr));
    std::memcpy(dst_slot + stream_off, w_bytes.data(), w_bytes.size());
}

static double max_rel_err(const std::vector<float> & a, const std::vector<float> & b) {
    double max_diff = 0.0;
    double max_ref  = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs((double) a[i] - (double) b[i]));
        max_ref  = std::max(max_ref,  std::fabs((double) a[i]));
    }
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

static double rms_rel_err(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) a[i] * (double) a[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

// -----------------------------------------------------------------------------
// 2. Dense GGML_OP_FITQ CPU vs dequantize & CPU vs CUDA parity
// -----------------------------------------------------------------------------

static std::vector<float> run_dense_backend(ggml_backend_t backend, enum ggml_type wtype, int K, int N, int T,
                                            int rot_in_log2, int rot_out_log2,
                                            const std::vector<uint8_t> & w_bytes,
                                            const std::vector<uint8_t> & meta_bytes,
                                            const std::vector<float> & x_vals) {
    ggml_init_params p = { 32u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, wtype, K, N);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor * meta = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) meta_bytes.size());
    const int32_t sb   = rot_in_log2 > 0 ? (int32_t) sign_bytes_for(K) : 0;
    ggml_tensor * y    = ggml_fitq_mul_mat(ctx, w, x, meta, rot_in_log2, rot_out_log2, sb);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check_true(buf != nullptr, "alloc_ctx_tensors failed");
    ggml_backend_tensor_set(w,    w_bytes.data(),    0, w_bytes.size());
    ggml_backend_tensor_set(meta, meta_bytes.data(), 0, meta_bytes.size());
    ggml_backend_tensor_set(x,    x_vals.data(),     0, x_vals.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    check_true(ggml_backend_supports_op(backend, y), "backend does not support GGML_OP_FITQ");
    check_true(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph_compute failed");

    std::vector<float> out((size_t) N * (size_t) T);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static void test_dense_parity(ggml_backend_t cpu, ggml_backend_t gpu) {
    struct dense_case {
        int code;
        int K;
        int N;
        int T;
        int rot_in_log2;
        int rot_out_log2;
    };
    const dense_case cases[] = {
        // All 8 codes with rot_in=128, rot_out=128, T=1
        { 0, 256, 128,  1, 7, 7 },
        { 1, 256, 128,  1, 7, 7 },
        { 2, 256, 128,  1, 7, 7 },
        { 3, 256, 128,  1, 7, 7 },
        { 4, 256, 128,  1, 7, 7 },
        { 5, 256, 128,  1, 7, 7 },
        { 6, 256, 128,  1, 7, 7 },
        { 7, 256, 128,  1, 7, 7 },
        // Small batch (T=4), medium batch (T=16), cublasLt INT8 GEMM (T=72)
        { 2, 256, 256,  4, 8, 7 },
        { 4, 256, 256, 16, 8, 0 },
        { 2, 256, 256, 72, 7, 7 },
        { 7, 256, 256, 72, 7, 0 },
        // Unrotated A16 path (rot_in=1, rot_out=1)
        { 2, 128, 128,  2, 0, 0 },
        { 7, 128, 100,  3, 0, 0 },
        // Plain8 non-16-multiple N with rot_in=128, rot_out=1 (like lm_head)
        { 7, 256, 100,  2, 7, 0 },
        // Large K > 8192 with rot_in=128 (two-pass register activation path!)
        { 2, 12288, 128, 2, 7, 7 },
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const dense_case & c = cases[ci];
        const enum ggml_type wtype = (enum ggml_type) (GGML_TYPE_FTQ_T2 + c.code);
        std::vector<uint8_t> w_bytes, meta_bytes;
        make_dense_fitq(c.code, c.K, c.N, c.rot_in_log2, c.rot_out_log2, 0x9001u + (uint32_t) ci * 131u, w_bytes, meta_bytes);

        std::vector<float> x((size_t) c.K * (size_t) c.T);
        uint32_t rng = 0x55AA0001u + (uint32_t) ci * 73u;
        for (float & v : x) {
            v = ((float) (xorshift32(rng) % 2001u) - 1000.0f) * 0.002f;
        }

        const auto y_cpu = run_dense_backend(cpu, wtype, c.K, c.N, c.T, c.rot_in_log2, c.rot_out_log2, w_bytes, meta_bytes, x);

        // Verify ggml_fitq_dequantize_mat against CPU op for small matrices
        if (c.K <= 256 && c.N <= 256 && c.T <= 4) {
            std::vector<float> W((size_t) c.N * (size_t) c.K);
            check_true(ggml_fitq_dequantize_mat(wtype, w_bytes.data(), meta_bytes.data(), meta_bytes.size(), c.K, c.N, W.data()),
                       "ggml_fitq_dequantize_mat failed");
            std::vector<float> y_ref((size_t) c.N * (size_t) c.T, 0.0f);
            for (int t = 0; t < c.T; ++t) {
                for (int r = 0; r < c.N; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < c.K; ++k) {
                        acc += (double) W[(size_t) r * c.K + k] * (double) x[(size_t) t * c.K + k];
                    }
                    y_ref[(size_t) t * c.N + r] = (float) acc;
                }
            }
            const double rel = rms_rel_err(y_ref, y_cpu);
            if (rel > 1e-4) {
                std::fprintf(stderr, "FAIL: dense case %zu CPU vs dequantize rms_rel=%g\n", ci, rel);
                std::exit(1);
            }
        }

        if (gpu) {
            const auto y_gpu = run_dense_backend(gpu, wtype, c.K, c.N, c.T, c.rot_in_log2, c.rot_out_log2, w_bytes, meta_bytes, x);
            // GPU uses dynamic per-token INT8 activation quantization (A8), so expected RMS rel err is ~0.005..0.02
            const double rel = rms_rel_err(y_cpu, y_gpu);
            const double tol = (c.rot_in_log2 == 0) ? 0.01 : 0.03;
            if (rel > tol || !std::isfinite(rel)) {
                std::fprintf(stderr, "FAIL: dense case %zu (code=%d K=%d N=%d T=%d rin=%d rout=%d) CPU vs CUDA rms_rel=%g > %g\n",
                             ci, c.code, c.K, c.N, c.T, 1 << c.rot_in_log2, 1 << c.rot_out_log2, rel, tol);
                std::exit(1);
            }
        }
    }
    std::printf("PASS: 16/16 dense GGML_OP_FITQ cases (CPU + %s)\n", gpu ? "CUDA" : "CPU-only");
}

// -----------------------------------------------------------------------------
// 3. Mixed-bit MoE GGML_OP_FITQ_ID CPU vs CUDA parity
// -----------------------------------------------------------------------------

static std::vector<float> run_expert_backend(ggml_backend_t backend, int K, int N, int n_experts, size_t slot_bytes,
                                             int topk, int T, bool per_assignment,
                                             const std::vector<uint8_t> & bank_bytes,
                                             const std::vector<float> & x_vals,
                                             const std::vector<int32_t> & ids_vals) {
    ggml_init_params p = { 32u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * bank = ggml_new_tensor_2d(ctx, GGML_TYPE_FTQ_EXPS, (int64_t) slot_bytes, n_experts);
    ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, per_assignment ? topk : 1, T);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk, T);
    ggml_tensor * y    = ggml_fitq_mul_mat_id(ctx, bank, x, ids, K, N);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check_true(buf != nullptr, "expert alloc_ctx_tensors failed");
    ggml_backend_tensor_set(bank, bank_bytes.data(), 0, bank_bytes.size());
    ggml_backend_tensor_set(x,    x_vals.data(),     0, x_vals.size() * sizeof(float));
    ggml_backend_tensor_set(ids,  ids_vals.data(),   0, ids_vals.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    check_true(ggml_backend_supports_op(backend, y), "backend does not support GGML_OP_FITQ_ID");
    check_true(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "expert graph_compute failed");

    std::vector<float> out((size_t) N * (size_t) topk * (size_t) T);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static void test_expert_parity(ggml_backend_t cpu, ggml_backend_t gpu) {
    const int K = 256, N = 128, n_experts = 8;
    // Compute 64B-aligned slot_bytes big enough for plain8 (largest code = 7)
    const size_t max_meta = sizeof(struct ggml_fitq_mat) + sign_bytes_for(K) + (size_t) N * 2u + sign_bytes_for(N);
    const size_t max_stream_off = (max_meta + 15u) & ~size_t(15u);
    const size_t slot_bytes = ((max_stream_off + (size_t) K * (size_t) N) + 63u) & ~size_t(63u);

    std::vector<uint8_t> bank((size_t) n_experts * slot_bytes, 0);
    // Expert e uses code e (t2..t6 + plain8) with mixed rot_in/rot_out!
    const int rin[8]  = { 7, 7, 8, 7, 8, 7, 8, 7 };
    const int rout[8] = { 7, 0, 7, 0, 7, 0, 7, 0 };
    for (int e = 0; e < n_experts; ++e) {
        make_expert_slot(e, K, N, rin[e], rout[e], slot_bytes, 0x33330000u + (uint32_t) e * 97u,
                         bank.data() + (size_t) e * slot_bytes);
    }

    // Verify ggml_fitq_dequantize_slot on every expert
    for (int e = 0; e < n_experts; ++e) {
        std::vector<float> W((size_t) N * (size_t) K);
        check_true(ggml_fitq_dequantize_slot(bank.data() + (size_t) e * slot_bytes, slot_bytes, K, N, W.data()),
                   "ggml_fitq_dequantize_slot failed");
    }

    const int topks[] = { 2, 4 };
    const int Ts[]    = { 1, 5, 16 };
    for (int topk : topks) {
        for (int T : Ts) {
            for (bool per_assign : { false, true }) {
                uint32_t rng = 0x77770001u + (uint32_t) (topk * 100 + T * 7 + (int) per_assign);
                const size_t x_rows = (size_t) T * (size_t) (per_assign ? topk : 1);
                std::vector<float> x(x_rows * (size_t) K);
                for (float & v : x) v = ((float) (xorshift32(rng) % 2001u) - 1000.0f) * 0.002f;
                std::vector<int32_t> ids((size_t) T * (size_t) topk);
                for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (xorshift32(rng) % (uint32_t) n_experts);

                const auto y_cpu = run_expert_backend(cpu, K, N, n_experts, slot_bytes, topk, T, per_assign, bank, x, ids);
                if (gpu) {
                    const auto y_gpu = run_expert_backend(gpu, K, N, n_experts, slot_bytes, topk, T, per_assign, bank, x, ids);
                    const double rel = rms_rel_err(y_cpu, y_gpu);
                    if (rel > 0.03 || !std::isfinite(rel)) {
                        std::fprintf(stderr, "FAIL: expert topk=%d T=%d per_assign=%d CPU vs CUDA rms_rel=%g\n",
                                     topk, T, (int) per_assign, rel);
                        std::exit(1);
                    }
                }
            }
        }
    }
    std::printf("PASS: 12/12 mixed-bit MoE GGML_OP_FITQ_ID cases (CPU + %s)\n", gpu ? "CUDA" : "CPU-only");
}

// -----------------------------------------------------------------------------
// 4. Embedding GGML_OP_FITQ_GET_ROWS (int8row + packedrow) CPU vs CUDA parity
// -----------------------------------------------------------------------------

static std::vector<float> run_get_rows_backend(ggml_backend_t backend, enum ggml_type wtype, int K, int N, int code,
                                               int64_t w_ne0,
                                               const std::vector<uint8_t> & w_bytes,
                                               const std::vector<uint8_t> & meta_bytes,
                                               const std::vector<int32_t> & ids_vals) {
    ggml_init_params p = { 32u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, wtype, w_ne0, N);
    ggml_tensor * ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) ids_vals.size());
    ggml_tensor * meta = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) meta_bytes.size());
    ggml_tensor * y    = ggml_fitq_get_rows(ctx, w, ids, meta, K, code);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check_true(buf != nullptr, "get_rows alloc_ctx_tensors failed");
    ggml_backend_tensor_set(w,    w_bytes.data(),    0, w_bytes.size());
    ggml_backend_tensor_set(meta, meta_bytes.data(), 0, meta_bytes.size());
    ggml_backend_tensor_set(ids,  ids_vals.data(),   0, ids_vals.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    check_true(ggml_backend_supports_op(backend, y), "backend does not support GGML_OP_FITQ_GET_ROWS");
    check_true(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "get_rows graph_compute failed");

    std::vector<float> out((size_t) K * ids_vals.size());
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static void zero_tail_pad(int code, size_t tail_vals, uint8_t * tail_ptr) {
    // Zero unused low bits in last coarse word of tail ring
    static const int step_bits[7] = { 8, 10, 12, 14, 16, 20, 24 };
    static const int fine_bits[7] = { 0,  0,  0,  2,  2,  3,  4 };
    const size_t bits = (tail_vals / 4u) * (size_t) (step_bits[code] - 4 * fine_bits[code]);
    const size_t used = bits % 32u;
    if (used != 0) {
        const size_t widx = bits / 32u;
        uint32_t w = (uint32_t) tail_ptr[4u * widx]
                   | ((uint32_t) tail_ptr[4u * widx + 1u] << 8)
                   | ((uint32_t) tail_ptr[4u * widx + 2u] << 16)
                   | ((uint32_t) tail_ptr[4u * widx + 3u] << 24);
        w &= ~(UINT32_MAX >> used);
        store_le32(tail_ptr + 4u * widx, w);
    }
}

static void test_get_rows_parity(ggml_backend_t cpu, ggml_backend_t gpu) {
    const int N = 12;
    const std::vector<int32_t> ids = { 0, 5, 11, 3, 7, 2, 11, 0 };

    // 1) FTQ_INT8ROW
    {
        const int K = 384;
        uint32_t rng = 0x11112222u;
        struct ggml_fitq_mat hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.magic = GGML_FITQ_MAGIC;
        hdr.code = 7;
        hdr.rows = N;
        hdr.cols = K;
        hdr.row_scale_bytes = N * 2;
        hdr.stream_bytes = N * K;
        hdr.unit = 1.0f;
        hdr.centre = 128.0f;

        std::vector<uint8_t> meta(sizeof(hdr) + N * 2u, 0);
        std::memcpy(meta.data(), &hdr, sizeof(hdr));
        for (int r = 0; r < N; ++r) {
            store_le16(meta.data() + sizeof(hdr) + 2u * r, f32_to_f16(0.01f + 0.003f * (float) r));
        }
        std::vector<uint8_t> w((size_t) N * K);
        for (uint8_t & b : w) b = (uint8_t) (xorshift32(rng) & 255u);

        const auto y_cpu = run_get_rows_backend(cpu, GGML_TYPE_FTQ_INT8ROW, K, N, 7, K, w, meta, ids);
        if (gpu) {
            const auto y_gpu = run_get_rows_backend(gpu, GGML_TYPE_FTQ_INT8ROW, K, N, 7, K, w, meta, ids);
            check_true(max_rel_err(y_cpu, y_gpu) == 0.0, "int8row CPU vs CUDA must be bit-exact");
        }
    }

    // 2) FTQ_PACKEDROW for all 7 codes with tail rings (K = 416 = 256 + 160, K = 288 = 256 + 32)
    for (int code = 0; code < 7; ++code) {
        for (int K : { 416, 288 }) {
            uint32_t rng = 0x22223333u + (uint32_t) (code * 31 + K);
            const size_t stride = ggml_fitq_row_stream_bytes(code, (size_t) K);
            struct ggml_fitq_mat hdr;
            std::memset(&hdr, 0, sizeof(hdr));
            hdr.magic = GGML_FITQ_MAGIC;
            hdr.code = (uint8_t) code;
            hdr.rows = N;
            hdr.cols = K;
            hdr.row_scale_bytes = N * 2;
            hdr.stream_bytes = (uint32_t) ((size_t) N * stride);
            hdr.unit = default_unit(code);
            hdr.centre = ggml_fitq_code_centre(code);

            std::vector<uint8_t> meta(sizeof(hdr) + N * 2u, 0);
            std::memcpy(meta.data(), &hdr, sizeof(hdr));
            for (int r = 0; r < N; ++r) {
                store_le16(meta.data() + sizeof(hdr) + 2u * r, f32_to_f16(0.02f + 0.004f * (float) r));
            }
            std::vector<uint8_t> w((size_t) N * stride);
            for (size_t i = 0; i < w.size(); i += 4u) {
                store_le32(w.data() + i, xorshift32(rng));
            }
            const size_t tail = (size_t) K % 256u;
            const size_t tail_bytes = ggml_fitq_ring_bytes(code, tail);
            for (int r = 0; r < N; ++r) {
                zero_tail_pad(code, tail, w.data() + (size_t) r * stride + (stride - tail_bytes));
            }

            const auto y_cpu = run_get_rows_backend(cpu, GGML_TYPE_FTQ_PACKEDROW, K, N, code, (int64_t) stride, w, meta, ids);
            if (gpu) {
                const auto y_gpu = run_get_rows_backend(gpu, GGML_TYPE_FTQ_PACKEDROW, K, N, code, (int64_t) stride, w, meta, ids);
                if (max_rel_err(y_cpu, y_gpu) > 1e-6) {
                    std::fprintf(stderr, "FAIL: packedrow code=%d K=%d CPU vs CUDA max_rel=%g\n",
                                 code, K, max_rel_err(y_cpu, y_gpu));
                    std::exit(1);
                }
            }
        }
    }
    std::printf("PASS: 15/15 GGML_OP_FITQ_GET_ROWS cases (int8row + packedrow, CPU + %s)\n", gpu ? "CUDA" : "CPU-only");
}

int main() {
    test_spec_vectors();

    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check_true(cpu != nullptr, "failed to init CPU backend");
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    std::printf("Backends: CPU=%s GPU=%s\n", ggml_backend_name(cpu), gpu ? ggml_backend_name(gpu) : "(none)");

    test_dense_parity(cpu, gpu);
    test_expert_parity(cpu, gpu);
    test_get_rows_parity(cpu, gpu);

    if (gpu) ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    std::printf("ALL FITQ TESTS PASSED\n");
    return 0;
}

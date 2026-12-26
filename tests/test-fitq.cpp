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
// 1b. All 19 FITQ 2.0 FORMAT.md ring test vectors (fq0p5..fq6 + 4 short rings)
// -----------------------------------------------------------------------------

struct ring_vec_v2 {
    int      code;
    size_t   ring;
    uint32_t unit_bits;
    uint32_t srow_f32_bits;
    uint32_t sum;
    uint32_t check;
    bool     has_w;
    uint32_t w8[8];
    const uint32_t * custom_words;
    size_t   custom_nwords;
};

static void test_spec_vectors_v2() {
    static const uint32_t fq0p5_64[] = { 0x5C452AE5u };
    static const uint32_t fq0p75_192[] = { 0x412DEF12u, 0x6535FFD5u, 0x832964F2u, 0x59591609u, 0x08990000u };
    static const uint32_t fq1_160[] = { 0x402987B5u, 0x6B3CE49Au, 0x025436EDu, 0x15B34189u, 0xCDC9B648u };
    static const uint32_t fq5p5_128[] = {
        0x71D7F0ABu, 0x77983E0Au, 0x7B7182E6u, 0x2E818970u, 0xEA5F5247u, 0x02E1FBCCu, 0x8E94C500u, 0xD0AD0D5Au,
        0x51C8CEF9u, 0x4AEE94B2u, 0x976B894Eu, 0x2E05778Fu, 0x9E6E2955u, 0x33D03A17u, 0xA6CACB9Eu, 0x0897FC02u,
        0x15EF36A9u, 0x947789B4u, 0xCD665994u, 0xCCCF8D7Eu, 0x916A2A0Eu, 0x515B837Bu
    };

    const ring_vec_v2 vecs[] = {
        {  8, 256, 0x3F40BFF2u, 0x3EAAAAABu,   360u, 0x0000B4ADu, true, { 0xBE007FF7u, 0x3EC0BFF3u, 0x3E007FF7u, 0x3EC0BFF3u, 0xBE007FF7u, 0xBE007FF7u, 0xBE007FF7u, 0x3EC0BFF3u }, nullptr, 0 }, // fq0p5
        {  9, 256, 0x3FA43882u, 0x3EAAAAABu,   268u, 0x0000862Du, true, { 0x3EDAF603u, 0x3EDAF603u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u }, nullptr, 0 }, // fq0p75
        { 10, 256, 0x3E56958Au, 0x3EAAAAABu,  1871u, 0x0003C452u, true, { 0xBE32D1F3u, 0x3E32D1F3u, 0xBF061D76u, 0xBE32D1F3u, 0xBE7A5922u, 0x3DD6958Bu, 0x3DD6958Bu, 0xBF061D76u }, nullptr, 0 }, // fq1
        { 11, 256, 0x3E18AD25u, 0x3EAAAAABu,  3997u, 0x0007DD02u, true, { 0x3E98AD26u, 0x3E18AD26u, 0x00000000u, 0x3E7E75E8u, 0x3F25663Eu, 0xBEFE75E8u, 0xBF18AD26u, 0xBE98AD26u }, nullptr, 0 }, // fq1p25
        { 12, 256, 0x3E19EED5u, 0x3EAAAAABu,  3803u, 0x00077919u, true, { 0x3EB396A3u, 0xBE19EED6u, 0xBE19EED6u, 0xBD4D3E72u, 0xBEE6E640u, 0xBE99EED6u, 0x3D4D3E72u, 0x3E99EED6u }, nullptr, 0 }, // fq1p5
        { 13, 256, 0x3E24ED9Bu, 0x3EAAAAABu,  3891u, 0x00079329u, true, { 0x3E8970ACu, 0x3F0970ACu, 0xBDDBE77Au, 0x3EDBE77Au, 0xBE8970ACu, 0x3F24ED9Bu, 0xBEF76468u, 0xBEC06A8Bu }, nullptr, 0 }, // fq1p75
        { 14, 256, 0x3E004030u, 0x3EAAAAABu,  5812u, 0x000B6203u, true, { 0x3D804030u, 0x3CAB0040u, 0xBDD5C050u, 0x3ECB104Cu, 0xBE8AF034u, 0x3E406048u, 0x3EE07054u, 0x3EB5B044u }, nullptr, 0 }, // fq2
        { 15, 256, 0x3E05617Au, 0x3EAAAAABu,  5853u, 0x000B6044u, true, { 0x3F0AF035u, 0xBD85617Au, 0xBF376608u, 0x3EBCF4C3u, 0xBE907EEFu, 0x3E1B9C64u, 0x3F0AF035u, 0xBEA6B9D9u }, nullptr, 0 }, // fq2p5
        { 16, 256, 0x3E18A01Cu, 0x3EAAAAABu,  4949u, 0x0009DB57u, true, { 0xBEFE602Fu, 0xBE4B8026u, 0xBE98A01Cu, 0x3E98A01Cu, 0xBE18A01Cu, 0x3E98A01Cu, 0x3EE4F02Bu, 0x00000000u }, nullptr, 0 }, // fq3
        { 17, 256, 0x3E14F4B8u, 0x3EAAAAABu,  5395u, 0x000A6906u, true, { 0xBF3A31E6u, 0xBEADC82Cu, 0x3E14F4B8u, 0x00000000u, 0xBEC69BA0u, 0xBEC69BA0u, 0x3F5F6F14u, 0x3EF84288u }, nullptr, 0 }, // fq3p5
        { 18, 256, 0x3DF62ACFu, 0x3EAAAAABu,  7444u, 0x000E8E63u, true, { 0x3E0F98F9u, 0x3DCD23ACu, 0xBEAE5E53u, 0x3E99DAC2u, 0xBF00364Cu, 0x3DCD23ACu, 0x3F293D6Eu, 0x3F14B9DEu }, nullptr, 0 }, // fq4
        { 19, 256, 0x3DFCE181u, 0x3EAAAAABu,  7437u, 0x000E4E68u, true, { 0x3F42EDD4u, 0x3CA89656u, 0xBF6D136Au, 0x3E88FA26u, 0xBCA89656u, 0x3EC83287u, 0x3EDD4552u, 0xBD7CE182u }, nullptr, 0 }, // fq4p5
        { 20, 256, 0x3D073D59u, 0x3EAAAAABu, 29464u, 0x00395CEAu, true, { 0xBD4ADC06u, 0x3E5BC3B0u, 0xBD928276u, 0x3F08A5FDu, 0xBECDAD4Eu, 0xBD928276u, 0x3E8A0EA0u, 0x3E39F45Bu }, nullptr, 0 }, // fq5
        { 21, 256, 0x3D1DDC2Bu, 0x3EAAAAABu, 25405u, 0x0030E86Du, true, { 0xBF2CA8CFu, 0xBEDC58A7u, 0x3DAB03DAu, 0x3EA7B9EEu, 0x3EAE4DC6u, 0xBC9DDC2Bu, 0x3F1F8121u, 0x3ECF30F8u }, nullptr, 0 }, // fq5p5
        { 22, 256, 0x3D116618u, 0x3EAAAAABu, 31042u, 0x003C9528u, true, { 0xBDF254D3u, 0x00000000u, 0xBDDA1924u, 0x3F1D83F0u, 0xBEB5BF9Eu, 0x3E1D83F0u, 0x3ED40A38u, 0x3EFE72ABu }, nullptr, 0 }, // fq6
        // 4 short rings
        {  8,  64, 0u, 0u,   107u, 0x00000E2Du, false, {}, fq0p5_64,    1 }, // fq0p5/64
        {  9, 192, 0u, 0u,   200u, 0x00004C74u, false, {}, fq0p75_192,  5 }, // fq0p75/192
        { 10, 160, 0u, 0u,  1290u, 0x0001942Bu, false, {}, fq1_160,     5 }, // fq1/160
        { 21, 128, 0u, 0u, 13108u, 0x000CB39Fu, false, {}, fq5p5_128,  22 }, // fq5p5/128
    };

    for (size_t vi = 0; vi < sizeof(vecs) / sizeof(vecs[0]); ++vi) {
        const ring_vec_v2 & v = vecs[vi];
        const size_t nbytes = ggml_fitq_ring_bytes(v.code, v.ring);
        check_true(nbytes > 0, "ggml_fitq_ring_bytes returned 0 for FITQ 2.0 vector");
        const size_t nwords = nbytes / 4u;
        std::vector<uint8_t> stream(nbytes);
        if (v.custom_words) {
            check_true(v.custom_nwords == nwords, "v2 custom vector word count mismatch");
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
                   "ggml_fitq_decode_ring failed on FITQ 2.0 vector");

        uint32_t sum = 0;
        uint32_t chk = 0;
        for (size_t p = 0; p < v.ring; ++p) {
            sum += q[p];
            chk += (uint32_t) (p + 1u) * (uint32_t) q[p];
        }
        if (sum != v.sum || chk != v.check) {
            std::fprintf(stderr, "FAIL: v2 vector %zu (code=%d ring=%zu): got sum=%u check=%08X, want sum=%u check=%08X\n",
                         vi, v.code, v.ring, sum, chk, v.sum, v.check);
            std::exit(1);
        }

        if (v.has_w) {
            const float unit   = bits_f32(v.unit_bits);
            const float centre = ggml_fitq_code_centre(v.code);
            const float srow   = bits_f32(v.srow_f32_bits);
            for (int i = 0; i < 8; ++i) {
                const float w = ((float) q[i] - centre) * unit * srow;
                if (f32_bits(w) != v.w8[i]) {
                    std::fprintf(stderr, "FAIL: v2 vector %zu w[%d] got %08X want %08X\n",
                                 vi, i, f32_bits(w), v.w8[i]);
                    std::exit(1);
                }
            }
        }
    }

    // V=16 non-64-multiple rejection (fq0p5/32 must fail) and non-zero coarse pad rejection (fq0p75/192)
    {
        check_true(ggml_fitq_ring_bytes(8, 32) == 0, "fq0p5 ring 32 must be rejected (V=16 requires multiple of 64)");
        std::vector<uint8_t> bad(20, 0);
        for (size_t i = 0; i < 5; ++i) store_le32(bad.data() + 4u * i, fq0p75_192[i]);
        bad[16] |= 1u; // low pad bit in word 4 of fq0p75/192
        std::vector<uint8_t> q(192, 0);
        check_true(!ggml_fitq_decode_ring(9, bad.data(), bad.size(), q.data(), q.size()),
                   "non-zero coarse pad in fq0p75/192 must be rejected");
    }

    std::printf("PASS: 19/19 FITQ 2.0 FORMAT.md test vectors + pad/V=16 checks\n");
}

// -----------------------------------------------------------------------------
// Helpers to synthesize valid FITQ matrices, expert slots, and row tables
// -----------------------------------------------------------------------------

static float default_unit(int code) {
    static const uint32_t bits[23] = {
        // v1 t2..t6 + plain8 (0..7)
        0x3C99E99Bu, 0x3CA84241u, 0x3CAB35F1u, 0x3E14F4B8u,
        0x3DF62ACFu, 0x3D073D59u, 0x3D16A4F8u, 0x3F800000u,
        // v2 fq0p5..fq6 (8..22)
        0x3F40BFF2u, 0x3FA43882u, 0x3E56958Au, 0x3E18AD25u,
        0x3E19EED5u, 0x3E24ED9Bu, 0x3E004030u, 0x3E05617Au,
        0x3E18A01Cu, 0x3E14F4B8u, 0x3DF62ACFu, 0x3DFCE181u,
        0x3D073D59u, 0x3D1DDC2Bu, 0x3D116618u,
    };
    return bits_f32(bits[code]);
}

static enum ggml_type code_to_ggml_type(int code) {
    if (code <= 7) {
        return (enum ggml_type) ((int) GGML_TYPE_FTQ_T2 + code);
    }
    return (enum ggml_type) ((int) GGML_TYPE_FTQ_FQ0P5 + (code - 8));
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
                            std::vector<uint8_t> & w_bytes, std::vector<uint8_t> & meta_bytes,
                            bool srow_f32 = false, uint32_t a8_block_size = 0) {
    uint32_t rng = seed;
    const bool plain8 = (code == 7);
    const size_t sb = rot_in_log2  > 0 ? sign_bytes_for(K) : 0u;
    const size_t ob = rot_out_log2 > 0 ? sign_bytes_for(N) : 0u;
    const size_t rb = (size_t) N * (srow_f32 ? 4u : 2u);
    const size_t stream_b = plain8
        ? (size_t) N * (size_t) K
        : (size_t) (N / 16) * (size_t) (K / 16) * (size_t) ggml_fitq_tile_bytes(code);

    struct ggml_fitq_mat hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic           = GGML_FITQ_MAGIC;
    hdr.code            = (uint8_t) code;
    hdr.rot_in_log2     = (uint8_t) rot_in_log2;
    hdr.rot_out_log2    = (uint8_t) rot_out_log2;
    hdr.flags           = (uint8_t) (2 * (rot_in_log2 > 0) + (rot_out_log2 > 0)
                                     + (srow_f32 ? GGML_FITQ_FLAG_SROW_F32 : 0)
                                     + (a8_block_size > 0 ? GGML_FITQ_FLAG_A8_BLK : 0));
    hdr.rows            = (uint32_t) N;
    hdr.cols            = (uint32_t) K;
    hdr.sign_bytes      = (uint32_t) sb;
    hdr.row_scale_bytes = (uint32_t) rb;
    hdr.out_sign_bytes  = (uint32_t) ob;
    hdr.stream_bytes    = (uint32_t) stream_b;
    hdr.slot_bytes      = 0;
    hdr.unit            = default_unit(code);
    hdr.centre          = ggml_fitq_code_centre(code);
    hdr.reserved[0]     = a8_block_size;

    meta_bytes.assign(sizeof(hdr) + sb + rb + ob, 0);
    std::memcpy(meta_bytes.data(), &hdr, sizeof(hdr));
    if (sb) fill_sign_bits(meta_bytes.data() + sizeof(hdr), K, rng);
    for (int r = 0; r < N; ++r) {
        const float sc = 0.05f + 0.005f * (float) (xorshift32(rng) % 40u);
        if (srow_f32) {
            store_le32(meta_bytes.data() + sizeof(hdr) + sb + 4u * (size_t) r, f32_bits(sc));
        } else {
            store_le16(meta_bytes.data() + sizeof(hdr) + sb + 2u * (size_t) r, f32_to_f16(sc));
        }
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
                             uint32_t seed, uint8_t * dst_slot, bool srow_f32 = false, uint32_t a8_block_size = 0) {
    std::vector<uint8_t> w_bytes, meta_bytes;
    make_dense_fitq(code, K, N, rot_in_log2, rot_out_log2, seed, w_bytes, meta_bytes, srow_f32, a8_block_size);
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

static void test_dense_parity_v2(ggml_backend_t cpu, ggml_backend_t gpu) {
    struct dense_case {
        int code;
        int K;
        int N;
        int T;
        int rot_in_log2;
        int rot_out_log2;
    };
    const dense_case cases[] = {
        // All 15 FITQ 2.0 codes (fq0p5..fq6) + plain8 with FP32 s_row, rot_in=128, rot_out=128, T=1
        {  8, 256, 128,  1, 7, 7 }, // fq0p5  (V=16)
        {  9, 256, 128,  1, 7, 7 }, // fq0p75 (V=16)
        { 10, 256, 128,  1, 7, 7 }, // fq1    (V=8)
        { 11, 256, 128,  1, 7, 7 }, // fq1p25 (V=8)
        { 12, 256, 128,  1, 7, 7 }, // fq1p5  (V=8)
        { 13, 256, 128,  1, 7, 7 }, // fq1p75 (V=4)
        { 14, 256, 128,  1, 7, 7 }, // fq2    (V=4)
        { 15, 256, 128,  1, 7, 7 }, // fq2p5  (V=4)
        { 16, 256, 128,  1, 7, 7 }, // fq3    (V=4, f_bits=1)
        { 17, 256, 128,  1, 7, 7 }, // fq3p5  (V=4, L=24)
        { 18, 256, 128,  1, 7, 7 }, // fq4    (V=4)
        { 19, 256, 128,  1, 7, 7 }, // fq4p5  (V=4)
        { 20, 256, 128,  1, 7, 7 }, // fq5    (V=4, q>127)
        { 21, 256, 128,  1, 7, 7 }, // fq5p5  (V=4, L=24, q>127)
        { 22, 256, 128,  1, 7, 7 }, // fq6    (V=4, Q4, q>127)
        {  7, 256, 128,  1, 7, 7 }, // plain8 with FP32 s_row
        // Multi-token batches including cublasLt INT8 GEMM (T=72) across V=16, V=8, V=4
        {  8, 256, 256, 72, 7, 7 }, // fq0p5  cublasLt
        { 10, 256, 256, 72, 7, 0 }, // fq1    cublasLt
        { 16, 256, 256, 72, 7, 7 }, // fq3    cublasLt
        { 22, 256, 256, 72, 7, 7 }, // fq6    cublasLt
        // Unrotated A16 path (rot_in=1, rot_out=1)
        {  8, 128, 128,  2, 0, 0 },
        { 10, 128, 128,  2, 0, 0 },
        { 22, 128, 128,  2, 0, 0 },
        {  7, 128, 100,  3, 0, 0 },
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const dense_case & c = cases[ci];
        const enum ggml_type wtype = code_to_ggml_type(c.code);
        std::vector<uint8_t> w_bytes, meta_bytes;
        make_dense_fitq(c.code, c.K, c.N, c.rot_in_log2, c.rot_out_log2, 0xA001u + (uint32_t) ci * 137u,
                        w_bytes, meta_bytes, /*srow_f32=*/true);

        std::vector<float> x((size_t) c.K * (size_t) c.T);
        uint32_t rng = 0x66BB0001u + (uint32_t) ci * 79u;
        for (float & v : x) {
            v = ((float) (xorshift32(rng) % 2001u) - 1000.0f) * 0.002f;
        }

        const auto y_cpu = run_dense_backend(cpu, wtype, c.K, c.N, c.T, c.rot_in_log2, c.rot_out_log2, w_bytes, meta_bytes, x);

        if (c.K <= 256 && c.N <= 256 && c.T <= 4) {
            std::vector<float> W((size_t) c.N * (size_t) c.K);
            check_true(ggml_fitq_dequantize_mat(wtype, w_bytes.data(), meta_bytes.data(), meta_bytes.size(), c.K, c.N, W.data()),
                       "v2 ggml_fitq_dequantize_mat failed");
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
                std::fprintf(stderr, "FAIL: v2 dense case %zu (code=%d) CPU vs dequantize rms_rel=%g\n", ci, c.code, rel);
                std::exit(1);
            }
        }

        if (gpu) {
            const auto y_gpu = run_dense_backend(gpu, wtype, c.K, c.N, c.T, c.rot_in_log2, c.rot_out_log2, w_bytes, meta_bytes, x);
            const double rel = rms_rel_err(y_cpu, y_gpu);
            const double tol = (c.rot_in_log2 == 0) ? 0.01 : 0.03;
            if (rel > tol || !std::isfinite(rel)) {
                std::fprintf(stderr, "FAIL: v2 dense case %zu (code=%d K=%d N=%d T=%d) CPU vs CUDA rms_rel=%g > %g\n",
                             ci, c.code, c.K, c.N, c.T, rel, tol);
                std::exit(1);
            }
        }
    }
    std::printf("PASS: %zu/%zu FITQ 2.0 dense GGML_OP_FITQ cases (FP32 s_row, CPU + %s)\n",
                sizeof(cases) / sizeof(cases[0]), sizeof(cases) / sizeof(cases[0]), gpu ? "CUDA" : "CPU-only");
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

static void test_expert_parity_v2(ggml_backend_t cpu, ggml_backend_t gpu) {
    const int K = 256, N = 128, n_experts = 16;
    const size_t max_meta = sizeof(struct ggml_fitq_mat) + sign_bytes_for(K) + (size_t) N * 4u + sign_bytes_for(N);
    const size_t max_stream_off = (max_meta + 15u) & ~size_t(15u);
    const size_t slot_bytes = ((max_stream_off + (size_t) K * (size_t) N) + 63u) & ~size_t(63u);

    std::vector<uint8_t> bank((size_t) n_experts * slot_bytes, 0);
    // All 15 v2 codes (8..22) + plain8 (7) with FP32 s_row
    const int codes[16] = { 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 7 };
    for (int e = 0; e < n_experts; ++e) {
        make_expert_slot(codes[e], K, N, 7, (e & 1) ? 7 : 0, slot_bytes,
                         0x44440000u + (uint32_t) e * 101u,
                         bank.data() + (size_t) e * slot_bytes, /*srow_f32=*/true);
        std::vector<float> W((size_t) N * (size_t) K);
        check_true(ggml_fitq_dequantize_slot(bank.data() + (size_t) e * slot_bytes, slot_bytes, K, N, W.data()),
                   "v2 ggml_fitq_dequantize_slot failed");
    }

    for (int T : { 1, 8 }) {
        for (bool per_assign : { false, true }) {
            const int topk = 4;
            uint32_t rng = 0x88880001u + (uint32_t) (T * 17 + (int) per_assign);
            const size_t x_rows = (size_t) T * (size_t) (per_assign ? topk : 1);
            std::vector<float> x(x_rows * (size_t) K);
            for (float & v : x) v = ((float) (xorshift32(rng) % 2001u) - 1000.0f) * 0.002f;
            std::vector<int32_t> ids((size_t) T * (size_t) topk);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i % (size_t) n_experts);

            const auto y_cpu = run_expert_backend(cpu, K, N, n_experts, slot_bytes, topk, T, per_assign, bank, x, ids);
            if (gpu) {
                const auto y_gpu = run_expert_backend(gpu, K, N, n_experts, slot_bytes, topk, T, per_assign, bank, x, ids);
                const double rel = rms_rel_err(y_cpu, y_gpu);
                if (rel > 0.03 || !std::isfinite(rel)) {
                    std::fprintf(stderr, "FAIL: v2 expert T=%d per_assign=%d CPU vs CUDA rms_rel=%g\n",
                                 T, (int) per_assign, rel);
                    std::exit(1);
                }
            }
        }
    }
    std::printf("PASS: 4/4 FITQ 2.0 mixed-bit MoE GGML_OP_FITQ_ID cases (16 codes, FP32 s_row, CPU + %s)\n",
                gpu ? "CUDA" : "CPU-only");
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

static void zero_tail_pad_v2(int code, size_t tail_vals, uint8_t * tail_ptr) {
    static const int v_arr[15]      = { 16, 16,  8,  8,  8,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4 };
    static const int ksc_arr[15]    = {  8, 12,  8, 10, 12,  7,  8, 10,  8,  6,  8, 10,  8,  6,  8 };
    static const int fbits_arr[15]  = {  0,  0,  0,  0,  0,  0,  0,  0,  1,  2,  2,  2,  3,  4,  4 };
    const int idx = code - 8;
    const size_t ns = tail_vals / (size_t) v_arr[idx];
    const size_t cbits = ns * (size_t) ksc_arr[idx];
    const size_t wc = (cbits + 31u) / 32u;
    const size_t cpad = 32u * wc - cbits;
    if (cpad > 0) {
        const size_t widx = wc - 1u;
        uint32_t w = (uint32_t) tail_ptr[4u * widx]
                   | ((uint32_t) tail_ptr[4u * widx + 1u] << 8)
                   | ((uint32_t) tail_ptr[4u * widx + 2u] << 16)
                   | ((uint32_t) tail_ptr[4u * widx + 3u] << 24);
        w &= ~((1u << cpad) - 1u);
        store_le32(tail_ptr + 4u * widx, w);
    }
    const int fb = fbits_arr[idx];
    if (fb == 1 && (ns % 8u) == 4u) {
        const size_t wf = (ns + 7u) / 8u;
        const size_t widx = wc + wf - 1u;
        uint32_t w = (uint32_t) tail_ptr[4u * widx]
                   | ((uint32_t) tail_ptr[4u * widx + 1u] << 8)
                   | ((uint32_t) tail_ptr[4u * widx + 2u] << 16)
                   | ((uint32_t) tail_ptr[4u * widx + 3u] << 24);
        w &= 0x0F0F0F0Fu;
        store_le32(tail_ptr + 4u * widx, w);
    } else if (fb == 3 && (ns % 8u) == 4u) {
        const size_t wf = (3u * ns + 7u) / 8u;
        for (size_t k = 2u; k >= 1u; --k) {
            const size_t widx = wc + wf - k;
            uint32_t w = (uint32_t) tail_ptr[4u * widx]
                       | ((uint32_t) tail_ptr[4u * widx + 1u] << 8)
                       | ((uint32_t) tail_ptr[4u * widx + 2u] << 16)
                       | ((uint32_t) tail_ptr[4u * widx + 3u] << 24);
            w &= 0x3F3F3F3Fu;
            store_le32(tail_ptr + 4u * widx, w);
        }
    }
}

static void test_get_rows_parity_v2(ggml_backend_t cpu, ggml_backend_t gpu) {
    const int N = 8;
    const std::vector<int32_t> ids = { 0, 3, 7, 2, 5, 1, 7, 0 };
    int count = 0;
    for (int code = 8; code <= 22; ++code) {
        const int K = (code <= 9) ? 384 : 416; // 256+128 for V=16, 256+160 for V=8/V=4
        uint32_t rng = 0x33334444u + (uint32_t) (code * 41 + K);
        const size_t stride = ggml_fitq_row_stream_bytes(code, (size_t) K);
        check_true(stride > 0, "v2 row_stream_bytes returned 0");
        struct ggml_fitq_mat hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.magic = GGML_FITQ_MAGIC;
        hdr.code = (uint8_t) code;
        hdr.rows = N;
        hdr.cols = K;
        hdr.row_scale_bytes = N * 2; // packedrow lookup tables use FP16 scales in FITQ 2.0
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
            zero_tail_pad_v2(code, tail, w.data() + (size_t) r * stride + (stride - tail_bytes));
        }

        const auto y_cpu = run_get_rows_backend(cpu, GGML_TYPE_FTQ_PACKEDROW, K, N, code, (int64_t) stride, w, meta, ids);
        if (gpu) {
            const auto y_gpu = run_get_rows_backend(gpu, GGML_TYPE_FTQ_PACKEDROW, K, N, code, (int64_t) stride, w, meta, ids);
            if (max_rel_err(y_cpu, y_gpu) > 1e-6) {
                std::fprintf(stderr, "FAIL: v2 packedrow code=%d K=%d CPU vs CUDA max_rel=%g\n",
                             code, K, max_rel_err(y_cpu, y_gpu));
                std::exit(1);
            }
        }
        ++count;
    }
    std::printf("PASS: %d/%d FITQ 2.0 GGML_OP_FITQ_GET_ROWS cases (packedrow, CPU + %s)\n",
                count, count, gpu ? "CUDA" : "CPU-only");
}

// -----------------------------------------------------------------------------
// 5. FITQ 2.0 Normative Block-128 Dynamic A8 (GGML_FITQ_FLAG_A8_BLK)
// -----------------------------------------------------------------------------

static void ref_fwht_f32(float * v, size_t n, size_t block) {
    if (block <= 1u) return;
    const float gain = (float) (1.0 / std::sqrt((double) block));
    for (size_t i = 0; i < n; ++i) v[i] *= gain;
    for (size_t base = 0; base < n; base += block) {
        for (size_t step = 1; step < block; step <<= 1) {
            for (size_t i = base; i < base + block; i += 2u * step) {
                for (size_t j = 0; j < step; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + j + step];
                    v[i + j]        = a + b;
                    v[i + j + step] = a - b;
                }
            }
        }
    }
}

static std::vector<float> ref_dense_a8_blk(const struct ggml_fitq_mat & hdr,
                                           const uint8_t * w_data,
                                           const uint8_t * in_signs,
                                           const uint8_t * scales,
                                           const uint8_t * out_signs,
                                           const float * x_vals,
                                           int T) {
    const int K = (int) hdr.cols;
    const int N = (int) hdr.rows;
    const size_t rot_in  = (size_t) 1u << hdr.rot_in_log2;
    const size_t rot_out = (size_t) 1u << hdr.rot_out_log2;
    const uint32_t cfg = hdr.reserved[0] ? hdr.reserved[0] : 128u;
    const uint32_t pow2_k = (uint32_t) K & (uint32_t) (-K);
    const int b_a8 = (int) std::min(cfg, pow2_k);
    const int n_blk = K / b_a8;

    // Decode raw u8 weight matrix [N, K] in rotated basis
    std::vector<uint8_t> q_mat((size_t) N * (size_t) K, 0);
    if (hdr.code == GGML_FITQ_CODE_PLAIN8) {
        std::memcpy(q_mat.data(), w_data, q_mat.size());
    } else {
        const size_t tb = ggml_fitq_tile_bytes(hdr.code);
        const int nt = N / 16, kt = K / 16;
        uint8_t tile[256];
        for (int kti = 0; kti < kt; ++kti) {
            for (int rti = 0; rti < nt; ++rti) {
                const uint8_t * tptr = w_data + ((size_t) kti * (size_t) nt + (size_t) rti) * tb;
                check_true(ggml_fitq_decode_ring(hdr.code, tptr, tb, tile, 256u), "ref_dense_a8_blk decode failed");
                for (int r = 0; r < 16; ++r) {
                    std::memcpy(q_mat.data() + ((size_t) (rti * 16 + r) * (size_t) K + (size_t) (kti * 16)),
                                tile + 16 * r, 16);
                }
            }
        }
    }

    std::vector<float> s_row((size_t) N);
    for (int r = 0; r < N; ++r) {
        if (hdr.flags & GGML_FITQ_FLAG_SROW_F32) {
            std::memcpy(&s_row[r], scales + 4u * (size_t) r, sizeof(float));
        } else {
            uint16_t h16 = (uint16_t) scales[2u * (size_t) r] | ((uint16_t) scales[2u * (size_t) r + 1u] << 8);
            s_row[r] = ggml_fp16_to_fp32((ggml_fp16_t) h16);
        }
    }

    std::vector<float> y_out((size_t) T * (size_t) N, 0.0f);
    std::vector<float> x_rot((size_t) K);
    std::vector<int8_t> x_q((size_t) K);
    std::vector<float> blk_scale((size_t) n_blk);
    std::vector<int> blk_sum((size_t) n_blk);

    for (int t = 0; t < T; ++t) {
        const float * xt = x_vals + (size_t) t * (size_t) K;
        for (int c = 0; c < K; ++c) {
            float v = xt[c];
            if (rot_in > 1u && ((in_signs[c >> 3] >> (c & 7)) & 1u)) v = -v;
            x_rot[c] = v;
        }
        ref_fwht_f32(x_rot.data(), (size_t) K, rot_in);

        for (int b = 0; b < n_blk; ++b) {
            float amax = 1e-8f;
            for (int i = 0; i < b_a8; ++i) {
                amax = std::max(amax, std::fabs(x_rot[(size_t) b * (size_t) b_a8 + (size_t) i]));
            }
            const float inv = 127.0f / amax;
            blk_scale[b] = amax / 127.0f;
            int sa = 0;
            for (int i = 0; i < b_a8; ++i) {
                const float scaled = x_rot[(size_t) b * (size_t) b_a8 + (size_t) i] * inv;
                const int qi = (int) std::nearbyintf(std::fmin(127.0f, std::fmax(-127.0f, scaled)));
                x_q[(size_t) b * (size_t) b_a8 + (size_t) i] = (int8_t) qi;
                sa += qi;
            }
            blk_sum[b] = sa;
        }

        float * yt = y_out.data() + (size_t) t * (size_t) N;
        for (int r = 0; r < N; ++r) {
            const uint8_t * qr = q_mat.data() + (size_t) r * (size_t) K;
            float sum = 0.0f;
            for (int b = 0; b < n_blk; ++b) {
                int dot_u8 = 0;
                for (int i = 0; i < b_a8; ++i) {
                    dot_u8 += (int) qr[(size_t) b * (size_t) b_a8 + (size_t) i]
                            * (int) x_q[(size_t) b * (size_t) b_a8 + (size_t) i];
                }
                const float centered = (float) dot_u8 - hdr.centre * (float) blk_sum[b];
                sum += blk_scale[b] * centered;
            }
            yt[r] = (hdr.code == GGML_FITQ_CODE_PLAIN8) ? (sum * s_row[r]) : ((sum * hdr.unit) * s_row[r]);
        }

        if (rot_out > 1u) {
            ref_fwht_f32(yt, (size_t) N, rot_out);
            for (int r = 0; r < N; ++r) {
                if ((out_signs[r >> 3] >> (r & 7)) & 1u) yt[r] = -yt[r];
            }
        }
    }
    return y_out;
}

static void fill_anisotropic_x(std::vector<float> & x, int K, int T, uint32_t seed) {
    uint32_t rng = seed;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < K; ++c) {
            // Block 0 (cols 0..127) has huge outlier amplitude ~200.0; blocks 1.. have small amplitude ~0.25.
            // Whole-token A8 crushes blocks 1.. to 0 (RMS err ~5-50%); block-128 A8 preserves them accurately!
            const float base = ((float) (xorshift32(rng) % 2001u) - 1000.0f) * 0.001f;
            const float amp = (c < 128 && K >= 256) ? 200.0f : 0.25f;
            x[(size_t) t * (size_t) K + (size_t) c] = base * amp;
        }
    }
}

static void test_a8_blk128_v2(ggml_backend_t gpu) {
    if (!gpu) {
        std::printf("SKIP: FITQ 2.0 block-128 A8 CUDA tests (no GPU backend)\n");
        return;
    }

    struct blk_case {
        int code;
        int K;
        int N;
        int T;
        int rot_in_log2;
        int rot_out_log2;
    };
    const blk_case cases[] = {
        // Dense decode (T=1, 4) across V=16, V=8, V=4, fine=0..4, q>127, plain8 fused & unfused
        {  8,  512, 128,  1, 7, 7 }, // fq0p5
        {  9,  512, 128,  4, 7, 7 }, // fq0p75
        { 10,  512, 128,  1, 7, 7 }, // fq1
        { 12,  512, 128,  4, 7, 0 }, // fq1p5
        { 14,  512, 128,  1, 7, 7 }, // fq2
        { 16,  512, 128,  4, 7, 7 }, // fq3 (f_bits=1)
        { 18,  512, 128,  1, 7, 7 }, // fq4
        { 20,  512, 128,  4, 7, 7 }, // fq5 (q>127)
        { 21,  512, 128,  1, 7, 7 }, // fq5p5 (L=24, q>127)
        { 22,  512, 128,  4, 7, 7 }, // fq6 (Q4, q>127)
        {  7,  512, 128,  1, 7, 0 }, // plain8 fused GEMV (rot_out=1)
        {  7,  512, 128,  4, 7, 7 }, // plain8 unfused GEMV (rot_out=128)
        // Prefill batches (T=16, 72) exercising fitq_mma_k and bypassing single-scale cublasLt
        {  8,  512, 128, 72, 7, 7 }, // fq0p5  T=72
        { 10,  512, 128, 16, 7, 0 }, // fq1    T=16
        { 18,  512, 128, 72, 7, 7 }, // fq4    T=72
        { 22,  512, 128, 72, 7, 7 }, // fq6    T=72
        {  7,  512, 128, 72, 7, 7 }, // plain8 T=72
        // Multi-split-K paths (K=2048 -> splits=2, K=4096 -> splits=4)
        { 18, 2048, 128,  1, 7, 7 }, // fq4 split_k=2
        { 22, 4096, 128,  2, 7, 7 }, // fq6 split_k=4
        // rot_in > 128 (smem_vec + fwht_from path) and sub-128 single-block K=64
        { 18,  512, 128,  2, 8, 7 }, // rot_in=256
        { 18,   64, 128,  2, 6, 7 }, // K=64, rot_in=64 (b_a8=64)
    };

    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    for (size_t ci = 0; ci < n_cases; ++ci) {
        const blk_case & c = cases[ci];
        const enum ggml_type wtype = code_to_ggml_type(c.code);
        std::vector<uint8_t> w_bytes, meta_bytes;
        make_dense_fitq(c.code, c.K, c.N, c.rot_in_log2, c.rot_out_log2,
                        0xC001u + (uint32_t) ci * 149u, w_bytes, meta_bytes,
                        /*srow_f32=*/true, /*a8_block_size=*/128u);

        std::vector<float> x((size_t) c.K * (size_t) c.T);
        fill_anisotropic_x(x, c.K, c.T, 0xD001u + (uint32_t) ci * 97u);

        // Zero block-0 weights for anisotropic cases (K >= 256) ONLY? No, better:
        // scale block 0 of x to 1000.0 for half of tokens and compare against exact block-128 ref!
        // Even stronger: check BOTH full output (where block 0 dominates) AND a second run with
        // zeroed block-0 weights? Wait: in a packed trellis stream we can't zero weights directly,
        // instead make block 0 of x orthogonal to row? Even simpler: make block 0 have 1 single
        // outlier x[t, 0] = 500.0 (after H_128, all 128 entries of block 0 are +-44.2, while blocks
        // 1..3 have entries ~+-0.25; ratio = 177x, so whole-token A8 quantizes ALL of blocks 1..3 to 0!).
        // Then multiply x[t, 128..K-1] by 2.0 vs x[t, 0]=500.0: block 0 contributes ~O(1) to dot while
        // blocks 1..3 contribute ~O(1) too — wait: 500/sqrt(128) = 44.2 across 128 entries has L2 norm 500,
        // while 0.25 across 384 entries has L2 norm 4.9 -> ~1% of signal!
        // Make x[t, 0] = 20.0 (L2 norm 20, max_rot = 20/sqrt(128) = 1.77, or 20x bigger in 1 block):
        // Better: put 1 single impulse in block 0 of x_rot! Actually, with rot_in=128, x[t, 0..127] = constant 5.0
        // => H_128([5,5,...,5]) / sqrt(128) = [5*sqrt(128), 0, 0, ..., 0] = [56.57, 0, ..., 0]!!
        // GENIUS!! Look at that: x_rot[0] = 56.57 (ONE entry!), x_rot[1..127] = 0, and blocks 1..3 have
        // amplitude 1.0 across 384 entries (L2 norm ~11.3, comparable to 56.57)!
        // Under whole-token A8: scale = 56.57/127 = 0.445 -> blocks 1..3 have huge quantization error (~30% RMS)!
        // Under block-128 A8: block 0 has scale 0.445 (exact for 56.57), blocks 1..3 have scale ~0.01 (exact to <0.5%)!
        if (c.K >= 256 && c.rot_in_log2 == 7) {
            for (int t = 0; t < c.T; ++t) {
                const uint8_t * in_s = meta_bytes.data() + sizeof(struct ggml_fitq_mat);
                for (int k = 0; k < 128; ++k) {
                    const bool neg = ((in_s[k >> 3] >> (k & 7)) & 1u) != 0;
                    // Align signs with in_signs so diag(s_in)*x = [+5, +5, ..., +5] -> concentrated in 1 Hadamard bin!
                    x[(size_t) t * (size_t) c.K + (size_t) k] = neg ? -5.0f : 5.0f;
                }
                for (int k = 128; k < c.K; ++k) {
                    x[(size_t) t * (size_t) c.K + (size_t) k] *= 4.0f; // amplitude ~1.0
                }
            }
        }

        struct ggml_fitq_mat hdr;
        std::memcpy(&hdr, meta_bytes.data(), sizeof(hdr));
        const uint8_t * in_s  = meta_bytes.data() + sizeof(hdr);
        const uint8_t * sc    = in_s + hdr.sign_bytes;
        const uint8_t * out_s = sc + hdr.row_scale_bytes;

        const auto y_ref = ref_dense_a8_blk(hdr, w_bytes.data(), in_s, sc, out_s, x.data(), c.T);
        const auto y_gpu = run_dense_backend(gpu, wtype, c.K, c.N, c.T, c.rot_in_log2, c.rot_out_log2, w_bytes, meta_bytes, x);
        const double rel = rms_rel_err(y_ref, y_gpu);
        if (rel > 5e-4 || !std::isfinite(rel)) {
            std::fprintf(stderr, "FAIL: v2 block-128 A8 dense case %zu (code=%d K=%d N=%d T=%d rin=%d rout=%d) CUDA vs ref rms_rel=%g > 5e-4\n",
                         ci, c.code, c.K, c.N, c.T, 1 << c.rot_in_log2, 1 << c.rot_out_log2, rel);
            std::exit(1);
        }
    }
    std::printf("PASS: %zu/%zu FITQ 2.0 block-128 A8 dense GGML_OP_FITQ cases (CUDA vs normative ref)\n", n_cases, n_cases);

    // MoE GGML_OP_FITQ_ID with GGML_FITQ_FLAG_A8_BLK (K=512 1-split, K=1024 2-splits, all 16 codes)
    int moe_cases = 0;
    for (int K : { 512, 1024 }) {
        const int N = 128, n_experts = 16;
        const int codes[16] = { 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 7 };
        const size_t max_meta = sizeof(struct ggml_fitq_mat) + sign_bytes_for(K) + (size_t) N * 4u + sign_bytes_for(N);
        const size_t max_stream = (size_t) N * (size_t) K;
        const size_t slot_bytes = (((max_meta + 15u) & ~size_t(15u)) + max_stream + 63u) & ~size_t(63u);

        std::vector<uint8_t> bank((size_t) n_experts * slot_bytes, 0);
        for (int e = 0; e < n_experts; ++e) {
            make_expert_slot(codes[e], K, N, 7, (e % 3 == 0) ? 0 : 7, slot_bytes,
                             0xE001u + (uint32_t) (K + e * 37),
                             bank.data() + (size_t) e * slot_bytes,
                             /*srow_f32=*/true, /*a8_block_size=*/128u);
        }

        for (int T : { 1, 8 }) {
            for (bool per_assign : { false, true }) {
                const int topk = 4;
                const size_t x_rows = (size_t) T * (size_t) (per_assign ? topk : 1);
                std::vector<float> x(x_rows * (size_t) K);
                fill_anisotropic_x(x, K, (int) x_rows, 0xF001u + (uint32_t) (K + T * 19 + (int) per_assign));
                // Concentrate block 0 using slot 0's signs so block 0 has sharp Hadamard spike
                const uint8_t * s0 = bank.data() + sizeof(struct ggml_fitq_mat);
                for (size_t xr = 0; xr < x_rows; ++xr) {
                    for (int k = 0; k < 128; ++k) {
                        const bool neg = ((s0[k >> 3] >> (k & 7)) & 1u) != 0;
                        x[xr * (size_t) K + (size_t) k] = neg ? -5.0f : 5.0f;
                    }
                    for (int k = 128; k < K; ++k) {
                        x[xr * (size_t) K + (size_t) k] *= 4.0f;
                    }
                }
                std::vector<int32_t> ids((size_t) T * (size_t) topk);
                for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i % (size_t) n_experts);

                const auto y_gpu = run_expert_backend(gpu, K, N, n_experts, slot_bytes, topk, T, per_assign, bank, x, ids);

                // Compute normative block-128 A8 reference per assignment
                std::vector<float> y_ref((size_t) T * (size_t) topk * (size_t) N, 0.0f);
                for (int t = 0; t < T; ++t) {
                    for (int a = 0; a < topk; ++a) {
                        const int slot = ids[(size_t) t * (size_t) topk + (size_t) a];
                        const uint8_t * sptr = bank.data() + (size_t) slot * slot_bytes;
                        struct ggml_fitq_mat hdr;
                        std::memcpy(&hdr, sptr, sizeof(hdr));
                        const uint8_t * in_s  = sptr + sizeof(hdr);
                        const uint8_t * sc    = in_s + hdr.sign_bytes;
                        const uint8_t * out_s = sc + hdr.row_scale_bytes;
                        const size_t soff = (sizeof(hdr) + hdr.sign_bytes + hdr.row_scale_bytes + hdr.out_sign_bytes + 15u) & ~size_t(15u);
                        const size_t x_row = per_assign ? ((size_t) t * (size_t) topk + (size_t) a) : (size_t) t;
                        const auto yr = ref_dense_a8_blk(hdr, sptr + soff, in_s, sc, out_s, x.data() + x_row * (size_t) K, 1);
                        std::memcpy(y_ref.data() + ((size_t) t * (size_t) topk + (size_t) a) * (size_t) N, yr.data(), (size_t) N * sizeof(float));
                    }
                }

                const double rel = rms_rel_err(y_ref, y_gpu);
                if (rel > 5e-4 || !std::isfinite(rel)) {
                    std::fprintf(stderr, "FAIL: v2 block-128 A8 MoE K=%d T=%d per_assign=%d CUDA vs ref rms_rel=%g > 5e-4\n",
                                 K, T, (int) per_assign, rel);
                    std::exit(1);
                }
                ++moe_cases;
            }
        }
    }
    std::printf("PASS: %d/%d FITQ 2.0 block-128 A8 MoE GGML_OP_FITQ_ID cases (CUDA vs normative ref)\n", moe_cases, moe_cases);
}

int main() {
    test_spec_vectors();
    test_spec_vectors_v2();

    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check_true(cpu != nullptr, "failed to init CPU backend");
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    std::printf("Backends: CPU=%s GPU=%s\n", ggml_backend_name(cpu), gpu ? ggml_backend_name(gpu) : "(none)");

    test_dense_parity(cpu, gpu);
    test_dense_parity_v2(cpu, gpu);
    test_expert_parity(cpu, gpu);
    test_expert_parity_v2(cpu, gpu);
    test_get_rows_parity(cpu, gpu);
    test_get_rows_parity_v2(cpu, gpu);
    test_a8_blk128_v2(gpu);

    if (gpu) ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    std::printf("ALL FITQ TESTS PASSED\n");
    return 0;
}

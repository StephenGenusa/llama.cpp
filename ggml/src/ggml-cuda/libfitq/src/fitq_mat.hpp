#pragma once

#include <cstdint>

namespace tqllm {

// Host payload header. Parts follow in order: input sign bits, row scales
// (FP16 by default, FP32 when kFitqFlagSrowF32 is set), output sign bits,
// streams. All fields are little-endian.
constexpr uint8_t kFitqCodePlain8   = 7;
constexpr uint8_t kFitqCodeV2First  = 8;
constexpr uint8_t kFitqCodeCount    = 23;
constexpr uint8_t kFitqFlagRotOut   = 1u;
constexpr uint8_t kFitqFlagRotIn    = 2u;
constexpr uint8_t kFitqFlagSrowF32  = 4u;
constexpr uint8_t kFitqFlagA8Blk    = 8u;
constexpr uint8_t kFitqMaxRotInLog2 = 13;   // matches cols <= 8192 (1 << 13)
constexpr uint8_t kFitqMaxRotOutLog2 = 12;

struct FitqMat {
    uint32_t magic = 0x51544946;  // "FITQ"
    uint8_t code = 0, rot_in_log2 = 0, rot_out_log2 = 0, flags = 0;
    uint32_t rows = 0, cols = 0;  // the LM head has more than 65535 rows
    uint32_t sign_bytes = 0, row_scale_bytes = 0, out_sign_bytes = 0, stream_bytes = 0, slot_bytes = 0;
    float unit = 1, centre = 128;
    uint32_t reserved[5]{};
};
using FitqSlot = FitqMat;
static_assert(sizeof(FitqMat) == 64);

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint64_t fitq_stream_offset(const FitqMat & h, bool aligned) {
    const uint64_t end = sizeof(h) + uint64_t(h.sign_bytes) + h.row_scale_bytes + h.out_sign_bytes;
    return aligned ? (end + 15) & ~uint64_t(15) : end;
}

// mode_id:
//   0  = v1 syav (t2..t3)
//   1  = Q2 (t3p5, fq1p25, fq1p5, fq1p75, fq3, fq3p5)
//   2  = Q3 (t4, t5, t6, fq2, fq2p5, fq4, fq4p5, fq5, fq5p5)
//   3  = Q4 (fq6)
//   16 = U4_V8 (fq1)
//   17 = V16_TERN (fq0p75)
//   19 = V16_LIN (fq0p5)
struct FitqCodeParams {
    uint8_t mode_id, V, state_bits, coarse_bits, fine_bits, coarse_scale, fine_scale, tile_words;
    float centre;
};

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr FitqCodeParams fitq_code_params(int code) {
    switch (code) {
        // FITQ v1 (0..6)
        case  0: return {  0,  4, 32,  8, 0, 0, 0, 16, 126.35546875f }; // t2
        case  1: return {  0,  4, 32, 10, 0, 0, 0, 20, 126.35546875f }; // t2p5
        case  2: return {  0,  4, 32, 12, 0, 0, 0, 24, 126.35546875f }; // t3
        case  3: return {  1,  4, 24,  6, 2, 1, 4, 28,  21.0f        }; // t3p5
        case  4: return {  2,  4, 32,  8, 2, 1, 4, 32,  28.5f        }; // t4
        case  5: return {  2,  4, 32,  8, 3, 4, 7, 40, 114.5f        }; // t5
        case  6: return {  2,  4, 32,  8, 4, 4, 3, 48, 112.5f        }; // t6
        // FITQ 2.0 (8..22)
        case  8: return { 19, 16, 32,  8, 0, 1, 0,  4,   1.5f        }; // fq0p5
        case  9: return { 17, 16, 32, 12, 0, 1, 0,  6,   1.0f        }; // fq0p75
        case 10: return { 16,  8, 32,  8, 0, 1, 0,  8,   7.5f        }; // fq1
        case 11: return {  1,  8, 32, 10, 0, 1, 0, 10,  15.0f        }; // fq1p25
        case 12: return {  1,  8, 32, 12, 0, 1, 0, 12,  15.0f        }; // fq1p5
        case 13: return {  1,  4, 32,  7, 0, 1, 0, 14,  15.0f        }; // fq1p75
        case 14: return {  2,  4, 32,  8, 0, 1, 0, 16,  22.5f        }; // fq2
        case 15: return {  2,  4, 32, 10, 0, 1, 0, 20,  22.5f        }; // fq2p5
        case 16: return {  1,  4, 32,  8, 1, 1, 8, 24,  19.0f        }; // fq3
        case 17: return {  1,  4, 24,  6, 2, 1, 4, 28,  21.0f        }; // fq3p5
        case 18: return {  2,  4, 32,  8, 2, 1, 4, 32,  28.5f        }; // fq4
        case 19: return {  2,  4, 32, 10, 2, 1, 4, 36,  28.5f        }; // fq4p5
        case 20: return {  2,  4, 32,  8, 3, 4, 7, 40, 114.5f        }; // fq5
        case 21: return {  2,  4, 24,  6, 4, 3, 4, 44,  97.5f        }; // fq5p5
        case 22: return {  3,  4, 32,  8, 4, 3, 4, 48, 120.0f        }; // fq6
        default: return {  0,  4, 32,  8, 0, 0, 0, 64, 128.0f        }; // plain8
    }
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t fitq_mix(uint32_t phase) {
    return phase == 0 ? 0x229c08b7u : phase == 1 ? 0x1721c301u : phase == 2 ? 0x1cbe79b1u : 0xef93fdedu;
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t fitq_split_lo(uint32_t phase) {
    return phase == 0 ? 0xa4b0a0d3u : phase == 1 ? 0x56a38bfbu : phase == 2 ? 0x67bc822du : 0xed744423u;
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t fitq_split_hi(uint32_t phase) {
    return phase == 0 ? 0xca260199u : phase == 1 ? 0xe0a3bae7u : phase == 2 ? 0x30541ca5u : 0x6764aa37u;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t fitq_tile_bytes(uint8_t code) {
    return code < kFitqCodeCount ? uint32_t(fitq_code_params(code).tile_words) * 4u : 0u;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr float fitq_code_centre(uint8_t code) {
    return code < kFitqCodeCount ? fitq_code_params(code).centre : 128.0f;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int fitq_ring_words(int code, int values) {
    const auto p = fitq_code_params(code);
    const int ns = values / int(p.V);
    const int wc = (ns * int(p.coarse_bits) + 31) / 32;
    const int wf = p.fine_bits == 0 ? 0 :
                   p.fine_bits == 1 ? (ns + 7) / 8 :
                   p.fine_bits == 2 ? ns / 4 :
                   p.fine_bits == 3 ? (3 * ns + 7) / 8 :
                                      ns / 2;
    return wc + wf;
}

} // namespace tqllm

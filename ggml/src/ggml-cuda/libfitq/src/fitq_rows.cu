#include "fitq.hpp"
#include "fitq_codes.cuh"
#include "gguf.hpp"

#include <stdexcept>

namespace tqllm::fitq {
namespace {

__global__ void fitq_get_rows_int8_k(const uint8_t * __restrict__ w, const void * __restrict__ meta,
                                     const int32_t * __restrict__ ids, int K, int N, int n_rows,
                                     float * __restrict__ out) {
    const int idx = int(blockIdx.y);
    if (idx >= n_rows) return;
    const int row = ids[idx];
    if (row < 0 || row >= N) return;

    const auto & h = *static_cast<const FitqMat *>(meta);
    const auto * scales = reinterpret_cast<const __half *>(static_cast<const uint8_t *>(meta) + sizeof(FitqMat));
    const float sc = __half2float(scales[row]);
    const float unit = h.unit;
    const float centre = h.centre;

    const uint8_t * src = w + size_t(row) * size_t(K);
    float * dst = out + size_t(idx) * size_t(K);
    for (int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); c < K; c += int(gridDim.x) * int(blockDim.x)) {
        dst[c] = __fmul_rn(__fmul_rn(__fsub_rn(float(src[c]), centre), unit), sc);
    }
}

__device__ __forceinline__ size_t dev_ring_bytes(int code, int values) {
    return size_t(fitq_ring_words(code, values)) * 4u;
}

template<int Code>
__global__ void fitq_get_rows_packed_k(const uint8_t * __restrict__ w, const void * __restrict__ meta,
                                       const int32_t * __restrict__ ids, int K, int N, int n_rows,
                                       size_t row_stride, float * __restrict__ out) {
    const int idx = int(blockIdx.y);
    if (idx >= n_rows) return;
    const int row = ids[idx];
    if (row < 0 || row >= N) return;

    const auto & h = *static_cast<const FitqMat *>(meta);
    const auto * scales = reinterpret_cast<const __half *>(static_cast<const uint8_t *>(meta) + sizeof(FitqMat));
    const float sc = __half2float(scales[row]);
    const float unit = h.unit;
    const float centre = h.centre;

    const uint8_t * row_ptr = w + size_t(row) * row_stride;
    float * dst = out + size_t(idx) * size_t(K);

    const int n_steps_total = K / 4;
    const size_t full_ring_bytes = dev_ring_bytes(Code, 256);

    for (int g = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); g < n_steps_total; g += int(gridDim.x) * int(blockDim.x)) {
        const int col0 = g * 4;
        const int ring_idx = col0 / 256;
        const int ring_start = ring_idx * 256;
        const int ring_len = min(256, K - ring_start);
        const int local_step = (col0 - ring_start) / 4;
        const auto * ring_words = reinterpret_cast<const uint32_t *>(row_ptr + size_t(ring_idx) * full_ring_bytes);

        const uint32_t q4 = (ring_len == 256)
            ? decode4<Code, 256>(ring_words, local_step, 256)
            : decode4<Code, 0>(ring_words, local_step, ring_len);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float q = float((q4 >> (8 * j)) & 255u);
            dst[col0 + j] = __fmul_rn(__fmul_rn(__fsub_rn(q, centre), unit), sc);
        }
    }
}

} // namespace

void launch_get_rows_f32(int ggml_type, const void * w_data, const void * meta_data, const int32_t * ids,
                         int K, int N, int code, int n_rows, float * out, cudaStream_t s) {
    if (n_rows <= 0) return;
    const auto * w = static_cast<const uint8_t *>(w_data);
    for (int r0 = 0; r0 < n_rows; r0 += kMaxGridY) {
        const int nr = std::min(kMaxGridY, n_rows - r0);
        const int32_t * ids_chunk = ids + r0;
        float * out_chunk = out + size_t(r0) * size_t(K);
        if (ggml_type == int(GGML_FITQ_INT8ROW)) {
            const int threads = 256;
            const int blocks_x = std::min(64, (K + threads - 1) / threads);
            fitq_get_rows_int8_k<<<dim3(blocks_x, nr), threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, out_chunk);
        } else if (ggml_type == int(GGML_FITQ_PACKEDROW)) {
            const int tail = K % 256;
            const size_t full_bytes = size_t(fitq_ring_words(code, 256)) * 4u;
            const size_t tail_bytes = tail ? size_t(fitq_ring_words(code, tail)) * 4u : 0u;
            const size_t row_stride = size_t(K / 256) * full_bytes + tail_bytes;
            const int n_steps = K / 4;
            const int threads = 256;
            const int blocks_x = std::min(64, (n_steps + threads - 1) / threads);
            const dim3 grid(blocks_x, nr);
            switch (code) {
                case  0: fitq_get_rows_packed_k<0><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case  1: fitq_get_rows_packed_k<1><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case  2: fitq_get_rows_packed_k<2><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case  3: fitq_get_rows_packed_k<3><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case  4: fitq_get_rows_packed_k<4><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case  5: fitq_get_rows_packed_k<5><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case  6: fitq_get_rows_packed_k<6><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case  8: fitq_get_rows_packed_k<8><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case  9: fitq_get_rows_packed_k<9><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 10: fitq_get_rows_packed_k<10><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 11: fitq_get_rows_packed_k<11><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 12: fitq_get_rows_packed_k<12><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 13: fitq_get_rows_packed_k<13><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 14: fitq_get_rows_packed_k<14><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 15: fitq_get_rows_packed_k<15><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 16: fitq_get_rows_packed_k<16><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 17: fitq_get_rows_packed_k<17><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 18: fitq_get_rows_packed_k<18><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 19: fitq_get_rows_packed_k<19><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 20: fitq_get_rows_packed_k<20><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 21: fitq_get_rows_packed_k<21><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                case 22: fitq_get_rows_packed_k<22><<<grid, threads, 0, s>>>(w, meta_data, ids_chunk, K, N, nr, row_stride, out_chunk); break;
                default: throw std::runtime_error("FITQ: invalid packedrow code");
            }
        } else {
            throw std::runtime_error("FITQ: invalid get_rows ggml type");
        }
        check_cuda(cudaGetLastError());
    }
}

} // namespace tqllm::fitq

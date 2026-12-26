#include "fitq_matvec.cuh"

namespace tqllm::fitq {
void mma_fq1(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<10>(m, a, n, tile, splits, out, s);
}
void mma_fq1p25(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<11>(m, a, n, tile, splits, out, s);
}
void mma_fq1p5(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<12>(m, a, n, tile, splits, out, s);
}
} // namespace tqllm::fitq

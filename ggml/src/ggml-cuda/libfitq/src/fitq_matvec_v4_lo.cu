#include "fitq_matvec.cuh"

namespace tqllm::fitq {
void mma_fq1p75(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<13>(m, a, n, tile, splits, out, s);
}
void mma_fq2(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<14>(m, a, n, tile, splits, out, s);
}
void mma_fq2p5(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<15>(m, a, n, tile, splits, out, s);
}
void mma_fq3(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<16>(m, a, n, tile, splits, out, s);
}
void mma_fq3p5(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<17>(m, a, n, tile, splits, out, s);
}
} // namespace tqllm::fitq

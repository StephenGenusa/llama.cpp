#include "fitq_matvec.cuh"

namespace tqllm::fitq {
void mma_fq4(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<18>(m, a, n, tile, splits, out, s);
}
void mma_fq4p5(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<19>(m, a, n, tile, splits, out, s);
}
void mma_fq5(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<20>(m, a, n, tile, splits, out, s);
}
void mma_fq5p5(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<21>(m, a, n, tile, splits, out, s);
}
void mma_fq6(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<22>(m, a, n, tile, splits, out, s);
}
} // namespace tqllm::fitq

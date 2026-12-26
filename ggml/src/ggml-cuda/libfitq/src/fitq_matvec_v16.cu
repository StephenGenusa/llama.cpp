#include "fitq_matvec.cuh"

namespace tqllm::fitq {
void mma_fq0p5(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<8>(m, a, n, tile, splits, out, s);
}
void mma_fq0p75(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<9>(m, a, n, tile, splits, out, s);
}
} // namespace tqllm::fitq

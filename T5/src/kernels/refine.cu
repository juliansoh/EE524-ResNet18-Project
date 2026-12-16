// refine.cu - helpers for the fp16 near-tie refinement in executor.cu.
//   near_tie_kernel: flags an image when two of its top k+1 logits are closer than tau. fp16 drift moves a logit gap
//                    by up to about 0.03, so those images can come out with their top-5 order swapped.
//   copy_rows_kernel: gathers or scatters fixed-size rows (images, logit rows, top-5 rows) by an index list.
#include "kernels.h"

constexpr int kMaxNearTieRanks = 6;   // top-5 plus the first rank outside it

__global__ void near_tie_kernel(int B, int N, int k, float tau, const float* __restrict__ logits, int* __restrict__ flags) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* row = logits + (long long)b * N;
    float top[kMaxNearTieRanks];
    for (int q = 0; q < kMaxNearTieRanks; ++q) top[q] = -INFINITY;
    for (int j = 0; j < N; ++j) {
        float v = row[j];
        if (!(v > top[kMaxNearTieRanks - 1])) continue;
        top[kMaxNearTieRanks - 1] = v;
        for (int q = kMaxNearTieRanks - 1; q > 0 && top[q] > top[q - 1]; --q) {
            float t = top[q]; top[q] = top[q - 1]; top[q - 1] = t;
        }
    }
    float gap = INFINITY;
    for (int q = 0; q < k; ++q) gap = fminf(gap, top[q] - top[q + 1]);
    flags[b] = gap < tau ? 1 : 0;
}

__global__ void copy_rows_kernel(uint32_t* __restrict__ dst, const int* __restrict__ dst_idx, const uint32_t* __restrict__ src,
                                 const int* __restrict__ src_idx, size_t row_words) {
    int r = blockIdx.x;
    size_t d = (size_t)(dst_idx ? dst_idx[r] : r) * row_words;
    size_t s = (size_t)(src_idx ? src_idx[r] : r) * row_words;
    for (size_t i = threadIdx.x; i < row_words; i += blockDim.x) dst[d + i] = src[s + i];
}

void launch_near_ties(int B, int N, int k, float tau, const float* logits, int* flags) {
    if (k + 1 > kMaxNearTieRanks) {
        std::fprintf(stderr, "near-tie check: k = %d needs more than %d ranks\n", k, kMaxNearTieRanks);
        std::exit(1);
    }
    LAUNCH(near_tie_kernel, grid1d(B, 64), dim3(64), B, N, k, tau, logits, flags);
    CUDA_CHECK(cudaGetLastError());
}

void launch_copy_rows(void* dst, const int* dst_idx, const void* src, const int* src_idx, size_t row_bytes, int rows) {
    if (rows <= 0) return;
    if (row_bytes % sizeof(uint32_t) != 0) {
        std::fprintf(stderr, "copy_rows: row size %zu is not a multiple of 4 bytes\n", row_bytes);
        std::exit(1);
    }
    LAUNCH(copy_rows_kernel, dim3(rows), dim3(256), (uint32_t*)dst, dst_idx, (const uint32_t*)src, src_idx,
           row_bytes / sizeof(uint32_t));
    CUDA_CHECK(cudaGetLastError());
}

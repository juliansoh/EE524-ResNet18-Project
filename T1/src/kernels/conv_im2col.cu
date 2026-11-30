// conv_im2col.cu - explicit im2col lowering followed by a shared-memory-tiled GEMM (Tier 1).
//   A[M][Kdim]  with M = B*OH*OW (one row per output pixel) and Kdim = k*k*C in (kh, kw, ci) order,
//   W[N][Kdim]  is the weight blob as stored ([co][kh][kw][ci]), so out[m][n] = sum_k A[m][k] * W[n][k].
// Global memory still holds A, weights and outputs; the GEMM reuses tiles in shared memory.
// The original MMULT-v0 GEMM is commented out below for comparison.
#include "kernels.h"

template <typename T>
__global__ void im2col_kernel(ConvParams p, const T* __restrict__ in, T* __restrict__ A) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= M * Kdim) return;
    long long m = i / Kdim, kk = i % Kdim;
    int ci = (int)(kk % p.C);
    int kw = (int)((kk / p.C) % p.k);
    int kh = (int)(kk / ((long long)p.C * p.k));
    int ox = (int)(m % p.OW);
    int oy = (int)((m / p.OW) % p.OH);
    int b = (int)(m / ((long long)p.OW * p.OH));
    int iy = oy * p.s + kh - p.p, ix = ox * p.s + kw - p.p;
    bool valid = (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W);
    A[i] = valid ? in[(((long long)b * p.H + iy) * p.W + ix) * p.C + ci] : from_f32<T>(0.0f);
}

/* Original global-memory-only GEMM (retained as the baseline).
template <typename T>
__global__ void gemm_naive_epilogue_kernel(long long M, int N, long long Kdim, const T* __restrict__ A, const T* __restrict__ W,
                                           const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    int n = (int)(i % N);
    long long m = i / N;
    const T* a = A + m * Kdim;
    const T* w = W + (long long)n * Kdim;
    float acc = to_f32(bias[n]);
    for (long long kk = 0; kk < Kdim; ++kk) acc += to_f32(a[kk]) * to_f32(w[kk]);
    if (epi == Epi::AddRelu) acc += to_f32(skip[i]);
    if (epi != Epi::None) acc = fmaxf(acc, 0.0f);
    out[i] = from_f32<T>(acc);
}
*/

#ifndef CPU_EMULATION
// One block produces 8 rows x 32 channels; each warp owns one output row.
// K tiles are 32 wide, so each warp loads contiguous values from A or W.
constexpr int kTileM = 8;  //Changed this to 16 and 4 respectively and performance reduced in both instances. So keeping this as 8.
constexpr int kTileN = 32;
constexpr int kTileK = 32;

template <typename T>
__global__ void gemm_tiled_epilogue_kernel(long long M, int N, long long Kdim, const T* __restrict__ A,
                                         const T* __restrict__ W, const T* __restrict__ bias,
                                         const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    __shared__ float tileA[kTileM][kTileK];
    // W is stored [N,K]. A 33-float row stride makes W[n][kk] accesses
    // hit distinct banks when the warp reads 32 different output channels.
    __shared__ float tileW[kTileN][kTileK + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kTileN + tx;
    const long long row0 = (long long)blockIdx.y * kTileM;
    const long long col0 = (long long)blockIdx.x * kTileN;
    const long long m = row0 + ty;
    const long long n = col0 + tx;
    float acc = n < N ? to_f32(bias[n]) : 0.0f;

    for (long long k0 = 0; k0 < Kdim; k0 += kTileK) {
        // Out-of-range loads become zero, including the stem's partial K tile.
        tileA[ty][tx] = (m < M && k0 + tx < Kdim) ? to_f32(A[m * Kdim + k0 + tx]) : 0.0f;
        for (int j = tid; j < kTileN * kTileK; j += kTileM * kTileN) {
            const int wn = j / kTileK;
            const int wk = j % kTileK;
            tileW[wn][wk] = (col0 + wn < N && k0 + wk < Kdim)
                               ? to_f32(W[(col0 + wn) * Kdim + k0 + wk]) : 0.0f;
        }
        __syncthreads();

        // A is broadcast within a warp; padded W supplies one value per lane.
        #pragma unroll
        for (int kk = 0; kk < kTileK; ++kk)
            acc += tileA[ty][kk] * tileW[tx][kk];

        // All threads must finish reading before the next tile overwrites SMEM.
        __syncthreads();
    }

    // Invalid output threads still participate in every barrier above.
    if (m < M && n < N) {
        const long long i = m * N + n;
        if (epi == Epi::AddRelu) acc += to_f32(skip[i]);
        if (epi != Epi::None) acc = fmaxf(acc, 0.0f);
        out[i] = from_f32<T>(acc);
    }
}
#endif

template <typename T>
void launch_conv_im2col(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out, T* scratchA) {
#ifdef CPU_EMULATION
    // The serial emulator has no shared memory or barriers; reuse its correct direct path.
    (void)scratchA;
    launch_conv_direct<T>(p, in, w, bias, skip, out);
#else
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    LAUNCH(im2col_kernel<T>, grid1d(M * Kdim), dim3(kDefaultBlock), p, in, scratchA);
    CUDA_CHECK(cudaGetLastError());
    // Original naive GEMM launch retained for comparison:
    // LAUNCH(gemm_naive_epilogue_kernel<T>, grid1d(M * p.K), dim3(kDefaultBlock), M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);
    const dim3 block(kTileN, kTileM);
    const dim3 grid((unsigned)((p.K + kTileN - 1) / kTileN), (unsigned)((M + kTileM - 1) / kTileM));
    LAUNCH(gemm_tiled_epilogue_kernel<T>, grid, block, M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
#endif
}

template void launch_conv_im2col<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_im2col<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*, half*);
#endif

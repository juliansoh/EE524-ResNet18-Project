// conv_im2col_t1.cu - explicit im2col lowering followed by a shared-memory-tiled GEMM (Tier 1).
//   A[M][Kdim]  with M = B*OH*OW (one row per output pixel) and Kdim = k*k*C in (kh, kw, ci) order,
//   W[N][Kdim]  is the weight blob as stored ([co][kh][kw][ci]), so out[m][n] = sum_k A[m][k] * W[n][k].
// Patches could instead be stored as columns in A[Kdim][M]; with matching GEMM indexing,
// the convolution is mathematically equivalent, although performance and rounding may differ.
// Global memory still holds A, weights and outputs; the GEMM reuses tiles in shared memory.
// Both --conv im2col-tiled and --conv im2col use this file for the T1 launcher and tiled GEMM.
// Their elementwise lowering is shared with the starter kernel in conv_im2col.cu.
#include "kernels.h"

// --conv im2col uses this kernel when input channels are at least 32 and divisible by 32.
// Each warp handles one output pixel and its complete patch.
// Each lane computes the same pixel coordinates once, outside the patch loops;
// there is no explicit broadcast of those coordinates between lanes.
// Adjacent lanes copy adjacent NHWC channels into the same row of A.
template <typename T>
__global__ void im2col_channel_warp_kernel(ConvParams p, const T* __restrict__ in, T* __restrict__ A) {
    const int lane = threadIdx.x % 32;
    // Eight warps per 256-thread block map to eight consecutive output pixels.
    const long long m = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const long long M = (long long)p.B * p.OH * p.OW;
    if (m >= M) return;

    // Decode the patch row into the image and output coordinates once per lane.
    const int ox = (int)(m % p.OW);
    const int oy = (int)((m / p.OW) % p.OH);
    const int b = (int)(m / ((long long)p.OW * p.OH));
    // A is [B * OH * OW, k * k * C], with patch order (kh, kw, channel).
    const long long row = m * p.k * p.k * p.C;
    for (int kh = 0; kh < p.k; ++kh) {
        const int iy = oy * p.s + kh - p.p;
        for (int kw = 0; kw < p.k; ++kw) {
            const int ix = ox * p.s + kw - p.p;
            // Preserve convolution padding: an out-of-image patch value is zero.
            const bool valid = iy >= 0 && iy < p.H && ix >= 0 && ix < p.W;
            const long long dst = row + ((long long)kh * p.k + kw) * p.C;
            // Each lane copies its channel, then advances by one warp width.
            for (int ci = lane; ci < p.C; ci += 32) {
                A[dst + ci] = valid ? in[(((long long)b * p.H + iy) * p.W + ix) * p.C + ci]
                                    : from_f32<T>(0.0f);
            }
        }
    }
}

#ifndef CPU_EMULATION
// Both --conv im2col-tiled and --conv im2col use this tiled GEMM after lowering.
// One block produces 8 rows x 32 channels; each warp owns one output row.
// Each warp loads contiguous K values from A or W.
constexpr int kTileM = 8;  //Changed this to 16 and 4 respectively and performance reduced in both instances. So keeping this as 8.
constexpr int kTileN = 32;
// Baseline K width:
constexpr int kTileK = 32;
// BEGIN T1 64-wide K experiment: tile width
// constexpr int kTileK = 64;
// END T1 64-wide K experiment: tile width

template <typename T>
__global__ void gemm_tiled_epilogue_kernel(long long M, int N, long long Kdim, const T* __restrict__ A,
                                         const T* __restrict__ W, const T* __restrict__ bias,
                                         const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    __shared__ float tileA[kTileM][kTileK];
    // W is stored [N,K]. A (kTileK + 1)-float row stride makes W[n][kk] accesses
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
        // Baseline A load for kTileK = 32:
        tileA[ty][tx] = (m < M && k0 + tx < Kdim) ? to_f32(A[m * Kdim + k0 + tx]) : 0.0f;
        // BEGIN T1 64-wide K experiment: A-tile load
        // Each lane loads both 32-column halves; zero-fill partial output/K tiles.
        // for (int ak = tx; ak < kTileK; ak += kTileN) {
        //     tileA[ty][ak] = (m < M && k0 + ak < Kdim)
        //                         ? to_f32(A[m * Kdim + k0 + ak]) : 0.0f;
        // }
        // END T1 64-wide K experiment: A-tile load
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

// executor.cu passes use_channel_warp=false for --conv im2col-tiled and
// true for --conv im2col. Both modes use direct convolution in CPU emulation.
template <typename T>
void launch_conv_im2col_t1(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out, T* scratchA,
                           bool use_channel_warp) {
#ifdef CPU_EMULATION
    // The serial emulator has no shared memory or barriers; reuse its correct direct path.
    (void)scratchA;
    (void)use_channel_warp;
    launch_conv_direct<T>(p, in, w, bias, skip, out);
#else
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    // --conv im2col: use warp lowering only for channel-aligned shapes.
    if (use_channel_warp && p.C >= 32 && p.C % 32 == 0) {
        LAUNCH(im2col_channel_warp_kernel<T>, grid1d(M, kDefaultBlock / 32), dim3(kDefaultBlock), p, in, scratchA);
    } else {
        // --conv im2col-tiled always uses this original elementwise lowering.
        // --conv im2col also uses it for the RGB stem and other unaligned shapes.
        // The launcher and im2col_kernel are defined in conv_im2col.cu.
        launch_im2col_elementwise<T>(p, in, scratchA);
    }
    CUDA_CHECK(cudaGetLastError());
    // Both modes use the same tiled GEMM and fused epilogue.
    const dim3 block(kTileN, kTileM);
    const dim3 grid((unsigned)((p.K + kTileN - 1) / kTileN), (unsigned)((M + kTileM - 1) / kTileM));
    LAUNCH(gemm_tiled_epilogue_kernel<T>, grid, block, M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
#endif
}

template void launch_conv_im2col_t1<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*, float*, bool);
#ifdef ENABLE_FP16
template void launch_conv_im2col_t1<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*, half*, bool);
#endif

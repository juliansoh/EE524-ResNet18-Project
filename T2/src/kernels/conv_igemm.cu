// conv_igemm.cu - implicit-GEMM convolution (Tier 2), selected with --conv igemm.
//   out[m][n] = sum_k A[m][k] * W[n][k]
//   m = (b, oy, ox) with M = B*OH*OW, n = output channel, k = (kh, kw, ci) in the weight blob's [co][kh][kw][ci] order.
// A is never materialized: the A element is gathered straight from the NHWC input while the shared-memory tile is filled
// (zero for padding). There is no im2col scratch buffer and no separate im2col kernel launch.
// The epilogue (bias, optional residual add, ReLU) is fused into the GEMM store.
// The tile height (rows of output pixels per block) is chosen per conv shape in pick_tile_m().
#include "kernels.h"

#ifndef CPU_EMULATION
constexpr int kTileN = 32;  // output channels per block == warp width
constexpr int kTileK = 32;  // reduction elements per step

// TM output pixels x 32 output channels per block; thread (ty, tx) owns output (row0 + ty, col0 + tx).
// ALIGNED means C % kTileK == 0, so one K step stays inside a single (kh, kw) tap and Kdim % kTileK == 0.
template <typename T, int TM, bool ALIGNED>
__global__ void __launch_bounds__(TM * kTileN)
conv_implicit_gemm_kernel(ConvParams p, const T* __restrict__ in, const T* __restrict__ W, const T* __restrict__ bias,
                          const T* __restrict__ skip, T* __restrict__ out) {
    __shared__ float tileA[TM][kTileK];
    // W is stored [N,K]; the +1 pad spreads the 32 per-lane W[n][kk] reads over distinct banks.
    __shared__ float tileW[kTileN][kTileK + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kTileN + tx;
    const int N = p.K;
    const int Kdim = p.k * p.k * p.C;
    const long long M = (long long)p.B * p.OH * p.OW;
    const long long row0 = (long long)blockIdx.y * TM;
    const int col0 = blockIdx.x * kTileN;
    const long long m = row0 + ty;
    const int n = col0 + tx;

    // Decode this thread's output pixel once; every K step reuses it for its gather.
    const bool row_ok = m < M;
    int iy0 = 0, ix0 = 0;
    long long img_base = 0;
    if (row_ok) {
        const int ox = (int)(m % p.OW);
        const int oy = (int)((m / p.OW) % p.OH);
        const int b = (int)(m / ((long long)p.OW * p.OH));
        iy0 = oy * p.s - p.p;
        ix0 = ox * p.s - p.p;
        img_base = (long long)b * p.H * p.W * p.C;
    }

    float acc = n < N ? to_f32(bias[n]) : 0.0f;

    for (int k0 = 0; k0 < Kdim; k0 += kTileK) {
        // ---- implicit im2col: gather A[m][k0 + tx] directly from the input
        float a = 0.0f;
        if (ALIGNED) {
            // The tap (kh, kw) and channel base are uniform across the block's K step.
            const int tap = k0 / p.C;
            const int ci = k0 - tap * p.C + tx;
            const int kh = tap / p.k;
            const int kw = tap - kh * p.k;
            const int iy = iy0 + kh, ix = ix0 + kw;
            if (row_ok && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                a = to_f32(in[img_base + ((long long)iy * p.W + ix) * p.C + ci]);
        } else {
            const int kk = k0 + tx;
            if (row_ok && kk < Kdim) {
                const int ci = kk % p.C;
                const int tap = kk / p.C;
                const int kh = tap / p.k;
                const int kw = tap - kh * p.k;
                const int iy = iy0 + kh, ix = ix0 + kw;
                if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                    a = to_f32(in[img_base + ((long long)iy * p.W + ix) * p.C + ci]);
            }
        }
        tileA[ty][tx] = a;

        for (int j = tid; j < kTileN * kTileK; j += TM * kTileN) {
            const int wn = j / kTileK;
            const int wk = j % kTileK;
            tileW[wn][wk] = (col0 + wn < N && k0 + wk < Kdim)
                                ? to_f32(W[(long long)(col0 + wn) * Kdim + k0 + wk]) : 0.0f;
        }
        __syncthreads();

        // A is a smem broadcast within the warp; padded W supplies one value per lane.
        #pragma unroll
        for (int kk = 0; kk < kTileK; ++kk)
            acc += tileA[ty][kk] * tileW[tx][kk];

        // All threads must finish reading before the next tile overwrites smem.
        __syncthreads();
    }

    // Fused epilogue. Out-of-range threads still took part in every barrier above.
    if (row_ok && n < N) {
        const long long i = m * N + n;
        if (p.epi == Epi::AddRelu) acc += to_f32(skip[i]);
        if (p.epi != Epi::None) acc = fmaxf(acc, 0.0f);
        out[i] = from_f32<T>(acc);
    }
}

// Per-shape launch config. Taller tiles reuse each W tile for more pixels, but shrink the grid; late layers
// (7x7 / 14x14 outputs) need short tiles to keep every SM busy. Thresholds are in blocks per SM.
static int num_sms() {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 40;  // T4
    }
    return sms;
}

static int pick_tile_m(long long M, int N) {
    const long long col_blocks = (N + kTileN - 1) / kTileN;
    const long long sms = num_sms();
    auto blocks = [&](int tm) { return col_blocks * ((M + tm - 1) / tm); };
    if (blocks(16) >= 8 * sms) return 16;
    if (blocks(8) >= 4 * sms) return 8;
    return 4;
}

template <typename T, int TM>
static void launch_tile(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    const long long M = (long long)p.B * p.OH * p.OW;
    const dim3 block(kTileN, TM);
    const dim3 grid((unsigned)((p.K + kTileN - 1) / kTileN), (unsigned)((M + TM - 1) / TM));
    if (p.C % kTileK == 0) {
        LAUNCH((conv_implicit_gemm_kernel<T, TM, true>), grid, block, p, in, w, bias, skip, out);
    } else {
        LAUNCH((conv_implicit_gemm_kernel<T, TM, false>), grid, block, p, in, w, bias, skip, out);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

template <typename T>
void launch_conv_igemm(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
#ifdef CPU_EMULATION
    // The serial emulator has no shared memory or barriers; reuse its correct direct path.
    launch_conv_direct<T>(p, in, w, bias, skip, out);
#else
    const long long M = (long long)p.B * p.OH * p.OW;
    switch (pick_tile_m(M, p.K)) {
        case 16: launch_tile<T, 16>(p, in, w, bias, skip, out); break;
        case 8:  launch_tile<T, 8>(p, in, w, bias, skip, out); break;
        default: launch_tile<T, 4>(p, in, w, bias, skip, out); break;
    }
#endif
}

template void launch_conv_igemm<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_igemm<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif

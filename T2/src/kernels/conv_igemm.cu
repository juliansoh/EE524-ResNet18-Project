// conv_igemm.cu - implicit-GEMM convolution (Tier 2), selected with --conv igemm.
//   out[m][n] = sum_k A[m][k] * W[n][k]
//   m = (b, oy, ox) with M = B*OH*OW, n = output channel, k = (kh, kw, ci) in the weight blob's [co][kh][kw][ci] order.
// A is never materialized: each A element is gathered straight from the NHWC input (zero for padding). There is no
// im2col scratch buffer and no separate im2col kernel launch. The epilogue (bias, residual add, ReLU) is fused.
//
// Warp-level structure: a block is kWarps warps. Each warp owns WR output pixels x 32 output channels (lane = channel),
// so a lane keeps WR accumulators. A never touches shared memory: lane tx gathers A[m_r][k0 + tx] into a register and the
// warp broadcasts it with __shfl_sync. Only the W tile lives in shared memory, double-buffered so there is one
// __syncthreads per K step. Each W value read from shared memory is reused for WR pixels.
// WR is chosen per conv shape in pick_wr().
#include "kernels.h"

#ifndef CPU_EMULATION
constexpr int kTileN = 32;  // output channels per block == warp width
constexpr int kTileK = 32;  // reduction elements per step == warp width (one gathered A value per lane)
constexpr int kWarps = 4;   // warps per block; the block covers kWarps * WR output pixels

// ALIGNED means C % kTileK == 0, so one K step stays inside a single (kh, kw) tap and Kdim % kTileK == 0.
template <typename T, int WR, bool ALIGNED>
__global__ void __launch_bounds__(kWarps * 32)
conv_implicit_gemm_kernel(ConvParams p, const T* __restrict__ in, const T* __restrict__ W, const T* __restrict__ bias,
                          const T* __restrict__ skip, T* __restrict__ out) {
    constexpr int TM = kWarps * WR;
    // W is stored [N,K]; the +1 pad spreads the 32 per-lane W[n][kk] reads over distinct banks.
    __shared__ float tileW[2][kTileN][kTileK + 1];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int N = p.K;
    const int Kdim = p.k * p.k * p.C;
    const long long M = (long long)p.B * p.OH * p.OW;
    const long long row0 = (long long)blockIdx.y * TM + (long long)warp * WR;
    const int col0 = blockIdx.x * kTileN;
    const int n = col0 + lane;

    // Decode each of this warp's output pixels once; every K step reuses it for its gather.
    bool row_ok[WR];
    int iy0[WR], ix0[WR];
    long long img_base[WR];
    #pragma unroll
    for (int r = 0; r < WR; ++r) {
        const long long m = row0 + r;
        row_ok[r] = m < M;
        iy0[r] = 0; ix0[r] = 0; img_base[r] = 0;
        if (row_ok[r]) {
            const int ox = (int)(m % p.OW);
            const int oy = (int)((m / p.OW) % p.OH);
            const int b = (int)(m / ((long long)p.OW * p.OH));
            iy0[r] = oy * p.s - p.p;
            ix0[r] = ox * p.s - p.p;
            img_base[r] = (long long)b * p.H * p.W * p.C;
        }
    }

    const float b0 = n < N ? to_f32(bias[n]) : 0.0f;
    float acc[WR];
    #pragma unroll
    for (int r = 0; r < WR; ++r) acc[r] = b0;

    int buf = 0;
    for (int k0 = 0; k0 < Kdim; k0 += kTileK, buf ^= 1) {
        // Implicit im2col: gather A[m_r][k0 + lane] straight from the input. These loads are issued before the barrier
        // so their latency overlaps the W tile load.
        float a[WR];
        if (ALIGNED) {
            // The tap (kh, kw) and channel base are uniform across the K step.
            const int tap = k0 / p.C;
            const int ci = k0 - tap * p.C + lane;
            const int kh = tap / p.k;
            const int kw = tap - kh * p.k;
            #pragma unroll
            for (int r = 0; r < WR; ++r) {
                const int iy = iy0[r] + kh, ix = ix0[r] + kw;
                a[r] = 0.0f;
                if (row_ok[r] && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                    a[r] = to_f32(in[img_base[r] + ((long long)iy * p.W + ix) * p.C + ci]);
            }
        } else {
            const int kk = k0 + lane;
            int ci = 0, kh = 0, kw = 0;
            if (kk < Kdim) {
                ci = kk % p.C;
                const int tap = kk / p.C;
                kh = tap / p.k;
                kw = tap - kh * p.k;
            }
            #pragma unroll
            for (int r = 0; r < WR; ++r) {
                const int iy = iy0[r] + kh, ix = ix0[r] + kw;
                a[r] = 0.0f;
                if (row_ok[r] && kk < Kdim && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                    a[r] = to_f32(in[img_base[r] + ((long long)iy * p.W + ix) * p.C + ci]);
            }
        }

        for (int j = tid; j < kTileN * kTileK; j += kWarps * 32) {
            const int wn = j / kTileK;
            const int wk = j % kTileK;
            tileW[buf][wn][wk] = (col0 + wn < N && k0 + wk < Kdim)
                                     ? to_f32(W[(long long)(col0 + wn) * Kdim + k0 + wk]) : 0.0f;
        }
        // One barrier per step: the next step writes the other buffer, which every warp has finished reading
        // by the time it passes this barrier.
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kTileK; ++kk) {
            const float w = tileW[buf][lane][kk];
            #pragma unroll
            for (int r = 0; r < WR; ++r)
                acc[r] += __shfl_sync(0xffffffffu, a[r], kk) * w;
        }
    }

    // Fused epilogue; out-of-range lanes took part in every barrier and shuffle above.
    if (n < N) {
        #pragma unroll
        for (int r = 0; r < WR; ++r) {
            if (!row_ok[r]) continue;
            const long long i = (row0 + r) * N + n;
            float v = acc[r];
            if (p.epi == Epi::AddRelu) v += to_f32(skip[i]);
            if (p.epi != Epi::None) v = fmaxf(v, 0.0f);
            out[i] = from_f32<T>(v);
        }
    }
}

// Per-shape launch config: pixels per warp (WR), so a block covers kWarps * WR pixels. Larger WR reuses each W value
// for more pixels and keeps more gathers in flight, but shrinks the grid; late layers (7x7 / 14x14 outputs) need
// small WR to keep every SM busy. Thresholds are in blocks per SM.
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

static int pick_wr(long long M, int N) {
    const long long col_blocks = (N + kTileN - 1) / kTileN;
    const long long sms = num_sms();
    auto blocks = [&](int wr) { return col_blocks * ((M + kWarps * wr - 1) / (kWarps * wr)); };
    if (blocks(4) >= 8 * sms) return 4;
    if (blocks(2) >= 4 * sms) return 2;
    return 1;
}

template <typename T, int WR>
static void launch_wr(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    const long long M = (long long)p.B * p.OH * p.OW;
    const dim3 block(32, kWarps);
    const dim3 grid((unsigned)((p.K + kTileN - 1) / kTileN), (unsigned)((M + kWarps * WR - 1) / (kWarps * WR)));
    if (p.C % kTileK == 0) {
        LAUNCH((conv_implicit_gemm_kernel<T, WR, true>), grid, block, p, in, w, bias, skip, out);
    } else {
        LAUNCH((conv_implicit_gemm_kernel<T, WR, false>), grid, block, p, in, w, bias, skip, out);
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
    switch (pick_wr(M, p.K)) {
        case 4: launch_wr<T, 4>(p, in, w, bias, skip, out); break;
        case 2: launch_wr<T, 2>(p, in, w, bias, skip, out); break;
        default: launch_wr<T, 1>(p, in, w, bias, skip, out); break;
    }
#endif
}

template void launch_conv_igemm<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_igemm<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif

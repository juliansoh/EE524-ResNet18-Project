// conv_igemm.cu - implicit-GEMM convolution, T3 step 1: Boehm "K4" 1D blocktiling. Selected with --conv igemm.
//   out[m][n] = sum_k A[m][k] * W[n][k]
//   m = (b, oy, ox) with M = B*OH*OW, n = output channel, k = (kh, kw, ci) in the weight blob's [co][kh][kw][ci] order.
// A is never materialized: its elements are gathered straight from the NHWC input while the shared-memory tile is filled
// (zero for padding). The epilogue (bias, residual add, ReLU) is fused into the store.
//
// K4 structure: a block computes a BM x kBN output tile, stepping through K in slices of kBK. Both the A slice
// (BM x kBK) and the W slice (kBN x kBK) are staged in shared memory. Each thread owns one output channel and TM
// consecutive output pixels (a column of the tile): for every k it reads one W value into a register and reuses it for
// TM A values, so each shared-memory W read feeds TM FMAs.
// BM/TM are chosen per conv shape in pick_bm().
#include "kernels.h"

#ifndef CPU_EMULATION
constexpr int kBN = 64;  // output channels per block
constexpr int kBK = 8;   // reduction elements per step

// ALIGNED means C % kBK == 0, so one K step stays inside a single (kh, kw) tap.
template <typename T, int BM, int TM, bool ALIGNED>
__global__ void __launch_bounds__(BM * kBN / TM)
conv_k4_kernel(ConvParams p, const T* __restrict__ in, const T* __restrict__ W, const T* __restrict__ bias,
               const T* __restrict__ skip, T* __restrict__ out) {
    constexpr int NT = BM * kBN / TM;
    static_assert(NT % kBK == 0 && NT % kBN == 0, "block size must tile the loads");
    static_assert(BM == (NT / kBN) * TM, "BM must equal (threads / kBN) * TM");
    constexpr int A_IT = (BM * kBK + NT - 1) / NT;   // A-tile loads per thread
    constexpr int B_IT = (kBN * kBK + NT - 1) / NT;  // W-tile loads per thread
    constexpr int ROW_STEP = NT / kBK;               // tile rows covered by all threads in one load pass

    __shared__ float As[BM * kBK];
    // W tile stored [n][k] with a +1 pad: lanes reading Bs[tx][dot] hit distinct banks, and the
    // k-contiguous global loads store with at most 2-way conflicts.
    __shared__ float Bs[kBN * (kBK + 1)];

    const int tid = threadIdx.x;
    const int tx = tid % kBN;   // output channel within the tile
    const int ty = tid / kBN;   // which group of TM pixels
    const int kc = tid % kBK;   // k column this thread loads (fixed for the whole kernel)
    const int lrow0 = tid / kBK;
    const int N = p.K;
    const int Kdim = p.k * p.k * p.C;
    const long long M = (long long)p.B * p.OH * p.OW;
    const long long row0 = (long long)blockIdx.x * BM;
    const int col0 = blockIdx.y * kBN;

    // Each thread always loads the same A-tile rows, so decode their output pixels once.
    bool a_ok[A_IT];
    int iy0[A_IT], ix0[A_IT];
    long long img_base[A_IT];
    #pragma unroll
    for (int i = 0; i < A_IT; ++i) {
        const int r = lrow0 + i * ROW_STEP;
        const long long m = row0 + r;
        a_ok[i] = (r < BM) && (m < M);
        iy0[i] = 0; ix0[i] = 0; img_base[i] = 0;
        if (a_ok[i]) {
            const int ox = (int)(m % p.OW);
            const int oy = (int)((m / p.OW) % p.OH);
            const int b = (int)(m / ((long long)p.OW * p.OH));
            iy0[i] = oy * p.s - p.p;
            ix0[i] = ox * p.s - p.p;
            img_base[i] = (long long)b * p.H * p.W * p.C;
        }
    }

    const int n = col0 + tx;
    const float bias_n = n < N ? to_f32(bias[n]) : 0.0f;
    float acc[TM];
    #pragma unroll
    for (int r = 0; r < TM; ++r) acc[r] = bias_n;

    for (int k0 = 0; k0 < Kdim; k0 += kBK) {
        // ---- A tile: implicit im2col gather
        int ci, kh, kw;
        bool k_ok;
        if (ALIGNED) {
            // Tap (kh, kw) is uniform across the block for this K step.
            const int tap = k0 / p.C;
            ci = k0 - tap * p.C + kc;
            kh = tap / p.k;
            kw = tap - kh * p.k;
            k_ok = true;
        } else {
            const int kk = k0 + kc;
            k_ok = kk < Kdim;
            ci = 0; kh = 0; kw = 0;
            if (k_ok) {
                ci = kk % p.C;
                const int tap = kk / p.C;
                kh = tap / p.k;
                kw = tap - kh * p.k;
            }
        }
        #pragma unroll
        for (int i = 0; i < A_IT; ++i) {
            const int r = lrow0 + i * ROW_STEP;
            if (r >= BM) continue;
            float a = 0.0f;
            const int iy = iy0[i] + kh, ix = ix0[i] + kw;
            if (a_ok[i] && k_ok && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                a = to_f32(in[img_base[i] + ((long long)iy * p.W + ix) * p.C + ci]);
            As[r * kBK + kc] = a;
        }
        // ---- W tile: k-contiguous (coalesced) global loads
        #pragma unroll
        for (int j = 0; j < B_IT; ++j) {
            const int nl = lrow0 + j * ROW_STEP;
            if (nl >= kBN) continue;
            Bs[nl * (kBK + 1) + kc] = (col0 + nl < N && k0 + kc < Kdim)
                                          ? to_f32(W[(long long)(col0 + nl) * Kdim + k0 + kc]) : 0.0f;
        }
        __syncthreads();

        // One W value in a register is reused for TM pixels; A reads are a smem broadcast within the warp.
        #pragma unroll
        for (int dot = 0; dot < kBK; ++dot) {
            const float w = Bs[tx * (kBK + 1) + dot];
            #pragma unroll
            for (int r = 0; r < TM; ++r)
                acc[r] += As[(ty * TM + r) * kBK + dot] * w;
        }
        // All threads must finish reading before the next slice overwrites smem.
        __syncthreads();
    }

    // Fused epilogue. Out-of-range threads took part in every barrier above.
    if (n < N) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
            const long long m = row0 + ty * TM + r;
            if (m >= M) continue;
            const long long i = m * N + n;
            float v = acc[r];
            if (p.epi == Epi::AddRelu) v += to_f32(skip[i]);
            if (p.epi != Epi::None) v = fmaxf(v, 0.0f);
            out[i] = from_f32<T>(v);
        }
    }
}

// Per-shape launch config: BM output pixels per block (BM = 64 / 32 / 16 with TM = 8 / 8 / 4). Taller tiles reuse each
// W slice for more pixels but shrink the grid; the late layers (7x7 / 14x14 outputs) need short tiles to fill the SMs.
// Thresholds are blocks per SM and are untuned first estimates.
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

static int pick_bm(long long M, int N) {
    const long long col_blocks = (N + kBN - 1) / kBN;
    const long long sms = num_sms();
    auto blocks = [&](int bm) { return col_blocks * ((M + bm - 1) / bm); };
    if (blocks(64) >= 4 * sms) return 64;
    if (blocks(32) >= 2 * sms) return 32;
    return 16;
}

template <typename T, int BM, int TM>
static void launch_cfg(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    const long long M = (long long)p.B * p.OH * p.OW;
    // M is on grid x (limit 2^31-1), channels on y, so there is no batch cap from the grid.
    const dim3 grid((unsigned)((M + BM - 1) / BM), (unsigned)((p.K + kBN - 1) / kBN));
    const dim3 block(BM * kBN / TM);
    if (p.C % kBK == 0) {
        LAUNCH((conv_k4_kernel<T, BM, TM, true>), grid, block, p, in, w, bias, skip, out);
    } else {
        LAUNCH((conv_k4_kernel<T, BM, TM, false>), grid, block, p, in, w, bias, skip, out);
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
    switch (pick_bm(M, p.K)) {
        case 64: launch_cfg<T, 64, 8>(p, in, w, bias, skip, out); break;
        case 32: launch_cfg<T, 32, 8>(p, in, w, bias, skip, out); break;
        default: launch_cfg<T, 16, 4>(p, in, w, bias, skip, out); break;
    }
#endif
}

template void launch_conv_igemm<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_igemm<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif

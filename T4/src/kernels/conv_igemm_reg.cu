// conv_igemm_reg.cu - T3 K4 register-tiled implicit-GEMM convolution, selected with --conv igemm-reg.
// The input patch is gathered directly from NHWC input; no im2col buffer is materialized.
// Each block stages an A and weight tile in shared memory. Each thread owns one output channel
// and TM output pixels, reusing each weight value across those TM accumulators.
#include "kernels.h"

#ifndef CPU_EMULATION
constexpr int kRegTileN = 64;
constexpr int kRegTileK = 8;

template <typename T, int BM, int TM, bool ALIGNED>
__global__ void __launch_bounds__(BM * kRegTileN / TM)
conv_k4_reg_kernel(ConvParams p, const T* __restrict__ in, const T* __restrict__ W, const T* __restrict__ bias,
                   const T* __restrict__ skip, T* __restrict__ out) {
    constexpr int NT = BM * kRegTileN / TM;
    static_assert(NT % kRegTileK == 0 && NT % kRegTileN == 0, "block size must tile the loads");
    static_assert(BM == (NT / kRegTileN) * TM, "BM must equal (threads / tile channels) * TM");
    constexpr int A_IT = (BM * kRegTileK + NT - 1) / NT;
    constexpr int B_IT = (kRegTileN * kRegTileK + NT - 1) / NT;
    constexpr int ROW_STEP = NT / kRegTileK;

    __shared__ float As[BM * kRegTileK];
    __shared__ float Bs[kRegTileN * (kRegTileK + 1)];

    const int tid = threadIdx.x;
    const int tx = tid % kRegTileN;
    const int ty = tid / kRegTileN;
    const int kc = tid % kRegTileK;
    const int lrow0 = tid / kRegTileK;
    const int N = p.K;
    const int Kdim = p.k * p.k * p.C;
    const long long M = (long long)p.B * p.OH * p.OW;
    const long long row0 = (long long)blockIdx.x * BM;
    const int col0 = blockIdx.y * kRegTileN;

    bool a_ok[A_IT];
    int iy0[A_IT], ix0[A_IT];
    long long img_base[A_IT];
    #pragma unroll
    for (int i = 0; i < A_IT; ++i) {
        const int r = lrow0 + i * ROW_STEP;
        const long long m = row0 + r;
        a_ok[i] = r < BM && m < M;
        iy0[i] = 0;
        ix0[i] = 0;
        img_base[i] = 0;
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

    for (int k0 = 0; k0 < Kdim; k0 += kRegTileK) {
        int ci, kh, kw;
        bool k_ok;
        if (ALIGNED) {
            const int tap = k0 / p.C;
            ci = k0 - tap * p.C + kc;
            kh = tap / p.k;
            kw = tap - kh * p.k;
            k_ok = true;
        } else {
            const int kk = k0 + kc;
            k_ok = kk < Kdim;
            ci = 0;
            kh = 0;
            kw = 0;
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
            const int iy = iy0[i] + kh;
            const int ix = ix0[i] + kw;
            if (a_ok[i] && k_ok && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                a = to_f32(in[img_base[i] + ((long long)iy * p.W + ix) * p.C + ci]);
            As[r * kRegTileK + kc] = a;
        }

        #pragma unroll
        for (int j = 0; j < B_IT; ++j) {
            const int nl = lrow0 + j * ROW_STEP;
            if (nl >= kRegTileN) continue;
            Bs[nl * (kRegTileK + 1) + kc] =
                (col0 + nl < N && k0 + kc < Kdim)
                    ? to_f32(W[(long long)(col0 + nl) * Kdim + k0 + kc])
                    : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int dot = 0; dot < kRegTileK; ++dot) {
            const float w = Bs[tx * (kRegTileK + 1) + dot];
            #pragma unroll
            for (int r = 0; r < TM; ++r)
                acc[r] += As[(ty * TM + r) * kRegTileK + dot] * w;
        }
        __syncthreads();
    }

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

static int reg_kernel_num_sms() {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    }
    return sms;
}

static int pick_reg_kernel_bm(long long M, int N) {
    const long long col_blocks = (N + kRegTileN - 1) / kRegTileN;
    const long long sms = reg_kernel_num_sms();
    auto blocks = [&](int bm) { return col_blocks * ((M + bm - 1) / bm); };
    if (blocks(64) >= 4 * sms) return 64;
    if (blocks(32) >= 2 * sms) return 32;
    return 16;
}

template <typename T, int BM, int TM>
static void launch_reg_kernel_cfg(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    const long long M = (long long)p.B * p.OH * p.OW;
    const dim3 grid((unsigned)((M + BM - 1) / BM), (unsigned)((p.K + kRegTileN - 1) / kRegTileN));
    const dim3 block(BM * kRegTileN / TM);
    if (p.C % kRegTileK == 0) {
        LAUNCH((conv_k4_reg_kernel<T, BM, TM, true>), grid, block, p, in, w, bias, skip, out);
    } else {
        LAUNCH((conv_k4_reg_kernel<T, BM, TM, false>), grid, block, p, in, w, bias, skip, out);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

template <typename T>
void launch_conv_igemm_reg(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
#ifdef CPU_EMULATION
    launch_conv_direct<T>(p, in, w, bias, skip, out);
#else
    const long long M = (long long)p.B * p.OH * p.OW;
    switch (pick_reg_kernel_bm(M, p.K)) {
        case 64: launch_reg_kernel_cfg<T, 64, 8>(p, in, w, bias, skip, out); break;
        case 32: launch_reg_kernel_cfg<T, 32, 8>(p, in, w, bias, skip, out); break;
        default: launch_reg_kernel_cfg<T, 16, 4>(p, in, w, bias, skip, out); break;
    }
#endif
}

template void launch_conv_igemm_reg<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_igemm_reg<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif

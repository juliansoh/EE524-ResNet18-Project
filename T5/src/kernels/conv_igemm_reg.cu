// conv_igemm_reg.cu - T3 K4 register-tiled implicit-GEMM convolution, selected with --conv igemm-reg.
// The input patch is gathered directly from NHWC input; no im2col buffer is materialized.
// Each block stages an A and weight tile in shared memory. Each thread owns one output channel
// and TM output pixels, reusing each weight value across those TM accumulators.
// T5: fp32 layers use conv_igemm_2d_kernel (2-D register tiles, double-buffered) instead; fp16 keeps this kernel.
#include "kernels.h"

#include <type_traits>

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

// 2-D register tiling for fp32 layers. A 16x16 thread block computes a 128 x BN output tile; each thread owns 8 rows x
// BN/16 channels, split into two groups of 4 rows and columns 64 apart so the float4 shared-memory reads are
// conflict-free. Each thread loads its share of the next K tile into registers while the block computes on the other
// shared buffer. ALIGNED (C % 8 == 0, 16-byte-aligned rows): a K tile of 8 stays inside one filter tap, so the share
// is one float4 of input channels and one float4 of weights. Otherwise (the C = 3 stem) every element is decoded and
// loaded on its own, and K past Kdim is zero.
template <int BN, bool ALIGNED>
__global__ void __launch_bounds__(256)
conv_igemm_2d_kernel(ConvParams p, const float* __restrict__ in, const float* __restrict__ W, const float* __restrict__ bias,
                     const float* __restrict__ skip, float* __restrict__ out) {
    constexpr int BM = 128, BK = 8, TN = BN / 16, PAD = 4;
    __shared__ __align__(16) float As[2][BK][BM + PAD];   // transposed: As[k][row]
    __shared__ __align__(16) float Bs[2][BK][BN + PAD];   // transposed: Bs[k][channel]

    const int tid = threadIdx.x;
    const int tx = tid % 16, ty = tid / 16;
    const int N = p.K;
    const int Kdim = p.k * p.k * p.C;
    const long long M = (long long)p.B * p.OH * p.OW;
    const long long row0 = (long long)blockIdx.x * BM;
    const int col0 = blockIdx.y * BN;

    // A loader: thread pair (row, 4-channel half of the K tile)
    const int a_row = tid / 2, a_k = (tid & 1) * 4;
    const long long am = row0 + a_row;
    const bool a_ok = am < M;
    int a_iy0 = 0, a_ix0 = 0;
    long long a_base = 0;
    if (a_ok) {
        const int ox = (int)(am % p.OW);
        const int oy = (int)((am / p.OW) % p.OH);
        const int b = (int)(am / ((long long)p.OW * p.OH));
        a_iy0 = oy * p.s - p.p;
        a_ix0 = ox * p.s - p.p;
        a_base = (long long)b * p.H * p.W * p.C;
    }
    // W loader: thread pair (channel, 4-wide half of the K tile); BN = 64 needs only the first 128 threads
    const int b_n = tid / 2, b_k = (tid & 1) * 4;
    const bool b_ok = b_n < BN && col0 + b_n < N;

    auto load_a = [&](int k0) {
        if constexpr (!ALIGNED) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kk = k0 + a_k + j;
                v[j] = 0.f;
                if (!a_ok || kk >= Kdim) continue;
                const int tap = kk / p.C;
                const int ci = kk - tap * p.C;
                const int kh = tap / p.k, kw = tap - (tap / p.k) * p.k;
                const int iy = a_iy0 + kh, ix = a_ix0 + kw;
                if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                    v[j] = in[a_base + ((long long)iy * p.W + ix) * p.C + ci];
            }
            return make_float4(v[0], v[1], v[2], v[3]);
        }
        const int tap = k0 / p.C;
        const int ci = k0 - tap * p.C + a_k;
        const int kh = tap / p.k, kw = tap - (tap / p.k) * p.k;
        const int iy = a_iy0 + kh, ix = a_ix0 + kw;
        if (a_ok && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
            return *reinterpret_cast<const float4*>(in + a_base + ((long long)iy * p.W + ix) * p.C + ci);
        return make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto load_b = [&](int k0) {
        if constexpr (!ALIGNED) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kk = k0 + b_k + j;
                v[j] = (b_ok && kk < Kdim) ? W[(long long)(col0 + b_n) * Kdim + kk] : 0.f;
            }
            return make_float4(v[0], v[1], v[2], v[3]);
        }
        if (b_ok) return *reinterpret_cast<const float4*>(W + (long long)(col0 + b_n) * Kdim + k0 + b_k);
        return make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto store = [&](int buf, float4 a, float4 b) {
        As[buf][a_k + 0][a_row] = a.x; As[buf][a_k + 1][a_row] = a.y;
        As[buf][a_k + 2][a_row] = a.z; As[buf][a_k + 3][a_row] = a.w;
        if (b_n < BN) {
            Bs[buf][b_k + 0][b_n] = b.x; Bs[buf][b_k + 1][b_n] = b.y;
            Bs[buf][b_k + 2][b_n] = b.z; Bs[buf][b_k + 3][b_n] = b.w;
        }
    };

    float acc[8][TN] = {};
    store(0, load_a(0), load_b(0));
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < Kdim; k0 += BK) {
        const bool has_next = k0 + BK < Kdim;
        float4 na, nb;
        if (has_next) { na = load_a(k0 + BK); nb = load_b(k0 + BK); }
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[cur][k][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[cur][k][64 + ty * 4]);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float b[TN];
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4]);
            b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
            if constexpr (TN == 8) {
                const float4 b1 = *reinterpret_cast<const float4*>(&Bs[cur][k][64 + tx * 4]);
                b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        // the other buffer was last read before the previous barrier, so it can be refilled now
        if (has_next) store(cur ^ 1, na, nb);
        __syncthreads();
        cur ^= 1;
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const long long m = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = col0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n >= N) continue;
            const long long o = m * N + n;
            float v = acc[i][j] + bias[n];
            if (p.epi == Epi::AddRelu) v += skip[o];
            if (p.epi != Epi::None) v = fmaxf(v, 0.0f);
            out[o] = v;
        }
    }
}

template <int BN>
static void launch_igemm_2d_bn(const ConvParams& p, const float* in, const float* w, const float* bias, const float* skip,
                               float* out) {
    const long long M = (long long)p.B * p.OH * p.OW;
    const dim3 grid((unsigned)((M + 127) / 128), (unsigned)((p.K + BN - 1) / BN));
    // the float4 path needs a K tile of 8 inside one tap and 16-byte-aligned rows
    if (p.C % 8 == 0 && ((uintptr_t)in & 15) == 0 && ((uintptr_t)w & 15) == 0)
        LAUNCH((conv_igemm_2d_kernel<BN, true>), grid, dim3(256), p, in, w, bias, skip, out);
    else
        LAUNCH((conv_igemm_2d_kernel<BN, false>), grid, dim3(256), p, in, w, bias, skip, out);
    CUDA_CHECK(cudaGetLastError());
}

static void launch_igemm_2d(const ConvParams& p, const float* in, const float* w, const float* bias, const float* skip,
                            float* out) {
    if (p.K % 128 == 0) launch_igemm_2d_bn<128>(p, in, w, bias, skip, out);
    else launch_igemm_2d_bn<64>(p, in, w, bias, skip, out);
}
#endif

template <typename T>
void launch_conv_igemm_reg(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
#ifdef CPU_EMULATION
    launch_conv_direct<T>(p, in, w, bias, skip, out);
#else
    if constexpr (std::is_same<T, float>::value) {
        launch_igemm_2d(p, in, w, bias, skip, out);
        return;
    }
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

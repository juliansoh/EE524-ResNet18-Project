// FP16 Tensor Core convolution using implicit input-patch gathering.
#include "kernels.h"	//cuda_fp16.h already included by kernels.h
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

// Pack two FP16 bit patterns into one 32-bit MMA operand register.
// The first half occupies the low 16 bits; the second occupies the high 16 bits. (little-endian)

#ifndef CPU_EMULATION
__device__ __host__ __forceinline__ uint32_t pack_half2(const __half2 h2) {	return *reinterpret_cast<const uint32_t *>(&h2);}
__device__ __host__ __forceinline__ float lo_half(uint32_t r) { return __half2float(__ushort_as_half((unsigned short)(r & 0xFFFFu))); }
__device__ __host__ __forceinline__ float hi_half(uint32_t r) { return __half2float(__ushort_as_half((unsigned short)(r >> 16))); }

// Return one value of the implicit [M,K] patch matrix. The flattened K coordinate
// follows the same (kernel row, kernel column, input channel) order as the weights.
__device__ __forceinline__ __half load_patch_value(const ConvParams& p, const __half* in,
                                                    long long m, int kk) {
    const int Kdim = p.k * p.k * p.C;
    if (m >= (long long)p.B * p.OH * p.OW || kk >= Kdim)
        return __float2half_rn(0.0f);

    const int ox = static_cast<int>(m % p.OW);
    const int oy = static_cast<int>((m / p.OW) % p.OH);
    const int b = static_cast<int>(m / ((long long)p.OW * p.OH));
    const int ci = kk % p.C;
    const int tap = kk / p.C;
    const int kh = tap / p.k;
    const int kw = tap - kh * p.k;
    const int iy = oy * p.s + kh - p.p;
    const int ix = ox * p.s + kw - p.p;

    if (iy < 0 || iy >= p.H || ix < 0 || ix >= p.W)
        return __float2half_rn(0.0f);

    const long long i = (((long long)b * p.H + iy) * p.W + ix) * p.C + ci;
    return in[i];
}

// One warp computes one 16-row by 8-channel output tile using the Turing-compatible
// FP16-input, FP32-accumulator MMA instruction. Four warps form a block, each handling
// an independent output tile. Input patches are gathered on demand, so no im2col buffer
// or shared-memory staging allocation is required.
__global__ void conv_tensor_fp16_kernel(ConvParams p, const __half* __restrict__ in,
                                        const __half* __restrict__ w, const __half* __restrict__ bias,
                                        const __half* __restrict__ skip, __half* __restrict__ out) {
    constexpr int kMmaM = 16;
    constexpr int kMmaN = 8;
    constexpr int kMmaK = 8;
    constexpr int kWarpsPerBlock = 4;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int N = p.K;
    const int Kdim = p.k * p.k * p.C;
    const long long M = (long long)p.B * p.OH * p.OW;

    // Blocks tile output rows in groups of four warps; blockIdx.y tiles channels.
    const long long row0 = (long long)blockIdx.x * (kWarpsPerBlock * kMmaM) + warp * kMmaM;
    const int col0 = blockIdx.y * kMmaN;

    // PTX m16n8k8 fragment layout:
    //   lane / 4 selects one of 8 row groups (and one output-channel column for B);
    //   lane % 4 selects a pair of adjacent K values for A and B.
    // A uses two packed registers, for rows r and r+8. B uses one packed register.
    const int row_group = lane >> 2;
    const int pair = (lane & 3) * 2;
    const int m0 = static_cast<int>(row0 + row_group);
    const int n = col0 + row_group;
    const long long weight_row = (long long)n * Kdim;

    // Each lane owns four FP32 accumulator values:
    // (row_group, 2*(lane%4) + {0,1}) and
    // (row_group+8, 2*(lane%4) + {0,1}).
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k0 = 0; k0 < Kdim; k0 += kMmaK) {
        const int ka0 = k0 + pair;
        const int ka1 = ka0 + 1;

        // Pack two adjacent K elements for each of the two A rows owned by this lane.
        // Out-of-range rows/channels and the final incomplete K tile are zero-padded.
        const __half a00 = (m0 < M) ? load_patch_value(p, in, m0, ka0) : __float2half_rn(0.0f);
        const __half a01 = (m0 < M) ? load_patch_value(p, in, m0, ka1) : __float2half_rn(0.0f);
        const __half a10 = (m0 + 8 < M) ? load_patch_value(p, in, m0 + 8, ka0) : __float2half_rn(0.0f);
        const __half a11 = (m0 + 8 < M) ? load_patch_value(p, in, m0 + 8, ka1) : __float2half_rn(0.0f);
        const uint32_t a0 = pack_half2(__halves2half2(a00, a01));
        const uint32_t a1 = pack_half2(__halves2half2(a10, a11));

        // B is logically [K,N] column-major, matching the engine's stored W[N,K]:
        // lane's row group chooses the output channel, and each lane loads two K values.
        const __half b0h = (n < N && ka0 < Kdim) ? w[weight_row + ka0] : __float2half_rn(0.0f);
        const __half b1h = (n < N && ka1 < Kdim) ? w[weight_row + ka1] : __float2half_rn(0.0f);
        const uint32_t b0 = pack_half2(__halves2half2(b0h, b1h));

        // All 32 lanes execute each MMA instruction, including lanes for padded edges.
        // The instruction computes D = A(16x8) * B(8x8) + C(16x8).
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(b0));
    }

    // Map accumulator registers back to their output coordinates, then apply the
    // layer-specific fused epilogue: bias, optional residual, and optional ReLU.
    const int col_pair = (lane & 3) * 2;
    const int rows[4] = {m0, m0, m0 + 8, m0 + 8};
    const int cols[4] = {col0 + col_pair, col0 + col_pair + 1,
                         col0 + col_pair, col0 + col_pair + 1};
    const float accumulators[4] = {d0, d1, d2, d3};

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = rows[i];
        const int col = cols[i];
        if (row >= M || col >= N) continue;

        const long long index = (long long)row * N + col;
        float value = accumulators[i] + __half2float(bias[col]);
        if (p.epi == Epi::AddRelu) value += __half2float(skip[index]);
        if (p.epi != Epi::None) value = fmaxf(value, 0.0f);
        out[index] = __float2half_rn(value);
    }
}

// XOR swizzle for a [rows][4] table of 16-byte (8-half) K chunks:
//   - Store: 8 consecutive threads write 2 rows x 4 chunks = 32 distinct banks (0 conflicts).
//   - MMA load: 32 lanes read 8 consecutive rows (same chunk) x 4 half2 words = 32 distinct banks (0 conflicts).
__device__ __forceinline__ int swz4(int row, int chunk) {
    return row * 4 + (chunk ^ ((row >> 1) & 3));
}

// Each warp computes multiple 16x8 MMA tiles, reusing staged A and W values for more output work.
// W[N,K] has the same layout as column-major B[K,N]. BK stays at 32.
template <int BM, int BN, int WARPS_M, int WARPS_N, bool ALIGNED_GATHER, bool DOUBLE_BUF = false>
__global__ void conv_tensor_staged_fp16_kernel(ConvParams p, const __half* __restrict__ in,
                                               const __half* __restrict__ w, const __half* __restrict__ bias,
                                               const __half* __restrict__ skip, __half* __restrict__ out) {
    constexpr int BK = 32;
    constexpr int warp_rows = BM / WARPS_M, warp_cols = BN / WARPS_N;
    constexpr int row_tiles = warp_rows / 16, col_tiles = warp_cols / 8;
    static_assert(BM % (WARPS_M * 16) == 0 && BN % (WARPS_N * 8) == 0,
                  "output tile must fit the warp grid");
    static_assert(!DOUBLE_BUF || ALIGNED_GATHER, "double buffering requires ALIGNED_GATHER");
    constexpr int threads = WARPS_M * WARPS_N * 32;
    constexpr int BUFS = DOUBLE_BUF ? 2 : 1;
    // Swizzled [BM][4] and [BN][4] tables of uint4 (each uint4 holds one 8-half K chunk).
    __shared__ uint4 a_tile[BUFS][BM * 4];
    __shared__ uint4 w_tile[BUFS][BN * 4];
    // Per output row: top-left input coordinate of its window and the batch offset, computed once per block so the
    // gathers below need no 64-bit div/mod.
    __shared__ int input_y[BM];
    __shared__ int input_x[BM];
    __shared__ long long input_batch[BM];
    // Generic gather only: (dy, dx, ci) of each K column of the current K tile; dy = kNoTap marks K padding.
    constexpr int kNoTap = 1 << 20;
    [[maybe_unused]] __shared__ int k_dy[ALIGNED_GATHER ? 1 : BK];
    [[maybe_unused]] __shared__ int k_dx[ALIGNED_GATHER ? 1 : BK];
    [[maybe_unused]] __shared__ int k_ci[ALIGNED_GATHER ? 1 : BK];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long M = (long long)p.B * p.OH * p.OW;
    const int N = p.K;
    const int Kdim = p.k * p.k * p.C;
    const long long block_row = (long long)blockIdx.x * BM;
    const int block_col = blockIdx.y * BN;
    const int warp_row = (warp / WARPS_N) * warp_rows;
    const int warp_col = (warp % WARPS_N) * warp_cols;
    const int group = lane >> 2;
    const int pair_idx = lane & 3;
    const int pair = pair_idx * 2;
    const bool w_vec = Kdim % 8 == 0 && (reinterpret_cast<uintptr_t>(w) & 15) == 0;

    for (int r = tid; r < BM; r += threads) {
        const long long m = block_row + r;
        if (m < M) {
            const int ox = static_cast<int>(m % p.OW);
            const int oy = static_cast<int>((m / p.OW) % p.OH);
            const int b = static_cast<int>(m / ((long long)p.OW * p.OH));
            input_y[r] = oy * p.s - p.p;
            input_x[r] = ox * p.s - p.p;
            input_batch[r] = (long long)b * p.H * p.W * p.C;
        } else {
            input_y[r] = -kNoTap;   // with input_x, pushes every tap of a row past M out of bounds
            input_x[r] = -kNoTap;
            input_batch[r] = 0;
        }
    }
    __syncthreads();
    // Generic gather of A[row][kk] for the current K tile, from the row and K tables.
    [[maybe_unused]] auto gather = [&](int row, int kk) -> __half {
        const int iy = input_y[row] + k_dy[kk];
        const int ix = input_x[row] + k_dx[kk];
        if (iy < 0 || iy >= p.H || ix < 0 || ix >= p.W) return __float2half_rn(0.0f);
        return in[input_batch[row] + ((long long)iy * p.W + ix) * p.C + k_ci[kk]];
    };

    // Each warp holds one FP32 accumulator fragment per 16x8 output tile.
    float accum[row_tiles][col_tiles][4] = {};

    auto run_mma = [&](int buf) {
        const __half2* a_h2 = reinterpret_cast<const __half2*>(a_tile[buf]);
        const __half2* w_h2 = reinterpret_cast<const __half2*>(w_tile[buf]);
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            // Load each B fragment once and reuse it across all row_tiles.
            uint32_t b_frag[col_tiles];
            #pragma unroll
            for (int ct = 0; ct < col_tiles; ++ct) {
                const int channel = warp_col + ct * 8 + group;
                b_frag[ct] = pack_half2(w_h2[swz4(channel, chunk) * 4 + pair_idx]);
            }
            #pragma unroll
            for (int rt = 0; rt < row_tiles; ++rt) {
                const int row = warp_row + rt * 16 + group;
                const uint32_t a0 = pack_half2(a_h2[swz4(row, chunk) * 4 + pair_idx]);
                const uint32_t a1 = pack_half2(a_h2[swz4(row + 8, chunk) * 4 + pair_idx]);
                #pragma unroll
                for (int ct = 0; ct < col_tiles; ++ct) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[rt][ct][0]), "+f"(accum[rt][ct][1]),
                          "+f"(accum[rt][ct][2]), "+f"(accum[rt][ct][3])
                        : "r"(a0), "r"(a1), "r"(b_frag[ct]));
                }
            }
        }
    };

    if constexpr (DOUBLE_BUF) {
        constexpr int A_IT = (BM * 4 + threads - 1) / threads;
        constexpr int B_IT = (BN * 4 + threads - 1) / threads;
        int channel0 = 0, filter_y = 0, filter_x = 0;
        auto load_tiles = [&](int k0, int ch0, int fy, int fx, uint4 (&ra)[A_IT], uint4 (&rb)[B_IT]) {
            #pragma unroll
            for (int i = 0; i < A_IT; ++i) {
                const int v = tid + i * threads;
                if (v < BM * 4) {
                    const int row = v >> 2;
                    const int chunk = v & 3;
                    const int iy = input_y[row] + fy;
                    const int ix = input_x[row] + fx;
                    ra[i] = (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                        ? *reinterpret_cast<const uint4*>(
                              in + input_batch[row] + ((long long)iy * p.W + ix) * p.C + ch0 + chunk * 8)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (int i = 0; i < B_IT; ++i) {
                const int v = tid + i * threads;
                if (v < BN * 4) {
                    const int col = v >> 2;
                    const int chunk = v & 3;
                    const int n = block_col + col;
                    rb[i] = (n < N)
                        ? *reinterpret_cast<const uint4*>(w + (long long)n * Kdim + k0 + chunk * 8)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto store_tiles = [&](int buf, const uint4 (&ra)[A_IT], const uint4 (&rb)[B_IT]) {
            #pragma unroll
            for (int i = 0; i < A_IT; ++i) {
                const int v = tid + i * threads;
                if (v < BM * 4) a_tile[buf][swz4(v >> 2, v & 3)] = ra[i];
            }
            #pragma unroll
            for (int i = 0; i < B_IT; ++i) {
                const int v = tid + i * threads;
                if (v < BN * 4) w_tile[buf][swz4(v >> 2, v & 3)] = rb[i];
            }
        };

        uint4 na[A_IT], nb[B_IT];
        load_tiles(0, 0, 0, 0, na, nb);
        store_tiles(0, na, nb);
        __syncthreads();
        int cur = 0;
        for (int k0 = 0; k0 < Kdim; k0 += BK) {
            const bool has_next = k0 + BK < Kdim;
            if (has_next) {
                channel0 += BK;
                if (channel0 == p.C) {
                    channel0 = 0;
                    if (++filter_x == p.k) {
                        filter_x = 0;
                        ++filter_y;
                    }
                }
                load_tiles(k0 + BK, channel0, filter_y, filter_x, na, nb);
            }
            run_mma(cur);
            if (has_next) {
                // the other buffer was last read before the previous barrier, so refilling it now is race-free
                store_tiles(cur ^ 1, na, nb);
                __syncthreads();
                cur ^= 1;
            }
        }
    } else {
        [[maybe_unused]] int channel0 = 0, filter_y = 0, filter_x = 0;
        for (int k0 = 0; k0 < Kdim; k0 += BK) {
            if constexpr (!ALIGNED_GATHER) {
                // The previous iteration ended with a barrier, so no thread still reads the old K table.
                if (tid < BK) {
                    const int kk = k0 + tid;
                    if (kk < Kdim) {
                        const int tap = kk / p.C;
                        k_ci[tid] = kk - tap * p.C;
                        k_dy[tid] = tap / p.k;
                        k_dx[tid] = tap - (tap / p.k) * p.k;
                    } else {
                        k_dy[tid] = kNoTap;
                        k_dx[tid] = 0;
                        k_ci[tid] = 0;
                    }
                }
                __syncthreads();
            }
            // Four consecutive lanes load the 4 chunks (64 contiguous bytes = 2 full sectors) of the same row/col.
            if constexpr (ALIGNED_GATHER) {
                for (int v = tid; v < BM * 4; v += threads) {
                    const int row = v >> 2;
                    const int chunk = v & 3;
                    const int iy = input_y[row] + filter_y;
                    const int ix = input_x[row] + filter_x;
                    uint4 value = make_uint4(0u, 0u, 0u, 0u);
                    if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                        value = *reinterpret_cast<const uint4*>(
                            in + input_batch[row] + ((long long)iy * p.W + ix) * p.C + channel0 + chunk * 8);
                    a_tile[0][swz4(row, chunk)] = value;
                }
            } else {
                for (int v = tid; v < BM * 4; v += threads) {
                    const int row = v >> 2;
                    const int chunk = v & 3;
                    uint4 value;
                    __half* dst = reinterpret_cast<__half*>(&value);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = gather(row, chunk * 8 + j);
                    a_tile[0][swz4(row, chunk)] = value;
                }
            }
            if (w_vec) {
                for (int v = tid; v < BN * 4; v += threads) {
                    const int col = v >> 2;
                    const int chunk = v & 3;
                    const int kc = k0 + chunk * 8;
                    const int n = block_col + col;
                    uint4 value = make_uint4(0u, 0u, 0u, 0u);
                    if (n < N && kc < Kdim) value = *reinterpret_cast<const uint4*>(w + (long long)n * Kdim + kc);
                    w_tile[0][swz4(col, chunk)] = value;
                }
            } else {
                for (int v = tid; v < BN * 4; v += threads) {
                    const int col = v >> 2;
                    const int chunk = v & 3;
                    const int kc = k0 + chunk * 8;
                    const int n = block_col + col;
                    uint4 value;
                    __half* dst = reinterpret_cast<__half*>(&value);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        dst[j] = (n < N && kc + j < Kdim) ? w[(long long)n * Kdim + kc + j] : __float2half_rn(0.0f);
                    w_tile[0][swz4(col, chunk)] = value;
                }
            }
            __syncthreads();
            run_mma(0);
            __syncthreads();
            if constexpr (ALIGNED_GATHER) {
                channel0 += BK;
                if (channel0 == p.C) {
                    channel0 = 0;
                    if (++filter_x == p.k) {
                        filter_x = 0;
                        ++filter_y;
                    }
                }
            }
        }
    }

    // Write each lane's four MMA results per 16x8 tile as two half2 pairs when aligned.
    const bool vec_out = (N & 1) == 0 && (reinterpret_cast<uintptr_t>(out) & 3) == 0 &&
                         (reinterpret_cast<uintptr_t>(bias) & 3) == 0 &&
                         (!skip || (reinterpret_cast<uintptr_t>(skip) & 3) == 0);
    #pragma unroll
    for (int rt = 0; rt < row_tiles; ++rt) {
        const long long r0 = block_row + warp_row + rt * 16 + group;
        const long long r1 = r0 + 8;
        #pragma unroll
        for (int ct = 0; ct < col_tiles; ++ct) {
            const int col = block_col + warp_col + ct * 8 + pair;
            if (col >= N) continue;
            if (vec_out && col + 1 < N) {
                const __half2 bh = *reinterpret_cast<const __half2*>(bias + col);
                const float2 bf = __half22float2(bh);
                auto store_pair = [&](long long row, float v0, float v1) {
                    if (row >= M) return;
                    const long long index = row * N + col;
                    v0 += bf.x;
                    v1 += bf.y;
                    if (p.epi == Epi::AddRelu) {
                        const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(skip + index));
                        v0 += sf.x;
                        v1 += sf.y;
                    }
                    if (p.epi != Epi::None) {
                        v0 = fmaxf(v0, 0.0f);
                        v1 = fmaxf(v1, 0.0f);
                    }
                    *reinterpret_cast<__half2*>(out + index) = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
                };
                store_pair(r0, accum[rt][ct][0], accum[rt][ct][1]);
                store_pair(r1, accum[rt][ct][2], accum[rt][ct][3]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const long long row = (i < 2) ? r0 : r1;
                    const int c = col + (i & 1);
                    if (row < M && c < N) {
                        const long long index = row * N + c;
                        float value = accum[rt][ct][i] + __half2float(bias[c]);
                        if (p.epi == Epi::AddRelu) value += __half2float(skip[index]);
                        if (p.epi != Epi::None) value = fmaxf(value, 0.0f);
                        out[index] = __float2half_rn(value);
                    }
                }
            }
        }
    }
}
#endif

#ifndef CPU_EMULATION
template <int BM, int BN, int WARPS_M, int WARPS_N, bool DOUBLE_BUF = false>
void launch_staged(const ConvParams& p, const __half* in, const __half* w, const __half* bias, const __half* skip, __half* out) {
    const long long M = (long long)p.B * p.OH * p.OW;
    const dim3 block(WARPS_M * WARPS_N * 32);
    const dim3 grid(static_cast<unsigned>((M + BM - 1) / BM), static_cast<unsigned>((p.K + BN - 1) / BN));
    const bool aligned = p.C > 0 && p.C % 32 == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0 &&
                         (reinterpret_cast<uintptr_t>(w) & 15) == 0;
    if (aligned)
        LAUNCH((conv_tensor_staged_fp16_kernel<BM, BN, WARPS_M, WARPS_N, true, DOUBLE_BUF>), grid, block, p, in, w, bias, skip, out);
    else
        LAUNCH((conv_tensor_staged_fp16_kernel<BM, BN, WARPS_M, WARPS_N, false, false>), grid, block, p, in, w, bias, skip, out);
}

// Tile configurations: BM x BN output tile, WARPS_M x WARPS_N warps, optional shared-memory double buffering.
// TENSOR_TILE_CONFIG=<index> forces one configuration for every conv (measurement override).
using StagedLauncher = void (*)(const ConvParams&, const __half*, const __half*, const __half*, const __half*, __half*);
constexpr StagedLauncher kTileConfigs[] = {
    launch_staged<128, 128, 4, 4, false>,   // 0: T4 default for K > 64, 32x32 per warp
    launch_staged<128, 64, 4, 2, false>,    // 1: T4 default for K <= 64, 32x32 per warp
    launch_staged<64, 128, 1, 4, false>,    // 2: 64x32 per warp (best for 64->128, 128->128, 128->256)
    launch_staged<256, 64, 4, 2, false>,    // 3: 64x32 per warp (best for C = 3 stem)
    launch_staged<64, 128, 2, 4, true>,     // 4: double-buffered 32x32 per warp (best for 1x1 and C >= 256)
    launch_staged<128, 64, 4, 2, true>,     // 5: double-buffered 32x32 per warp (best for 64->64 3x3)
};
constexpr int kNumTileConfigs = sizeof(kTileConfigs) / sizeof(kTileConfigs[0]);

// Fastest measured configuration per shape class on sm_75 (RTX 2080, fp16, batch 128).
int tile_config_for(const ConvParams& p) {
    static const char* forced = std::getenv("TENSOR_TILE_CONFIG");
    if (forced) {
        int i = std::atoi(forced);
        return (i >= 0 && i < kNumTileConfigs) ? i : 0;
    }
    if (p.C % 32 != 0) return 3;
    if (p.k == 1) return 4;
    if (p.K <= 64) return 5;
    if (p.C >= 256 && p.K >= 256) return 4;
    return 2;
}
// Fused normalize + 7x7/s2 stem conv (3->64, ReLU) + 3x3/s2 maxpool (112->56) for the fp16 tensor path.
// Each block owns a 7x7 maxpool tile (8x8 tiles cover 56x56 with no partial edges). It stages the 35x35x3 RGB patch
// once into shared memory (normalizing on the fly from uint8), computes the 15x15 = 225 stem pixels with mma.sync
// (BM=256, BN=64, 4x2 warps), writes them into the same shared union, and reduces the 7x7 maxpool outputs to pool_out.
// When stem_dump is non-null (--dump), each tile also writes its non-overlapping 14x14 stem pixels to stem_dump.
__global__ void __launch_bounds__(256, 2)
stem_conv_maxpool_fp16_kernel(const uint8_t* __restrict__ img, NormParams np,
                              const __half* __restrict__ w, const __half* __restrict__ bias,
                              __half* __restrict__ stem_dump, __half* __restrict__ pool_out) {
    constexpr int BM = 256, BN = 64, BK = 32;
    constexpr int WARPS_M = 4, WARPS_N = 2, threads = WARPS_M * WARPS_N * 32;
    constexpr int row_tiles = (BM / WARPS_M) / 16;   // 4
    constexpr int col_tiles = (BN / WARPS_N) / 8;    // 4
    constexpr int Kdim = 7 * 7 * 3;                  // 147

    union Shared {
        struct {
            uint4 a_tile[BM * 4];          // 16,384 B
            uint4 w_tile[BN * 4];          //  4,096 B
            __half in_patch[35 * 35 * 3];  //  7,350 B
            int16_t k_off[160];            //    320 B (precomputed offset in in_patch per k, -1 if >= Kdim)
            int16_t row_base[256];         //    512 B (precomputed base offset in in_patch per stem row)
        } conv;
        uint4 stem[15 * 15 * 8];           // 28,800 B (225 pixels x 64 halves)
    };
    __shared__ Shared smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tx = blockIdx.x;   // 0..7
    const int ty = blockIdx.y;   // 0..7
    const int b = blockIdx.z;    // 0..B-1
    const int sy0 = ty * 14 - 1;
    const int sx0 = tx * 14 - 1;
    const int iy0 = 2 * sy0 - 3;
    const int ix0 = 2 * sx0 - 3;

    // 1. Load and normalize the 35x35x3 input patch once from uint8 global memory, and fill the small lookup tables.
    const uint8_t* img_b = img + (long long)b * (224 * 224 * 3);
    for (int idx = tid; idx < 35 * 35 * 3; idx += threads) {
        const int c = idx % 3;
        const int px = idx / 3;
        const int ly = px / 35;
        const int lx = px - ly * 35;
        const int iy = iy0 + ly;
        const int ix = ix0 + lx;
        __half h = __float2half_rn(0.0f);
        if (iy >= 0 && iy < 224 && ix >= 0 && ix < 224) {
            const float mean = (c == 0) ? np.mean[0] : (c == 1 ? np.mean[1] : np.mean[2]);
            const float stdv = (c == 0) ? np.std[0] : (c == 1 ? np.std[1] : np.std[2]);
            const float v = (float)img_b[(iy * 224 + ix) * 3 + c] * (1.0f / 255.0f);
            h = __float2half_rn((v - mean) / stdv);
        }
        smem.conv.in_patch[idx] = h;
    }
    if (tid < 160) {
        if (tid < Kdim) {
            const int tap = tid / 3;
            const int ci = tid - tap * 3;
            const int kh = tap / 7;
            const int kw = tap - kh * 7;
            smem.conv.k_off[tid] = (int16_t)((kh * 35 + kw) * 3 + ci);
        } else {
            smem.conv.k_off[tid] = -1;
        }
    }
    if (tid < 225) {
        const int lsy = tid / 15;
        const int lsx = tid - lsy * 15;
        smem.conv.row_base[tid] = (int16_t)((2 * lsy * 35 + 2 * lsx) * 3);
    } else {
        smem.conv.row_base[tid] = -1;
    }
    __syncthreads();

    // 2. Compute the 15x15 = 225 stem pixels x 64 channels via mma.sync from smem.conv.in_patch.
    const int warp_row = (warp / WARPS_N) * 64;
    const int warp_col = (warp % WARPS_N) * 32;
    const int group = lane >> 2;
    const int pair_idx = lane & 3;
    const int pair = pair_idx * 2;
    float accum[row_tiles][col_tiles][4] = {};
    const __half2* a_h2 = reinterpret_cast<const __half2*>(smem.conv.a_tile);
    const __half2* w_h2 = reinterpret_cast<const __half2*>(smem.conv.w_tile);

    for (int k0 = 0; k0 < Kdim; k0 += BK) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int v = tid + it * threads;   // 0..1023 -> 256 rows x 4 chunks
            const int row = v >> 2;
            const int chunk = v & 3;
            const int rbase = smem.conv.row_base[row];
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (rbase >= 0) {
                __half* dst = reinterpret_cast<__half*>(&val);
                const int kbase = k0 + chunk * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int koff = smem.conv.k_off[kbase + j];
                    dst[j] = (koff >= 0) ? smem.conv.in_patch[rbase + koff] : __float2half_rn(0.0f);
                }
            }
            smem.conv.a_tile[swz4(row, chunk)] = val;
        }
        {
            const int col = tid >> 2;      // 0..63
            const int chunk = tid & 3;     // 0..3
            const int kc = k0 + chunk * 8;
            uint4 val;
            __half* dst = reinterpret_cast<__half*>(&val);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                dst[j] = (kc + j < Kdim) ? w[col * Kdim + kc + j] : __float2half_rn(0.0f);
            smem.conv.w_tile[swz4(col, chunk)] = val;
        }
        __syncthreads();

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint32_t b_frag[col_tiles];
            #pragma unroll
            for (int ct = 0; ct < col_tiles; ++ct) {
                const int channel = warp_col + ct * 8 + group;
                b_frag[ct] = pack_half2(w_h2[swz4(channel, chunk) * 4 + pair_idx]);
            }
            #pragma unroll
            for (int rt = 0; rt < row_tiles; ++rt) {
                const int row = warp_row + rt * 16 + group;
                const uint32_t a0 = pack_half2(a_h2[swz4(row, chunk) * 4 + pair_idx]);
                const uint32_t a1 = pack_half2(a_h2[swz4(row + 8, chunk) * 4 + pair_idx]);
                #pragma unroll
                for (int ct = 0; ct < col_tiles; ++ct) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[rt][ct][0]), "+f"(accum[rt][ct][1]),
                          "+f"(accum[rt][ct][2]), "+f"(accum[rt][ct][3])
                        : "r"(a0), "r"(a1), "r"(b_frag[ct]));
                }
            }
        }
        __syncthreads();
    }

    // 3. Stage the ReLU-ed stem outputs into the shared union; border rows outside [0, 112) get -inf for maxpool.
    __half2* stem_h2 = reinterpret_cast<__half2*>(smem.stem);
    const __half2 neg_inf2 = __halves2half2(__float2half_rn(-INFINITY), __float2half_rn(-INFINITY));
    #pragma unroll
    for (int rt = 0; rt < row_tiles; ++rt) {
        const int r0 = warp_row + rt * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ct = 0; ct < col_tiles; ++ct) {
            const int col = warp_col + ct * 8 + pair;
            const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(bias + col));
            auto emit = [&](int row, float v0, float v1) {
                if (row >= 225) return;
                const int lsy = row / 15;
                const int lsx = row - lsy * 15;
                const int sy = sy0 + lsy;
                const int sx = sx0 + lsx;
                if (sy >= 0 && sy < 112 && sx >= 0 && sx < 112) {
                    const __half2 h2 = __halves2half2(__float2half_rn(fmaxf(v0 + bf.x, 0.0f)),
                                                      __float2half_rn(fmaxf(v1 + bf.y, 0.0f)));
                    stem_h2[row * 32 + (col >> 1)] = h2;
                    if (stem_dump && lsy >= 1 && lsx >= 1) {
                        const long long idx = (((long long)b * 112 + sy) * 112 + sx) * 64 + col;
                        *reinterpret_cast<__half2*>(stem_dump + idx) = h2;
                    }
                } else {
                    stem_h2[row * 32 + (col >> 1)] = neg_inf2;
                }
            };
            emit(r0, accum[rt][ct][0], accum[rt][ct][1]);
            emit(r1, accum[rt][ct][2], accum[rt][ct][3]);
        }
    }
    __syncthreads();

    // 4. Reduce the 7x7 maxpool tile (3x3/s2/p1) over smem.stem and store pool_out with uint4 writes.
    uint4* pool_u4 = reinterpret_cast<uint4*>(pool_out);
    for (int idx = tid; idx < 49 * 8; idx += threads) {
        const int cv = idx & 7;
        const int p = idx >> 3;
        const int ly = p / 7;
        const int lx = p - ly * 7;
        float m[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) m[v] = -INFINITY;
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const uint4 q = smem.stem[((2 * ly + kh) * 15 + (2 * lx + kw)) * 8 + cv];
                const __half* h = reinterpret_cast<const __half*>(&q);
                #pragma unroll
                for (int v = 0; v < 8; ++v) m[v] = fmaxf(m[v], __half2float(h[v]));
            }
        }
        uint4 out_q;
        __half* dst = reinterpret_cast<__half*>(&out_q);
        #pragma unroll
        for (int v = 0; v < 8; ++v) dst[v] = __float2half_rn(m[v]);
        const int py = ty * 7 + ly;
        const int px = tx * 7 + lx;
        pool_u4[(((long long)b * 56 + py) * 56 + px) * 8 + cv] = out_q;
    }
}

static void check_sm75_once() {
    static bool checked = false;
    if (checked) return;
    int device = 0, major = 0, minor = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    if (major < 7 || (major == 7 && minor < 5))
        throw std::runtime_error("--conv tensor requires a GPU with compute capability 7.5 or newer");
    checked = true;
}
#endif

// Host launcher. Tensor Core execution here is deliberately restricted to FP16 storage:
// FP32 mode must not silently round its inputs and weights to half precision.
template <typename T>
void launch_conv_tensor(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    if constexpr (!std::is_same<T, half>::value) {
        throw std::runtime_error("--conv tensor requires --precision fp16");
    } else {
#ifdef CPU_EMULATION
        // CPU emulation cannot execute warp MMA; use the direct kernel for functional testing.
        launch_conv_direct<T>(p, in, w, bias, skip, out);
#else
        check_sm75_once();
        kTileConfigs[tile_config_for(p)](p, reinterpret_cast<const __half*>(in), reinterpret_cast<const __half*>(w),
                                          reinterpret_cast<const __half*>(bias), reinterpret_cast<const __half*>(skip),
                                          reinterpret_cast<__half*>(out));
        CUDA_CHECK(cudaGetLastError());
#endif
    }
}

template <typename T>
bool launch_stem_maxpool_tensor(const uint8_t* img, NormParams np, const ConvParams& cp, const PoolParams& pp,
                                const T* w, const T* bias, T* stem_dump, T* pool_out) {
#ifdef CPU_EMULATION
    (void)img; (void)np; (void)cp; (void)pp; (void)w; (void)bias; (void)stem_dump; (void)pool_out;
    return false;
#else
    if constexpr (!std::is_same<T, half>::value) {
        (void)img; (void)np; (void)cp; (void)pp; (void)w; (void)bias; (void)stem_dump; (void)pool_out;
        return false;
    } else {
        check_sm75_once();
        if (cp.k != 7 || cp.s != 2 || cp.p != 3 || cp.C != 3 || cp.K != 64 || cp.H != 224 || cp.W != 224 ||
            cp.OH != 112 || cp.OW != 112 || cp.epi != Epi::Relu)
            return false;
        if (pp.k != 3 || pp.s != 2 || pp.p != 1 || pp.C != 64 || pp.OH != 56 || pp.OW != 56)
            return false;
        if ((reinterpret_cast<uintptr_t>(pool_out) & 15) != 0 || (reinterpret_cast<uintptr_t>(bias) & 3) != 0 ||
            (stem_dump && (reinterpret_cast<uintptr_t>(stem_dump) & 3) != 0))
            return false;
        LAUNCH(stem_conv_maxpool_fp16_kernel, dim3(8, 8, (unsigned)cp.B), dim3(256), img, np,
               reinterpret_cast<const __half*>(w), reinterpret_cast<const __half*>(bias),
               reinterpret_cast<__half*>(stem_dump), reinterpret_cast<__half*>(pool_out));
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#endif
}

template void launch_conv_tensor<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
template bool launch_stem_maxpool_tensor<float>(const uint8_t*, NormParams, const ConvParams&, const PoolParams&,
                                                const float*, const float*, float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_tensor<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
template bool launch_stem_maxpool_tensor<half>(const uint8_t*, NormParams, const ConvParams&, const PoolParams&,
                                               const half*, const half*, half*, half*);
#endif

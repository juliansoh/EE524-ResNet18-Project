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

// Four warps form a 2x2 grid over a BM x BN output tile. Each warp computes
// multiple 16x8 MMA tiles, reusing staged A and W values for more output work.
// W[N,K] has the same layout as column-major B[K,N]. BK stays at 32 so this
// experiment changes output-tile reuse without also changing the K tile.
template <int BM, int BN, int WARPS_M, int WARPS_N, bool ALIGNED_GATHER>
__global__ void conv_tensor_staged_fp16_kernel(ConvParams p, const __half* __restrict__ in,
                                               const __half* __restrict__ w, const __half* __restrict__ bias,
                                               const __half* __restrict__ skip, __half* __restrict__ out) {
    // Keep reduction chunks at 32 values: doubling BK was tested but did not
    // beat the extra shared-memory footprint and per-iteration work.
    constexpr int BK = 32;
    constexpr int warp_rows = BM / WARPS_M, warp_cols = BN / WARPS_N;
    constexpr int row_tiles = warp_rows / 16, col_tiles = warp_cols / 8;
    static_assert(BM % (WARPS_M * 16) == 0 && BN % (WARPS_N * 8) == 0,
                  "output tile must fit the warp grid");
    constexpr int threads = WARPS_M * WARPS_N * 32;
    // The former row-major [BM][BK] and padded [BM][BK+1] layouts are retained
    // here as comments for comparison. Epoch 3 showed severe shared-load bank
    // conflicts, and a one-element pad did not remove them.
    // __shared__ __half a_tile[BM][BK];
    // __shared__ __half w_tile[BN][BK];
    // __shared__ __half a_tile_padded[BM][BK + 1];
    // __shared__ __half w_tile_padded[BN][BK + 1];
    // Pair-pack aligned-gather and 128x128 tiles. Generic 128x64 kernels retain
    // scalar-half staging because pair-packed staging conflicts on that warp grid.
    constexpr bool PAIR_PACKED = ALIGNED_GATHER || BN > 64;
    using SharedElement = std::conditional_t<PAIR_PACKED, __half2, __half>;
    constexpr int shared_elements_per_row = PAIR_PACKED ? 4 : 8;
    // Each (8-wide K chunk, row) is 16 contiguous bytes, so both tiles can also be filled with uint4 stores.
    __shared__ __align__(16) SharedElement a_tile[(BK / 8) * BM * shared_elements_per_row];
    __shared__ __align__(16) SharedElement w_tile[(BK / 8) * BN * shared_elements_per_row];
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
    const int pair = (lane & 3) * 2;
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
        // All threads cooperate to fill both shared tiles. Invalid M, N, K and
        // convolution-padding coordinates become zero instead of being read.
        if constexpr (ALIGNED_GATHER) {
            // Since C is divisible by BK, a K tile never crosses a filter tap, and every 8-channel chunk is 16
            // contiguous, 16-byte-aligned bytes of one input pixel: one uint4 load and store per (row, chunk).
            // Consecutive threads take consecutive rows, so the shared coordinate reads do not conflict.
            for (int v = tid; v < BM * BK / 8; v += threads) {
                const int row = v % BM;
                const int chunk = v / BM;
                const int iy = input_y[row] + filter_y;
                const int ix = input_x[row] + filter_x;
                uint4 value = make_uint4(0u, 0u, 0u, 0u);
                if (block_row + row < M && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                    value = *reinterpret_cast<const uint4*>(
                        in + input_batch[row] + ((long long)iy * p.W + ix) * p.C + channel0 + chunk * 8);
                reinterpret_cast<uint4*>(a_tile)[v] = value;
            }
        } else if constexpr (PAIR_PACKED) {
            // Larger generic tiles keep the faster pair-packed representation;
            // the 128x64 generic fallback below remains scalar to avoid conflicts.
            for (int i = tid; i < BM * BK / 2; i += threads) {
                const int half_index = i * 2;
                const int row_chunk = half_index / 8;
                const int row = row_chunk % BM;
                const int kk = (row_chunk / BM) * 8 + (half_index & 7);
                a_tile[i] = __halves2half2(gather(row, kk), gather(row, kk + 1));
            }
        } else {
            // Original general gather is retained as the fallback: it handles
            // the 7x7 stem, 1x1 convolutions, and non-aligned channel counts.
            // Its scalar-half shared layout also avoids the conflicts introduced
            // by pair-packed stores in the non-specialized 128x64 kernel.
            for (int i = tid; i < BM * BK; i += threads) {
                const int row_chunk = i / 8;
                const int row = row_chunk % BM;
                const int kk = (row_chunk / BM) * 8 + (i & 7);
                a_tile[i] = gather(row, kk);
            }
        }
        if (w_vec) {
            // Kdim % 8 == 0 and an aligned base keep each 8-wide K chunk of a W row inside the row and 16-byte aligned.
            for (int v = tid; v < BN * BK / 8; v += threads) {
                const int col = v % BN;
                const int kc = k0 + (v / BN) * 8;
                const int n = block_col + col;
                uint4 value = make_uint4(0u, 0u, 0u, 0u);
                if (n < N && kc < Kdim) value = *reinterpret_cast<const uint4*>(w + (long long)n * Kdim + kc);
                reinterpret_cast<uint4*>(w_tile)[v] = value;
            }
        } else if constexpr (PAIR_PACKED) {
            for (int i = tid; i < BN * BK / 2; i += threads) {
                const int half_index = i * 2;
                const int col_chunk = half_index / 8;
                const int col = col_chunk % BN;
                const int kk = (col_chunk / BN) * 8 + (half_index & 7);
                const int n = block_col + col;
                __half value0 = __float2half_rn(0.0f);
                __half value1 = __float2half_rn(0.0f);
                if (n < N && k0 + kk < Kdim) value0 = w[(long long)n * Kdim + k0 + kk];
                if (n < N && k0 + kk + 1 < Kdim) value1 = w[(long long)n * Kdim + k0 + kk + 1];
                w_tile[i] = __halves2half2(value0, value1);
            }
        } else {
            for (int i = tid; i < BN * BK; i += threads) {
                const int col_chunk = i / 8;
                const int col = col_chunk % BN;
                const int kk = (col_chunk / BN) * 8 + (i & 7);
                const int n = block_col + col;
                w_tile[i] = (n < N && k0 + kk < Kdim)
                    ? w[(long long)n * Kdim + k0 + kk] : __float2half_rn(0.0f);
            }
        }
        // Every warp needs tiles written by other warps.
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            // PTX m16n8k8: each lane owns two adjacent K values for A rows
            // group and group+8, and for B's output channel group.
            #pragma unroll
            for (int rt = 0; rt < row_tiles; ++rt) {
                const int row = warp_row + rt * 16 + group;
                uint32_t a0, a1;
                if constexpr (PAIR_PACKED) {
                    a0 = pack_half2(a_tile[(kk / 8 * BM + row) * 4 + pair / 2]);
                    a1 = pack_half2(a_tile[(kk / 8 * BM + row + 8) * 4 + pair / 2]);
                } else {
                    a0 = pack_half2(__halves2half2(
                        a_tile[(kk / 8 * BM + row) * 8 + pair],
                        a_tile[(kk / 8 * BM + row) * 8 + pair + 1]));
                    a1 = pack_half2(__halves2half2(
                        a_tile[(kk / 8 * BM + row + 8) * 8 + pair],
                        a_tile[(kk / 8 * BM + row + 8) * 8 + pair + 1]));
                }
                // Reuse each A fragment across the warp's output-channel tiles.
                #pragma unroll
                for (int ct = 0; ct < col_tiles; ++ct) {
                    const int channel = warp_col + ct * 8 + group;
                    uint32_t b;
                    if constexpr (PAIR_PACKED) {
                        b = pack_half2(w_tile[(kk / 8 * BN + channel) * 4 + pair / 2]);
                    } else {
                        b = pack_half2(__halves2half2(
                            w_tile[(kk / 8 * BN + channel) * 8 + pair],
                            w_tile[(kk / 8 * BN + channel) * 8 + pair + 1]));
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[rt][ct][0]), "+f"(accum[rt][ct][1]),
                          "+f"(accum[rt][ct][2]), "+f"(accum[rt][ct][3])
                        : "r"(a0), "r"(a1), "r"(b));
                }
            }
        }
        // No thread may overwrite a tile until all warps have finished reading it.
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

    // Write each lane's four MMA results per 16x8 tile, preserving the existing
    // fused bias, optional residual addition, and optional ReLU epilogue.
    #pragma unroll
    for (int rt = 0; rt < row_tiles; ++rt) {
        #pragma unroll
        for (int ct = 0; ct < col_tiles; ++ct) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const long long row = block_row + warp_row + rt * 16 + group + (i >= 2 ? 8 : 0);
                const int col = block_col + warp_col + ct * 8 + pair + (i & 1);
                if (row < M && col < N) {
                    const long long index = row * N + col;
                    float value = accum[rt][ct][i] + __half2float(bias[col]);
                    if (p.epi == Epi::AddRelu) value += __half2float(skip[index]);
                    if (p.epi != Epi::None) value = fmaxf(value, 0.0f);
                    out[index] = __float2half_rn(value);
                }
            }
        }
    }
}
#endif

#ifndef CPU_EMULATION
template <int BM, int BN, int WARPS_M, int WARPS_N>
void launch_staged(const ConvParams& p, const __half* in, const __half* w, const __half* bias, const __half* skip, __half* out) {
    const long long M = (long long)p.B * p.OH * p.OW;
    const dim3 block(WARPS_M * WARPS_N * 32);
    const dim3 grid(static_cast<unsigned>((M + BM - 1) / BM), static_cast<unsigned>((p.K + BN - 1) / BN));
    if (p.C > 0 && p.C % 32 == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0)
        LAUNCH((conv_tensor_staged_fp16_kernel<BM, BN, WARPS_M, WARPS_N, true>), grid, block, p, in, w, bias, skip, out);
    else
        LAUNCH((conv_tensor_staged_fp16_kernel<BM, BN, WARPS_M, WARPS_N, false>), grid, block, p, in, w, bias, skip, out);
}

// Tile configurations: BM x BN output tile, WARPS_M x WARPS_N warps. TENSOR_TILE_CONFIG=<index> forces one
// configuration for every conv, which is how the per-shape choice below was measured (RTX 2080, fp16, batch 128).
using StagedLauncher = void (*)(const ConvParams&, const __half*, const __half*, const __half*, const __half*, __half*);
constexpr StagedLauncher kTileConfigs[] = {
    launch_staged<128, 128, 4, 4>,   // 0: T4 default for K > 64, 32x32 per warp
    launch_staged<128, 64, 4, 2>,    // 1: T4 default for K <= 64, 32x32 per warp
    launch_staged<64, 64, 2, 2>,     // 2: 32x32 per warp
    launch_staged<64, 128, 2, 4>,    // 3: 32x32 per warp
    launch_staged<256, 64, 8, 2>,    // 4: 32x32 per warp
    launch_staged<128, 64, 2, 2>,    // 5: 64x32 per warp
    launch_staged<64, 64, 2, 1>,     // 6: 32x64 per warp
    launch_staged<128, 128, 2, 4>,   // 7: 64x32 per warp
    launch_staged<128, 128, 2, 2>,   // 8: 64x64 per warp
    launch_staged<256, 64, 4, 2>,    // 9: 64x32 per warp
    launch_staged<64, 128, 1, 4>,    // 10: 64x32 per warp
    launch_staged<256, 128, 4, 2>,   // 11: 64x64 per warp
};
constexpr int kNumTileConfigs = sizeof(kTileConfigs) / sizeof(kTileConfigs[0]);

// Fastest measured configuration per shape class, with the uint4 loads. Against the T4 rule (0 for K > 64, else 1)
// this cuts conv time by about 8%: aligned 3x3 layers gain from larger warp tiles (64x64 for K > 64, 64x32 for
// K = 64), 1x1 layers (aligned when C % 32 == 0) from smaller M tiles with more blocks, and the C = 3 stem (generic
// gather) from 64x64 tiles. A 512-thread 256x128 tile no longer launches (registers), so it is not in the table.
int tile_config_for(const ConvParams& p) {
    static const char* forced = std::getenv("TENSOR_TILE_CONFIG");
    if (forced) {
        int i = std::atoi(forced);
        return (i >= 0 && i < kNumTileConfigs) ? i : 0;
    }
    if (p.k == 1) return 10;
    if (p.C % 32 != 0) return 2;
    return p.K > 64 ? 8 : 5;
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
        int device = 0;
        int major = 0;
        int minor = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        if (major < 7 || (major == 7 && minor < 5))
            throw std::runtime_error("--conv tensor requires a GPU with compute capability 7.5 or newer");
        kTileConfigs[tile_config_for(p)](p, reinterpret_cast<const __half*>(in), reinterpret_cast<const __half*>(w),
                                          reinterpret_cast<const __half*>(bias), reinterpret_cast<const __half*>(skip),
                                          reinterpret_cast<__half*>(out));
        CUDA_CHECK(cudaGetLastError());
#endif
    }
}

template void launch_conv_tensor<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_tensor<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif

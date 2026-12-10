// pool.cu - max pooling (3x3 / s2 / p1 after the stem) and global average pooling (7x7 -> 1x1), NHWC.
// GPU paths: maxpool loads 16-byte channel groups (uint4); avgpool uses a warp-shuffle reduction over HW across
// 8 contiguous channels per warp. CPU emulation keeps the scalar starter kernels.
#include "kernels.h"

template <typename T>
__global__ void maxpool_kernel(PoolParams p, const T* __restrict__ in, T* __restrict__ out) {
    long long n = (long long)p.B * p.OH * p.OW * p.C;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = (int)(i % p.C);
    long long r = i / p.C;
    int ox = (int)(r % p.OW); r /= p.OW;
    int oy = (int)(r % p.OH);
    int b = (int)(r / p.OH);
    float m = -INFINITY;
    for (int kh = 0; kh < p.k; ++kh) {
        int iy = oy * p.s + kh - p.p;
        if (iy < 0 || iy >= p.H) continue;
        for (int kw = 0; kw < p.k; ++kw) {
            int ix = ox * p.s + kw - p.p;
            if (ix < 0 || ix >= p.W) continue;
            m = fmaxf(m, to_f32(in[(((long long)b * p.H + iy) * p.W + ix) * p.C + c]));
        }
    }
    out[i] = from_f32<T>(m);
}

template <typename T>
__global__ void avgpool_kernel(int B, int HW, int C, const T* __restrict__ in, T* __restrict__ out) {
    long long n = (long long)B * C;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = (int)(i % C), b = (int)(i / C);
    float acc = 0.0f;
    for (int hw = 0; hw < HW; ++hw) acc += to_f32(in[((long long)b * HW + hw) * C + c]);
    out[i] = from_f32<T>(acc / (float)HW);
}

#ifndef CPU_EMULATION
// One thread per output pixel and 16-byte channel group (4 fp32 or 8 fp16 channels): one vector load per window tap
// instead of one scalar load per channel.
template <typename T>
__global__ void maxpool_vec_kernel(PoolParams p, const uint4* __restrict__ in, uint4* __restrict__ out) {
    constexpr int V = sizeof(uint4) / sizeof(T);
    int CV = p.C / V;
    long long n = (long long)p.B * p.OH * p.OW * CV;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cv = (int)(i % CV);
    long long r = i / CV;
    int ox = (int)(r % p.OW); r /= p.OW;
    int oy = (int)(r % p.OH);
    int b = (int)(r / p.OH);
    float m[V];
#pragma unroll
    for (int v = 0; v < V; ++v) m[v] = -INFINITY;
    for (int kh = 0; kh < p.k; ++kh) {
        int iy = oy * p.s + kh - p.p;
        if (iy < 0 || iy >= p.H) continue;
        for (int kw = 0; kw < p.k; ++kw) {
            int ix = ox * p.s + kw - p.p;
            if (ix < 0 || ix >= p.W) continue;
            uint4 q = in[(((long long)b * p.H + iy) * p.W + ix) * CV + cv];
            const T* t = reinterpret_cast<const T*>(&q);
#pragma unroll
            for (int v = 0; v < V; ++v) m[v] = fmaxf(m[v], to_f32(t[v]));
        }
    }
    uint4 q;
    T* t = reinterpret_cast<T*>(&q);
#pragma unroll
    for (int v = 0; v < V; ++v) t[v] = from_f32<T>(m[v]);
    out[i] = q;
}

// Warp-shuffle global average pooling for C % 8 == 0: each warp owns 8 contiguous channels (coalesced reads) split
// across 4 spatial stripes (lane_hw = lane >> 3), then two xor shuffles reduce the 4 partial sums into lane_hw == 0.
constexpr int kAvgPoolWarpsPerBlock = 8;

template <typename T>
__global__ void avgpool_warp_kernel(int B, int HW, int C, const T* __restrict__ in, T* __restrict__ out) {
    const int groups = C >> 3;
    const long long g = (long long)blockIdx.x * kAvgPoolWarpsPerBlock + (threadIdx.x >> 5);
    if (g >= (long long)B * groups) return;   // uniform per warp, so the full-mask shuffles stay legal
    const int lane = threadIdx.x & 31;
    const int lane_c = lane & 7;
    const int lane_hw = lane >> 3;
    const int b = (int)(g / groups);
    const int c = (int)(g % groups) * 8 + lane_c;
    const T* base = in + (long long)b * HW * C + c;
    float acc = 0.0f;
    for (int hw = lane_hw; hw < HW; hw += 4) acc += to_f32(base[(long long)hw * C]);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    if (lane_hw == 0) out[(long long)b * C + c] = from_f32<T>(acc / (float)HW);
}
#endif

template <typename T>
void launch_maxpool(const PoolParams& p, const T* in, T* out) {
#ifndef CPU_EMULATION
    constexpr int V = sizeof(uint4) / sizeof(T);
    bool aligned = ((uintptr_t)in % sizeof(uint4) == 0) && ((uintptr_t)out % sizeof(uint4) == 0);
    if (p.C % V == 0 && aligned) {
        long long n = (long long)p.B * p.OH * p.OW * (p.C / V);
        LAUNCH(maxpool_vec_kernel<T>, grid1d(n), dim3(kDefaultBlock), p, (const uint4*)in, (uint4*)out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    long long n = (long long)p.B * p.OH * p.OW * p.C;
    LAUNCH(maxpool_kernel<T>, grid1d(n), dim3(kDefaultBlock), p, in, out);
    CUDA_CHECK(cudaGetLastError());
}
template <typename T>
void launch_avgpool(int B, int HW, int C, const T* in, T* out) {
#ifndef CPU_EMULATION
    if (C % 8 == 0) {
        long long groups = (long long)B * (C / 8);
        LAUNCH(avgpool_warp_kernel<T>, grid1d(groups, kAvgPoolWarpsPerBlock), dim3(32 * kAvgPoolWarpsPerBlock),
               B, HW, C, in, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    LAUNCH(avgpool_kernel<T>, grid1d((long long)B * C), dim3(kDefaultBlock), B, HW, C, in, out);
    CUDA_CHECK(cudaGetLastError());
}

template void launch_maxpool<float>(const PoolParams&, const float*, float*);
template void launch_avgpool<float>(int, int, int, const float*, float*);
#ifdef ENABLE_FP16
template void launch_maxpool<half>(const PoolParams&, const half*, half*);
template void launch_avgpool<half>(int, int, int, const half*, half*);
#endif

## 2. T1 -> T2 Improvements

### 2.1 T1 baseline and T2 implicit-GEMM kernel

T1 kept explicit im2col. The input patches were written into a separate `A[M,Kdim]` buffer, and the tiled GEMM computed 8 output pixels by 32 output channels.

```cpp
constexpr int kTileM = 8;  // changed from 16 and 4 experiments
constexpr int kTileN = 32;
constexpr int kTileK = 32;

__shared__ float tileA[kTileM][kTileK];
__shared__ float tileW[kTileN][kTileK + 1];

// T1 loads one A and W tile, then reuses both across the reduction.
tileA[ty][tx] = (m < M && k0 + tx < Kdim)
                    ? to_f32(A[m * Kdim + k0 + tx]) : 0.0f;

acc += tileA[ty][kk] * tileW[tx][kk];
```

This comes from [T1/src/kernels/conv_im2col_t1.cu](T1/src/kernels/conv_im2col_t1.cu). The 32-element K tiles, padded weight storage, and fused bias/residual/ReLU store were already working in T1. Our measured baseline was 188.7 images/s with a 2649.97 ms median runtime.

For T2, we removed the im2col buffer and the separate lowering launch. The implementation in [T2/src/kernels/conv_igemm.cu](T2/src/kernels/conv_igemm.cu) gathers activation values directly from the NHWC input during the reduction loop. It also:

- decodes each output pixel's image, row, and column once before the K loop;
- keeps activation values in registers and broadcasts them across the warp with `__shfl_sync`;
- stages only the weight tile in shared memory and double-buffers it, giving one `__syncthreads()` per K step;
- keeps `WR` accumulators per lane, where `WR` is 4, 2, or 1; and
- applies bias, residual addition, and ReLU in the fused output store.

For aligned channels, a 32-element K step stays within one `(kh, kw)` tap. The generic path handles RGB and channel counts that do not divide evenly by 32.

The T2 loop gathers activations directly and broadcasts them across the warp:

```cpp
// T2 gathers A directly from the NHWC input; no im2col matrix is read.
a[r] = to_f32(in[img_base[r]
                + ((long long)iy * p.W + ix) * p.C + ci]);

for (int kk = 0; kk < kTileK; ++kk) {
    const float w = tileW[buf][lane][kk];
    #pragma unroll
    for (int r = 0; r < WR; ++r)
        acc[r] += __shfl_sync(0xffffffffu, a[r], kk) * w;
}
```

T2 therefore avoids reading a materialized im2col matrix and reuses each weight across `WR` output-pixel accumulators. The full implementation is in [T2/src/kernels/conv_igemm.cu](T2/src/kernels/conv_igemm.cu).

A block contains four warps. Each warp owns `WR` pixels across 32 output channels, so the block covers `4 * WR` pixels. `pick_wr()` chooses larger tiles for dense grids and falls back to smaller tiles for shapes such as the 14x14 and 7x7 late layers.

### 2.2 Why T1 -> T2 improves performance

T2 removes the im2col allocation and write, and it removes the separate lowering kernel launch. It also changes the reuse pattern: T1 stages activation and weight tiles, while T2 keeps activations in registers and broadcasts them while reading one weight tile.

This gave T2 a better balance for the ResNet shapes in the test set. One weight value is reused across up to `WR` output pixels, while the per-shape tile choice keeps enough blocks on the GPU for both early and late convolution layers.

### 2.3 T1 -> T2 measured result

Using T1's 188.7 images/s result and T2's final epoch-2 272.1 images/s result:

$$
\text{speedup}=\frac{272.1}{188.7}=1.442
$$

- Throughput gain: approximately 44.2%
- Median-runtime reduction: 2649.97 ms to 1837.27 ms
- Runtime reduction: approximately 812.70 ms, or 30.7%

The earlier T2 epoch-1 run measured 206.1 images/s and passed its correctness checks. Epoch 2 improved further, so the 1.44x result compares the final T2 snapshot with T1.

## 3. T2 -> T3 Improvements

### 3.1 T3 K4 1D blocktiling

T3 keeps implicit gathering and the fused epilogue, but replaces T2's warp-shuffle tiling with 1D blocktiling. The implementation is in [T3/src/kernels/conv_igemm.cu](T3/src/kernels/conv_igemm.cu).

It stages two slices in shared memory:

```cpp
__shared__ float As[BM * kBK];
__shared__ float Bs[kBN * (kBK + 1)];

// T3 loads one W value and reuses it across TM output pixels.
#pragma unroll
for (int dot = 0; dot < kBK; ++dot) {
    const float w = Bs[tx * (kBK + 1) + dot];
    #pragma unroll
    for (int r = 0; r < TM; ++r)
        acc[r] += As[(ty * TM + r) * kBK + dot] * w;
}
```

Here, `kBK = 8` and one weight register is reused across `TM` output-pixel accumulators. The full kernel is in [T3/src/kernels/conv_igemm.cu](T3/src/kernels/conv_igemm.cu).

The staged slices are:

- A: `BM x 8`.
- W: `64 x 8`, stored as `[n][k]` with padding to reduce bank conflicts.

The kernel uses a reduction tile of `kBK = 8`. For every K slice:

1. Threads cooperatively gather an A slice from the NHWC input, applying zero padding.
2. Threads cooperatively load the corresponding weight slice in k-contiguous global-memory order.
3. A barrier protects the shared-memory tiles.
4. One thread owns 64 output channels in groups of one channel at a time and `TM` consecutive output pixels.
5. For each dot value, the thread loads one weight in a register and reuses it across `TM` activation values.
6. A second barrier protects the shared slices before the next K slice overwrites them.

T3 also dispatches the block shape based on estimated grid occupancy:

```cpp
if (blocks(64) >= 4 * sms) return 64;
if (blocks(32) >= 2 * sms) return 32;
return 16;

const dim3 grid((unsigned)((M + BM - 1) / BM),
                (unsigned)((p.K + kBN - 1) / kBN));
const dim3 block(BM * kBN / TM);
```

This selects a larger `BM` for dense grids and a smaller tile for the low-resolution late layers.

T3 defines three per-shape tile configurations:

| Output-pixel tile `BM` | Pixels per thread `TM` | Block threads | Intended use |
|---:|---:|---:|---|
| 64 | 8 | 512 | Shapes with enough blocks to amortize a tall tile |
| 32 | 8 | 256 | Medium grid occupancy |
| 16 | 4 | 256 | 14x14 and 7x7 layers and low block counts |

These thresholds are initial blocks-per-SM estimates. They are practical shape selection rules, not the result of a completed NCU-driven tile sweep.

### 3.2 Why T2 -> T3 improves performance

T2 already avoided im2col, so T3 gains mainly from better tile reuse. It stages both A and W slices, assigns each thread `TM` consecutive output pixels, and keeps one weight register active across those pixels.

The tile changes with the layer shape: `BM/TM` is `64/8`, `32/8`, or `16/4`. T3 also uses pixels on grid x and output channels on grid y, removing T2's grid-y batch limit.

T3 is a valid 1D block-tiled implementation, but it is not fully tuned. It has two barriers per K step and does not yet use double buffering or vector loads.

### 3.3 T2 -> T3 measured result

Using T2 epoch 2 at 272.1 images/s and T3 at 461.5 images/s:

$$
\text{speedup}=\frac{461.5}{272.1}=1.696
$$

- Throughput gain: approximately 69.6%
- Median-runtime reduction: 1837.27 ms to 1083.32 ms
- Runtime reduction: 753.95 ms, or 41.0%

T3 cuts the median runtime by about 754 ms. The measured gain is 1.70x, or roughly 70% higher throughput.
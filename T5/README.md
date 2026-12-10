# ResNet-18 inference engine - starter

Complete, correct, deliberately naive. It passes `check.py` as shipped; every kernel in it is yours to replace.

## Build

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release        # sm_75 (the T4) by default
# development GPU too: -DCMAKE_CUDA_ARCHITECTURES="75;89" (4090 / L4), "75;86" (3080 Ti), "75;90" (H100/H200), or =native
# keep 75 in the list: the grader builds for sm_75 only, and sm_80+ instructions (cp.async, bf16, m16n8k16, wgmma)
# fail at ptxas there even if they ran on your GPU. CUDA 13 targets CC 7.5 and newer.
cmake --build build --config Release -j        # Windows: the binary is build\Release\engine.exe
```
Options: `-DENABLE_FP16=ON` instantiates every kernel and the engine for `half` (Tier 4; the reduced-precision category);
`-DCPU_EMULATION=ON` compiles the .cu files as plain C++ and runs kernels serially on the CPU (no GPU; very slow; for testing).

## Run and check

`PACK` below is the folder that contains `manifest.json`, the `*.bin` files, `ref/` and `checksums.sha256` (for example
`C:\data\resnet18_pack`). Use an absolute path; it is the folder holding `manifest.json`, not its parent. On Windows the
engine is `build\Release\engine.exe`. New here? Follow `GETTING_STARTED.md` in the kit root first.

```bash
./build/engine --pack PACK --set debug --out out/debug --batch 8 --dump          # per-layer dump of the 8-image debug set
python ../tools/check.py --pack PACK --out out/debug --set debug --layers        # every tensor vs. the PyTorch reference
./build/engine --pack PACK --set dev --out out/dev --batch 64 --iters 3 --warmup 1
python ../tools/check.py --pack PACK --out out/dev --set dev                     # the leaderboard gate on the dev subset
./build/engine --pack PACK --print-graph --set debug --out out/g --batch 8       # the manifest as the executor sees it
```
`--conv` selects a complete convolution path; the default remains `direct`. The selected mode is recorded in
`timing.json` and may be passed to the grader with `submit.py --engine-args "--conv im2col"`.

| Mode | Lowering | GEMM |
|---|---|---|
| `direct` | None; starter direct convolution | None |
| `im2col-naive` | Original elementwise im2col | Original global-memory naive GEMM |
| `im2col-tiled` | Original elementwise im2col | Initial T1 shared-memory-tiled GEMM |
| `im2col` | Warp-per-pixel for channel counts at least 32 and divisible by 32; original elementwise kernel otherwise | T1 shared-memory-tiled GEMM |
| `igemm` | Input patches gathered on demand, without an im2col buffer | T2 implicit GEMM |
| `igemm-reg` | Input patches gathered on demand, without an im2col buffer | T3 K4 register-tiled implicit GEMM |
| `tensor` | Implicit input-patch gather | T4 FP16 MMA (`mma.sync`), FP32 accumulation |

`--conv tensor` requires `--precision fp16` and uses T4-compatible `mma.sync.m16n8k8` with FP32 accumulators.
Each block cooperatively stages FP16 input-patch and weight tiles in shared memory. The current launcher
uses a 128x128 output tile for layers with more than 64 output channels and a 128x64 tile otherwise;
each warp still computes a 32x32 tile using 16x8 MMA instructions. Shared tiles use an 8-wide
fragment-major layout. Aligned 3x3 layers use an incremental channel/filter-tap gather; one lane per
four-lane MMA group loads cached row coordinates and broadcasts them with warp shuffles, avoiding the
epoch-4 shared-coordinate bank conflicts. The general gather retains scalar-half shared staging because
pair-packed staging introduced conflicts in the generic 128x64 specialization. Nsight Compute reported
zero shared load/store bank conflicts across 40 Tensor convolution launches. The original direct-gather
Tensor Core kernel remains in `tensor.cu` for comparison but is not launched. On the Tesla T4 dev set at
batch 32, the first staged 32x32 block tile measured 366.6 images/s
versus 121.0 images/s for the direct-gather path; the 64x64 block tile later measured 609.9 images/s.
The conflict-free 128x128/128x64 configuration measured about 1391 images/s in a five-pass run and
passed the end-to-end dev check. The epoch-3 row-major profile had reported about 10.8 million
shared-load bank conflicts. Strict debug per-layer FP16 reference tolerances still fail on the same
accumulated precision drift seen in earlier Tensor-mode runs, while the end-to-end debug gate passes.
CPU emulation uses direct convolution.

**fp16 near-tie refinement (`--refine-tau T`).** The per-layer check requires `top5.bin` to equal the reference
top-5 on all 8 debug images. fp16 drift moves the gap between two logits by up to about 0.03 (p99.9 on val), and
debug image 4 has two logits 0.0018 apart, so the plain tensor path fails that check. With `--refine-tau 0.03`, an
image whose top-6 logits have a gap below 0.03 is recomputed in fp32 (`igemm-reg`) inside the timed region, and its
logits and top-5 rows are replaced. This refines about 17% of val; the refined rows are bit-identical to an fp32 run.
`timing.json` records `refined_images`. Submit fp16 with `--engine-args "--conv tensor --refine-tau 0.03"`.

**T5 changes (this directory).** Measured on an RTX 2080 (sm_75), val, batch 128.

| Change | Effect |
|---|---|
| Tensor path: uint4 gathers for every layer with C % 32 == 0 (3x3 and 1x1), and a row/K table for the generic gather (stem) | conv 412 -> 226 us/image |
| Tensor path: tile shape chosen per layer shape (`TENSOR_TILE_CONFIG=<i>` forces one, for measurement) | about 8% of conv time |
| fp32 `igemm-reg`: 2-D register tiles (8 x 8 per thread), float4 loads, double-buffered shared tiles | fp32 682 -> 1,768 images/s; also speeds up the refinement |
| Top-k: one warp per image; fc: one warp per logit; maxpool: 16-byte channel groups; normalize: no local memory | small kernels 37 -> 9 us/image |
| `--op-times`: per-op times, including the refinement, in `op_times.json` | measurement |
| Batch 128 | best measured; 256 adds 1-2% |

Result: fp16 `--conv tensor --refine-tau 0.03` 3,057 images/s (T4 code at batch 32 without the fix: 1,823, with the fix:
1,236); fp32 `--conv igemm-reg` 1,768 images/s. The CPU emulation build keeps the starter top-k, fc and maxpool.
`igemm` and `im2col` fail with `invalid argument` at batch 128, so use them only at batch 32.

`im2col` preserves the previously optimized T1 behavior. Its tiled GEMM uses 8 output rows by 32 channels,
with 32-element K tiles and padded weight tiles to avoid bank conflicts. Both T1 modes reuse this GEMM.
An experiment increased the K tile width from 32 to 64 and changed the A-tile load so each lane loaded both
32-column halves. On the T4 dev set at batch 32 (one warm-up, five timed passes), it passed the debug-layer
and dev checks but measured 186.0 images/s versus 191.9 images/s for the 32-wide baseline measured immediately
beforehand. The 64-wide width and A-tile load remain commented in `conv_im2col_t1.cu` for comparison;
they are not a separate runtime mode. The 4- and 16-row tile experiments are likewise not runtime modes.
Bias, residual addition and ReLU remain fused in all paths. CPU emulation runs the original naive im2col and GEMM
for `im2col-naive`, but uses direct convolution for the two T1 modes because the emulator cannot simulate shared
memory or barriers. The T1 tiled GEMM's grid-y limit restricts the 224x224 stem to a maximum batch of 41 on the T4.

`igemm` ports the T2 implicit-GEMM path: warps gather input patches into registers and broadcast them with shuffles,
while double-buffered weight tiles use shared memory. It chooses 1, 2, or 4 output pixels per warp based on grid size
and SM count, and fuses bias, residual addition, and ReLU. It uses no im2col scratch buffer. CPU emulation uses direct
convolution because it cannot emulate shared memory or barriers. On the T4, the grid-y limit bounds the 224x224 stem
to a maximum batch of 83.

`igemm-reg` adds T3's K4 1D register tiling while keeping T4's original T2 path available as `igemm`. Each block stages
input and weight tiles in shared memory, and each thread reuses a weight value across multiple output-pixel accumulators.
Its tile sizes are selected per convolution shape. CPU emulation uses direct convolution.

## Where things are

| file | role | replace it? |
|---|---|---|
| `src/kernels/conv_direct.cu` | direct conv + fused epilogue, one thread per output | yes: this is the project |
| `src/kernels/conv_im2col.cu` | Original elementwise im2col + naive GEMM; elementwise lowering is also reused by T1 | baseline |
| `src/kernels/conv_im2col_t1.cu` | T1 warp lowering + shared-memory-tiled GEMM + epilogue | yes: tune the T1 path here |
| `src/kernels/conv_igemm.cu` | T2 implicit GEMM + fused epilogue | yes: tune the implicit path here |
| `src/kernels/conv_igemm_reg.cu` | T3 K4 register-tiled implicit GEMM + fused epilogue | yes: tune the register-tiled path here |
| `src/kernels/tensor.cu` | FP16 Tensor Core convolution with shared-memory staging | yes: tune the tensor path here |
| `src/kernels/pool.cu`, `fc_topk.cu`, `normalize.cu` | the remaining ops | yes, when they show up in the profile |
| `include/kernels.h` | parameter structs, `to_f32`/`from_f32<T>`, `launch_*` declarations | keep the launcher signatures |
| `src/executor.cu` | buffers, batching loop, timing, outputs | only to fuse ops or re-plan buffers |
| `src/manifest.cpp` | manifest.json -> Op structs | no |
| `include/cuda_compat.h` | CUDA headers or the emulation layer, `LAUNCH(...)` | no |

Tier 0 (this starter, unmodified, direct conv) measured on the course T4: 18.5 images/s, median 212485.23 ms.

Debugging with your own PyTorch on an Ampere-or-newer GPU? Set `torch.backends.cudnn.allow_tf32 = False` first: PyTorch
runs cuDNN convolutions in TF32 by default there, which would put ~1e-3 error into *your* comparison, not into the pack.
The pack's references were produced in true fp32; `check.py` never uses torch. Your CUDA engine cannot use TF32 unless it
asks for it explicitly (cuDNN/cuBLAS are forbidden, and the T4 has no TF32 hardware), so nothing to disable in the engine.

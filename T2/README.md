# ResNet-18 inference engine - starter

> **T2 changes (vs. T1):** the GPU conv path is now `--conv igemm` (`src/kernels/conv_igemm.cu`), an implicit GEMM
> replacing T1's `--conv im2col`. The im2col buffer and its kernels are gone; the A tile is gathered from the NHWC input
> during the tile load. Bias + residual add + ReLU stay fused in the GEMM epilogue. Each warp owns WR output pixels
> (WR = 4/2/1, chosen per conv shape in `pick_wr()` from the grid size and SM count); A is gathered into registers and
> broadcast with warp shuffles, so only the weight tile uses shared memory. `launch_conv_igemm` takes no
> scratch pointer. Details below under "Run and check".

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
`--conv direct|igemm` selects the conv path: `direct` is the starter's naive kernel, `igemm` is the T2 implicit GEMM. Add your own mode in `executor.cu` (`ConvMode`) and tell the
grader to use it with `submit.py --engine-args "--conv yourmode"` (for T2: `--engine-args "--conv igemm"`).

The T2 GPU path (`--conv igemm`, `src/kernels/conv_igemm.cu`) is an implicit GEMM built on the T1 tiled kernel:
- No im2col buffer. The A tile is gathered from the NHWC input while the shared-memory tile is loaded (zero for
  padding), so the separate im2col kernels and the scratch allocation are gone.
- Each thread decodes its output pixel (image, input row/column origin) once, before the K loop. When the channel
  count is a multiple of 32, a 32-element K step stays inside one (kh, kw) tap, so the tap decode is uniform per step;
  the 3-channel stem uses a generic per-element decode.
- Bias, residual addition and ReLU stay fused in the GEMM store.
- Warp tiling: a block is 4 warps; each warp owns WR output pixels x 32 output channels (lane = channel), so each lane
  keeps WR accumulators. Lane `t` gathers `A[m_r][k0 + t]` into a register and the warp broadcasts it with
  `__shfl_sync`, so A never uses shared memory and each shared-memory weight read is reused for WR pixels. The weight
  tile (32x32, padded against bank conflicts) is double-buffered, giving one `__syncthreads` per K step instead of two,
  and the A gathers are issued before that barrier so their latency overlaps the weight-tile load.
- Per-shape launch config: `pick_wr()` picks WR = 4, 2 or 1 (16, 8 or 4 pixels per block). WR = 4 is used when the grid
  has at least 8 blocks per SM, WR = 2 at 4, WR = 1 otherwise (the 14x14 and 7x7 layers at small batch). These
  thresholds are first estimates and still need tuning with NCU on the T4.
- CPU emulation uses direct convolution for this mode because the emulator cannot simulate shared memory or barriers.
- The grid-y limit (65535 blocks) still bounds the batch: the 224x224 stem uses WR = 4 (16 pixels per block), so batch
  is limited to about 83 images.

For the T1 version (explicit im2col, 8x32 tiles) see `../T1`.

## Where things are

| file | role | replace it? |
|---|---|---|
| `src/kernels/conv_direct.cu` | direct conv + fused epilogue, one thread per output | yes: this is the project |
| `src/kernels/conv_igemm.cu` | T2 implicit-GEMM conv (gather in the tile load) + fused epilogue + per-shape tile config | yes: tune the tiled GEMM here |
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

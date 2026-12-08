# ResNet-18 inference engine - starter

> **T3 (in progress), step 1 - Boehm K4 1D blocktiling:** `--conv igemm` (`src/kernels/conv_igemm.cu`) keeps the T2
> implicit gather (no im2col buffer) and fused bias + residual + ReLU epilogue, but the block now stages both the A and
> W slices in shared memory and each thread computes TM output pixels for one channel, reusing one W register value
> across TM A values. Next steps: K5 2D register tiles, float4 loads, per-shape tile tuning.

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
`--conv direct|igemm` selects the conv path: `direct` is the starter's naive kernel, `igemm` is the T3 implicit GEMM. Add your own mode in `executor.cu` (`ConvMode`) and tell the
grader to use it with `submit.py --engine-args "--conv yourmode"` (for T3: `--engine-args "--conv igemm"`).

The T3 GPU path (`--conv igemm`, `src/kernels/conv_igemm.cu`), step 1 (K4):
- No im2col buffer (from T2). Each A element is gathered from the NHWC input while the shared-memory tile is loaded
  (zero for padding). Each thread decodes the output pixels it loads once, before the K loop. When `C % 8 == 0` a
  K step stays inside one (kh, kw) tap, so the tap decode is uniform per step; the 3-channel stem uses a generic
  per-element decode.
- 1D blocktiling: a block computes BM pixels x 64 channels, stepping K in slices of 8. The A slice (BM x 8) and W slice
  (64 x 8, stored `[n][k]` with a +1 pad, loaded k-contiguous) are in shared memory. Each thread owns one channel and
  TM consecutive pixels: per k it reads one W value into a register and reuses it for TM A values (TM FMAs per W read).
- Bias, residual addition and ReLU stay fused in the GEMM store.
- Per-shape launch config: `pick_bm()` picks BM/TM = 64/8, 32/8 or 16/4 (512, 256 or 256 threads) by blocks per SM:
  64 at >= 4 blocks per SM, 32 at >= 2, else 16 (the 14x14 and 7x7 layers at small batch). These thresholds are first
  estimates and still need tuning with NCU on the T4.
- Pixels are on grid x and channels on grid y, so the old grid-y batch cap (about 41 images at the 224x224 stem) is gone.
- Not yet done: no double buffering (two barriers per K step, as in Boehm K4), no vector loads.
- CPU emulation uses direct convolution for this mode because the emulator cannot simulate shared memory or barriers.

For the T2 version (warp-shuffle A, WR pixels per warp) see `../T2`; for T1 (explicit im2col, 8x32 tiles) see `../T1`.

## Where things are

| file | role | replace it? |
|---|---|---|
| `src/kernels/conv_direct.cu` | direct conv + fused epilogue, one thread per output | yes: this is the project |
| `src/kernels/conv_igemm.cu` | T3 implicit-GEMM conv (gather in the tile load), K4 1D blocktiling, fused epilogue, per-shape tile config | yes: tune the tiled GEMM here |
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

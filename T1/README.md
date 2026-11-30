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
`--conv direct|im2col` selects the starter's two conv paths. Add your own mode in `executor.cu` (`ConvMode`) and tell the
grader to use it with `submit.py --engine-args "--conv yourmode"`.

The T1 GPU path (`--conv im2col`) retains explicit im2col and replaces the naive GEMM with shared-memory tiling:
8 output rows by 32 channels, with 32-element K tiles and padded weight tiles to avoid bank conflicts.
An experiment increased the K tile width from 32 to 64 and changed the A-tile load so each lane loaded both
32-column halves. On the T4 dev set at batch 32 (one warm-up, five timed passes), it passed the debug-layer
and dev checks but measured 186.0 images/s versus 191.9 images/s for the 32-wide baseline measured immediately
beforehand. The 64-wide width and A-tile load remain commented in the kernel for comparison.
For channel counts divisible by 32, im2col assigns one warp per output pixel to reuse coordinate calculations
and copy contiguous channels; the original elementwise kernel handles the three-channel stem and other shapes.
Bias, residual addition and ReLU remain fused. The original naive GEMM and launch are retained as comments.
CPU emulation uses direct convolution for this mode because the emulator cannot simulate shared memory or barriers.
The current tiled GEMM's grid-y limit restricts the 224x224 stem to a maximum batch of 41 on the T4.

## Where things are

| file | role | replace it? |
|---|---|---|
| `src/kernels/conv_direct.cu` | direct conv + fused epilogue, one thread per output | yes: this is the project |
| `src/kernels/conv_im2col.cu` | im2col + T1 shared-memory-tiled GEMM + epilogue | yes: tune the tiled GEMM here |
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

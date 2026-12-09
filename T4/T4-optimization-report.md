# T4 Optimization Report: ResNet-18 Tensor Core Convolution

**Project:** EE524 ResNet-18 inference engine  
**Scope:** T4 Tensor Core convolution work and directly related engine integration  
**Target GPU:** NVIDIA Tesla T4, compute capability 7.5 (SM 7.5)  
**Primary mode:** `--conv tensor --precision fp16`  
**Report date:** December 8, 2026

## 1. Executive summary

This sub-report records the T4 Tensor Core convolution implementation and optimization sequence, including what each Nsight Compute (NCU) epoch showed, which changes followed, what was tested, and what remains. The Tensor path began as a direct implicit-gather MMA kernel at about 121.7 images/s on the 500-image dev set. Shared-memory staging and tile reuse raised throughput to roughly 370 images/s; larger output tiles and less expensive 3x3 address generation brought it above 620 images/s. Subsequent tile and shared-memory-layout tuning produced a measured 1410.1 images/s run. The later conflict-focused implementation measured 1391.2 images/s in a five-pass run, passed the end-to-end dev check, matched all 25 saved debug layer outputs byte-for-byte against the prior implementation, and had zero shared load/store bank conflicts in a subsequent NCU capture covering 40 Tensor convolution launches.

The final implementation uses FP16 operands and FP32 accumulation with Turing-compatible `mma.sync.m16n8k8`. Convolution input patches are gathered implicitly, staged with weights in shared memory, and reused across multiple output tiles. The launcher selects a 128x128 output tile for layers with more than 64 output channels and a 128x64 tile otherwise. The aligned 3x3 path reduces coordinate arithmetic and uses warp shuffles to broadcast cached coordinates. Shared-memory staging is selected by shape: pair-packed storage is used where it performs well, while the generic 128x64 path retains scalar-half staging to avoid conflicts.

These are Tensor-path optimizations, not a complete implementation of the project's T5 fusion-and-tuning requirements. Stem-convolution/maxpool fusion, shared downsample-input reuse, warp-shuffle avgpool/top-5, general launch fusion, and runtime/per-shape autotuning were not implemented in this T4 iteration.

## 2. Scope and implementation context

The project engine applies a manifest-defined ResNet-18 graph to NHWC tensors. The `--conv` option selects one convolution implementation for the graph. The T4-specific `tensor` mode is restricted to FP16 storage and a GPU of compute capability 7.5 or newer; FP32 accumulation is retained inside the MMA operation. Model weights and biases continue to come from the existing pack and manifest offsets.

The convolution is represented as an implicit GEMM:

- `M = B * OH * OW` output positions (including batch).
- `N = K` output channels.
- `Kdim = filter_height * filter_width * input_channels` reduction elements.
- The activation matrix `A[M,Kdim]` is gathered from the input tensor when needed; it is not materialized as a global im2col buffer.
- The filter matrix is consumed in the stored `[output_channel, Kdim]` layout, equivalent to column-major `B[Kdim,N]` for the MMA operation.

The Tensor path uses the Turing-compatible `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` instruction. Its operands are FP16 and its accumulators are FP32. Bias, optional residual addition, and optional ReLU are applied in the convolution epilogue. This convolution-epilogue fusion predates and is distinct from the graph-level T5 fusions discussed in Section 9.

The T4 workspace also contains the earlier T2 implicit-GEMM path (`--conv igemm`) and T3 K4 register-tiled implicit-GEMM path (`--conv igemm-reg`), in addition to the T1 im2col modes. They remain selectable alternatives; this report concentrates on the T4 Tensor path.

## 3. Measurement and interpretation

Throughput measurements below are engine end-to-end timings for the 500-image `dev` set, Tesla T4, batch size 32, FP16, and `--conv tensor`, unless noted. The first four transcript snapshots used one warm-up and three timed iterations. The later conflict-free validation used one warm-up and five timed passes. Values are therefore useful as a progression, but small differences should not be treated as a perfectly controlled benchmark. In particular, the 1410.1 images/s run is a measured peak snapshot; 1391.2 images/s is the later conflict-free configuration's reported five-pass result.

The NCU reports are per-kernel hardware profiles, not substitutes for the engine's end-to-end timing. Tensor-pipeline activity is reported against different denominators in NCU (for example, percent of peak active cycles versus percent of peak elapsed cycles); those percentages are not interchangeable. NCU profiling can also perturb timing. The epoch-4 numeric summary below is specifically for the staged Tensor kernel variants in that report, aggregated over eight template variants. It should not be read as a single network-wide utilization number.

### End-to-end throughput snapshots

| Iteration snapshot | Throughput | Conditions / status |
|---|---:|---|
| Epoch 1, direct-gather Tensor kernel | 121.7 images/s | 500-image dev set, batch 32, 1 warm-up + 3 timed; CheckPy passed |
| Epoch 2, shared-memory staged kernel | 369.7 images/s | Same set, batch, and iteration count; CheckPy passed |
| Epoch 3, larger tile / gather optimization | 623.6 images/s | Same set, batch, and iteration count; CheckPy passed |
| Epoch 4, later tuned tile configuration | 1410.1 images/s | Same set, batch, and iteration count; CheckPy passed |
| Final conflict-free configuration | 1391.2 images/s | 500-image dev set, batch 32, 1 warm-up + 5 timed; CheckPy and additional comparisons passed |

The first-to-final reported change is about 11.4x (1391.2 / 121.7). Since the iteration counts differ, use this as an engineering progress indicator, not as a strict benchmark claim. The README also records repeat snapshots near 366.6, 609.9, and about 1391 images/s; those differences reflect separate runs and tuning checkpoints.

## 4. Iteration history

### 4.1 Epoch 1: direct implicit gather exposed the performance gap

**Profile artifact:** `ncu-profile_reports/Final-project-T4-tensor-epoch1.ncu-repz`  
**Relevant NCU sections:** `GPU Speed Of Light Throughput`, `Compute Workload Analysis`, `Instruction Statistics`, `Launch Statistics`, and `Memory Workload Analysis`. Inspect the Tensor kernel rows rather than pooling, fully connected, or top-k rows.

The first functional Tensor implementation issued MMA instructions but gathered activation patches and weights directly for each small MMA tile. A warp computed a single 16x8 output tile, with four warps in a CTA. This demonstrated correct use of Tensor instructions, but the gather, coordinate conversion, bounds checks, and repeated operand loads made the execution path expensive. The measured result was 121.7 images/s, substantially slower than the established `igemm-reg` path that motivated the optimization effort.

**Finding and response:** the bottleneck was not a lack of a Tensor instruction in the source; it was feeding the instruction efficiently and reusing data. The implementation was redesigned to cooperatively stage input and weight tiles in shared memory and let each warp compute multiple output tiles from those staged operands.

### 4.2 Epoch 2: cooperative staging and tile reuse

**Profile artifact:** `ncu-profile_reports/Final-project-T4-tensor-epoch2.ncu-repz`  
**Relevant NCU sections:** `Compute Workload Analysis`, `GPU Speed Of Light Throughput`, `Memory Workload Analysis`, `Occupancy`, and `Launch Statistics`.

The staged kernel gathered a block of implicit input patches and a corresponding weight tile, then reused them for multiple MMA operations. Reduction work was kept in BK=32 chunks. This removed the need for a global im2col buffer while increasing reuse within the CTA. The dev-set result rose to 369.7 images/s, about 3.0x the epoch-1 snapshot.

The gain confirmed that redundant operand gathering and insufficient output work per load were important costs. Profiling and subsequent tile experiments still showed room to improve: Tensor-pipeline activity remained low relative to peak, and some warps/blocks did too little work to amortize staging and address-generation overhead.

**Finding and response:** increase output tile reuse while keeping per-warp accumulator work bounded. Continue to profile occupancy and shared-memory behavior so a larger tile does not merely trade one bottleneck for another.

### 4.3 Epoch 3: larger tiles, lower indexing overhead, and conflict discovery

**Profile artifact:** `ncu-profile_reports/Final-project-T4-tensor-epoch3.ncu-repz`.  
**Relevant NCU sections:** `Compute Workload Analysis`, `Instruction Statistics`, `Launch Statistics`, `Occupancy`, `Memory Workload Analysis`, and shared-memory bank-conflict counters.

The tile experiments expanded block output work (first to a 64x64 class of tile, and later to larger shapes) to reuse staged A and weight data across more MMA work. The Tensor path reached 623.6 images/s in the epoch-3 CheckPy snapshot. The profile also showed that the kernel was not close to saturating Tensor-pipeline capacity: the captured activity was in the low single digits under the reported Tensor activity metric (approximately 3.2% in the user's epoch-3 observation). ALU/indexing work, shared-memory conflicts, and occupancy/resource limits were more actionable than simply adding more MMA instructions.

The row-major shared layout produced a severe shared-load bank-conflict count, reported at approximately 10.8 million in the epoch-3 report. An attempt to add one half element of row padding did not remove the conflict pattern and measured worse performance in an experiment (roughly 937 images/s versus about 1110-1118 images/s for the unpadded experiment). This rejected simple padding as the solution.

**Changes based on these findings:**

- Added an aligned 3x3 fast path for `k == 3`, positive input channels, and `C % 32 == 0`. Its BK=32 chunks align to filter taps, allowing channel, filter-row, and filter-column counters to advance incrementally instead of repeatedly decoding each reduction coordinate with division/modulo.
- Tested larger block tiles while keeping the per-warp MMA output organization bounded. The preferred later dispatch grows a 128x128 output tile for output-channel counts above 64 and a 128x64 tile for 64-channel layers.
- Changed shared staging to a fragment-major organization, conceptually `[K chunk][row or channel][8-wide fragment]`, so the 8-wide operand fragments map more favorably to shared-memory banks.
- Rechecked both load and store conflicts rather than treating a reduction in only one counter as success.

The first fragment-major capture reduced the reported shared-load conflict total from about 10.8 million to about 46,196 for the profiled set, while the Tensor activity metric increased relative to the earlier epoch-3 capture. One earlier profile was run concurrently with another GPU workload, so its timing/utilization figures were treated as directional rather than definitive.

### 4.4 Epoch 4: residual conflicts were isolated to particular variants

**Profile artifact:** `ncu-profile_reports/Final-project-T4-tensor-epoch4.ncu-repz`  
**Related run transcript:** `T4-output-Transcript-epoch4.txt`  
**Relevant NCU sections:** `GPU Speed Of Light Throughput`, `Compute Workload Analysis`, `Memory Workload Analysis`, `Occupancy`, `Launch Statistics`, plus `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` and `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum`.

The epoch-4 end-to-end snapshot reached 1410.1 images/s and passed the dev-set check. However, the epoch-4 NCU report did **not** show zero conflicts. The imported profile summarizes eight staged-kernel template variants. Across those variants, the average Tensor pipe activity was about 9.71% of peak sustained active cycles (range 4.41%-15.57%); the elapsed-cycle metric averaged about 8.16% (range approximately 3.95%-14.09%). Those are per-variant summaries, not a single whole-model value. The report also retained nonzero shared-memory conflict counts in some variants: the per-variant average load-conflict counter was about 4,081 (maximum about 32,649), and the store-conflict counter averaged about 20,146 (maximum about 161,164). Some variants reported zero.

The remaining conflicts depended on the tile and gather path. Pair-packed `__half2` staging was beneficial for aligned 3x3 and wider 128x128 cases, but caused conflicts in the generic 128x64 case. Direct reads of cached shared coordinates were also implicated in the fast 3x3 path. Removing coordinate caching eliminated those conflicts in a trial but reduced measured throughput to roughly 1263 images/s.

**Finding and response:** use a mixed strategy rather than forcing one shared-memory representation across all shapes. Preserve pair-packed staging only in the cases where it is conflict-free, keep scalar-half staging for the generic 128x64 fallback, and reduce duplicated shared-coordinate accesses by having one lane per four-lane MMA group read each coordinate and broadcast it with warp shuffles.

### 4.5 Conflict-focused finalization and validation

**Validation evidence:** the final conflict-focused Nsight capture described in the engineering run notes covered 40 Tensor convolution launches and reported zero shared load and store bank conflicts. That later capture is distinct from the epoch-4 `.ncu-repz` artifact above; do not cite epoch 4 itself as conflict-free.

The final strategy retained:

- Pair-packed shared storage for aligned fast 3x3 and wider 128x128 tiles.
- Scalar-half shared staging for the generic 128x64 path.
- Leader-lane shared coordinate reads followed by warp-shuffle broadcasts for the fast 3x3 coordinate cache.
- The generic implicit gather as a fallback for the 7x7 stem, 1x1 convolutions, non-aligned channel counts, and other unsupported fast-path shapes.

The conflict-free version measured 1391.2 images/s in a five-pass dev run. It passed the end-to-end CheckPy gate. The 25 saved debug per-layer output dumps were byte-identical to those from the previously validated Tensor implementation. Compute Sanitizer memcheck reported zero errors and racecheck reported zero hazards. These checks support that the conflict reduction did not change observable layer outputs or introduce invalid memory access or races.

## 5. Final kernel organization

The final launcher is in `src/kernels/tensor.cu`. The selected block shapes are:

| Output channels | Block output tile | Warp grid | Reason |
|---|---:|---:|---|
| `p.K > 64` | 128x128 | 4x4 warps | Reuse both staged operands across a wider output tile |
| `p.K <= 64` | 128x64 | 4x2 warps | Avoid padding many output channels while growing work along M |

Each warp still builds its output from 16x8 MMA instructions; it computes multiple such tiles over its assigned warp tile. This increases the amount of output work per staged operand without giving a single warp an excessively large accumulator fragment. BK remains 32 to avoid the shared-memory footprint and extra per-iteration work from a BK=64 experiment.

For generic shapes, a block stages input-patch and weight values into shared memory. Every warp consumes the staged tiles, and block-wide barriers protect producer/consumer use and prevent overwriting a tile before all warps have finished. The fast 3x3 path caches each output position's base coordinate and batch offset. Because the reduction chunks align to channels when `C` is divisible by 32, it advances the reduction-channel and filter-tap counters incrementally. A leader lane reads shared coordinate values and shuffles them to its four-lane MMA group.

The shared arrays are arranged in 8-element K fragments. Pair packing lets the aligned cases transfer and read adjacent FP16 values as `__half2`; the generic 128x64 specialization uses scalar halves because its pair-packed trial had conflicts. Older row-major and padded alternatives remain in comments in `tensor.cu` to retain the rationale for the current layout.

## 6. Findings by bottleneck category

### Tensor Core activity

The Tensor Core instructions are being executed, but peak hardware utilization is not the same as Tensor Core presence. The epoch-3 report showed low single-digit Tensor activity under the metric observed at that time. In the epoch-4 report, the staged kernel variants averaged about 9.71% of peak sustained active cycles (4.41%-15.57% across variants); the elapsed-cycle version averaged about 8.16%. The higher tile reuse improved activity, but these numbers still leave substantial headroom. The denominator and active/elapsed metric must accompany any quoted percentage.

The next Tensor-focused experiment should compare the final 128x128/128x64 dispatch with controlled alternatives by layer shape, using isolated, repeatable NCU runs. Check whether each layer is limited by the Tensor pipe, instruction issue, occupancy, or staging before increasing tiles further. A larger tile alone is not guaranteed to raise throughput.

### Shared memory and bank conflicts

The primary conflict history is: severe epoch-3 conflicts in the original row-major staging; little benefit from simple +1 padding; a large reduction with fragment-major layout; residual variant-specific conflicts in epoch 4; then zero load/store conflicts in the later 40-launch validation capture after the mixed pair-packed/scalar strategy and leader-lane coordinate broadcast. The final zero-conflict claim belongs to that later capture, not the epoch-4 report file.

### DRAM traffic and reuse

The kernel avoids writing and rereading a global im2col matrix. It stages each CTA's implicit input patches and weights once per reduction chunk and reuses them across its output tiles. Epoch-4 NCU findings were interpreted as showing DRAM throughput was not saturated; therefore, raw DRAM bandwidth was not the dominant measured bottleneck at that point. Avoid describing this as globally minimal DRAM traffic: the patch gather still reads inputs for each convolution tile, and caches, layer geometry, and redundant overlaps matter. The supported conclusion is that this implementation's observed bottlenecks were not explained by saturated DRAM bandwidth.

### Indexing, occupancy, and launch structure

The specialized 3x3 path addresses repeated coordinate-division/modulo overhead. Larger CTA tiles amortize staging and launches, but also consume registers and shared memory. NCU's `Occupancy` and `Launch Statistics` should be reviewed per kernel specialization when tuning further; do not assume the highest occupancy is always fastest. The executor continues to dispatch graph operations as separate kernels, so graph-level launch count remains a potential future optimization rather than a solved T4 issue.

## 7. Correctness and validation record

- Epoch 1 through epoch 4 dev-set runs passed CheckPy end-to-end gates, including 100% top-1 agreement with reference logits in the captured run transcripts.
- The final conflict-free version passed the dev CheckPy gate at batch 32.
- All 25 final debug per-layer dumps matched the prior validated Tensor output byte-for-byte.
- Compute Sanitizer memcheck: zero reported errors.
- Compute Sanitizer racecheck: zero reported hazards.
- The later final NCU capture covered 40 Tensor convolution launches and reported no shared load/store bank conflicts.
- Tensor mode intentionally requires FP16 storage and capability 7.5 or newer; CPU emulation uses the existing direct convolution fallback because it cannot execute warp MMA.

These results validate the tested configuration and datasets, not every possible batch size, manifest shape, GPU architecture, or build mode.

## 8. T4 changes versus T5 requirements

The project specification's T5 work is a separate graph/fusion-and-tuning tier. The T4 iteration did not implement its core items:

| T5 item | Status in this T4 iteration |
|---|---|
| Fuse stem convolution with maxpool | Not implemented; executor still launches convolution and maxpool separately |
| Share the block input read for the downsample path | Not implemented; main and downsample convolutions remain separate graph operations |
| Warp-shuffle global average pooling and top-5 | Not implemented; avgpool and top-k remain separate kernels |
| Reduce launch count with fewer, fatter fused launches | No general graph-level launch fusion was added |
| Per-shape tile autotuning | No runtime autotuner; static output-channel-based tile dispatch is used |

There is limited conceptual overlap: convolution bias/residual/ReLU epilogues are fused, tile dispatch is shape-dependent, and warp shuffles broadcast fast-path coordinates. Those do not satisfy the listed T5 requirements. This distinction is important when merging this T4 sub-report into the final T1-T5 project report.

## 9. Suggested continuation

1. Re-run the final configuration with isolated NCU capture and preserve the `.ncu-repz` file. Record exact NCU version, device, launch filters, and whether metrics are percent of peak active or elapsed cycles.
2. Compare candidate block shapes and warp grids on a fixed set of representative layer shapes; keep end-to-end batch-32 throughput and CheckPy correctness as acceptance criteria.
3. Use per-kernel NCU evidence to decide whether low Tensor-pipe activity is due to indexing, issue pressure, resource limits, or insufficient parallelism before changing tile sizes.
4. If the project advances into T5, evaluate stem+maxpool fusion, downsample input reuse, avgpool/top-5 warp reductions, graph launch fusion, and autotuning as separate measured features.

## 10. Source and profile references

All paths below are relative to the T4 workspace unless otherwise stated.

**Implementation and run records**

- `src/kernels/tensor.cu` - direct-gather historical kernel, active staged Tensor kernel, fast 3x3 path, shared layouts, dispatch, and launcher.
- `src/executor.cu` - convolution mode dispatch and graph-level operator launches.
- `src/kernels/pool.cu` - separate maxpool and avgpool kernels.
- `src/kernels/fc_topk.cu` - separate FC and top-k kernels.
- `README.md` - documented mode contract, final tile dispatch, throughput snapshots, and known validation notes.
- `T4-output-Transcript-epoch1.txt` through `T4-output-Transcript-epoch4.txt` - CheckPy commands and end-to-end timing/check results.

**Nsight Compute artifacts**

- `ncu-profile_reports/Final-project-T4-tensor-epoch1.ncu-repz`
- `ncu-profile_reports/Final-project-T4-tensor-epoch2.ncu-repz`
- `ncu-profile_reports/Final-project-T4-tensor-epoch3.ncu-repz`
- `ncu-profile_reports/Final-project-T4-tensor-epoch4.ncu-repz`

In each report, select the `conv_tensor_staged_fp16_kernel` entries when evaluating the staged Tensor path. The most relevant NCU sections are `GPU Speed Of Light Throughput`, `Compute Workload Analysis`, `GPU and Memory Workload Distribution`, `Instruction Statistics`, `Launch Statistics`, `Memory Workload Analysis`, and `Occupancy`. For bank conflicts, inspect the shared-memory load and store conflict metrics, including `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` and `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum`. Do not infer the final zero-conflict result from the epoch-4 artifact: it came from a later 40-launch capture summarized in the validation notes and was not present as a `.ncu-repz` file alongside the four epoch reports at report-writing time.

---

This document is a T4 sub-report intended to be incorporated into a later report covering the full T1-T5 project.

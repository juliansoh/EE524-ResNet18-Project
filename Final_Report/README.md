# Team 8 final report starter

- [Compiled PDF](ResNet18_Final_Report.pdf)
- [Editable LaTeX source](ResNet18_Final_Report.tex)

The main report calls optimization revisions "iterations." Existing artifact
filenames and paths retain "epoch" where applicable so that they remain valid.
Section 1.4 documents the runtime `--conv` mapping for
T0--T4, the separate T5 executable and refinement command, and all engine
command-line parameters. It distinguishes timed `--iters` repetitions from
optimization revisions.

## Standalone learning guides

- [T1 epoch 1](T1-epoch1.pdf) ([LaTeX source](T1-epoch1.tex)):
  naive GEMM to shared-memory tiled GEMM.
- [T1 epoch 2](T1-epoch2.pdf) ([LaTeX source](T1-epoch2.tex)):
  elementwise to warp-per-patch lowering, keeping the tiled GEMM unchanged.

These plain-language guides are separate from the final report. They include
original-line-number source excerpts, worked examples, and saved measurements.
Build either guide with the same command below, replacing the source filename.

## Build

From this directory, with a TeX distribution containing IEEEtran and latexmk:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error ResNet18_Final_Report.tex
latexmk -c ResNet18_Final_Report.tex
```

The source does not require the external lab template, external code listings,
or a separate bibliography file to compile. Keep the included `figures/`
directory beside the LaTeX source; it contains the supplied profiling screenshots.
Original screenshots remain unchanged in `figures/`; the report displays
white-background, contrast-adjusted variants from `figures/light/`.
The conversion preserves pixel dimensions, maps dark backgrounds to white,
inverts foreground colors, and darkens them for contrast. Dark blue LaTeX
overlays replace the earlier yellow boxes and circles.

## Template and evidence

The local template found was
`~/Documents/dev/EE-345-316-Mechatronics/TeX Report Template/report.tex`.
It uses a two-column `article` class, not IEEEtran. The report adapts its
introduction/methods/results/discussion/contributions organization while using
IEEEtran's two-column page layout. The ruled title block, spaced author row,
italic affiliation, and left-aligned numbered sans-serif section headings follow
the EE316 template rather than standard IEEE conference heading typography.
The title-block identity follows the Team 8 design specification, with the document
type changed to final report; the date is generated at compilation with `\today`.

The report's tier analysis discusses convolution kernels under `T4/src/kernels/`
and the historical T2/T3 sources. It uses saved checker transcripts,
local submission metadata, source comments, and the design specification.
Section 2.1.2 also contains counters extracted directly from the
saved naive and T1 Nsight reports using NVIDIA's Python Report Interface
(`ncu-report` 2026.4.0). [Extracted evidence](T1_Nsight_Comparison.json) records
counter names/units, capture identities, source hashes and derived formulas.
All three profiles now use Tesla T4, FP32, dev set, batch 32, one iteration and
zero warmup. The naive and epoch-one columns use the new `Batch32` reports in
`T4/ncu-profile_reports/` (40 launches each); epoch two contains 45 launches.
Representative layers are matched directly, and aggregate comparisons use only
the common first 40 launches (19 convolution pairs, normalization and maxpool).
The checker comparison separately uses matched dev500, batch-32 runs with one
warmup and three timed passes.
Section 2.1.2 includes the supplied T0 and T1 epoch-one Speed of Light screenshots
with their roofline graphs. Dark blue LaTeX overlays highlight the SM-throughput/
duration rows, DRAM throughput, and achieved-performance points without modifying
the original PNGs in `figures/`. Captions and discussion distinguish SM utilization
from FP32 peak performance and explain the upward roofline shift at similar
arithmetic intensity.
It also includes a separate two-panel Speed of Light figure for the supplied
T1 epoch-one elementwise and epoch-two channel-warp **lowering** views.
Their displayed timing, SM throughput and DRAM throughput are highlighted and
discussed separately from GEMM. The epoch-one screenshot shows 2.68 ms, rather
than the matched table's 2.662528 ms; the original matched counters and calculated
speedup are retained unchanged.

Sections 2.2 and 2.3 adapt the team's
[T1-to-T3 optimization history on `jas-report`](https://github.com/juliansoh/EE524-ResNet18-Project/blob/jas-report/T1-T3-optimization-report.md),
cross-checked against the historical T2/T3 kernel sources, READMEs and checker
transcripts. Both sections include algorithm review, original-line-number
excerpts, launch/reuse explanations, performance comparisons and remaining
profiling requirements. Their T1-to-T2 comparison deliberately uses the notes'
separate 188.7 images/s T1 snapshot; it does not replace the other T1 results.
The 461.5 images/s T3 result belongs to historical `--conv igemm` K4, not a
fresh measurement of the later `igemm-reg` port. Missing matched NCU metrics
and frozen revision mappings are not inferred from the screenshots; the
T2/T3 analysis retains future-work discussion without TO COMPLETE blocks.

Sections 2.2.2 and 2.3.2 include the supplied T2 iteration-two and T3 NCU
Speed of Light/roofline and memory-workload screenshots. Original PNGs are
preserved under `figures/`; dark blue LaTeX overlays highlight key readouts and
bank conflicts. The analysis distinguishes aggregate throughput from FP32
roofline attainment, cache hit rates from utilization, and diagnostic speedup
estimates from measured gains. It records unresolved T2 load/store conflicts
(24,721/531,895) and T3 store conflicts (1,806,336), with future investigation
rather than a claim that the conflicts were fixed. Historical checker results
remain separate from the supplied kernel captures.

Section 2.4 summarizes all five T4 epochs using the five T4 checker transcripts,
current `T4/src/kernels/tensor.cu`, and directly extracted counters from all five
Tensor profiles. Section 2.4.1 focuses the detailed comparison on epoch one
versus epochs four/five rather than an epoch-by-epoch code walkthrough.
It distinguishes epoch five's successful bank-conflict elimination from the
slight throughput drop observed in the saved three-pass runs.
[T4 extracted evidence](T4_Nsight_Comparison.json) records source hashes,
counter names/units, capture coverage, checker provenance and formulas.
Its primary baseline is the batch-32 FP32 naive explicit-im2col capture used
in Section 2.1; Tensor uses FP16 operands and FP32 accumulation, so ratios
do not isolate precision from implementation. The original direct T0 profile
uses debug/batch 8 and is contextual only.
Each Tensor profile contains 40 total launches, including 33 convolutions.
Aggregate epoch comparisons use only the first complete batch: 20 convolutions
within the first 25 launches. Epoch five verifies zero shared load/store
conflicts across all 33 captured Tensor convolutions, not 40 convolutions.
Epoch four is not conflict-free.

Section 2.4 also references a separate, single-column appendix containing
five supplied Speed of Light screenshots: T1 explicit GEMM, T2 implicit GEMM,
T3 register tiling, and T4 epochs one and four. Each image is labeled, with a
dark blue LaTeX outline around the Duration row; the original PNGs are unchanged.
Their displayed durations are 7.57, 5.58, 3.75, 13.27, and 1.04 ms, respectively.
These screenshot readouts remain separate from the matched extracted tables:
the crops omit full capture metadata, and the T1 GEMM view excludes lowering.

The earlier RTX 2080 baseline metrics remain attributed to the design specification.
No GPU runs were performed locally while preparing the report.

Section 2.5 covers the T5 implementation: coalesced/swizzled Tensor delivery,
2-D FP32 register tiling, fused normalization/stem/maxpool, warp-based support
kernels, downsample overlap, CUDA Graphs, and timed near-tie FP32 refinement.
It includes batch-32 NCU convolution and support-kernel comparisons and the
official course Tesla T4 grading result from run `20261215T015828Z`:
T5 at 2385.8 images/s, batch 128, VALID, with 3925/3925 exact validation
top-5 rows; qualified T4 reaches 824.2 images/s. These official results are
kept distinct from the earlier batch-32 development snapshots. The T5
optimization iteration count is recorded as one because no iteration history
is documented.

## Finish before submission

Additional profiling, rooflines, and missing layer timings must be verified
rather than inferred. The T0/T1 epoch-one Speed of Light
screenshots and overview rooflines are already included. In particular:

- Link qualified T4/T5 grading results to their frozen submission archives.
  The earlier local archive in `T4/submissions/` declares tier 1, not tier 4.
- Preserve the distinction between historical unrefined FP16 failures and
  the qualified T4/T5 paths, which include timed near-tie FP32 refinement.
- Preserve the historical T3 mapping: its `--conv igemm` is K4 register tiling;
  that design is exposed as `--conv igemm-reg` in the current T4 workspace.
- Preserve the verified capture coverage when reporting zero conflicts:
  epoch five proves zero conflicts for 33 convolutions within 40 total
  launches; epoch four remains nonzero.
- Add matched frozen-code benchmarks, full validation, per-tier/per-kernel NCU
  exports and rooflines, actual team contributions, and final submission identity.

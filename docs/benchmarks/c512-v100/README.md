# C512 FP64 weighted contraction on eight V100s

The second batched multiply in the both-centers weight update was the largest GPU kernel cost in the most expensive CWCG substage. On the frozen benchmark stack, selecting cuBLAS algorithm 0 reduced the first CWCG call's full `weighted_x` wall time by 6.686 s (16.5%). This figure applies to one substage of one contraction.

## Setup

SAI, one node with eight 32 GiB V100s, eight MPI ranks in a 4 x 2 grid, three physical CPU cores per rank, CUDA 12.9.1. The C512 DZP driver used real Gamma-point screening, six frequencies, FP64, and the same physical input for both implementations. The profiling, intermediate tensor checks and four-run comparison used LibGDLA `751355b` with an experimental compact CT panel enabled on both sides, LibDDLA `291b9ef`, and LibRPA `wc_gamma@fb739fa` with its Gamma routing patch. This draft ports the weight algorithm selection to upstream `fe59d92`. The final section reports a separate two-run test of that port with `GDLA_EXPERIMENT_WEIGHT_ALGO0` unset and set to `1`.

## Why this multiply

Job 3347313 captured the complete first chi0 and CWCG calls on all eight ranks with Nsight Systems. The first CWCG call took 101.78 s (median rank). Its both-centers update took 23.16-23.18 s across ranks. Kernel-to-runtime correlation IDs associated each launch with its position in the batch. Every rank launched each multiply 3,328 times. The first multiply occupied 2.50-2.55 s per rank and the second occupied 9.30-9.44 s. Each rank retained 10,289,152 of 16,777,216 possible cell contributions (61.33%). The candidate keeps those cells and their batch sizes.

The second multiply uses column-major M=N=13, K=793, beta=1. The candidate calls `cublasGemmBatchedEx` with FP64 inputs, FP64 output, `CUBLAS_COMPUTE_64F` and `CUBLAS_GEMM_ALGO0`. The baseline uses `cublasDgemmBatched`. Both use the same operands and leading dimensions. GPU activity and MPI intervals overlap. The stage table reports their intersection explicitly.

[Per-rank kernel times](weight-kernels.csv) | [Stage wall times and GPU/MPI overlap](trace-stages.csv)

## Timing and numerical checks

Job 3350715 ran both implementations on the same input in reference-then-candidate order for the first EXX and CWCG calls. Each rank recorded CUDA events on 52 of 3,328 target batches. Device times below are medians across ranks of the per-rank sample means. The stage wall times include panel handling, communication, both multiplies and accumulation.

| Call | Baseline ms/sampled batch | Candidate ms/sampled batch | Baseline weighted_x (s) | Candidate weighted_x (s) |
|---|---:|---:|---:|---:|
| EXX | 2.827 | 0.901 | 39.592 | 33.445 |
| First CWCG | 2.842 | 0.851 | 40.442 | 33.756 |

The distributed output maps were matched by key and shape. Comparing every element against the baseline gave the following errors. Per-rank limits were max absolute error <= 1e-10 times max(1, baseline max absolute value) and relative L2 <= 1e-11.

| Output | FP64 elements | Max absolute error | Global relative L2 |
|---|---:|---:|---:|
| EXX | 44,302,336 | 4.441e-16 | 9.808e-17 |
| First CWCG | 44,302,336 | 2.109e-14 | 1.982e-14 |

The driver completed all six chi0 and twelve CWCG contractions. All 1,805 final QP energies agreed with the existing reference at the driver's five printed decimal places. The verification driver reran two contractions and included sampling. The separate same-allocation A/B/B/A job (3350716) provides the end-to-end performance and memory comparison.

[Worst tensor elements and norm errors](tensor-errors.csv)

## End-to-end results on the frozen CT-panel stack

Job 3350716 completed four six-frequency drivers in A/B/B/A order in one eight-V100 allocation without a profiler. A is the frozen CT-panel baseline and B enables algorithm 0 for the measured weight multiply. Each run used the same staged input, bindings and device mapping.

| Wall time or sampled peak | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Driver (s) | 2355.3298 | 2268.0272 | 2268.8238 | 2355.4611 |
| CWCG, twelve contractions (s) | 1231.0731 | 1155.9260 | 1152.5829 | 1231.0982 |
| Chi0, six contractions (s) | 576.8089 | 571.1652 | 574.5523 | 574.2696 |
| EXX (s) | 110.8949 | 104.3689 | 104.3615 | 110.8661 |
| Sum of simultaneous rank RSS (GiB) | 124.902 | 124.812 | 124.907 | 124.870 |

The forward and reverse comparisons saved 87.30 s and 86.64 s respectively, averaging 3.69% of driver wall time. Twelve CWCG calls accounted for 76.83 s of the mean reduction. Each GPU had the same sampled peak in all four arms (GPU 0 through 7: 13782, 11708, 11564, 11632, 11652, 11624, 11608, 11560 MiB). GPU memory and rank RSS were sampled about every two seconds. All seven printed columns matched for all 1,805 QP states in each arm. These two pairs share one node and allocation.

## Retest of the port on upstream master

Job 3368127 built the PR source at `4ccf8ca` for V100 with CUDA 12.9.1. Job 3368128 ran the complete C512 driver twice on eight V100s in the same allocation, first with the flag unset, then with `GDLA_EXPERIMENT_WEIGHT_ALGO0=1`. The eight ranks loaded the same shared library in both runs. A cuBLAS API counter recorded zero matching algorithm-0 batches with the flag unset and 43,264 per rank with it enabled (346,112 total).

| Metric | Off | On |
|---|---:|---:|
| Full driver (s) | 2457.0221 | 2380.2174 |
| CWCG, twelve calls (s) | 1325.5301 | 1248.3751 |
| EXX (s) | 118.4011 | 111.8677 |
| Chi0, six calls (s) | 572.6925 | 576.8053 |
| Sum of simultaneous rank RSS (GiB) | 124.960 | 124.847 |

The driver saved 76.80 s (3.13%) in this single off/on pair. All seven printed columns agreed for all 1,805 QP states. Sampled peak memory was identical per GPU. The full intermediate tensor comparisons and reverse-order repeats above were performed on the frozen CT-panel version.

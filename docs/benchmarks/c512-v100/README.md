# C512 FP64 weighted contraction on eight V100s

The second batched multiply in the both-centers weight update was the largest GPU kernel cost in the most expensive CWCG substage. On the frozen benchmark stack, selecting cuBLAS algorithm 0 reduced the first CWCG call's full `weighted_x` wall time by 6.686 s (16.5%). This figure applies to one substage of one contraction.

For the rebased implementation, see the [ordinary exchange and paired dispatch tests](#rebased-cuda-and-hip-implementation).

## Setup

SAI, one node with eight 32 GiB V100s, eight MPI ranks in a 4 x 2 grid, three physical CPU cores per rank, CUDA 12.9.1. The C512 DZP driver used real Gamma-point screening, six frequencies, FP64, and the same physical input for both implementations. The profiling, intermediate tensor checks and four-run comparison used LibGDLA `751355b` with an experimental compact CT panel enabled on both sides, LibDDLA `291b9ef`, and LibRPA `wc_gamma@fb739fa` with its Gamma routing patch. The original port targeted upstream `fe59d92`. The historical retest below reports a separate two-run test of that port with `GDLA_EXPERIMENT_WEIGHT_ALGO0` unset and set to `1`.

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

## Historical retest of the port based on `fe59d92`

Job 3368127 built the PR source at `4ccf8ca` for V100 with CUDA 12.9.1. Job 3368128 ran the complete C512 driver twice on eight V100s in the same allocation, first with the flag unset, then with `GDLA_EXPERIMENT_WEIGHT_ALGO0=1`. The eight ranks loaded the same shared library in both runs. A cuBLAS API counter recorded zero matching algorithm-0 batches with the flag unset and 43,264 per rank with it enabled (346,112 total).

| Metric | Off | On |
|---|---:|---:|
| Full driver (s) | 2457.0221 | 2380.2174 |
| CWCG, twelve calls (s) | 1325.5301 | 1248.3751 |
| EXX (s) | 118.4011 | 111.8677 |
| Chi0, six calls (s) | 572.6925 | 576.8053 |
| Sum of simultaneous rank RSS (GiB) | 124.960 | 124.847 |

The driver saved 76.80 s (3.13%) in this single off/on pair. All seven printed columns agreed for all 1,805 QP states. Sampled peak memory was identical per GPU. The full intermediate tensor comparisons and reverse-order repeats above were performed on the frozen CT-panel version.

## Rebased CUDA and HIP implementation

The selector is off by default. Set `GDLA_EXPERIMENT_WEIGHT_ALGO0=1` for
ordinary real Γ atom-pair contractions with 13 orbitals and 61 auxiliary
functions on every atom. A successful distributed dense signed pair uses
a different term-22 product. These tests isolate `raw_exchange`. The driver
percentages above apply to the earlier LibRPA and LibGDLA revisions.

### Protocol

Compare `d991f8f` (A) to `1bc21df` with the selector enabled (B). Both
use the same LibDDLA library, CUDA 12.9.1, NCCL, FP64 and one MPI rank
per 16 GiB V100-SXM2. Each rank has four physical cores and four OpenMP
and OpenBLAS threads. Each size uses one node and one allocation with
fresh MPI processes in A/B/B/A order. Time the slowest rank through
device synchronization, excluding input setters and output comparison.
No profiler or API counter runs inside the timing trials.

Use synthetic inputs with zero-based atom indices and no basis reordering.
For N = 256 or 512, keep C when `(37*a + 17*b) % N < 157*N/256` and
supply every W and G block. For each tile set `i = (a+b) % 61` and
`value = ((17*k + 11*i + seed) % 71 - 35) * 1e-4`. Use the linear offset
for k in C and row plus column in W and G. Seeds are 13, 7 and 19.
This reproduces the basis dimensions and 61.33% C coverage with synthetic
values and connectivity. Compare all keys, shapes and finite FP64 elements
against the first A output. Require relative L2 ≤ 1e-11 and maximum
absolute error ≤ 1e-10 times the largest absolute reference element.

Separate 64-atom checks used 39 C partners per atom and a second G seed
of 43. Counting matching successful cuBLAS calls gave 64 per rank with
the switch on and zero with it off. With automatic pairing and the switch
on, the audit confirmed the distributed dense route on both grids, zero
matching calls and exact agreement for both signs. The CPU reference
and CUDA tests passed, including `weight_algo0_gpu_1`. Five single-rank
CPU/HIP cases passed with the switch set on gfx906.

### Raw exchange results

| Synthetic case | Measurement | A mean (s) | B mean (s) | Time saved | Max relative L2 | Sampled node RAM (GiB) | Busiest GPU (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| [C256, 4 GPUs](rebased-c256.csv) | first | 19.566 | 17.072 | 12.75% | 3.16e-16 | 5.28 | 4.00 |
| [C256, 4 GPUs](rebased-c256.csv) | warm | 17.669 | 15.999 | 9.45% | 3.16e-16 | 5.28 | 4.00 |
| [C512, 8 GPUs](rebased-c512.csv) | first | 68.656 | 61.661 | 10.19% | 3.98e-16 | 23.50 | 7.10 |

Each mean covers two runs per arm. C256 used two calls per process
(first and warm), while C512 used one. The CSVs report per-run values,
including maxima of cgroup memory.current and per-device GPU usage sampled
every two seconds. The table takes the largest sample across the four
runs at each size. A continuous node high-water mark was unavailable.
For C512, the largest node sample was 23.17 GiB in A and 23.50 GiB in B.
Every GPU had the same sampled peak across the four runs of its size.

For a modeled GEMM work count, let p = 13, u = 61 and z = 157 N / 256.
The six orbital products and two auxiliary products over retained
triples, plus two local auxiliary products per pair, cost
`2 N² [z (6 p³ u + 2 p² u²) + 2 p² u²]` FLOPs. Divide by the collective
wall time and GPU count. The nominal FP64 reference is 7.834 TFLOP/s per
GPU at 1530 MHz with 80 SMs, 32 FP64 lanes per SM and two FLOPs per FMA.
Separate cuBLAS DGEMM controls used the same device model and concurrency
on other nodes, device-resident square NN products of order 2048, 4096
and 8192, two warm-up groups and five timed groups of three. The best
median over the slowest GPU in each group was at 8192 on both layouts.

| Case | TFLOP per call | TFLOP/s/GPU A → B | % nominal A → B | DGEMM TFLOP/s/GPU | % DGEMM A → B |
|---|---:|---:|---:|---:|---:|
| C256 first | 42.593 | 0.544 → 0.624 | 6.95 → 7.96 | 7.708 | 7.06 → 8.09 |
| C256 warm | 42.593 | 0.603 → 0.666 | 7.69 → 8.50 | 7.708 | 7.82 → 8.63 |
| C512 first | 340.086 | 0.619 → 0.689 | 7.90 → 8.80 | 7.719 | 8.02 → 8.93 |

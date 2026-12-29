# Choosing a tensor contraction path

Start with the row that matches the operation and cell. Set the same options
on every rank before `set_parallel`. Repeat setup with a fresh solver for each
comparison. An application that chooses a layout or symmetry explicitly can
override the environment. These are LibGDLA controls. Check that the host
application actually calls the corresponding LibGDLA solver.

| Workload | First comparison | What to check |
|---|---|---|
| [Periodic χ₀](#periodic-polarizability) | Compare `local-y` and `shared-x` with symmetry off | Did ranks actually exchange X? How much memory did they use? |
| [Periodic GW](#periodic-gw) | CPU panel width or GPU result placement | Can the next stage consume device blocks directly? |
| [Real Γ χ₀ on GPUs](#gamma-polarizability-on-gpus) | Tiled vs. mode 3 for uniform bases | Check the selected mode before tuning grouping or caching. |
| [Real Γ GW](#gamma-gw-and-paired-signs) | CPU dense panels or a pair of signed GPU contractions | Did the application call the paired API and did it return true? |

Use the same C coefficients, W interaction, signed Green functions G, screening
thresholds and cell for every comparison. Keep an unoptimized result for
[validation](#checking-a-change). Changing a screening threshold can change the
answer. Treat it as a separate accuracy study.

## Shared periodic planning

For changes to the set of reachable C–G products, start in
[`periodic_planning.hpp`](../include/gdla/contractions/detail/periodic_planning.hpp).
Both Loop3 (GW and EXX) and χ₀ use the same planner on host and device.
It reads unique, screened translations in the canonical cell. For a fixed
intermediate atom, let C and G contain m and n translations on a grid of
N cells. If m + n > N, every relative translation is reachable, since C
intersects every shifted copy of G or −G. At equality a cell can still be
absent. The sparse path enumerates the actual sums or differences. This
shortcut only determines which blocks exist. The product kernels still
accumulate all contributing terms.

Loop3 places intermediates and outputs on a 3D atom grid on host and device.
A device accepts a rank load 25% above the mean. The host accepts 5%, and
only a grid that keeps atom pairs on fewer ranks. Otherwise it balances
bytes, as for the inputs. The grid search scores rank loads before
constructing the winning directory. χ₀ uses the device grid or a translation
plan that accounts for closure work, held C and the device output budget.
Output sectors restrict final keys. Intermediate products may still
require translations outside those sectors. Both solvers use the same
capacity check in scalar elements, with separate host and device limits.

### Where to change a contraction

A GW stage describes its input fields, which input varies with the time
sign, and which product can be reused. Edit `operands` and the three
producer/consumer groups in
[`periodic_products.hpp`](../include/gdla/contractions/detail/periodic_products.hpp).
The groups define the attachment order for the host and the slice
indices for compact GPU GW. The stage numbers also index device profiles.
The general crossed Loop3 contraction has its own stage outside those
seven indices.

For example, both paired paths use `share_wc` for Close22. A C block
selected for direct evaluation must stay out of the shared product on
both paths. The CPU also checks the workspace and cost of a particular
shape. GPU scratch limits and queue lifetimes are local to the device.

In [`periodic_loop3_core.hpp`](../include/gdla/contractions/detail/periodic_loop3_core.hpp),
`visit_intermediate` binds C, W and G to the sparse join.
`StageReads` binds each input directory once and skips consecutive
duplicate reads for the same destination while building transfer sets.
All arithmetic terms still reach the product kernels. The CPU
can retain them between batches, while compact GPU GW can combine
them across stages and exchange a slice at a time. A shared dependency
does not require identical message sizes or synchronization.
`plan_gw_mirrors` selects representatives in translation order or by
owner load. The host and downloaded device outputs use the same
adjoint and return route. Device-only outputs bypass that route.

### Assigning χ₀ work

Both mixed-atom host rounds and single-atom device windows call
`assign_chi_window` in
[`periodic_chi_products.hpp`](../include/gdla/contractions/detail/periodic_chi_products.hpp).
Device batches that combine restricted producers use the same
`assign_chi_panel` rule with a payload cost to bound the exchange.

For shared χ₀ X, only ranks holding the corresponding C may produce a
panel. Symmetry images can use a representative in the same exchange,
including one computed by another rank. With unrestricted producers the
host starts with largest-work-first assignment and the device with cyclic
assignment. A second assignment gives each successive panel to the rank
with the least estimated GEMM work. It is used only if the maximum work
drops and neither the largest producer segment nor the largest receive
volume grows. The estimate for a real panel with m rows, n columns and
reduction width k is 2mnk FLOPs and mn exchanged elements. The complete X
buffer size stays fixed. Identical signed G directories can share dependency
lists, while the two numerical fields are transferred and evaluated separately.

## Periodic polarizability

`PeriodicPolarizability<T>` assigns each screened C or G tile to one MPI
rank. All ranks hold the directory of keys and owners. In `cal_chi0s()`,
each rank caches packed C for the sites it needs and fetches the required
tiles of both signed G fields. These subsets can overlap across ranks.
With the translation grid, short atom pairs go whole to the rank of their
right atom, and with shared X a rank holds the C of only some atoms. See
[the README](../README.md#periodic-polarizability) for the owners, the
cuts used when they are unbalanced or exceed the device output budget, and
when the C cache drops atoms.

For shared X on a GPU with distributed C, a long translation grid can
supply many panels for each of a few atoms. A complete atom then uses one
exchange when it fits the X arena, has at least as many panels as ranks,
and has at least two C owners. The solver assigns its panels only to those
owners. This avoids revisiting the same partner in several mixed batches.
All atoms must pass these checks and there must be fewer atoms than ranks.
Sector restrictions, star restoration and shorter rows keep the mixed plan.

The layouts below change how ranks form the intermediate products X and Y.
A CPU rank holds one round of X at a time. With shared X, each rank computes
part of every round and the ranks gather it. A GPU rank produces X in
batches that fit its device budget, with or without shared X. See
[memory budgets](#memory-budgets).

| `LIBGDLA_PERIODIC_CHI0_LAYOUT` | When to try it | Constraint or cost |
|---|---|---|
| `atom-pair` | Establish a reference with atom-pair ownership and no X exchange. | Ranks can repeat work. This is the GPU default without an X transport. |
| `local-y` | Keep that ownership and form Y only for local outputs. Try this when shared X costs too much memory or communication. | X is still computed locally. |
| `shared-x` | Spread translations across ranks when many outputs reuse X. This is the CPU default and the GPU default with `GDLA_HAS_SHARED_X=1`. | A GPU build without device transport for X rejects an explicit request at setup. |

**GPU build.** Check for `GDLA_HAS_SHARED_X=1` in `gdla/gdla_config.h`.
[CMake](../cmake/AtomPairGPU.cmake) checks for both `ddlaBroadcast` and
`ddlaExchange` in the matching GPU build of LibDDLA. Two transports can
enable shared X.

- **MPI** requires `GDLA_ENABLE_GPU_AWARE_MPI=ON` and a verified device-aware
  MPI runtime.
- **CCL** requires `GDLA_ENABLE_NCCL=ON` (CUDA) or `GDLA_ENABLE_RCCL=ON`
  (HIP). Build LibDDLA with `DDLA_USE_CCL=ON` and verify `DDLA_HAS_CCL=1`
  in `ddla/ddla_config.h`.

Compare `local-y` and `shared-x` in separate launches of the same application.
Remove any explicit layout and symmetry selections in the caller first.

```bash
export LIBGDLA_PERIODIC_CHI0_SYMMETRY=off
export LIBGDLA_PERIODIC_CHI0_LAYOUT=local-y
# Run the application and record time and peak memory.
export LIBGDLA_PERIODIC_CHI0_LAYOUT=shared-x
# Repeat if the build supports this layout.
```

The API choices for `atom-pair`, `local-y` and `shared-x` are
`use_translation_grid(false)`, `use_local_crossed_half()` and
`use_translation_grid(true, true)`, respectively.
`use_translation_grid(true)` alone distributes translations without sharing X.
After `cal_chi0s()`, inspect `chi.last_dispatch()`. A true `translation_grid`
can coexist with `shared_x == false`. Exchange requires multiple ranks,
identical left-atom sets and, on GPU, device output buffers on every rank.
Otherwise each rank computes its own X.

For logging from LibRPA, both Gamma and periodic solvers expose
`chi0_dispatch()` after `cal_chi0s()`. Its `layout` and `transport` fields
are string literals. Gamma GPU reports `dense-half-products` or
`atom-pair-tiled` after choosing a feasible plan. Periodic shared X on
the GPU reports `shared-x` with `ccl` or `gpu-aware-mpi` when the device
exchange runs. On the CPU, use `last_dispatch().shared_x` to distinguish
X sharing within the `translation-grid` layout. A successful periodic
call with no output support resets both strings to `none`. A failed call
retains the last completed result and its dispatch.

On the resident GPU path, the direct closure caches the closing site's
coefficients in (partner AO, AO, auxiliary) order. Each reduction slice
then reads a contiguous matrix across all active outputs. The two products
stay batched. The permutation is a plain transpose even for complex inputs.

### Memory budgets

The MgO k888 results in the [README](../README.md#periodic-polarizability)
used the defaults; the 32- and 64-atom cells raised the output budget. `set_parallel` reads the budgets of the selected backend.
Each must be a finite positive number of MiB, or `set_parallel` throws on
every rank. Every rank uses the smallest value set on any rank.

| Variable | Default | Effect |
|---|---|---|
| `LIBGDLA_PERIODIC_CHI0_X_ROUND_MIB` | 1024 | Caps one CPU round of X. A translation larger than a round is split between its tiles, one partner atom at a time, so every round still feeds every output. Only a single X tile larger than the budget makes a round exceed it. Smaller rounds lower peak memory and add exchanges. |
| `LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB` | 2048 | Caps the GPU arena of X and Y. Each X batch leaves room for Y: one atom pair's with translation-grid and local-y, the rank's whole Y with atom-pair. |
| `LIBGDLA_PERIODIC_CHI0_DEVICE_OUT_MIB` | 1024 | Holds the outputs a rank owns on the device. Only outputs that get a term are planned, and the translation-grid planner prefers owners that fit. If no candidate fits, `cal_chi0s` throws on every rank and keeps the previous χ₀. The MgO 32- and 64-atom cells on four DCUs needed 2048 and 4096 MiB. |
| `LIBGDLA_PERIODIC_CHI0_C=left` | unset | Keeps one packed C layout on a CPU rank and gathers right-hand windows per neighbour. Saves one copy of C; MgO k888 took 2.6% longer. |

To see where memory goes, set `LIBGDLA_CHI0_MEMORY` on every rank before
`set_parallel`; `set_parallel` throws if only some ranks set it. Each call
then prints on standard error the peak bytes of each internal buffer class
over the ranks, stage times, and the timeline of the rank with the largest
host peak. With NCCL or RCCL the report waits for each X exchange, so its
time is charged to the exchange. Normal runs skip this extra synchronization. The
ledger counts the solver's own buffers during the call, not
process RSS or all device memory, and leaves out the stored inputs and the
previous result. Use the node monitor or `/proc` for RSS. The report adds collective calls, so
leave it unset for timing runs.

### Reusing periodic plans across time points

Both `PeriodicPolarizability` and `PeriodicGW` expose `last_plan()` after
a successful contraction. It reports `reused`, the global number of
planned output blocks (`outputs`, before χ₀ mirrors), and rank-local
`seconds` for the dependency and ownership plan, including cache lookup.
The times include any existing agreements in that phase. They exclude
numerical contraction, input setters and explicit calibration.

χ₀ retains one plan across calls on either backend. Exact C and signed G
directories, including MPI owners, must match. A change in whether the
current call can omit mirrored blocks also invalidates the plan. This can
happen with unchanged keys when switching between ordinary and checked
spinor calculations. The solver retains output ownership,
mirror pairs, producers and the requests this rank sends or receives.
Numerical blocks, packed coefficients and device addresses are separate.
Changing sector selection or parallel setup drops the plan. Empty input
and failed planning also clear it. GPU memory budgets, local half panels
and per-sign buffers are still checked or built at execution time.

### Paired time signs

CPU and device planners share X column generation, panel sizes and
the window boundary rule. A CPU window groups translations and a
resident window groups partners within an atom. A group that cannot
fit by itself is split at task boundaries. The device arena remains a
hard limit. If both screened G directories agree on keys and owners,
the two signs reuse the X and Y plans and storage within one call.
Device closures start with the right C panel retained from the previous
batch or sign when available. This avoids a transpose without another
device buffer. Each sign still packs its own G values and overwrites the
half products.
Unequal directories use separate plans.

### Crystal stars for X

After `set_parallel`, the real or complex FP64 periodic solver accepts a collective
`set_x_stars(std::move(stars))` call. The default is an empty plan.
Construct `PeriodicPolarizability<T>::XStars` on every rank. Each
`add_axis(n, element)` returns an axis ID for a square matrix with
destination rows and source columns. The callable `element(i,j)` supplies
a matrix entry. Pass these IDs to
`add_image(target, source, aux_A, ao_K, ao_A)` in the storage order of
`X(A,K,V)`. Keys are `{A,K,Vx,Vy,Vz}` with centered periodic translations.

With `T = std::complex<double>` the matrices can include complex spinor
phases. The optional sixth argument of `add_image` defaults to false.
Set it to true for an antiunitary operation. This conjugates the source
once before applying the three matrices. Supply the matrices in the
basis and gauge of the stored X, including any dual representations.
The library does not derive spin rotations from atomic positions.
The real solver rejects nonzero imaginary coefficients collectively.

Only map images with the same ordered atom pair. Sources must be direct
and the same plan must be built on every rank. For each sign the solver
retains the original CPU rounds or device batches. It skips an image GEMM
only when its source is present in the same window, exchanges direct
results if X is shared, and restores images locally before either closure.
`last_dispatch().restored_x` counts images restored on that rank across
both signs. Shared ranks can reconstruct the same images.

The caller must ensure the screened C and G fields obey those rotations.
Check against direct contractions for the same input, cutoffs and gauge.
Use an empty plan to turn the optimization off. Rebuild the GPU library
and its template consumers together when adding this API.

### When is mirroring valid?

Keep `LIBGDLA_PERIODIC_CHI0_SYMMETRY=off` (default) unless **each sign**
satisfies the chosen relation at **every time point** after folding and
screening. If input construction does not guarantee it, verify both fields
before each contraction. Check the retained keys and block values against
their partners at the wrapped negative translation, including blocks that
map to themselves. Sampling a few times cannot establish this for a sweep.

| Value | Required input relation for each sign | Method before setup |
|---|---|---|
| `transpose` | `G_IJ(R) = transpose(G_JI(-R))` | `chi.use_transpose_symmetry()` |
| `hermitian` | `G_IJ(R) = adjoint(G_JI(-R))` and every C is real | `chi.use_hermitian_symmetry()` |

**Explicit mirror modes assume the stated G relations.** A wrong choice can silently
change χ₀. Complex G generally distinguishes transpose from conjugate
transpose. Hermitian mode rejects nonreal C. For real scalars the two modes
coincide. Mirroring saves work in the final contractions while leaving the
half-products intact. Inspect `transpose_symmetry`, `conjugate` and the local
`mirrored` count. The rank computing a mirror pair returns both blocks, so
compare outputs by global key across ranks.

For complex FP64 GPU half-products, a collective check on folded C
selects a real coefficient cache when every coefficient is finite and
has zero imaginary part. Each G panel uses twice as many real rows
to keep its real and imaginary components in one DGEMM. A panel whose
doubled row count would overflow the BLAS integer uses complex GEMM.
The resident direct closure also packs the right panel as real scalars.
It splits each complex row of the first product into real and imaginary
rows in the released X staging space. One batched DGEMM accumulates
both rows with the same real C. The output keeps earlier signs and X
batches and returns to interleaved storage before crossed terms run.
Complex C keeps the complex closure. Replacing or freeing C invalidates
both caches. Temporary host packing is limited to 8 MiB. This optimization
does not require a mirror relation between Green functions.

The collective `cal_chi0s_spinor()` checks the folded and screened G
fields on every call. It requires real C and matching reversed support
at each sign. If both fields are Hermitian it returns adjoint mirrors.
If both are skew-symmetric under transpose and cell reversal, the two
minus signs cancel in each bubble and it returns transpose mirrors.
A mixed relation or a failed check keeps both orientations. For each
sign, the maximum absolute residual must be at most 1e-11 and at most
1e-8 times its maximum magnitude. Check the dispatch and the numerical
error after analytic continuation. The ordinary `cal_chi0s()` call
keeps its own symmetry policy.

### Crystal output sectors

`set_symmetry(true, sectors)` selects a set of periodic output keys before
mirror pairing. Both CPU and resident GPU plans trace these outputs back
to the half-products separately for each time ordering. For an owned
`(A,B,R)` the crossed product needs `X_AB(R)` and `Y_BA(-R)`. When the
outer G contains `G_AB(R)`, retain `X_AJ(R+T)` for every surviving
`C_BJ(T)`, wrapping the translation to the periodic cell. A shifted key
may lie outside the selected sectors. Shared X uses the union over output
owners so that every rank generates identical panel offsets. Screening
the inner G may remove a column only if no C–G path reaches it.

Count the remaining columns separately from the output blocks. Dense C
neighbourhoods can still require most X columns. The solver leaves
restoration of omitted crystal images to the caller.

## Periodic GW

Use `GW::use_atom_pairs(ao, aux)` for real multi-cell GW. The Γ dense-block
layout rejects a non-unit period. Use `PeriodicGW<T>` directly for complex
FP64, explicit panel sizes or device output.

For real or complex periodic GW with active crystal sectors, call
`set_x_stars(std::move(stars))` after `set_symmetry(true, sectors)` on every
rank. `PeriodicGW<T>::XStars` uses [the χ₀ axis convention](#crystal-stars-for-x)
for both C-G half-products. The GW solver handles the internal permutation
of the AO axes. Supply only operations respected by C and **both** signed G
fields after screening. Resetting symmetry or parallelism clears the plan.

The CPU path restores an image when its representative has the same owner.
The compact GPU path additionally requires a packed C-G panel and a
representative in the same resident slice. All other products use the
direct contraction. `restored_x_blocks()` counts the local reconstructions
of the last contraction, including repeated builds of the same intermediate
and both signs of a paired call.

#### Calibrated GW placement

For automatic calibration call `auto weights = gw.calibrate_cost_model();`
collectively once after `set_parallel` and before the first solve. The
returned weights are already installed. A 256-square GEMM, one matrix
copy and a simultaneous send/receive with ring neighbors run on the
selected backend (BLAS and MPI or device GEMM, device copy and CCL).
Each probe discards a warmup and takes the median of three maximum-rank
times. The transfer weight is zero on one rank. Owned and imported data
each use one measured local copy cost, with traffic charged separately.
These are machine-specific estimates. Tile shapes, cache residency and
network topology can vary from the probe. Calibration and full graph
scoring have a startup cost, so they are opt-in. Save the weights for
other compatible solvers to avoid repeating the probes.

Call `gw.set_cost_model({flop, transfer_byte, local_byte, remote_byte})`
collectively after `set_parallel` to compare byte-balanced, atom-grid
and row placements. Supply finite nonnegative seconds per unit for the
current machine, identical on every rank, with at least one positive weight.
The default skips this additional graph traversal. Explicit compact
layouts and output sectors retain their ownership. Repeating
`set_parallel` clears the weights.

`gw.placement_cost()` exposes the selected estimate when available.
Each rank contributes logical GEMM FLOPs, bytes sent and received once
per distinct peer and field tile, and the bytes of owned and imported
X and H. The planner minimizes the largest weighted rank time without
increasing the largest combined intermediate footprint relative to the
original placement. Ties keep the first layout. CPU solvers retain the
last placement (default or calibrated) while the C, W and G directories including
owners match. Numerical values are read from the current inputs.
Changing weights, symmetry or parallel setup clears this cache.
Pair-capable solvers
model two signs with a shared CᵀW even on single calls so output owners
remain consistent. A complex multiply-add counts as eight real operations.
Actual slicing, overlapping transfers, W-X reuse and padding can change
timings and peak memory. Check unprofiled runs before adopting weights.

- **CPU** starts at 32 terms per rank per panel. Complex PeriodicGW with
  active output sectors keeps the outer OpenMP team active on short
  panels. Use one active OpenMP level with OpenMP BLAS. Other panels
  with fewer output blocks than threads leave parallelism to BLAS.
  If many panels have too few blocks, try a larger third
  constructor argument, e.g. `PeriodicGW<double> gw(ao, aux, 64)`.
  Compare memory and time with the default. Avoid oversubscribing cores
  when several output blocks already run in parallel.
  For multi-rank CPU PeriodicGW, `LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB`
  controls the per-rank budget for immutable remote operands retained
  between panels in a stage. The default is 512 MiB. Set it to 0 for a
  comparison with temporary receives only. The setting must match across
  ranks at `set_parallel`. Paired calls can [stage a full exchange](#cpu-paired-gw).
  With panel-by-panel exchange each sender gets an equal share. The receiver
  charges both signs together for time-dependent blocks and at least
  4 KiB per entry. Unused space is allocated on demand. The budget excludes
  metadata, temporary receives, BLAS scratch and shared W·X products
  (up to 32 MiB of packed data per rank for Close21 or Close12).
  Measure peak memory as well as wall time when changing ranks per node.
- **GPU** starts at 256 terms and can grow to 1,024 based on a 64 MiB
  estimate for temporary and partial products. This estimate excludes
  other allocations. An explicit positive panel size replaces automatic
  sizing. Try smaller panels if scratch space limits the run.
- Periodic GPU GW requires device residency. Leave
  `LIBGDLA_PERIODIC_DEVICE_RESIDENCY` unset. Setting it to `0` is rejected.
  Multiple ranks require a CCL-enabled LibDDLA even with GPU-aware MPI.
  Reuse unchanged fields across calls. Replacing a field invalidates its
  cached remote blocks.
- Use `cal_Sigmas()` for a host consumer. For a GPU consumer,
  `cal_Sigmas_device()` skips the final download. Finish reading the
  borrowed pointers before the next calculation, setup or destruction.
  Call `download_Sigmas()` before using the current host result.
  See the [device callback](../README.md#periodic-gpu-device-residency).

### Real coefficients in complex CPU calculations

With active output sectors or a single density, complex FP64 PeriodicGW
checks the C tiles used by each rank after each exchange, including
received tiles. When every entry is finite and has exactly zero
imaginary part, LeftCG, RightCG and the first product of Pair11 can use
DGEMM. The real C factor multiplies adjacent real and imaginary columns
of G or W. RightCG first transposes G without conjugating it. This does
not depend on time reversal or discard small imaginary components.
Products can round differently from ZGEMM.

The packed coefficients occupy at most 32 MiB of payload per rank,
separate from the transfer cache. A failed check or larger payload keeps
complex multiplication for that exchange. A RightCG transpose above
4 MiB per worker also keeps that product complex. Packed values expire
after the exchange, even if the next call reuses its plan.

For single-density calls with default panel sizing, several local panels
use the same packed coefficients. A stage that needs more than one
[bounded exchange](#cpu-exchanges-per-stage) packs them again after
each one.

### Paired periodic CPU self-energy

For one absolute time, set C and W once and give the two G fields distinct
names. Both real and complex FP64 support this collective call.

```cpp
gw.set_Gs(g_plus, threshold, "+");
gw.set_Gs(g_minus, threshold, "-");
std::array<decltype(gw.Sigmas), 2> sigma;
const std::array<std::string, 2> names{"+", "-"};
if (!gw.try_cal_Sigmas_pair("", "", names, sigma)) {
    for (std::size_t i = 0; i < names.size(); ++i) {
        gw.cal_Sigmas({"", "", names[i]});
        sigma[i] = std::move(gw.Sigmas);
    }
}
```

Pairing is enabled on CPU by default. Set `LIBGDLA_PERIODIC_GW_PAIR=0`
on all ranks before setup to disable it. The call returns false without
changing either output if disabled or if the two screened G directories
are empty, missing or different. On success the array follows G name
order and `gw.Sigmas` retains the previous single result. An exception
publishes neither new result. Rebuild applications using these headers.

The CPU shares the schedule, C and W transfers, and the Pair11 CᵀW
product. Each worker accumulates both signs for the same output.
Close22 can share WC. Close21 and Close12 keep
separate W-X caches. Allow space for both signs of the current
intermediate, receive buffers, scratch and results. See the
[compact GPU path](#memory-limited-periodic-gpu-gw) for its separate layout rules.

#### CPU paired GW

For each stage, the CPU planner bounds the aggregate storage of the
operand directories, including locally owned blocks and both copies of
the varying field. Each reference costs at least 4 KiB. If that bound
fits the cache budget and neither the send nor receive bound exceeds
32,768 requests per rank, exchange only the required remote blocks
before evaluating local panels. With one rank the exchange is empty.
For a single exchange, only the local rank's stream needs reordering.
Close22 still accumulates each output in its original order. The
exchange uses a sorted set of references, independent of that order,
so owners can skip scoring different Close22 turn widths and gathering
the scores.

With all stage inputs available, the default local panel limit for
Close21 and Close12 is 128 terms to preserve the packed W·X budget.
Other stages take the largest per-rank term count divided by 16
(rounded down), clamped to 128–2048 terms. This lets a worker accumulate
several products into the same output before switching tasks.
When the complete directories do not fit, the planner tries [several
exchanges](#cpu-exchanges-per-stage). If those do not fit either, the
default is 32 terms with retention between exchanges. An explicit
constructor width applies to both paths but rules out several exchanges.

For example, with four MPI ranks per node,
`LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB=8192` allows up to 32 GiB per node
for retained inputs. Account for the other application allocations and
MPI buffers separately. Compare both wall time and the node high-water
mark with the default on the same input.

The paired Close22 product can share W·C across the two X fields. After
folding and screening, both backends keep (X·W)·C for blocks whose peak
absolute entry exceeds 16 times the upper median for the central atom.
CPU also checks work and workspace for skewed dimensions. Reassociation
can change rounding relative to two separate calls.

Set `LIBGDLA_PERIODIC_GW_CPU_TRANSPOSE=1` on all ranks before setup to
try transpose reconstruction for paired real CPU GW. The default is 0.
Both signed G fields and W must have complete reversed keys and satisfy
the transpose relation after screening. The maximum absolute residual
for each field must be at most 64 double-precision epsilons times its
maximum absolute entry. C must be finite. Otherwise both orientations
are computed. Explicit output sectors also bypass reconstruction.
For each distinct pair (I,J,R) and (J,I,−R), the solver evaluates one
representative and returns its transpose to the original owner.
Self-mirrors are evaluated directly. `restored_sigma_blocks()` reports
the global count per sign. Check numerical agreement and timings on
representative inputs before enabling this option in production.

Under the same transpose check, Close12 can read the LeftCG result
for each sign instead of building RightCG. This requires the same C,
G, coefficient axis and intermediate keys with identical owners. Each
call checks the current fields, even when it reuses a cached schedule.
Reversing the contraction can change rounding.

With the option enabled, Close22, Close21 and Close12 can also retain
remote X, W and C blocks across consecutive stages when the operands
are identical and the full stage fits the exchange limits above. The
same per-peer cache budget covers both signs. If a transpose check
fails, Close22 and Close21 can still share inputs, but Close12 uses its
own intermediate. No blocks are retained across calls.

Close21 and Close12 can share a packed W·X product even when fewer
outputs remain than OpenMP threads. With the default panel width, a
panel is subdivided at W boundaries to keep the packed products within
32 MiB. Above this limit every output would form W·X again. A single W
above the limit still uses that worker-local fallback.

#### CPU exchanges per stage

Single densities, such as `cal_Sigmas()` for exchange, and signed pairs
use the same local panel limits for real and complex data, with or
without output sectors. The outer OpenMP team stays active when a panel
has fewer outputs than workers. With one rank there is nothing to exchange.

On several ranks each stage takes the smallest power-of-two number of
exchanges for which every rank meets the cache budget and the
32,768-request bounds. The planner counts only the remote blocks that a
rank reads, again at 4 KiB or more each, and both signs of a varying
block. Each exchange covers consecutive terms of the walk. In Close22
each W reads nearly all of X, so several exchanges tile its terms by up
to 16 groups of W and by the lattice cell of X. The planner keeps the
tiling that receives the least. Close22 also visits W by cell rather than
by atom pair. Ranks that own different pairs then compute similar
products between two exchanges instead of waiting for each other.
Receive buffers are freed before the next exchange, so they stay within
`LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB` per rank (default 512). A larger
budget reduces repeated transfers. If even one local panel per exchange
exceeds the budget, or the budget is 0, the stage keeps 32-term panels
with one exchange each. An explicit constructor width also keeps the
panel-by-panel exchange.

## Gamma polarizability on GPUs

These controls apply to real FP64 `Polarizability` with native GPU kernels.
Start with `GDLA_DENSE_CHI0=0` (tiled). Set `GDLA_DENSE_CHI0_AUDIT=1` for a
diagnostic run. Look for `GDLA_TILED_CHI0` or `GDLA_DENSE_CHI0` and its
actual `mode`.

Try `GDLA_DENSE_CHI0=3` for dense half-products with atom-pair closures.
Each atom must have the same orbital count (1–13) and the same auxiliary
count (1–61). The atom count must be at least the larger grid dimension
and at most 256. Other shapes fall back to tiled execution. Modes 1 and 2
are comparison paths with a dense and an atom-pair direct term respectively.
Neither enables mode 3's cache, grouping, reuse or packing controls.

| Option | Try it when | Activation check or limitation |
|---|---|---|
| `GDLA_CHI0_TRIANGLE=1` | Both signed G fields are nearly transpose symmetric. Works in tiled mode and mode 3. | The solver checks keys, residuals and an error bound at each time. If a check fails it computes both orientations. Look for `GDLA_CHI0_TRIANGLE active=1`. |
| `GDLA_CHI0_CACHE=1` | Mode 3 reuses C across times on the same grid. | Retains device panels and a host copy. Look for `hit=1` on a later call. Compare peak memory. |
| `GDLA_CHI0_J_GROUP` | Mode 3 has many small direct products. Compare widths 2, 4 and 8 against 1. | Other values use 1. Check `width=` for grouped runs. Wider groups change temporary storage. |
| `GDLA_CHI0_REUSE_Y=1` | Single-rank mode 3 with triangle enabled. | Reusing reversed X requires the tighter combined error bound. Check `GDLA_CHI0_REUSE_Y active=1`. |
| `GDLA_CHI0_PACK_OUTPUT=1` | Download cost matters and mode 3 actually uses the triangle. | HIP or single-rank CUDA only. Look for `GDLA_CHI0_PACK_OUTPUT active=1`. |

For a repeated time sweep with a uniform basis, replace `./run-chi0` with
your launch script and save each run's output separately. Start with other
tuning options unset. Use the literal value `1` for the boolean switches.

```bash
export GDLA_DENSE_CHI0_AUDIT=1
GDLA_DENSE_CHI0=0 ./run-chi0 >tiled.log 2>&1
export GDLA_DENSE_CHI0=3
./run-chi0 >dense.log 2>&1     # Check for mode=3 before continuing
export GDLA_CHI0_TRIANGLE=1
./run-chi0 >triangle.log 2>&1  # Check active=1 at each time
GDLA_CHI0_CACHE=1 ./run-chi0 >cache.log 2>&1
```

If the run stays tiled, skip the cache and grouping experiments. A triangle
failure leaves no upper-only output to pack. See the
[error bound](../README.md#paired-real-γ-cwcg-on-multiple-gpus).

## Gamma GW and paired signs

**CPU dense GW.** Select `gw.use_dense_blocks(ao, aux, 64)` first.
Compare the default (one block, blocking) with `gw.use_dense_panels(8, false)`,
then `gw.use_dense_panels(8, true)` to isolate the effect of overlap.
MPI progress during BLAS determines whether overlap helps. Custom panel
settings require a positive width and CPU dense Γ GW.

**GPU GW.** To process two G fields against the same C and W, store each G
under a distinct suffix and call the paired API. Enabling an environment
variable alone cannot combine two ordinary `cal_Sigmas` calls.

```cpp
// C and W have the default suffix. G has suffixes "+" and "-".
using namespace gdla::contractions;
std::array<Native, 2> sigma;
if (!gw.try_cal_Sigmas_pair("", "", {"+", "-"}, sigma)) {
    gw.cal_Sigmas({"", "", "+"});
    sigma[0] = gw.Sigmas;
    gw.cal_Sigmas({"", "", "-"});
    sigma[1] = gw.Sigmas;
}
```

On `true`, the paired call writes to the caller's array in G suffix order
and leaves `gw.Sigmas` unchanged. Read `sigma[0]` for `"+"` and `sigma[1]`
for `"-"`. On `false`, the solver declined the pair and left both entries
untouched. Only then fall back to ordinary calls, saving each result before
the next call overwrites `gw.Sigmas`. Handle or propagate exceptions from
invalid inputs or runtime failures as errors.

`can_try_Sigmas_pair()` only checks setup. See the
[paired reference test](../tests/public_dense_fixed.cpp).

| GPU configuration | How to select it | Input requirements |
|---|---|---|
| One rank | `use_dense_blocks(ao, aux, block_size)` and `use_gpu()` | At most 128 atoms, exactly 13 orbitals and 61 auxiliary functions per atom, all pairs present in C, W and both G fields. |
| Multiple ranks, uniform 13/61 | `use_atom_pairs(ao, aux)`, `use_gpu()` and `GDLA_MPI_DENSE_PAIR=1` | At least as many atoms as the larger grid dimension. Local tiles and panels must fit the device index limits. Explicit pairing allows sparse keys. |
| Multiple ranks, mixed auxiliary widths | `use_atom_pairs(ao, aux)` and `use_gpu()` | The two G fields have identical local keys after screening on every rank. The memory preflight must pass on all devices. |

The default tries the guarded 13/61 route or a mixed-width pair on
eligible grids. Set `GDLA_MPI_DENSE_PAIR=0` to disable both. Explicit
`1` keeps the mixed-width memory and key checks. An explicitly selected
super-atom layout takes precedence over either route.

For mixed auxiliary widths, the two contractions share the reversed
coefficients, W and each intermediate `C^T W` in H11. Both H fields
are live, while X and Y are built one sign at a time. The collective
preflight can decline the pair before either result is modified.
Measure both signs together, including preparation. A shared product
counts once when estimating executed work.

For the multiple-rank 13/61 path, `GDLA_MPI_DENSE_CACHE_C` defaults to 1.
Use `0` to compare per-call uploads when memory is tight or C changes often.
Set `GDLA_DENSE22_AUDIT=1` to check `GDLA_MPI_DENSE_PAIR` and
`GDLA_MPI_DENSE_C_CACHE rebuilt=`. `GDLA_MPI_DENSE_PANEL` defaults to 32
atoms and accepts 1–128, identical on every rank. It also controls dense
Γ χ₀ panels. Start a separate run when changing it to avoid confounding
the two measurements.

On one rank, compare `GDLA_TERM22_DENSE=1` and `GDLA_H11_DENSE=1` separately
on the paired path. `GDLA_TERM22_J_PANEL` (1–128) caps the dense 22 panel
subject to available memory. For ordinary atom-pair GW, `GDLA_DENSE22_PANEL`
(1–128, default off) requires the same complete single-rank shape above.
`GDLA_DENSE22_X=1` requires an active panel. These controls target different
calls. Look for `GDLA_DENSE22_ROUTE` to distinguish ordinary atom-pair
execution from the automatic fixed-size path (`dense_fixed=1`).

**Ordinary real Γ weighting on CUDA.** For uniform 13/61 inputs, set
`GDLA_EXPERIMENT_WEIGHT_ALGO0=1` to request cuBLAS algorithm 0 for the second
both-centers multiply (FP64, TN, 13 × 13 × 793, beta one). This applies to
ordinary atom-pair EXX and separate CWCG calls. The default is
`DgemmBatched`, also used on HIP, on CUDA before 11 and when cuBLAS returns
`CUBLAS_STATUS_NOT_SUPPORTED`. Other errors still propagate. See the
[V100 measurements](benchmarks/c512-v100/README.md) before enabling it.

**Distributed dense pairing.** A completed `GDLA_MPI_DENSE_PAIR n=...`
audit line means the two signs used a combined term-22 product that bypasses
the above selection. Leave the three symmetry controls unset for automatic
checks. On compatible grids the solver tests block-transpose symmetry of W
and both signed G fields. Set `GDLA_TEST_SYMMETRIC_CWCG=0` to disable the
mirrored closure, `GDLA_TEST_TRIANGULAR_TERM22=0` to disable both triangular
closures, or `GDLA_TEST_TRIANGULAR_H11=0` to disable only triangular H11.
The automatic route requires 80% coverage in each field, or at least 60%
in C with complete W and G fields, verified symmetry and both triangular
closures. It also checks workspace on every rank.

### Compressed far blocks of W

`GDLA_SIGMA_FAR_RANK=<r>` (default 0, off) contracts the blocks of W between
atoms that C does not couple in `r` functions per atom. All other blocks stay
exact. It applies to the super-atom path on GPUs. This is an approximation,
so compare the quasiparticle energies with a run without it.

- The functions come from the first W that is contracted with a set of
  coefficients and stay until C or `r` changes. In a time loop, start with
  the smallest time.
- It pays when many atom pairs are far. For hBN with 22 orbitals and about
  210 auxiliary functions per atom, far pairs are 55% with 288 atoms and 77%
  with 576 atoms.
- hBN with 288 atoms and `r = 36`: the gap changes by 0.4 meV and states from
  10 eV below to 10 eV above zero by at most 6 meV. Above 20 eV the error
  reaches 0.3 eV and more. With `r = 64` the first two numbers are 0.04 and
  2 meV, but nothing is gained in time.

### Direct term of the Γ polarizability

On GPUs, the super-atom path either broadcasts X along the process rows or
keeps X in place and exchanges partial sums of χ₀. It keeps X in place when the
rows cross nodes and the sums are smaller than X. This needs about 0.1 GiB more
per GPU. Set `GDLA_CHI0_MOVE_X` to 1 (broadcast) or 0 (in place) to compare the
two. They give the same result up to rounding.

- hBN with 576 atoms on 32 nodes with 4 GPUs each (rows of 8 GPUs): one time
  point takes 19.7 s with X in place and 22.8 s with the broadcast.
- 288 atoms on 8 nodes (rows of 4 GPUs in one node): 15.6 s against 15.2 s, so
  the broadcast is the default there.

### Local chi0

`GDLA_CHI0_LOCAL=1` (default 0, off) computes only the blocks of the Γ
polarizability between atoms that C couples in at least one direction. The
other blocks are absent from the result, and a consumer has to take them as
zero. It applies to the super-atom path on GPUs. This is an approximation,
so compare the quasiparticle energies with a run without it.

- It needs a polarizability that decays fast in the auxiliary basis of C, as
  in an insulator. Do not cut the polarizability after a transformation to a
  smaller basis, which is not local.
- The range follows from the orbitals. A shorter one fails: for hBN, C reaches
  19.7 bohr, and cutting at 18 bohr moves the gap by 44 meV.
- It pays when many atom pairs are far. For hBN it keeps 45% of the blocks
  with 288 atoms and 23% with 576 atoms.
- For 288 hBN atoms the gap changes by 0.7 meV and Σc(iω) by at most 9 meV, for
  every state. Analytic continuation can enlarge this: with 12 Padé points,
  states from -10 to 20 eV move by at most 17 meV, but those from -15 to -10 eV
  by 71 meV (median). There the full result itself moves by 150 meV and more
  with another number of Padé points.

## Checking a change

1. For multi-rank Γ GPU runs, assign distinct local devices and build with
   `GDLA_ENABLE_NCCL` (CUDA), `GDLA_ENABLE_RCCL` (HIP) or
   `GDLA_ENABLE_GPU_AWARE_MPI` with verified device-buffer MPI. When both
   transports are built, Γ defaults to MPI. Compare
   `GDLA_GAMMA_GPU_TRANSPORT=ccl` only with the collective backend available.

   Check the separate transport requirements for [periodic χ₀](#periodic-polarizability)
   and [periodic GW](#periodic-gw).
2. With tests enabled, run the [reference cases](../cmake/Contractions.cmake)
   from a build with the same dependencies. The following tests use up to
   four CPU slots.

   ```bash
   ctest --test-dir build -R '^(contractions|periodic_chi0|periodic_gw)_cpu_(1|4)$' --output-on-failure
   ```

3. Check that each stored output tile has one global owner, the expected
   shape and valid storage. Compare against the reference over the union of global
   keys. Treat a missing tile as zero only if its interface permits omission.
   For example, paired Γ GW drops exactly zero blocks. Require identical key
   sets when the solver promises the same symbolic sparsity. Reject nonfinite
   values on either side and check every entry against
   `abs(actual - reference) <= atol + rtol * abs(reference)`. Include both
   signs, a screened case and a second call with changed input.
4. Disable audit and profiling flags for timing. Hold rank placement and
   inputs fixed. Compare the slowest rank's elapsed time for setup, first
   result and repeated calls, including any required transfers. Record peak
   host and device memory. Keep an optimization only if it helps the actual
   workload within its memory budget.

### Memory-limited periodic GPU GW

Set `LIBGDLA_PERIODIC_GW_COMPACT=1` on every MPI rank before parallel setup.
This requires a HIP or CUDA kernel build. The default is 0. CPU GW is unchanged.
A caller can request compact execution for a single periodic solver with
`prefer_compact_gpu()` before `set_parallel`. For example, LibRPA can use
compact execution for EXX while preserving the GW setting in the same
process. An explicit environment value of 0 or 1 takes precedence. Check
`uses_compact_gpu()` after setup for the effective layout.

Compact execution stores one coefficient layout and reorders it on the DDLA
stream using one block of scratch. CCL sends rotate over peers so the outgoing
buffer fits the largest noncontiguous message. Temporary product panels are released before
intermediate exchanges. Pair11 normally releases the screened interaction
halo. Paired row execution on multiple ranks can retain it across two
spin channels when H is unsliced and X uses one shared slice, or when
each of the two passes described below handles complete rows. Every
rank must still hold the same W input it used previously. Replacing or
freeing W invalidates the halo even if the new keys match. A new plan,
a failed contraction or completion of the reuse also drops it. Check
`compact_profile().reused_w` and measure device peaks across both calls.

Set `LIBGDLA_GW_KEEP_W=1` on all ranks before planning to extend this
one-hit policy to multi-slice paired GPU rows without spinor checks.
Only unfolded W is eligible for the extension. Each received halo must
fit one slice and each device must still have at least 8 GiB and 25%
free after the exchange. A failed memory query or a missing vote on any
rank disables the extension. This check does not reserve scratch space.

When `LIBGDLA_GW_KEEP_W=1` is active, set `LIBGDLA_GW_KEEP_SPINS=1`
on every rank to keep the same unfolded multi-slice W halo after a hit.
This can help consecutive spin channels sharing W. Replacing or freeing
W, a failed solve or replanning invalidates the cache. Folded W and the
original complete-row route retain their one-hit lifetime. Monitor
`compact_profile().reused_w` and memory across all calls.

For periodic spinor GW, call `check_spinor_pairs()` on every rank before
`set_parallel` to request adjoint output recovery. The compact paired GPU
path checks the folded, screened inputs. C must be real and finite, W must
be exactly Hermitian under atom and cell reversal, and both signs of G
must independently satisfy the adjoint relation. Each sign's maximum
error must be at most 1e-11 and at most 1e-8 times its largest magnitude.
The check includes self-reversed blocks. It does not require W to be real.

An exactly Hermitian W also allows a smaller remote W buffer on paired
compact GPU calls, even when G fails the output mirror check. For each
destination the plan can omit a remote tile if its adjoint is local
or is already required there. Close22 keeps its original W. Pair11
forms one adjoint at a time in the existing scratch. Close21 and
Close12 reconstruct missing tiles for one product panel at a time.
The transpose includes complex conjugation and preserves FP64 precision.
Inspect `compact_profile().folded_w` for the local number of omitted
remote blocks. The original route remains available when a replacement W
fails the exact check, even if its support and distribution are unchanged.

For native W in compact paired GW, ranks can screen blocks at the source
and transfer them straight to the final owner. This requires a single
contributing rank per folded key and at least 64 KiB per block. Local
periodic aliases are summed before the strict magnitude threshold.
Multiple contributors or smaller blocks retain packed transfers and
rank-ordered accumulation. Retained blocks have independent storage and
undergo the same symmetry checks on either path.

For full paired rows with reversed Close12 and no cost-based Close22
redistribution, the plan caches a mask for the four closing contractions.
Full and reduced calls use the same input routes, slices and W halo.
Each pair keeps one original owner. The host receives both complete signed results and the
first remains available on the device. A failed check, a padded input
or a reduced symmetry sector retains direct evaluation. Inspect
`compact_profile().mirrored` for the global count of restored blocks per
sign. Compare both spin calls including input setup and check `reused_w`
on the second call.

For restricted outputs set `LIBGDLA_GW_SECTOR_REAL_C=1` before supplying
C on every rank. Paired complex GPU GW checks folded and screened C
independently of the sector setter order. A missing vote, nonfinite value
or nonzero imaginary part vetoes the new path globally. The sector-only
result is ignored when the mask is disabled. G and W remain complex.
The collective vote also runs with the option off so different settings
across ranks cannot select inconsistent products.

The same check identifies strictly real, finite C after folding. On a
paired complex GPU call the Pair11 and shared Close22 panels can then
multiply real C by the interleaved real and imaginary columns of W with
one FP64 GEMM. This also works for a non-Hermitian W and for a channel
that computes both orientations. It does not change the transposes,
the direct Close22 terms, or the complex accumulation of either sign.
If any rank has a nonzero imaginary coefficient, both stages use complex
products. An individual panel also uses complex products if packing C
would exceed 128 MiB or doubling the column count would overflow the
BLAS integer. The real panel is shared on one stream and released with
the other GEMM scratch. The profile reports local counts in
`real_pair_terms` and `real_close_terms`. Sum them over ranks for each
call. Include packing and both signed products in performance comparisons.

To find which part of a compact GW call to tune, read the per-stage and
per-exchange split in `compact_profile()`. All values are local to the
rank and accumulate over the call, like the totals they divide.
`stage_products`, `stage_flops` and `stage_agreement` are indexed by
`Stage`. They hold batched GEMM time, GEMM FLOPs as issued (8 per complex
and 2 per real multiply-add) and the wait at the agreements after the stage.
Packed CG kernels are not counted. A long wait after a stage on some ranks
shows that the other ranks did more work in that stage. `setup_agreement`
holds the waits before the first stage. The `site_*` arrays split the CCL
exchanges by field: C, W, G, left X, right X, H, returned Sigma and the
partner G of a paired call. They hold the exchange time, the wait at the
agreements inside the exchange, and the bytes this rank sends in total and
to other nodes. The split adds no device events or barriers. On MnF2 with
8 DCUs, one paired call kept its wall time within 0.2% and its outputs
bitwise identical (Slurm 23909337).

Paired compact GPU GW also balances the atom grid by estimated work. The grid
gives each column of a row group whole right atoms of equal bytes. With
atoms of unequal size one column can then hold one large atom and another
two small ones, which have twice the keys and terms. Each term also has a
fixed cost beyond its FLOPs, so the second column takes longer. After the
grid placement, the planner estimates each key of X, H and Sigma as the
`gw_cost` FLOPs of its terms plus `GDLA_GW_TERM_FLOP` (default 1.2e7, set
when LibGDLA is compiled) per
term. It then moves an evenly spread part of one right atom's keys from the
costliest rank to the cheapest rank with the same left atoms, until every
rank is within 2% of the mean. A receiver gains at most one right atom and
no new left row. The executor cuts slices by translation and agrees after
each stage, so the moved keys are spread over all translations.
Row layouts, calibrated GW weights, accumulating calls and single-density
calls keep the plain grid; the gain was only measured for pairs. The code is
compiled into LibGDLA (`src/periodic_gw_balance.cpp`). As a header template it
changed GCC's inlining in the ABACUS build and slowed the NiO HSE exchange,
which never calls it, by about 1% (Slurm 23995885, 23996837).
On MnF2 (6x6x9 k, 8 DCUs, one paired call) the even placement took 57.5 s
instead of 59.4 s, Sigma differed by at most 1.6e-12, and the largest device
peak rose from 8.5 to 8.9 GiB (Slurm 23909983; 59.7 to 57.7 s again in
23997130 and 23997131).

#### Automatic compact GW placement

Compact periodic GPU GW selects a layout when it builds a plan. Set
`LIBGDLA_PERIODIC_GW_LAYOUT` consistently on all ranks before `set_parallel`.
The default `auto` considers rows only for complete G, W and output grids
with at least two atoms. Normally each atom needs at least one rank.
The budgeted planner can also schedule rows in waves (below). The full two-sign
X field must exceed 2 GiB while each two-sign X and H row fits. This
estimate is shared by single and paired calls. For each output owner,
the planner counts X and H rows for distinct first atoms and X rows for
distinct second atoms (the reversed Close12). It switches from 3D only
if both the sum and the maximum of these estimated bytes decrease.
These footprints are proxies for communication and reuse.

On a plan miss, automatic paired GPU calls with spinor checks and dense
intermediates can also handle uneven rank groups. This path needs at
least 16 output blocks per rank on average and C coverage of every atom
pair. The planner samples the smallest available device memory over the
communicator with LibDDLA. It budgets full C and W, both signs of G,
Sigma and its return buffer, the largest two-sign X or H row, and a
product panel. It takes no credit for W folding. The estimated working
set must fit in 80% of that minimum. A failed memory query contributes
zero. This test screens row candidates only. It cannot guarantee that
the fallback or all transient allocations fit. The decision is cached
with the plan, including across changes of values on the same support.

With at least three ranks, the budgeted planner can also schedule rows
in waves. This applies when there are more first atoms than ranks or
the rank count is not a multiple of the row count, and every row has
the same number of (partner, cell) blocks, at least one per rank. Each
wave takes the largest number of remaining rows m that divides the
rank count. Each row in the wave gets ranks/m consecutive ranks. Its
sorted blocks go round-robin within that group. Rows that share a rank
fall into different passes, coloured greedily. Before taking the
minimum, the planner counts each rank's resident W payload toward its
capacity, capped at total device memory. The estimate includes the
full W and keeps the 20% reserve. A zero memory reading stays zero.

For five rows of 320 blocks the rank counts give:

| Ranks | Waves | Blocks per rank |
| ---: | ---: | --- |
| 3 | 3 | 534, 534, 532 |
| 4 | 2 | 400 (320 private + 80 shared) |
| 8 | 2 | 200 (four rows on pairs, then one row on all eight) |
| 16 | 1 | rank groups 4, 3, 3, 3, 3 kept |

With more rows than ranks, waves are the only candidate. Otherwise they
compete with the rank-group layout. The planner compares the largest
per-rank load, counted as owned blocks plus
`GDLA_GW_WAVE_ROW_COST` × row width for every row a rank touches
(default 0.25, a compile-time macro). On Bi₂Se₃ the replays put the
break-even near 0.375 at eight ranks and below 0.03 at sixteen.
Reject the layout if the largest owned Sigma, X or H load exceeds 1.25
times its mean. The footprint estimate accounts for returning Close12
results from the reversed owners.

When CCL routes Close12 in reverse and Close22 stays on its owners,
run one pass per wave. Each pass keeps the full X row for both signs
through Close22 and Close21. The output rows of a pass are disjoint.
The per-row 2 GiB check still applies. Other plans keep their normal
slice and reuse checks.

For these two passes, strictly real C may stay in FP64 on the device
between calls. Pair11 and shared Close22 read it directly. Packed C×G
multiplies it by the interleaved lanes of G in one real GEMM. Complex
closures expand one atom row at a time and reuse it across batches.
`compact_profile().resident_real_words` counts local plus imported
FP64 coefficients. A changed route restores the original complex
exchange format before sending. Include this setup and the temporary
complex row in memory measurements. See the [four-device Bi₂Se₃
comparison](periodic-gw-bi2se3.md) for complete and replay measurements.

Set `LIBGDLA_GW_RESIDENT_C=1` on all ranks to retain verified real C
on multi-rank paired compact GPU row plans outside the two-pass case.
This option does not classify C. It requires the complex FP64 backend,
the real-product kernels and the existing dimension checks. Test the
peak during packing and on route changes as well as steady-state use.

### Real C and W with a complex density

Exchange has one density and a real screened Coulomb matrix. If C and W
of a complex FP64 `PeriodicGW` or `PeriodicEXX` are exactly real on every
rank, the compact GPU path keeps both in FP64 and runs every product as a
real GEMM. This is the default. The check runs when C and W are set. It
applies to a call with one density, one C for both centers, no crystal
symmetry stars and native GPU kernels. Paired calls keep the path above.

A complex matrix enters a real GEMM as twice as many real columns when
its free index is stored last, since the real and imaginary parts are
then neighbours: `[Re X, Im X] = C [Re G, Im G]`. The solver stores the
tiles that way instead of packing every GEMM:

- C keeps its original order and one with the AO indices swapped. C and W
  are converted in place, tile by tile through a panel of at most 64 MiB
  or one tile. The two FP64 orders of C take the space of its complex
  values, so this adds no lasting device memory.
- C×G writes X with the free AO last. This is part of the copy out of the
  packed panel. Pair11 output is transposed once per tile.
- C×W and W×C are real by real. Close22 forms W×C before it meets X,
  except for large C tiles, which keep the X×W order.
- The closures except Close12 add to transposed Sigma tiles. The tiles
  are turned in place before and after Close12 and at the end.

Products with one real factor take half the FLOP of a complex GEMM and
products of C and W a quarter. `compact_profile().real_cw` tells whether
the last call used this path. Set `LIBGDLA_PERIODIC_REAL_CW=0` before
supplying C and W to keep complex products; one rank is enough. Another
contraction that reads the same inputs restores their complex values.

For equal-length rows with at least one rank per atom, the smallest
rank group determines how many tiles a rank must hold even with uniform
dimensions. Allow at most
1.25 times this tile count in average tile bytes. If the worst
peak-to-mean ratio across owned Sigma, X and H bytes exceeds 1.25,
multiply both row footprints by that ratio before comparing them with
3D. Only a reduction of both the total and peak selects rows. In that
case all three dense intermediate directories use the output owners.
The user-supplied cost model and explicit layouts keep their own rules.

Use `3d` to retain the original distribution or `row` to request rows
without the automatic cost test. `compact_profile().row_policy` reports
the policy used by the current plan, including on cache hits. With enough
ranks, each first atom gets a disjoint group of ranks. The group splits the sorted
(partner atom, cell) sequence into consecutive ranges of whole matrix
blocks. For five atoms and 16 ranks the group sizes are 4, 3, 3, 3 and 3.
With 64 cells the first group assigns 80 blocks to each rank. Its first
rank owns all 64 cells for the first partner and 16 for the next partner.

Active symmetry sectors use the 3D distribution by default. An explicit
`LIBGDLA_PERIODIC_GW_LAYOUT=row` on compact GPU GW also requests rows
for sector-restricted outputs. The sector mask still selects the same
global keys. If the average owned bytes per rank in any output row
already exceed the 1.25 limit with the usual groups, the planner tries
giving the leftover ranks to the largest rows by bytes, breaking ties by
atom index. It uses the entire sector mask before screening. Intermediates
with the same first atoms try those groups as well. Short rows and
excessive per-rank loads revert to the usual planner. This keeps both
left closures near their X rows when possible.
The row policy reports the request even if an individual
stage falls back to 3D. Outside the
memory-aware automatic selection above, each stage falls back to 3D
if rows outnumber ranks, a row has fewer keys than its group has ranks,
or the largest estimated tile storage exceeds 1.25 times the mean.
This bound covers owned tiles only. Check sampled device peaks,
including temporary buffers and remote inputs. Changing owners can alter
roundoff, so compare results by global key across both signs of time.
Recompile consumers that instantiate the changed headers.

In row mode the compact planner also checks the local footprint of each
intermediate, including all receive tiles and both signs when live together.
The two-pass plan above checks complete rows individually. For other
plans a field runs without subdivision if it fits the existing 2 GiB
intermediate budget on every rank. Otherwise all ranks retain the same
global cuts. This limit excludes other live fields, send
buffers, products and library workspaces.

For a complete periodic G, compact LeftCG and RightCG can concatenate
neighbours along K and output cells along N. This needs a panel limit of
at least 256 terms, at least 16 local outputs and room for four AO blocks
in each bounded panel. The two tall buffers use at most 64 MiB each.
Sparse G and smaller panels keep the term-by-term schedule. The packed
products change the order of floating-point additions.

With CCL, complete W and complete C atom-pair coverage, Close22 estimates
the cost of each output tile. The cost model on a full output grid
requires unsplit columns. For a reduced sector only the paired path can move
tiles. Each retained X row must span all neighbour atoms and translations.
The planner includes all retained rows in each rank's load. To account for
short panels it adds the C image count to GEMM work normalized by the
largest average FLOPs per image among the retained tiles. A tile can move
only between ranks already using the same row. This requires at least 16
outputs per rank on average and a predicted reduction of more than 5% in
the maximum load. The paired estimate assumes WC reuse for every term.
The solver rebuilds the plan when switching between single and paired calls.
Other stages and the public output distribution keep their original owners.

If the cost model leaves a full checked spinor row in place and Close12
is reversed, Close22 instead assigns successive translations cyclically
within the row. This spreads each B site's different C image count across
the ranks that already hold the row of X. The representative mask follows
the global key. Both signs return to the original Sigma owner before
the next closure, even when a spin channel needs direct evaluation.

The [paired sign API](#gamma-gw-and-paired-signs) also supports compact
periodic GPU GW. Both G fields must have identical nonempty screened keys
and owners. The paired path shares two products.

* **Close22** uses the same W and C for both signs. For each W key and
  partner AO width, form `Y[s,j,u] = sum_v W[u,v] C[v,s,j]` once per
  image. Consecutive atoms with that width can share a panel. Then
  accumulate `sum_{j,u} X[p,j,u] Y[s,j,u]` for each sign. All transposes
  are ordinary transposes, including for complex input. The two signs use
  the same slices of X keys, including one complete slice when it fits. Each
  slice is transposed in place with one scratch tile. The same scratch
  then holds one transposed W tile across its GEMM batches. WC storage is
  bounded by the panel limit, 128 terms and 192 MiB, with room for at
  least one indivisible tile. The two signs have separate partial sums.
  Up to eight panels share a stream. Each panel has its own pinned
  arguments for the WC product, both contractions and the final reduction.
  Panels for one W reuse its transposed tile. The host waits before
  overwriting that tile for a different W, growing a buffer, reusing
  an argument list or leaving the slice, including a slice with only
  transposes.
* Large Close22 terms can nearly cancel Close21. At C upload, ranks
  exchange one maximum absolute entry per screened C block. For each
  central atom, blocks exceeding 16 times the upper median of these
  maxima keep the original XW order. This heuristic changes the order
  of operations only. No terms are discarded. When a complete paired
  X fits in one slice or the two-pass plan keeps whole rows together,
  the solver can restore both X layouts in place for these terms and
  Close21. It releases both before RightCG. Other plans rebuild X one
  sign at a time. Check `compact_profile().reused_x` for this choice.
  Both Close22 contributions reach the output owner
  before Close21 begins. The XW contribution is added to the WC result.
  With cached terms, the direct XW path groups independent translations
  by output atom pair and contracted atom. Within each output the contracted
  atoms and their images retain the original order. A batch targets 192 MiB
  of XW scratch or the existing term limit, whichever is smaller. One
  reduction for a single output can exceed that byte target, subject to the
  term limit. Streamed terms keep the original traversal.
* **Close12** reads the right X row of B for output (A, B, R). With
  paired rows and CCL, the owner of (B, A, −R) can compute this term
  and send back only the AO contribution. This requires matching right
  and output placements on full grids, all C atom pairs, at least 16
  outputs per rank on average, and one first atom per active rank
  (one per wave with budgeted waves). The reversal must reduce the
  total number of right rows consumed across ranks. The original
  output owner adds each contribution to its previous sum. The new
  grouping can change roundoff. Check `compact_profile().reversed_close12`
  and compare complex outputs by global key.
  With `LIBGDLA_GW_BALANCE=1` on all ranks, multi-rank paired GPU rows
  using CCL can assign each right product and its Close12 work together.
  The planner matches whole bundles to ranks by estimated input footprint
  and weighted term counts. Sigma ownership stays fixed. This heuristic
  applies to at most 64 ranks, requires every reverse key and skips
  shared rows and checked spinor plans. Compare peak device use and
  wall time for the target workload before enabling it routinely.
* **Pair11** forms each panel of CᵀW once and contracts it with both G
  fields. At fixed W, distinct canonical C images map to disjoint H
  tiles. Neighbouring output atoms with equal AO widths can therefore
  share a uniform batch with direct updates at beta = 1. The solver
  keeps both local H arrays during Pair11 and exchanges one H at a time
  for Close11. Up to eight paired panels can be queued on one stream.
  Each has its own pinned GEMM argument lists. The stream orders access
  to one shared matrix scratch buffer. The solver waits before reusing
  the lists, growing the buffer or leaving Pair11.

A single-sign compact call, such as raw exchange, batches the closures by
operand shape instead:

* Close22, Close21, Close12 and Close11 collect terms whose X or H, W, C
  and output tiles have equal shapes, across outputs and partner atoms,
  up to the panel limit (128 terms for moved Close22 tiles). Every launch
  is then a uniform batch. Within a batch each output sums its terms in
  traversal order, but one output's terms can span several batches, so
  the order of floating-point additions changes.
* Close21 and Close12 share the X·W product only within a batch.
* Pair11 batches equal shapes across W keys, and each term reads its own
  W and G. A term goes to the first open batch of its shape that does not
  yet hold its H tile, so no launch writes a tile twice.

For Mo2C HSE with spin-orbit coupling on a 9x9x9 mesh and 4 DCUs, one
exchange call fell from 20.0 s to 11.0 s. Close22 went from about 3,800
batches of 9 terms each, at 0.49 TFLOP/s per DCU (7.0 s), to 140 batches
taking 1.2 s.

Set `LIBGDLA_GW_SHARED_SLICES=1` on all ranks to reuse each shared X
slice for Close22 and Close21 of both signs before releasing it. This
applies to multi-rank paired compact GPU rows with local Close22 and
spinor checks disabled. Remote returns and single-slice calls retain
their schedule. Accumulation order can change. Compare all output keys
for both signs and inspect `compact_profile().reused_x`.

For large intermediates, paired compact GW first cuts the global key list
into slices. For each slice it counts owned tiles and distinct receive
tiles on each rank, then takes the maximum across ranks. Adjacent slices
share a round if the sum of these maxima fits 2 GiB per rank across all
live signs of that field. A single oversized tile stays on its own.
This budget excludes inputs, send buffers and GEMM scratch. All ranks
use the same cuts, including ranks with no work in a particular slice.
The compact plan caches these cuts along with the task and route indices.

In compact mode, contiguous peer messages use the original device arena
until the CCL transfer finishes. Only disjoint peer blocks need a separate
packing buffer. The packer copies adjacent tiles as one contiguous
run and preserves the order of keys in each peer message.

On AMD GPUs joined only by PCIe, such as the gfx906 DCUs of df_dcu, RCCL
moves peer data at about 4.5 GB/s per rank by default. Set
`HSA_FORCE_FINE_GRAIN_PCIE=1` in every rank's environment before the
process starts. An all-to-all among the four cards of one node then reaches
12.9 GB/s per rank (Slurm 23907255). In ABACUS Mo2C SOC HSE on a 9x9x9
mesh with four DCUs, the exchange contractions took 133.9 s instead of
151.5 s, with identical results (23907275-23907278). Measure the setting on
the target system before adopting it.

These operations can change the order of floating-point additions.
Set `LIBGDLA_PERIODIC_GW_PAIR=0` on every rank before `set_parallel` to
disable pairing if device memory is tight. A mismatched G layout or a
disabled pair returns false without changing the caller's array. Invoke
the separate calls in that case, as in the example above.

Measure both signs together and compare stage intervals on the same rank.
Waiting for another rank can appear in the next stage's exchange.

For multi-node jobs, check where the ranks exchanging the largest tiles
run. With Open MPI and four devices per node, compare
`--map-by ppr:4:node --rank-by slot` (consecutive ranks on each node)
with `--map-by ppr:4:node --rank-by node` (interleaved ranks). Keep the
same physical cores per local rank and use one device per local rank.
Consecutive placement helps when nearby ranks exchange most of the data.
Verify the actual host and PCI device for each rank and time the full
call before choosing a placement for another mesh.

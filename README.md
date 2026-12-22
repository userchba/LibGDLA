# LibGDLA

LibGDLA is a C++17 distributed matrix library built on MPI, LibDDLA, and LibRI. Its matrix interface supports real and complex single and double precision. A LibDDLA handle selects CPU or GPU execution. Use a CUDA-enabled or HIP-enabled LibDDLA installation for the corresponding device backend.

For GW and χ₀, see the [tensor contraction tuning guide](docs/contraction-tuning.md)
for layout choices, symmetry requirements, GPU options and ways to verify
which optimizations ran.

## Matrix interface

Include `<gdla/gdla.hpp>` for initialization, matrix multiplication, Cholesky, and no-pivot LU. Initialize MPI with at least `MPI_THREAD_FUNNELED` before creating a LibGDLA context. All ranks share the configured grid and agree on axis definitions, operations, and coefficients. Destroy matrices and their context before `MPI_Finalize`. Existing callers may continue to pass a configured LibDDLA handle to `gdla::Grid`. Each matrix selects storage at construction from the grid’s DDLA handle. A CPU handle allocates host storage. A GPU handle allocates device storage for the local dense buffer or each present sparse tile. A, B and C can also be constructed directly from the same configured handle.

```cpp
// All ranks have initialized MPI and selected their rank-local device.
auto context = gdla::init(MPI_COMM_WORLD, gdla::Backend::GPU);
auto grid = context.grid();
auto rows = gdla::Axis::fixed(5, 4);
auto inner = gdla::Axis::fixed(7, 4);
auto cols = gdla::Axis::fixed(6, 4);
gdla::Matrix<double> a(grid, gdla::Format::Tiled, rows, inner);
gdla::Matrix<double> b(grid, gdla::Format::Tiled, inner, cols);
gdla::Matrix<double> c(grid, gdla::Format::Tiled, rows, cols);

// Each rank supplies the nonzero tiles that it owns.
if (a.owner(0, 0) == grid.rank()) {
    auto tile = gdla::make_tile<double>(4, 4);
    tile(0, 0) = 2.0;
    a.set_tile(0, 0, tile);
}
if (b.owner(0, 0) == grid.rank()) {
    auto tile = gdla::make_tile<double>(4, 4);
    tile(0, 0) = 3.0;
    b.set_tile(0, 0, tile);
}
gdla::gemm('N', 'N', 1.0, a, b, 0.0, c);    // C(0,0) = 6
gdla::gemm('N', 'N', 1.0, a, b, 0.5, c);    // C(0,0) = 9
```

Matrix storage and partition are independent constructor arguments.
For example, `Matrix<double> a(grid, Storage::Dense, Partition::AtomPair, rows, cols)`
allocates one column-major buffer per MPI rank and assigns whole atom blocks cyclically.

| Storage | Partition | Local representation |
|---|---|---|
| `Dense` | `Fixed` | A LibDDLA-compatible column-major matrix distributed in regular blocks |
| `Dense` | `AtomPair` | One column-major matrix with local atom rows and columns packed in ownership order |
| `Tiled` | `Fixed` | Sparse row-major tiles with zero padding to the full block size |
| `Tiled` | `AtomPair` | Sparse row-major atom-pair tiles with exact logical dimensions |

Use `storage()` and `partition()` to inspect both choices. The legacy constructors
using `Format::Dense`, `Format::Tiled`, and `Format::AtomPair` select dense fixed,
tiled fixed, and tiled atom-pair storage, respectively. The legacy `format()`
reports `Format::Dense` for both dense layouts. For dense atom pairs,
`local_dense_rows()`, `local_dense_cols()`, `leading_dimension()`, and
`local_dense_offset(i,j)` describe the caller-accessible buffer. Regular
atom widths (including one short final block) also support `descriptor()`.
Check `has_descriptor()` before requesting one.

Use `Axis::atom({4,7,3}, {10,42,19})` to define atom widths and IDs in logical order. Fixed axes may also carry IDs. Omitted IDs default to zero-based block ordinals. The process coordinates for block ordinals `(i,j)` are `(i % nprows, j % npcols)`. Ordinary tile access takes ordinals. `set_tile_by_id` accepts the corresponding IDs. `local_tile` returns an independent physical tile. `set_tile` imports a host LibRI tensor and clears boundary padding. On a GPU matrix, `local_tile` explicitly downloads one tile. For direct backend access use `dense_data()` with `dense_size()` and `descriptor()`, or `allocate_tile(i,j)` and `tile_data(i,j)` for a rank-owned sparse block. Raw sparse writes must maintain zero padding and the diagonal tile’s UPLO convention. Use the handle’s stream or order external writes before GEMM. `local_dense()` and `local_tiles()` expose host storage on CPU matrices. A host read after an asynchronous backend operation requires synchronization. Rebuild consumers and relink against the matching library because the matrix layout has changed.

For half storage, pass `Structure::Hermitian` or `Structure::Triangular` and `Uplo::Upper` or `Uplo::Lower` to a Tiled or AtomPair matrix. Both axes must have the same cuts. Supply only tiles on the selected side. A diagonal tile has its full physical size. Import reconstructs the Hermitian half, including a real scalar diagonal, or zeros the unused triangular half.

The `N`, `T`, and `C` operations apply before alignment is checked. Contracted logical boundaries must match. Two fixed-format operands must also have the same nominal contracted block size. Matching is by logical position in the supplied axis order. Dense × Dense produces Dense. Every other product preserves the outer axis IDs and produces Tiled when both outer axes are regular, allowing a short final logical block. Otherwise it produces AtomPair. These format rules apply to the allocating convenience function `multiply`. For `gemm` and `pgemm`, the caller chooses C’s format and supplies matching outer axes. Existing dense buffers and surviving sparse tile addresses stay valid across the call. New sparse fill-in is allocated on C’s backend. An input aliased with C is snapshotted on the same backend. GPU dense GEMM on compatible regular axes passes the three local backend pointers directly to LibDDLA. Products with irregular dense axes and GPU tiled GEMM pack only rank-local panels. Each panel moves once to its process row or column and is broadcast there. GPU numerical panels use LibDDLA’s device-to-device distributed copy with GPU-aware MPI or CCL (RCCL on HIP and NCCL on CUDA). Use a verified device-aware MPI runtime for the GPU MPI mode. LibGDLA allocates its panel buffers, pointer arrays, partial sums and C fill-in before C changes. An allocation failure there throws on every rank and leaves C unchanged. With MPI or CCL, LibDDLA’s copy also allocates transfer scratch while the product runs, so a failure there can leave C partially updated. Dense C blocks are updated in place by batched GEMM. A caller-supplied triangular or Hermitian `C` selects the triangle to update. With nonzero beta, existing output tiles survive. With zero alpha, the result is beta times C.

## Triangular updates and factorizations

All operations below are collective. `gemm` and `pgemm` have the same interface. For an upper or lower triangular or Hermitian output, they compute the selected entries of `alpha * op(A) * op(B) + beta * C`. A triangular output reads as zero on the other side. A Hermitian output reads as the conjugate mirror of the selected side and has a real diagonal, even if the full product would be non-Hermitian. To update a triangle of a **general** square matrix and preserve its other entries, call `gdla::gemmt(gdla::Uplo::Upper, op_a, op_b, alpha, a, b, beta, c)` or `gdla::pgemmt`. Selection includes the scalar entries inside diagonal and boundary tiles.

| Call | Result |
|---|---|
| `int info = gdla::potrf(uplo, A)` | Cholesky factorization of a positive-definite matrix. Lower gives `A = L Lᴴ`, upper gives `A = Uᴴ U`. A Hermitian input becomes a triangular factor. A general input retains the opposite triangle. |
| `int info = gdla::potrs(uplo, factor, B)` | Solve `A X = B` from a successful Cholesky factorization. One or several right-hand sides are overwritten by their solutions. |
| `int info = gdla::pgetrf_nopiv(A)` | Square or rectangular LU without pivoting. The output packs the strict lower part of unit-diagonal L below the diagonal and U on and above it. |

Use `Uplo::Lower` or `Uplo::Upper` for Cholesky. An `info` of zero indicates success. A positive factorization `info` identifies the first failing **one-based scalar pivot**. A numerical failure leaves the input matrix intact. A result is written into the existing storage of A or B: the dense buffer and retained sparse tiles keep their addresses. For `potrs`, supply a factor that completed with `info == 0`. General storage does not record which triangle holds the factor, so pass `potrs` the `uplo` given to `potrf`, as in LAPACK. Hermitian and triangular storage check it. A missing or zero factor diagonal is reported before the solution is published.

Dense matrices with compatible regular axes use the corresponding distributed LibDDLA routines. Dense atom-pair matrices with irregular cuts use the distributed panel product and tile factorization paths. Aligned tiled and atom-pair factorizations keep tiles distributed, create fill-in as needed, and apply batched trailing updates. The current GPU factorization adapters use temporary rank-local host workspaces and copy the result back into the original device storage. Diagonal blocks must be square, and LibGDLA never reblocks: Dense storage needs equal row and column block sizes, and tiled or atom-pair storage needs row and column cuts that agree up to the last pivot, such as the same atom partition on both axes. `potrs` also needs B’s rows cut like the factor’s. Other layouts throw `std::invalid_argument` before any change. All operations return results in the original matrix or RHS format with its existing axis IDs. See [the numerical tests](tests/factor.cpp) for real and complex examples.

## LibRPA contraction interfaces

Include `<gdla/contractions.hpp>`. The dense Gamma solvers support real FP64 and unrestricted outputs. Image-resolved solvers support real and complex FP64 on CPU and GPU, including [irreducible output sectors](#irreducible-real-space-outputs). `gdla::contractions::Native` stores each rank's contributions under an atom, partner atom, and relative cell. Inputs use LibRI tensors. Redistribution combines additive contributions before threshold screening.

- `GW` takes `set_Cs`, `set_Ws`, and `set_Gs`. Call `cal_Sigmas` and read the locally owned blocks in `Sigmas`.
- `Polarizability` takes `set_Cs`, `set_Gs_pos`, and `set_Gs_neg`. Call `cal_chi0s` and read `chi0s`.
- `raw_exchange` reuses the GW solver with bare Coulomb and density inputs. Its caller applies the exchange sign.

Select the atom-pair or scalar block-cyclic layout and CPU or GPU execution before collective setup. See [the LibRPA-compatible example and reference test](tests/contractions.cpp) for both layouts, basis dimensions, suffixes, and MPI ownership.

For real Gamma CPU GW, call `gw.use_dense_blocks(ao, aux, 64)` and then
`gw.use_dense_panels(8)` before `set_parallel` on all ranks. Each of the four
dense products groups up to eight contracted blocks that share broadcast roots
and posts the next panel with `MPI_Ibcast` before computing the current panel.
`gw.use_dense_panels(8, false)` uses the same grouping with blocking
broadcasts. The default is one block per panel with blocking broadcasts.
Actual overlap depends on MPI progress during BLAS execution.

For real Gamma GW, select `gw.use_dense_blocks(ao, aux, block_size)` and
`gw.use_gpu()` before `set_parallel`. With one GPU rank, up to 128 atoms,
13 orbitals and 61 auxiliary functions per atom, and complete C, W and G
atom-pair tables, the dense route uses fixed-size `gdla::Matrix` operands
for the C·G product. For each contracted partner atom it batches the W
product over left centers, repacks its intermediate on the device, and
batches the final C product over right centers in groups of up to 16.
The first eligible call after `set_Cs` uploads the selected C field. Later
calls with the same C suffix reuse its device tiles for CG, the fixed-partner
contraction and the H11, HC, Y and CT panels. Replacing or freeing that C
suffix releases its device copy. Resetting the process grid releases all
copies. Changes to W or G preserve the C cache.
Other bases, incomplete pair tables and distributed GPU runs use the native
atom-pair kernels. The public output uses the same atom-pair owners.
The CPU dense route uses the requested block size.

Gamma GPU self-energy and polarizability require the native LibGDLA kernels.
Numerical intermediates stay on the device through each contraction. The
completed output is returned as host tensors. Multi-rank runs require one
distinct device per local MPI rank for RCCL or NCCL. Enable
`-DGDLA_ENABLE_RCCL=ON` for HIP or `-DGDLA_ENABLE_NCCL=ON` for CUDA with the
corresponding headers and library. With a verified CUDA-aware or ROCm-aware
MPI runtime, enable `-DGDLA_ENABLE_GPU_AWARE_MPI=ON` and link a LibDDLA build
that provides `ddlaBroadcast` and `ddlaExchange`. When both transports are
built, LibDDLA MPI is the default. Set `GDLA_GAMMA_GPU_TRANSPORT=ccl` to select
the collective library. MPI panel offsets are host metadata. Numerical
buffers are device-resident with either transport. Each GPU grid retains
its panel transport across contractions. With the public buffer APIs and a
CCL-enabled LibDDLA build, RCCL/NCCL uses the same LibDDLA interface as MPI.
Release distributed GPU solvers before `MPI_Finalize`.
Single-rank calls gather their panels locally on the device.

### Paired real Γ CWCG on multiple GPUs

When both signed Green fields are submitted together, CUDA and HIP
automatically try paired CWCG for the distributed real Γ atom-pair layout
with 13 orbital and 61 auxiliary functions per atom. Local tile and panel
sizes must fit the GPU kernel index limits. The automatic path requires
at least 80 percent of the atom pairs in C, W and each G field. With full
W and G fields, it also accepts C coverage of at least 60 percent when
the symmetry check passes and both triangular closures are enabled.
It halves the default panel width as needed to fit the largest live
contraction workspace on every rank. An explicit `GDLA_MPI_DENSE_PANEL`
fixes the width. A declined
pair can be evaluated with two calls to `cal_Sigmas()`. Set
`GDLA_MPI_DENSE_PAIR=0` to disable distributed pairing
or `GDLA_MPI_DENSE_PAIR=1` to bypass the automatic density and workspace checks
on a supported layout. Single-rank Dense/Fixed pairing still requires full
atom-pair blocks.

The paired path retains both device layouts of the most recently used coefficient field
across signed time pairs. Both transports share one device broadcast buffer
per rank across the contraction phases. GPU-aware MPI can also retain it
with the coefficient cache. Its capacity follows the largest local owner
contribution for the selected panel width. `GDLA_MPI_DENSE_CACHE_C=0` selects the original
per-call upload. Replacing or freeing that coefficient field releases its
device cache.

With equal cyclic atom partitions and a grid whose row count is a multiple
of its column count, the CUDA and HIP paired solvers check block-transpose
symmetry of W and both G fields.
When the check passes, it obtains the 12 contribution by transposing 21
and computes the upper atom pairs for 22 and the 11 closure. Each diagonal
AO block is computed in full. A failed check uses the full paired solver
when all four fields meet the 80 percent coverage requirement.
Set `GDLA_TEST_SYMMETRIC_CWCG=0` to select the full solver explicitly.
`GDLA_TEST_TRIANGULAR_TERM22=0` disables both triangular closures, and
`GDLA_TEST_TRIANGULAR_H11=0` disables the triangular 11 closure.

Real Γ GPU polarizability uses atom-pair tiled products by default
(`GDLA_DENSE_CHI0=0`). For uniform atom shapes, `GDLA_DENSE_CHI0=3`
selects distributed dense half-products and atom-pair closures.

- In mode 3, `GDLA_CHI0_CACHE=1` retains device coefficients and packed direct panels
  across calls on the same grid. The cache keeps one host copy of C to detect
  changes in its values or sparse keys, including in-place changes on one rank.
  Releasing C through the adapter or destroying the grid releases the cache.
- In mode 3, `GDLA_CHI0_J_GROUP` sets the number of inner atoms J processed
  together in the direct term. Supported widths are 1 (default), 2, 4 and 8.
  Each output pair contracts only its contributing J atoms, including in a
  partial final group. The triangle and coefficient-cache options also apply.
- In single-rank mode 3, `GDLA_CHI0_REUSE_Y=1` obtains the crossed term's
  Y blocks from the reversed atom pairs of the signed X products. This
  requires the combined transpose and mirroring error bound to pass.
- In mode 3, `GDLA_CHI0_PACK_OUTPUT=1` compacts the live upper response tiles
  before device-to-host transfer. It applies to HIP and single-rank CUDA
  when the triangle check succeeds.
- In tiled mode and mode 3, `GDLA_CHI0_TRIANGLE=1` computes upper atom pairs
  in the direct and crossed closures and restores the lower output blocks
  after accumulating both signs. The tiled path supports unequal atom basis
  sizes. It also skips lower blocks of the Y half-product, while all X blocks
  remain available to the direct contraction. At each imaginary time the
  solver checks the keys and transpose residual of both real Green matrices.
  In FP64, each sign's maximum absolute difference must be within 64 machine
  epsilons of its maximum magnitude, and each atom-pair block's relative
  difference must be at most `8 * n_AO * epsilon`. For each sign let `d`
  be the maximum absolute transpose difference and `M` the maximum absolute
  entry. With `L` the largest coefficient row one-norm (summed over both AO
  indices), the absolute change from mirroring each response entry is bounded
  by `4 L² (d_plus M_minus + d_minus M_plus)` before GEMM rounding. The
  solver requires a finite bound at most `1e-10` and otherwise computes both
  orientations. With coefficient caching enabled, it reuses `L` until C changes.

### Irreducible real-space outputs

After `set_parallel`, call `set_symmetry(true, sectors)` on every rank of
`PeriodicGW<T>` or `PeriodicPolarizability<T>`. For the real `GW` wrapper,
select `use_periodic_atom_pairs(ao, aux)` before setup to use this layout
even for a one-cell grid. The ordinary multi-cell atom-pair layout already
uses it. For example, to retain the ordered block (0, 1, R = 0) only,

```cpp
std::map<std::pair<int,int>, std::set<std::array<int,3>>> sectors;
sectors[{0, 1}].insert({0, 0, 0});
solver.set_symmetry(true, sectors);
```

Each rank supplies the same set after wrapping translations into the
centered cell. An active empty set selects no outputs. Use
`set_symmetry(false, {})` to restore unrestricted output. Repeating
`set_parallel` also resets this choice. A rejected update preserves the
last valid set. The solver restricts final blocks and retains all input
paths needed to construct them. It omits screened-out blocks. For χ₀,
a mirror is returned only if both orientations are requested and the
selected mirror relation is valid. The caller supplies the representatives
and restores the remaining members of each star. For spinors, restore
the four channels together before the time-to-frequency transform.

### Periodic CWCG on CPU and GPU

For real FP64, call `GW::use_atom_pairs(ao, aux)` and pass the actual positive three-component period to `set_parallel`. A non-Gamma period selects the image-resolved solver. For complex FP64, or to select the panel size, construct `gdla::contractions::PeriodicGW<T> gw(ao, aux, panel_terms)` directly and use the same public setters, suffixes and `cal_Sigmas`. Call `gw.use_gpu()` before `set_parallel` for a GPU-enabled LibDDLA build.

CPU panels normally hold up to 32 terms per rank. Paired GW stages
that exchange their operands up front use [local panels](docs/contraction-tuning.md#cpu-paired-gw)
of 128–2048 terms. Single-rank complex exchange with active output
sectors uses the same local sizing. An explicit panel size takes
precedence. The planner splits each owner's
terms as evenly as possible across panels. Equal term counts can have
different costs when basis sizes vary. An owner with fewer terms than
panels has some empty slices.

Within a panel, one worker accumulates all contributions to a given
output block in walk order. Different output blocks can run concurrently.
Complex PeriodicGW with active output sectors keeps the outer OpenMP
team active even for a short panel. With one active OpenMP level this
avoids launching a BLAS team for every small product. Other CPU panels
with fewer output blocks than threads leave parallelism to BLAS.
The same block can move to a different worker in the next panel.

CPU PeriodicGW reuses the output and intermediate owner maps when
the screened C, W and G directories match, including with active
sectors. A successful `set_symmetry` invalidates the plan. Each call
reads the current tensor values.

The CPU planner deals terms round-robin over each owner's outputs.
In Close22 each owner compares this schedule to the original walk order.
If W is remote it also considers taking 2 or 4 consecutive terms per
output. The planner counts each remote X, W and C block once per panel.
It switches only for fewer remote bytes and at least as many panels with
enough outputs for the team as when taking one term at a time. All ranks
exchange the choices before sending data. Close21 and Close12
keep walk order to reuse packed W·X products.

CPU PeriodicGW keeps remote inputs across panels within one stage.
Set `LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB` to the same nonnegative integer
on every rank before `set_parallel` (default 512 MiB per rank). When the
paired stage fits the budget and MPI request limits, each rank fetches
the remote blocks it needs once and computes its panels locally.
Otherwise each sender gets an equal share of the cache and the temporary
receive pool handles misses. The pool holds at most twice the largest
temporary receive payload of that stage, including idle buffers. Zero
disables remote retention and staging. All retained inputs expire at the stage
boundary.

CPU and compact GPU paired Close22 can form W·C once for both signs.
Both keep the original order for unusually large C blocks to limit
cancellation error. CPU can also [check real transpose symmetry](docs/contraction-tuning.md#cpu-paired-gw)
and reconstruct the missing outputs on their original owners. This is
opt-in and independent of crystal symmetry.

In parallel Close21 and Close12 panels, workers can share a packed W·X
product across output blocks. Positive and negative times have separate
products. If their combined panel payload exceeds 32 MiB, workers fall
back to local scratch. This limit is independent of the receive budget.

Accumulation order is independent of panel size. Bitwise equality also
requires reproducible GEMMs across BLAS thread counts and OpenMP
execution contexts. With OpenBLAS 0.3.29, MgO k444 GEMMs inside and
outside an active team differed by up to 5e-15 even with one BLAS thread.

GPU panels default to 256 terms per rank and can grow to 1,024 when the estimated temporary and partial products fit in 64 MiB. The estimate uses the largest orbital and auxiliary basis sizes and the scalar type. An explicit panel size overrides these defaults. All ranks supply identical basis definitions, periods, thresholds, suffixes and call order. Inputs are real-space tensors already transformed by the caller. This path covers all four GW attachments. Periodic scalar-tile GW is outside its scope.

For ±τ at the same absolute time, CPU `PeriodicGW<T>` and the real multi-cell
`GW` wrapper support [paired self-energy](docs/contraction-tuning.md#paired-periodic-cpu-self-energy).
Call `try_cal_Sigmas_pair` with two G suffixes. Compatible signs share one
CPU schedule and the Pair11 CᵀW product. A false return requires separate calls.
Both CPU and compact GPU pairing accept G and W from the Matrix setters.
The two outputs of `try_cal_Sigmas_pair` are owner-local host maps.

A persistent numerical block has one owner for its oriented atom pair and centered relative translation. Setters sum additive rank contributions and periodic aliases before strict max-norm screening, then balance surviving blocks by bytes. Each output owner computes and keeps its entire block. The calculation forms one distributed pair intermediate at a time and transfers requested operand blocks directly from their owners for each batch. Sparse key directories are replicated.

On GPU, the output owner batches equal shapes with `gemmBatched` and mixed shapes with `gemmVbatched`. A device reduction accumulates the partial products. A local preparation failure is agreed before the next exchange and reported on every rank. A failed `cal_Sigmas` throws on every rank. On the CPU every rank then keeps its previous Σ; the GPU route clears Σ before it runs, so every rank is left without one.

#### Periodic GPU device residency

Call `gw.use_gpu()` on every rank before `set_parallel`. Both CUDA and HIP use device-resident contraction storage. Multi-rank GPU execution requires a LibDDLA build using CCL (NCCL or RCCL).
MPI carries routing metadata. When the LibGDLA RCCL/NCCL option is enabled,
the solver initializes a sparse halo communicator once and exchanges only
the packed blocks each peer needs. Otherwise it uses LibDDLA's device
packet exchange. The former staging opt-out is rejected.

The host setters fold and screen the input, then upload each owned field once. The default GPU path caches the C layouts required by the four GW attachments.
[Compact GPU GW](docs/contraction-tuning.md#memory-limited-periodic-gpu-gw) permutes one copy of C in place and supports paired ±τ calls. The solver releases the host numerical copy after upload and keeps the owned inputs, requested remote blocks, pair intermediates and accumulating Sigma on the device. Replacing or freeing a field invalidates its cached remote blocks. A change in the screened key directories rebuilds the routing plan. Each output block still has one owner. `local_input_bytes()` counts logical owned input payload and excludes the extra layouts, remote blocks and scratch.

The existing `cal_Sigmas()` returns the completed host map and leaves a device copy. Direct GPU consumers of `PeriodicGW<T>` can skip that final download:

```cpp
gw.cal_Sigmas_device(); // Or pass the usual array of field suffixes.
gw.for_each_device_sigma([&](int a, int b, auto cell, const auto& dims, const auto* device_ptr) {
    consume_device_tile(a, b, cell, dims, device_ptr);
});
```

The callback visits only the current rank's row-major tiles. The pointers are read-only and valid until the next calculation, parallel setup, or solver destruction. Complete work on any external queue before that point. Call `gw.download_Sigmas()` when the host map is needed.

The periodic MPI tests compare real and complex results with original LibRI and check rank ownership on an eight-by-eight-by-eight mesh. See [the test](tests/periodic_gw.cpp) and [the periodic products](include/gdla/contractions/detail/periodic_products.hpp).

### General 18-pattern periodic Loop3 and `gdla::Matrix<T>` interoperability

`gdla::contractions::PeriodicLoop3<T>` (`T = double` or `std::complex<double>`) generalizes the periodic CWCG engine to all 18 `RI::Label::ab_ab` contraction patterns across five canonical topologies (`Close22`, `Close21`, `Close12`, `Pair11`, and `Crossed`) on both CPU (round-robin `OutputLanes` scheduling, per-owner `Close22` group-width selection, stage-local `ReceivePool` buffer reuse, direct per-tile MPI, and OpenMP) and device-resident GPU (double-buffered async panels, flat panel dispatch, and RCCL/NCCL or LibDDLA device-to-device transport). `PeriodicGW<T>` is implemented directly on top of `PeriodicLoop3<T>`. See [the Loop3 test](tests/periodic_loop3.cpp).

For supercell / Gamma-point workflows (or single-cell extraction from a multi-cell run via an optional `Cell` argument defaulting to `{0, 0, 0}`), both `PeriodicLoop3<T>` and `PeriodicGW<T>` interoperate directly with `gdla::Matrix<T>` across all four format combinations (`Storage::{Dense, Tiled}` x `Partition::{Fixed, AtomPair}`):

```cpp
// Inputs and outputs stay on-device when both the solver and Matrix<T> use GPU
// (Device-to-Device packing via copy_chi_tiles + CCL/DDLA exchange, zero host round-trip).
gw.set_Ws(W_matrix);                     // or set_tensor(Link::a0b0, W_matrix, tol, name, cell)
gw.set_Gs(G_matrix);                     // or set_tensors({...}, G_matrix, tol, name, cell)
gw.cal_Sigmas(Sigma_matrix);             // or cal_loop3(pattern, out_matrix, names, cell)
gw.export_Sigmas(Sigma_matrix, cell);    // extract a specific real-space Cell
```

Real `Structure::Hermitian` (`Uplo::Upper` / `Uplo::Lower`) inputs are supported on `Tiled` formats; complex GPU matrix imports require `Structure::General`. See [the matrix-bridge test](tests/periodic_matrix_bridge.cpp).

### Repeated real periodic exchange on one rank

When C and V are fixed over multiple density updates, a
[PeriodicEXXPlan](include/gdla/contractions/periodic_exx_plan.hpp) can
reuse V times the right C across left neighbors and across calls. It
accepts the real FP64 native tensor maps used by `PeriodicEXX<double>`.
Choose a one-rank CPU or GPU grid. Keep the context alive and its grid
and stream fixed until the plan is destroyed.

```cpp
#include <gdla/gdla.hpp>
#include <gdla/contractions/periodic_exx_plan.hpp>

using Plan = gdla::contractions::PeriodicEXXPlan;
// After MPI initialization, with one rank and one visible device.
auto context = gdla::init(MPI_COMM_WORLD, gdla::Backend::GPU, 1, 1, 'R',
                          gdla::Communication::MPI);
Plan::Options options{64u * 1024 * 1024};
options.transpose_symmetry = true;   // requires symmetric V and densities
Plan plan(context.grid(), ao, aux, period, C, V, options);
auto K1 = plan.apply(D1);
auto K2 = plan.apply(D2);
auto stats = plan.stats();
```

C has axes (auxiliary, anchor AO, neighbor AO). V and D are matrices of
auxiliary and AO indices, respectively. Translations are folded modulo
the positive three-component period and aliases are added. Missing D
blocks are zero and the support may change. Each call returns a fresh
host map of raw K. The caller applies spin and exchange factors. Rebuild
the plan when C, V, the basis or the period changes.

The byte budget covers both orientations of retained CV tiles and one
shared slot for streamed tiles when needed. It must fit the largest tile.
It excludes C, V, their input buffers, the two left orientations, D, K
and GEMM scratch. The plan reports actual CV bytes, retained and total
tile counts, and the last update's product count and GEMM FLOPs. It
enumerates products on demand without storing a Cartesian product list.

The optional transpose reduction checks V at construction and each D at
application against the transpose at the inverse translation. Missing
partners or errors exceeding the absolute `symmetry_tolerance` throw. The
default tolerance is zero. With a positive tolerance, results can differ
from the full contraction of imperfectly symmetric inputs. This tolerance
does not screen small products. Self-inverse terms are counted once.
Leave the reduction disabled for nonsymmetric input. Use `PeriodicEXX<T>`
for distributed grids, complex inputs, density differences and derivatives.

### Streaming exchange from compressed tensors

[IndexedEXXPlan](include/gdla/contractions/indexed_exx_plan.hpp) uses one
real FP64 rank and requires transpose closure of V and D. It accepts C and
V directly on subsets of the atom-local basis functions. For each block
give a strictly increasing list of zero-based indices for every tensor
axis, with the values stored on their Cartesian product. Omit empty blocks.
Use one C or V per folded key. Inverse V partners must also have transposed
index lists. The plan intersects the auxiliary lists, gathers the active D
submatrices, and accumulates into full AO blocks. D and the returned K
use the same maps and sign convention as PeriodicEXXPlan.

```cpp
using Indexed = gdla::contractions::IndexedEXXPlan;
Indexed::Blocks coefficients, interactions;
// Example support for a C tensor of shape {2, 3, 1}.
coefficients[{i, k, 0, 0, 0}] = {{{0, 3}, {0, 2, 4}, {1}}, values};
// Supply the remaining blocks and both orientations of the interaction.
Indexed p(context.grid(), ao, aux, period, coefficients, interactions,
          {64u * 1024 * 1024, 1e-13});
auto exact = p.apply(D);
auto screened = p.apply(D, 1e-7);
auto info = p.stats();
```

One streamed CV tile in two orientations must fit the specified byte
limit. Additional storage includes C, packed C, V, indices, active D and
K, and GEMM scratch. The plan borrows a fixed grid and snapshots C and V.
Use the original plan for nonsymmetric data or a persistent CV cache.

The optional second argument to apply is a nonnegative absolute omission
budget per real-space output element. Each call divides it among the
directed contributions to each output block. For each endpoint, bound
its C slice with the largest Frobenius norm at a fixed open AO. Multiply
both slice bounds by the Frobenius norms of V and D, using the larger
of each inverse pair. Skip only products within their share. The reported
max_omitted_bound covers this screening in exact arithmetic, excluding
input compression, symmetry tolerance, roundoff and subsequent transforms.
When summing partial results, split the budget across plans and sum
their reported bounds. The default zero budget disables screening.

### Block and orbital-pair screening of periodic exchange

[ScreenedEXXPlan](include/gdla/contractions/screened_exx_plan.hpp) is an opt-in
FP64 contraction using the same indexed C and V inputs, inverse symmetry
requirements and one-rank grid as IndexedEXXPlan. Include its header explicitly.
The two local thresholds can change on each density update.

```cpp
using gdla::contractions::ScreenedEXXPlan;
using gdla::contractions::EXXScreening;
ScreenedEXXPlan plan(context.grid(), ao, aux, period, coefficients, interactions);
EXXScreening s;
s.block_threshold = 1.e-7;
s.orbital_threshold = 1.e-7;
auto K = plan.apply(D, s);
auto counts = plan.stats();
```

| Argument to apply after D | Selection of F = CV |
|---|---|
| omitted or `{}` | Keep all structurally connected columns |
| `{eps, 0}` | Keep the whole block if any column passes either test |
| `{0, eps}` | Test individual AO pairs |
| `{coarse, fine}` | Reject whole blocks first, then test AO pairs in survivors |

Set `s.selection = gdla::contractions::EXXSelection::RowsAndColumns` to
retain all combinations of active rows and columns independently for FE
and FD. This may recover small contributions and change K compared with
the default `OrbitalPairs`. Both use the union for CV. Only the latter
zeros holes. Neither applies an additional threshold to CD or projection.
After planning a bounded window, equal shapes use batched CV products
with disjoint destinations. Updates accumulate in the original order.
`cv_windows` counts CV synchronization boundaries and `batched_tiles`
counts tiles that actually used a multi-product GEMM.

Optionally pass `EXXPartition{rank, size}` after the constructor's symmetry
tolerance. Use identical C, V, D and settings on every independent grid,
then sum partial K once, treating missing blocks as zero. This partitions
inverse task pairs. Do not also shard V in this mode.

Thresholds must be finite and nonnegative. A positive threshold retains
strictly larger scores. The first stage uses maxima over the anchor AO
at each neighbor AO. If coarse <= fine and fine > 0, it cannot remove a
column that passes fine. A larger coarse threshold intentionally takes
precedence and can remove such columns.

For C on anchor i with AO pair p,k and translation R, and interaction
V between i and j at T, let c be the norm of that C column over auxiliary
indices and v the Frobenius norm of V. For the FE contribution the score
is c v times the largest auxiliary norm over q of E_j(q,k) at T-R,
with E = CD. For the FD contribution use c v times the largest absolute
element in D_ij(T) and the largest C column norm on j. The union of
surviving columns is multiplied once. Each update uses its own subset,
discarding empty rows and columns. The pair mode zeros interior holes. Both mixed
attachments use unscreened E and inverse-transpose averaging. Even if
every F block is skipped, K can be nonzero. The estimates apply locally
and do not bound total error. For an absolute omission budget use
IndexedEXXPlan instead. Check K and any derived observables at the desired
accuracy before using a positive threshold.

For maximum auxiliary width M and AO width A, the two E panels and H
occupy 3 M A² FP64 words. Each of two work arrays uses at most
max(M A², 2²²) words, the third uses at most max(M A², M², 2²²)
and the final small buffer uses A². These bounds exclude inputs,
outputs, support maps and norms. A window holds at most 32 CV products.
The grid must outlive the plan. As an alternative to task partitioning,
one can shard V by inverse partners, supply full C and D and sum raw K.
This can repeat CD work across ranks. Existing EXX dispatch is unchanged.

Stats reset on each apply. blocks_skipped counts only first-stage
rejections. pairs_tested counts individual comparisons after that gate,
pairs_kept counts the union, and fe_pairs and hc_pairs count each use.
flops() counts executed GEMMs including rectangular padding. It excludes
screening, packing and symmetry restoration. For sparse or very small
inputs the original indexed algorithm may require less work.

### Exchange derivatives, Hartree and linear response

These interfaces keep LibRI tensor storage. Their production algorithms live
in LibGDLA. The tests use LibRI physics classes as independent references.

- [PeriodicEXX<T>](include/gdla/contractions/periodic_exx.hpp) accepts real or
  complex FP64. Set the communicator, C, V and D before calling `cal_Hs()`.
  The four exchange terms use the periodic Loop3 schedule. `Hs` is distributed
  and `energy` is the global inner product with the **unscreened** density.
  Pass the new total D to `set_Ds_delta` after a successful `cal_Hs`. A
  threshold applies to the difference from the last effective density.
  Call `set_dCs` and `set_dVs` before `cal_force()`, and `set_dCRs` and
  `set_dVRs` before `cal_stress()`. Pass `true` to retain dH. The caller
  applies the physical sign, spin factors and volume normalization.

  For a mixed response term, call `set_Ds(right)` then
  `cal_force(left, save)`. The argument `left` is a distributed density in
  the same format as `right`. It is folded without screening and conjugated
  in the final inner product. The saved derivatives still come from the
  effective `right` density. The outer density applies only to this call.
  As with `cal_force()`, the result is one contribution. For a real
  bilinear exchange derivative, add the contribution with the two
  densities interchanged.
- [PeriodicHartree::compute](include/gdla/contractions/periodic_hartree.hpp)
  accepts complex FP64 C blocks, replicated weighted AO densities and a
  replicated bare q=0 metric. Supply one owner for each original (I,J,R).
  Supply fractional k points and include any removed mesh-origin phase in C.
  The solver reduces the auxiliary charge and the final dense AO matrices.
  It never gathers C. Returned matrices use the input k order.
- [PeriodicLR](include/gdla/contractions/periodic_lr.hpp) takes replicated
  complex FP64 orbitals ordered by occupied then virtual bands. Call
  `cal_Csk_ao_mo(C, psi)` once, then `compute(V, Kernel::Hartree)` or
  `compute(W, Kernel::Exchange)`. Keep the orbital tensors unchanged between
  calls. The direct term uses q=0 and exchange uses q=k2−k1. Each k pair
  has one owner for its A and B blocks in (j,b,i,a) order. The AO–MO
  intermediate and one dense auxiliary metric at a time are replicated.
  Supply a unique owner for each C, V and W image.

For Hartree and LR, the GPU flag offloads local GEMMs to DDLA. Phases,
packing and MPI reductions use host memory. Real data can be supplied
with zero imaginary parts. See the [EXX](tests/periodic_exx.cpp),
[Hartree](tests/periodic_hartree.cpp) and [LR](tests/periodic_lr.cpp) tests.

## Periodic polarizability

For periodic cells, construct `gdla::contractions::PeriodicPolarizability<T> chi(ao, aux)`. Real and complex FP64 use the same interface. Select `chi.use_gpu()` before parallel setup for a GPU build of LibDDLA. Each rank supplies its additive real-space blocks through the ordinary setters.

```cpp
chi.set_parallel(comm, positions, lattice, period);
chi.set_Cs(C, threshold_C);
for (auto tau : times) {
    chi.set_Gs_pos(Gplus(tau), threshold_G);
    chi.set_Gs_neg(Gminus(tau), threshold_G);
    chi.cal_chi0s();
    consume(chi.chi0s);
}
```

The solver folds relative cells and screens the combined input. For each sign order it contracts C with the translated Green function in panels of up to 256 target orbital columns (a single wider partner atom stays intact). GPU X panels hold one partner atom, so that an X batch can end at a partner; CPU X and Y panels and GPU Y panels can span partners, which keeps them wide when a partner has few images. It uses the resulting pair intermediates in the direct and crossed terms. The crossed term uses a plain transpose, including for complex inputs. Each output atom-pair and cell has one MPI owner. The direct term adds one neighbour (J, T′) of the right atom at a time, so the scratch of each thread is one neighbour wide and does not grow with the number of cells. The GPU uploads the left coefficient panels of every atom once and keeps them across time points. When the closure moves to another right atom, the GPU transposes that atom's right-hand panels from the resident left panels into one device buffer. The intermediate between the two direct GEMMs also stays on the device. Replacing or freeing C clears the cached panels.

This implementation targets small primitive cells with several translations.
Each screened C or G tile has one persistent owner. Every rank holds the
global directory of keys and owners. In `cal_chi0s()`, each rank fetches
C tiles on demand and caches packed host layouts for the sites it needs:
two layouts on the CPU and only the left one on the GPU. With shared X on
several ranks it packs only the atoms it holds (see the output owners below)
and keeps the shape of the others. While C is unchanged the cache is reused
as it is when it already holds every atom a call needs, even if it holds
more. A call that has to pack new C first drops the atoms this rank no
longer holds. The packed bytes can therefore exceed those of the current
held atoms; they are not capped. With
`LIBGDLA_PERIODIC_CHI0_C=left` a CPU rank also keeps only the left layout
and gathers the right-hand window of each neighbour in the closure. This
saves one copy of C, and a MgO k888 call took 2.6% longer.
It fetches the required subsets of both signed G fields on each call.
The directory, overlapping subsets, cached coefficients and the crossed
half product Y can still limit memory scaling for large cells or fine
meshes. X passes through bounded rounds or batches, described below.
Use [irreducible real-space outputs](#irreducible-real-space-outputs) to
restrict final χ₀ blocks while retaining their required intermediates.

The solver can skip one block of each mirror pair of outputs. To enable
mirroring, both signed Green functions must obey the chosen relation after
folding and screening at every time point, including for blocks that map
to themselves. See
[when mirroring is valid](docs/contraction-tuning.md#when-is-mirroring-valid).

The mirror symmetries are off unless the caller enables one, because the solver does not check the relation against the inputs. With `chi.use_transpose_symmetry()` before `set_parallel`, both Green functions must satisfy G_IJ(R) = G_JI(−R)ᵀ. Real Green functions built from a Hermitian density matrix do. The output then obeys χ_AB(R) = χ_BA(−R)ᵀ, so the solver contracts one block of each mirror pair and returns the transpose of that block as the other. This halves the direct and crossed closures; the half products are unchanged. Within each atom pair the contracted block alternates between the two orientations, so both atom-grid owners share the work. The rank that contracts a block also returns its mirror, and each block still has one owner. An output whose mirror is absent, for example after screening, is contracted directly. For complex `T` the plain transpose does not hold for a Hermitian G. `chi.use_hermitian_symmetry()` instead assumes G_IJ(R) = G_JI(−R)ᴴ, as a Hermitian G(k) gives, and needs every C to be real. The output then obeys χ_AB(R) = χ_BA(−R)ᴴ, and the mirror is returned as a conjugate transpose. `set_Cs` records whether C is real on all ranks, and the Hermitian choice with complex C makes `cal_chi0s` throw on every rank. For real `T` the Hermitian choice is the transpose symmetry. If the caller has not chosen, `LIBGDLA_PERIODIC_CHI0_SYMMETRY=off`, `transpose` or `hermitian`, set on all ranks, selects one. With MgO k888 inputs the transpose symmetry shortened a χ₀ call by 25–39%: from 437.9 to 277.7 s for the CPU atom-pair layout on 4 ranks × 7 cores, and on four gfx906 DCUs from 20.40 to 15.18 s for atom-pair and from 14.82 to 9.07 s for shared X.

With `chi.use_gpu()` and no explicit layout, the solver defaults to shared X
when `GDLA_HAS_SHARED_X` is 1 in `gdla/gdla_config.h`. Both GPU transports
require LibDDLA's `ddlaBroadcast` and `ddlaExchange` APIs. With
`-DGDLA_ENABLE_GPU_AWARE_MPI=ON`, X moves through `MPI_Sendrecv` on device
buffers, which requires verified GPU-aware MPI. Otherwise,
`-DGDLA_ENABLE_RCCL=ON` or `-DGDLA_ENABLE_NCCL=ON`
enables broadcasts through LibDDLA only if its `ddla/ddla_config.h` sets
`DDLA_HAS_CCL` to 1. This route works with host-only MPI. Without either
transport, GPU runs default to atom-pair and `set_parallel` rejects an
explicit shared-X request on every rank. See the
[build requirements](docs/contraction-tuning.md#periodic-polarizability).

On four gfx906 DCUs with MgO k888 inputs and the MPI exchange, the shared-X layout took 9.1 s per χ₀ call with the transpose symmetry, against 15.2 s for the atom-pair layout. On the GPU, X and the crossed half product Y share an arena of `LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB` (default 2048 MiB), in every layout. X is produced in batches that leave room for Y: the Y of one atom pair with the translation-grid and local-y layouts, the whole Y of the rank with atom-pair. If one X panel and that Y do not fit, `cal_chi0s` throws on every rank. The outputs a rank owns must fit `LIBGDLA_PERIODIC_CHI0_DEVICE_OUT_MIB` (default 1024 MiB). If the translation-grid planner finds no candidate that fits, `cal_chi0s` throws on every rank. CPU runs share X by default through host MPI. The X panels are ordered by translation and cut into rounds of at most `LIBGDLA_PERIODIC_CHI0_X_ROUND_MIB` (default 1024 MiB). A translation larger than a round is split between its tiles, so only a single X tile larger than the budget can make a round exceed it. `set_parallel` reads these budgets for the selected backend, and every rank uses the smallest value set on any rank. A value that is not a finite positive number of MiB makes it throw on every rank. In each round the panels go, largest estimated GEMM cost first, to the least loaded rank allowed to produce them, `MPI_Allgatherv` gives every rank the whole round, and the closures add the terms that read it before the next round starts. A rank therefore holds one round of X instead of the whole X. With the same inputs and symmetry on 4 ranks × 7 cores, a χ₀ call took 180 s, against 278 s for the atom-pair layout. With the full auxiliary basis (647 functions on Mg and 514 on O), the rounds and the one-neighbour scratch reduced the peak node memory of a k888 χ₀ call from 85.6 to 7.6 GiB on four nodes with one 28-core rank each and cut its time from 556 to 506 s. On eight such nodes, peak memory fell from 84.1 to 6.8 GiB and the time from 317 to 276 s. On 12 gfx906 DCUs the same call took 22.5 s with at most 6.0 GiB per device. Set `LIBGDLA_PERIODIC_CHI0_LAYOUT=atom-pair`, `local-y` or `shared-x` on all ranks to replace the default, or select a layout with `use_translation_grid` or `use_local_crossed_half` before `set_parallel`. The exchange runs only when every rank has the same left atoms and, on the GPU, a device output buffer; otherwise each rank computes its own X. A rank that owns no output of an atom still produces and receives its share of that atom's X. The translation-grid and local-y layouts build the crossed half-product Y only for the outputs a rank owns. On the CPU, local-y keeps the atom-pair owners and took 239 s at 19.7 GiB in the same test. `chi.last_dispatch()` reports the route of the last call on that rank, including whether X was exchanged, whether mirrors were conjugated and how many blocks were returned as mirrors. With `LIBGDLA_CHI0_MEMORY` set on every rank before `set_parallel`, each call prints on standard error the largest and smallest peak over the ranks of each internal buffer class, the time of each stage, and the timeline of the rank with the largest host peak. With NCCL or RCCL, the report waits for each X exchange to finish, so the exchange time is not counted in the closures. The ledger counts the buffers the solver holds during the call, not process RSS or all device memory, and leaves out the stored inputs and the previous result. The report is collective, so `set_parallel` throws on every rank if only some ranks set the variable.

With the translation grid (the default shared-X layout and `use_translation_grid`), the outputs of each atom pair (A,B) are placed in one of three ways. A pair whose outputs give every rank at least eight translations and that costs more than half of a rank's share of A is dealt round-robin over all ranks; with MgO k888 every pair is. Any other pair goes whole to the rank of its right atom B. Every rank gets the same number of right atoms of each species (equal auxiliary and AO sizes), dealt round-robin in atom order. The planner also tries assigning the most expensive atoms first to the least loaded rank. It prefers the plan that fits the device budget, then the one within the balance limit, then the lower maximum estimated closure cost. Ties keep atom order. The atoms left over when a species does not divide by the rank count are cut, per left atom, by estimated cost. Only outputs that get a direct or crossed term are planned. This plan is kept unless it gives a rank more than 1.25 times the mean estimated closure cost or output bytes, or, on the GPU, more output bytes than `LIBGDLA_PERIODIC_CHI0_DEVICE_OUT_MIB`. That happens, for example, when screening leaves most pairs with one right atom or when one atom has far more neighbours than the rest. The outputs are then cut again. The right atoms are laid end to end and cut into one range per rank of equal estimated cost, of equal bytes, or of an equal sum of the two shares; in the last cut, a range mixes the species in proportion. A right atom then spans one or two ranks, more only if it alone exceeds a rank's share. Every output dealt round-robin is the last alternative. The planner ranks these candidates by device budget compliance, the 1.25 balance limit, peak per-rank packed C for right atoms, and finally imbalance. With shared X on several ranks a rank then holds the C of its right atoms and of the atoms whose X it produces. The producers of an atom are the ranks that close it as a right atom, widened to neighbouring ranks until the atom has its share of the X work; an atom that no rank closes as a right atom is produced by every rank. When every rank produces every atom, as with k888, every rank holds every atom as before. On eight CPU nodes with exact folds of the MgO k444 inputs into 16-, 32- and 64-atom cells, this cut the host memory per rank by 67–73% and the time by about 2%. On four gfx906 DCUs the 16-atom cell took 20.5 instead of 32.7 s. The 32- and 64-atom cells ran on one 4-DCU node with `LIBGDLA_PERIODIC_CHI0_DEVICE_OUT_MIB` raised to 2048 and 4096 MiB; with the default their outputs do not fit.

## Build and test

Supply a LibDDLA installation exposing the handle-based distributed and batched GEMM APIs, LibRI and cereal headers, MPI, and BLAS. The reference tests additionally use LibComm and OpenMP. CMake builds a static LibGDLA library by default. Set `-DBUILD_SHARED_LIBS=ON` for a shared library. GEMM, Cholesky and no-pivot LU are compiled for float, double and their complex counterparts. The GPU implementations dispatch through the selected LibDDLA backend. Use the C++ compiler and MPI ABI of the selected LibDDLA build.

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libddla \
  -DLIBRI_INCLUDE_DIR=/path/to/LibRI/include \
  -DCEREAL_INCLUDE_DIR=/path/to/cereal/include \
  -DLIBCOMM_INCLUDE_DIR=/path/to/LibComm/include
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build --prefix /path/to/libgdla
```

Use `-DGDLA_TEST_GPU=ON` with a GPU-enabled dependency and a GPU allocation. The matrix, triangular-update, and factorization suites use 1, 4, and 6 CPU ranks and 1 and 4 GPU ranks. A two-rank failure-injection test verifies that all ranks can catch a panel allocation or decoding failure, preserve the previous output, and retry the multiplication. GPU contraction tests require one visible device per node-local rank. The four-rank periodic χ₀ GPU test also selects the shared-X layout explicitly when the build has a device transport for X (`GDLA_HAS_SHARED_X`). Without one, both periodic χ₀ GPU tests check that `set_parallel` rejects the request. Use `-DBUILD_TESTING=OFF` to build and install the library, headers and CMake package without building reference tests.

The matrix, factorization, triangular-update, and panel-failure test executables
accept `--mpi` for a verified GPU-aware MPI runtime or `--ccl` for the vendor
collective library. With `--gpu` they use LibDDLA's default GPU transport.

An installed consumer can use `find_package(LibGDLA CONFIG REQUIRED)` and link `gdla::gdla`. Make LibDDLA, LibRI, and cereal discoverable to the consumer. The license notice for the ported LibRI code is in [licenses/LibRI-NOTICE.md](licenses/LibRI-NOTICE.md).

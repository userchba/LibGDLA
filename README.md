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

Include `<gdla/contractions.hpp>`. The Gamma-point ports support real FP64 and unrestricted output sectors. CPU GW also supports image-resolved multi-k contractions. `gdla::contractions::Native` stores each rank's contributions under an atom, partner atom, and relative cell. Inputs use LibRI tensors. Redistribution combines additive contributions before threshold screening.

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

When the distributed paired path is enabled with `GDLA_MPI_DENSE_PAIR=1`,
it retains both device layouts of the most recently used coefficient field
across signed time pairs. With GPU-aware MPI it also reuses one device
broadcast buffer per rank across the contraction phases and cached time pairs.
Its capacity follows the largest local owner contribution for the selected
panel width. `GDLA_MPI_DENSE_CACHE_C=0` selects the original
per-call upload. Replacing or freeing that coefficient field releases its
device cache.

The experimental symmetric route is limited to gfx906 with 256 atoms, DZP
dimensions, a 2 × 2 grid, and 32-atom panels. Enable `GDLA_TEST_SYMMETRIC_CWCG=1`
only if W and each signed G obey block transpose symmetry after screening
at every time point. The solver assumes this relation. It obtains the
12 contribution from the transpose of 21. Set `GDLA_TEST_TRIANGULAR_TERM22=1`
to compute upper atom pairs for 22, and additionally `GDLA_TEST_TRIANGULAR_H11=1`
to do the same for the 11 closure. Each diagonal AO block is computed in full.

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

### Periodic CWCG on CPU and GPU

For real FP64, call `GW::use_atom_pairs(ao, aux)` and pass the actual positive three-component period to `set_parallel`. A non-Gamma period selects the image-resolved solver. For complex FP64, or to select the panel size, construct `gdla::contractions::PeriodicGW<T> gw(ao, aux, panel_terms)` directly and use the same public setters, suffixes and `cal_Sigmas`. Call `gw.use_gpu()` before `set_parallel` for a GPU-enabled LibDDLA build.

CPU panels default to 32 terms per rank. The planner splits each owner's
terms as evenly as possible across panels. Equal term counts can have
different costs when basis sizes vary. An owner with fewer terms than
panels has some empty slices.

Within a panel, one worker accumulates all contributions to a given
output block in walk order. Different output blocks can run concurrently.
If there are fewer output blocks than threads, the outer loop runs
serially and BLAS can parallelize individual products. The same block
can move to a different worker in the next panel.

The CPU planner deals terms round-robin over each owner's outputs.
In Close22 each owner compares this schedule to the original walk order.
If W is remote it also considers taking 2 or 4 consecutive terms per
output. The planner counts each remote X, W and C block once per panel.
It switches only for fewer remote bytes and at least as many panels with
enough outputs for the team as when taking one term at a time. All ranks
exchange the choices before sending data. Close21 and Close12
keep walk order to reuse packed W·X products.

Each CPU stage reuses receive storage by element count. On each rank
the live receive payload, including idle buffers, is bounded by twice the
largest batch receive payload seen in that stage. Only idle buffers can
be evicted. Reusing storage still requires receiving the current data.

Accumulation order is independent of panel size. Bitwise equality also
requires reproducible GEMMs across BLAS thread counts and OpenMP
execution contexts. With OpenBLAS 0.3.29, MgO k444 GEMMs inside and
outside an active team differed by up to 5e-15 even with one BLAS thread.

GPU panels default to 256 terms per rank and can grow to 1,024 when the estimated temporary and partial products fit in 64 MiB. The estimate uses the largest orbital and auxiliary basis sizes and the scalar type. An explicit panel size overrides these defaults. All ranks supply identical basis definitions, periods, thresholds, suffixes and call order. Inputs are real-space tensors already transformed by the caller. This path covers the four unrestricted GW attachments. Periodic scalar-tile GW is outside its scope.

A persistent numerical block has one owner for its oriented atom pair and centered relative translation. Setters sum additive rank contributions and periodic aliases before strict max-norm screening, then balance surviving blocks by bytes. Each output owner computes and keeps its entire block. The calculation forms one distributed pair intermediate at a time and transfers requested operand blocks directly from their owners for each batch. Sparse key directories are replicated.

On GPU, the output owner batches equal shapes with `gemmBatched` and mixed shapes with `gemmVbatched`. A device reduction accumulates the partial products. A local preparation failure is agreed before the next exchange and reported on every rank. A failed `cal_Sigmas` throws on every rank. On the CPU every rank then keeps its previous Σ; the GPU route clears Σ before it runs, so every rank is left without one.

#### Periodic GPU device residency

Call `gw.use_gpu()` on every rank before `set_parallel`. Both CUDA and HIP use device-resident contraction storage. Multi-rank GPU execution requires a LibDDLA build using CCL (NCCL or RCCL).
MPI carries routing metadata. When the LibGDLA RCCL/NCCL option is enabled,
the solver initializes a sparse halo communicator once and exchanges only
the packed blocks each peer needs. Otherwise it uses LibDDLA's device
packet exchange. The former staging opt-out is rejected.

The host setters fold and screen the input, then upload each owned field once. C is packed in three layouts for the four GW attachments. The solver releases the host numerical copy after upload and keeps the owned inputs, requested remote blocks, pair intermediates and accumulating Sigma on the device. Replacing or freeing a field invalidates its cached remote blocks. A change in the screened key directories rebuilds the routing plan. Each output block still has one owner. `local_input_bytes()` counts logical owned input payload and excludes the extra layouts, remote blocks and scratch.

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

## Periodic polarizability

For an unrestricted periodic cell, construct `gdla::contractions::PeriodicPolarizability<T> chi(ao, aux)`. Real and complex FP64 use the same interface. Select `chi.use_gpu()` before parallel setup for a GPU build of LibDDLA. Each rank supplies its additive real-space blocks through the ordinary setters.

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

The solver folds relative cells and screens the combined input. For each sign order it contracts C with the translated Green function in panels of up to 256 target orbital columns (a single wider atom stays intact). It uses the resulting pair intermediates in the direct and crossed terms. The crossed term uses a plain transpose, including for complex inputs. Each output atom-pair and cell has one MPI owner. The direct term uses scratch for one output at a time. The GPU keeps the right-hand coefficient panels across time points and the intermediate between its two direct GEMMs on the device. Replacing or freeing C clears the cached panels.

This implementation targets small primitive cells with several translations.
Each screened C or G tile has one persistent owner. Every rank holds the
global directory of keys and owners. In `cal_chi0s()`, each rank fetches
C tiles on demand and caches two packed host layouts for the sites it needs.
It fetches the required subsets of both signed G fields on each call.
The directory, overlapping subsets, cached coefficients and assembled X
can still limit memory scaling for large cells or fine meshes. Irreducible
output sectors require a different solver.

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

On four gfx906 DCUs with MgO k888 inputs and the MPI exchange, the shared-X layout took 9.1 s per χ₀ call with the transpose symmetry, against 15.2 s for the atom-pair layout. CPU runs share X by default through host MPI: each rank computes every N-th X panel and the ranks broadcast them. With the same inputs and symmetry on 4 ranks × 7 cores, a χ₀ call took 180 s, against 278 s for the atom-pair layout; the node's peak memory rose from 22.1 to 27.4 GiB because every rank holds the whole X. Set `LIBGDLA_PERIODIC_CHI0_LAYOUT=atom-pair`, `local-y` or `shared-x` on all ranks to replace the default, or select a layout with `use_translation_grid` or `use_local_crossed_half` before `set_parallel`. The exchange runs only when every rank has the same left atoms and, on the GPU, a device output buffer; otherwise each rank computes its own X. The translation-grid and local-y layouts build the crossed half-product Y only for the outputs a rank owns. On the CPU, local-y keeps the atom-pair owners and took 239 s at 19.7 GiB in the same test. `chi.last_dispatch()` reports the route of the last call on that rank, including whether X was exchanged, whether mirrors were conjugated and how many blocks were returned as mirrors.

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

## 3D J-parallel CWCG Term 22 (experimental)

On multi-GPU runs with `GDLA_MPI_DENSE_PAIR=1`, LibGDLA provides an experimental 3D $J$-parallel contraction path for real FP64 Gamma-point paired CWCG Term 22:

$$\Sigma_{AB}^{22,\pm,ps} = \sum_{r_J=0}^{P_J-1} \sum_{J \in \mathcal{J}_{r_J}} \sum_{j\mu\nu} X_{AJ}^{\pm,\mu pj} W_{AB}^{\mu\nu} C_{BJ}^{\nu sj}, \qquad X^{\pm} = C G^{\pm}$$

The 2D process grid $P = P_A \times P_B$ is remapped to a logical 3D grid $P = P_A \times P_B \times P_J$ with coordinates $(r_A, r_B, r_J)$. Each $J$-layer contracts a disjoint cyclic subset $\mathcal{J}_{r_J}$ using the existing device-resident $WC$ batched GEMM, gfx906 `term22_nn_product` / Split-K / GEMM kernels, and signed $\pm\tau$ pairing, then reduces partial $\Sigma^{\pm,(r_J)}$ along $J$ via `ncclReduceScatter` (never `Allreduce`) and accumulates (`+=`) back onto the original 2D `Pair2D_Grid` owners before Terms 11/12/21 are added.

### Enabling and tuning

| Environment variable | Values | Description |
|---|---|---|
| `GDLA_MPI_DENSE_PAIR` | `1` | Required to activate the distributed dense paired GPU CWCG path. |
| `GDLA_TERM22_J_LAYERS` | integer $\ge 1$ (default `1`) | Number of $J$-layers $P_J$. `1` keeps the original 2D SUMMA implementation untouched. When $P_J > 1$, $(P_A, P_B)$ is factored from $P / P_J$ unless overridden. |
| `GDLA_TERM22_3D_GRID` | `<Pa>x<Pb>x<Pj>` | Explicit 3D logical grid override (must satisfy $P_A \cdot P_B \cdot P_J = P$). Example: `2x1x2`, `1x2x2`, `2x2x2`, `4x1x2`. |
| `GDLA_TERM22_3D_MAP` | `auto` \| `j_inner` \| `layer_major` | Rank-to-coordinate mapping. `j_inner` (`rank = (rB*Pa + rA)*Pj + rJ`) preserves exact 2D $X$ ownership (zero $X$ redistribution) and keeps $J$-layer $W$/$\Sigma$ communication intra-node on 4-GPU nodes; `layer_major` (`rank = (rJ*Pa + rA)*Pb + rB`) keeps each $P_A \times P_B$ layer contiguous. |
| `GDLA_MPI_DENSE_PANEL` | integer (default `32`) | $J$-panel width inside each $J$-layer. `32` enables the fused gfx906 `term22_nn_product` kernel for DZP `(13 AO, 61 AUX)`. |
| `GDLA_TERM22_3D_PROFILE` | `0` \| `1` \| `2` | `1`: detailed per-stage timing (with device syncs), communication bytes, and peak VRAM. `2`: un-instrumented total CWCG/Term 22 wall time plus exact communication bytes and peak VRAM. |

### Applicability and Phase 1 limitations

- **Scope**: Real FP64 Gamma-point paired CWCG Term 22 only. Terms 11/12/21, $\chi_0$, periodic multi-$k$ CWCG, and the public `gdla::Matrix` interface are unchanged.
- **Transport**: Requires RCCL/NCCL (`GDLA_HAS_PANEL_CCL`) with a distinct GPU per local rank. Unsupported grids (e.g., $P_J \nmid P$ or mismatched `GDLA_TERM22_3D_GRID`) raise `std::invalid_argument`; unsupported basis dimensions or transports decline/error explicitly rather than producing wrong results.
- **Triangular symmetry**: Experimental triangular symmetry flags are automatically disabled when 3D Term 22 is active.
- **Caching & memory**: The 3D-distributed $C$ buffer is cached alongside the 2D coefficient cache (`GDLA_MPI_DENSE_CACHE_C`, default enabled) across imaginary-time pairs and invalidated automatically when $C$ is replaced. Replicated $W$ and cached $C$ increase peak device memory compared to 2D SUMMA.
- **Verification & benchmark binaries**: Built as `gdla_term22_3d_test` (numerical correctness suite) and `gdla_term22_3d_bench` (C128/C256 DZP performance benchmark).

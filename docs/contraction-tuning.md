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

## Periodic polarizability

`PeriodicPolarizability<T>` forms intermediate products X and Y before
accumulating χ₀. The following layouts change which products a rank computes.
They all replicate screened inputs, so adding ranks may leave a large memory
cost on every rank.

| `LIBGDLA_PERIODIC_CHI0_LAYOUT` | When to try it | Constraint or cost |
|---|---|---|
| `atom-pair` | Establish a reference with atom-pair ownership and no X exchange. | Ranks can repeat work. This is the GPU default without an X transport. |
| `local-y` | Keep that ownership and form Y only for local outputs. Try this when shared X costs too much memory or communication. | X is still computed locally. |
| `shared-x` | Spread translations across ranks when many outputs reuse X. This is the CPU default and the GPU default with `GDLA_HAS_SHARED_X=1`. | Each participating rank needs the assembled X. A GPU build without this capability rejects an explicit request at setup. |

For example, compare these in separate launches of the same application.
Remove any explicit layout and symmetry selections in the caller first.

```bash
export LIBGDLA_PERIODIC_CHI0_SYMMETRY=off
export LIBGDLA_PERIODIC_CHI0_LAYOUT=local-y
# Run the application and record time and peak memory.
export LIBGDLA_PERIODIC_CHI0_LAYOUT=shared-x
# Repeat if the build supports this layout.
```

The corresponding API choices are `use_translation_grid(false)`,
`use_local_crossed_half()` and `use_translation_grid(true, true)`.
`use_translation_grid(true)` alone distributes translations without sharing X.
After `cal_chi0s()`, inspect `chi.last_dispatch()`. A true `translation_grid`
can coexist with `shared_x == false`. Exchange requires multiple ranks,
identical left-atom sets and, on GPU, device output buffers on every rank.
Otherwise each rank computes its own X.

### When is mirroring valid?

Keep `LIBGDLA_PERIODIC_CHI0_SYMMETRY=off` (default) unless **both signs**
satisfy the chosen relation separately, including the keys retained after
folding and screening. Compare each block with its partner at the wrapped
negative translation. Check representative times and diagonal blocks too.

| Value | Required input relation for each sign | Method before setup |
|---|---|---|
| `transpose` | `G_IJ(R) = transpose(G_JI(-R))` | `chi.use_transpose_symmetry()` |
| `hermitian` | `G_IJ(R) = adjoint(G_JI(-R))` and every C is real | `chi.use_hermitian_symmetry()` |

**The solver does not validate the G relations.** A wrong choice can silently
change χ₀. Complex G generally distinguishes transpose from conjugate
transpose. Hermitian mode rejects nonreal C. For real scalars the two modes
coincide. Mirroring saves work in the final contractions while leaving the
half-products intact. Inspect `transpose_symmetry`, `conjugate` and the local
`mirrored` count. The rank computing a mirror pair returns both blocks, so
compare outputs by global key across ranks.

## Periodic GW

Use `GW::use_atom_pairs(ao, aux)` for real multi-cell GW. The Γ dense-block
layout rejects a non-unit period. Use `PeriodicGW<T>` directly for complex
FP64, explicit panel sizes or device output.

- **CPU** starts at 32 terms per rank per panel. A panel with fewer output
  blocks than OpenMP threads runs the outer loop serially and can rely on
  threaded BLAS. If many panels have too few blocks, try a larger third
  constructor argument, e.g. `PeriodicGW<double> gw(ao, aux, 64)`.
  Compare memory and time with the default. Avoid oversubscribing cores
  when several output blocks already run in parallel.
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

A declined pair leaves both outputs untouched. Always check the return value.
`can_try_Sigmas_pair()` only checks setup. See the
[paired reference test](../tests/public_dense_fixed.cpp).

| GPU configuration | How to select it | Input requirements |
|---|---|---|
| One rank | `use_dense_blocks(ao, aux, block_size)` and `use_gpu()` | At most 128 atoms, exactly 13 orbitals and 61 auxiliary functions per atom, all pairs present in C, W and both G fields. |
| Multiple ranks | `use_atom_pairs(ao, aux)`, `use_gpu()` and `GDLA_MPI_DENSE_PAIR=1` | Same 13/61 dimensions, at most 256 atoms and at least the larger grid dimension. Sparse keys are allowed. |

On multiple ranks, `GDLA_MPI_DENSE_CACHE_C` defaults to 1 for the paired path.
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

**Experimental symmetry.** Leave `GDLA_TEST_SYMMETRIC_CWCG`,
`GDLA_TEST_TRIANGULAR_TERM22` and `GDLA_TEST_TRIANGULAR_H11` unset for general
inputs. They form a chain in that order, each requiring the previous option.
The paired route restricts these experiments to gfx906, 256 atoms, a 2 × 2
grid and panel width 32. Independently verify block transpose symmetry of W
and each signed G before enabling them. Hardware eligibility cannot establish
that identity.

## Checking a change

1. For multi-rank Γ GPU runs, assign distinct local devices and build with
   `GDLA_ENABLE_NCCL` (CUDA), `GDLA_ENABLE_RCCL` (HIP) or
   `GDLA_ENABLE_GPU_AWARE_MPI` with verified device-buffer MPI. When both
   transports are built, Γ defaults to MPI. Compare
   `GDLA_GAMMA_GPU_TRANSPORT=ccl` only with the collective backend available.
   For periodic χ₀ check `GDLA_HAS_SHARED_X` in `gdla/gdla_config.h`.
2. With tests enabled, run the [reference cases](../cmake/Contractions.cmake)
   from a build with the same dependencies. For example, with four CPU slots:

   ```bash
   ctest --test-dir build -R '^(contractions|periodic_chi0|periodic_gw)_cpu_(1|4)$' --output-on-failure
   ```

3. In your application, compare the exact set of global output keys, unique
   ownership, shapes and all entries against the reference. Include both
   signs, a screened case and a second call with changed input. Reject
   nonfinite values and apply the same absolute and relative tolerances.
4. Disable audit and profiling flags for timing. Hold rank placement and
   inputs fixed. Compare the slowest rank's elapsed time for setup, first
   result and repeated calls, including any required transfers. Record peak
   host and device memory. Keep an optimization only if it helps the actual
   workload within its memory budget.

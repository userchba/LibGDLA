#pragma once

#include <cstddef>
#include <optional>

namespace gdla {

enum class ContractionBackend : int { GDLA = 0, LibRI = 1 };
enum class PeriodicChi0Layout : int { Auto = 0, AtomPair = 1, LocalY = 2, SharedX = 3 };
enum class PeriodicChi0Symmetry : int { Auto = 0, Off = 1, Transpose = 2, Hermitian = 3 };
enum class PeriodicChi0CoeffStorage : int { Both = 0, LeftOnly = 1 };
enum class PeriodicGwLayout : int { Auto = 0, Grid3D = 1, Row = 2 };
enum class PeriodicBatchMode : int { Auto = 0, Batched = 1, VBatched = 2 };
enum class PeriodicExxCpuLocal : int { Auto = 0, Off = 1, On = 2, Rank = 3 };
enum class GammaGpuTransport : int { Auto = 0, MPI = 1, CCL = 2 };
enum class GammaDensePairMode : int { Auto = 0, Off = 1, On = 2 };

// Programmatic runtime configuration for LibGDLA contractions.
// Pass to a solver via set_options(opts) before set_parallel(), or configure
// process-wide defaults with set_default_options(opts).
struct Options {
    ContractionBackend backend = ContractionBackend::GDLA;

    struct PeriodicGW {
        std::optional<bool> compact_gpu;
        std::optional<bool> pair;
        PeriodicGwLayout layout = PeriodicGwLayout::Auto;
        std::optional<int> cpu_cache_mib; // nullopt = 512 * omp_get_max_threads() (min across ranks); >= 0.
        bool cpu_transpose = false;
        bool cpu_hermitian = false;
        bool device_residency = true;
        bool real_cw = true;
        bool sector_real_c = false;
        bool balance = false;
        bool resident_c = false;
        bool keep_w = false;
        bool keep_spins = false;
        bool shared_slices = true;
        PeriodicBatchMode batch_mode = PeriodicBatchMode::Auto;
        int batch_streams = 0; // 0 = backend default; explicit values must be in [1, 8].
    } periodic_gw;

    struct PeriodicChi0 {
        PeriodicChi0Layout layout = PeriodicChi0Layout::Auto;
        PeriodicChi0Symmetry symmetry = PeriodicChi0Symmetry::Auto;
        PeriodicChi0CoeffStorage coeff_storage = PeriodicChi0CoeffStorage::Both;
        double x_round_mib = 1024.0;
        double device_x_mib = 2048.0;
        double device_out_mib = 1024.0;
        bool memory_report = false;
    } periodic_chi0;

    struct PeriodicEXX {
        int cpu_cache_mib = 4096;
        PeriodicExxCpuLocal cpu_local = PeriodicExxCpuLocal::Auto;
    } periodic_exx;

    struct GammaGW {
        GammaGpuTransport transport = GammaGpuTransport::Auto;
        GammaDensePairMode mpi_dense_pair = GammaDensePairMode::Auto;
        bool mpi_dense_cache_c = true;
        int mpi_dense_panel = 0; // 0 = auto (32), otherwise fixed in [1, 128].
        bool mpi_dense_reinit = false;
        int dense22_panel = 0;   // 0 = disabled, otherwise in [1, 128].
        bool dense22_x = false;
        bool h11_dense = false;
        bool term22_dense = false;
        int term22_j_panel = 0;  // 0 = automatic, otherwise in [1, 128].
        bool term22_disable_nn = false;
        bool experiment_weight_algo0 = false;
        bool symmetric_cwcg = true;
        bool triangular_term22 = true;
        bool triangular_h11 = true;
    } gamma_gw;

    struct GammaChi0 {
        int dense_mode = 0;      // 0 = tiled, 1 = dense, 2 = atom-pair MPI, 3 = atom-pair device.
        bool triangle = false;
        bool cache = false;
        bool reuse_y = false;
        bool pack_output = false;
        int j_group = 1;         // 1, 2, 4, or 8.
    } gamma_chi0;

    struct SuperAtom {
        int cluster_size = 0;    // 0/1 = disabled, >= 2 = target cluster size.
        bool async_pipeline = true;
        bool upper_only = true;
    } superatom;

    struct Diagnostics {
        bool dense22_audit = false;
        bool dense22_profile = false;
        bool dense22_gpu_profile = false;
        bool h11_profile = false;
        bool term22_profile = false;
        bool dense_chi0_audit = false;
        bool superatom_audit = false;
        bool superatom_subtiming = false;
    } diagnostics;
};

// Process-wide default options used by solvers without explicit set_options()
// and by low-level routines outside a solver scope.
Options default_options();
void set_default_options(const Options& opts);
void reset_default_options();

// RAII guard for temporarily overriding default_options() (e.g. in tests).
class ScopedDefaultOptions {
public:
    explicit ScopedDefaultOptions(const Options& opts);
    ~ScopedDefaultOptions();
    ScopedDefaultOptions(const ScopedDefaultOptions&) = delete;
    ScopedDefaultOptions& operator=(const ScopedDefaultOptions&) = delete;
private:
    Options previous_;
};

namespace detail {

// Active options for the calling thread: returns the enclosing ScopedOptions
// when inside a solver call, or default_options() otherwise.
Options active_options();

class ScopedOptions {
public:
    explicit ScopedOptions(const Options& opts) noexcept;
    ~ScopedOptions() noexcept;
    ScopedOptions(const ScopedOptions&) = delete;
    ScopedOptions& operator=(const ScopedOptions&) = delete;
private:
    const Options* previous_;
};

} // namespace detail

} // namespace gdla

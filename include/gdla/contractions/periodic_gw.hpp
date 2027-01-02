// Periodic GW keeps the host Sigma and the LibRI-style field names.
#pragma once
#include "periodic_cwcg.hpp"
#include "detail/libri_backend.hpp"
#include <memory>
#include <optional>

namespace gdla::contractions {

template<class T = double>
class PeriodicGW : private PeriodicCWCG<T> {
    using Core = PeriodicCWCG<T>;
public:
    using Core::Core;
    PeriodicGW() : Core({}, {}) {}
    using typename Core::Basis;
    using typename Core::Cell;
    using typename Core::Position;
    using typename Core::Native;
    using typename Core::XStars;
    using typename Core::CostWeights;
    using typename Core::PlacementCost;
    using Core::set_cost_model;
    using Core::calibrate_cost_model;
    using Core::last_plan;
    using Core::placement_cost;
    using Core::restored_x_blocks;
    using Core::restored_sigma_blocks;
    using Core::supports_output_sectors;
    using Core::check_spinor_pairs;
    using Core::retain_screened_Gs;

    static constexpr bool has_libri_backend = libri_detail::available;

    Native Sigmas;

    void use_gpu(bool enabled = true) {
        if (libri_active_) throw std::logic_error("Select the GW backend before set_parallel");
        Core::use_gpu(enabled);
    }

    void use_device_residency(bool enabled = true) {
        if (libri_active_) throw std::logic_error("Select GW device residency before set_parallel");
        Core::use_device_residency(enabled);
    }

    void prefer_compact_gpu(bool enabled = true) {
        if (libri_active_) throw std::logic_error("Select the periodic layout before set_parallel");
        Core::prefer_compact_gpu(enabled);
    }

    bool uses_compact_gpu() const { return !libri_active_ && Core::uses_compact_gpu(); }

#if DDLA_HAS_GPU
    using Core::compact_profile;
#endif

    // Configure solver options before set_parallel.
    void set_options(const gdla::Options& opts) {
        if (Core::comm_handle() != MPI_COMM_NULL || libri_active_) {
            throw std::logic_error("Configure GW options before set_parallel");
        }
        Core::set_options(opts);
        explicit_options_ = opts;
    }

    gdla::Options options() const {
        if (explicit_options_) return *explicit_options_;
        return (Core::comm_handle() != MPI_COMM_NULL || libri_active_) ? resolved_options_ : gdla::default_options();
    }

    // Opt into the LibRI contraction driver (requires GDLA_ENABLE_LIBRI_BACKEND=ON).
    // Overrides Options::backend when called before set_parallel.
    void use_libri(bool enabled = true) {
        if (Core::comm_handle() != MPI_COMM_NULL || libri_active_) {
            throw std::logic_error("Select the LibRI backend before set_parallel");
        }
        libri_requested_ = enabled;
    }

    bool using_libri() const noexcept { return libri_active_; }
    bool libri_uses_gpu() const noexcept {
#if GDLA_HAS_LIBRI_BACKEND
        return libri_ && libri_->using_gpu();
#else
        return false;
#endif
    }

    std::size_t local_input_bytes() const {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) return libri_->local_input_bytes();
#endif
        return Core::local_input_bytes();
    }

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, Cell period) {
        const gdla::Options opts = explicit_options_ ? *explicit_options_ : gdla::default_options();
        const bool use_libri_backend = libri_detail::resolve_use_libri(comm, libri_requested_, opts);
        if (use_libri_backend) {
#if GDLA_HAS_LIBRI_BACKEND
            auto next = std::make_unique<libri_detail::GwBackend<T>>();
            next->set_parallel(comm, positions, lattice, period, Core::ao_basis(), Core::using_gpu());
            libri_ = std::move(next);
            libri_active_ = true;
            resolved_options_ = opts;
            Sigmas.clear();
            host_sigma_valid_ = false;
            return;
#endif
        }
#if GDLA_HAS_LIBRI_BACKEND
        libri_.reset();
#endif
        libri_active_ = false;
        resolved_options_ = opts;
        Core::set_parallel(comm, positions, lattice, period);
        Sigmas.clear();
        host_sigma_valid_ = false;
    }

    void set_symmetry(bool active, const periodic_detail::OutputSectors::Map& sectors) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->set_symmetry(active, sectors);
            return;
        }
#endif
        Core::set_symmetry(active, sectors);
    }

    void set_x_stars(XStars stars) {
        if (libri_active_) throw std::logic_error("GW X stars are not supported by the LibRI backend");
        Core::set_x_stars(std::move(stars));
    }

    void set_Cs(const Native& v, double t, const std::string& s = "") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_Cs(v, t, s); return; }
#endif
        Core::set_Cs(v, t, s);
    }

    void set_Ws(const Native& v, double t, const std::string& s = "") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_Ws(v, t, s); return; }
#endif
        Core::set_Ws(v, t, s);
    }

    void set_Ws(const Matrix<T>& m, double t = 0.0, const std::string& s = "", Cell cell = {0, 0, 0}) {
        if (libri_active_) throw std::logic_error("Matrix bridge requires the native LibGDLA backend");
        Core::set_Ws(m, t, s, cell);
    }

    void set_Gs(const Native& v, double t, const std::string& s = "") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_Gs(v, t, s); return; }
#endif
        Core::set_Gs(v, t, s);
    }

    void set_Gs(const Matrix<T>& m, double t = 0.0, const std::string& s = "", Cell cell = {0, 0, 0}) {
        if (libri_active_) throw std::logic_error("Matrix bridge requires the native LibGDLA backend");
        Core::set_Gs(m, t, s, cell);
    }

    void set_Gs_pair(const Native& plus, const Native& minus, double threshold,
                     const std::array<std::string, 2>& names) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->set_Gs(plus, threshold, names[0]);
            libri_->set_Gs(minus, threshold, names[1]);
            return;
        }
#endif
        Core::set_Gs_pair(plus, minus, threshold, names);
    }

    void free_Cs(const std::string& s = "") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->free_Cs(s); return; }
#endif
        Core::free_Cs(s);
    }

    void free_Ws(const std::string& s = "") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->free_Ws(s); return; }
#endif
        Core::free_Ws(s);
    }

    void free_Gs(const std::string& s = "") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->free_Gs(s); return; }
#endif
        Core::free_Gs(s);
    }

    bool can_try_Sigmas_pair() const { return !libri_active_ && Core::can_try_pair(); }

    bool try_cal_Sigmas_pair(const std::string& c, const std::string& w,
                             const std::array<std::string, 2>& names, std::array<Native, 2>& out) {
        if (libri_active_) return false;
        return Core::try_apply_pair(c, w, names, out);
    }

    void cal_Sigmas(const std::array<std::string, 3>& suffix = {"", "", ""}) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->cal_Sigmas(Sigmas, suffix);
            host_sigma_valid_ = true;
            return;
        }
#endif
        // CPU calls commit on success. GPU calls clear Sigma first so a
        // failure leaves every rank empty.
        if (Core::using_gpu()) {
            Sigmas.clear();
            host_sigma_valid_ = false;
        }
        Core::apply(Sigmas, suffix);
        host_sigma_valid_ = true;
    }

    void cal_Sigmas(Matrix<T>& out, const std::array<std::string, 3>& suffix = {"", "", ""},
                    Cell cell = {0, 0, 0}) {
        if (libri_active_) throw std::logic_error("Matrix bridge requires the native LibGDLA backend");
        if (out.on_device()) cal_Sigmas_device(suffix);
        else cal_Sigmas(suffix);
        export_Sigmas(out, cell);
    }

    // Leave the completed owner-local Sigma on the device for GPU consumers.
    void cal_Sigmas_device(const std::array<std::string, 3>& suffix = {"", "", ""}) {
        if (libri_active_) throw std::logic_error("Device-resident output requires the native LibGDLA backend");
        Sigmas.clear();
        host_sigma_valid_ = false;
        Core::apply_device(suffix);
    }

    void export_Sigmas(Matrix<T>& out, Cell cell = {0, 0, 0}) const {
        if (libri_active_) throw std::logic_error("Matrix bridge requires the native LibGDLA backend");
        if (out.on_device()) {
            Core::export_result(out, cell);
        } else {
            const MPI_Comm comm = Core::comm_handle();
            if (comm == MPI_COMM_NULL) {
                throw std::logic_error("Run periodic GW before exporting Sigma to a CPU Matrix");
            }
            int host_ready = host_sigma_valid_ ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE, &host_ready, 1, MPI_INT, MPI_LAND, comm);
            if (!host_ready) {
                throw std::logic_error(
                    "Host Sigma is not available; run cal_Sigmas() or download_Sigmas() before exporting to a CPU Matrix");
            }
            Core::export_result(Sigmas, out, cell);
        }
    }

    void download_Sigmas() {
        if (libri_active_) return;
        auto next = Core::download_result();
        Sigmas.swap(next);
        host_sigma_valid_ = true;
    }

    // Borrowed, read-only pointers. Finish external device work before the next
    // calculation, set_parallel or solver destruction. Empty ranks get no callback.
    template<class Visit>
    void for_each_device_sigma(Visit visit) const {
        if (libri_active_) throw std::logic_error("Device-resident output requires the native LibGDLA backend");
        Core::for_each_device_result(visit);
    }

private:
    std::optional<gdla::Options> explicit_options_;
    gdla::Options resolved_options_{};
    std::optional<bool> libri_requested_;
    bool libri_active_ = false;
#if GDLA_HAS_LIBRI_BACKEND
    std::unique_ptr<libri_detail::GwBackend<T>> libri_;
#endif
    bool host_sigma_valid_ = false;
};

} // namespace gdla::contractions

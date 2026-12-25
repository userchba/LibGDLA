// Periodic GW keeps the host Sigma and the LibRI-style field names.
#pragma once
#include "periodic_cwcg.hpp"

namespace gdla::contractions {

template<class T = double>
class PeriodicGW : private PeriodicCWCG<T> {
    using Core = PeriodicCWCG<T>;
public:
    using Core::Core;
    using typename Core::Basis;
    using typename Core::Cell;
    using typename Core::Position;
    using typename Core::Native;
    using typename Core::XStars;
    using typename Core::CostWeights;
    using typename Core::PlacementCost;
    using Core::use_gpu;
    using Core::use_device_residency;
    using Core::prefer_compact_gpu;
    using Core::uses_compact_gpu;
#if DDLA_HAS_GPU
    using Core::compact_profile;
#endif
    using Core::set_cost_model;
    using Core::calibrate_cost_model;
    using Core::last_plan;
    using Core::placement_cost;
    using Core::local_input_bytes;
    using Core::set_symmetry;
    using Core::set_x_stars;
    using Core::restored_x_blocks;
    using Core::restored_sigma_blocks;
    using Core::supports_output_sectors;
    using Core::check_spinor_pairs;
    using Core::set_Cs;
    using Core::set_Ws;
    using Core::set_Gs;
    using Core::retain_screened_Gs;
    using Core::set_Gs_pair;
    using Core::free_Cs;
    using Core::free_Ws;
    using Core::free_Gs;

    Native Sigmas;

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, Cell period) {
        Core::set_parallel(comm, positions, lattice, period);
        Sigmas.clear();
        host_sigma_valid_ = false;
    }

    bool can_try_Sigmas_pair() const { return Core::can_try_pair(); }

    bool try_cal_Sigmas_pair(const std::string& c, const std::string& w,
                             const std::array<std::string, 2>& names, std::array<Native, 2>& out) {
        return Core::try_apply_pair(c, w, names, out);
    }

    void cal_Sigmas(const std::array<std::string, 3>& suffix = {"", "", ""}) {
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
        if (out.on_device()) cal_Sigmas_device(suffix);
        else cal_Sigmas(suffix);
        export_Sigmas(out, cell);
    }

    // Leave the completed owner-local Sigma on the device for GPU consumers.
    void cal_Sigmas_device(const std::array<std::string, 3>& suffix = {"", "", ""}) {
        Sigmas.clear();
        host_sigma_valid_ = false;
        Core::apply_device(suffix);
    }

    void export_Sigmas(Matrix<T>& out, Cell cell = {0, 0, 0}) const {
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
        auto next = Core::download_result();
        Sigmas.swap(next);
        host_sigma_valid_ = true;
    }

    // Borrowed, read-only pointers. Finish external device work before the next
    // calculation, set_parallel or solver destruction. Empty ranks get no callback.
    template<class Visit>
    void for_each_device_sigma(Visit visit) const {
        Core::for_each_device_result(visit);
    }

private:
    bool host_sigma_valid_ = false;
};

} // namespace gdla::contractions

// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once
#include "AtomPair_Inputs.h"
#include "Loop3_2D.h"
#include <memory>

namespace gdla::contractions::detail {
// Real Gamma RPA adapter. Select the basis with use_atom_pairs and call
// select_layout before set_parallel.
class RPA_Loop3_2D : public Pair2D::AtomPairInputs {
    using Base=Pair2D::AtomPairInputs;
    int edge_=0;
    bool gpu_requested_ = false;
    Chi0Dispatch chi0_dispatch_;

    struct GPUSolver {
        GPUSolver(std::shared_ptr<const Pair2D_Grid> owner_grid,
                  const Loop3::Dims& dims, int edge)
            : grid(std::move(owner_grid)), contractions(*grid, dims, dims, edge, true) {}
        // Keep the grid alive while any adapter uses this solver.
        std::shared_ptr<const Pair2D_Grid> grid;
        Loop3::Contractions contractions;
    };
    std::shared_ptr<GPUSolver> gpu_solver_;

public:
    Native chi0s;
    Chi0Dispatch chi0_dispatch() const noexcept { return chi0_dispatch_; }
    void set_Gs_pos(const Native& input, double threshold, const std::string& suffix = "") {
        store("Gs_pos_", suffix, input, threshold, 2);
    }
    void set_Gs_neg(const Native& input, double threshold, const std::string& suffix = "") {
        store("Gs_neg_", suffix, input, threshold, 2);
    }
    void free_Gs_pos(const std::string& suffix = "") { inputs_.erase("Gs_pos_" + suffix); }
    void free_Gs_neg(const std::string& suffix = "") { inputs_.erase("Gs_neg_" + suffix); }
    void use_gpu(bool enabled = true) {
        if (grid_) throw std::logic_error("Select the chi0 backend before set_parallel");
        gpu_requested_ = enabled;
    }
    // Zero selects atom-pair panels. A positive width selects block-cyclic SUMMA.
    void select_layout(int edge) {
        if (grid_) throw std::logic_error("Select chi0 layout before set_parallel");
        edge_=edge;
    }
    void set_parallel(const MPI_Comm& comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, const Cell& period) {
        const bool gamma = period == Cell{1,1,1} && !ao_.empty();
        const int mode = gpu_requested_ && !gamma ? -1 : edge_;
        Loop3::detail::validate_options(comm, mode, gpu_requested_);
        gpu_solver_.reset();
        chi0_dispatch_ = {};
        Base::set_parallel(comm, positions, lattice, period);
        Pair2D::detail::check_basis(*grid_,ao_,aux_);
        if (gpu_requested_) {
            const Loop3::Dims dims{aux_, ao_, ao_};
            gpu_solver_ = std::make_shared<GPUSolver>(grid_, dims, edge_);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            Pair2D::initialize_device_panels(*grid_);
#endif
        }
    }
    void free_Cs(const std::string& suffix = "") {
        Base::free_Cs(suffix);
        if (gpu_solver_) gpu_solver_->contractions.release_gpu_workspace();
    }
    void cal_chi0s(const std::array<std::string,3>& suffix={"","",""}) {
        if (!grid_) throw std::logic_error("Call set_parallel before contracting");
        const auto c = inputs_.find("Cs_" + suffix[0]);
        const auto positive = inputs_.find("Gs_pos_" + suffix[1]);
        const auto negative = inputs_.find("Gs_neg_" + suffix[2]);
        int present = c != inputs_.end() && positive != inputs_.end() && negative != inputs_.end();
        MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!present)
            throw std::invalid_argument("Missing C or signed G for Loop3 chi0");
        if (gpu_solver_ && gpu_solver_->grid == grid_) {
            chi0s = native_output(gpu_solver_->contractions.chi0(
                c->second, positive->second, negative->second, &chi0_dispatch_));
            return;
        }
        const Loop3::Dims dims{aux_, ao_, ao_};
        Loop3::Contractions solver(*grid_, dims, dims, edge_, gpu_requested_);
        chi0s = native_output(solver.chi0(c->second, positive->second, negative->second, &chi0_dispatch_));
    }
};
}

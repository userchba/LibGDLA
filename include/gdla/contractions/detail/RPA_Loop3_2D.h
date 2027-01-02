// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once
#include "AtomPair_Inputs.h"
#include "Loop3_2D.h"
#include "SuperAtom_Clusters.h"
#include "../periodic_chi0.hpp"
#include <gdla/gdla_config.h>
#include <memory>
#include <optional>

namespace gdla::contractions::detail {
// Real Gamma RPA adapter. Select the basis with use_atom_pairs and call
// select_layout before set_parallel.
class RPA_Loop3_2D : public Pair2D::AtomPairInputs {
    using Base=Pair2D::AtomPairInputs;
    int edge_=0;
    bool gpu_requested_ = false;
    std::optional<gdla::Options> explicit_options_;
    gdla::Options resolved_options_{};
    std::optional<bool> libri_requested_;
    std::unique_ptr<PeriodicPolarizability<double>> libri_rpa_;
    Chi0Dispatch chi0_dispatch_;
    int superatom_cluster_size_ = 0;
    bool superatom_explicit_ = false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
    std::map<std::string, Pair2D::SuperAtomCache> superatom_caches_;
#endif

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
    static constexpr bool has_libri_backend = libri_detail::available;
    Native chi0s;
    Chi0Dispatch chi0_dispatch() const noexcept { return chi0_dispatch_; }
    void set_options(const gdla::Options& opts) {
        if (grid_ || libri_rpa_) throw std::logic_error("Configure chi0 options before set_parallel");
        explicit_options_ = opts;
    }
    gdla::Options options() const {
        if (explicit_options_) return *explicit_options_;
        return (grid_ || libri_rpa_) ? resolved_options_ : gdla::default_options();
    }
    void use_libri(bool enabled = true) {
        if (grid_ || libri_rpa_) throw std::logic_error("Select the LibRI backend before set_parallel");
        libri_requested_ = enabled;
    }
    bool using_libri() const noexcept { return bool(libri_rpa_); }
    bool libri_uses_gpu() const noexcept { return libri_rpa_ && libri_rpa_->libri_uses_gpu(); }
    void set_symmetry(bool active, const std::map<std::pair<int, int>, std::set<Cell>>& sectors) {
        if (libri_rpa_) {
            libri_rpa_->set_symmetry(active, sectors);
            return;
        }
        Base::set_symmetry(active, sectors);
    }
    void set_Gs_pos(const Native& input, double threshold, const std::string& suffix = "") {
        if (libri_rpa_) { libri_rpa_->set_Gs_pos(input, threshold, suffix); return; }
        store("Gs_pos_", suffix, input, threshold, 2);
    }
    void set_Gs_neg(const Native& input, double threshold, const std::string& suffix = "") {
        if (libri_rpa_) { libri_rpa_->set_Gs_neg(input, threshold, suffix); return; }
        store("Gs_neg_", suffix, input, threshold, 2);
    }
    void free_Gs_pos(const std::string& suffix = "") {
        if (libri_rpa_) { libri_rpa_->free_Gs_pos(suffix); return; }
        inputs_.erase("Gs_pos_" + suffix);
    }
    void free_Gs_neg(const std::string& suffix = "") {
        if (libri_rpa_) { libri_rpa_->free_Gs_neg(suffix); return; }
        inputs_.erase("Gs_neg_" + suffix);
    }
    void use_gpu(bool enabled = true) {
        if (grid_ || libri_rpa_) throw std::logic_error("Select the chi0 backend before set_parallel");
        gpu_requested_ = enabled;
    }
    // Zero selects atom-pair panels. A positive width selects block-cyclic SUMMA.
    void select_layout(int edge) {
        if (grid_ || libri_rpa_) throw std::logic_error("Select chi0 layout before set_parallel");
        edge_=edge;
    }
    // Opt-in spatial / sparsity-graph super-atom cluster blocking for GPU chi0.
    // Pass 0 or 1 to disable; values >= 2 group atoms into super-atom clusters.
    void use_superatom_clusters(int target_size = 8) {
        if (grid_ || libri_rpa_) throw std::logic_error("Configure super-atom clusters before set_parallel");
        if (target_size < 0) throw std::invalid_argument("Super-atom cluster size must be non-negative");
        superatom_cluster_size_ = target_size;
        superatom_explicit_ = true;
    }
    int superatom_cluster_size() const { return superatom_cluster_size_; }
    void set_parallel(const MPI_Comm& comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, const Cell& period) {
        const gdla::Options opts = explicit_options_ ? *explicit_options_ : gdla::default_options();
        gdla::detail::ScopedOptions scope(opts);
        const bool use_libri_backend = libri_detail::resolve_use_libri(comm, libri_requested_, opts);
        if (use_libri_backend) {
            auto next = std::make_unique<PeriodicPolarizability<double>>(ao_, aux_);
            next->set_options(opts);
            next->use_gpu(gpu_requested_);
            next->use_libri(true);
            next->set_parallel(comm, positions, lattice, period);
            gpu_solver_.reset();
            grid_.reset();
            inputs_.clear();
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            superatom_caches_.clear();
#endif
            chi0s.clear();
            chi0_dispatch_ = next->chi0_dispatch();
            resolved_options_ = opts;
            libri_rpa_ = std::move(next);
            return;
        }
        libri_rpa_.reset();
        const bool gamma = period == Cell{1,1,1} && !ao_.empty();
        const int mode = gpu_requested_ && !gamma ? -1 : edge_;
        Loop3::detail::validate_options(comm, mode, gpu_requested_);
        if (!superatom_explicit_) {
            superatom_cluster_size_ = Pair2D::superatom_option_cluster_size(comm, opts.superatom.cluster_size);
        }
        int sa_lo = superatom_cluster_size_, sa_hi = superatom_cluster_size_;
        MPI_Allreduce(MPI_IN_PLACE, &sa_lo, 1, MPI_INT, MPI_MIN, comm);
        MPI_Allreduce(MPI_IN_PLACE, &sa_hi, 1, MPI_INT, MPI_MAX, comm);
        if (sa_lo != sa_hi || sa_lo < 0)
            throw std::invalid_argument("MPI ranks disagree on super-atom cluster size");
        gpu_solver_.reset();
        chi0_dispatch_ = {};
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        superatom_caches_.clear();
#endif
        Base::set_parallel(comm, positions, lattice, period);
        resolved_options_ = opts;
        Pair2D::detail::check_basis(*grid_,ao_,aux_);
        if (gpu_requested_) {
            const Loop3::Dims dims{aux_, ao_, ao_};
            gpu_solver_ = std::make_shared<GPUSolver>(grid_, dims, edge_);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            Pair2D::initialize_device_panels(*grid_);
#endif
        }
    }
    void set_Cs(const Native& input, double threshold, const std::string& suffix = "") {
        if (libri_rpa_) { libri_rpa_->set_Cs(input, threshold, suffix); return; }
        Base::set_Cs(input, threshold, suffix);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        superatom_caches_.erase(suffix);
#endif
    }
    void free_Cs(const std::string& suffix = "") {
        if (libri_rpa_) { libri_rpa_->free_Cs(suffix); return; }
        Base::free_Cs(suffix);
        if (gpu_solver_) gpu_solver_->contractions.release_gpu_workspace();
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        superatom_caches_.erase(suffix);
#endif
    }
    // Collective. A true result supplies each upper atom block exactly once,
    // on its producer rank. A false result leaves chi0s untouched.
    bool try_cal_chi0s_local_upper() {
        if (libri_rpa_) return false;
        gdla::detail::ScopedOptions scope(resolved_options_);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (grid_ && gpu_requested_ && edge_ == 0 && superatom_cluster_size_ >= 2) {
            const auto &c = field("Cs_");
            const auto &pos = field("Gs_pos_");
            const auto &neg = field("Gs_neg_");
            chi0s = native_output(Pair2D::chi0_superatom_upper_device(
                *grid_, ao_, aux_, positions_, c, pos, neg, superatom_cluster_size_, superatom_caches_[""]));
            chi0_dispatch_ = {"superatom-local-upper", grid_->size() == 1 ? "none" : "device"};
            return true;
        }
#endif
        return false;
    }

    void cal_chi0s(const std::array<std::string,3>& suffix={"","",""}) {
        if (libri_rpa_) {
            libri_rpa_->cal_chi0s(suffix);
            chi0s = std::move(libri_rpa_->chi0s);
            chi0_dispatch_ = libri_rpa_->chi0_dispatch();
            return;
        }
        if (!grid_) throw std::logic_error("Call set_parallel before contracting");
        gdla::detail::ScopedOptions scope(resolved_options_);
        const auto c = inputs_.find("Cs_" + suffix[0]);
        const auto positive = inputs_.find("Gs_pos_" + suffix[1]);
        const auto negative = inputs_.find("Gs_neg_" + suffix[2]);
        int present = c != inputs_.end() && positive != inputs_.end() && negative != inputs_.end();
        MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!present)
            throw std::invalid_argument("Missing C or signed G for Loop3 chi0");
        Chi0Dispatch path;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (gpu_requested_ && edge_ == 0 && superatom_cluster_size_ >= 2) {
            chi0s = native_output(Pair2D::chi0_superatom_device(*grid_, ao_, aux_, positions_,
                                                                c->second, positive->second, negative->second,
                                                                superatom_cluster_size_, superatom_caches_[suffix[0]]));
            chi0_dispatch_ = {"superatom-cluster-blocking", grid_->size() == 1 ? "none" : "device"};
            return;
        }
#endif
        if (gpu_solver_ && gpu_solver_->grid == grid_) {
            chi0s = native_output(gpu_solver_->contractions.chi0(
                c->second, positive->second, negative->second, &path));
            chi0_dispatch_ = path;
            return;
        }
        const Loop3::Dims dims{aux_, ao_, ao_};
        Loop3::Contractions solver(*grid_, dims, dims, edge_, gpu_requested_);
        chi0s = native_output(solver.chi0(c->second, positive->second, negative->second, &path));
        chi0_dispatch_ = path;
    }
    // Opt-in multi-tau batched chi0: amortizes C broadcasts and compaction across multiple (G+, G-) pairs.
    std::vector<Native> cal_chi0s_batch(const std::vector<std::array<std::string, 3>>& suffixes) {
        if (!grid_ && !libri_rpa_) throw std::logic_error("Call set_parallel before contracting");
        gdla::detail::ScopedOptions scope(resolved_options_);
        std::vector<Native> results;
        results.reserve(suffixes.size());
        if (suffixes.empty()) return results;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (gpu_requested_ && edge_ == 0 && superatom_cluster_size_ >= 2) {
            std::size_t i = 0;
            while (i < suffixes.size()) {
                const std::string& c_suf = suffixes[i][0];
                std::size_t j = i;
                while (j < suffixes.size() && suffixes[j][0] == c_suf) ++j;
                const auto c = inputs_.find("Cs_" + c_suf);
                int present = (c != inputs_.end()) ? 1 : 0;
                std::vector<const Pair2D::Map*> pos_ptrs, neg_ptrs;
                pos_ptrs.reserve(j - i);
                neg_ptrs.reserve(j - i);
                for (std::size_t k = i; k < j; ++k) {
                    const auto positive = inputs_.find("Gs_pos_" + suffixes[k][1]);
                    const auto negative = inputs_.find("Gs_neg_" + suffixes[k][2]);
                    if (positive == inputs_.end() || negative == inputs_.end()) {
                        present = 0;
                    } else {
                        pos_ptrs.push_back(&positive->second);
                        neg_ptrs.push_back(&negative->second);
                    }
                }
                MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_MIN, grid_->comm());
                if (!present)
                    throw std::invalid_argument("Missing C or signed G for Loop3 chi0 batch");
                auto maps = Pair2D::chi0_superatom_batch_device(
                    *grid_, ao_, aux_, positions_, c->second, pos_ptrs, neg_ptrs,
                    superatom_cluster_size_, superatom_caches_[c_suf]);
                for (auto& m : maps) results.push_back(native_output(std::move(m)));
                i = j;
            }
            if (!results.empty()) chi0s = results.back();
            return results;
        }
#endif
        for (const auto& sfx : suffixes) {
            cal_chi0s(sfx);
            results.push_back(chi0s);
        }
        return results;
    }
};
}

// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once
#include "AtomPair_Inputs.h"
#include "Loop3_2D.h"
#include "SuperAtom_Clusters.h"
#include <gdla/gdla_config.h>
#include <memory>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace gdla::contractions::detail {
// Real Gamma RPA adapter. Select the basis with use_atom_pairs and call
// select_layout before set_parallel.
class RPA_Loop3_2D : public Pair2D::AtomPairInputs {
    using Base=Pair2D::AtomPairInputs;
    int edge_=0;
    bool gpu_requested_ = false;
    Chi0Dispatch chi0_dispatch_;
    int superatom_cluster_size_ = 0;
    bool superatom_explicit_ = false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
    std::map<std::string, Pair2D::SuperAtomCache> superatom_caches_;
    Pair2D::SparseUPlanHandle superatom_sparse_u_;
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
    // Opt-in spatial / sparsity-graph super-atom cluster blocking for GPU chi0.
    // Pass 0 or 1 to disable; values >= 2 group atoms into super-atom clusters.
    void use_superatom_clusters(int target_size = 8) {
        if (grid_) throw std::logic_error("Configure super-atom clusters before set_parallel");
        if (target_size < 0) throw std::invalid_argument("Super-atom cluster size must be non-negative");
        superatom_cluster_size_ = target_size;
        superatom_explicit_ = true;
    }
    int superatom_cluster_size() const { return superatom_cluster_size_; }
    void set_parallel(const MPI_Comm& comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, const Cell& period) {
        const bool gamma = period == Cell{1,1,1} && !ao_.empty();
        const int mode = gpu_requested_ && !gamma ? -1 : edge_;
        Loop3::detail::validate_options(comm, mode, gpu_requested_);
        if (!superatom_explicit_) {
            superatom_cluster_size_ = Pair2D::superatom_env_cluster_size(comm);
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
        superatom_sparse_u_.reset();
#endif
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
    void set_Cs(const Native& input, double threshold, const std::string& suffix = "") {
        Base::set_Cs(input, threshold, suffix);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        superatom_caches_.erase(suffix);
        if (suffix.empty()) superatom_sparse_u_.reset();
        if (grid_ && gpu_requested_ && edge_ == 0 && superatom_cluster_size_ >= 2) {
            superatom_caches_[suffix] = Pair2D::build_superatom_cache(
                *grid_, ao_, aux_, positions_, inputs_.at("Cs_" + suffix), superatom_cluster_size_);
            inputs_.erase("Cs_" + suffix);
#ifdef __GLIBC__
            malloc_trim(0);
#endif
        }
#endif
    }
    bool has_superatom_cache(const std::string& suffix = "") const {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        auto it = superatom_caches_.find(suffix);
        return it != superatom_caches_.end() && bool(it->second);
#else
        (void)suffix;
        return false;
#endif
    }
    Pair2D::SuperAtomCache take_superatom_cache(const std::string& suffix = "") {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        auto it = superatom_caches_.find(suffix);
        if (it == superatom_caches_.end() || !it->second) return {};
        auto out = std::move(it->second);
        superatom_caches_.erase(it);
        inputs_.erase("Cs_" + suffix);
        Pair2D::release_superatom_d2h_scratch(out);
        return out;
#else
        (void)suffix;
        return {};
#endif
    }
    void free_Cs(const std::string& suffix = "") {
        Base::free_Cs(suffix);
        if (gpu_solver_) gpu_solver_->contractions.release_gpu_workspace();
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        superatom_caches_.erase(suffix);
        if (suffix.empty()) superatom_sparse_u_.reset();
#endif
    }
    bool try_build_superatom_sparse_u(const Pair2D::SparseUInput &input, double *out_density = nullptr) {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        superatom_sparse_u_.reset();
        if (!grid_ || !gpu_requested_ || edge_ != 0 || superatom_cluster_size_ < 2) return false;
        auto it = superatom_caches_.find("");
        if (it == superatom_caches_.end() || !it->second) return false;
        superatom_sparse_u_ = Pair2D::build_sparse_u_plan_device(
            *grid_, it->second, input, Pair2D::SparseUMode::Chi0Shrink, out_density);
        return bool(superatom_sparse_u_);
#else
        (void)input; (void)out_density;
        return false;
#endif
    }
    bool has_superatom_sparse_u() const {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        return bool(superatom_sparse_u_);
#else
        return false;
#endif
    }
    void release_superatom_sparse_u() {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        superatom_sparse_u_.reset();
#endif
    }
    // Collective. Computes chi0 on GPU and directly shrinks factor * U * chi0 * U^T into the
    // caller's local BLACS small-basis column-major tile without ever forming host chi0_large.
    bool try_cal_chi0s_shrink_blacs(double factor, double *chi0_small_out, int lld_out) {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (grid_ && gpu_requested_ && edge_ == 0 && superatom_cluster_size_ >= 2 && superatom_sparse_u_) {
            static const Tiles kEmptyTiles;
            auto &cache = superatom_caches_[""];
            const auto cit = inputs_.find("Cs_");
            int present = (cache || cit != inputs_.end()) ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_MIN, grid_->comm());
            if (!present) throw std::invalid_argument("Missing 2D contraction input Cs_");
            const auto &c = (cit != inputs_.end()) ? cit->second : kEmptyTiles;
            const auto &pos = field("Gs_pos_");
            const auto &neg = field("Gs_neg_");
            Pair2D::chi0_superatom_shrink_device(
                *grid_, ao_, aux_, positions_, c, pos, neg, superatom_cluster_size_, cache,
                superatom_sparse_u_, factor, chi0_small_out, lld_out);
            chi0s.clear();
            chi0_dispatch_ = {"superatom-gpu-direct-shrink", grid_->size() == 1 ? "none" : "device"};
            return true;
        }
#else
        (void)factor; (void)chi0_small_out; (void)lld_out;
#endif
        return false;
    }
    // Collective. A true result supplies each upper atom block exactly once,
    // on its producer rank. A false result leaves chi0s untouched.
    bool try_cal_chi0s_local_upper() {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (grid_ && gpu_requested_ && edge_ == 0 && superatom_cluster_size_ >= 2) {
            static const Tiles kEmptyTiles;
            auto &cache = superatom_caches_[""];
            const auto cit = inputs_.find("Cs_");
            int present = (cache || cit != inputs_.end()) ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_MIN, grid_->comm());
            if (!present) throw std::invalid_argument("Missing 2D contraction input Cs_");
            const auto &c = (cit != inputs_.end()) ? cit->second : kEmptyTiles;
            const auto &pos = field("Gs_pos_");
            const auto &neg = field("Gs_neg_");
            chi0s = native_output(Pair2D::chi0_superatom_upper_device(
                *grid_, ao_, aux_, positions_, c, pos, neg, superatom_cluster_size_, cache));
            chi0_dispatch_ = {"superatom-local-upper", grid_->size() == 1 ? "none" : "device"};
            return true;
        }
#endif
        return false;
    }

    void cal_chi0s(const std::array<std::string,3>& suffix={"","",""}) {
        if (!grid_) throw std::logic_error("Call set_parallel before contracting");
        const auto c = inputs_.find("Cs_" + suffix[0]);
        const auto positive = inputs_.find("Gs_pos_" + suffix[1]);
        const auto negative = inputs_.find("Gs_neg_" + suffix[2]);
        const bool sa_active =
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            gpu_requested_ && edge_ == 0 && superatom_cluster_size_ >= 2;
#else
            false;
#endif
        const bool has_c = (c != inputs_.end()) || (sa_active && has_superatom_cache(suffix[0]));
        int present = has_c && positive != inputs_.end() && negative != inputs_.end();
        MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!present)
            throw std::invalid_argument("Missing C or signed G for Loop3 chi0");
        Chi0Dispatch path;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (sa_active) {
            static const Tiles kEmptyTiles;
            const auto &c_ref = (c != inputs_.end()) ? c->second : kEmptyTiles;
            chi0s = native_output(Pair2D::chi0_superatom_device(*grid_, ao_, aux_, positions_,
                                                                c_ref, positive->second, negative->second,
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
        if (!grid_) throw std::logic_error("Call set_parallel before contracting");
        std::vector<Native> results;
        results.reserve(suffixes.size());
        if (suffixes.empty()) return results;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (gpu_requested_ && edge_ == 0 && superatom_cluster_size_ >= 2) {
            static const Tiles kEmptyTiles;
            std::size_t i = 0;
            while (i < suffixes.size()) {
                const std::string& c_suf = suffixes[i][0];
                std::size_t j = i;
                while (j < suffixes.size() && suffixes[j][0] == c_suf) ++j;
                const auto c = inputs_.find("Cs_" + c_suf);
                int present = (c != inputs_.end() || has_superatom_cache(c_suf)) ? 1 : 0;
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
                const auto &c_ref = (c != inputs_.end()) ? c->second : kEmptyTiles;
                auto maps = Pair2D::chi0_superatom_batch_device(
                    *grid_, ao_, aux_, positions_, c_ref, pos_ptrs, neg_ptrs,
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

// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "GW_AtomPair.h"
#include "../periodic_gw.hpp"
#include "GW_Block2D.h"
#include "Loop3_2D.h"
#include "SuperAtom_Clusters.h"
#include <gdla/gdla_config.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string_view>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace gdla::contractions::detail {

// Opt-in real, period-one GW on a scalar-basis block-cyclic process grid.
// Specify the basis before set_parallel. Each rank enters the same setters
// and contractions in the same order, as in GW_AtomPair.
class GW_BlockCyclic : public GW_AtomPair {
public:
    void use_gpu(bool enabled = true) {
        if (grid_ || periodic_) throw std::logic_error("Select the GW backend before set_parallel");
        gpu_requested_ = enabled;
        if (!enabled) resident_requested_=false;
    }
    void prefer_compact_gpu(bool enabled = true) {
        if (grid_ || periodic_) throw std::logic_error("Select the GW layout before set_parallel");
        prefer_compact_ = enabled;
    }
    bool uses_compact_gpu() const { return periodic_ && periodic_->uses_compact_gpu(); }
    void use_device_residency(bool enabled=true) {
        if (grid_ || periodic_) throw std::logic_error("Select GW device residency before set_parallel");
        if (enabled) use_gpu();
        else if (gpu_requested_) throw std::invalid_argument("GPU GW requires device residency");
        resident_requested_=enabled;
    }
    void use_dense_blocks(Basis ao, Basis aux, int block_size = 64) {
        if (periodic_) throw std::logic_error("Select the GW layout before set_parallel");
        GW_AtomPair::use_atom_pairs(std::move(ao), std::move(aux));
        selected_ = true;
        force_periodic_ = false;
        edge_ = block_size;
    }
    void use_dense_panels(int tiles_per_panel = 8, bool overlap = true) {
        if (grid_ || periodic_) throw std::logic_error("Configure CWCG panels before set_parallel");
        tiles_per_panel_ = tiles_per_panel;
        overlap_panels_ = overlap;
    }
    void use_atom_pairs(Basis ao, Basis aux) {
        if (periodic_) throw std::logic_error("Select the GW layout before set_parallel");
        GW_AtomPair::use_atom_pairs(std::move(ao), std::move(aux));
        selected_ = false;
        force_periodic_ = false;
    }
    // Use the image-resolved solver even for a one-cell period when the
    // caller needs an irreducible subset of final outputs.
    void use_periodic_atom_pairs(Basis ao, Basis aux) {
        use_atom_pairs(std::move(ao),std::move(aux));
        force_periodic_ = true;
    }
    // Opt-in spatial / sparsity-graph super-atom cluster blocking for Gamma GPU GW.
    // Pass 0 or 1 to disable; values >= 2 group atoms into super-atom clusters.
    void use_superatom_clusters(int target_size = 8) {
        if (grid_ || periodic_) throw std::logic_error("Configure super-atom clusters before set_parallel");
        if (target_size < 0) throw std::invalid_argument("Super-atom cluster size must be non-negative");
        superatom_cluster_size_ = target_size;
        superatom_explicit_ = true;
    }
    int superatom_cluster_size() const { return superatom_cluster_size_; }
    void set_parallel(const MPI_Comm &comm, const std::map<int, Position> &positions,
                      const std::array<Position, 3> &lattice, const Cell &period) {
        mpi_dense_pair_ = PairMode::Disabled;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        mpi_dense_cache_enabled_ = false;
        mpi_dense_coefficients_.reset();
        mpi_dense_c_name_.clear();
        superatom_caches_.clear();
        superatom_sparse_u_.reset();
#endif
        if (!superatom_explicit_) {
            superatom_cluster_size_ = Pair2D::superatom_env_cluster_size(comm);
        }
        const std::array<int, 7> options{period[0], period[1], period[2], tiles_per_panel_,
                                         overlap_panels_, force_periodic_, superatom_cluster_size_};
        auto root_options = options;
        MPI_Bcast(root_options.data(), int(root_options.size()), MPI_INT, 0, comm);
        const bool custom_panels = tiles_per_panel_ != 1 || overlap_panels_;
        const bool valid_panels = tiles_per_panel_ > 0 &&
            (!custom_panels || (period == Cell{1,1,1} && selected_ && !gpu_requested_));
        periodic_detail::require(comm, root_options == options && valid_panels,
                                 "GW periods and positive panel options must agree. Custom panels require CPU dense Gamma GW");
        if (force_periodic_ || period != Cell{1,1,1}) {
            periodic_detail::require(comm,!selected_,
                                     "Multi-k GW requires the image-resolved atom-pair layout");
            auto next=std::make_unique<PeriodicGW<double>>(ao_,aux_);
            next->use_gpu(gpu_requested_);
            next->prefer_compact_gpu(prefer_compact_);
            next->set_parallel(comm,positions,lattice,period);
            GW_BlockCyclic::Sigmas.clear();
#if DDLA_HAS_GPU
            block_gpu_.reset();
#endif
            inputs_.clear(); grid_.reset(); axes_.reset(); layout_.reset();
            periodic_=std::move(next);
            return;
        }
        periodic_detail::require(comm,!resident_requested_,"GW facade device residency requires a multi-k period");
        periodic_.reset();
        const bool gamma = period == Cell{1,1,1} && !ao_.empty();
        int mode = selected_ ? edge_ : 0;
        if ((selected_ && mode <= 0) || (!gamma && (selected_ || gpu_requested_))) mode = -1;
        Loop3::detail::validate_options(comm, mode, gpu_requested_);
#if !GDLA_HAS_ATOM_PAIR_KERNELS
        if (gpu_requested_)
            throw std::invalid_argument("Gamma GPU GW requires LibGDLA native atom-pair kernels");
#endif
#if DDLA_HAS_GPU
        block_gpu_.reset();
#endif
        layout_.reset();
        axes_.reset();
        GW_AtomPair::set_parallel(comm, positions, lattice, period);
        if (selected_) {
            axes_ = std::make_unique<Block2D::BasisAxes>(*grid_, ao_, aux_);
            layout_ = std::make_unique<BlockCyclic::Layout>(*grid_, edge_);
        }
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (gpu_requested_) {
            if (!selected_) Pair2D::detail::check_basis(*grid_, ao_, aux_);
            block_gpu_ = std::make_unique<BlockGPU>(grid_->comm());
            Pair2D::initialize_device_panels(*grid_);
            if (!selected_ && grid_->size() > 1) {
                int enabled = 0;
                if (grid_->rank() == 0) {
                    const char* opt = std::getenv("GDLA_MPI_DENSE_PAIR");
                    const bool supported = Pair2D::supports_mpi_dense_pair(*grid_, ao_, aux_);
                    // Decide once on the setup rank. An explicit 0 disables both MPI routes.
                    if ((!opt || std::string_view(opt) == "1") && !aux_.empty() &&
                        std::any_of(aux_.begin(), aux_.end(), [&](const auto& e) {
                            return e.second != aux_.begin()->second;
                        }))
                        enabled = static_cast<int>(PairMode::Mixed);
                    else if (supported && !opt)
                        enabled = static_cast<int>(PairMode::Automatic);
                    if (supported && opt && std::string_view(opt) == "1")
                        enabled = static_cast<int>(PairMode::Enabled);
                }
                MPI_Bcast(&enabled, 1, MPI_INT, 0, grid_->comm());
                mpi_dense_pair_ = static_cast<PairMode>(enabled);
                if (mpi_dense_pair_ == PairMode::Automatic || mpi_dense_pair_ == PairMode::Enabled) {
                    int cache = 0;
                    if (grid_->rank() == 0) {
                        const char* value = std::getenv("GDLA_MPI_DENSE_CACHE_C");
                        cache = !value || std::string_view(value) == "1";
                    }
                    MPI_Bcast(&cache, 1, MPI_INT, 0, grid_->comm());
                    mpi_dense_cache_enabled_ = cache != 0;
                }
            }
        }
#endif
    }
    bool uses_reordered_pairs() const { return !periodic_ && GW_AtomPair::uses_reordered_pairs(); }
    bool uses_atom_pairs() const { return bool(periodic_) || GW_AtomPair::uses_atom_pairs(); }
    bool uses_dense_blocks() const { return bool(layout_); }

    void set_x_stars(PeriodicGW<double>::XStars stars) {
        if (!periodic_) throw std::logic_error("GW X stars require the periodic layout");
        periodic_->set_x_stars(std::move(stars));
    }
    std::size_t restored_x_blocks() const { return periodic_ ? periodic_->restored_x_blocks() : 0; }
#if DDLA_HAS_GPU
    periodic_detail::ResidentGWProfile compact_profile() const {
        return periodic_ ? periodic_->compact_profile() : periodic_detail::ResidentGWProfile{};
    }
#endif
    void set_Gs_pair(const Native& plus, const Native& minus, double threshold,
                     const std::array<std::string,2>& names) {
        if (periodic_) return periodic_->set_Gs_pair(plus, minus, threshold, names);
        set_Gs(plus,threshold,names[0]);
        set_Gs(minus,threshold,names[1]);
    }
    static constexpr bool supports_output_sectors=PeriodicGW<double>::supports_output_sectors;
    void set_symmetry(bool active, const periodic_detail::OutputSectors::Map& sectors) {
        if (periodic_) return periodic_->set_symmetry(active, sectors);
        GW_AtomPair::set_symmetry(active, sectors);
    }

    void set_Cs(const Native &in, double threshold, const std::string &suffix = "") {
        if (periodic_) return periodic_->set_Cs(in,threshold,suffix);
        if (!uses_dense_blocks()) {
            GW_AtomPair::set_Cs(in, threshold, suffix);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            if (mpi_dense_c_name_ == suffix) mpi_dense_coefficients_.reset();
            superatom_caches_.erase(suffix);
            if (suffix.empty()) {
                superatom_sparse_u_.reset();
                streamed_split_w_.reset();
            }
            if (block_gpu_ && superatom_cluster_size_ >= 2) {
                superatom_caches_[suffix] = Pair2D::build_superatom_cache(
                    *grid_, ao_, aux_, positions_, inputs_.at("Cs_" + suffix), superatom_cluster_size_);
                inputs_.erase("Cs_" + suffix);
#ifdef __GLIBC__
                malloc_trim(0);
#endif
            }
#endif
            return;
        }
        set_field("Cs_", 'C', suffix, in, threshold);
#if DDLA_HAS_GPU
        if (block_gpu_) block_gpu_->coefficients.erase(suffix);
#endif
    }
    // Collective after set_parallel. Adopts a compatible SuperAtomCache built by RPA_Loop3_2D
    // so GW skips set_Cs and avoids duplicating host Cs or rebuilding c_fwd/c_rev.
    bool adopt_superatom_cache(Pair2D::SuperAtomCache cache, const std::string &suffix = "") {
        if (periodic_) return false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (!grid_ || !block_gpu_ || selected_ || superatom_cluster_size_ < 2) return false;
        if (!Pair2D::superatom_cache_matches(*grid_, ao_, aux_, superatom_cluster_size_, cache))
            return false;
        inputs_.erase("Cs_" + suffix);
        superatom_caches_[suffix] = std::move(cache);
        if (suffix.empty()) superatom_sparse_u_.reset();
        return true;
#else
        (void)cache; (void)suffix;
        return false;
#endif
    }
    bool superatom_c_adjacency(int natom, std::vector<std::uint8_t> &adj,
                               const std::string &suffix = "") const {
        if (periodic_) return false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        auto it = superatom_caches_.find(suffix);
        if (it == superatom_caches_.end() || !it->second) return false;
        return Pair2D::superatom_cache_c_adjacency(it->second, natom, adj);
#else
        (void)natom; (void)adj; (void)suffix;
        return false;
#endif
    }
    // Collective after set_Cs or adopt_superatom_cache. Empty for ordinary layouts.
    // For the default C field, owner(i,j) = axes.at(i)[0] + axes.at(j)[1] in grid_->comm().
    std::map<int, std::array<int, 2>> superatom_w_axes() const {
        std::map<int, std::array<int, 2>> axes;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (block_gpu_ && !selected_ && superatom_cluster_size_ >= 2) {
            auto it = superatom_caches_.find("");
            if (it != superatom_caches_.end() && it->second)
                return Pair2D::superatom_cache_w_axes(*grid_, it->second);
            const auto part = Pair2D::build_superatom_partition(
                *grid_, ao_, aux_, positions_, field("Cs_"), superatom_cluster_size_);
            for (const auto &[atom, cid] : part.atom_to_cluster)
                axes.emplace(atom, std::array<int, 2>{(cid % grid_->nrows()) * grid_->ncols(), cid % grid_->ncols()});
        }
#endif
        return axes;
    }

    // For already assembled Gamma blocks only. The ordinary additive setter
    // still handles replicas and multiple cells. The contraction collectively
    // verifies placement against the live partition before uploading W.
    void set_local_superatom_Ws(const Native &in, double threshold) {
        if (!grid_ || !gpu_requested_ || selected_ || superatom_cluster_size_ < 2)
            throw std::logic_error("Local W requires Gamma GPU superatom GW");
        Tiles tiles;
        bool valid = true;
        for (const auto &[a, row] : in) for (const auto &[key, t] : row) {
            if (t.empty()) continue;
            const int b = key.first;
            if (key.second != Cell{} || !aux_.count(a) || !aux_.count(b) ||
                t.shape.size() != 2 || t.shape[0] != aux_.at(a) || t.shape[1] != aux_.at(b) ||
                !t.data || t.shape.get_shape_all() != t.data->size()) {
                valid = false;
                continue;
            }
            if (t.norm(std::numeric_limits<double>::max()) > threshold)
                tiles.emplace(std::make_pair(a, b), t);
        }
        periodic_detail::require(grid_->comm(), valid, "Invalid local superatom W block");
        inputs_["Ws_"] = std::move(tiles);
        inputs_.erase("Ws_far_");
    }

    // Collective after first superatom CWCG call: query cached FarW rank, near atom-pair mask,
    // and per-atom Q_I (aux[I] x min(aux[I], far_rank), row-major) for direct split-W projection.
    bool superatom_far_w_query(int &far_rank,
                               std::vector<std::pair<int, int>> &near_pairs,
                               std::map<int, std::vector<double>> &atom_Q) const {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (!grid_ || !block_gpu_ || selected_ || superatom_cluster_size_ < 2) return false;
        auto it = superatom_caches_.find("");
        if (it == superatom_caches_.end()) return false;
        return Pair2D::superatom_far_w_query(*grid_, it->second, far_rank, near_pairs, atom_Q);
#else
        (void)far_rank; (void)near_pairs; (void)atom_Q;
        return false;
#endif
    }

    // Direct split-W setter for Gamma GPU superatom GW: near_in holds ONLY near atom pairs
    // (aux[a] x aux[b]), w_far_in holds pre-projected w_far = Q^T W Q (k[a] x k[b]).
    void set_local_superatom_Ws_split(const Native &near_in, const Native &w_far_in,
                                      int far_rank, double threshold) {
        if (!grid_ || !gpu_requested_ || selected_ || superatom_cluster_size_ < 2 || far_rank <= 0)
            throw std::logic_error("Local split W requires Gamma GPU superatom GW with active FarW");
        Tiles near_tiles, far_tiles;
        bool valid = true;
        for (const auto &[a, row] : near_in) for (const auto &[key, t] : row) {
            if (t.empty()) continue;
            const int b = key.first;
            if (key.second != Cell{} || !aux_.count(a) || !aux_.count(b) ||
                t.shape.size() != 2 || t.shape[0] != aux_.at(a) || t.shape[1] != aux_.at(b) ||
                !t.data || t.shape.get_shape_all() != t.data->size()) {
                valid = false;
                continue;
            }
            if (t.norm(std::numeric_limits<double>::max()) > threshold)
                near_tiles.emplace(std::make_pair(a, b), t);
        }
        for (const auto &[a, row] : w_far_in) for (const auto &[key, t] : row) {
            if (t.empty()) continue;
            const int b = key.first;
            const size_t ka = aux_.count(a) ? std::min<size_t>(aux_.at(a), static_cast<size_t>(far_rank)) : 0;
            const size_t kb = aux_.count(b) ? std::min<size_t>(aux_.at(b), static_cast<size_t>(far_rank)) : 0;
            if (key.second != Cell{} || !ka || !kb ||
                t.shape.size() != 2 || t.shape[0] != ka || t.shape[1] != kb ||
                !t.data || t.shape.get_shape_all() != t.data->size()) {
                valid = false;
                continue;
            }
            if (t.norm(std::numeric_limits<double>::max()) > threshold)
                far_tiles.emplace(std::make_pair(a, b), t);
        }
        periodic_detail::require(grid_->comm(), valid, "Invalid local split superatom W block");
        inputs_["Ws_"] = std::move(near_tiles);
        inputs_["Ws_far_"] = std::move(far_tiles);
    }

    // Build GPU-direct block-sparse U plan for full-VRAM Wc unfold (U^T * W_small * U).
    bool try_build_superatom_sparse_u(const Pair2D::SparseUInput &input, double *out_density = nullptr) {
        if (periodic_) return false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        superatom_sparse_u_.reset();
        if (!grid_ || !block_gpu_ || selected_ || superatom_cluster_size_ < 2) return false;
        auto it = superatom_caches_.find("");
        if (it == superatom_caches_.end() || !it->second) return false;
        superatom_sparse_u_ = Pair2D::build_sparse_u_plan_device(
            *grid_, it->second, input, Pair2D::SparseUMode::WcUnfold, out_density);
        return bool(superatom_sparse_u_);
#else
        (void)input; (void)out_density;
        return false;
#endif
    }
    bool has_superatom_sparse_u() const {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        return !periodic_ && bool(superatom_sparse_u_);
#else
        return false;
#endif
    }
    void release_superatom_sparse_u() {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        superatom_sparse_u_.reset();
#endif
    }
    // Set only w_far = Q^T W Q for GPU-direct unfold of NearWStore from W_small.
    void set_local_superatom_Ws_far_only(const Native &w_far_in, int far_rank, double threshold) {
        if (!grid_ || !gpu_requested_ || selected_ || superatom_cluster_size_ < 2 || far_rank <= 0)
            throw std::logic_error("Local far W requires Gamma GPU superatom GW with active FarW");
        Tiles far_tiles;
        bool valid = true;
        for (const auto &[a, row] : w_far_in) for (const auto &[key, t] : row) {
            if (t.empty()) continue;
            const int b = key.first;
            const size_t ka = aux_.count(a) ? std::min<size_t>(aux_.at(a), static_cast<size_t>(far_rank)) : 0;
            const size_t kb = aux_.count(b) ? std::min<size_t>(aux_.at(b), static_cast<size_t>(far_rank)) : 0;
            if (key.second != Cell{} || !ka || !kb ||
                t.shape.size() != 2 || t.shape[0] != ka || t.shape[1] != kb ||
                !t.data || t.shape.get_shape_all() != t.data->size()) {
                valid = false;
                continue;
            }
            if (t.norm(std::numeric_limits<double>::max()) > threshold)
                far_tiles.emplace(std::make_pair(a, b), t);
        }
        periodic_detail::require(grid_->comm(), valid, "Invalid local far superatom W block");
        inputs_.erase("Ws_");
        inputs_["Ws_far_"] = std::move(far_tiles);
    }
    // Collective. Unfolds W_small directly into GPU NearWStore (or W_dev on tau=0) via RCCL/NCCL
    // and contracts both G signs without ever materializing host W_large.
    bool try_cal_Sigmas_pair_from_small_w(const double *w_small_ptr, int lld_s,
                                          bool w_small_on_device, bool symmetric_w,
                                          const std::array<std::string, 2> &g_names,
                                          std::array<Native, 2> &result,
                                          const std::function<void()> &on_w_small_consumed = {}) {
        if (periodic_) return false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (!grid_ || !block_gpu_ || selected_ || superatom_cluster_size_ < 2 || !superatom_sparse_u_)
            return false;
        static const Tiles kEmptyTiles;
        const auto cit = inputs_.find("Cs_");
        auto &sa_cache = superatom_caches_[""];
        int c_present = (cit != inputs_.end() || bool(sa_cache)) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &c_present, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!c_present) throw std::invalid_argument("Missing 2D contraction input Cs_");
        const auto &c = (cit != inputs_.end()) ? cit->second : kEmptyTiles;
        const auto &g0 = field("Gs_" + g_names[0]);
        const auto &g1 = field("Gs_" + g_names[1]);
        const auto fit = inputs_.find("Ws_far_");
        const Tiles *w_far_ptr = (fit != inputs_.end()) ? &fit->second : nullptr;
        std::array<Tiles, 2> tiles;
        Pair2D::contract_superatom_pair_from_small_w_device(
            *grid_, ao_, aux_, positions_, c, superatom_sparse_u_,
            w_small_ptr, lld_s, w_small_on_device, symmetric_w, w_far_ptr,
            g0, g1, tiles, superatom_cluster_size_, sa_cache, on_w_small_consumed);
        for (auto &sign : tiles) Block2D::detail::drop_zero_sigma_blocks(sign);
        result = {gw_output(std::move(tiles[0])), gw_output(std::move(tiles[1]))};
        return true;
#else
        (void)w_small_ptr; (void)lld_s; (void)w_small_on_device; (void)symmetric_w;
        (void)g_names; (void)result; (void)on_w_small_consumed;
        return false;
#endif
    }

    // Streamed W-stage near/far split helpers (Gamma GPU superatom + SparseU).
    bool query_streamed_split_w_stats(Pair2D::StreamedSplitWStats &stats) const {
        if (periodic_) return false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (!grid_ || !block_gpu_ || selected_ || superatom_cluster_size_ < 2) return false;
        auto it = superatom_caches_.find("");
        if (it == superatom_caches_.end() || !it->second) return false;
        return Pair2D::query_streamed_split_w_stats(*grid_, it->second, stats);
#else
        (void)stats;
        return false;
#endif
    }
    bool begin_streamed_split_w(int n_freqs) {
        if (periodic_) return false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        streamed_split_w_.reset();
        if (!grid_ || !block_gpu_ || selected_ || superatom_cluster_size_ < 2 || !superatom_sparse_u_)
            return false;
        auto it = superatom_caches_.find("");
        if (it == superatom_caches_.end() || !it->second) return false;
        streamed_split_w_ = Pair2D::create_streamed_split_w(*grid_, it->second, n_freqs);
        return bool(streamed_split_w_);
#else
        (void)n_freqs;
        return false;
#endif
    }
    void push_streamed_split_w_freq(int ifreq, const double *w_small_ptr, int lld_s,
                                    bool w_small_on_device, bool symmetric_w) {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (periodic_ || !grid_ || !streamed_split_w_ || !superatom_sparse_u_)
            throw std::logic_error("push_streamed_split_w_freq requires active streamed split-W session");
        auto &sa_cache = superatom_caches_.at("");
        Pair2D::streamed_split_w_push_freq_device(
            *grid_, ao_, aux_, positions_, sa_cache, superatom_sparse_u_,
            streamed_split_w_, ifreq, w_small_ptr, lld_s, w_small_on_device, symmetric_w);
#else
        (void)ifreq; (void)w_small_ptr; (void)lld_s; (void)w_small_on_device; (void)symmetric_w;
        throw std::logic_error("push_streamed_split_w_freq requires GPU LibGDLA");
#endif
    }
    void finish_streamed_split_w_f2t(int n_tau, int n_freqs, const double *weights_rm) {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (!streamed_split_w_) return;
        Pair2D::streamed_split_w_release_device(streamed_split_w_);
        superatom_sparse_u_.reset();
        Pair2D::streamed_split_w_transform_f2t(streamed_split_w_, n_tau, n_freqs, weights_rm);
#else
        (void)n_tau; (void)n_freqs; (void)weights_rm;
#endif
    }
    Pair2D::StreamedSplitWHandle take_streamed_split_w() {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        return std::move(streamed_split_w_);
#else
        return {};
#endif
    }
    bool adopt_streamed_split_w(Pair2D::StreamedSplitWHandle handle) {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (periodic_ || !handle) return false;
        streamed_split_w_ = std::move(handle);
        return true;
#else
        (void)handle;
        return false;
#endif
    }
    bool has_streamed_split_w() const {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        return !periodic_ && bool(streamed_split_w_);
#else
        return false;
#endif
    }
    bool try_cal_Sigmas_pair_from_streamed_split_w(int itau, bool consume_slot,
                                                   const std::array<std::string, 2> &g_names,
                                                   std::array<Native, 2> &result) {
        if (periodic_) return false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (!grid_ || !block_gpu_ || selected_ || superatom_cluster_size_ < 2 || !streamed_split_w_)
            return false;
        static const Tiles kEmptyTiles;
        const auto cit = inputs_.find("Cs_");
        auto &sa_cache = superatom_caches_[""];
        int c_present = (cit != inputs_.end() || bool(sa_cache)) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &c_present, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!c_present) throw std::invalid_argument("Missing 2D contraction input Cs_");
        const auto &c = (cit != inputs_.end()) ? cit->second : kEmptyTiles;
        const auto &g0 = field("Gs_" + g_names[0]);
        const auto &g1 = field("Gs_" + g_names[1]);
        std::array<Tiles, 2> tiles;
        Pair2D::contract_superatom_pair_from_streamed_split_w_device(
            *grid_, ao_, aux_, positions_, c, streamed_split_w_, itau, consume_slot,
            g0, g1, tiles, superatom_cluster_size_, sa_cache);
        for (auto &sign : tiles) Block2D::detail::drop_zero_sigma_blocks(sign);
        result = {gw_output(std::move(tiles[0])), gw_output(std::move(tiles[1]))};
        return true;
#else
        (void)itau; (void)consume_slot; (void)g_names; (void)result;
        return false;
#endif
    }

    void set_Ws(const Native &in, double threshold, const std::string &suffix = "") {
        if (periodic_) return periodic_->set_Ws(in,threshold,suffix);
        inputs_.erase("Ws_far_" + suffix);
        if (!uses_dense_blocks()) return GW_AtomPair::set_Ws(in, threshold, suffix);
        set_field("Ws_", 'W', suffix, in, threshold);
    }
    void set_Gs(const Native &in, double threshold, const std::string &suffix = "") {
        if (periodic_) return periodic_->set_Gs(in,threshold,suffix);
        if (!uses_dense_blocks()) return GW_AtomPair::set_Gs(in, threshold, suffix);
        set_field("Gs_", 'G', suffix, in, threshold);
    }
    void free_Cs(const std::string &suffix = "") {
        if (periodic_) return periodic_->free_Cs(suffix);
        if (!uses_dense_blocks()) {
            GW_AtomPair::free_Cs(suffix);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            if (mpi_dense_c_name_ == suffix) mpi_dense_coefficients_.reset();
            superatom_caches_.erase(suffix);
            if (suffix.empty()) {
                superatom_sparse_u_.reset();
                streamed_split_w_.reset();
            }
#endif
            return;
        }
        inputs_.erase("Cs_" + suffix);
#if DDLA_HAS_GPU
        if (block_gpu_) block_gpu_->coefficients.erase(suffix);
#endif
    }
    void free_Ws(const std::string &suffix = "") {
        if (periodic_) return periodic_->free_Ws(suffix);
        inputs_.erase("Ws_far_" + suffix);
        if (!uses_dense_blocks()) return GW_AtomPair::free_Ws(suffix);
        inputs_.erase("Ws_" + suffix);
    }
    void free_Gs(const std::string &suffix = "") {
        if (periodic_) return periodic_->free_Gs(suffix);
        if (!uses_dense_blocks()) return GW_AtomPair::free_Gs(suffix);
        inputs_.erase("Gs_" + suffix);
    }
    // All ranks agree at setup. The data-dependent check follows the G setters.
    bool can_try_Sigmas_pair() const {
        if (periodic_) return periodic_->can_try_Sigmas_pair();
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        return (block_gpu_ && !selected_ && superatom_cluster_size_ >= 2) ||
               mpi_dense_pair_ != PairMode::Disabled ||
               (block_gpu_ && uses_dense_blocks() && grid_->size() == 1);
#else
        return false;
#endif
    }

    // Evaluate two G fields against the same C and W. A declined pair leaves
    // both outputs untouched so callers can use the ordinary signed contractions.
    bool try_cal_Sigmas_pair(const std::string& c_name, const std::string& w_name,
                             const std::array<std::string,2>& g_names, std::array<Native,2>& result) {
        if (periodic_) return periodic_->try_cal_Sigmas_pair(c_name,w_name,g_names,result);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (!can_try_Sigmas_pair()) return false;
        const bool sa_active = block_gpu_ && !selected_ && superatom_cluster_size_ >= 2;
        static const Tiles kEmptyTiles;
        const auto cit = inputs_.find("Cs_" + c_name);
        auto &sa_cache = superatom_caches_[c_name];
        int c_present = (cit != inputs_.end() || (sa_active && bool(sa_cache))) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &c_present, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!c_present) throw std::invalid_argument("Missing 2D contraction input Cs_" + c_name);
        const auto& c = (cit != inputs_.end()) ? cit->second : kEmptyTiles;
        const auto& w = field("Ws_" + w_name);
        const auto& g0 = field("Gs_" + g_names[0]);
        const auto& g1 = field("Gs_" + g_names[1]);
        if (mpi_dense_cache_enabled_ && mpi_dense_c_name_ != c_name) {
            mpi_dense_coefficients_.reset();
            mpi_dense_c_name_ = c_name;
        }
        std::array<Tiles,2> tiles;
        bool ran;
        if (sa_active) {
            auto fit = inputs_.find("Ws_far_" + w_name);
            if (fit != inputs_.end()) {
                Pair2D::contract_superatom_pair_split_device(*grid_, ao_, aux_, positions_, c, w, fit->second, g0, g1,
                                                             tiles, superatom_cluster_size_, sa_cache);
            } else {
                Pair2D::contract_superatom_pair_device(*grid_, ao_, aux_, positions_, c, w, g0, g1, tiles,
                                                       superatom_cluster_size_, sa_cache);
            }
            ran = true;
        } else if (mpi_dense_pair_ == PairMode::Automatic) {
            auto *cache = mpi_dense_cache_enabled_ ? &mpi_dense_coefficients_ : nullptr;
            ran = Pair2D::try_contract_mpi_dense_auto_pair_device(*grid_, ao_, aux_, c, w, g0, g1, tiles, cache);
            if (!ran) mpi_dense_coefficients_.reset();
        } else if (mpi_dense_cache_enabled_) {
            ran = Pair2D::try_contract_mpi_dense_cached_pair_device(*grid_, ao_, aux_, c, w, g0, g1, tiles,
                                                                    mpi_dense_coefficients_);
        } else if (mpi_dense_pair_ == PairMode::Enabled) {
            ran = Pair2D::try_contract_mpi_dense_pair_device(*grid_, ao_, aux_, c, w, g0, g1, tiles);
        } else if (mpi_dense_pair_ == PairMode::Mixed) {
            // Keep native atom-pair ownership, including explicitly zero tiles.
            if (!Pair2D::try_contract_mixed_pair_device(*grid_, ao_, aux_, c, w, g0, g1, tiles)) return false;
            result = {gw_output(std::move(tiles[0])), gw_output(std::move(tiles[1]))};
            return true;
        } else {
            ran = Pair2D::try_contract_dense_fixed_pair_device(*grid_, ao_, aux_, c, w, g0, g1, tiles,
                                                                block_gpu_->context.queue(),
                                                                &block_gpu_->coefficients[c_name]);
        }
        if (!ran) return false;
        for (auto& sign : tiles) Block2D::detail::drop_zero_sigma_blocks(sign);
        result = {gw_output(std::move(tiles[0])), gw_output(std::move(tiles[1]))};
        return true;
#else
        (void)c_name; (void)w_name; (void)g_names; (void)result;
        return false;
#endif
    }
    void cal_Sigmas(const std::array<std::string,3> &suffix = {"","",""}) {
        if (periodic_) {
            periodic_->cal_Sigmas(suffix);
            Sigmas=std::move(periodic_->Sigmas);
            return;
        }
        if (!layout_ && !gpu_requested_) return GW_AtomPair::cal_Sigmas(suffix);
        const auto c = inputs_.find("Cs_" + suffix[0]);
        const auto w = inputs_.find("Ws_" + suffix[1]);
        const auto g = inputs_.find("Gs_" + suffix[2]);
        const bool sa_active =
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            block_gpu_ && !uses_dense_blocks() && superatom_cluster_size_ >= 2;
#else
            false;
#endif
        const bool has_c = (c != inputs_.end()) ||
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            (sa_active && superatom_caches_.count(suffix[0]) && bool(superatom_caches_.at(suffix[0])));
#else
            false;
#endif
        int available = has_c && w != inputs_.end() && g != inputs_.end();
        MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!available) throw std::invalid_argument("Missing C, W or G for 2D GW");
        Tiles out;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (block_gpu_) {
            const bool dense = uses_dense_blocks();
            if (sa_active) {
                static const Tiles kEmptyTiles;
                const auto &c_ref = (c != inputs_.end()) ? c->second : kEmptyTiles;
                Pair2D::contract_superatom_device(*grid_, ao_, aux_, positions_, c_ref, w->second, g->second,
                                                  out, superatom_cluster_size_, superatom_caches_[suffix[0]]);
            } else {
                const bool ran_fixed = dense && grid_->size() == 1 &&
                    Pair2D::try_contract_dense_fixed_device(*grid_, ao_, aux_, c->second, w->second, g->second,
                        out, block_gpu_->context.queue(), &block_gpu_->coefficients[suffix[0]]);
                if (!ran_fixed)
                    Pair2D::contract_device(*grid_, ao_, aux_, c->second, w->second, g->second, out);
            }
            if (dense) Block2D::detail::drop_zero_sigma_blocks(out);
        } else
#endif
        {
            Block2D::contract_owned(*grid_, ao_, aux_, *axes_, *layout_, c->second, w->second, g->second, out,
                                    tiles_per_panel_, overlap_panels_);
        }
        Sigmas = gw_output(std::move(out));
    }

private:
    std::unique_ptr<PeriodicGW<double>> periodic_;
    bool selected_ = false, force_periodic_ = false;
    bool gpu_requested_ = false, resident_requested_ = false, prefer_compact_ = false;
    enum class PairMode : unsigned char { Disabled, Enabled, Automatic, Mixed };
    PairMode mpi_dense_pair_ = PairMode::Disabled;
    int edge_ = 64;
    int tiles_per_panel_ = 1;
    bool overlap_panels_ = false;
    int superatom_cluster_size_ = 0;
    bool superatom_explicit_ = false;
    std::unique_ptr<Block2D::BasisAxes> axes_;
    std::unique_ptr<BlockCyclic::Layout> layout_;
#if DDLA_HAS_GPU
    struct BlockGPU {
        explicit BlockGPU(MPI_Comm comm) : context(comm) {}
        GPU_Backend::Context context;
        // Entries belong to the current grid and are destroyed before its queue.
        std::map<std::string,Pair2D::DenseFixedCache> coefficients;
    };
    std::unique_ptr<BlockGPU> block_gpu_;
#if GDLA_HAS_ATOM_PAIR_KERNELS
    bool mpi_dense_cache_enabled_ = false;
    std::string mpi_dense_c_name_;
    Pair2D::MpiDenseCache mpi_dense_coefficients_;
    std::map<std::string, Pair2D::SuperAtomCache> superatom_caches_;
    Pair2D::SparseUPlanHandle superatom_sparse_u_;
    Pair2D::StreamedSplitWHandle streamed_split_w_;
#endif
#endif

    void set_field(const std::string &prefix, char role, const std::string &suffix,
                   const Native &input, double threshold) {
        auto tiles = screened_tiles(prefix, input, threshold, role == 'C' ? 3 : 2);
        for (auto it = tiles.begin(); it != tiles.end();) {
            auto& t = it->second;
            // The dense representation previously dropped all-zero blocks on
            // conversion to pairs, even for a negative screening threshold.
            if (threshold < 0 && std::all_of(t.ptr(), t.ptr() + t.shape.get_shape_all(),
                                             [](double value) { return value == 0.0; })) {
                it = tiles.erase(it);
            } else {
                // Preserve the original setter's snapshot if the owner is also
                // the input sender (Tensor copies can share their storage).
                if (t.data.use_count() != 1) t = t.copy();
                ++it;
            }
        }
        inputs_.insert_or_assign(prefix + suffix, std::move(tiles));
    }
};
} // namespace gdla::contractions::detail

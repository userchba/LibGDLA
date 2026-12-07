// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "GW_AtomPair.h"
#include "../periodic_gw.hpp"
#include "GW_Block2D.h"
#include "Loop3_2D.h"
#include <array>
#include <cstdlib>
#include <memory>
#include <string_view>
#if DDLA_HAS_GPU
#include <optional>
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
    void use_device_residency(bool enabled=true) {
        if (grid_ || periodic_) throw std::logic_error("Select GW device residency before set_parallel");
        if (enabled) use_gpu();
        resident_requested_=enabled;
        resident_explicit_=true;
    }
    void use_dense_blocks(Basis ao, Basis aux, int block_size = 64) {
        if (periodic_) throw std::logic_error("Select the GW layout before set_parallel");
        GW_AtomPair::use_atom_pairs(std::move(ao), std::move(aux));
        selected_ = true;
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
    }
    void set_parallel(const MPI_Comm &comm, const std::map<int, Position> &positions,
                      const std::array<Position, 3> &lattice, const Cell &period) {
        mpi_dense_pair_ = false;
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        mpi_dense_cache_enabled_ = false;
        mpi_dense_coefficients_.reset();
        mpi_dense_c_name_.clear();
#endif
        const std::array<int, 5> options{period[0], period[1], period[2], tiles_per_panel_, overlap_panels_};
        auto root_options = options;
        MPI_Bcast(root_options.data(), int(root_options.size()), MPI_INT, 0, comm);
        const bool custom_panels = tiles_per_panel_ != 1 || overlap_panels_;
        const bool valid_panels = tiles_per_panel_ > 0 &&
            (!custom_panels || (period == Cell{1,1,1} && selected_ && !gpu_requested_));
        periodic_detail::require(comm, root_options == options && valid_panels,
                                 "GW periods and positive panel options must agree. Custom panels require CPU dense Gamma GW");
        if (period != Cell{1,1,1}) {
            periodic_detail::require(comm,!selected_,
                                     "Multi-k GW requires the image-resolved atom-pair layout");
            auto next=std::make_unique<PeriodicGW<double>>(ao_,aux_);
            next->use_gpu(gpu_requested_);
            if (resident_explicit_) next->use_device_residency(resident_requested_);
            next->set_parallel(comm,positions,lattice,period);
            GW_BlockCyclic::Sigmas.clear();
            inputs_.clear(); grid_.reset(); axes_.reset(); layout_.reset(); gpu_pair_products_.reset();
#if DDLA_HAS_GPU
            block_gpu_.reset();
#endif
            periodic_=std::move(next);
            return;
        }
        periodic_detail::require(comm,!resident_requested_,"GW facade device residency requires a multi-k period");
        periodic_.reset();
        const bool gamma = period == Cell{1,1,1} && !ao_.empty();
        int mode = selected_ ? edge_ : 0;
        if ((selected_ && mode <= 0) || (!gamma && (selected_ || gpu_requested_))) mode = -1;
        Loop3::detail::validate_options(comm, mode, gpu_requested_);
#if DDLA_HAS_GPU
        block_gpu_.reset();
#endif
        gpu_pair_products_.reset();
        layout_.reset();
        axes_.reset();
        GW_AtomPair::set_parallel(comm, positions, lattice, period);
        if (selected_) {
            axes_ = std::make_unique<Block2D::BasisAxes>(*grid_, ao_, aux_);
            layout_ = std::make_unique<BlockCyclic::Layout>(*grid_, edge_);
#if DDLA_HAS_GPU
            if (gpu_requested_)
                block_gpu_ = std::make_unique<BlockGPU>(grid_->comm());
#endif
        } else if (gpu_requested_) {
            Pair2D::detail::check_basis(*grid_, ao_, aux_);
            auto products = std::make_unique<Loop3::detail::Products>(*grid_);
            products->enable_gpu();
            gpu_pair_products_ = std::move(products);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            if (grid_->size() > 1) {
                int enabled = 0;
                if (grid_->rank() == 0) {
                    const char* opt = std::getenv("GDLA_MPI_DENSE_PAIR");
                    enabled = opt && std::string_view(opt) == "1" && grid_->atoms().size() <= 256
                           && std::all_of(ao_.begin(), ao_.end(), [](const auto& e) { return e.second == 13; })
                           && std::all_of(aux_.begin(), aux_.end(), [](const auto& e) { return e.second == 61; });
                }
                MPI_Bcast(&enabled, 1, MPI_INT, 0, grid_->comm());
                mpi_dense_pair_ = enabled != 0;
                if (mpi_dense_pair_) {
                    int cache = 0;
                    if (grid_->rank() == 0) {
                        const char* value = std::getenv("GDLA_MPI_DENSE_CACHE_C");
                        cache = !value || std::string_view(value) == "1";
                    }
                    MPI_Bcast(&cache, 1, MPI_INT, 0, grid_->comm());
                    mpi_dense_cache_enabled_ = cache != 0;
                }
            }
#endif
        }
    }
    bool uses_reordered_pairs() const { return !periodic_ && GW_AtomPair::uses_reordered_pairs(); }
    bool uses_atom_pairs() const { return bool(periodic_) || GW_AtomPair::uses_atom_pairs(); }
    bool uses_dense_blocks() const { return bool(layout_); }

    void set_Cs(const Native &in, double threshold, const std::string &suffix = "") {
        if (periodic_) return periodic_->set_Cs(in,threshold,suffix);
        if (!uses_dense_blocks()) {
            GW_AtomPair::set_Cs(in, threshold, suffix);
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
            if (mpi_dense_c_name_ == suffix) mpi_dense_coefficients_.reset();
#endif
            return;
        }
        set_field("Cs_", 'C', suffix, in, threshold);
#if DDLA_HAS_GPU
        if (block_gpu_) block_gpu_->coefficients.erase(suffix);
#endif
    }
    void set_Ws(const Native &in, double threshold, const std::string &suffix = "") {
        if (periodic_) return periodic_->set_Ws(in,threshold,suffix);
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
#endif
            if (gpu_pair_products_) gpu_pair_products_->release_atom_pair_workspace();
            return;
        }
        inputs_.erase("Cs_" + suffix);
#if DDLA_HAS_GPU
        if (block_gpu_) {
            block_gpu_->coefficients.erase(suffix);
            block_gpu_->workspace.reset();
            block_gpu_->batches.reset();
        }
#endif
    }
    void free_Ws(const std::string &suffix = "") {
        if (periodic_) return periodic_->free_Ws(suffix);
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
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        return mpi_dense_pair_ || (block_gpu_ && grid_->size() == 1);
#else
        return false;
#endif
    }

    // Evaluate two G fields against the same C and W. A declined pair leaves
    // both outputs untouched so callers can use the ordinary signed contractions.
    bool try_cal_Sigmas_pair(const std::string& c_name, const std::string& w_name,
                             const std::array<std::string,2>& g_names, std::array<Native,2>& result) {
#if DDLA_HAS_GPU && GDLA_HAS_ATOM_PAIR_KERNELS
        if (!can_try_Sigmas_pair()) return false;
        const auto& c = field("Cs_" + c_name);
        const auto& w = field("Ws_" + w_name);
        const auto& g0 = field("Gs_" + g_names[0]);
        const auto& g1 = field("Gs_" + g_names[1]);
        std::array<Tiles,2> tiles;
        bool ran;
        if (mpi_dense_cache_enabled_) {
            if (mpi_dense_c_name_ != c_name) {
                mpi_dense_coefficients_.reset();
                mpi_dense_c_name_ = c_name;
            }
            ran = Pair2D::try_contract_mpi_dense_cached_pair_device(*grid_, ao_, aux_, c, w, g0, g1, tiles,
                                                                    mpi_dense_coefficients_);
        } else if (mpi_dense_pair_) {
            ran = Pair2D::try_contract_mpi_dense_pair_device(*grid_, ao_, aux_, c, w, g0, g1, tiles);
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
        if (!layout_ && !gpu_pair_products_) return GW_AtomPair::cal_Sigmas(suffix);
        const auto c = inputs_.find("Cs_" + suffix[0]);
        const auto w = inputs_.find("Ws_" + suffix[1]);
        const auto g = inputs_.find("Gs_" + suffix[2]);
        int available = c != inputs_.end() && w != inputs_.end() && g != inputs_.end();
        MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!available) throw std::invalid_argument("Missing C, W or G for 2D GW");
        Tiles out;
        if (gpu_pair_products_) {
#if GDLA_HAS_ATOM_PAIR_KERNELS
            Pair2D::contract_device(*grid_, ao_, aux_, c->second, w->second, g->second, out);
#else
            contract_atom_pairs_gpu(c->second, w->second, g->second, out);
#endif
        }
#if DDLA_HAS_GPU
        else if (block_gpu_) {
            auto& workspace = block_gpu_->workspace;
            if (!workspace) workspace.emplace(block_gpu_->context.queue());
            if (!block_gpu_->batches) block_gpu_->batches.emplace(block_gpu_->context.queue());
            Pair2D::DenseFixedCache* coefficients = nullptr;
#if GDLA_HAS_ATOM_PAIR_KERNELS
            if (grid_->size() == 1)
                coefficients = &block_gpu_->coefficients[suffix[0]];
#endif
            Block2D::detail::contract_owned_gpu(*grid_, ao_, aux_, *axes_, *layout_,
                                               c->second, w->second, g->second, out, *workspace, *block_gpu_->batches, coefficients);
        }
#endif
        else {
            Block2D::contract_owned(*grid_, ao_, aux_, *axes_, *layout_, c->second, w->second, g->second, out,
                                    tiles_per_panel_, overlap_panels_);
        }
        Sigmas = gw_output(std::move(out));
    }

private:
    std::unique_ptr<PeriodicGW<double>> periodic_;
    bool selected_ = false;
    bool gpu_requested_ = false, resident_requested_ = false, resident_explicit_ = false;
    bool mpi_dense_pair_ = false;
    int edge_ = 64;
    int tiles_per_panel_ = 1;
    bool overlap_panels_ = false;
    std::unique_ptr<Block2D::BasisAxes> axes_;
    std::unique_ptr<BlockCyclic::Layout> layout_;
    std::unique_ptr<Loop3::detail::Products> gpu_pair_products_;
#if DDLA_HAS_GPU
    struct BlockGPU {
        explicit BlockGPU(MPI_Comm comm) : context(comm) {}
        GPU_Backend::Context context;
        std::optional<BlockCyclic::detail::GPUSummaWorkspace> workspace;
        std::optional<Loop3::detail::GPUAtomPairBatches> batches;
        // Entries belong to the current grid and are destroyed before its queue.
        std::map<std::string,Pair2D::DenseFixedCache> coefficients;
    };
    std::unique_ptr<BlockGPU> block_gpu_;
#if GDLA_HAS_ATOM_PAIR_KERNELS
    bool mpi_dense_cache_enabled_ = false;
    std::string mpi_dense_c_name_;
    Pair2D::MpiDenseCache mpi_dense_coefficients_;
#endif
#endif

    void contract_atom_pairs_gpu(const Tiles& c, const Tiles& w, const Tiles& g, Tiles& out) {
        const auto& grid = *grid_;
        Pair2D::detail::check_field(grid, c, ao_, aux_, 'C');
        Pair2D::detail::check_field(grid, w, ao_, aux_, 'W');
        Pair2D::detail::check_field(grid, g, ao_, aux_, 'G');

        const auto compound = Loop3::detail::compound(aux_, ao_);
        const auto weights = Pair2D::local_weights(grid, w);
        auto& products = *gpu_pair_products_;
        auto add = [&out](Tiles contribution) {
            for (auto& item : contribution) {
                auto entry = out.try_emplace(item.first, std::move(item.second));
                if (!entry.second) *entry.first->second.data += *item.second.data;
            }
        };
        {
            // Reuse X for the direct term and the weighted intermediate H.
            auto x = products(c, false, g, false, compound, ao_, ao_);
            auto direct = Pair2D::detail::slots(grid);
            auto h = Pair2D::weight_x(grid, ao_, aux_, c, w, g, weights, std::move(x), direct);
            out = Pair2D::detail::release(grid, direct);
            add(products(h, false, c, false, ao_, compound, ao_));
        }

        const Loop3::Dims dims{aux_, ao_, ao_};
        auto t = [&] {
            auto y = products(g, false, c, true, ao_, ao_, compound);
            return Loop3::detail::close_right(grid, dims, dims, y, w, false);
        }();
        add(products(c, true, t, false, ao_, compound, ao_));
    }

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

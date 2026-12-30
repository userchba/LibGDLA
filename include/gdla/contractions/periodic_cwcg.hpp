// Periodic four-term contraction C W C G. The two coefficient roles share
// C, and all four choices of the contracted AO indices share G. For exchange
// W is the Coulomb matrix V and G is the density D. No physical prefactor.
#pragma once
#include "periodic_loop3.hpp"
#include "detail/periodic_calibration.hpp"
#include <charconv>

namespace gdla::contractions {

template<class T = double>
class PeriodicCWCG {
    using Link = periodic_detail::Link;
    using Pattern = periodic_detail::Pattern;
    using RoleNames = typename PeriodicLoop3<T>::RoleNames;
    using Operation = typename PeriodicLoop3<T>::Operation;
public:
    using Basis = periodic_detail::Basis;
    using Cell = periodic_detail::Cell;
    using Position = std::array<double, 3>;
    using Native = periodic_detail::Native<T>;
    static constexpr bool supports_output_sectors = true;
    using XStars = periodic_detail::ChiXStars;
    using CostWeights = periodic_detail::GwCostWeights;
    using PlacementCost = periodic_detail::GwCost;

    // The panel limit counts terms per rank and batch on CPU and GPU.
    // All ranks must use the same setup, field names, thresholds and call order.
    PeriodicCWCG(Basis ao, Basis aux) : engine_(std::move(ao), std::move(aux)) {}
    PeriodicCWCG(Basis ao, Basis aux, std::size_t panel_terms)
        : engine_(std::move(ao), std::move(aux), panel_terms) {}

    void use_gpu(bool enabled = true) { engine_.use_gpu(enabled); }
    bool using_gpu() const noexcept { return engine_.using_gpu(); }

    void prefer_compact_gpu(bool enabled = true) {
        if (engine_.comm_handle() != MPI_COMM_NULL)
            throw std::logic_error("Select the periodic layout before set_parallel");
        prefer_compact_ = enabled;
    }
    bool uses_compact_gpu() const { return compact_; }
#if DDLA_HAS_GPU
    periodic_detail::ResidentGWProfile compact_profile() const {
        return engine_.compact_gw_ ? engine_.compact_gw_->profile() : periodic_detail::ResidentGWProfile{};
    }
#endif
    bool can_try_pair() const { return paired_; }

    // Collective setup option. Check the folded inputs before releasing
    // their host storage. Only paired GPU calls on complete rows can
    // restore adjoint mirrors. Other calls retain direct evaluation.
    void check_spinor_pairs() {
        if (engine_.comm_handle()!=MPI_COMM_NULL)
            throw std::logic_error("Select spinor checks before set_parallel");
        engine_.check_spinor_=true;
    }

    // Kept as an alias for callers that explicitly selected device residency.
    void use_device_residency(bool enabled = true) { engine_.use_device_residency(enabled); }

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>&, Cell period) {
        setup(comm, positions, period, /*allow_pair=*/true);
    }

protected:
    static int read_budget(const char* name, int mib) {
        const char* value = std::getenv(name);
        if (!value) return mib;
        const auto end = value + std::char_traits<char>::length(value);
        const auto parsed = std::from_chars(value, end, mib);
        if (parsed.ec != std::errc{} || parsed.ptr != end || mib < 0)
            throw std::invalid_argument(std::string(name) + " must be a nonnegative integer");
        return mib;
    }

    template<class Select>
    void set_cpu_halos(std::size_t words, Select select) {
        engine_.set_cpu_halos(words, select);
    }

    // Single-density users need neither the signed-pair probes nor the
    // two-field communication cost model.
    void setup(MPI_Comm comm, const std::map<int, Position>& positions, Cell period, bool allow_pair) {
        using namespace periodic_detail;
        Verdict verdict(comm);
        // Scale with the team to keep the node total independent of the rank
        // layout. Teams may differ between ranks, but the budget must agree.
        int cache_mib = 512;
#ifdef _OPENMP
        cache_mib *= omp_get_max_threads();
#endif
        MPI_Allreduce(MPI_IN_PLACE, &cache_mib, 1, MPI_INT, MPI_MIN, comm);
        const bool cpu_exx = !allow_pair && !engine_.using_gpu();
        bool transpose = false;
        bool hermitian = false;
        bool local = cpu_exx;
        bool direct = false;
        verdict.run([&] {
            if (!engine_.using_gpu()) {
                const char* trans = allow_pair ? std::getenv("LIBGDLA_PERIODIC_GW_CPU_TRANSPOSE") : nullptr;
                if (trans) {
                    const std::string_view option(trans);
                    if (option != "0" && option != "1")
                        throw std::invalid_argument("LIBGDLA_PERIODIC_GW_CPU_TRANSPOSE must be 0 or 1");
                    transpose = option == "1";
                }
                const char* herm = std::getenv("LIBGDLA_PERIODIC_CPU_HERMITIAN");
                if (herm) {
                    const std::string_view option(herm);
                    if (option != "0" && option != "1")
                        throw std::invalid_argument("LIBGDLA_PERIODIC_CPU_HERMITIAN must be 0 or 1");
                    hermitian = option == "1";
                }
                // Compare with output-owned CPU panels using the same geometry cache.
                const char* owner = cpu_exx ? std::getenv("LIBGDLA_PERIODIC_EXX_CPU_LOCAL") : nullptr;
                if (owner) {
                    const std::string_view option(owner);
                    if (option != "0" && option != "1" && option != "rank")
                        throw std::invalid_argument("LIBGDLA_PERIODIC_EXX_CPU_LOCAL must be 0, 1 or rank");
                    local = option != "0";
                    direct = option == "rank"; // Force direct routing for comparisons.
                }
                cache_mib = read_budget("LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB", cache_mib);
            }
        });
        verdict.agree();
        const char* mode = engine_.using_gpu() ? std::getenv("LIBGDLA_PERIODIC_GW_COMPACT") : nullptr;
        const bool compact = mode ? std::string_view(mode) == "1"
                                  : engine_.using_gpu() && prefer_compact_ && GDLA_HAS_CHI0_KERNELS;
        require(comm, !mode || compact || std::string_view(mode) == "0",
                "LIBGDLA_PERIODIC_GW_COMPACT must be 0 or 1");
        require(comm, !compact || GDLA_HAS_CHI0_KERNELS, "Compact CWCG requires device kernels");
        const bool can_pair = allow_pair && (!engine_.using_gpu() || compact);
        const char* pair = can_pair ? std::getenv("LIBGDLA_PERIODIC_GW_PAIR") : nullptr;
        const bool paired = can_pair && (!pair || std::string_view(pair) == "1");
        require(comm, !pair || paired || std::string_view(pair) == "0",
                "LIBGDLA_PERIODIC_GW_PAIR must be 0 or 1");
        // An explicit width of 32 and automatic CPU panels initially have
        // the same limit but can choose different MPI exchanges.
        const bool automatic = !engine_.using_gpu() && engine_.default_panel_;
        std::array<int, 2> flags{int(compact) + 2 * int(paired) + 4 * int(engine_.check_spinor_) +
                                 8 * int(transpose) + 16 * int(automatic) + 32 * int(hermitian) +
                                 64 * int(cpu_exx) + 128 * int(local) + 256 * int(direct), cache_mib};
        auto root = flags;
        MPI_Bcast(root.data(), int(root.size()), MPI_INT, 0, comm);
        require(comm, flags == root, "Inconsistent periodic CWCG setup across ranks");
        engine_.setup(comm, positions, period, compact, paired);
        engine_.cache_gw_host_ = !engine_.using_gpu();
        engine_.cpu_exx_ = cpu_exx;
        engine_.cpu_local_ = local && automatic && cache_mib && engine_.ranks_ > 1;
        if (engine_.cpu_local_ && !direct && engine_.ranks_ > 2) {
            auto nodes = shared_node_leaders(comm, engine_.rank_, engine_.ranks_);
            bool multiple = false, shared = false;
            for (int r = 0; r < engine_.ranks_; ++r) {
                multiple |= nodes[r] != nodes[0];
                shared |= nodes[r] != r;
            }
            if (multiple && shared) engine_.cpu_nodes_ = std::move(nodes);
        }
        engine_.cpu_transpose_ = transpose && paired && std::is_same_v<T, double>;
        engine_.cpu_hermitian_ = hermitian;
        engine_.gw_cache_words_ = std::size_t(cache_mib) * ((1u << 20) / sizeof(T));
        compact_ = compact;
        paired_ = paired;
    }

public:
    // Collective after set_parallel. Use measured seconds per FLOP and
    // per transferred, owned and imported byte on the selected backend.
    void set_cost_model(CostWeights weights) {
        const auto comm = engine_.comm_handle();
        if (comm == MPI_COMM_NULL) throw std::logic_error("Set up periodic parallelism before CWCG costs");
        const std::array<double,4> spec{weights.flop, weights.transfer_byte,
                                        weights.local_byte, weights.remote_byte};
        auto root = spec;
        MPI_Bcast(root.data(), int(root.size()), MPI_DOUBLE, 0, comm);
        periodic_detail::require(comm, root == spec &&
            std::all_of(spec.begin(), spec.end(), [](double v) { return std::isfinite(v) && v >= 0; }) &&
            std::any_of(spec.begin(), spec.end(), [](double v) { return v > 0; }),
            "Invalid or inconsistent CWCG cost weights");
        engine_.gw_weights_ = weights;
        invalidate_plan();
    }
    // Collective. One probe per explicit request, outside the contraction.
    // The resulting weights persist across time points until setup changes.
    CostWeights calibrate_cost_model() {
        const auto comm=engine_.comm_handle();
        if (comm==MPI_COMM_NULL) throw std::logic_error("Set up periodic parallelism before calibration");
        const auto weights=periodic_detail::calibrate_gw<T>(comm
#if DDLA_HAS_GPU
            ,engine_.device_.get(),engine_.transport_.get()
#endif
        );
        set_cost_model(weights);
        return weights;
    }
    const periodic_detail::PeriodicPlanStats& last_plan() const { return engine_.plan_stats_; }
    // Cost of the last planned four-term contraction, excluding derivative subsets.
    const std::optional<PlacementCost>& placement_cost() const { return engine_.gw_cost_; }

    void set_symmetry(bool active, const periodic_detail::OutputSectors::Map& sectors) {
        engine_.sectors_.set(engine_.comm_handle(), engine_.period_, ao_basis(), active, sectors);
        engine_.gw_stars_ = {};
        invalidate_plan();
    }

    // Collective. Supply the same (auxiliary, partner, local) axes as chi0.
    // C and every contracted G (or density) must respect these rotations.
    void set_x_stars(XStars stars) {
        if (!engine_.sectors_.active()) throw std::logic_error("Enable output sectors before X stars");
        stars.validate(comm_handle(), period(), ao_basis(), aux_basis(),
                       std::is_same_v<T, std::complex<double>>);
        engine_.gw_stars_ = std::move(stars);
    }
    // Number of CPU transpose partners restored per sign on the last call.
    std::size_t restored_sigma_blocks() const { return engine_.restored_sigma_; }
    std::size_t restored_x_blocks() const { return engine_.restored_x_; }

    void set_Cs(const Native& v, double t, const std::string& s = "") { engine_.set_AB(v, t, s); }
    void set_Ws(const Native& v, double t, const std::string& s = "") { engine_.set_tensor(Link::a0b0, v, t, s); }
    void set_Ws(const Matrix<T>& m, double t = 0.0, const std::string& s = "", Cell cell = {0, 0, 0}) {
        engine_.set_tensor(Link::a0b0, m, t, s, cell);
    }
    // Keep each G block of the previous set_Gs with the same name even when it is now below
    // the threshold. The G directory then only grows, so repeated calls on a slowly changing
    // density (an SCF loop) reuse the execution plan. Off by default.
    void retain_screened_Gs(bool enabled = true) { engine_.retain_screened(enabled); }
    void set_Gs(const Native& v, double t, const std::string& s = "") {
        engine_.set_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, v, t, s);
    }
    void set_Gs(const Matrix<T>& m, double t = 0.0, const std::string& s = "", Cell cell = {0, 0, 0}) {
        engine_.set_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, m, t, s, cell);
    }
    // The joint setter permits screened, zero-filled blocks in either
    // output. Existing individual setters retain their strict semantics.
    void set_Gs_pair(const Native& plus, const Native& minus, double threshold,
                     const std::array<std::string,2>& names) {
        if (paired_ && compact_) return engine_.set_signed_g(plus,minus,threshold,names);
        set_Gs(plus,threshold,names[0]);
        set_Gs(minus,threshold,names[1]);
    }
    void free_Cs(const std::string& s = "") { engine_.free_AB(s); }
    void free_Ws(const std::string& s = "") { engine_.free_tensor(Link::a0b0, s); }
    void free_Gs(const std::string& s = "") {
        engine_.free_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, s);
    }

    std::size_t local_input_bytes() const { return engine_.local_input_bytes(); }

    // Replace the owner-local matrix with the sum of all four attachments.
    // Suffixes select C, W and G. Only the requested output sectors are built.
    void apply(Native& out, const std::array<std::string, 3>& suffix = {"", "", ""}) {
        engine_.execute(attachments.data(), attachments.size(), roles_for(suffix), 1.0,
                        Operation::CWCG, true, &out);
    }

    void apply_device(const std::array<std::string, 3>& suffix = {"", "", ""}) {
        if (!engine_.using_gpu() || comm_handle() == MPI_COMM_NULL)
            throw std::logic_error("Device output requires periodic Loop3 device residency");
        engine_.execute(attachments.data(), attachments.size(), roles_for(suffix), 1.0,
                        Operation::CWCG, false, nullptr);
    }

    void export_result(const Native& result, Matrix<T>& out, Cell cell = {0, 0, 0}) const {
        engine_.export_result(result, out, cell);
    }

    void export_result(Matrix<T>& out, Cell cell = {0, 0, 0}) const {
        engine_.export_result(out, cell);
    }

    template<class Visit>
    void for_each_device_result(Visit&& visit) const {
        engine_.for_each_device_result(std::forward<Visit>(visit));
    }

    // Publish the download only once every rank has succeeded.
    Native download_result() const {
        if (comm_handle() == MPI_COMM_NULL)
            throw std::logic_error("Periodic CWCG needs set_parallel before downloading");
        periodic_detail::Verdict verdict(comm_handle());
        Native next;
        verdict.run([&] { next = engine_.download_result(); });
        verdict.agree();
        return next;
    }

    // A declined pair does not change either output. The screened G
    // directories have to agree so the two signs can share every route.
    bool try_apply_pair(const std::string& c, const std::string& w,
                        const std::array<std::string, 2>& names, std::array<Native, 2>& out) {
        if (!paired_) return false;
        auto roles = roles_for(c, w, names[0]);
        const auto* first = engine_.find_input(Link::a1b1, roles);
        auto other = roles;
        other[PeriodicLoop3<T>::link_index(Link::a1b1)] = names[1];
        const auto* second = engine_.find_input(Link::a1b1, other);
        int ok = first && second && !first->store.owner.empty() && first->store.owner == second->store.owner;
        MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, engine_.comm_handle());
        if (!ok) return false;
        std::array<Native, 2> staged;
        engine_.execute(attachments.data(), attachments.size(), roles, 1.0, Operation::CWCG, true,
                        &staged[0], second, &staged[1]);
        out.swap(staged);
        return true;
    }

protected:
    MPI_Comm comm_handle() const noexcept { return engine_.comm_handle(); }
    const Basis& ao_basis() const { return engine_.left_[1]; }
    const Basis& aux_basis() const { return engine_.left_[0]; }
    bool local_exchange() const { return engine_.cpu_local_; }
    int rank() const { return engine_.rank_; }
    int ranks() const { return engine_.ranks_; }
    Cell period() const { return engine_.period_; }

    // An unweighted trace requires every output block. Bypass selection
    // without changing the sectors or rotations of the next response.
    void apply_full(Native& out) {
        if (!engine_.sectors_.active()) return apply(out);
        engine_.cal_loop3_replace(attachments.data(), attachments.size(), out);
    }

    // A derivative can replace just one C and use a signed subset of terms.
    void add(Native& out, std::initializer_list<Pattern> terms, double factor,
             std::string_view a, std::string_view b, std::string_view w, std::string_view g = {},
             periodic_detail::CpuForceTrace<T>* trace = nullptr) {
        auto names = roles_for(a, w, g);
        names[PeriodicLoop3<T>::link_index(Link::b)] = b;
        const auto op = a.empty() && b.empty() && w.empty() ? Operation::Accumulate : Operation::Derivative;
        engine_.execute(terms.begin(), terms.size(), names, factor, op, true, &out, nullptr, nullptr, trace);
    }

    // Both C roles share one arena. Drop only the remote copies of the
    // named C and W, keeping the source fields for subsequent spins.
    void release_CW_halos(const std::string& tag) {
        engine_.release_halo(Link::a, tag);
        engine_.release_halo(Link::a0b0, tag);
    }

private:
    PeriodicLoop3<T> engine_;

    void invalidate_plan() {
        engine_.plan_stats_ = {};
        engine_.gw_cost_.reset();
        engine_.gw_host_plan_.reset();
#if DDLA_HAS_GPU
        engine_.clear_gpu_plan();
        if (engine_.compact_gw_) engine_.compact_gw_->invalidate_plan();
#endif
    }
    static constexpr std::array<Pattern, 4> attachments = periodic_detail::gw_attachments();

    static RoleNames roles_for(const std::array<std::string, 3>& suffix) noexcept {
        return roles_for(suffix[0], suffix[1], suffix[2]);
    }

    static RoleNames roles_for(std::string_view c, std::string_view w, std::string_view g) noexcept {
        RoleNames names{};
        names[PeriodicLoop3<T>::link_index(Link::a)] = c;
        names[PeriodicLoop3<T>::link_index(Link::b)] = c;
        names[PeriodicLoop3<T>::link_index(Link::a0b0)] = w;
        names[PeriodicLoop3<T>::link_index(Link::a1b1)] = g;
        names[PeriodicLoop3<T>::link_index(Link::a1b2)] = g;
        names[PeriodicLoop3<T>::link_index(Link::a2b1)] = g;
        names[PeriodicLoop3<T>::link_index(Link::a2b2)] = g;
        return names;
    }

    bool prefer_compact_ = false, compact_ = false, paired_ = false;
};

} // namespace gdla::contractions

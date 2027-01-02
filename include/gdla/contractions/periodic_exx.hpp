// Raw periodic exchange. Physical exchange signs, spin factors and volume
// normalization belong to the application, as for raw_exchange().
#pragma once
#include "periodic_cwcg.hpp"
#include "detail/libri_backend.hpp"
#include <memory>
#include <optional>

namespace gdla::contractions {

template<class T = double>
class PeriodicEXX : private PeriodicCWCG<T> {
    using Core = PeriodicCWCG<T>;
    using Core::add;
    using Core::ao_basis;
    using Core::aux_basis;
    using P = periodic_detail::Pattern;
    using Store = periodic_detail::Store<T>;
    using Trace = periodic_detail::CpuForceTrace<T>;
    using Verdict = periodic_detail::Verdict;
    using Tile = RI::Tensor<T>;
    using Key = periodic_detail::Key;
    static constexpr P p11 = P::a0b0_a1b1, p12 = P::a0b0_a1b2;
    static constexpr P p21 = P::a0b0_a2b1, p22 = P::a0b0_a2b2;
public:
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

    static constexpr bool has_libri_backend = libri_detail::available;

    using Gradient = std::array<Native, 3>;
    using Strain = std::array<Gradient, 3>;

    PeriodicEXX() : Core({}, {}) {}
    explicit PeriodicEXX(Basis ao, Basis aux) : Core(std::move(ao), std::move(aux)) {}

    void set_options(const gdla::Options& opts) {
        if (Core::comm_handle() != MPI_COMM_NULL || libri_active_) {
            throw std::logic_error("Configure EXX options before set_parallel");
        }
        Core::set_options(opts);
        explicit_options_ = opts;
    }

    gdla::Options options() const {
        if (explicit_options_) return *explicit_options_;
        return (Core::comm_handle() != MPI_COMM_NULL || libri_active_) ? resolved_options_ : gdla::default_options();
    }

    void use_gpu(bool enabled = true) {
        if (libri_active_) throw std::logic_error("Select the EXX backend before set_parallel");
        Core::use_gpu(enabled);
    }

    void use_device_residency(bool enabled = true) {
        if (libri_active_) throw std::logic_error("Select EXX device residency before set_parallel");
        Core::use_device_residency(enabled);
    }

    void prefer_compact_gpu(bool enabled = true) {
        if (libri_active_) throw std::logic_error("Select the periodic layout before set_parallel");
        Core::prefer_compact_gpu(enabled);
    }

    bool uses_compact_gpu() const { return !libri_active_ && Core::uses_compact_gpu(); }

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

    // Restriction and X rotations apply only to apply(). Energy, forces and
    // stress are full traces and receive no symmetry multiplicities here.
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
        if (libri_active_) throw std::logic_error("EXX X stars are not supported by the LibRI backend");
        Core::set_x_stars(std::move(stars));
    }

    // Reuse remote CPU inputs across calls. An explicit per-rank MiB limit
    // overrides Options::periodic_exx.cpu_cache_mib (default 4096, zero disables).
    // Force and stress derivatives cover all 3 or 9 components respectively.
    struct CpuCache {
        bool C = true, V = true;
        bool dC = false, dV = false;
        bool dCR = false, dVR = false;
        std::optional<int> mib;
    };

#if DDLA_HAS_GPU
    using Core::compact_profile;
#endif
    CpuCache cpu_cache() const { return cache_; }

    // Collective after set_parallel. Keeping the same limit preserves the
    // intersection of old and new fields, even for already installed inputs.
    // A limit change drops all remote copies. Owned tensors are unaffected.
    void set_cpu_cache(const CpuCache& config) {
        if (!libri_active_ && Core::comm_handle() != MPI_COMM_NULL && !Core::using_gpu()) {
            const auto handle = comm();
            Verdict verdict(handle);
            int mib = 0;
            verdict.run([&] {
                mib = config.mib ? *config.mib : resolved_options_.periodic_exx.cpu_cache_mib;
            });
            verdict.agree();
            const std::array<int, 7> spec{mib, config.C, config.V, config.dC, config.dV, config.dCR, config.dVR};
            auto root = spec;
            MPI_Bcast(root.data(), int(root.size()), MPI_INT, 0, handle);
            periodic_detail::require(handle, mib >= 0 && spec == root, "Invalid or inconsistent CPU EXX cache policy");
            const auto words = std::size_t(mib) * ((1u << 20) / sizeof(T));
            Core::set_cpu_halos(words, [&](auto retain) {
                auto select = [&](const std::string& tag, bool c, bool v) {
                    if (c) retain(periodic_detail::Link::a, tag);
                    if (v) retain(periodic_detail::Link::a0b0, tag);
                };
                select("", config.C, config.V);
                for (int i = 0; i < 3; ++i) {
                    select(component(i), config.dC, config.dV);
                    for (int j = 0; j < 3; ++j) select(component(i, j), config.dCR, config.dVR);
                }
            });
        }
        cache_ = config;
    }

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, Cell period) {
        const gdla::Options opts = explicit_options_ ? *explicit_options_ : gdla::default_options();
        const bool use_libri_backend = libri_detail::resolve_use_libri(comm, libri_requested_, opts);
        if (use_libri_backend) {
#if GDLA_HAS_LIBRI_BACKEND
            auto next = std::make_unique<libri_detail::ExxBackend<T>>();
            next->set_parallel(comm, positions, lattice, period, ao_basis(), Core::using_gpu());
            libri_ = std::move(next);
            libri_active_ = true;
            resolved_options_ = opts;
            raw_ = {};
            effective_.clear();
            Hs.clear();
            energy = T{};
            force = {};
            stress = Tile{};
            dHs = {};
            dHRs = {};
            valid_ = pending_ = have_density_ = false;
            return;
#endif
        }
#if GDLA_HAS_LIBRI_BACKEND
        libri_.reset();
#endif
        libri_active_ = false;
        resolved_options_ = opts;
        Core::setup(comm, positions, period, /*allow_pair=*/false);
        raw_ = {};
        effective_.clear();
        Hs.clear();
        energy = T{};
        force = {};
        stress = Tile{};
        dHs = {};
        dHRs = {};
        valid_ = pending_ = have_density_ = false;
        set_cpu_cache(cache_);
    }

    void set_Cs(const Native& c, double threshold = 0) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_Cs(c, threshold); return; }
#endif
        Core::set_Cs(c, threshold);
        invalidate();
    }
    void set_Vs(const Native& v, double threshold = 0) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_Vs(v, threshold); return; }
#endif
        Core::set_Ws(v, threshold);
        invalidate();
    }

    // Matrix-only exchange K[D], e.g. for an LR trial density. The temporary
    // G field shares C and V with SCF, but leaves D, Hs and any pending delta
    // intact. There is no outer density redistribution or energy reduction.
    Native apply(const Native& density, double threshold = 0) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            check_libri_threshold(threshold);
            return libri_->apply(density, threshold);
        }
#endif
        check_threshold(threshold);
        const std::string tag = "response";
        Core::set_Gs(density, threshold, tag);
        Native out;
        try {
            Core::apply(out, {"", "", tag});
        } catch (...) {
            Core::free_Gs(tag);
            throw;
        }
        Core::free_Gs(tag);
        return out;
    }

    void set_Ds(const Native& d, double threshold = 0) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            check_libri_threshold(threshold);
            libri_->set_Ds(d, threshold);
            return;
        }
#endif
        check_threshold(threshold);
        auto raw = collect(d, -1);
        auto screened = local_map(raw, threshold);
        Core::set_Gs(screened, 0);
        raw_ = std::move(raw);
        effective_ = std::move(screened);
        have_density_ = true;
        invalidate();
    }

    // The argument is the new *total* density. The difference is measured
    // against the accumulated screened density, including removed keys.
    void set_Ds_delta(const Native& d, double threshold = 0) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            check_libri_threshold(threshold);
            libri_->set_Ds_delta(d, threshold);
            return;
        }
#endif
        if (!valid_ || pending_) throw std::logic_error("Compute Hs with the current C, V and D before a delta");
        check_threshold(threshold);
        auto raw = collect(d, -1);
        auto difference = combine(local_map(raw, -1), effective_, -1);
        auto step = local_map(collect(difference, threshold), -1);
        auto total = local_map(collect(combine(effective_, step, 1), 0), -1);
        Core::set_Gs(step, 0, "delta");
        Core::set_Gs(total, 0);
        raw_ = std::move(raw);
        effective_ = std::move(total);
        pending_ = true;
    }

    void set_dCs(const Gradient& x, double threshold = 0) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_dCs(x, threshold); return; }
#endif
        derivatives(x, threshold, true);
    }
    void set_dVs(const Gradient& x, double threshold = 0) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_dVs(x, threshold); return; }
#endif
        derivatives(x, threshold, false);
    }
    void set_dCRs(const Strain& x, double threshold = 0) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_dCRs(x, threshold); return; }
#endif
        derivatives(x, threshold, true);
    }
    void set_dVRs(const Strain& x, double threshold = 0) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_dVRs(x, threshold); return; }
#endif
        derivatives(x, threshold, false);
    }

    // Only a density increment needs to pin and accumulate into the old H.
    // The energy always uses the unscreened total density as the outer leg.
    void cal_Hs() {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->cal_Hs(Hs, energy);
            return;
        }
#endif
        check_density();
        Native next;
        if (pending_) {
            Verdict v(comm());
            v.run([&] { next = Hs; });
            v.agree();
            add(next, {p11, p12, p21, p22}, 1, "", "", "", "delta");
        } else {
            Core::apply_full(next);
        }
        const auto e = inner(next, raw_);
        Hs.swap(next);
        energy = e;
        valid_ = true;
        if (pending_) Core::free_Gs("delta");
        pending_ = false;
    }

    // Keep dH only on request. Each endpoint uses its own output atom.
    void cal_force(bool save = false) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->cal_force(save, force, dHs);
            return;
        }
#endif
        check_density();
        compute_force(raw_, save);
    }

    // Only this call uses outer. Keep the Loop3 links and raw D intact.
    void cal_force(const Native& outer, bool save = false) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->cal_force(outer, save, force, dHs);
            return;
        }
#endif
        check_density();
        compute_force(collect(outer, -1), save);
    }

private:
    void compute_force(const Store& outer, bool save) {
        decltype(force) result;
        decltype(dHs) saved;
        // Save requests can differ by rank. Every rank must follow the
        // same exchange protocol even if only one retains its local dH.
        int materialize = save;
        if (Core::local_exchange())
            MPI_Allreduce(MPI_IN_PLACE, &materialize, 1, MPI_INT, MPI_LOR, comm());
        const bool direct = Core::local_exchange() && !materialize;
        for (int i = 0; i < 3; ++i) {
            const auto tag = component(i);
            Native h;
            Trace left{outer, 0, {}};
            Trace right{outer, 1, {}};
            auto* a = direct ? &left : nullptr;
            auto* b = direct ? &right : nullptr;
            add(h, {p11, p12}, -1, tag, "", "", "", a);
            add(h, {p21, p22},  1, tag, "", "", "", a);
            add(h, {p22, p21},  1, "", "", tag, "", a);
            inner(h, outer, &result[i], 0, a);
            if (save) saved[i][0].swap(h);
            h.clear();
            add(h, {p22, p12}, -1, "", "", tag, "", b);
            add(h, {p11, p21}, -1, "", tag, "", "", b);
            add(h, {p12, p22},  1, "", tag, "", "", b);
            inner(h, outer, &result[i], 1, b);
            // The CPU policy controls retention separately for each field.
            if (Core::using_gpu()) Core::release_CW_halos(tag);
            if (save) saved[i][1].swap(h);
        }
        force.swap(result);
        dHs.swap(saved);
    }

public:
    void cal_stress(bool save = false, bool symmetric = false) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->cal_stress(save, stress, dHRs);
            return;
        }
#endif
        check_density();
        Tile result;
        Verdict v(comm());
        v.run([&] { result = Tile({3, 3}); });
        v.agree();
        Strain saved;
        const bool upper_only = symmetric && !save;
        for (int i = 0; i < 3; ++i) for (int j = upper_only ? i : 0; j < 3; ++j) {
            const auto tag = component(i, j);
            Native h;
            add(h, {p11, p21}, 1, tag, "", "");
            add(h, {p11, p21}, 1, "", "", tag);
            add(h, {p11, p21}, 1, "", tag, "");
            result(i, j) = inner(h, raw_);
            if (upper_only && j != i) result(j, i) = result(i, j);
            if (Core::using_gpu()) Core::release_CW_halos(tag);
            if (save) saved[i][j].swap(h);
        }
        stress = std::move(result);
        dHRs.swap(saved);
    }

    Native Hs;
    T energy{};
    std::array<std::map<int, T>, 3> force;
    Tile stress;
    std::array<std::array<Native, 2>, 3> dHs;
    Strain dHRs;

private:
    std::optional<gdla::Options> explicit_options_;
    gdla::Options resolved_options_{};
    std::optional<bool> libri_requested_;
    bool libri_active_ = false;
#if GDLA_HAS_LIBRI_BACKEND
    std::unique_ptr<libri_detail::ExxBackend<T>> libri_;
    void check_libri_threshold(double threshold) const {
        const MPI_Comm handle = libri_->comm_handle();
        if (handle == MPI_COMM_NULL) throw std::logic_error("PeriodicEXX requires set_parallel");
        double ref = threshold;
        MPI_Bcast(&ref, 1, MPI_DOUBLE, 0, handle);
        periodic_detail::require(handle, threshold >= 0 && threshold == ref, "Invalid or inconsistent exchange screening");
    }
#endif
    CpuCache cache_;
    Store raw_;
    Native effective_;
    bool valid_ = false, pending_ = false, have_density_ = false;

    MPI_Comm comm() const {
        const auto handle = Core::comm_handle();
        if (handle == MPI_COMM_NULL) throw std::logic_error("PeriodicEXX requires set_parallel");
        return handle;
    }
    void check_density() const {
        if (!have_density_) throw std::logic_error("PeriodicEXX requires set_Ds");
    }
    void invalidate() {
        if (pending_) Core::free_Gs("delta");
        valid_ = pending_ = false;
    }
    Store collect(const Native& d, double threshold) const {
        return periodic_detail::distribute(comm(), Core::rank(), Core::ranks(), Core::period(),
                                           ao_basis(), aux_basis(), periodic_detail::G, d, threshold);
    }
    void check_threshold(double threshold) const {
        double ref = threshold;
        MPI_Bcast(&ref, 1, MPI_DOUBLE, 0, comm());
        periodic_detail::require(comm(), threshold >= 0 && threshold == ref, "Invalid or inconsistent exchange screening");
    }
    Native local_map(const Store& s, double threshold) const {
        Native result;
        Verdict v(comm());
        v.run([&] {
            for (const auto& [k, t] : s.local)
                if (threshold < 0 || t.norm(std::numeric_limits<double>::max()) > threshold)
                    result[k[0]].emplace(std::make_pair(k[1], periodic_detail::cell(k)), t);
        });
        v.agree();
        return result;
    }
    // RI tensors share storage on copy. Form a fresh tile for every update.
    Native combine(const Native& a, const Native& b, int sign) const {
        Native result;
        Verdict v(comm());
        v.run([&] {
            result = a;
            for (const auto& [i, row] : b) for (const auto& [jr, t] : row) {
                auto& old = result[i][jr];
                Tile next(t.shape);
                if (!old.empty()) next += old;
                if (sign > 0) next += t;
                else next -= t;
                old = std::move(next);
            }
        });
        v.agree();
        return result;
    }
    static std::string component(int i, int j = -1) {
        return std::to_string(j < 0 ? i : 3 + i * 3 + j);
    }
    template<class Derivatives>
    void derivatives(const Derivatives& x, double threshold, bool coeff) {
        auto put = [&](const Native& a, const std::string& name) {
            if (coeff) Core::set_Cs(a, threshold, name);
            else Core::set_Ws(a, threshold, name);
        };
        for (int i = 0; i < 3; ++i) {
            if constexpr (std::is_same_v<Derivatives, Gradient>) put(x[i], component(i));
            else for (int j = 0; j < 3; ++j) put(x[i][j], component(i, j));
        }
    }

    T inner(const Native& h, const Store& outer, std::map<int, T>* atoms = nullptr, int end = 0,
            const Trace* trace = nullptr) const {
        using namespace periodic_detail;
        Store aligned;
        if (!trace || trace->materialized) {
            aligned = distribute_shaped(comm(), Core::rank(), Core::ranks(), Core::period(), [&](const Key& k) {
                return shape(G, k, ao_basis(), aux_basis());
            }, h, -1, &outer.owner);
        }
        Verdict v(comm());
        std::vector<T> sums;
        v.run([&] {
            sums.resize(atoms ? ao_basis().size() : 1);
            std::map<int, std::size_t> offsets;
            if (atoms) for (const auto& a : ao_basis()) offsets.emplace(a.first, offsets.size());
            if (trace)
                for (const auto& [a, value] : trace->partial) sums[offsets.at(a)] += value;
            for (const auto& [k, t] : aligned.local)
                sums[atoms ? offsets.at(k[end]) : 0] += trace_block(outer.local.at(k), t);
        });
        v.agree();
        MPI_Allreduce(MPI_IN_PLACE, sums.data(), int(sums.size()), datatype<T>(), MPI_SUM, comm());
        if (atoms) {
            v.run([&] {
                std::size_t i = 0;
                for (const auto& [a, n] : ao_basis()) (*atoms)[a] += sums[i++];
            });
            v.agree();
        }
        return sums[0];
    }
};

} // namespace gdla::contractions

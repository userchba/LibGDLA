// Image-resolved, single-owner periodic CWCG, real or complex BLAS.
// Unified on top of the 5-topology PeriodicLoop3 engine.
#pragma once
#include "periodic_loop3.hpp"

namespace gdla::contractions {

template<class T = double>
class PeriodicGW {
    using Link = periodic_detail::Link;
    using Pattern = periodic_detail::Pattern;
    using RoleNames = typename PeriodicLoop3<T>::RoleNames;
public:
    using Basis = periodic_detail::Basis;
    using Cell = periodic_detail::Cell;
    using Position = std::array<double, 3>;
    using Native = periodic_detail::Native<T>;
    Native Sigmas;

    // The panel limit counts terms per rank and batch on CPU and GPU.
    // All ranks must use the same setup, field names, thresholds and call order.
    PeriodicGW(Basis ao, Basis aux) : ao_(std::move(ao)), aux_(std::move(aux)), engine_(ao_, aux_) {}
    PeriodicGW(Basis ao, Basis aux, std::size_t panel_terms)
        : ao_(std::move(ao)), aux_(std::move(aux)), engine_(ao_, aux_, panel_terms) {}

    void use_gpu(bool enabled = true) { engine_.use_gpu(enabled); }

    // Kept as an alias for callers that explicitly selected device residency.
    void use_device_residency(bool enabled = true) { engine_.use_device_residency(enabled); }

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, Cell period) {
        using namespace periodic_detail;
        Verdict verdict(comm);
        std::vector<int> spec;
        verdict.run([&] {
            for (const auto& [a, n] : ao_) {
                const auto m = aux_.count(a) ? aux_.at(a) : 0;
                spec.insert(spec.end(), {a, int(n), int(m)});
            }
        });
        verdict.agree();
        engine_.set_parallel(comm, positions, lattice, period);
        Sigmas.clear();
    }

    void set_symmetry(bool active, const std::map<std::pair<int, int>, std::set<Cell>>&) {
        if (active) throw std::invalid_argument("Periodic GW requires unrestricted output sectors");
    }

    void set_Cs(const Native& v, double t, const std::string& s = "") { engine_.set_AB(v, t, s); }
    void set_Ws(const Native& v, double t, const std::string& s = "") { engine_.set_tensor(Link::a0b0, v, t, s); }
    void set_Ws(const Matrix<T>& m, double t = 0.0, const std::string& s = "", Cell cell = {0, 0, 0}) {
        engine_.set_tensor(Link::a0b0, m, t, s, cell);
    }
    void set_Gs(const Native& v, double t, const std::string& s = "") {
        engine_.set_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, v, t, s);
    }
    void set_Gs(const Matrix<T>& m, double t = 0.0, const std::string& s = "", Cell cell = {0, 0, 0}) {
        engine_.set_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, m, t, s, cell);
    }
    void free_Cs(const std::string& s = "") { engine_.free_AB(s); }
    void free_Ws(const std::string& s = "") { engine_.free_tensor(Link::a0b0, s); }
    void free_Gs(const std::string& s = "") {
        engine_.free_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, s);
    }

    std::size_t local_input_bytes() const { return engine_.local_input_bytes(); }

    void cal_Sigmas(const std::array<std::string, 3>& suffix = {"", "", ""}) {
        // On CPU a failed call keeps the previous Sigma on every rank; on GPU
        // Sigma is cleared before running so a failure leaves every rank empty.
        if (engine_.using_gpu()) Sigmas.clear();
        engine_.cal_loop3_replace(gw_patterns.data(), gw_patterns.size(), Sigmas, gw_role_names(suffix));
    }

    void cal_Sigmas(Matrix<T>& out, const std::array<std::string, 3>& suffix = {"", "", ""},
                    Cell cell = {0, 0, 0}) {
        if (out.on_device()) {
            cal_Sigmas_device(suffix);
            export_Sigmas(out, cell);
        } else {
            cal_Sigmas(suffix);
            export_Sigmas(out, cell);
        }
    }

    // Leave the completed owner-local Sigma on the device for GPU consumers.
    void cal_Sigmas_device(const std::array<std::string, 3>& suffix = {"", "", ""}) {
        Sigmas.clear();
        engine_.cal_loop3_device(gw_patterns.data(), gw_patterns.size(), gw_role_names(suffix));
    }

    void export_Sigmas(Matrix<T>& out, Cell cell = {0, 0, 0}) const {
        if (out.on_device()) engine_.export_result(out, cell);
        else engine_.export_result(Sigmas, out, cell);
    }

    void download_Sigmas() { Sigmas = engine_.download_result(); }

    // Borrowed, read-only pointers. Finish external device work before the next
    // calculation, set_parallel or solver destruction. Empty ranks get no callback.
    template<class Visit>
    void for_each_device_sigma(Visit visit) const {
        engine_.for_each_device_result(visit);
    }

private:
    static constexpr std::array<Pattern, 4> gw_patterns{
        Pattern::a0b0_a2b2,
        Pattern::a0b0_a2b1,
        Pattern::a0b0_a1b2,
        Pattern::a0b0_a1b1,
    };

    static RoleNames gw_role_names(const std::array<std::string, 3>& suffix) noexcept {
        RoleNames names{};
        names[PeriodicLoop3<T>::link_index(Link::a)] = suffix[0];
        names[PeriodicLoop3<T>::link_index(Link::b)] = suffix[0];
        names[PeriodicLoop3<T>::link_index(Link::a0b0)] = suffix[1];
        names[PeriodicLoop3<T>::link_index(Link::a1b1)] = suffix[2];
        names[PeriodicLoop3<T>::link_index(Link::a1b2)] = suffix[2];
        names[PeriodicLoop3<T>::link_index(Link::a2b1)] = suffix[2];
        names[PeriodicLoop3<T>::link_index(Link::a2b2)] = suffix[2];
        return names;
    }

    Basis ao_, aux_;
    PeriodicLoop3<T> engine_;
};

} // namespace gdla::contractions

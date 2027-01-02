// Optional LibRI contraction backend for LibGDLA solvers.
// Enabled at configure time with -DGDLA_ENABLE_LIBRI_BACKEND=ON and selected
// per solver with use_libri(true) or LIBGDLA_CONTRACTION_BACKEND=libri.
#pragma once

#include "periodic_distribution.hpp"
#include <gdla/gdla_config.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if GDLA_HAS_LIBRI_BACKEND
#include <RI/parallel/Parallel_LRI_Equally_Weighted.h>
#include <RI/physics/Exx.h>
#include <RI/physics/GW.h>
#include <RI/physics/RPA.h>
#include <RI/ri/Filter_Atom.h>
#include <RI/ri/Label_Tools.h>
#endif

namespace gdla::contractions::libri_detail {

using Basis = periodic_detail::Basis;
using Cell = periodic_detail::Cell;
using Key = periodic_detail::Key;
using Position = std::array<double, 3>;
using OutputSectors = periodic_detail::OutputSectors;

inline constexpr bool available = (GDLA_HAS_LIBRI_BACKEND != 0);

// Collectively resolve whether the LibRI contraction backend should be used.
// An explicit use_libri(bool) call overrides LIBGDLA_CONTRACTION_BACKEND.
inline bool resolve_use_libri(MPI_Comm comm, std::optional<bool> explicit_choice) {
    bool valid = true;
    bool selected = false;
    if (explicit_choice) {
        selected = *explicit_choice;
    } else if (const char* env = std::getenv("LIBGDLA_CONTRACTION_BACKEND")) {
        const std::string_view value(env);
        if (value == "libri") selected = true;
        else if (value == "gdla") selected = false;
        else valid = false;
    }
    std::array<int, 2> local{int(valid), int(selected)};
    auto root = local;
    MPI_Bcast(root.data(), int(root.size()), MPI_INT, 0, comm);
    int all_ok = (local[0] != 0 && local == root) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if (!all_ok) {
        throw std::invalid_argument(
            "Invalid or inconsistent LibRI backend selection across MPI ranks "
            "(LIBGDLA_CONTRACTION_BACKEND must be 'gdla' or 'libri')");
    }
    if (selected && !available) {
        throw std::invalid_argument(
            "LibRI contraction backend requested, but LibGDLA was built with GDLA_ENABLE_LIBRI_BACKEND=OFF");
    }
    return selected;
}

inline Basis validate_setup(MPI_Comm comm, const std::map<int, Position>& positions,
                            const Cell& period, const Basis& ao) {
    using namespace periodic_detail;
    bool ok = !positions.empty();
    for (int p : period) ok = ok && p > 0;
    if (!ao.empty()) {
        ok = ok && ao.size() == positions.size();
        for (const auto& [a, _] : positions) {
            const auto it = ao.find(a);
            ok = ok && it != ao.end() && it->second > 0 && it->second <= std::size_t(INT_MAX);
        }
    }
    std::vector<int> spec{period[0], period[1], period[2]};
    spec.reserve(3 + positions.size());
    for (const auto& [a, _] : positions) spec.push_back(a);
    require(comm, ok && spec.size() <= std::size_t(INT_MAX),
            "Invalid LibRI backend period, atom positions, or AO basis");
    int len = int(spec.size());
    int root_len = len;
    MPI_Bcast(&root_len, 1, MPI_INT, 0, comm);
    require(comm, len == root_len, "Inconsistent atom count across MPI ranks for LibRI backend");
    std::vector<int> root_spec = spec;
    MPI_Bcast(root_spec.data(), len, MPI_INT, 0, comm);
    require(comm, spec == root_spec, "Inconsistent period or atom IDs across MPI ranks for LibRI backend");
    if (!ao.empty()) return ao;
    Basis atoms;
    for (const auto& [a, _] : positions) atoms.emplace(a, 1);
    return atoms;
}

template<class T>
periodic_detail::Native<T> deep_copy_native(const periodic_detail::Native<T>& src) {
    periodic_detail::Native<T> dst;
    for (const auto& [a, row] : src) {
        for (const auto& [jr, tile] : row) {
            dst[a].emplace(jr, tile.empty() ? RI::Tensor<T>{} : tile.copy());
        }
    }
    return dst;
}

#if GDLA_HAS_LIBRI_BACKEND

// Output-only symmetry filter for LibRI Loop3 contractions.
// Owns its normalized sector keys by value (no dangling references) and
// treats an active empty sector set as selecting no outputs, matching
// LibGDLA's OutputSectors semantics across GW, EXX and RPA labels.
class OutputOnlySymmetryFilter final : public RI::Filter_Atom<int, std::pair<int, Cell>> {
public:
    using TAC = std::pair<int, Cell>;

    OutputOnlySymmetryFilter(Cell period, const OutputSectors::Map& sectors) : period_(period) {
        for (const auto& [ab, images] : sectors) {
            for (const Cell& r : images) {
                keys_.insert(periodic_detail::key(
                    ab.first, ab.second, periodic_detail::displacement(r, {}, {}, period_)));
            }
        }
    }

    bool filter_for2(const RI::Label::ab_ab& label, const int& A1, const TAC& A2) const override {
        switch (label) {
            case RI::Label::ab_ab::a0b2_a2b0:
            case RI::Label::ab_ab::a0b2_a2b1:
            case RI::Label::ab_ab::a1b2_a2b0:
            case RI::Label::ab_ab::a1b2_a2b1:
                return !in_sector(A1, A2);
            default:
                return false;
        }
    }

    bool filter_for32(const RI::Label::ab_ab& label, const int& A1, const TAC& A2,
                      const TAC& A3) const override {
        switch (label) {
            case RI::Label::ab_ab::a1b0_a2b1:
            case RI::Label::ab_ab::a1b1_a2b0:
            case RI::Label::ab_ab::a0b0_a2b1:
            case RI::Label::ab_ab::a0b1_a2b0:
            case RI::Label::ab_ab::a1b1_a2b2:
            case RI::Label::ab_ab::a0b1_a2b2:
            case RI::Label::ab_ab::a1b0_a2b2:
            case RI::Label::ab_ab::a0b0_a2b2:
                return !in_sector(A1, A3);
            case RI::Label::ab_ab::a0b0_a1b1:
            case RI::Label::ab_ab::a0b1_a1b0:
            case RI::Label::ab_ab::a0b0_a1b2:
            case RI::Label::ab_ab::a0b1_a1b2:
            case RI::Label::ab_ab::a0b2_a1b0:
            case RI::Label::ab_ab::a0b2_a1b1:
                return !in_sector(A2, A3);
            default:
                return false;
        }
    }

    bool filter_for32(const RI::Label::ab_ab& label, const TAC& A1, const int&,
                      const TAC& A3) const override {
        switch (label) {
            case RI::Label::ab_ab::a0b0_a1b2:
            case RI::Label::ab_ab::a0b1_a1b2:
            case RI::Label::ab_ab::a0b2_a1b0:
            case RI::Label::ab_ab::a0b2_a1b1:
                return !in_sector(A3, A1);
            default:
                return false;
        }
    }

    bool filter_for32(const RI::Label::ab_ab& label, const TAC& A1, const TAC&,
                      const TAC& A3) const override {
        switch (label) {
            case RI::Label::ab_ab::a0b0_a1b1:
            case RI::Label::ab_ab::a0b1_a1b0:
                return !in_sector(A1, A3);
            default:
                return false;
        }
    }

#ifdef __GPU_RI
    bool filter_GPU_for32(const RI::Label::ab_ab& label, const int& A1, const TAC& A2,
                          const TAC& A3) const override {
        switch (RI::Label_Tools::to_Aab_Aab(label)) {
            case RI::Label::Aab_Aab::a01b01_a01b01:
                return !in_sector(A2, A3);
            case RI::Label::Aab_Aab::a01b01_a01b2:
                return !in_sector(A3, A2);
            case RI::Label::Aab_Aab::a01b01_a2b01:
            case RI::Label::Aab_Aab::a01b2_a2b01:
                return !in_sector(A1, A3);
            case RI::Label::Aab_Aab::a01b01_a2b2:
                return !in_sector(A1, A2);
            default:
                return false;
        }
    }

    bool filter_GPU_for23(const RI::Label::ab_ab&, const int& A1, const TAC& A2) const override {
        return !in_sector(A1, A2);
    }
#endif

private:
    bool in_sector(int a, const TAC& b) const {
        const Cell r = periodic_detail::displacement(b.second, {}, {}, period_);
        return keys_.count(periodic_detail::key(a, b.first, r)) != 0;
    }

    bool in_sector(const TAC& a, const TAC& b) const {
        const Cell diff{b.second[0] - a.second[0], b.second[1] - a.second[1], b.second[2] - a.second[2]};
        const Cell r = periodic_detail::displacement(diff, {}, {}, period_);
        return keys_.count(periodic_detail::key(a.first, b.first, r)) != 0;
    }

    Cell period_;
    std::set<Key> keys_;
};

template<class T>
bool configure_lri(RI::LRI<int, int, 3, T>& lri, const Basis& ao, [[maybe_unused]] bool use_gpu) {
#ifdef __GPU_RI
    if (use_gpu) {
        lri.cal_mode = RI::LRI_Cal_Mode::GPU;
        return true;
    }
#endif
#if GDLA_HAS_LIBRI_FINE_GRAINED_LOCK
    lri.cal_mode = RI::LRI_Cal_Mode::CPU_fine_grained_lock;
#else
    lri.cal_mode = RI::LRI_Cal_Mode::CPU;
#endif
    if (!ao.empty()) {
        lri.parallel = std::make_shared<RI::Parallel_LRI_Equally_Weighted<int, int, 3, T>>(ao);
    }
    return false;
}

template<class T>
void install_filter(RI::LRI<int, int, 3, T>& lri, Cell period, bool active,
                    const OutputSectors::Map& sectors) {
    if (active) {
        lri.filter_atom = std::make_shared<OutputOnlySymmetryFilter>(period, sectors);
    } else {
        lri.filter_atom = std::make_shared<RI::Filter_Atom<int, std::pair<int, Cell>>>();
    }
}

template<class T>
std::size_t lri_input_bytes(const RI::LRI<int, int, 3, T>& lri) {
    std::size_t bytes = 0;
    for (const auto& [name, pack] : lri.data_pool) {
        (void)name;
        for (const auto& [a, row] : pack.Ds_ab) {
            (void)a;
            for (const auto& [jr, tile] : row) {
                (void)jr;
                if (!tile.empty()) bytes += tile.shape.get_shape_all() * sizeof(T);
            }
        }
    }
    return bytes;
}

template<class T>
class GwBackend {
public:
    using Native = periodic_detail::Native<T>;

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, Cell period,
                      const Basis& ao, bool use_gpu) {
        Basis atom_basis = validate_setup(comm, positions, period, ao);
        periodic_detail::Verdict verdict(comm);
        auto dup = periodic_detail::duplicate_comm(comm, verdict);
        verdict.agree();
        RI::GW<int, int, 3, T> next;
        const bool gpu_active = configure_lri(next.lri, ao, use_gpu);
        next.set_parallel(dup->value, positions, lattice, period);
        next.set_symmetry(false, {});
        comm_ = std::move(dup);
        gw_ = std::move(next);
        atom_basis_ = std::move(atom_basis);
        period_ = period;
        gpu_active_ = gpu_active;
        sectors_ = {};
    }

    bool using_gpu() const noexcept { return gpu_active_; }
    MPI_Comm comm_handle() const noexcept { return comm_ ? comm_->value : MPI_COMM_NULL; }
    std::size_t local_input_bytes() const { return lri_input_bytes(gw_.lri); }

    void set_symmetry(bool active, const OutputSectors::Map& sectors) {
        sectors_.set(comm_handle(), period_, atom_basis_, active, sectors);
        install_filter(gw_.lri, period_, active, sectors);
    }

    void set_Cs(const Native& v, double t, const std::string& s = "") {
        require_setup();
        gw_.set_Cs(v, t, s);
    }
    void set_Ws(const Native& v, double t, const std::string& s = "") {
        require_setup();
        gw_.set_Ws(v, t, s);
    }
    void set_Gs(const Native& v, double t, const std::string& s = "") {
        require_setup();
        gw_.set_Gs(v, t, s);
    }
    void free_Cs(const std::string& s = "") {
        if (comm_) gw_.free_Cs(s);
    }
    void free_Ws(const std::string& s = "") {
        if (comm_) gw_.free_Ws(s);
    }
    void free_Gs(const std::string& s = "") {
        if (comm_) gw_.free_Gs(s);
    }

    void cal_Sigmas(Native& out, const std::array<std::string, 3>& suffix = {"", "", ""}) {
        require_setup();
        if (!gw_.flag_finish.Cs || !gw_.flag_finish.Ws || !gw_.flag_finish.Gs) {
            throw std::logic_error("Set C, W and G before calling LibRI GW cal_Sigmas");
        }
        gw_.cal_Sigmas(suffix);
        out = std::move(gw_.Sigmas);
        gw_.Sigmas.clear();
    }

private:
    void require_setup() const {
        if (!comm_) throw std::logic_error("Call set_parallel before using the LibRI GW backend");
    }

    std::unique_ptr<periodic_detail::Comm> comm_;
    RI::GW<int, int, 3, T> gw_;
    Basis atom_basis_;
    Cell period_{1, 1, 1};
    OutputSectors sectors_;
    bool gpu_active_ = false;
};

template<class T>
class RpaBackend {
public:
    using Native = periodic_detail::Native<T>;

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, Cell period,
                      const Basis& ao, bool use_gpu) {
        Basis atom_basis = validate_setup(comm, positions, period, ao);
        periodic_detail::Verdict verdict(comm);
        auto dup = periodic_detail::duplicate_comm(comm, verdict);
        verdict.agree();
        RI::RPA<int, int, 3, T> next;
        const bool gpu_active = configure_lri(next.lri, ao, use_gpu);
        next.set_parallel(dup->value, positions, lattice, period);
        next.set_symmetry(false, {});
        comm_ = std::move(dup);
        rpa_ = std::move(next);
        atom_basis_ = std::move(atom_basis);
        period_ = period;
        gpu_active_ = gpu_active;
        sectors_ = {};
    }

    bool using_gpu() const noexcept { return gpu_active_; }
    MPI_Comm comm_handle() const noexcept { return comm_ ? comm_->value : MPI_COMM_NULL; }

    void set_symmetry(bool active, const OutputSectors::Map& sectors) {
        sectors_.set(comm_handle(), period_, atom_basis_, active, sectors);
        install_filter(rpa_.lri, period_, active, sectors);
    }

    void set_Cs(const Native& v, double t, const std::string& s = "") {
        require_setup();
        rpa_.set_Cs(v, t, s);
    }
    void set_Gs_pos(const Native& v, double t, const std::string& s = "") {
        require_setup();
        rpa_.set_Gs_pos(v, t, s);
    }
    void set_Gs_neg(const Native& v, double t, const std::string& s = "") {
        require_setup();
        rpa_.set_Gs_neg(v, t, s);
    }
    void free_Cs(const std::string& s = "") {
        if (comm_) rpa_.free_Cs(s);
    }
    void free_Gs_pos(const std::string& s = "") {
        if (comm_) rpa_.free_Gs_pos(s);
    }
    void free_Gs_neg(const std::string& s = "") {
        if (comm_) rpa_.free_Gs_neg(s);
    }

    void cal_chi0s(Native& out, const std::array<std::string, 3>& suffix = {"", "", ""}) {
        require_setup();
        if (!rpa_.flag_finish.Cs || !rpa_.flag_finish.Gs_pos || !rpa_.flag_finish.Gs_neg) {
            throw std::logic_error("Set C, Gs_pos and Gs_neg before calling LibRI RPA cal_chi0s");
        }
        rpa_.cal_chi0s(suffix);
        out = std::move(rpa_.chi0s);
        rpa_.chi0s.clear();
    }

private:
    void require_setup() const {
        if (!comm_) throw std::logic_error("Call set_parallel before using the LibRI RPA backend");
    }

    std::unique_ptr<periodic_detail::Comm> comm_;
    RI::RPA<int, int, 3, T> rpa_;
    Basis atom_basis_;
    Cell period_{1, 1, 1};
    OutputSectors sectors_;
    bool gpu_active_ = false;
};

template<class T>
class ExxBackend {
public:
    using Native = periodic_detail::Native<T>;
    using Gradient = std::array<Native, 3>;
    using Strain = std::array<Gradient, 3>;

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, Cell period,
                      const Basis& ao, bool use_gpu) {
        Basis atom_basis = validate_setup(comm, positions, period, ao);
        periodic_detail::Verdict verdict(comm);
        auto dup = periodic_detail::duplicate_comm(comm, verdict);
        verdict.agree();
        RI::Exx<int, int, 3, T> next;
        const bool gpu_active = configure_lri(next.lri, ao, use_gpu);
        next.set_parallel(dup->value, positions, lattice, period);
        next.set_symmetry(false, {});
        comm_ = std::move(dup);
        exx_ = std::move(next);
        atom_basis_ = std::move(atom_basis);
        period_ = period;
        gpu_active_ = gpu_active;
        sectors_ = {};
        sector_map_.clear();
        valid_ = pending_ = have_density_ = false;
    }

    bool using_gpu() const noexcept { return gpu_active_; }
    MPI_Comm comm_handle() const noexcept { return comm_ ? comm_->value : MPI_COMM_NULL; }
    std::size_t local_input_bytes() const { return lri_input_bytes(exx_.lri); }

    void set_symmetry(bool active, const OutputSectors::Map& sectors) {
        sectors_.set(comm_handle(), period_, atom_basis_, active, sectors);
        if (active) sector_map_ = sectors;
        else sector_map_.clear();
    }

    void set_Cs(const Native& c, double threshold) {
        require_setup();
        clear_delta();
        exx_.set_Cs(c, threshold);
        valid_ = false;
    }
    void set_Vs(const Native& v, double threshold) {
        require_setup();
        clear_delta();
        exx_.set_Vs(v, threshold);
        valid_ = false;
    }
    void set_Ds(const Native& d, double threshold) {
        require_setup();
        clear_delta();
        exx_.set_Ds(d, threshold);
        have_density_ = true;
        valid_ = false;
    }
    void set_Ds_delta(const Native& d, double threshold) {
        require_setup();
        if (!valid_ || pending_) {
            throw std::logic_error("Compute Hs with the current C, V and D before a delta");
        }
        exx_.set_Ds_delta(d, threshold);
        pending_ = true;
    }
    void set_dCs(const Gradient& x, double threshold) {
        require_setup();
        exx_.set_dCs(x, threshold);
    }
    void set_dVs(const Gradient& x, double threshold) {
        require_setup();
        exx_.set_dVs(x, threshold);
    }
    void set_dCRs(const Strain& x, double threshold) {
        require_setup();
        exx_.set_dCRs(x, threshold);
    }
    void set_dVRs(const Strain& x, double threshold) {
        require_setup();
        exx_.set_dVRs(x, threshold);
    }

    Native apply(const Native& density, double threshold) {
        require_setup();
        if (!exx_.flag_finish.Cs || !exx_.flag_finish.Vs) {
            throw std::logic_error("Set C and V before applying LibRI EXX");
        }
        constexpr const char* tag = "Ds_response";
        exx_.lri.set_tensors_map2(
            density,
            {RI::Label::ab::a1b1, RI::Label::ab::a1b2, RI::Label::ab::a2b1, RI::Label::ab::a2b2},
            {{"threshold_filter", threshold}},
            tag);
        struct Guard {
            RI::Exx<int, int, 3, T>& exx;
            const char* name;
            ~Guard() {
                exx.lri.filter_atom = std::make_shared<RI::Filter_Atom<int, std::pair<int, Cell>>>();
                exx.lri.free_tensors_map2(name);
            }
        } guard{exx_, tag};
        if (sectors_.active()) {
            install_filter(exx_.lri, period_, true, sector_map_);
        }
        exx_.lri.data_ab_name[RI::Label::ab::a] = "Cs_";
        exx_.lri.data_ab_name[RI::Label::ab::b] = "Cs_";
        exx_.lri.data_ab_name[RI::Label::ab::a0b0] = "Vs_";
        for (const auto label : {RI::Label::ab::a1b1, RI::Label::ab::a1b2,
                                 RI::Label::ab::a2b1, RI::Label::ab::a2b2}) {
            exx_.lri.data_ab_name[label] = tag;
        }
        Native out;
        exx_.lri.cal_loop3(
            {RI::Label::ab_ab::a0b0_a1b1, RI::Label::ab_ab::a0b0_a1b2,
             RI::Label::ab_ab::a0b0_a2b1, RI::Label::ab_ab::a0b0_a2b2},
            out);
        return out;
    }

    void cal_Hs(Native& hs_out, T& energy_out) {
        require_density();
        if (!exx_.flag_finish.Cs || !exx_.flag_finish.Vs) {
            throw std::logic_error("Set C and V before calling LibRI EXX cal_Hs");
        }
        exx_.flag_save_result.Hs = true;
        exx_.cal_Hs();
        if (pending_) {
            exx_.free_Ds_delta();
            pending_ = false;
        }
        valid_ = true;
        hs_out = deep_copy_native(exx_.Hs);
        energy_out = exx_.energy;
    }

    void cal_force(bool save, std::array<std::map<int, T>, 3>& force_out,
                   std::array<std::array<Native, 2>, 3>& dhs_out) {
        require_density();
        if (!exx_.flag_finish.Cs || !exx_.flag_finish.Vs || !exx_.flag_finish.dCs || !exx_.flag_finish.dVs) {
            throw std::logic_error("Set C, V, dC and dV before calling LibRI EXX cal_force");
        }
        exx_.flag_save_result.dHs = save;
        exx_.cal_force();
        force_out = exx_.force;
        if (save) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 2; ++j) dhs_out[i][j] = deep_copy_native(exx_.dHs[i][j]);
            }
        } else {
            dhs_out = {};
        }
    }

    void cal_force(const Native& outer, bool save, std::array<std::map<int, T>, 3>& force_out,
                   std::array<std::array<Native, 2>, 3>& dhs_out) {
        require_density();
        auto saved = exx_.post_2D.saves.at("Ds_");
        struct Guard {
            decltype(exx_.post_2D.saves)& saves;
            decltype(saved) original;
            ~Guard() { saves["Ds_"] = std::move(original); }
        } guard{exx_.post_2D.saves, std::move(saved)};
        exx_.post_2D.saves["Ds_"] = exx_.post_2D.set_tensors_map2(outer);
        cal_force(save, force_out, dhs_out);
    }

    void cal_stress(bool save, RI::Tensor<T>& stress_out, Strain& dhrs_out) {
        require_density();
        if (!exx_.flag_finish.Cs || !exx_.flag_finish.Vs || !exx_.flag_finish.dCRs || !exx_.flag_finish.dVRs) {
            throw std::logic_error("Set C, V, dCR and dVR before calling LibRI EXX cal_stress");
        }
        exx_.flag_save_result.dHRs = save;
        exx_.cal_stress();
        stress_out = exx_.stress.copy();
        if (save) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) dhrs_out[i][j] = deep_copy_native(exx_.dHRs[i][j]);
            }
        } else {
            dhrs_out = {};
        }
    }

private:
    void require_setup() const {
        if (!comm_) throw std::logic_error("Call set_parallel before using the LibRI EXX backend");
    }
    void require_density() const {
        require_setup();
        if (!have_density_) throw std::logic_error("Set density before calling LibRI EXX");
    }
    void clear_delta() {
        if (pending_ || exx_.flag_finish.Ds_delta) {
            exx_.free_Ds_delta();
            pending_ = false;
        }
    }

    std::unique_ptr<periodic_detail::Comm> comm_;
    RI::Exx<int, int, 3, T> exx_;
    Basis atom_basis_;
    Cell period_{1, 1, 1};
    OutputSectors sectors_;
    OutputSectors::Map sector_map_;
    bool gpu_active_ = false;
    bool valid_ = false;
    bool pending_ = false;
    bool have_density_ = false;
};

#endif // GDLA_HAS_LIBRI_BACKEND

} // namespace gdla::contractions::libri_detail

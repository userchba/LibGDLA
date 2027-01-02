// Consumer-level verification of the optional LibRI contraction backend.
// Intentionally includes only <gdla/contractions.hpp> (no direct RI/physics headers).
#include <gdla/contractions.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace gdla::contractions;
using namespace periodic_detail;
using Point = std::array<double, 3>;
template<class T> using Input = periodic_detail::Native<T>;

const Basis ao{{0, 2}, {1, 1}};
const Basis aux{{0, 1}, {1, 2}};
const std::map<int, Point> positions{{0, {0.0, 0.0, 0.0}}, {1, {0.4, 0.2, 0.0}}};
const std::array<Point, 3> lattice{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

template<class T>
Input<T> make_field(Field f, int seed, int rank, int ranks, Cell period, bool real_only = false) {
    Input<T> data;
    int seq = 0;
    for (int i : {0, 1}) {
        for (int j : {0, 1}) {
            for (int x = -period[0] / 2; x < (period[0] + 1) / 2; ++x) {
                for (int y = -period[1] / 2; y < (period[1] + 1) / 2; ++y, ++seq) {
                    if ((seq + seed) % 7 == 2 || (seq + seed) % ranks != rank) continue;
                    Cell r{x, y, 0};
                    RI::Tensor<T> t(shape(f, key(i, j, r), ao, aux));
                    const int n = count(t.shape);
                    for (int k = 0; k < n; ++k) {
                        double re = ((seq * 5 + seed * 3 + k) % 13 - 6) / 11.0;
                        if constexpr (std::is_same_v<T, double>) {
                            t.ptr()[k] = re;
                        } else {
                            double im = real_only ? 0.0 : ((seq + seed * 2 + k * 5) % 7 - 3) / 9.0;
                            t.ptr()[k] = T(re, im);
                        }
                    }
                    data[i][{j, r}] = std::move(t);
                }
            }
        }
    }
    return data;
}

template<class T>
double max_diff(const Input<T>& a, const Input<T>& b, const Basis& rows, const Basis& cols, Cell period) {
    double err = 0.0;
    int bad = 0;
    for (const auto& row_entry : rows) {
        const int i = row_entry.first;
        const std::size_t nr = row_entry.second;
        for (const auto& col_entry : cols) {
            const int j = col_entry.first;
            const std::size_t nc = col_entry.second;
            for (int x = -period[0] / 2; x < (period[0] + 1) / 2; ++x) {
                for (int y = -period[1] / 2; y < (period[1] + 1) / 2; ++y) {
                    const auto jr = std::make_pair(j, Cell{x, y, 0});
                    auto gather = [&](const Input<T>& m, bool single_owner, std::vector<T>& out) {
                        out.assign(nr * nc, T{});
                        int present = (m.count(i) && m.at(i).count(jr)) ? 1 : 0;
                        if (present) {
                            const auto& t = m.at(i).at(jr);
                            if (t.shape.size() != 2 || t.shape[0] != nr || t.shape[1] != nc || !t.data) {
                                bad = 1;
                            } else {
                                std::copy_n(t.ptr(), nr * nc, out.data());
                            }
                        }
                        MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                        if (single_owner && present > 1) bad = 1;
                        MPI_Allreduce(MPI_IN_PLACE, out.data(), int(nr * nc), datatype<T>(), MPI_SUM, MPI_COMM_WORLD);
                    };
                    std::vector<T> va, vb;
                    // LibRI distributes partial output contributions additively across ranks;
                    // native LibGDLA assigns each output block a single owner.
                    gather(a, false, va);
                    gather(b, true, vb);
                    for (std::size_t k = 0; k < va.size(); ++k) {
                        const double d = std::abs(va[k] - vb[k]);
                        if (!std::isfinite(d)) bad = 1;
                        err = std::max(err, d);
                    }
                }
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (bad) throw std::runtime_error("Non-finite, duplicate-owner, or malformed tensor block");
    return err;
}

template<class T>
std::size_t total_blocks(const Input<T>& m) {
    std::size_t count_local = 0;
    for (const auto& [_, row] : m) count_local += row.size();
    unsigned long long n = count_local;
    MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return std::size_t(n);
}

template<class Fn>
void expect_throw_all(Fn&& fn, const char* label) {
    int threw = 0;
    try {
        fn();
    } catch (const std::exception&) {
        threw = 1;
    }
    int all_threw = threw;
    MPI_Allreduce(MPI_IN_PLACE, &all_threw, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!all_threw) throw std::runtime_error(std::string("Expected collective throw: ") + label);
}

void check_common_errors(int rank, int ranks) {
    const Cell period{1, 1, 1};
    // Verify gdla::Options default/scoped/per-solver API semantics.
    {
        gdla::reset_default_options();
        const auto base = gdla::default_options();
        if (base.backend != gdla::ContractionBackend::GDLA ||
            base.periodic_gw.cpu_cache_mib.has_value() ||
            base.periodic_chi0.x_round_mib != 1024.0)
            throw std::runtime_error("Unexpected gdla::default_options() baseline");

        gdla::Options scoped;
        scoped.periodic_gw.cpu_cache_mib = 64;
        scoped.periodic_chi0.x_round_mib = 32.0;
        {
            gdla::ScopedDefaultOptions guard(scoped);
            const auto cur = gdla::default_options();
            if (!cur.periodic_gw.cpu_cache_mib || *cur.periodic_gw.cpu_cache_mib != 64 ||
                cur.periodic_chi0.x_round_mib != 32.0)
                throw std::runtime_error("ScopedDefaultOptions did not update default_options()");

            PeriodicGW<double> gw(ao, aux);
            if (!gw.options().periodic_gw.cpu_cache_mib || *gw.options().periodic_gw.cpu_cache_mib != 64)
                throw std::runtime_error("Solver did not snapshot default_options() at construction");

            gdla::Options local;
            local.periodic_gw.cpu_cache_mib = 0;
            gw.set_options(local);
            if (!gw.options().periodic_gw.cpu_cache_mib || *gw.options().periodic_gw.cpu_cache_mib != 0)
                throw std::runtime_error("Solver set_options() did not override snapshot");
            // Modifying per-solver options must not mutate global defaults.
            if (*gdla::default_options().periodic_gw.cpu_cache_mib != 64)
                throw std::runtime_error("Solver set_options() mutated default_options()");

            gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
            expect_throw_all([&] { gw.set_options(local); }, "set_options after set_parallel");
        }
        if (gdla::default_options().periodic_gw.cpu_cache_mib.has_value() ||
            gdla::default_options().periodic_chi0.x_round_mib != 1024.0)
            throw std::runtime_error("ScopedDefaultOptions did not restore default_options()");
    }
    {
        gdla::Options bad_opts;
        bad_opts.backend = static_cast<gdla::ContractionBackend>(99);
        expect_throw_all([&] {
            PeriodicGW<double> gw(ao, aux);
            gw.set_options(bad_opts);
            gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
        }, "invalid Options::backend");
    }
    if (ranks > 1) {
        expect_throw_all([&] {
            PeriodicGW<double> gw(ao, aux);
            gw.use_libri(rank == 0);
            gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
        }, "rank disagreement on use_libri");
        expect_throw_all([&] {
            PeriodicGW<double> gw(ao, aux);
            gdla::Options opts;
            opts.backend = rank == 0 ? gdla::ContractionBackend::LibRI : gdla::ContractionBackend::GDLA;
            gw.set_options(opts);
            gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
        }, "rank disagreement on Options::backend");
    }
}

#if !GDLA_HAS_LIBRI_BACKEND
void check_disabled_backend(int rank, int ranks) {
    if (has_libri_backend) throw std::runtime_error("has_libri_backend must be false when disabled");
    const Cell period{1, 1, 1};
    expect_throw_all([&] {
        GW gw;
        gw.use_atom_pairs(ao, aux);
        gw.use_libri(true);
        gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    }, "GW use_libri when disabled");
    expect_throw_all([&] {
        PeriodicGW<double> gw(ao, aux);
        gw.use_libri(true);
        gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    }, "PeriodicGW use_libri when disabled");
    expect_throw_all([&] {
        Polarizability chi;
        chi.use_atom_pairs(ao, aux);
        chi.use_libri(true);
        chi.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    }, "Polarizability use_libri when disabled");
    expect_throw_all([&] {
        PeriodicPolarizability<double> chi(ao, aux);
        chi.use_libri(true);
        chi.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    }, "PeriodicPolarizability use_libri when disabled");
    expect_throw_all([&] {
        PeriodicEXX<double> exx(ao, aux);
        exx.use_libri(true);
        exx.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    }, "PeriodicEXX use_libri when disabled");
    {
        gdla::Options opts;
        opts.backend = gdla::ContractionBackend::LibRI;
        gdla::ScopedDefaultOptions guard(opts);
        expect_throw_all([&] {
            PeriodicGW<double> gw(ao, aux);
            gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
        }, "default Options::backend=LibRI when disabled");
        // Explicit use_libri(false) overrides Options::backend.
        PeriodicGW<double> gw(ao, aux);
        gw.use_libri(false);
        gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
        if (gw.using_libri()) throw std::runtime_error("use_libri(false) must stay on native backend");
    }
    if (!rank) std::cout << "Disabled LibRI backend checks passed (ranks=" << ranks << ")" << std::endl;
}
#else

template<class T>
void check_periodic_gw(int rank, int ranks, Cell period) {
    const auto c = make_field<T>(C, 1, rank, ranks, period);
    const auto w = make_field<T>(W, 2, rank, ranks, period);
    const auto g = make_field<T>(G, 3, rank, ranks, period);

    PeriodicGW<T> native(ao, aux), libri(ao, aux);
    libri.use_libri(true);
    native.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    libri.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    if (native.using_libri() || !libri.using_libri()) throw std::runtime_error("PeriodicGW using_libri mismatch");
    if (libri.can_try_Sigmas_pair()) throw std::runtime_error("LibRI GW must report can_try_Sigmas_pair=false");

    native.set_Cs(c, 0.05, "c"); native.set_Ws(w, 0.05, "w"); native.set_Gs(g, 0.05, "g");
    libri.set_Cs(c, 0.05, "c"); libri.set_Ws(w, 0.05, "w"); libri.set_Gs(g, 0.05, "g");
    native.cal_Sigmas({"c", "w", "g"});
    libri.cal_Sigmas({"c", "w", "g"});
    double err = max_diff(libri.Sigmas, native.Sigmas, ao, ao, period);
    if (!(err < 1e-11)) throw std::runtime_error("PeriodicGW LibRI full mismatch");

    // Restricted output sectors including an unwrapped image.
    const OutputSectors::Map sectors{{{0, 1}, {Cell{period[0] - 1, 0, 0}, Cell{0, 0, 0}}}};
    native.set_symmetry(true, sectors);
    libri.set_symmetry(true, sectors);
    native.cal_Sigmas({"c", "w", "g"});
    libri.cal_Sigmas({"c", "w", "g"});
    err = std::max(err, max_diff(libri.Sigmas, native.Sigmas, ao, ao, period));
    if (!(err < 1e-11)) throw std::runtime_error("PeriodicGW LibRI sector mismatch");

    // Active empty sector selects zero outputs.
    native.set_symmetry(true, {});
    libri.set_symmetry(true, {});
    native.cal_Sigmas({"c", "w", "g"});
    libri.cal_Sigmas({"c", "w", "g"});
    if (total_blocks(libri.Sigmas) != 0 || total_blocks(native.Sigmas) != 0)
        throw std::runtime_error("PeriodicGW LibRI active empty sector must return zero blocks");

    // Unrestricted again after disabling symmetry.
    native.set_symmetry(false, {});
    libri.set_symmetry(false, {});
    native.cal_Sigmas({"c", "w", "g"});
    libri.cal_Sigmas({"c", "w", "g"});
    err = std::max(err, max_diff(libri.Sigmas, native.Sigmas, ao, ao, period));
    if (!(err < 1e-11)) throw std::runtime_error("PeriodicGW LibRI restore unrestricted mismatch");

    libri.free_Gs("g");
    libri.free_Ws("w");
    libri.free_Cs("c");
    if (!rank) std::cout << "PeriodicGW LibRI scalar=" << sizeof(T) << " ranks=" << ranks
                         << " max_abs=" << err << std::endl;
}

template<class T>
void check_periodic_chi0(int rank, int ranks, Cell period) {
    const auto c = make_field<T>(C, 4, rank, ranks, period);
    const auto gp = make_field<T>(G, 5, rank, ranks, period);
    const auto gn = make_field<T>(G, 6, rank, ranks, period);

    PeriodicPolarizability<T> native(ao, aux), libri(ao, aux);
    libri.use_libri(true);
    native.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    libri.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    if (native.using_libri() || !libri.using_libri()) throw std::runtime_error("PeriodicPolarizability using_libri mismatch");
    if (libri.chi0_dispatch().layout != "libri") throw std::runtime_error("Expected chi0_dispatch layout=libri");

    native.set_Cs(c, 0.05, "c"); native.set_Gs_pos(gp, 0.05, "p"); native.set_Gs_neg(gn, 0.05, "n");
    libri.set_Cs(c, 0.05, "c"); libri.set_Gs_pos(gp, 0.05, "p"); libri.set_Gs_neg(gn, 0.05, "n");
    native.cal_chi0s({"c", "p", "n"});
    libri.cal_chi0s({"c", "p", "n"});
    double err = max_diff(libri.chi0s, native.chi0s, aux, aux, period);
    if (!(err < 1e-11)) throw std::runtime_error("PeriodicPolarizability LibRI full mismatch");

    native.cal_chi0s_spinor({"c", "p", "n"});
    libri.cal_chi0s_spinor({"c", "p", "n"});
    err = std::max(err, max_diff(libri.chi0s, native.chi0s, aux, aux, period));
    if (!(err < 1e-11)) throw std::runtime_error("PeriodicPolarizability LibRI spinor mismatch");

    const OutputSectors::Map sectors{{{1, 0}, {Cell{1, 0, 0}, Cell{0, 0, 0}}}};
    native.set_symmetry(true, sectors);
    libri.set_symmetry(true, sectors);
    native.cal_chi0s({"c", "p", "n"});
    libri.cal_chi0s({"c", "p", "n"});
    err = std::max(err, max_diff(libri.chi0s, native.chi0s, aux, aux, period));
    if (!(err < 1e-11)) throw std::runtime_error("PeriodicPolarizability LibRI sector mismatch");

    native.set_symmetry(true, {});
    libri.set_symmetry(true, {});
    native.cal_chi0s({"c", "p", "n"});
    libri.cal_chi0s({"c", "p", "n"});
    if (total_blocks(libri.chi0s) != 0 || total_blocks(native.chi0s) != 0)
        throw std::runtime_error("PeriodicPolarizability LibRI empty sector must return zero blocks");

    libri.free_Gs_neg("n");
    libri.free_Gs_pos("p");
    libri.free_Cs("c");
    if (!rank) std::cout << "PeriodicPolarizability LibRI scalar=" << sizeof(T) << " ranks=" << ranks
                         << " max_abs=" << err << std::endl;
}

template<class T>
void check_periodic_exx(int rank, int ranks, Cell period) {
    const auto c = make_field<T>(C, 2, rank, ranks, period);
    const auto v = make_field<T>(W, 4, rank, ranks, period);
    const auto d0 = make_field<T>(G, 5, rank, ranks, period);
    const auto d1 = make_field<T>(G, 8, rank, ranks, period);
    const auto trial = make_field<T>(G, 11, rank, ranks, period);
    const auto outer = make_field<T>(G, 13, rank, ranks, period);

    typename PeriodicEXX<T>::Gradient dc, dv;
    typename PeriodicEXX<T>::Strain dcr, dvr;
    for (int i = 0; i < 3; ++i) {
        dc[i] = make_field<T>(C, 20 + i, rank, ranks, period);
        dv[i] = make_field<T>(W, 30 + i, rank, ranks, period);
        for (int j = 0; j < 3; ++j) {
            dcr[i][j] = make_field<T>(C, 40 + 3 * i + j, rank, ranks, period);
            dvr[i][j] = make_field<T>(W, 60 + 3 * i + j, rank, ranks, period);
        }
    }

    PeriodicEXX<T> native(ao, aux), libri(ao, aux);
    libri.use_libri(true);
    native.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    libri.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    if (native.using_libri() || !libri.using_libri()) throw std::runtime_error("PeriodicEXX using_libri mismatch");

    auto load = [&](PeriodicEXX<T>& s) {
        s.set_Cs(c, 0.0);
        s.set_Vs(v, 0.0);
        s.set_Ds(d0, 0.15);
        s.set_dCs(dc, 0.0);
        s.set_dVs(dv, 0.0);
        s.set_dCRs(dcr, 0.0);
        s.set_dVRs(dvr, 0.0);
        s.cal_Hs();
    };
    load(native);
    load(libri);

    double err = max_diff(libri.Hs, native.Hs, ao, ao, period);
    err = std::max(err, std::abs(libri.energy - native.energy));
    if (!(err < 1e-10)) throw std::runtime_error("PeriodicEXX LibRI Hs/energy mismatch");

    // Sector-restricted apply must not restrict cal_Hs().
    const OutputSectors::Map sectors{{{0, 1}, {Cell{-1, 0, 0}, Cell{1, 0, 0}}}};
    native.set_symmetry(true, sectors);
    libri.set_symmetry(true, sectors);
    err = std::max(err, max_diff(libri.apply(trial, 0.15), native.apply(trial, 0.15), ao, ao, period));
    if (!(err < 1e-10)) throw std::runtime_error("PeriodicEXX LibRI apply sector mismatch");

    // Delta update + repeated cal_Hs must not apply delta twice.
    native.set_Ds_delta(d1, 0.2);
    libri.set_Ds_delta(d1, 0.2);
    err = std::max(err, max_diff(libri.apply(trial, 0.15), native.apply(trial, 0.15), ao, ao, period));
    native.cal_Hs();
    libri.cal_Hs();
    err = std::max(err, max_diff(libri.Hs, native.Hs, ao, ao, period));
    err = std::max(err, std::abs(libri.energy - native.energy));
    libri.cal_Hs();
    err = std::max(err, max_diff(libri.Hs, native.Hs, ao, ao, period));
    err = std::max(err, std::abs(libri.energy - native.energy));
    if (!(err < 1e-10)) throw std::runtime_error("PeriodicEXX LibRI delta mismatch");

    // Forces (default and mixed outer density) and stress.
    native.cal_force(true);
    libri.cal_force(true);
    native.cal_stress(true);
    libri.cal_stress(true);
    for (int i = 0; i < 3; ++i) {
        for (int a : {0, 1}) {
            err = std::max(err, std::abs(libri.force[i].at(a) - native.force[i].at(a)));
        }
        for (int j : {0, 1}) {
            err = std::max(err, max_diff(libri.dHs[i][j], native.dHs[i][j], ao, ao, period));
        }
        for (int j = 0; j < 3; ++j) {
            err = std::max(err, std::abs(libri.stress(i, j) - native.stress(i, j)));
            err = std::max(err, max_diff(libri.dHRs[i][j], native.dHRs[i][j], ao, ao, period));
        }
    }
    native.cal_force(outer, true);
    libri.cal_force(outer, true);
    for (int i = 0; i < 3; ++i) {
        for (int a : {0, 1}) {
            err = std::max(err, std::abs(libri.force[i].at(a) - native.force[i].at(a)));
        }
    }
    if (!(err < 1e-10)) throw std::runtime_error("PeriodicEXX LibRI force/stress mismatch");
    if (!rank) std::cout << "PeriodicEXX LibRI scalar=" << sizeof(T) << " ranks=" << ranks
                         << " max_abs=" << err << std::endl;
}

void check_gamma_facades_and_env(int rank, int ranks) {
    const Cell gamma{1, 1, 1};
    const auto c = make_field<double>(C, 7, rank, ranks, gamma);
    const auto w = make_field<double>(W, 8, rank, ranks, gamma);
    const auto g = make_field<double>(G, 9, rank, ranks, gamma);
    const auto gn = make_field<double>(G, 10, rank, ranks, gamma);

    GW native_gw, libri_gw, env_gw;
    native_gw.use_atom_pairs(ao, aux);
    native_gw.set_parallel(MPI_COMM_WORLD, positions, lattice, gamma);
    native_gw.set_Cs(c, 0.0); native_gw.set_Ws(w, 0.0); native_gw.set_Gs(g, 0.0);
    const auto& ref_exx = raw_exchange(native_gw);

    // Works even without explicit use_atom_pairs when use_libri() is selected.
    libri_gw.use_libri(true);
    libri_gw.set_parallel(MPI_COMM_WORLD, positions, lattice, gamma);
    if (!libri_gw.using_libri() || libri_gw.uses_atom_pairs() || libri_gw.uses_dense_blocks())
        throw std::runtime_error("GW LibRI facade state mismatch");
    libri_gw.set_Cs(c, 0.0); libri_gw.set_Ws(w, 0.0); libri_gw.set_Gs(g, 0.0);
    const auto& got_exx = raw_exchange(libri_gw);
    double err = max_diff(got_exx, ref_exx, ao, ao, gamma);
    if (!(err < 1e-11)) throw std::runtime_error("GW/raw_exchange LibRI Gamma mismatch");

    // Options::backend switches even a dense-configured GW solver to LibRI.
    {
        gdla::Options opts;
        opts.backend = gdla::ContractionBackend::LibRI;
        gdla::ScopedDefaultOptions guard(opts);
        env_gw.use_dense_blocks(ao, aux, 64);
        env_gw.set_parallel(MPI_COMM_WORLD, positions, lattice, gamma);
        if (!env_gw.using_libri()) throw std::runtime_error("Options::backend=LibRI did not activate");
        env_gw.set_Cs(c, 0.0); env_gw.set_Ws(w, 0.0); env_gw.set_Gs(g, 0.0);
        env_gw.cal_Sigmas();
        err = std::max(err, max_diff(env_gw.Sigmas, ref_exx, ao, ao, gamma));

        // Explicit use_libri(false) overrides Options::backend.
        GW override_gw;
        override_gw.use_atom_pairs(ao, aux);
        override_gw.use_libri(false);
        override_gw.set_parallel(MPI_COMM_WORLD, positions, lattice, gamma);
        if (override_gw.using_libri()) throw std::runtime_error("use_libri(false) must override Options::backend");
    }

    // Polarizability facade (Gamma + batch).
    Polarizability native_chi, libri_chi;
    native_chi.use_atom_pairs(ao, aux);
    native_chi.set_parallel(MPI_COMM_WORLD, positions, lattice, gamma);
    native_chi.set_Cs(c, 0.0); native_chi.set_Gs_pos(g, 0.0); native_chi.set_Gs_neg(gn, 0.0);
    native_chi.cal_chi0s();

    libri_chi.use_atom_pairs(ao, aux);
    libri_chi.use_libri(true);
    libri_chi.set_parallel(MPI_COMM_WORLD, positions, lattice, gamma);
    if (!libri_chi.using_libri() || libri_chi.try_cal_chi0s_local_upper())
        throw std::runtime_error("Polarizability LibRI facade state mismatch");
    libri_chi.set_Cs(c, 0.0); libri_chi.set_Gs_pos(g, 0.0); libri_chi.set_Gs_neg(gn, 0.0);
    const auto batch = libri_chi.cal_chi0s_batch({{"", "", ""}});
    if (batch.size() != 1) throw std::runtime_error("Polarizability LibRI batch size mismatch");
    err = std::max(err, max_diff(libri_chi.chi0s, native_chi.chi0s, aux, aux, gamma));
    err = std::max(err, max_diff(batch[0], native_chi.chi0s, aux, aux, gamma));
    if (!(err < 1e-11)) throw std::runtime_error("Polarizability LibRI Gamma mismatch");
    if (!rank) std::cout << "Gamma GW/Polarizability LibRI facade ranks=" << ranks
                         << " max_abs=" << err << std::endl;
}
#endif

} // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        check_common_errors(rank, ranks);
#if !GDLA_HAS_LIBRI_BACKEND
        check_disabled_backend(rank, ranks);
#else
        if (!has_libri_backend) throw std::runtime_error("has_libri_backend must be true when enabled");
        const Cell period{3, 2, 1};
        check_gamma_facades_and_env(rank, ranks);
        check_periodic_gw<double>(rank, ranks, period);
        check_periodic_gw<std::complex<double>>(rank, ranks, period);
        check_periodic_chi0<double>(rank, ranks, period);
        check_periodic_chi0<std::complex<double>>(rank, ranks, period);
        check_periodic_exx<double>(rank, ranks, {3, 1, 1});
        check_periodic_exx<std::complex<double>>(rank, ranks, {3, 1, 1});
#endif
    } catch (const std::exception& e) {
        std::cerr << "rank " << rank << ": " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}

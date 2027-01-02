#include <gdla/contractions.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using gdla::contractions::Basis;
using gdla::contractions::Cell;
using gdla::contractions::GW;
using gdla::contractions::Native;
using gdla::contractions::Polarizability;
using RI::Tensor;

namespace {

using Position = std::array<double, 3>;

double deterministic_val(int tag, int a, int b, size_t idx) {
    const double x = 0.37 * tag + 1.13 * (a + 1) + 0.71 * (b + 1) + 0.019 * static_cast<double>(idx + 1);
    return std::sin(x) * 0.4 + std::cos(x * 1.7) * 0.25;
}

std::map<int, Position> make_positions(int n, bool dummy) {
    std::map<int, Position> pos;
    for (int i = 0; i < n; ++i) {
        if (dummy) {
            pos[i] = {0.0, 0.0, 0.0};
        } else {
            const int ix = i % 3;
            const int iy = (i / 3) % 3;
            const int iz = i / 9;
            pos[i] = {ix * 2.1 + 0.1 * iz, iy * 2.2, iz * 2.3 + 0.05 * ix};
        }
    }
    return pos;
}

double dist2(const Position &a, const Position &b) {
    const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

// Populate fields on rank 0 only (LibGDLA distributes additively from all ranks).
void make_fields(int rank, int n, const Basis &ao, const Basis &aux,
                 const std::map<int, Position> &true_pos, double rcut2, int seed_offset,
                 Native &C, Native &W, Native &G0, Native &G1) {
    C.clear(); W.clear(); G0.clear(); G1.clear();
    if (rank != 0) return;
    const Cell zero{0, 0, 0};
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            // Sparse C with slight intentional asymmetry when a != b
            const double d2 = dist2(true_pos.at(a), true_pos.at(b));
            if (d2 <= rcut2 || (a == b)) {
                Tensor<double> t({aux.at(a), ao.at(a), ao.at(b)});
                const size_t sz = t.shape.get_shape_all();
                for (size_t k = 0; k < sz; ++k) t.ptr()[k] = deterministic_val(1 + seed_offset, a, b, k);
                C[a].emplace(std::make_pair(b, zero), std::move(t));
            }
            // Dense or mildly sparse W and G0, G1 (non-symmetric to catch any transpose bug!)
            if (((a * 7 + b * 11 + seed_offset) % 10) != 0 || a == b) {
                Tensor<double> tw({aux.at(a), aux.at(b)});
                const size_t sz = tw.shape.get_shape_all();
                for (size_t k = 0; k < sz; ++k) tw.ptr()[k] = deterministic_val(2 + seed_offset, a, b, k);
                W[a].emplace(std::make_pair(b, zero), std::move(tw));
            }
            {
                Tensor<double> tg0({ao.at(a), ao.at(b)});
                Tensor<double> tg1({ao.at(a), ao.at(b)});
                const size_t sz = tg0.shape.get_shape_all();
                for (size_t k = 0; k < sz; ++k) {
                    tg0.ptr()[k] = deterministic_val(3 + seed_offset, a, b, k);
                    tg1.ptr()[k] = deterministic_val(4 + seed_offset, a, b, k);
                }
                G0[a].emplace(std::make_pair(b, zero), std::move(tg0));
                G1[a].emplace(std::make_pair(b, zero), std::move(tg1));
            }
        }
    }
}

double max_diff_native(MPI_Comm comm, const Native &a, const Native &b) {
    auto flatten = [](const Native &m) {
        std::map<std::pair<int, int>, const Tensor<double> *> flat;
        for (const auto &row : m) {
            for (const auto &col : row.second) {
                if (!col.second.empty()) flat[{row.first, col.first.first}] = &col.second;
            }
        }
        return flat;
    };
    const auto fa = flatten(a), fb = flatten(b);
    // Error relative to max(1, max|a|): large systems accumulate O(1e2) entries.
    double local_scale = 1.0;
    for (const auto &kv : fa) {
        const auto &ta = *kv.second;
        for (size_t k = 0; k < ta.shape.get_shape_all(); ++k) local_scale = std::max(local_scale, std::abs(ta.ptr()[k]));
    }
    double local_err = 0.0;
    for (const auto &kv : fa) {
        auto it = fb.find(kv.first);
        const auto &ta = *kv.second;
        const size_t sz = ta.shape.get_shape_all();
        if (it == fb.end()) {
            for (size_t k = 0; k < sz; ++k) local_err = std::max(local_err, std::abs(ta.ptr()[k]));
        } else {
            const auto &tb = *it->second;
            if (ta.shape.size() != tb.shape.size() || !std::equal(ta.shape.begin(), ta.shape.end(), tb.shape.begin())) return 1e9;
            for (size_t k = 0; k < sz; ++k) local_err = std::max(local_err, std::abs(ta.ptr()[k] - tb.ptr()[k]));
        }
    }
    for (const auto &kv : fb) {
        if (fa.count(kv.first)) continue;
        const auto &tb = *kv.second;
        const size_t sz = tb.shape.get_shape_all();
        for (size_t k = 0; k < sz; ++k) local_err = std::max(local_err, std::abs(tb.ptr()[k]));
    }
    double global_err[2] = {0.0, 0.0}, local[2] = {local_err, local_scale};
    MPI_Allreduce(local, global_err, 2, MPI_DOUBLE, MPI_MAX, comm);
    return global_err[0] / global_err[1];
}

std::string sci(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3e", v);
    return buf;
}

void require_true(MPI_Comm comm, bool cond, const std::string &msg) {
    int ok = cond ? 1 : 0, all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if (!all_ok) {
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        if (rank == 0) std::cerr << "FAIL: " << msg << "\n";
        MPI_Abort(comm, 1);
    }
}

void run_case(MPI_Comm comm, bool use_gpu, const std::string &name,
              int n, const Basis &ao, const Basis &aux, double rcut2, int cluster_size) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const auto real_pos = make_positions(n, false);
    const auto dummy_pos = make_positions(n, true);
    const std::array<Position, 3> lattice{{{10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}, {0.0, 0.0, 10.0}}};
    const Cell period{1, 1, 1};

    Native C, W, G0, G1;
    make_fields(rank, n, ao, aux, real_pos, rcut2, 0, C, W, G0, G1);

    // Reference chi0 (cluster=0)
    Polarizability rpa_ref;
    rpa_ref.use_atom_pairs(ao, aux);
    rpa_ref.use_gpu(use_gpu);
    rpa_ref.use_superatom_clusters(0);
    rpa_ref.set_parallel(comm, real_pos, lattice, period);
    rpa_ref.set_Cs(C, 0.0);
    rpa_ref.set_Gs_pos(G0, 0.0);
    rpa_ref.set_Gs_neg(G1, 0.0);
    rpa_ref.cal_chi0s();
    const Native chi0_ref = rpa_ref.chi0s;

    // Reference GW single (cluster=0) for G0 and G1
    GW gw_ref;
    gw_ref.use_atom_pairs(ao, aux);
    gw_ref.use_gpu(use_gpu);
    gw_ref.use_superatom_clusters(0);
    gw_ref.set_parallel(comm, real_pos, lattice, period);
    gw_ref.set_Cs(C, 0.0);
    gw_ref.set_Ws(W, 0.0);
    gw_ref.set_Gs(G0, 0.0, "pos");
    gw_ref.set_Gs(G1, 0.0, "neg");
    gw_ref.cal_Sigmas({"", "", "pos"});
    Native sig0_ref = gw_ref.Sigmas;
    gw_ref.cal_Sigmas({"", "", "neg"});
    Native sig1_ref = gw_ref.Sigmas;

    // Test both real 3D coordinates (spatial RCB) and dummy {0,0,0} coordinates (C-sparsity graph)
    for (int coord_mode = 0; coord_mode < 2; ++coord_mode) {
        const auto &pos = (coord_mode == 0) ? real_pos : dummy_pos;
        const std::string tag = name + (coord_mode == 0 ? "_spatial" : "_dummy_graph");

        // 1. Polarizability chi0
        Polarizability rpa_sa;
        rpa_sa.use_atom_pairs(ao, aux);
        rpa_sa.use_gpu(use_gpu);
        rpa_sa.use_superatom_clusters(cluster_size);
        rpa_sa.set_parallel(comm, pos, lattice, period);
        rpa_sa.set_Cs(C, 0.0);
        rpa_sa.set_Gs_pos(G0, 0.0);
        rpa_sa.set_Gs_neg(G1, 0.0);
        rpa_sa.cal_chi0s();
        const double chi0_err = max_diff_native(comm, chi0_ref, rpa_sa.chi0s);
        require_true(comm, chi0_err < 1e-10, tag + " chi0 err=" + sci(chi0_err));

        // Second call reuses cache
        rpa_sa.cal_chi0s();
        const double chi0_err2 = max_diff_native(comm, chi0_ref, rpa_sa.chi0s);
        require_true(comm, chi0_err2 < 1e-10, tag + " chi0 cached err=" + sci(chi0_err2));

        const bool direct = use_gpu && cluster_size >= 2;
        require_true(comm, rpa_sa.try_cal_chi0s_local_upper() == direct, tag + " local chi0 dispatch");
        if (direct) {
            gdla::contractions::detail::Pair2D_Grid::Atoms atoms;
            for (const auto &kv : ao) atoms.push_back(kv.first);
            gdla::contractions::detail::Pair2D_Grid grid(comm, atoms);
            bool upper = true;
            for (const auto &[a, row] : rpa_sa.chi0s)
                for (const auto &entry : row) upper = upper && a <= entry.first.first;
            require_true(comm, upper, tag + " lower block in local upper result");
            Native got, expected;
            for (auto &kv : grid.distribute(rpa_sa.chi0s, 0.0))
                got[kv.first.first][{kv.first.second, Cell{}}] = std::move(kv.second);
            for (const auto &[a, row] : chi0_ref)
                for (const auto &entry : row)
                    if (a <= entry.first.first) expected[a].insert(entry);
            require_true(comm, max_diff_native(comm, expected, got) < 1e-10, tag + " local upper values");
        }

        // 2. GW single + paired
        GW gw_sa;
        gw_sa.use_atom_pairs(ao, aux);
        gw_sa.use_gpu(use_gpu);
        gw_sa.use_superatom_clusters(cluster_size);
        gw_sa.set_parallel(comm, pos, lattice, period);
        gw_sa.set_Cs(C, 0.0);
        gw_sa.set_Ws(W, 0.0);
        gw_sa.set_Gs(G0, 0.0, "pos");
        gw_sa.set_Gs(G1, 0.0, "neg");

        gw_sa.cal_Sigmas({"", "", "pos"});
        const double gw0_err = max_diff_native(comm, sig0_ref, gw_sa.Sigmas);
        require_true(comm, gw0_err < 1e-10, tag + " GW single pos err=" + sci(gw0_err));

        gw_sa.cal_Sigmas({"", "", "neg"});
        const double gw1_err = max_diff_native(comm, sig1_ref, gw_sa.Sigmas);
        require_true(comm, gw1_err < 1e-10, tag + " GW single neg err=" + sci(gw1_err));

        auto axes = gw_sa.superatom_w_axes();
        require_true(comm, !axes.empty() == direct, tag + " local W dispatch");
        if (direct) {
            Native local_w;
            for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
                if (axes.at(a)[0] + axes.at(b)[1] != rank || ((a * 7 + b * 11) % 10 == 0 && a != b)) continue;
                Tensor<double> tile({aux.at(a), aux.at(b)});
                for (size_t k = 0; k < tile.shape.get_shape_all(); ++k)
                    tile.ptr()[k] = deterministic_val(2, a, b, k);
                local_w[a][{b, Cell{}}] = std::move(tile);
            }
            gw_sa.set_local_superatom_Ws(local_w, 0.0);
            gw_sa.cal_Sigmas({"", "", "pos"});
            require_true(comm, max_diff_native(comm, sig0_ref, gw_sa.Sigmas) < 1e-10, tag + " local W values");
        }
        if (gw_sa.can_try_Sigmas_pair()) {
            std::array<Native, 2> pair_out;
            const bool ran = gw_sa.try_cal_Sigmas_pair("", "", {"pos", "neg"}, pair_out);
            require_true(comm, ran, tag + " try_cal_Sigmas_pair unexpectedly returned false");
            const double p0_err = max_diff_native(comm, sig0_ref, pair_out[0]);
            const double p1_err = max_diff_native(comm, sig1_ref, pair_out[1]);
            require_true(comm, p0_err < 1e-10 && p1_err < 1e-10,
                         tag + " GW pair err=(" + sci(p0_err) + "," + sci(p1_err) + ")");
        }

        // 3. Cache invalidation on set_Cs / free_Cs
        if (coord_mode == 0) {
            Native C2, W2, G20, G21;
            make_fields(rank, n, ao, aux, real_pos, rcut2 * 0.85, 17, C2, W2, G20, G21);
            rpa_ref.set_Cs(C2, 0.0);
            rpa_ref.cal_chi0s();
            rpa_sa.set_Cs(C2, 0.0);
            rpa_sa.cal_chi0s();
            const double inv_chi_err = max_diff_native(comm, rpa_ref.chi0s, rpa_sa.chi0s);
            require_true(comm, inv_chi_err < 1e-10, tag + " chi0 cache invalidation err=" + sci(inv_chi_err));

            gw_ref.set_Cs(C2, 0.0);
            gw_ref.cal_Sigmas({"", "", "pos"});
            gw_sa.free_Cs();
            gw_sa.set_Cs(C2, 0.0);
            gw_sa.cal_Sigmas({"", "", "pos"});
            const double inv_gw_err = max_diff_native(comm, gw_ref.Sigmas, gw_sa.Sigmas);
            require_true(comm, inv_gw_err < 1e-10, tag + " GW cache invalidation err=" + sci(inv_gw_err));
        }
    }
    if (rank == 0) {
        std::printf("PASS case=%s gpu=%d n=%d cluster=%d\n", name.c_str(), int(use_gpu), n, cluster_size);
    }
}

double random_val(int tag, int a, int b, size_t k) { // splitmix64, full rank
    std::uint64_t x = (std::uint64_t(tag) << 52) ^ (std::uint64_t(a) << 40) ^ (std::uint64_t(b) << 28) ^ k;
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return double((x ^ (x >> 31)) >> 11) / 9007199254740992.0 - 0.5;
}

// GDLA_SIGMA_FAR_RANK against the contraction of the full W. The far blocks are A_I d A_J^T with two
// columns in A, so two functions per atom are exact, one is not, and a full basis is exact for any W.
void run_far_w_case(MPI_Comm comm, const std::string &name, int n, const Basis &ao, const Basis &aux,
                    double rcut2, int cluster_size) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const auto pos = make_positions(n, false);
    const Cell zero{0, 0, 0};
    Native C, W[3], G[2]; // two W with the same far space, one without
    int n_far = 0;
    for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
        const bool near = a == b || dist2(pos.at(a), pos.at(b)) <= rcut2;
        n_far += !near;
        if (rank != 0) continue;
        const auto random = [&](const RI::Shape_Vector &shape, int tag) {
            Tensor<double> t(shape);
            for (size_t k = 0; k < t.shape.get_shape_all(); ++k) t.ptr()[k] = random_val(tag, a, b, k);
            return t;
        };
        if (near) C[a][{b, zero}] = random({aux.at(a), ao.at(a), ao.at(b)}, 1);
        for (int s = 0; s < 2; ++s) G[s][a][{b, zero}] = random({ao.at(a), ao.at(b)}, 2 + s);
        for (int i = 0; i < 3; ++i) {
            auto t = random({aux.at(a), aux.at(b)}, 4 + i);
            for (size_t k = 0; !near && i < 2 && k < aux.at(a); ++k)
                for (size_t l = 0; l < aux.at(b); ++l)
                    t.ptr()[k * aux.at(b) + l] = random_val(9, a, 0, k) * random_val(9, b, 0, l) +
                                                 (i ? -0.3 : 0.7) * random_val(9, a, 1, k) * random_val(9, b, 1, l);
            W[i][a][{b, zero}] = std::move(t);
        }
    }
    require_true(comm, n_far > 0, name + " has no far pairs");

    GW gw;
    gw.use_atom_pairs(ao, aux);
    gw.use_gpu(true);
    gw.use_superatom_clusters(cluster_size);
    gw.set_parallel(comm, pos, {{{99.0, 0.0, 0.0}, {0.0, 99.0, 0.0}, {0.0, 0.0, 99.0}}}, {1, 1, 1});
    gw.set_Cs(C, 0.0);
    gw.set_Gs(G[0], 0.0, "pos");
    gw.set_Gs(G[1], 0.0, "neg");
    const auto sigma = [&](int w, const char *far_rank) {
        if (far_rank) setenv("GDLA_SIGMA_FAR_RANK", far_rank, 1);
        else unsetenv("GDLA_SIGMA_FAR_RANK");
        gw.set_Ws(W[w], 0.0);
        std::array<Native, 2> pair;
        require_true(comm, gw.try_cal_Sigmas_pair("", "", {"pos", "neg"}, pair), name + " pair declined");
        gw.cal_Sigmas({"", "", "neg"});
        return std::array<Native, 3>{pair[0], pair[1], gw.Sigmas};
    };
    const auto error = [&](const std::array<Native, 3> &x, const std::array<Native, 3> &y) {
        double e = 0;
        for (int i = 0; i < 3; ++i) e = std::max(e, max_diff_native(comm, x[i], y[i]));
        return e;
    };
    const auto ref0 = sigma(0, nullptr), ref1 = sigma(1, nullptr), ref2 = sigma(2, nullptr);
    const double exact = error(ref0, sigma(0, "2")), reused = error(ref1, sigma(1, "2"));
    int q_rank = 0;
    std::vector<std::pair<int, int>> q_near;
    std::map<int, std::vector<double>> q_basis;
    require_true(comm, gw.superatom_far_w_query(q_rank, q_near, q_basis) && q_rank == 2,
                 name + " superatom_far_w_query failed");
    std::set<std::pair<int, int>> near_set(q_near.begin(), q_near.end());
    const auto axes = gw.superatom_w_axes();
    Native w_near_loc, w_far_loc;
    for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
        const size_t ua = aux.at(a), ub = aux.at(b);
        std::vector<double> blk(ua * ub, 0.0);
        if (rank == 0) std::copy_n(W[1].at(a).at({b, zero}).ptr(), ua * ub, blk.data());
        MPI_Bcast(blk.data(), static_cast<int>(ua * ub), MPI_DOUBLE, 0, comm);
        if (axes.at(a)[0] + axes.at(b)[1] != rank) continue;
        if (near_set.count({a, b})) {
            Tensor<double> tn({ua, ub});
            std::copy_n(blk.data(), ua * ub, tn.ptr());
            w_near_loc[a][{b, zero}] = std::move(tn);
        }
        const size_t ka = std::min<size_t>(ua, static_cast<size_t>(q_rank));
        const size_t kb = std::min<size_t>(ub, static_cast<size_t>(q_rank));
        const auto &qa = q_basis.at(a), &qb = q_basis.at(b);
        std::vector<double> tmp(ka * ub, 0.0);
        for (size_t i = 0; i < ka; ++i)
            for (size_t u = 0; u < ua; ++u)
                for (size_t v = 0; v < ub; ++v)
                    tmp[i * ub + v] += qa[u * ka + i] * blk[u * ub + v];
        Tensor<double> tf({ka, kb});
        std::fill_n(tf.ptr(), ka * kb, 0.0);
        for (size_t i = 0; i < ka; ++i)
            for (size_t v = 0; v < ub; ++v)
                for (size_t j = 0; j < kb; ++j)
                    tf.ptr()[i * kb + j] += tmp[i * ub + v] * qb[v * kb + j];
        w_far_loc[a][{b, zero}] = std::move(tf);
    }
    gw.set_local_superatom_Ws_split(w_near_loc, w_far_loc, q_rank, 0.0);
    std::array<Native, 2> split_pair;
    require_true(comm, gw.try_cal_Sigmas_pair("", "", {"pos", "neg"}, split_pair), name + " split pair declined");
    const double split_err = std::max(max_diff_native(comm, ref1[0], split_pair[0]),
                                      max_diff_native(comm, ref1[1], split_pair[1]));
    const double cut = error(ref0, sigma(0, "1")), full = error(ref2, sigma(2, "999"));
    unsetenv("GDLA_SIGMA_FAR_RANK");
    require_true(comm, exact < 1e-10, name + " far rank 2 err=" + sci(exact));
    require_true(comm, reused < 1e-10, name + " far rank 2, second W err=" + sci(reused));
    require_true(comm, split_err < 1e-10, name + " split W err=" + sci(split_err));
    require_true(comm, cut > 1e-6, name + " far rank 1 should not be exact, err=" + sci(cut));
    require_true(comm, full < 1e-10, name + " full far rank err=" + sci(full));
    if (rank == 0)
        std::printf("PASS case=%s far pairs=%d/%d err=%.1e %.1e %.1e split=%.1e, rank 1 err=%.1e\n", name.c_str(),
                    n_far, n * n, exact, reused, full, split_err, cut);
}

void test_api_and_env(MPI_Comm comm, bool use_gpu) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const int n = 6;
    Basis ao, aux;
    for (int i = 0; i < n; ++i) { ao[i] = 3; aux[i] = 7; }
    const auto pos = make_positions(n, false);
    const std::array<Position, 3> lattice{{{10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}, {0.0, 0.0, 10.0}}};
    const Cell period{1, 1, 1};

    // Negative size throws
    bool threw_neg = false;
    try {
        GW gw;
        gw.use_superatom_clusters(-2);
    } catch (const std::invalid_argument &) {
        threw_neg = true;
    }
    require_true(comm, threw_neg, "GW negative cluster size must throw");

    // Env var pickup and explicit override
    setenv("GDLA_SUPERATOM_CLUSTER", "3", 1);
    {
        Polarizability rpa;
        rpa.use_atom_pairs(ao, aux);
        rpa.use_gpu(use_gpu);
        rpa.set_parallel(comm, pos, lattice, period);
        require_true(comm, rpa.superatom_cluster_size() == 3, "RPA should pick up GDLA_SUPERATOM_CLUSTER=3");

        bool threw_after = false;
        try { rpa.use_superatom_clusters(4); } catch (const std::logic_error &) { threw_after = true; }
        require_true(comm, threw_after, "RPA use_superatom_clusters after set_parallel must throw");
    }
    {
        GW gw;
        gw.use_atom_pairs(ao, aux);
        gw.use_gpu(use_gpu);
        gw.use_superatom_clusters(0); // explicit opt-out overrides env
        gw.set_parallel(comm, pos, lattice, period);
        require_true(comm, gw.superatom_cluster_size() == 0, "Explicit use_superatom_clusters(0) must override env");
    }
    unsetenv("GDLA_SUPERATOM_CLUSTER");
    if (rank == 0) std::printf("PASS case=api_and_env gpu=%d\n", int(use_gpu));
}

} // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    bool use_gpu = false;
    int repro_n = 0, repro_cluster = 0;
    double repro_rcut2 = 0.0;
    size_t repro_ao[2] = {4, 5}, repro_aux[2] = {9, 11};
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--gpu") use_gpu = true;
        // --case N CLUSTER RCUT2: one two-species case only (B/N-like basis widths).
        if (std::string(argv[i]) == "--case" && i + 3 < argc) {
            repro_n = std::atoi(argv[i + 1]);
            repro_cluster = std::atoi(argv[i + 2]);
            repro_rcut2 = std::atof(argv[i + 3]);
            i += 3;
        }
        // --widths AO0 AUX0 AO1 AUX1: basis widths of the two alternating species.
        if (std::string(argv[i]) == "--widths" && i + 4 < argc) {
            repro_ao[0] = std::atoi(argv[i + 1]); repro_aux[0] = std::atoi(argv[i + 2]);
            repro_ao[1] = std::atoi(argv[i + 3]); repro_aux[1] = std::atoi(argv[i + 4]);
            i += 4;
        }
    }
    if (repro_n > 0) {
        Basis ao, aux;
        for (int i = 0; i < repro_n; ++i) { ao[i] = repro_ao[i % 2]; aux[i] = repro_aux[i % 2]; }
        run_case(MPI_COMM_WORLD, use_gpu, "two_species", repro_n, ao, aux, repro_rcut2, repro_cluster);
        MPI_Finalize();
        return 0;
    }

    test_api_and_env(MPI_COMM_WORLD, use_gpu);

    // Complete 88-wide panels, uneven auxiliary splits, and a tail
    // cluster exercising the generic path in the same contraction.
    if (use_gpu) {
        Basis ao, aux;
        for (int i = 0; i < 7; ++i) { ao[i] = 22; aux[i] = 9 + i % 2; }
        run_case(MPI_COMM_WORLD, true, "full_panel_n7_c4", 7, ao, aux, 1000.0, 4);
        // Sparse, non-identity q maps in an otherwise 88-column panel.
        ao[7] = 22;
        aux[7] = 10;
        run_case(MPI_COMM_WORLD, true, "partial_panel_n8_c4", 8, ao, aux, 5.5, 4);
    }

    // Balanced cyclic AO totals on a 2x2 grid exercise both local-K
    // contractions against the unclustered reference for both signs.
    if (use_gpu) {
        Basis ao, aux;
        for (int i = 0; i < 16; ++i) { ao[i] = 4; aux[i] = 12; }
        run_case(MPI_COMM_WORLD, true, "local_k_n16_c4", 16, ao, aux, 10.5, 4);
    }

    // Case 1: Uniform sparse system (N=14, non-divisible by cluster=4)
    {
        Basis ao, aux;
        for (int i = 0; i < 14; ++i) { ao[i] = 4; aux[i] = 9; }
        run_case(MPI_COMM_WORLD, use_gpu, "uniform_n14_c4", 14, ao, aux, 10.5, 4);
    }

    // Case 2: Heterogeneous multi-species system (N=11, varying ao & aux, cluster=3)
    {
        Basis ao, aux;
        const size_t ao_choices[3] = {3, 5, 7};
        const size_t aux_choices[3] = {7, 11, 15};
        for (int i = 0; i < 11; ++i) {
            ao[i] = ao_choices[i % 3];
            aux[i] = aux_choices[(i + 1) % 3];
        }
        run_case(MPI_COMM_WORLD, use_gpu, "hetero_n11_c3", 11, ao, aux, 11.0, 3);
    }

    // Far blocks of W in a few functions per atom: 88-wide panels, local K, mixed widths, windows, host C.
    if (use_gpu) {
        Basis ao, aux;
        for (int i = 0; i < 18; ++i) { ao[i] = 22; aux[i] = 25 + i % 2; }
        run_far_w_case(MPI_COMM_WORLD, "far_w_n18_c4", 18, ao, aux, 5.5, 4);
        ao.clear(); aux.clear();
        for (int i = 0; i < 32; ++i) { ao[i] = 4; aux[i] = 24; }
        run_far_w_case(MPI_COMM_WORLD, "far_w_local_k_n32_c4", 32, ao, aux, 5.5, 4);
        ao.clear(); aux.clear();
        for (int i = 0; i < 23; ++i) { ao[i] = 3 + 2 * (i % 3); aux[i] = 7 + 4 * ((i + 1) % 3); }
        run_far_w_case(MPI_COMM_WORLD, "far_w_n23_c3", 23, ao, aux, 5.5, 3);
        setenv("GDLA_SUPERATOM_WINDOWS", "3", 1);
        setenv("GDLA_SUPERATOM_HOST_C", "1", 1);
        run_far_w_case(MPI_COMM_WORLD, "far_w_windows_host_c_n23_c3", 23, ao, aux, 5.5, 3);
        unsetenv("GDLA_SUPERATOM_WINDOWS");
        unsetenv("GDLA_SUPERATOM_HOST_C");
    }

    // Column windows and C streamed from the host. Both follow from the device memory otherwise.
    if (use_gpu) {
        Basis ao, aux;
        for (int i = 0; i < 16; ++i) { ao[i] = 4; aux[i] = 12; }
        setenv("GDLA_SUPERATOM_WINDOWS", "3", 1);
        run_case(MPI_COMM_WORLD, true, "windows_n16_c2", 16, ao, aux, 10.5, 2);
        ao.clear(); aux.clear();
        for (int i = 0; i < 11; ++i) { ao[i] = 3 + 2 * (i % 3); aux[i] = 7 + 4 * ((i + 1) % 3); }
        setenv("GDLA_SUPERATOM_WINDOWS", "99", 1);
        setenv("GDLA_SUPERATOM_HOST_C", "1", 1);
        run_case(MPI_COMM_WORLD, true, "windows_host_c_n11_c3", 11, ao, aux, 11.0, 3);
        unsetenv("GDLA_SUPERATOM_WINDOWS");
        unsetenv("GDLA_SUPERATOM_HOST_C");
    }

    // Case 2b: Multi-tau batched chi0 (B=3) matches single cal_chi0s to < 1e-12
    {
        Basis ao, aux;
        for (int i = 0; i < 12; ++i) { ao[i] = 4; aux[i] = 9; }
        std::map<int, Position> pos;
        for (int i = 0; i < 12; ++i)
            pos[i] = {static_cast<double>((i % 3) * 3.0), static_cast<double>(((i / 3) % 2) * 3.0), static_cast<double>((i / 6) * 3.0)};
        std::array<Position, 3> lattice = {Position{9.0, 0.0, 0.0}, Position{0.0, 6.0, 0.0}, Position{0.0, 0.0, 6.0}};
        Cell period{1, 1, 1};

        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        auto make_local_c = [&](double scale) {
            Native C;
            for (int a = rank; a < 12; a += nprocs) {
                for (int b = 0; b < 12; ++b) {
                    if ((a + b) % 3 == 0 || a == b) {
                        Tensor<double> t({aux[a], ao[a], ao[b]});
                        for (size_t k = 0; k < t.shape.get_shape_all(); ++k)
                            t.ptr()[k] = scale * std::sin(0.17 * (a * 31 + b * 17 + k + 1));
                        C[a][{b, {0, 0, 0}}] = std::move(t);
                    }
                }
            }
            return C;
        };
        auto make_local_g = [&](double shift) {
            Native G;
            for (int a = rank; a < 12; a += nprocs) {
                for (int b = 0; b < 12; ++b) {
                    Tensor<double> t({ao[a], ao[b]});
                    for (size_t k = 0; k < t.shape.get_shape_all(); ++k)
                        t.ptr()[k] = std::cos(shift + 0.13 * (a * 19 + b * 23 + k + 1));
                    G[a][{b, {0, 0, 0}}] = std::move(t);
                }
            }
            return G;
        };

        Native C_loc = make_local_c(0.5);
        Polarizability rpa_ref, rpa_bat;
        rpa_ref.use_atom_pairs(ao, aux); rpa_ref.use_gpu(use_gpu); rpa_ref.use_superatom_clusters(0);
        rpa_ref.set_parallel(MPI_COMM_WORLD, pos, lattice, period); rpa_ref.set_Cs(C_loc, 0.0);
        rpa_bat.use_atom_pairs(ao, aux); rpa_bat.use_gpu(use_gpu); rpa_bat.use_superatom_clusters(4);
        rpa_bat.set_parallel(MPI_COMM_WORLD, pos, lattice, period); rpa_bat.set_Cs(C_loc, 0.0);

        std::vector<std::array<std::string, 3>> sfxs;
        std::vector<Native> refs;
        for (int t = 0; t < 3; ++t) {
            std::string sp = "p" + std::to_string(t);
            std::string sn = "n" + std::to_string(t);
            Native Gp = make_local_g(0.3 * t + 0.1);
            Native Gn = make_local_g(0.7 * t + 0.5);
            rpa_ref.set_Gs_pos(Gp, 0.0, sp); rpa_ref.set_Gs_neg(Gn, 0.0, sn);
            rpa_bat.set_Gs_pos(Gp, 0.0, sp); rpa_bat.set_Gs_neg(Gn, 0.0, sn);
            rpa_ref.cal_chi0s({"", sp, sn});
            refs.push_back(rpa_ref.chi0s);
            sfxs.push_back({"", sp, sn});
        }
        auto outs = rpa_bat.cal_chi0s_batch(sfxs);
        require_true(MPI_COMM_WORLD, outs.size() == 3, "cal_chi0s_batch output count mismatch");
        double max_err = 0.0;
        for (int t = 0; t < 3; ++t) max_err = std::max(max_err, max_diff_native(MPI_COMM_WORLD, refs[t], outs[t]));
        if (rank == 0) std::printf("PASS case=chi0_batch_b3_n12_c4 gpu=%d max_err=%.2e\n", int(use_gpu), max_err);
        require_true(MPI_COMM_WORLD, max_err < 1e-12, "cal_chi0s_batch error exceeded 1e-12");
    }

    // Case 2c: Symmetric G+ / G- (exercises CHI0 upper_only=true triangle optimization & DCU mirror)
    {
        int nprocs = 1; MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        Basis ao, aux;
        for (int i = 0; i < 16; ++i) { ao[i] = 3 + (i % 3); aux[i] = 6 + (i % 4); }
        std::map<int, Position> pos;
        for (int i = 0; i < 16; ++i) pos[i] = {double(i % 4) * 2.1, double((i / 4) % 4) * 2.1, 0.0};
        const std::array<Position, 3> lattice = {Position{8.4, 0, 0}, Position{0, 8.4, 0}, Position{0, 0, 8.4}};
        const std::array<int, 3> period = {1, 1, 1};

        Native C_loc, Gp_loc, Gn_loc;
        for (int a = rank; a < 16; a += nprocs) {
            for (int b = 0; b < 16; ++b) {
                if (a == b || ((a + b) % 2 == 0)) {
                    Tensor<double> tc_t({aux[a], ao[a], ao[b]});
                    for (size_t k = 0; k < tc_t.shape.get_shape_all(); ++k)
                        tc_t.ptr()[k] = 0.2 * std::sin(0.5 + 0.17 * (a * 31 + b * 17 + k + 1));
                    C_loc[a][{b, {0, 0, 0}}] = std::move(tc_t);
                }
                Tensor<double> tp({ao[a], ao[b]}), tn({ao[a], ao[b]});
                const int lo = std::min(a, b), hi = std::max(a, b);
                for (size_t r = 0; r < ao[a]; ++r) {
                    for (size_t c = 0; c < ao[b]; ++c) {
                        const size_t r_can = (a < b || (a == b && r <= c)) ? r : c;
                        const size_t c_can = (a < b || (a == b && r <= c)) ? c : r;
                        tp.ptr()[r * ao[b] + c] = 0.2 * std::cos(0.3 + 0.11 * (lo * 29 + hi * 13 + r_can * 7 + c_can + 1));
                        tn.ptr()[r * ao[b] + c] = 0.2 * std::sin(0.7 + 0.09 * (lo * 23 + hi * 19 + r_can * 5 + c_can + 1));
                    }
                }
                Gp_loc[a][{b, {0, 0, 0}}] = std::move(tp);
                Gn_loc[a][{b, {0, 0, 0}}] = std::move(tn);
            }
        }
        Polarizability rpa_ref, rpa_sa;
        rpa_ref.use_atom_pairs(ao, aux); rpa_ref.use_gpu(use_gpu); rpa_ref.use_superatom_clusters(0);
        rpa_ref.set_parallel(MPI_COMM_WORLD, pos, lattice, period); rpa_ref.set_Cs(C_loc, 0.0);
        rpa_ref.set_Gs_pos(Gp_loc, 0.0); rpa_ref.set_Gs_neg(Gn_loc, 0.0);
        rpa_ref.cal_chi0s();

        rpa_sa.use_atom_pairs(ao, aux); rpa_sa.use_gpu(use_gpu); rpa_sa.use_superatom_clusters(4);
        rpa_sa.set_parallel(MPI_COMM_WORLD, pos, lattice, period); rpa_sa.set_Cs(C_loc, 0.0);
        rpa_sa.set_Gs_pos(Gp_loc, 0.0); rpa_sa.set_Gs_neg(Gn_loc, 0.0);
        rpa_sa.cal_chi0s();

        const double err = max_diff_native(MPI_COMM_WORLD, rpa_ref.chi0s, rpa_sa.chi0s);
        if (rank == 0) std::printf("PASS case=chi0_sym_n16_c4 gpu=%d max_err=%.2e\n", int(use_gpu), err);
        require_true(MPI_COMM_WORLD, err < 1e-12, "chi0_sym_n16_c4 error exceeded 1e-12");
    }

    // Case 3: Small edge case where cluster_size > N / nr (tests effective clamping)
    {
        Basis ao, aux;
        for (int i = 0; i < 5; ++i) { ao[i] = 3 + (i % 2); aux[i] = 6 + (i % 3); }
        run_case(MPI_COMM_WORLD, use_gpu, "small_clamp_n5_c16", 5, ao, aux, 12.0, 16);
    }

    // Case 4: 8 atoms x 22 AO per cluster: chi0 direct cuts K = 22 x 176 into two equal k-slabs
    // that accumulate into one C; they must not share a batched GEMM call.
    {
        Basis ao, aux;
        for (int i = 0; i < 16; ++i) { ao[i] = 22; aux[i] = 9 + 2 * (i % 2); }
        run_case(MPI_COMM_WORLD, use_gpu, "slabs_n16_c8", 16, ao, aux, 1e4, 8);
    }

    // Case 5: column atoms wider than 128 AO take the unbatched chi0 direct kernel.
    {
        Basis ao, aux;
        for (int i = 0; i < 6; ++i) { ao[i] = (i % 2) ? 6 : 130; aux[i] = 7 + (i % 3); }
        run_case(MPI_COMM_WORLD, use_gpu, "wide_atom_n6_c2", 6, ao, aux, 1e4, 2);
    }

    // Case 6: Shared SuperAtomCache handoff from Polarizability -> GW (skips GW set_Cs)
    if (use_gpu) {
        int nprocs = 1; MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        const int n = 12;
        Basis ao, aux;
        std::map<int, Position> pos;
        for (int i = 0; i < n; ++i) {
            ao[i] = 3 + (i % 2);
            aux[i] = 6 + (i % 3);
            pos[i] = {double(i % 4) * 2.2, double(i / 4) * 2.2, 0.0};
        }
        const std::array<Position, 3> lattice = {Position{8.8, 0, 0}, Position{0, 6.6, 0}, Position{0, 0, 8.8}};
        const std::array<int, 3> period = {1, 1, 1};
        Native C_loc, W_loc, Gp_loc, Gn_loc;
        for (int a = rank; a < n; a += nprocs) {
            for (int b = 0; b < n; ++b) {
                if (a == b || ((a + b) % 3 == 0)) {
                    Tensor<double> tc({aux[a], ao[a], ao[b]});
                    for (size_t k = 0; k < tc.shape.get_shape_all(); ++k)
                        tc.ptr()[k] = 0.15 * std::sin(0.2 + 0.19 * (a * 17 + b * 23 + k + 1));
                    C_loc[a][{b, {0, 0, 0}}] = std::move(tc);
                }
                Tensor<double> tw({aux[a], aux[b]});
                for (size_t k = 0; k < tw.shape.get_shape_all(); ++k)
                    tw.ptr()[k] = 0.12 * std::cos(0.4 + 0.13 * (a * 31 + b * 11 + k + 1));
                W_loc[a][{b, {0, 0, 0}}] = std::move(tw);
                Tensor<double> tp({ao[a], ao[b]}), tn({ao[a], ao[b]});
                for (size_t k = 0; k < tp.shape.get_shape_all(); ++k) {
                    tp.ptr()[k] = 0.2 * std::sin(0.3 + 0.07 * (a * 13 + b * 29 + k + 1));
                    tn.ptr()[k] = 0.2 * std::cos(0.6 + 0.11 * (a * 19 + b * 7 + k + 1));
                }
                Gp_loc[a][{b, {0, 0, 0}}] = std::move(tp);
                Gn_loc[a][{b, {0, 0, 0}}] = std::move(tn);
            }
        }
        Polarizability rpa;
        rpa.use_atom_pairs(ao, aux); rpa.use_gpu(true); rpa.use_superatom_clusters(4);
        rpa.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
        rpa.set_Cs(C_loc, 0.0);
        require_true(MPI_COMM_WORLD, rpa.has_superatom_cache(), "expected eager superatom cache on Polarizability");
        rpa.set_Gs_pos(Gp_loc, 0.0); rpa.set_Gs_neg(Gn_loc, 0.0);
        require_true(MPI_COMM_WORLD, rpa.try_cal_chi0s_local_upper(), "expected local upper chi0");
        auto shared_cache = rpa.take_superatom_cache();
        require_true(MPI_COMM_WORLD, bool(shared_cache), "take_superatom_cache returned empty");

        GW gw_ref, gw_shared;
        gw_ref.use_atom_pairs(ao, aux); gw_ref.use_gpu(true); gw_ref.use_superatom_clusters(4);
        gw_ref.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
        gw_ref.set_Cs(C_loc, 0.0);
        gw_ref.set_Ws(W_loc, 0.0);
        gw_ref.set_Gs_pair(Gp_loc, Gn_loc, 0.0, {"p", "n"});
        std::array<Native, 2> ref_out;
        require_true(MPI_COMM_WORLD, gw_ref.try_cal_Sigmas_pair("", "", {"p", "n"}, ref_out), "gw_ref pair failed");

        gw_shared.use_atom_pairs(ao, aux); gw_shared.use_gpu(true); gw_shared.use_superatom_clusters(4);
        gw_shared.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
        require_true(MPI_COMM_WORLD, gw_shared.adopt_superatom_cache(std::move(shared_cache)),
                     "adopt_superatom_cache failed");
        require_true(MPI_COMM_WORLD, gw_shared.superatom_w_axes() == gw_ref.superatom_w_axes(),
                     "shared superatom_w_axes mismatch");
        std::vector<std::uint8_t> adj_shared, adj_ref;
        require_true(MPI_COMM_WORLD, gw_shared.superatom_c_adjacency(n, adj_shared) &&
                                     gw_ref.superatom_c_adjacency(n, adj_ref) &&
                                     adj_shared == adj_ref,
                     "shared superatom_c_adjacency mismatch");
        gw_shared.set_Ws(W_loc, 0.0);
        gw_shared.set_Gs_pair(Gp_loc, Gn_loc, 0.0, {"p", "n"});
        std::array<Native, 2> shared_out;
        require_true(MPI_COMM_WORLD, gw_shared.try_cal_Sigmas_pair("", "", {"p", "n"}, shared_out),
                     "gw_shared pair failed");
        const double err = std::max(max_diff_native(MPI_COMM_WORLD, ref_out[0], shared_out[0]),
                                    max_diff_native(MPI_COMM_WORLD, ref_out[1], shared_out[1]));
        if (rank == 0) std::printf("PASS case=shared_superatom_cache_n12_c4 max_err=%.2e\n", err);
        require_true(MPI_COMM_WORLD, err < 1e-13, "shared_superatom_cache error exceeded 1e-13");
    }

    // Case 7: Full-VRAM GPU-Direct Sparse-U chi0 shrink & Wc unfold (dense + FarW split, sym + non-sym)
    if (use_gpu) {
        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        int dims[2] = {0, 0};
        MPI_Dims_create(nprocs, 2, dims);
        const int nr = dims[0], nc = dims[1];
        const int myrow = rank / nc, mycol = rank % nc;

        const int n = 16;
        Basis ao, aux;
        std::map<int, Position> pos;
        std::map<int, std::pair<int, int>> atom_large_range;
        int n_large = 0;
        for (int i = 0; i < n; ++i) {
            ao[i] = 3 + (i % 3);
            aux[i] = 6 + (i % 4);
            pos[i] = {double(i % 4) * 2.3, double(i / 4) * 2.3, 0.0};
            atom_large_range[i] = {n_large, static_cast<int>(aux[i])};
            n_large += static_cast<int>(aux[i]);
        }
        const int n_small = n_large - 23; // non-multiple of mb=5
        const int mb = 5, nb = 5;
        auto numroc = [](int N, int B, int ip, int np) {
            const int nbk = N / B;
            int loc = (nbk / np) * B;
            const int rem = nbk % np;
            if (ip < rem) loc += B;
            else if (ip == rem) loc += N % B;
            return loc;
        };
        const int m_s_loc = numroc(n_small, mb, myrow, nr);
        const int n_s_loc = numroc(n_small, nb, mycol, nc);
        const int n_l_loc = numroc(n_large, nb, mycol, nc);
        const auto g_row = [&](int lr) { return (lr / mb) * (nr * mb) + myrow * mb + (lr % mb); };
        const auto g_col = [&](int lc) { return (lc / nb) * (nc * nb) + mycol * nb + (lc % nb); };

        // Build global sparse U (n_small x n_large, ~22% block density) and its local BLACS CSC.
        std::vector<double> U_glo(size_t(n_small) * n_large, 0.0);
        for (int j = 0; j < n; ++j) {
            const int j0 = atom_large_range[j].first, uj = atom_large_range[j].second;
            for (int r = 0; r < n_small; ++r) {
                const int r_grp = (r * n) / n_small;
                if (dist2(pos[r_grp], pos[j]) <= 7.0 || r_grp == j) {
                    for (int v = 0; v < uj; ++v) {
                        U_glo[size_t(r) * n_large + j0 + v] =
                            0.18 * std::sin(0.31 * (r + 1) + 0.17 * (j0 + v + 1));
                    }
                }
            }
        }
        std::vector<std::size_t> u_col_ptr(n_l_loc + 1, 0);
        std::vector<int> u_row_idx;
        std::vector<double> u_vals;
        for (int lc = 0; lc < n_l_loc; ++lc) {
            const int gl = g_col(lc);
            for (int lr = 0; lr < m_s_loc; ++lr) {
                const int gs = g_row(lr);
                const double val = U_glo[size_t(gs) * n_large + gl];
                if (val != 0.0) {
                    u_row_idx.push_back(lr);
                    u_vals.push_back(val);
                }
            }
            u_col_ptr[lc + 1] = u_vals.size();
        }
        gdla::contractions::detail::Pair2D::SparseUInput u_in;
        u_in.n_small = n_small; u_in.n_large = n_large;
        u_in.mb = mb; u_in.nb = nb;
        u_in.m_loc = m_s_loc; u_in.n_loc = n_l_loc;
        u_in.nprows = nr; u_in.npcols = nc;
        u_in.myprow = myrow; u_in.mypcol = mycol;
        u_in.atom_large_range = atom_large_range;
        u_in.col_ptr = u_col_ptr.data();
        u_in.row_idx = u_row_idx.data();
        u_in.values = u_vals.data();

        const std::array<Position, 3> lattice = {Position{9.2, 0, 0}, Position{0, 9.2, 0}, Position{0, 0, 9.2}};
        const Cell period{1, 1, 1};
        Native C_loc, Gp_sym, Gn_sym, Gp_asym, Gn_asym;
        for (int a = rank; a < n; a += nprocs) {
            for (int b = 0; b < n; ++b) {
                if (a == b || dist2(pos[a], pos[b]) <= 6.0) {
                    Tensor<double> tc({aux[a], ao[a], ao[b]});
                    for (size_t k = 0; k < tc.shape.get_shape_all(); ++k)
                        tc.ptr()[k] = 0.14 * std::sin(0.2 + 0.17 * (a * 19 + b * 23 + k + 1));
                    C_loc[a][{b, {0, 0, 0}}] = std::move(tc);
                }
                Tensor<double> tps({ao[a], ao[b]}), tns({ao[a], ao[b]});
                Tensor<double> tpa({ao[a], ao[b]}), tna({ao[a], ao[b]});
                const int lo = std::min(a, b), hi = std::max(a, b);
                for (size_t r = 0; r < ao[a]; ++r) {
                    for (size_t c = 0; c < ao[b]; ++c) {
                        const size_t rc = (a < b || (a == b && r <= c)) ? r : c;
                        const size_t cc = (a < b || (a == b && r <= c)) ? c : r;
                        tps.ptr()[r * ao[b] + c] = 0.19 * std::cos(0.3 + 0.11 * (lo * 29 + hi * 13 + rc * 7 + cc + 1));
                        tns.ptr()[r * ao[b] + c] = 0.17 * std::sin(0.7 + 0.09 * (lo * 23 + hi * 19 + rc * 5 + cc + 1));
                        tpa.ptr()[r * ao[b] + c] = 0.19 * std::sin(0.1 + 0.13 * (a * 17 + b * 31 + r * 5 + c + 1));
                        tna.ptr()[r * ao[b] + c] = 0.17 * std::cos(0.4 + 0.11 * (a * 29 + b * 11 + r * 7 + c + 1));
                    }
                }
                Gp_sym[a][{b, {0, 0, 0}}] = std::move(tps);
                Gn_sym[a][{b, {0, 0, 0}}] = std::move(tns);
                Gp_asym[a][{b, {0, 0, 0}}] = std::move(tpa);
                Gn_asym[a][{b, {0, 0, 0}}] = std::move(tna);
            }
        }

        // 7a: chi0 GPU-direct shrink (both upper_only=true symmetric AND upper_only=false asymmetric)
        setenv("GDLA_SPARSE_U_FORCE", "1", 1);
        Polarizability rpa;
        rpa.use_atom_pairs(ao, aux);
        rpa.use_gpu(true);
        rpa.use_superatom_clusters(4);
        rpa.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
        rpa.set_Cs(C_loc, 0.0);
        double u_dens = 1.0;
        require_true(MPI_COMM_WORLD, rpa.try_build_superatom_sparse_u(u_in, &u_dens),
                     "rpa.try_build_superatom_sparse_u failed");
        for (int sym_mode = 0; sym_mode < 2; ++sym_mode) {
            rpa.set_Gs_pos(sym_mode ? Gp_sym : Gp_asym, 0.0);
            rpa.set_Gs_neg(sym_mode ? Gn_sym : Gn_asym, 0.0);
            rpa.cal_chi0s();
            // Gather full reference chi0_large on all ranks
            std::vector<double> chi0_glo(size_t(n_large) * n_large, 0.0);
            for (const auto &row : rpa.chi0s) {
                const int a = row.first;
                const int r0 = atom_large_range[a].first;
                const int ua = atom_large_range[a].second;
                for (const auto &col : row.second) {
                    const int b = col.first.first;
                    const int c0 = atom_large_range[b].first;
                    const int ub = atom_large_range[b].second;
                    const auto &t = col.second;
                    for (int i = 0; i < ua; ++i)
                        for (int j = 0; j < ub; ++j)
                            chi0_glo[size_t(r0 + i) * n_large + c0 + j] = t.ptr()[i * ub + j];
                }
            }
            MPI_Allreduce(MPI_IN_PLACE, chi0_glo.data(), static_cast<int>(chi0_glo.size()),
                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            const double factor = sym_mode ? 2.0 : 1.5;
            // Compute reference factor * U * chi0 * U^T on local BLACS tile
            std::vector<double> tmp_ref(size_t(n_small) * n_large, 0.0);
            for (int i = 0; i < n_small; ++i)
                for (int k = 0; k < n_large; ++k) {
                    const double uik = U_glo[size_t(i) * n_large + k];
                    if (uik == 0.0) continue;
                    for (int j = 0; j < n_large; ++j)
                        tmp_ref[size_t(i) * n_large + j] += uik * chi0_glo[size_t(k) * n_large + j];
                }
            const int lld_pad = m_s_loc + 3; // test strided lld_out > m_s_loc
            std::vector<double> got_small(size_t(lld_pad) * std::max(1, n_s_loc), -77.0);
            require_true(MPI_COMM_WORLD, rpa.try_cal_chi0s_shrink_blacs(factor, got_small.data(), lld_pad),
                         "rpa.try_cal_chi0s_shrink_blacs returned false");
            double loc_err = 0.0, loc_scale = 1.0;
            for (int lc = 0; lc < n_s_loc; ++lc) {
                const int gc = g_col(lc);
                for (int lr = 0; lr < m_s_loc; ++lr) {
                    const int gr = g_row(lr);
                    double ref_v = 0.0;
                    for (int k = 0; k < n_large; ++k)
                        ref_v += tmp_ref[size_t(gr) * n_large + k] * U_glo[size_t(gc) * n_large + k];
                    ref_v *= factor;
                    loc_scale = std::max(loc_scale, std::abs(ref_v));
                    loc_err = std::max(loc_err, std::abs(ref_v - got_small[size_t(lc) * lld_pad + lr]));
                }
            }
            double glo_err = 0.0, glo_scale = 1.0;
            MPI_Allreduce(&loc_err, &glo_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_scale, &glo_scale, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            const double rel = glo_err / glo_scale;
            if (rank == 0)
                std::printf("PASS case=sparse_u_chi0_shrink_sym%d_n16_c4 dens=%.2f%% rel_err=%.2e\n",
                            sym_mode, 100.0 * u_dens, rel);
            require_true(MPI_COMM_WORLD, rel < 1e-12, "sparse_u chi0 shrink error exceeded 1e-12");
        }

        // 7b: Wc GPU-direct unfold (dense + FarW tau=0/tau=1 split, symmetric & non-symmetric)
        GW gw_ref, gw_su;
        gw_ref.use_atom_pairs(ao, aux); gw_ref.use_gpu(true); gw_ref.use_superatom_clusters(4);
        gw_ref.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
        gw_ref.set_Cs(C_loc, 0.0);
        gw_ref.set_Gs_pair(Gp_asym, Gn_asym, 0.0, {"p", "n"});

        gw_su.use_atom_pairs(ao, aux); gw_su.use_gpu(true); gw_su.use_superatom_clusters(4);
        gw_su.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
        gw_su.adopt_superatom_cache(rpa.take_superatom_cache());
        gw_su.set_Gs_pair(Gp_asym, Gn_asym, 0.0, {"p", "n"});
        require_true(MPI_COMM_WORLD, gw_su.try_build_superatom_sparse_u(u_in),
                     "gw_su.try_build_superatom_sparse_u failed");

        auto make_w_from_small = [&](int tag, bool sym, std::vector<double> &w_small_loc,
                                     int lld_w, Native &w_large_nat, std::vector<double> &w_large_glo) {
            std::vector<double> ws_glo(size_t(n_small) * n_small, 0.0);
            for (int i = 0; i < n_small; ++i)
                for (int j = 0; j < n_small; ++j) {
                    const int a = sym ? std::min(i, j) : i;
                    const int b = sym ? std::max(i, j) : j;
                    ws_glo[size_t(i) * n_small + j] =
                        0.15 * std::cos(0.23 * tag + 0.11 * (a + 1) + 0.19 * (b + 1));
                }
            w_small_loc.assign(size_t(lld_w) * std::max(1, n_s_loc), -99.0);
            for (int lc = 0; lc < n_s_loc; ++lc)
                for (int lr = 0; lr < m_s_loc; ++lr)
                    w_small_loc[size_t(lc) * lld_w + lr] = ws_glo[size_t(g_row(lr)) * n_small + g_col(lc)];
            // W_large = U^T * W_small * U
            std::vector<double> tmp(size_t(n_small) * n_large, 0.0);
            for (int i = 0; i < n_small; ++i)
                for (int k = 0; k < n_small; ++k) {
                    const double wik = ws_glo[size_t(i) * n_small + k];
                    for (int j = 0; j < n_large; ++j)
                        tmp[size_t(i) * n_large + j] += wik * U_glo[size_t(k) * n_large + j];
                }
            w_large_glo.assign(size_t(n_large) * n_large, 0.0);
            for (int a = 0; a < n_large; ++a)
                for (int k = 0; k < n_small; ++k) {
                    const double uka = U_glo[size_t(k) * n_large + a];
                    if (uka == 0.0) continue;
                    for (int b = 0; b < n_large; ++b)
                        w_large_glo[size_t(a) * n_large + b] += uka * tmp[size_t(k) * n_large + b];
                }
            w_large_nat.clear();
            if (rank == 0) {
                for (int a = 0; a < n; ++a) {
                    const int r0 = atom_large_range[a].first, ua = atom_large_range[a].second;
                    for (int b = 0; b < n; ++b) {
                        const int c0 = atom_large_range[b].first, ub = atom_large_range[b].second;
                        Tensor<double> tw({size_t(ua), size_t(ub)});
                        for (int i = 0; i < ua; ++i)
                            for (int j = 0; j < ub; ++j)
                                tw.ptr()[i * ub + j] = w_large_glo[size_t(r0 + i) * n_large + c0 + j];
                        w_large_nat[a][{b, {0, 0, 0}}] = std::move(tw);
                    }
                }
            }
        };

        // 7b-1: Non-FarW dense W_dev target, both non-symmetric and symmetric W_small
        unsetenv("GDLA_SIGMA_FAR_RANK");
        const int lld_w = m_s_loc + 2;
        for (int sym = 0; sym < 2; ++sym) {
            std::vector<double> ws_loc, wl_glo;
            Native wl_nat;
            make_w_from_small(1 + sym, sym != 0, ws_loc, lld_w, wl_nat, wl_glo);
            gw_ref.set_Ws(wl_nat, 0.0);
            std::array<Native, 2> ref_out, su_out;
            require_true(MPI_COMM_WORLD, gw_ref.try_cal_Sigmas_pair("", "", {"p", "n"}, ref_out),
                         "sparse_u gw_ref dense pair failed");
            require_true(MPI_COMM_WORLD,
                         gw_su.try_cal_Sigmas_pair_from_small_w(ws_loc.data(), lld_w, false, sym != 0,
                                                                {"p", "n"}, su_out),
                         "sparse_u gw_su dense pair failed");
            const double err = std::max(max_diff_native(MPI_COMM_WORLD, ref_out[0], su_out[0]),
                                        max_diff_native(MPI_COMM_WORLD, ref_out[1], su_out[1]));
            if (rank == 0)
                std::printf("PASS case=sparse_u_wc_dense_sym%d_n16_c4 max_err=%.2e\n", sym, err);
            require_true(MPI_COMM_WORLD, err < 1e-12, "sparse_u wc dense error exceeded 1e-12");
        }

        // 7b-2: FarW active (rank=3): tau=0 builds FarW directly from GPU W_dev, tau=1 uses split w_far + NearWStore
        setenv("GDLA_SIGMA_FAR_RANK", "3", 1);
        {
            std::vector<double> ws0, wl0_glo, ws1, wl1_glo;
            Native wl0_nat, wl1_nat;
            make_w_from_small(10, true, ws0, lld_w, wl0_nat, wl0_glo);
            make_w_from_small(11, true, ws1, lld_w, wl1_nat, wl1_glo);

            // tau=0
            gw_ref.set_Ws(wl0_nat, 0.0);
            std::array<Native, 2> ref0, su0;
            require_true(MPI_COMM_WORLD, gw_ref.try_cal_Sigmas_pair("", "", {"p", "n"}, ref0),
                         "sparse_u gw_ref far tau0 failed");
            require_true(MPI_COMM_WORLD,
                         gw_su.try_cal_Sigmas_pair_from_small_w(ws0.data(), lld_w, false, true,
                                                                {"p", "n"}, su0),
                         "sparse_u gw_su far tau0 failed");
            const double err0 = std::max(max_diff_native(MPI_COMM_WORLD, ref0[0], su0[0]),
                                         max_diff_native(MPI_COMM_WORLD, ref0[1], su0[1]));
            if (rank == 0) std::printf("PASS case=sparse_u_wc_far_tau0_n16_c4 max_err=%.2e\n", err0);
            require_true(MPI_COMM_WORLD, err0 < 1e-11, "sparse_u wc far tau0 error exceeded 1e-11");

            // tau=1: query FarW from gw_su, build w_far_loc = Q^T W_large Q, feed ONLY w_far + ws1!
            int q_rank = 0;
            std::vector<std::pair<int, int>> q_near;
            std::map<int, std::vector<double>> q_basis;
            require_true(MPI_COMM_WORLD, gw_su.superatom_far_w_query(q_rank, q_near, q_basis) && q_rank == 3,
                         "sparse_u superatom_far_w_query failed");
            const auto axes = gw_su.superatom_w_axes();
            Native w_far_loc;
            for (int a = 0; a < n; ++a) {
                const int r0 = atom_large_range[a].first, ua = atom_large_range[a].second;
                const int ka = std::min(ua, q_rank);
                const auto &qa = q_basis.at(a);
                for (int b = 0; b < n; ++b) {
                    if (axes.at(a)[0] + axes.at(b)[1] != rank) continue;
                    const int c0 = atom_large_range[b].first, ub = atom_large_range[b].second;
                    const int kb = std::min(ub, q_rank);
                    const auto &qb = q_basis.at(b);
                    std::vector<double> tmp(size_t(ka) * ub, 0.0);
                    for (int i = 0; i < ka; ++i)
                        for (int u = 0; u < ua; ++u)
                            for (int v = 0; v < ub; ++v)
                                tmp[size_t(i) * ub + v] += qa[size_t(u) * ka + i] *
                                                           wl1_glo[size_t(r0 + u) * n_large + c0 + v];
                    Tensor<double> tf({size_t(ka), size_t(kb)});
                    std::fill_n(tf.ptr(), size_t(ka) * kb, 0.0);
                    for (int i = 0; i < ka; ++i)
                        for (int v = 0; v < ub; ++v)
                            for (int j = 0; j < kb; ++j)
                                tf.ptr()[size_t(i) * kb + j] += tmp[size_t(i) * ub + v] * qb[size_t(v) * kb + j];
                    w_far_loc[a][{b, {0, 0, 0}}] = std::move(tf);
                }
            }
            gw_ref.set_Ws(wl1_nat, 0.0);
            gw_su.set_local_superatom_Ws_far_only(w_far_loc, q_rank, 0.0);
            std::array<Native, 2> ref1, su1;
            require_true(MPI_COMM_WORLD, gw_ref.try_cal_Sigmas_pair("", "", {"p", "n"}, ref1),
                         "sparse_u gw_ref far tau1 failed");
            require_true(MPI_COMM_WORLD,
                         gw_su.try_cal_Sigmas_pair_from_small_w(ws1.data(), lld_w, false, true,
                                                                {"p", "n"}, su1),
                         "sparse_u gw_su far tau1 failed");
            const double err1 = std::max(max_diff_native(MPI_COMM_WORLD, ref1[0], su1[0]),
                                         max_diff_native(MPI_COMM_WORLD, ref1[1], su1[1]));
            if (rank == 0) std::printf("PASS case=sparse_u_wc_far_tau1_n16_c4 max_err=%.2e\n", err1);
            require_true(MPI_COMM_WORLD, err1 < 1e-11, "sparse_u wc far tau1 error exceeded 1e-11");
        }

        // 7b-3: Streamed W-stage near/far split across 4 frequencies + in-place f2t + GW contraction
        {
            const int nfreq = 4;
            std::vector<std::vector<double>> ws_freq(nfreq), wl_freq_glo(nfreq);
            std::vector<Native> wl_freq_nat(nfreq);
            for (int k = 0; k < nfreq; ++k)
                make_w_from_small(20 + k, true, ws_freq[k], lld_w, wl_freq_nat[k], wl_freq_glo[k]);

            // Row-major f2t weights (nfreq x nfreq)
            std::vector<double> f2t(size_t(nfreq) * nfreq);
            for (int it = 0; it < nfreq; ++it)
                for (int k = 0; k < nfreq; ++k)
                    f2t[size_t(it) * nfreq + k] = std::cos(0.37 * (it + 1) * (k + 0.5)) / nfreq;

            // Producer GW (mirrors chi0 -> shared_superatom_cache -> epsilon stage)
            Polarizability rpa_prod;
            rpa_prod.use_atom_pairs(ao, aux); rpa_prod.use_gpu(true); rpa_prod.use_superatom_clusters(4);
            rpa_prod.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
            rpa_prod.set_Cs(C_loc, 0.0);
            auto prod_cache = rpa_prod.take_superatom_cache();
            require_true(MPI_COMM_WORLD, bool(prod_cache), "streamed split-W take_superatom_cache failed");

            GW gw_prod;
            gw_prod.use_atom_pairs(ao, aux); gw_prod.use_gpu(true); gw_prod.use_superatom_clusters(4);
            gw_prod.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
            require_true(MPI_COMM_WORLD, gw_prod.adopt_superatom_cache(prod_cache),
                         "streamed split-W prod adopt_superatom_cache failed");
            double dens_s = 1.0;
            require_true(MPI_COMM_WORLD, gw_prod.try_build_superatom_sparse_u(u_in, &dens_s),
                         "streamed split-W try_build_superatom_sparse_u failed");
            gdla::contractions::detail::Pair2D::StreamedSplitWStats st_stats{};
            require_true(MPI_COMM_WORLD, gw_prod.query_streamed_split_w_stats(st_stats) && st_stats.far_rank == 3,
                         "streamed split-W query_streamed_split_w_stats failed");
            require_true(MPI_COMM_WORLD, gw_prod.begin_streamed_split_w(nfreq),
                         "streamed split-W begin_streamed_split_w failed");
            for (int k = 0; k < nfreq; ++k)
                gw_prod.push_streamed_split_w_freq(k, ws_freq[k].data(), lld_w, false, true);
            gw_prod.finish_streamed_split_w_f2t(nfreq, nfreq, f2t.data());
            auto streamed_handle = gw_prod.take_streamed_split_w();
            require_true(MPI_COMM_WORLD, bool(streamed_handle), "take_streamed_split_w returned empty");

            // Consumer GW (adopts same prod_cache which now holds FarW built from ifreq=0, plus streamed_handle)
            GW gw_cons, gw_ref_f;
            gw_cons.use_atom_pairs(ao, aux); gw_cons.use_gpu(true); gw_cons.use_superatom_clusters(4);
            gw_cons.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
            require_true(MPI_COMM_WORLD, gw_cons.adopt_superatom_cache(prod_cache),
                         "streamed split-W cons adopt_superatom_cache failed");
            require_true(MPI_COMM_WORLD, gw_cons.adopt_streamed_split_w(std::move(streamed_handle)),
                         "streamed split-W cons adopt_streamed_split_w failed");
            gw_cons.set_Gs_pair(Gp_sym, Gn_sym, 0.0, {"p", "n"});

            // Reference GW: runs exact FarW built from ifreq=0 (same basis Q!) on transformed W(tau)
            gw_ref_f.use_atom_pairs(ao, aux); gw_ref_f.use_gpu(true); gw_ref_f.use_superatom_clusters(4);
            gw_ref_f.set_parallel(MPI_COMM_WORLD, pos, lattice, period);
            gw_ref_f.set_Cs(C_loc, 0.0);
            gw_ref_f.set_Gs_pair(Gp_sym, Gn_sym, 0.0, {"p", "n"});
            // Trigger FarW build on wl_freq_nat[0] so gw_ref_f has the IDENTICAL FarW basis as gw_prod!
            {
                gw_ref_f.set_Ws(wl_freq_nat[0], 0.0);
                std::array<Native, 2> dummy_out;
                require_true(MPI_COMM_WORLD, gw_ref_f.try_cal_Sigmas_pair("", "", {"p", "n"}, dummy_out),
                             "streamed split-W ref init failed");
            }

            double max_stream_err = 0.0;
            for (int it = 0; it < nfreq; ++it) {
                // Build exact transformed W_large(it) = sum_k f2t[it, k] * W_large(k)
                Native wl_tau;
                for (int a = rank; a < n; a += nprocs) {
                    for (int b = 0; b < n; ++b) {
                        const int r0 = atom_large_range[a].first, ua = atom_large_range[a].second;
                        const int c0 = atom_large_range[b].first, ub = atom_large_range[b].second;
                        Tensor<double> tw({size_t(ua), size_t(ub)});
                        std::fill_n(tw.ptr(), size_t(ua) * ub, 0.0);
                        for (int k = 0; k < nfreq; ++k) {
                            const double wt = f2t[size_t(it) * nfreq + k];
                            for (int u = 0; u < ua; ++u)
                                for (int v = 0; v < ub; ++v)
                                    tw.ptr()[size_t(u) * ub + v] +=
                                        wt * wl_freq_glo[k][size_t(r0 + u) * n_large + c0 + v];
                        }
                        wl_tau[a][{b, {0, 0, 0}}] = std::move(tw);
                    }
                }
                gw_ref_f.set_Ws(wl_tau, 0.0);
                std::array<Native, 2> ref_t, st_t;
                require_true(MPI_COMM_WORLD, gw_ref_f.try_cal_Sigmas_pair("", "", {"p", "n"}, ref_t),
                             "streamed split-W ref tau failed");
                require_true(MPI_COMM_WORLD,
                             gw_cons.try_cal_Sigmas_pair_from_streamed_split_w(it, true, {"p", "n"}, st_t),
                             "streamed split-W cons tau failed");
                max_stream_err = std::max(max_stream_err,
                                          std::max(max_diff_native(MPI_COMM_WORLD, ref_t[0], st_t[0]),
                                                   max_diff_native(MPI_COMM_WORLD, ref_t[1], st_t[1])));
            }
            if (rank == 0)
                std::printf("PASS case=streamed_split_w_4freq_n16_c4 max_err=%.2e near_frac=%.2f\n",
                            max_stream_err, st_stats.near_pair_fraction);
            require_true(MPI_COMM_WORLD, max_stream_err < 1e-11,
                         "streamed split-W error exceeded 1e-11");
        }
        unsetenv("GDLA_SIGMA_FAR_RANK");
        unsetenv("GDLA_SPARSE_U_FORCE");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) std::printf("ALL SUPERATOM TESTS PASSED (gpu=%d)\n", int(use_gpu));
    MPI_Finalize();
    return 0;
}

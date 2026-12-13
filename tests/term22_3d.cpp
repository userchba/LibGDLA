// Comprehensive numerical verification for 3D J-parallel CWCG Term 22.
// Covers: isolated Term 22 vs exact CPU & 2D SUMMA, full CWCG vs 2D SUMMA & CPU,
// +/-tau separately, dense & sparse inputs, non-divisible atoms & incomplete J panels,
// uneven J layers, C cache reuse & invalidation, multiple G/W updates, arbitrary atom IDs
// and AtomOrder::ById vs AtomOrder::AsGiven, and safe rejection of invalid configs.
#include <gdla/contractions.hpp>
#include <gdla/contractions/detail/AtomPair_Device.h>
#include <gdla/contractions/detail/Pair2D_Grid.h>
#include <gdla/gdla_config.h>
#include <gdla/contractions/detail/GPU_Backend.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace gdla::contractions;
namespace P2D = gdla::contractions::detail::Pair2D;
using Positions = std::map<int, GW::Position>;

constexpr int kAo = 13;
constexpr int kAux = 61;
constexpr int kTile = kAux * kAo * kAo;
const std::array<GW::Position, 3> kLattice{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

void set_env_str(const char *name, const char *val) {
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t compared = 0;
};

double deterministic_val(uint64_t seed) {
    // SplitMix64 -> [-0.5, 0.5]
    seed += 0x9e3779b97f4a7c15ULL;
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
    seed = seed ^ (seed >> 31);
    return (double(seed >> 11) * (1.0 / double(1ULL << 53))) - 0.5;
}

void build_inputs(const std::vector<int> &atoms, bool sparse, uint64_t tag,
                  P2D::Sizes &ao, P2D::Sizes &aux, Positions &pos,
                  Native &c_full, Native &w_full, Native &g0_full, Native &g1_full) {
    ao.clear(); aux.clear(); pos.clear();
    c_full.clear(); w_full.clear(); g0_full.clear(); g1_full.clear();
    for (size_t i = 0; i < atoms.size(); ++i) {
        const int id = atoms[i];
        ao[id] = kAo;
        aux[id] = kAux;
        pos[id] = {0.1 * double(i), 0.2 * double(i % 3), 0.3 * double(i / 3)};
    }
    auto make_tensor = [&](RI::Shape_Vector shape, uint64_t base, double scale) {
        RI::Tensor<double> t(std::move(shape));
        const size_t n = t.shape.get_shape_all();
        for (size_t k = 0; k < n; ++k)
            t.ptr()[k] = deterministic_val(base + k) * scale;
        return t;
    };
    const int n = static_cast<int>(atoms.size());
    const double inv_n = 1.0 / std::sqrt(double(std::max(1, n)));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const int a = atoms[i], b = atoms[j];
            const bool keep_c = !sparse || ((i * 7 + j * 13 + int(tag)) % 3 != 0);
            const bool keep_w = !sparse || ((i * 5 + j * 11 + int(tag)) % 2 == 0) || i == j;
            const bool keep_g0 = !sparse || ((i * 3 + j * 17 + int(tag)) % 3 != 1);
            const bool keep_g1 = !sparse || ((i * 11 + j * 5 + int(tag)) % 3 != 2);
            const uint64_t key_seed = (tag << 40) ^ (uint64_t(i + 1) << 24) ^ (uint64_t(j + 1) << 12);
            if (keep_c) c_full[a][{b, {0, 0, 0}}] = make_tensor({kAux, kAo, kAo}, key_seed ^ 0x100000ULL, 0.1 * inv_n);
            if (keep_w) w_full[a][{b, {0, 0, 0}}] = make_tensor({kAux, kAux}, key_seed ^ 0x200000ULL, 0.1 * inv_n);
            if (keep_g0) g0_full[a][{b, {0, 0, 0}}] = make_tensor({kAo, kAo}, key_seed ^ 0x300000ULL, 0.2 * inv_n);
            if (keep_g1) g1_full[a][{b, {0, 0, 0}}] = make_tensor({kAo, kAo}, key_seed ^ 0x400000ULL, 0.2 * inv_n);
        }
    }
}

P2D::Map slice_owned_map(const P2D::Grid &grid, const Native &full) {
    P2D::Map owned;
    for (int a : grid.row_atoms()) {
        auto it_a = full.find(a);
        if (it_a == full.end()) continue;
        for (int b : grid.col_atoms()) {
            auto it_b = it_a->second.find({b, {0, 0, 0}});
            if (it_b == it_a->second.end()) continue;
            owned.emplace(std::make_pair(a, b), it_b->second.copy());
        }
    }
    return owned;
}

// Direct textbook CPU reference for Term 22:
//   X^z[A, J, u, p, j] = sum_{I, q} C[A, I, u, p, q] * G^z[I, J, q, j]
//   Sigma^z[A, B, p, s] = sum_{J, j, u, v} X^z[A, J, u, p, j] * W[A, B, u, v] * C[B, J, v, s, j]
std::array<P2D::Map, 2> cpu_reference_term22(const P2D::Grid &grid, const Native &c_full,
                                             const Native &w_full, const Native &g0_full,
                                             const Native &g1_full) {
    const auto &atoms = grid.atoms();
    const int n = static_cast<int>(atoms.size());
    auto get_ptr = [&](const Native &m, int a, int b) -> const double * {
        auto it = m.find(a);
        if (it == m.end()) return nullptr;
        auto jt = it->second.find({b, {0, 0, 0}});
        return jt == it->second.end() ? nullptr : jt->second.ptr();
    };

    // Compute X[z][A_ord][J_ord] only for A owned by this rank's rows!
    const auto &rows = grid.row_atoms();
    const auto &cols = grid.col_atoms();
    const int nr = static_cast<int>(rows.size());
    std::array<std::vector<double>, 2> x_rows;
    const Native *gs[2] = {&g0_full, &g1_full};
    for (int z = 0; z < 2; ++z) {
        x_rows[z].assign(size_t(nr) * n * kTile, 0.0);
        for (int ra = 0; ra < nr; ++ra) {
            const int A = rows[ra];
            for (int j_ord = 0; j_ord < n; ++j_ord) {
                const int J = atoms[j_ord];
                double *x_dst = x_rows[z].data() + (size_t(ra) * n + j_ord) * kTile;
                for (int i_ord = 0; i_ord < n; ++i_ord) {
                    const int I = atoms[i_ord];
                    const double *cp = get_ptr(c_full, A, I);
                    const double *gp = get_ptr(*gs[z], I, J);
                    if (!cp || !gp) continue;
                    for (int u = 0; u < kAux; ++u) {
                        for (int p = 0; p < kAo; ++p) {
                            for (int q = 0; q < kAo; ++q) {
                                const double cv = cp[(u * kAo + p) * kAo + q];
                                for (int j = 0; j < kAo; ++j)
                                    x_dst[(u * kAo + p) * kAo + j] += cv * gp[q * kAo + j];
                            }
                        }
                    }
                }
            }
        }
    }

    std::array<P2D::Map, 2> out;
    std::vector<double> q_buf(kTile);
    for (int ra = 0; ra < nr; ++ra) {
        const int A = rows[ra];
        for (int B : cols) {
            const double *wp = get_ptr(w_full, A, B);
            if (!wp) continue;
            std::array<RI::Tensor<double>, 2> sig{RI::Tensor<double>({kAo, kAo}),
                                                  RI::Tensor<double>({kAo, kAo})};
            std::fill_n(sig[0].ptr(), kAo * kAo, 0.0);
            std::fill_n(sig[1].ptr(), kAo * kAo, 0.0);
            for (int j_ord = 0; j_ord < n; ++j_ord) {
                const int J = atoms[j_ord];
                const double *cp = get_ptr(c_full, B, J);
                if (!cp) continue;
                // Q[u, s, j] = sum_v W[u, v] * C[v, s, j]
                std::fill(q_buf.begin(), q_buf.end(), 0.0);
                for (int u = 0; u < kAux; ++u) {
                    for (int v = 0; v < kAux; ++v) {
                        const double wuv = wp[u * kAux + v];
                        const double *cv = cp + v * kAo * kAo;
                        double *qu = q_buf.data() + u * kAo * kAo;
                        for (int sj = 0; sj < kAo * kAo; ++sj) qu[sj] += wuv * cv[sj];
                    }
                }
                for (int z = 0; z < 2; ++z) {
                    const double *xp = x_rows[z].data() + (size_t(ra) * n + j_ord) * kTile;
                    double *sp = sig[z].ptr();
                    for (int u = 0; u < kAux; ++u) {
                        for (int p = 0; p < kAo; ++p) {
                            for (int s = 0; s < kAo; ++s) {
                                double acc = 0.0;
                                for (int j = 0; j < kAo; ++j)
                                    acc += xp[(u * kAo + p) * kAo + j] * q_buf[(u * kAo + s) * kAo + j];
                                sp[p * kAo + s] += acc;
                            }
                        }
                    }
                }
            }
            for (int z = 0; z < 2; ++z) {
                if (std::any_of(sig[z].ptr(), sig[z].ptr() + kAo * kAo, [](double v) { return v != 0.0; }))
                    out[z].emplace(std::make_pair(A, B), std::move(sig[z]));
            }
        }
    }
    return out;
}

ErrStats compare_maps(const P2D::Grid &grid, const P2D::Map &actual, const P2D::Map &ref,
                      const std::string &label) {
    ErrStats local;
    auto check_pair = [&](int a, int b) {
        auto ita = actual.find({a, b});
        auto itr = ref.find({a, b});
        const double *pa = (ita == actual.end()) ? nullptr : ita->second.ptr();
        const double *pr = (itr == ref.end()) ? nullptr : itr->second.ptr();
        if (!pa && !pr) return;
        for (int k = 0; k < kAo * kAo; ++k) {
            const double va = pa ? pa[k] : 0.0;
            const double vr = pr ? pr[k] : 0.0;
            if (!std::isfinite(va))
                throw std::runtime_error(label + ": non-finite value");
            const double abs_e = std::abs(va - vr);
            const double rel_e = abs_e / std::max(1.0e-15, std::abs(vr));
            local.max_abs = std::max(local.max_abs, abs_e);
            local.max_rel = std::max(local.max_rel, rel_e);
            ++local.compared;
            if (abs_e > 1e-11 + 1e-10 * std::abs(vr)) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                    "%s mismatch at (%d,%d)[%d]: actual=%.15e ref=%.15e abs=%.3e rel=%.3e",
                    label.c_str(), a, b, k, va, vr, abs_e, rel_e);
                throw std::runtime_error(buf);
            }
        }
    };
    for (int a : grid.row_atoms())
        for (int b : grid.col_atoms())
            check_pair(a, b);
    // Ensure actual has no foreign keys outside owned (row_atoms x col_atoms)
    for (const auto &[key, _] : actual) {
        const auto &rows = grid.row_atoms(), &cols = grid.col_atoms();
        if (std::find(rows.begin(), rows.end(), key.first) == rows.end() ||
            std::find(cols.begin(), cols.end(), key.second) == cols.end())
            throw std::runtime_error(label + ": foreign output owner key returned");
    }
    ErrStats global;
    MPI_Allreduce(&local.max_abs, &global.max_abs, 1, MPI_DOUBLE, MPI_MAX, grid.comm());
    MPI_Allreduce(&local.max_rel, &global.max_rel, 1, MPI_DOUBLE, MPI_MAX, grid.comm());
    unsigned long long lc = local.compared, gc = 0;
    MPI_Allreduce(&lc, &gc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, grid.comm());
    global.compared = static_cast<size_t>(gc);
    return global;
}

ErrStats compare_native(MPI_Comm comm, const Native &actual, const Native &ref,
                        const std::string &label) {
    ErrStats local;
    auto visit_all = [&](const Native &src, const Native &other, bool src_is_actual) {
        for (const auto &[a, row] : src) {
            for (const auto &[key, t] : row) {
                const double *p_other = nullptr;
                auto it = other.find(a);
                if (it != other.end()) {
                    auto jt = it->second.find(key);
                    if (jt != it->second.end()) p_other = jt->second.ptr();
                }
                const size_t n = t.shape.get_shape_all();
                for (size_t k = 0; k < n; ++k) {
                    const double va = src_is_actual ? t.ptr()[k] : (p_other ? p_other[k] : 0.0);
                    const double vr = src_is_actual ? (p_other ? p_other[k] : 0.0) : t.ptr()[k];
                    if (!std::isfinite(va)) throw std::runtime_error(label + ": non-finite value");
                    const double abs_e = std::abs(va - vr);
                    const double rel_e = abs_e / std::max(1.0e-15, std::abs(vr));
                    local.max_abs = std::max(local.max_abs, abs_e);
                    local.max_rel = std::max(local.max_rel, rel_e);
                    ++local.compared;
                    if (abs_e > 1e-11 + 1e-10 * std::abs(vr)) {
                        char buf[256];
                        std::snprintf(buf, sizeof(buf),
                            "%s mismatch at (%d,%d)[%zu]: actual=%.15e ref=%.15e abs=%.3e",
                            label.c_str(), a, key.first, k, va, vr, abs_e);
                        throw std::runtime_error(buf);
                    }
                }
            }
        }
    };
    visit_all(actual, ref, true);
    visit_all(ref, actual, false);
    ErrStats global;
    MPI_Allreduce(&local.max_abs, &global.max_abs, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&local.max_rel, &global.max_rel, 1, MPI_DOUBLE, MPI_MAX, comm);
    unsigned long long lc = local.compared, gc = 0;
    MPI_Allreduce(&lc, &gc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);
    global.compared = static_cast<size_t>(gc);
    return global;
}

struct GridSpec {
    const char *grid_str;
    const char *map_str;
    const char *j_layers_str;
};

std::vector<GridSpec> target_grids(int ranks) {
    if (ranks == 4) {
        return {
            {"2x2x1", "auto", "1"},
            {"2x1x2", "j_inner", "2"},
            {"2x1x2", "layer_major", "2"},
            {"1x2x2", "j_inner", "2"},
            {"1x2x2", "layer_major", "2"},
            {"1x1x4", "auto", "4"},
        };
    }
    if (ranks == 8) {
        return {
            {"4x2x1", "auto", "1"},
            {"2x4x1", "auto", "1"},
            {"2x2x2", "layer_major", "2"},
            {"2x2x2", "j_inner", "2"},
            {"4x1x2", "auto", "2"},
            {"1x4x2", "auto", "2"},
        };
    }
    throw std::runtime_error("term22_3d test expects 4 or 8 MPI ranks");
}

void run_isolated_term22_suite(int rank, int ranks) {
    const std::vector<int> odd_ids{101, 5, 42, 7, 99, 13, 28}; // L=7, non-contiguous, non-divisible
    for (int order_idx = 0; order_idx < 2; ++order_idx) {
        const auto order = order_idx == 0 ? P2D::Grid::AtomOrder::ById : P2D::Grid::AtomOrder::AsGiven;
        const char *order_name = order_idx == 0 ? "ById" : "AsGiven";
        for (bool sparse : {false, true}) {
            P2D::Sizes ao, aux;
            Positions pos;
            Native c_full, w_full, g0_full, g1_full;
            build_inputs(odd_ids, sparse, 100 + order_idx * 10 + int(sparse),
                         ao, aux, pos, c_full, w_full, g0_full, g1_full);
            P2D::Grid grid(MPI_COMM_WORLD, odd_ids, order);
            const auto c_map = slice_owned_map(grid, c_full);
            const auto w_map = slice_owned_map(grid, w_full);
            const auto g0_map = slice_owned_map(grid, g0_full);
            const auto g1_map = slice_owned_map(grid, g1_full);
            const auto cpu_ref = cpu_reference_term22(grid, c_full, w_full, g0_full, g1_full);

            set_env_str("GDLA_MPI_DENSE_PANEL", "3"); // incomplete last J panel (4=3+1 vs 3)
            P2D::MpiDenseCache shared_cache;
            for (const auto &spec : target_grids(ranks)) {
                set_env_str("GDLA_TERM22_3D_GRID", spec.grid_str);
                set_env_str("GDLA_TERM22_3D_MAP", spec.map_str);
                set_env_str("GDLA_TERM22_J_LAYERS", spec.j_layers_str);

                std::array<P2D::Map, 2> out;
                const bool ok = P2D::try_contract_mpi_term22_only_device(
                    grid, ao, aux, c_map, w_map, g0_map, g1_map, out, &shared_cache);
                if (!ok) throw std::runtime_error("Term22-only unexpectedly declined");
                const std::string tag = std::string("T22_") + order_name + (sparse ? "_sparse_" : "_dense_") +
                                        spec.grid_str + "_" + spec.map_str;
                const auto e0 = compare_maps(grid, out[0], cpu_ref[0], tag + "_tau+");
                const auto e1 = compare_maps(grid, out[1], cpu_ref[1], tag + "_tau-");
                if (rank == 0) {
                    std::fprintf(stderr,
                        "PASS %s tau+:(abs=%.2e,rel=%.2e) tau-:(abs=%.2e,rel=%.2e)\n",
                        tag.c_str(), e0.max_abs, e0.max_rel, e1.max_abs, e1.max_rel);
                }
            }
        }
    }
}

void run_full_cwcg_and_lifecycle_suite(int rank, int ranks) {
    const std::vector<int> atoms{12, 3, 25, 8, 19, 1, 30, 14, 6}; // L=9, non-divisible
    for (bool sparse : {false, true}) {
        P2D::Sizes ao, aux;
        Positions pos;
        Native c_full, w_full, g0_full, g1_full;
        build_inputs(atoms, sparse, 200 + int(sparse), ao, aux, pos, c_full, w_full, g0_full, g1_full);
        const Native empty;

        // CPU reference via standard GW (single-rank on each rank or distributed CPU GW)
        GW ref_gw;
        ref_gw.use_atom_pairs(ao, aux);
        ref_gw.set_parallel(MPI_COMM_WORLD, pos, kLattice, {1, 1, 1});
        ref_gw.set_Cs(rank == 0 ? c_full : empty, 0.0, "c");
        ref_gw.set_Ws(rank == 0 ? w_full : empty, 0.0, "w");
        ref_gw.set_Gs(rank == 0 ? g0_full : empty, 0.0, "g0");
        ref_gw.set_Gs(rank == 0 ? g1_full : empty, 0.0, "g1");
        ref_gw.cal_Sigmas({"c", "w", "g0"});
        const Native ref_s0 = ref_gw.Sigmas;
        ref_gw.cal_Sigmas({"c", "w", "g1"});
        const Native ref_s1 = ref_gw.Sigmas;

        set_env_str("GDLA_MPI_DENSE_PAIR", "1");
        set_env_str("GDLA_MPI_DENSE_PANEL", "4"); // incomplete last J panel

        for (const auto &spec : target_grids(ranks)) {
            set_env_str("GDLA_MPI_DENSE_CACHE_C", "1");
            set_env_str("GDLA_TERM22_3D_GRID", spec.grid_str);
            set_env_str("GDLA_TERM22_3D_MAP", spec.map_str);
            set_env_str("GDLA_TERM22_J_LAYERS", spec.j_layers_str);

            GW gpu_gw;
            gpu_gw.use_gpu(true);
            gpu_gw.use_atom_pairs(ao, aux);
            gpu_gw.set_parallel(MPI_COMM_WORLD, pos, kLattice, {1, 1, 1});
            gpu_gw.set_Cs(rank == 0 ? c_full : empty, 0.0, "c");
            gpu_gw.set_Ws(rank == 0 ? w_full : empty, 0.0, "w");
            gpu_gw.set_Gs(rank == 0 ? g0_full : empty, 0.0, "g0");
            gpu_gw.set_Gs(rank == 0 ? g1_full : empty, 0.0, "g1");
            std::array<Native, 2> out;
            if (!gpu_gw.try_cal_Sigmas_pair("c", "w", {"g0", "g1"}, out))
                throw std::runtime_error("Full CWCG paired path unexpectedly declined");
            const std::string tag = std::string("CWCG_") + (sparse ? "sparse_" : "dense_") +
                                    spec.grid_str + "_" + spec.map_str;
            const auto e0 = compare_native(MPI_COMM_WORLD, out[0], ref_s0, tag + "_tau+");
            const auto e1 = compare_native(MPI_COMM_WORLD, out[1], ref_s1, tag + "_tau-");
            if (rank == 0) {
                std::fprintf(stderr,
                    "PASS %s tau+:(abs=%.2e,rel=%.2e) tau-:(abs=%.2e,rel=%.2e)\n",
                    tag.c_str(), e0.max_abs, e0.max_rel, e1.max_abs, e1.max_rel);
            }
        }
    }

    // Lifecycle test: C cache reuse, multiple G & W updates, C replacement/invalidation, CACHE_C=0
    {
        P2D::Sizes ao, aux;
        Positions pos;
        Native c1, w1, g0_1, g1_1;
        Native c2, w2, g0_2, g1_2;
        build_inputs(atoms, false, 301, ao, aux, pos, c1, w1, g0_1, g1_1);
        build_inputs(atoms, false, 302, ao, aux, pos, c2, w2, g0_2, g1_2);
        const Native empty;

        set_env_str("GDLA_MPI_DENSE_PAIR", "1");
        set_env_str("GDLA_MPI_DENSE_PANEL", "4");
        set_env_str("GDLA_TERM22_3D_GRID", nullptr);
        set_env_str("GDLA_TERM22_3D_MAP", "auto");
        set_env_str("GDLA_TERM22_J_LAYERS", "2");

        for (int cache_flag : {1, 0}) {
            set_env_str("GDLA_MPI_DENSE_CACHE_C", cache_flag ? "1" : "0");
            GW ref_gw, gpu_gw;
            ref_gw.use_atom_pairs(ao, aux);
            gpu_gw.use_gpu(true);
            gpu_gw.use_atom_pairs(ao, aux);
            ref_gw.set_parallel(MPI_COMM_WORLD, pos, kLattice, {1, 1, 1});
            gpu_gw.set_parallel(MPI_COMM_WORLD, pos, kLattice, {1, 1, 1});

            auto check_step = [&](const char *step, const char *c_sfx) {
                ref_gw.cal_Sigmas({c_sfx, "w", "g0"});
                const Native r0 = ref_gw.Sigmas;
                ref_gw.cal_Sigmas({c_sfx, "w", "g1"});
                const Native r1 = ref_gw.Sigmas;
                std::array<Native, 2> out;
                if (!gpu_gw.try_cal_Sigmas_pair(c_sfx, "w", {"g0", "g1"}, out))
                    throw std::runtime_error(std::string("Lifecycle declined at ") + step);
                const auto e0 = compare_native(MPI_COMM_WORLD, out[0], r0, std::string(step) + "_tau+");
                const auto e1 = compare_native(MPI_COMM_WORLD, out[1], r1, std::string(step) + "_tau-");
                if (rank == 0) {
                    std::fprintf(stderr, "PASS LIFECYCLE cache=%d %s max_abs=(%.2e,%.2e)\n",
                                 cache_flag, step, e0.max_abs, e1.max_abs);
                }
            };

            // Step 1: Cold
            ref_gw.set_Cs(rank == 0 ? c1 : empty, 0.0, "c");
            gpu_gw.set_Cs(rank == 0 ? c1 : empty, 0.0, "c");
            ref_gw.set_Ws(rank == 0 ? w1 : empty, 0.0, "w");
            gpu_gw.set_Ws(rank == 0 ? w1 : empty, 0.0, "w");
            ref_gw.set_Gs(rank == 0 ? g0_1 : empty, 0.0, "g0");
            gpu_gw.set_Gs(rank == 0 ? g0_1 : empty, 0.0, "g0");
            ref_gw.set_Gs(rank == 0 ? g1_1 : empty, 0.0, "g1");
            gpu_gw.set_Gs(rank == 0 ? g1_1 : empty, 0.0, "g1");
            check_step("cold", "c");

            // Step 2: Update G only (warm C cache)
            ref_gw.set_Gs(rank == 0 ? g0_2 : empty, 0.0, "g0");
            gpu_gw.set_Gs(rank == 0 ? g0_2 : empty, 0.0, "g0");
            ref_gw.set_Gs(rank == 0 ? g1_2 : empty, 0.0, "g1");
            gpu_gw.set_Gs(rank == 0 ? g1_2 : empty, 0.0, "g1");
            check_step("updated_g", "c");

            // Step 3: Update W (warm C cache, fresh W replication!)
            ref_gw.set_Ws(rank == 0 ? w2 : empty, 0.0, "w");
            gpu_gw.set_Ws(rank == 0 ? w2 : empty, 0.0, "w");
            check_step("updated_w", "c");

            // Step 4: Replace C under same suffix (cache invalidation!)
            ref_gw.set_Cs(rank == 0 ? c2 : empty, 0.0, "c");
            gpu_gw.set_Cs(rank == 0 ? c2 : empty, 0.0, "c");
            check_step("replaced_c", "c");

            // Step 5: Secondary suffix & switch back
            ref_gw.set_Cs(rank == 0 ? c1 : empty, 0.0, "c_alt");
            gpu_gw.set_Cs(rank == 0 ? c1 : empty, 0.0, "c_alt");
            check_step("suffix_alt", "c_alt");
            check_step("suffix_back", "c");
        }
    }
}

// Larger realistic test (L=37, panel=32 -> triggers gfx906 term22_nn_product + incomplete tail panel of 5!)
void run_nn_panel_suite(int rank, int ranks) {
    std::vector<int> atoms(37);
    for (int i = 0; i < 37; ++i) atoms[i] = i;
    P2D::Sizes ao, aux;
    Positions pos;
    Native c_full, w_full, g0_full, g1_full;
    build_inputs(atoms, false, 400, ao, aux, pos, c_full, w_full, g0_full, g1_full);

    P2D::Grid grid(MPI_COMM_WORLD, atoms, P2D::Grid::AtomOrder::ById);
    const auto c_map = slice_owned_map(grid, c_full);
    const auto w_map = slice_owned_map(grid, w_full);
    const auto g0_map = slice_owned_map(grid, g0_full);
    const auto g1_map = slice_owned_map(grid, g1_full);

    set_env_str("GDLA_MPI_DENSE_PANEL", "32");
    set_env_str("GDLA_TERM22_3D_GRID", nullptr);
    set_env_str("GDLA_TERM22_3D_MAP", "auto");
    set_env_str("GDLA_TERM22_J_LAYERS", "1");

    // Baseline 2D SUMMA (both Term 22 only and full CWCG)
    P2D::MpiDenseCache cache2d;
    std::array<P2D::Map, 2> ref_t22, ref_full;
    if (!P2D::try_contract_mpi_term22_only_device(grid, ao, aux, c_map, w_map, g0_map, g1_map, ref_t22, &cache2d))
        throw std::runtime_error("L=37 2D Term22 baseline declined");
    if (!P2D::try_contract_mpi_dense_cached_pair_device(grid, ao, aux, c_map, w_map, g0_map, g1_map, ref_full, cache2d))
        throw std::runtime_error("L=37 2D CWCG baseline declined");

    P2D::MpiDenseCache cache3d;
    for (const auto &spec : target_grids(ranks)) {
        set_env_str("GDLA_TERM22_3D_GRID", spec.grid_str);
        set_env_str("GDLA_TERM22_3D_MAP", spec.map_str);
        set_env_str("GDLA_TERM22_J_LAYERS", spec.j_layers_str);

        std::array<P2D::Map, 2> t22, full;
        if (!P2D::try_contract_mpi_term22_only_device(grid, ao, aux, c_map, w_map, g0_map, g1_map, t22, &cache3d))
            throw std::runtime_error("L=37 3D Term22 declined");
        if (!P2D::try_contract_mpi_dense_cached_pair_device(grid, ao, aux, c_map, w_map, g0_map, g1_map, full, cache3d))
            throw std::runtime_error("L=37 3D CWCG declined");
        const std::string tag = std::string("L37_P32_") + spec.grid_str + "_" + spec.map_str;
        const auto et0 = compare_maps(grid, t22[0], ref_t22[0], tag + "_t22+");
        const auto et1 = compare_maps(grid, t22[1], ref_t22[1], tag + "_t22-");
        const auto ef0 = compare_maps(grid, full[0], ref_full[0], tag + "_full+");
        const auto ef1 = compare_maps(grid, full[1], ref_full[1], tag + "_full-");
        if (rank == 0) {
            std::fprintf(stderr,
                "PASS %s t22:(%.2e,%.2e) full:(%.2e,%.2e)\n",
                tag.c_str(), et0.max_abs, et1.max_abs, ef0.max_abs, ef1.max_abs);
        }
    }
}

void run_error_handling_suite(int rank) {
    const std::vector<int> atoms{0, 1, 2, 3};
    P2D::Sizes ao, aux;
    Positions pos;
    Native c_full, w_full, g0_full, g1_full;
    build_inputs(atoms, false, 500, ao, aux, pos, c_full, w_full, g0_full, g1_full);
    P2D::Grid grid(MPI_COMM_WORLD, atoms, P2D::Grid::AtomOrder::ById);
    const auto c_map = slice_owned_map(grid, c_full);
    const auto w_map = slice_owned_map(grid, w_full);
    const auto g0_map = slice_owned_map(grid, g0_full);
    const auto g1_map = slice_owned_map(grid, g1_full);

    auto expect_invalid = [&](const char *name, const char *j_l, const char *g_s, const char *m_s) {
        set_env_str("GDLA_TERM22_J_LAYERS", j_l);
        set_env_str("GDLA_TERM22_3D_GRID", g_s);
        set_env_str("GDLA_TERM22_3D_MAP", m_s);
        bool caught = false;
        try {
            std::array<P2D::Map, 2> out;
            (void)P2D::try_contract_mpi_term22_only_device(grid, ao, aux, c_map, w_map, g0_map, g1_map, out, nullptr);
        } catch (const std::invalid_argument &) {
            caught = true;
        }
        if (!caught) throw std::runtime_error(std::string("Expected invalid_argument for ") + name);
        if (rank == 0) std::fprintf(stderr, "PASS REJECT %s\n", name);
    };

    expect_invalid("non_divisor_j_layers", "3", nullptr, "auto");
    expect_invalid("wrong_product_grid", nullptr, "3x2x1", "auto");
    expect_invalid("mismatched_j_and_grid", "2", "2x2x1", "auto");
    expect_invalid("bad_map_name", "2", nullptr, "bogus");

    // Unsupported basis dim returns false cleanly without modifying sigma
    set_env_str("GDLA_TERM22_J_LAYERS", "2");
    set_env_str("GDLA_TERM22_3D_GRID", nullptr);
    set_env_str("GDLA_TERM22_3D_MAP", "auto");
    P2D::Sizes bad_ao = ao;
    bad_ao[0] = 5;
    std::array<P2D::Map, 2> out;
    if (P2D::try_contract_mpi_dense_pair_device(grid, bad_ao, aux, c_map, w_map, g0_map, g1_map, out))
        throw std::runtime_error("Mixed AO basis should decline cleanly");
    if (!out[0].empty() || !out[1].empty())
        throw std::runtime_error("Declined call modified sigma");
    if (rank == 0) std::fprintf(stderr, "PASS SAFE_DECLINE mixed_ao\n");
}
} // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        gdla::contractions::detail::GPU_Backend::Context gpu_ctx(MPI_COMM_WORLD);
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(gpu_ctx.queue()));
        run_isolated_term22_suite(rank, ranks);
        run_full_cwcg_and_lifecycle_suite(rank, ranks);
        run_nn_panel_suite(rank, ranks);
        run_error_handling_suite(rank);
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 0) std::fprintf(stderr, "ALL_TERM22_3D_TESTS_PASSED ranks=%d\n", ranks);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "rank %d FAILED: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}

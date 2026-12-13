// Performance & FP64 accuracy benchmark for 3D J-parallel CWCG Term 22 on C128 / C256 DZP.
// Measures cold start (incl. C3D cache build), warm steady state (multiple +/-tau pairs with
// distinct W and G^+/-), isolated Term 22 and full CWCG, across target 4-GPU / 8-GPU grids
// and J panel widths, verifying FP64 error against 2D SUMMA baseline.
#include <gdla/contractions/detail/AtomPair_Device.h>
#include <gdla/contractions/detail/Pair2D_Grid.h>
#include <gdla/gdla_config.h>
#include <gdla/contractions/detail/GPU_Backend.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace P2D = gdla::contractions::detail::Pair2D;

constexpr int kAo = 13;
constexpr int kAux = 61;
constexpr int kTile = kAux * kAo * kAo;

void set_env_str(const char *name, const char *val) {
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
}

inline double fast_val(uint64_t seed) {
    seed += 0x9e3779b97f4a7c15ULL;
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
    seed = seed ^ (seed >> 31);
    return (double(seed >> 11) * (1.0 / double(1ULL << 53))) - 0.5;
}

P2D::Map build_owned_map(const P2D::Grid &grid, const RI::Shape_Vector &shape,
                         uint64_t tag, double scale) {
    P2D::Map out;
    const size_t words = shape.get_shape_all();
    for (int a : grid.row_atoms()) {
        for (int b : grid.col_atoms()) {
            RI::Tensor<double> t(shape);
            double *p = t.ptr();
            // Fast deterministic fill per tile (smooth trigonometric + hash seed, zero overflow)
            const uint64_t h = (tag << 40) ^ (uint64_t(a + 1) << 20) ^ uint64_t(b + 1);
            const double base = fast_val(h);
            const double step = 0.001 * (1.0 + 0.5 * fast_val(h ^ 0xabcdefULL));
            for (size_t k = 0; k < words; ++k) {
                const double x = base + double(k % 97) * step;
                p[k] = (x - std::floor(x) - 0.5) * scale;
            }
            out.emplace(std::make_pair(a, b), std::move(t));
        }
    }
    return out;
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
};

ErrStats compare_maps(const P2D::Grid &grid, const P2D::Map &actual, const P2D::Map &ref) {
    ErrStats local;
    for (int a : grid.row_atoms()) {
        for (int b : grid.col_atoms()) {
            auto ita = actual.find({a, b});
            auto itr = ref.find({a, b});
            const double *pa = (ita == actual.end()) ? nullptr : ita->second.ptr();
            const double *pr = (itr == ref.end()) ? nullptr : itr->second.ptr();
            if (!pa && !pr) continue;
            for (int k = 0; k < kAo * kAo; ++k) {
                const double va = pa ? pa[k] : 0.0;
                const double vr = pr ? pr[k] : 0.0;
                if (!std::isfinite(va) || !std::isfinite(vr)) throw std::runtime_error("Non-finite Sigma in benchmark");
                const double ae = std::abs(va - vr);
                const double re = ae / std::max(1e-15, std::abs(vr));
                local.max_abs = std::max(local.max_abs, ae);
                local.max_rel = std::max(local.max_rel, re);
            }
        }
    }
    ErrStats global;
    MPI_Allreduce(&local.max_abs, &global.max_abs, 1, MPI_DOUBLE, MPI_MAX, grid.comm());
    MPI_Allreduce(&local.max_rel, &global.max_rel, 1, MPI_DOUBLE, MPI_MAX, grid.comm());
    return global;
}

struct BenchCase {
    std::string grid_str;
    std::string map_str;
    std::string j_layers_str;
    int panel;
};

std::vector<BenchCase> build_cases(int ranks, const std::vector<int> &panels, bool all_grids) {
    std::vector<BenchCase> cases;
    if (ranks == 4) {
        for (int p : panels) {
            cases.push_back({"2x2x1", "auto", "1", p});
            cases.push_back({"2x1x2", "j_inner", "2", p});
            cases.push_back({"1x2x2", "j_inner", "2", p});
            if (all_grids && p == 32) {
                cases.push_back({"2x1x2", "layer_major", "2", p});
            }
        }
    } else if (ranks == 8) {
        for (int p : panels) {
            cases.push_back({"4x2x1", "auto", "1", p});
            cases.push_back({"2x4x1", "auto", "1", p});
            cases.push_back({"2x2x2", "layer_major", "2", p});
            if (all_grids && p == 32) {
                cases.push_back({"2x2x2", "j_inner", "2", p});
                cases.push_back({"4x1x2", "auto", "2", p});
            }
        }
    } else if (ranks == 1) {
        for (int p : panels) {
            cases.push_back({"1x1x1", "auto", "1", p});
        }
    } else {
        throw std::runtime_error("Benchmark expects 1, 4, or 8 MPI ranks");
    }
    return cases;
}
} // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    int n_atoms = 128;
    int n_tau = 4; // 1 cold + 3 warm pairs
    std::vector<int> panels{32};
    bool run_detailed = true, profile = false, reverse = false;
    bool all_grids = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--n" && i + 1 < argc) n_atoms = std::atoi(argv[++i]);
        else if (arg == "--tau" && i + 1 < argc) n_tau = std::atoi(argv[++i]);
        else if (arg == "--panels" && i + 1 < argc) {
            panels.clear();
            std::string s(argv[++i]);
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                if (comma == std::string::npos) comma = s.size();
                panels.push_back(std::atoi(s.substr(pos, comma - pos).c_str()));
                pos = comma + 1;
            }
        } else if (arg == "--profile") {
            profile = true;
        } else if (arg == "--reverse") {
            reverse = true;
        } else if (arg == "--no-detailed") {
            run_detailed = false;
        }
    }

    try {
        gdla::contractions::detail::GPU_Backend::Context gpu_ctx(MPI_COMM_WORLD);
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(gpu_ctx.queue()));
        std::vector<int> atoms(n_atoms);
        P2D::Sizes ao, aux;
        for (int i = 0; i < n_atoms; ++i) {
            atoms[i] = i;
            ao[i] = kAo;
            aux[i] = kAux;
        }
        P2D::Grid grid(MPI_COMM_WORLD, atoms, P2D::Grid::AtomOrder::ById);
        P2D::initialize_device_panels(grid);

        const double scale = 0.05 / std::sqrt(double(n_atoms));
        const auto c_map = build_owned_map(grid, {kAux, kAo, kAo}, 1, scale);
        std::vector<P2D::Map> w_maps, g0_maps, g1_maps;
        w_maps.reserve(n_tau);
        g0_maps.reserve(n_tau);
        g1_maps.reserve(n_tau);
        for (int t = 0; t < n_tau; ++t) {
            w_maps.push_back(build_owned_map(grid, {kAux, kAux}, 10 + t * 3, scale));
            g0_maps.push_back(build_owned_map(grid, {kAo, kAo}, 11 + t * 3, scale * 2.0));
            g1_maps.push_back(build_owned_map(grid, {kAo, kAo}, 12 + t * 3, scale * 2.0));
        }

        if (rank == 0) {
            std::fprintf(stderr, "BENCH_START n=%d ranks=%d grid2d=%dx%d n_tau=%d\n",
                         n_atoms, ranks, grid.nrows(), grid.ncols(), n_tau);
        }

        // Check both signs for every pair, including warm cache reuse.
        std::vector<std::array<P2D::Map, 2>> ref_full(n_tau);
        {
            set_env_str("GDLA_MPI_DENSE_PANEL", "32");
            set_env_str("GDLA_TERM22_3D_GRID", nullptr);
            set_env_str("GDLA_TERM22_3D_MAP", "auto");
            set_env_str("GDLA_TERM22_J_LAYERS", "1");
            set_env_str("GDLA_TERM22_3D_PROFILE", "0");
            P2D::MpiDenseCache ref_cache;
            for (int t = 0; t < n_tau; ++t)
                if (!P2D::try_contract_mpi_dense_cached_pair_device(
                        grid, ao, aux, c_map, w_maps[t], g0_maps[t], g1_maps[t], ref_full[t], ref_cache))
                    throw std::runtime_error("Reference 2D CWCG declined");
        }

        auto cases = build_cases(ranks, panels, all_grids);
        if (reverse) std::reverse(cases.begin(), cases.end());
        for (const auto &bc : cases) {
            set_env_str("GDLA_MPI_DENSE_PANEL", std::to_string(bc.panel).c_str());
            set_env_str("GDLA_TERM22_3D_GRID", bc.grid_str.c_str());
            set_env_str("GDLA_TERM22_3D_MAP", bc.map_str.c_str());
            set_env_str("GDLA_TERM22_J_LAYERS", bc.j_layers_str.c_str());

            // 1. Fresh cache for cold + warm full CWCG with optional synchronized profiling
            P2D::MpiDenseCache cache;
            set_env_str("GDLA_TERM22_3D_PROFILE", profile ? "2" : "0");
            for (int t = 0; t < n_tau; ++t) {
                MPI_Barrier(MPI_COMM_WORLD);
                if (rank == 0) {
                    std::fprintf(stderr, "BENCH_RUN tag=SUMMARY_FULL case=%s_%s_p%d tau=%d phase=%s\n",
                                 bc.grid_str.c_str(), bc.map_str.c_str(), bc.panel, t,
                                 t == 0 ? "cold" : "warm");
                }
                std::array<P2D::Map, 2> out;
                MPI_Barrier(MPI_COMM_WORLD);
                double start = MPI_Wtime();
                if (!P2D::try_contract_mpi_dense_cached_pair_device(
                        grid, ao, aux, c_map, w_maps[t], g0_maps[t], g1_maps[t], out, cache))
                    throw std::runtime_error("Benchmark CWCG declined");
                double elapsed = (MPI_Wtime()-start)*1000.0, worst = 0;
                MPI_Reduce(&elapsed,&worst,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
                if (rank == 0)
                    std::fprintf(stderr,"BENCH_WALL case=%s_%s_p%d tau=%d ms=%.4f profile=%d\n",
                                 bc.grid_str.c_str(), bc.map_str.c_str(), bc.panel, t, worst, int(profile));
                {
                    const auto e0 = compare_maps(grid, out[0], ref_full[t][0]);
                    const auto e1 = compare_maps(grid, out[1], ref_full[t][1]);
                    if (rank == 0) {
                        std::fprintf(stderr,
                            "BENCH_ERR case=%s_%s_p%d tau+:(abs=%.2e,rel=%.2e) tau-:(abs=%.2e,rel=%.2e)\n",
                            bc.grid_str.c_str(), bc.map_str.c_str(), bc.panel,
                            e0.max_abs, e0.max_rel, e1.max_abs, e1.max_rel);
                    }
                    if (e0.max_abs > 1e-10 || e1.max_abs > 1e-10)
                        throw std::runtime_error("Benchmark FP64 accuracy exceeded 1e-10!");
                }
            }

            // 2. Detailed per-stage breakdown under PROFILE=1:
            //    (a) warm Term 22 + full CWCG (reusing existing `cache`)
            //    (b) cold C-cache build (fresh cache, term22_only=true to isolate C3D build cost)
            if (run_detailed) {
                set_env_str("GDLA_TERM22_3D_PROFILE", "1");
                MPI_Barrier(MPI_COMM_WORLD);
                if (rank == 0) {
                    std::fprintf(stderr, "BENCH_RUN tag=DETAIL_WARM case=%s_%s_p%d\n",
                                 bc.grid_str.c_str(), bc.map_str.c_str(), bc.panel);
                }
                {
                    std::array<P2D::Map, 2> out;
                    P2D::try_contract_mpi_dense_cached_pair_device(
                        grid, ao, aux, c_map, w_maps[1 % n_tau], g0_maps[1 % n_tau], g1_maps[1 % n_tau], out, cache);
                }
                // Cold C-cache build breakdown (fresh cache, term22_only=true)
                cache.reset();
                P2D::MpiDenseCache cold_cache;
                MPI_Barrier(MPI_COMM_WORLD);
                if (rank == 0) {
                    std::fprintf(stderr, "BENCH_RUN tag=DETAIL_COLD_T22 case=%s_%s_p%d\n",
                                 bc.grid_str.c_str(), bc.map_str.c_str(), bc.panel);
                }
                {
                    std::array<P2D::Map, 2> out;
                    P2D::try_contract_mpi_term22_only_device(
                        grid, ao, aux, c_map, w_maps[0], g0_maps[0], g1_maps[0], out, &cold_cache);
                }
            }
        }
        if (rank == 0) std::fprintf(stderr, "BENCH_DONE n=%d ranks=%d\n", n_atoms, ranks);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "rank %d BENCH_FAILED: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}

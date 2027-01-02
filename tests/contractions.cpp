#include <gdla/contractions.hpp>
#include <gdla/gdla_config.h>
#include <RI/physics/GW.h>
#include <RI/physics/RPA.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace gdla::contractions;
using Point = std::array<double, 3>;
using Positions = std::map<int, Point>;
const Basis ao{{2, 2}, {4, 1}, {7, 3}, {9, 2}};
const Basis aux{{2, 1}, {4, 2}, {7, 2}, {9, 1}};
const std::array<Point, 3> lattice{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

enum class Field { Coefficients, Screened, Positive, Negative, Bare, Density };

// The distributed inputs also carry empty tensors for absent blocks.
Native input(Field field, int rank = 0, int ranks = 1, bool empty_blocks = false) {
    Native data;
    int pair = 0;
    for (auto [a, na] : ao) {
        for (auto [b, nb] : ao) {
            const int index = pair++;
            const bool primary = index % ranks == rank;
            const bool split = ranks > 1 && field == Field::Coefficients;
            const bool image = split && (index + 1) % ranks == rank;
            if (!primary && !image) continue;
            int role = static_cast<int>(field);
            if ((index + 3 * role) % 11 == 8) {
                if (empty_blocks && primary) data[a][{b, Cell{}}] = RI::Tensor<double>{};
                continue;
            }
            RI::Shape_Vector shape{na, nb};
            if (field == Field::Coefficients) shape = {aux.at(a), na, nb};
            if (field == Field::Screened || field == Field::Bare) shape = {aux.at(a), aux.at(b)};
            RI::Tensor<double> tile(shape);
            for (std::size_t k = 0; k < shape.get_shape_all(); ++k) {
                // Deliberately asymmetric, with different positive/negative G and bare/screened W.
                double sign = (index + int(k) + role) % 3 ? 1 : -1;
                tile.ptr()[k] = sign * (1.0 + (k + 3 * a + 7 * b + 13 * role) % 31) / 31.0;
            }
            // Period-one native inputs may have additive images on different ranks.
            if (split) *tile.data *= 0.5;
            data[a][{b, image ? Cell{1, -1, 0} : Cell{}}] = std::move(tile);
        }
    }
    return data;
}

template<class Solver>
void setup(Solver& solver, MPI_Comm comm) {
    Positions positions;
    for (auto [id, width] : ao) positions[id] = {0.01 * id, 0.0, 0.0};
    solver.set_parallel(comm, positions, lattice, Cell{1, 1, 1});
    solver.set_symmetry(false, {});
}

template<class Solver>
void set_gw(Solver& solver, int rank, int ranks, bool empty = false) {
    solver.set_Cs(input(Field::Coefficients, rank, ranks, empty), 0.0, "basis");
    solver.set_Ws(input(Field::Screened, rank, ranks, empty), 0.0, "screened");
    solver.set_Gs(input(Field::Positive, rank, ranks, empty), 0.0, "green");
    solver.set_Ws(input(Field::Bare, rank, ranks, empty), 0.0, "bare");
    solver.set_Gs(input(Field::Density, rank, ranks, empty), 0.0, "density");
}

template<class Solver>
void set_chi(Solver& solver, int rank, int ranks, bool empty = false) {
    solver.set_Cs(input(Field::Coefficients, rank, ranks, empty), 0.0, "basis");
    solver.set_Gs_pos(input(Field::Positive, rank, ranks, empty), 0.0, "positive");
    solver.set_Gs_neg(input(Field::Negative, rank, ranks, empty), 0.0, "negative");
}

void compare(const Native& local, const Native& serial, int rank, int ranks) {
    int dims[2]{};
    MPI_Dims_create(ranks, 2, dims);
    int valid = 1;
    int expected_on_rank = 0;
    double max_error = 0;
    for (const auto& row : serial) {
        for (const auto& [key, value] : row.second) {
            int i = int(std::distance(ao.begin(), ao.find(row.first)));
            int j = int(std::distance(ao.begin(), ao.find(key.first)));
            if ((i % dims[0]) * dims[1] + (j % dims[1]) != rank) continue;
            ++expected_on_rank;
            const auto found_row = local.find(row.first);
            if (found_row == local.end() || !found_row->second.count(key)) {
                valid = 0;
                continue;
            }
            const auto& actual = found_row->second.at(key);
            if (actual.shape.size() != 2 || value.shape.size() != 2 ||
                actual.shape[0] != value.shape[0] || actual.shape[1] != value.shape[1]) {
                valid = 0;
                continue;
            }
            for (std::size_t k = 0; k < value.shape.get_shape_all(); ++k) {
                const double error = std::abs(value.ptr()[k] - actual.ptr()[k]);
                if (!std::isfinite(error) || error > 1e-12 * std::max(1.0, std::abs(value.ptr()[k])))
                    valid = 0;
                max_error = std::max(max_error, error);
            }
        }
    }
    int actual_count = 0;
    for (const auto& row : local) actual_count += int(row.second.size());
    if (!expected_on_rank || actual_count != expected_on_rank) valid = 0;
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!valid) throw std::runtime_error("LibRI agreement, ownership, or output shape failed");
    if (!rank) std::cout << " max_abs=" << max_error;
}

void check_async_panels() {
    namespace Block = gdla::contractions::detail::BlockCyclic;
    const gdla::contractions::detail::Pair2D_Grid grid(MPI_COMM_WORLD, {2, 4, 7, 9});
    const Block::Layout layout(grid, 3);
    // Partial K panel and, on multi-rank grids, empty local output partitions.
    for (std::size_t k : {0, 35}) {
        Block::Matrix a(layout, 2, k), b(layout, k, 2), c(layout, 2, 2);
        const auto left = [](std::size_t r, std::size_t s) { return double((r + 2 * s) % 7) - 3; };
        const auto right = [](std::size_t s, std::size_t t) { return double((s + 3 * t) % 5) - 2; };
        for (std::size_t i = 0; i < a.local_rows(); ++i)
            for (std::size_t j = 0; j < a.local_cols(); ++j)
                a.local(i, j) = left(a.global_row(i), a.global_col(j));
        for (std::size_t i = 0; i < b.local_rows(); ++i)
            for (std::size_t j = 0; j < b.local_cols(); ++j)
                b.local(i, j) = right(b.global_row(i), b.global_col(j));
        for (std::size_t i = 0; i < c.local_rows(); ++i)
            for (std::size_t j = 0; j < c.local_cols(); ++j)
                c.local(i, j) = 6;
        Block::gemm_cpu(a, b, c, -0.5, 2, true);
        for (std::size_t i = 0; i < c.local_rows(); ++i)
            for (std::size_t j = 0; j < c.local_cols(); ++j) {
                double expected = -3;
                for (std::size_t s = 0; s < k; ++s)
                    expected += left(c.global_row(i), s) * right(s, c.global_col(j));
                if (c.local(i, j) != expected)
                    throw std::runtime_error("Asynchronous CWCG panel GEMM failed");
            }
    }
}

void run(bool gpu, int rank, int ranks) {
    const std::array<std::string, 3> gw_names{"basis", "screened", "green"};
    const std::array<std::string, 3> exx_names{"basis", "bare", "density"};
    const std::array<std::string, 3> chi_names{"basis", "positive", "negative"};

    // A complete, independent serial LibRI call on each rank. Original
    // parallel LibRI may produce overlapping additive output ownership.
    RI::GW<int, int, 3, double> legacy_gw;
    RI::RPA<int, int, 3, double> legacy_chi;
    setup(legacy_gw, MPI_COMM_SELF);
    setup(legacy_chi, MPI_COMM_SELF);
    set_gw(legacy_gw, 0, 1);
    set_chi(legacy_chi, 0, 1);
    legacy_gw.cal_Sigmas(gw_names);
    Native sigma = legacy_gw.Sigmas;
    legacy_gw.cal_Sigmas(exx_names);
    legacy_chi.cal_chi0s(chi_names);
    for (int edge : {0, 2}) {
        GW gw;
        Polarizability chi;
        gw.use_gpu(gpu);
        chi.use_gpu(gpu);
        if (edge) gw.use_dense_blocks(ao, aux, edge);
        else gw.use_atom_pairs(ao, aux);
        chi.use_atom_pairs(ao, aux);
        chi.select_layout(edge);
        setup(gw, MPI_COMM_WORLD);
        setup(chi, MPI_COMM_WORLD);
        set_gw(gw, rank, ranks, true);
        set_chi(chi, rank, ranks, true);
        if (!rank) std::cout << (edge ? "scalar blocks" : "atom pairs") << (gpu ? " GPU" : " CPU");
        gw.cal_Sigmas(gw_names);
        compare(gw.Sigmas, sigma, rank, ranks);
        compare(raw_exchange(gw, exx_names), legacy_gw.Sigmas, rank, ranks);
        chi.cal_chi0s(chi_names);
        compare(chi.chi0s, legacy_chi.chi0s, rank, ranks);
        if (!gpu) {
            const auto dispatch = chi.chi0_dispatch();
            if (std::string_view(dispatch.layout) != (edge ? "block-cyclic" : "atom-pair") ||
                std::string_view(dispatch.transport) != (ranks > 1 ? "host-mpi" : "none"))
                throw std::runtime_error("Incorrect CPU Gamma chi0 dispatch");
        }
        if (!rank) std::cout << '\n';
    }
    if (!gpu) {
        check_async_panels();
        if (ranks > 1) {
            GW inconsistent;
            inconsistent.use_dense_blocks(ao, aux, 3);
            inconsistent.use_dense_panels(2, rank != 0);
            bool rejected = false;
            try {
                setup(inconsistent, MPI_COMM_WORLD);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected) throw std::runtime_error("Inconsistent GW panel options were accepted");
        }
        GW gw;
        gw.use_dense_blocks(ao, aux, 3);
        gw.use_dense_panels(2);
        setup(gw, MPI_COMM_WORLD);
        set_gw(gw, rank, ranks, true);
        if (!rank) std::cout << "scalar blocks CPU, asynchronous panels";
        gw.cal_Sigmas(gw_names);
        compare(gw.Sigmas, sigma, rank, ranks);
        compare(raw_exchange(gw, exx_names), legacy_gw.Sigmas, rank, ranks);
        if (!rank) std::cout << '\n';
    }
}

#if GDLA_HAS_ATOM_PAIR_KERNELS
// Two species, equal AO counts and unequal auxiliary widths. Every rank
// owns all four combinations on a 2x2 grid; both signs are asymmetric.
void check_mixed_gamma(int rank) {
    namespace pair = gdla::contractions::detail::Pair2D;
    namespace loop = gdla::contractions::detail::Loop3;
    const pair::Atoms ids{0, 1, 2, 3, 4, 5, 6, 7};
    const pair::Grid grid(MPI_COMM_WORLD, ids);
    pair::Sizes orbitals, auxiliaries;
    for (int i : ids) {
        orbitals[i] = 22;
        auxiliaries[i] = i < 4 ? 220 : 199;
    }
    auto field = [&](int kind) {
        pair::Map blocks;
        for (int a : grid.row_atoms()) for (int b : grid.col_atoms()) {
            RI::Shape_Vector shape{22, 22};
            if (kind == 0) shape = {auxiliaries.at(a), 22, 22};
            if (kind == 1) shape = {auxiliaries.at(a), auxiliaries.at(b)};
            pair::Tile t(shape);
            for (size_t k = 0; k < shape.get_shape_all(); ++k)
                t.ptr()[k] = (int((k * 17 + a * 11 + b * 31 + kind * 5) % 97) - 48) * 0.001;
            blocks.emplace(std::make_pair(a, b), std::move(t));
        }
        return blocks;
    };
    const auto c = field(0), w = field(1), gp = field(2), gn = field(3);
    const loop::Dims dims{auxiliaries, orbitals, orbitals};
    loop::Contractions cpu(grid, dims, dims, 0, false), gpu(grid, dims, dims, 0, true);
    auto compare_blocks = [&](const pair::Map &ref, const pair::Map &got) {
        if (ref.size() != got.size() || ref.empty()) throw std::runtime_error("Mixed Gamma ownership");
        double error = 0;
        for (const auto &[key, t] : ref) {
            const auto &other = got.at(key);
            if (t.shape.size() != 2 || other.shape.size() != 2 ||
                t.shape[0] != other.shape[0] || t.shape[1] != other.shape[1]) throw std::runtime_error("Mixed Gamma output shape");
            for (size_t i = 0; i < t.shape.get_shape_all(); ++i) {
                const double d = std::abs(t.ptr()[i] - other.ptr()[i]);
                if (!std::isfinite(d)) throw std::runtime_error("Nonfinite mixed Gamma result");
                error = std::max(error, d);
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, grid.comm());
        if (!rank) std::cout << "Mixed Gamma max_abs=" << error << std::endl;
        if (error > 1.e-10) throw std::runtime_error("Mixed Gamma reference mismatch");
    };
    const auto chi = cpu.chi0(c, gp, gn);
    compare_blocks(chi, gpu.chi0(c, gp, gn));
    for (const auto *g : {&gp, &gn}) {
        pair::Map ref, got;
        pair::contract(grid, orbitals, auxiliaries, c, w, *g, ref);
        pair::contract_device(grid, orbitals, auxiliaries, c, w, *g, got);
        compare_blocks(ref, got);
    }
    if (grid.size() > 1) {
        std::array<pair::Map,2> both;
        if (!pair::try_contract_mixed_pair_device(grid, orbitals, auxiliaries, c, w, gp, gn, both))
            throw std::runtime_error("Mixed Gamma pair declined");
        for (int sign = 0; sign < 2; ++sign) {
            pair::Map ref;
            pair::contract(grid, orbitals, auxiliaries, c, w, sign ? gn : gp, ref);
            compare_blocks(ref, both[sign]);
        }
        auto screened = gn;
        if (!rank) screened.erase(screened.begin());
        auto saved = both;
        if (pair::try_contract_mixed_pair_device(grid, orbitals, auxiliaries, c, w, gp, screened, both))
            throw std::runtime_error("Mixed Gamma accepted inconsistent screening");
        for (int sign = 0; sign < 2; ++sign) compare_blocks(saved[sign], both[sign]);
    }
}

void check_gamma_chi0(int rank, bool tiled, bool permuted = false) {
    namespace pair = gdla::contractions::detail::Pair2D;
    namespace loop = gdla::contractions::detail::Loop3;
    pair::Atoms ids{10, 11, 12, 13, tiled ? 27 : 14};
    if (permuted) std::swap(ids.front(), ids[3]);
    const pair::Grid grid(MPI_COMM_WORLD, ids, pair::Grid::AtomOrder::AsGiven);
    pair::Sizes orbitals, auxiliaries;
    pair::Map c, gp, gn;
    for (int a : ids) {
        orbitals[a] = tiled && (a == 11 || a == 13) ? 3 : 2;
        auxiliaries[a] = tiled && (a == 11 || a == 12) ? 2 : 3;
    }
    for (int a : ids) {
        for (int b : ids) {
            if (grid.owner(a,b) != rank) continue;
            const auto na = orbitals.at(a), nb = orbitals.at(b);
            if (a != ids.back() && (a + b) % 4 != 1) {
                pair::Tile tile({auxiliaries.at(a),na,nb});
                for (size_t k = 0; k < tile.shape.get_shape_all(); ++k)
                    tile.ptr()[k] = std::sin(3*a + b + k);
                c.emplace(std::make_pair(a,b), std::move(tile));
            }
            if (std::min(a,b) == 12 && std::max(a,b) == 13) continue;
            pair::Tile pos({na,nb}), neg({na,nb});
            for (size_t i = 0; i < na; ++i) for (size_t j = 0; j < nb; ++j) {
                const auto lo = std::min(3*a+i, 3*b+j), hi = std::max(3*a+i, 3*b+j);
                pos.ptr()[nb*i+j] = std::sin(2*lo + hi);
                neg.ptr()[nb*i+j] = std::cos(lo + 3*hi);
            }
            gp.emplace(std::make_pair(a,b), std::move(pos));
            gn.emplace(std::make_pair(a,b), std::move(neg));
        }
    }
    const loop::Dims dims{auxiliaries, orbitals, orbitals};
    loop::Contractions reference(grid, dims, dims, 0, false), candidate(grid, dims, dims, 0, true);
    gdla::Options chi_opts = gdla::default_options();
    chi_opts.gamma_chi0.dense_mode = tiled ? 0 : 3;
    chi_opts.gamma_chi0.cache = !tiled;
    chi_opts.gamma_chi0.triangle = true;
    chi_opts.gamma_chi0.j_group = tiled ? 1 : 4;
    gdla::ScopedDefaultOptions options_guard(chi_opts);
    auto apply_chi_opts = [&] { gdla::set_default_options(chi_opts); };
    auto compare_chi = [&] {
        Chi0Dispatch dispatch;
        const auto ref = reference.chi0(c, gp, gn), got = candidate.chi0(c, gp, gn, &dispatch);
        const std::string_view transport(dispatch.transport);
        const bool valid_transport = grid.size() == 1 ? transport == "none" :
            transport == "gpu-aware-mpi" || transport == "RCCL" || transport == "NCCL";
        int valid = ref.size() == got.size() && valid_transport &&
            std::string_view(dispatch.layout) == (tiled ? "atom-pair-tiled" : "dense-half-products");
        double error = 0;
        for (const auto &[key, value] : ref) {
            auto found = got.find(key);
            if (found == got.end() || grid.owner(key.first,key.second) != rank ||
                found->second.shape.size() != 2 || found->second.shape[0] != auxiliaries.at(key.first) ||
                found->second.shape[1] != auxiliaries.at(key.second)) {
                valid = 0;
                continue;
            }
            for (size_t k = 0; k < value.shape.get_shape_all(); ++k) {
                const auto delta = std::abs(value.ptr()[k] - found->second.ptr()[k]);
                if (!std::isfinite(delta)) valid = 0;
                error = std::max(error, delta);
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, grid.comm());
        MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, grid.comm());
        if (!valid || error > 1e-11) throw std::runtime_error("Gamma chi0 cache or triangle regression");
    };
    compare_chi(); // symmetric signed G, cold cache
    if (tiled) {
        chi_opts.gamma_chi0.dense_mode = 3;
        apply_chi_opts();
        compare_chi(); // unequal bases reject dense half products
        chi_opts.gamma_chi0.dense_mode = 0;
        apply_chi_opts();
    }
    compare_chi(); // same inputs, warm cache
    if (!tiled) {
        // A diagonal G makes X inherit the holes in C. Different output
        // pairs then have different live J sets within the same group.
        const auto original = gn;
        for (auto it = gn.begin(); it != gn.end();) {
            if (it->first.first != it->first.second) it = gn.erase(it);
            else ++it;
        }
        for (int width : {2, 1, 4}) {
            chi_opts.gamma_chi0.j_group = width;
            apply_chi_opts();
            compare_chi(); // five atoms also exercise a short final group
        }
        chi_opts.gamma_chi0.cache = false;
        apply_chi_opts();
        compare_chi();
        chi_opts.gamma_chi0.cache = true;
        apply_chi_opts();
        gn = original;
    }
    if (grid.owner(10,10) == rank) c.at({10,10}).ptr()[0] += 2.0;
    compare_chi(); // a mutable tile on one rank invalidates all C panels
    if (grid.owner(10,10) == rank) c.erase({10,10});
    compare_chi(); // changed coefficient sparsity
    double original = 0;
    if (grid.owner(10,11) == rank) {
        auto &element = gp.at({10,11}).ptr()[0];
        original = element;
        element += 0.25;
    }
    compare_chi(); // nonsymmetric values with symmetric keys
    if (grid.owner(10,11) == rank)
        gp.at({10,11}).ptr()[0] = original;
    auto removed = gn.extract({10,11});
    compare_chi(); // only the lower G tile is present
    candidate.release_gpu_workspace();
    compare_chi(); // explicit release permits a fresh build on the same grid
    if (tiled) {
        gn.insert(std::move(removed));
        gp.erase({11,10});
        compare_chi(); // only the upper G tile is present
    }
    // Only AO 0 and auxiliary 0 participate. With C_AA=C_BB=1e8,
    // chi_AB=4*C_AA*C_BB*Gplus_AB*Gminus_AB for both orientations.
    c.clear(); gp.clear(); gn.clear();
    for (int a : {10,11}) for (int b : {10,11}) {
        if (grid.owner(a,b) != rank) continue;
        if (a == b) {
            pair::Tile coefficient({auxiliaries.at(a),orbitals.at(a),orbitals.at(b)});
            coefficient.ptr()[0] = 1e8;
            c.emplace(std::make_pair(a,b),std::move(coefficient));
        }
        pair::Tile pos({orbitals.at(a),orbitals.at(b)}), neg({orbitals.at(a),orbitals.at(b)});
        pos.ptr()[0] = a == b ? 1.0 : (a < b ? 1e-16 : 2e-16);
        neg.ptr()[0] = a == b ? 0.0 : 1.0;
        gp.emplace(std::make_pair(a,b),std::move(pos));
        gn.emplace(std::make_pair(a,b),std::move(neg));
    }
    for (bool unit_entry_in_weak_block : {false, true}) {
        if (unit_entry_in_weak_block) {
            // AO 1 does not enter C. Adding a symmetric O(1) entry to the
            // very same block hides AO 0's asymmetry from block-relative tests.
            for (auto &[key, tile] : gp)
                if (key.first != key.second) tile.ptr()[orbitals.at(key.second)+1] = 1.;
        }
        const auto weak = candidate.chi0(c, gp, gn);
        for (int a : {10,11}) {
            const int b = 21-a;
            if (grid.owner(a,b) != rank) continue;
            const double expected = a == 10 ? 4.0 : 8.0;
            if (!(std::abs(weak.at({a,b}).ptr()[0] - expected) < 1e-12))
                throw std::runtime_error("Weak asymmetric Green component was mirrored");
        }
    }
    if (tiled) {
        // An admissible one-ULP asymmetry distinguishes actual mirroring from
        // silently falling back to two independently computed orientations.
        for (auto &[key, tile] : c) tile.ptr()[0] = 1.;
        for (auto &[key, tile] : gp)
            if (key.first != key.second)
                tile.ptr()[0] = key.first < key.second ? 1. : std::nextafter(1., 2.);
        const auto full = reference.chi0(c, gp, gn), upper = candidate.chi0(c, gp, gn);
        if (grid.owner(11,10) == rank &&
            (!(full.at({11,10}).ptr()[0] > 4.) || upper.at({11,10}).ptr()[0] != 4.))
            throw std::runtime_error("Tiled chi0 did not mirror the accepted upper block");
        c.erase({11,11});
        compare_chi(); // a single output owner; other ranks still enter the collectives
    }
    if (!rank) std::cout << (tiled ? "Tiled Gamma chi0 triangle passed\n"
                                  : "Gamma chi0 cache and triangle passed\n");
}
#endif
} // namespace

int main(int argc, char** argv) {
    const bool only_chi = argc == 2 && std::string_view(argv[1]) == "--gamma-chi0";
    // The focused check uses LibGDLA's CPU reference. The general test also
    // calls the LibRI reference, which needs MPI_THREAD_MULTIPLE.
    const int thread_level = only_chi ? MPI_THREAD_FUNNELED : MPI_THREAD_MULTIPLE;
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, thread_level, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        if (provided < thread_level) throw std::runtime_error("Insufficient MPI thread support for the contraction test");
        const bool gpu = argc == 2 && std::string_view(argv[1]) == "--gpu";
        if (!only_chi) run(gpu, rank, ranks);
#if GDLA_HAS_ATOM_PAIR_KERNELS
        if (gpu) check_mixed_gamma(rank);
        if (gpu || only_chi) {
            check_gamma_chi0(rank, false);
            check_gamma_chi0(rank, false, true);
            check_gamma_chi0(rank, true);
        }
#else
        if (only_chi) throw std::runtime_error("Gamma chi0 test requires GPU atom-pair kernels");
#endif
    } catch (const std::exception& e) {
        std::cerr << "rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
}

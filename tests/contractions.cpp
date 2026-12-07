#include <gdla/contractions.hpp>
#include <RI/physics/GW.h>
#include <RI/physics/RPA.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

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
} // namespace

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        if (provided < MPI_THREAD_MULTIPLE) throw std::runtime_error("LibRI reference needs MPI_THREAD_MULTIPLE");
        run(argc == 2 && std::string(argv[1]) == "--gpu", rank, ranks);
    } catch (const std::exception& e) {
        std::cerr << "rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
}

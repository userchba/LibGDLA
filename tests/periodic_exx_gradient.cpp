// Compare the forces and stress of PeriodicEXXGradient with PeriodicEXX on random fields
// that have the symmetry of D, V and dV under the exchange of their two sites.
#include <gdla/contractions/periodic_exx.hpp>
#include <gdla/contractions/periodic_exx_gradient.hpp>
#include <iostream>
#include <random>

namespace {
using namespace gdla::contractions;
using namespace periodic_detail;
using Point = std::array<double, 3>;
using Fields = std::array<Native<double>, 3>;
const Basis ao{{0, 3}, {2, 1}, {5, 4}}, aux{{0, 4}, {2, 5}, {5, 2}};
const std::map<int, Point> positions{{0, {.1, 0, .2}}, {2, {.4, .3, 0}}, {5, {.7, .2, .6}}};
const std::array<Point, 3> lattice{{{1.1, .1, 0}, {0, .9, .2}, {.3, 0, 1.2}}};
const Cell period{3, 2, 4};

// Cells beyond the period are folded by the solvers. A tile lives on one rank.
template<class F>
void each_tile(F&& f) {
    for (const auto& [i, ni] : ao) for (const auto& [j, nj] : ao)
        for (int x = -2; x <= 2; ++x) for (int y = -1; y <= 1; ++y) for (int z = -2; z <= 2; ++z) f(i, j, Cell{x, y, z});
}
Native<double> field(Field f, int seed, double fill, int rank, int ranks) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<double> value(-1, 1), pick(0, 1);
    Native<double> data;
    int seq = 0;
    each_tile([&](int i, int j, Cell r) {
        RI::Tensor<double> t(shape(f, key(i, j, r), ao, aux));
        for (int n = 0; n < count(t.shape); ++n) t.ptr()[n] = value(random);
        const bool on = pick(random) < fill;
        if (on && seq++ % ranks == rank) data[i][{j, r}] = t;
    });
    return data;
}
// t(I,J,R) + sign * t(J,I,-R)^T, complete on every rank and then dealt to the ranks
Native<double> symmetric(Field f, int seed, double fill, double sign, int rank, int ranks) {
    const auto full = field(f, seed, fill, 0, 1);
    Native<double> data;
    int seq = 0;
    each_tile([&](int i, int j, Cell r) {
        const auto find = [&](int a, int b, Cell c) -> const RI::Tensor<double>* {
            const auto row = full.find(a);
            if (row == full.end()) return nullptr;
            const auto t = row->second.find({b, c});
            return t == row->second.end() ? nullptr : &t->second;
        };
        const auto* a = find(i, j, r);
        const auto* b = find(j, i, {-r[0], -r[1], -r[2]});
        if (!a && !b) return;
        RI::Tensor<double> t(shape(f, key(i, j, r), ao, aux));
        for (std::size_t m = 0; m < t.shape[0]; ++m) for (std::size_t n = 0; n < t.shape[1]; ++n)
            t(m, n) = (a ? (*a)(m, n) : 0) + sign * (b ? (*b)(n, m) : 0);
        if (seq++ % ranks == rank) data[i][{j, r}] = t;
    });
    return data;
}
// dM * (R_J - R_I), as in the applications
std::array<Fields, 3> strain(const Fields& d) {
    std::array<Fields, 3> out;
    for (int x = 0; x < 3; ++x) for (const auto& [i, row] : d[x]) for (const auto& [jr, t] : row)
        for (int y = 0; y < 3; ++y) {
            double r = positions.at(jr.first)[y] - positions.at(i)[y];
            for (int e = 0; e < 3; ++e) r += jr.second[e] * lattice[e][y];
            out[x][y][i][jr] = t * r;
        }
    return out;
}

// Returns the number of blocks and the working bytes.
std::pair<std::size_t, std::size_t> check(int rank, int ranks, bool gpu, std::size_t memory) {
    const auto c = field(C, 1, .4, rank, ranks);
    const auto v = symmetric(W, 2, .3, 1, rank, ranks);
    Fields dc, dv;
    for (int x = 0; x < 3; ++x) {
        dc[x] = field(C, 3 + x, .4, rank, ranks);
        dv[x] = symmetric(W, 6 + x, .3, -1, rank, ranks);
    }
    PeriodicEXX<double> reference(ao, aux);
    reference.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    reference.set_Cs(c, 0);
    reference.set_Vs(v, 0);
    reference.set_dCs(dc, 0);
    reference.set_dVs(dv, 0);
    reference.set_dCRs(strain(dc), 0);
    reference.set_dVRs(strain(dv), 0);
    PeriodicEXXGradient<double> solver(ao, aux);
    solver.use_gpu(gpu);
    solver.set_memory(memory);
    solver.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    solver.set_Cs(c, 0);
    solver.set_Vs(v, 0);
    solver.set_dCs(dc);
    solver.set_dVs(dv);
    double error = 0;
    const auto close = [&](double a, double b, double scale, const char* what) {
        const double e = std::abs(a - b) / scale;
        if (!(e < 1e-12)) throw std::runtime_error(std::string(what) + " differs by " + std::to_string(e));
        error = std::max(error, e);
    };
    for (int spin = 0; spin < 2; ++spin) {
        if (spin) solver.release();  // The device copies are loaded again.
        const auto d = symmetric(G, 9 + spin, .3, 1, rank, ranks);
        reference.set_Ds(d, 0);
        reference.cal_Hs();
        reference.cal_force();
        reference.cal_stress();
        solver.run(d, 0);
        close(solver.energy, reference.energy, std::abs(reference.energy), "energy");
        double scale = 0;
        for (int x = 0; x < 3; ++x) for (const auto& [a, f] : reference.force[x]) scale = std::max(scale, std::abs(f));
        for (int x = 0; x < 3; ++x) for (const auto& [a, f] : reference.force[x]) close(solver.force[x].at(a), f, scale, "force");
        scale = 0;
        for (int x = 0; x < 3; ++x) for (int y = 0; y < 3; ++y) scale = std::max(scale, std::abs(reference.stress(x, y)));
        for (int x = 0; x < 3; ++x) for (int y = 0; y < 3; ++y) close(solver.stress(x, y), reference.stress(x, y), scale, "stress");
    }
    if (!rank) std::cout << (gpu ? "gpu" : "cpu") << " units " << solver.units() << " working bytes "
                         << solver.working_bytes() << " largest relative error " << error << std::endl;
    return {solver.units(), solver.working_bytes()};
}
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks, bad = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const bool gpu = argc > 1 && std::string(argv[1]) == "--gpu";
    try {
        const auto whole = check(rank, ranks, gpu, 0);
        // One byte less than the whole atoms need cuts the largest one.
        const auto cut = check(rank, ranks, gpu, whole.second - 1);
        if (cut.first <= whole.first || cut.second >= whole.second)
            throw std::runtime_error("the memory limit did not cut an atom");
        bool refused = false;
        try { check(rank, ranks, gpu, 1000); } catch (const std::invalid_argument&) { refused = true; }
        if (!refused) throw std::runtime_error("accepted a memory limit that cannot hold one block");
    } catch (const std::exception& e) {
        std::cerr << "rank " << rank << ": " << e.what() << std::endl;
        bad = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return bad;
}

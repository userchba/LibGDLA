// A rank-local allocation failure during periodic GW must throw on every rank,
// rather than leave peers waiting in an exchange, and a later call must succeed.
#include <gdla/contractions/periodic_chi0.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <set>
#include <string>

namespace {
std::atomic<std::size_t> fail_bytes{0};
std::atomic<bool> failed{false};
std::atomic<bool> fail_worker{false};
// Count this thread's allocations, or fail its fail_at-th allocation from
// now. Runtime threads keep their own zero copies and are never counted.
thread_local bool counting = false;
thread_local std::size_t counted = 0;
thread_local std::size_t fail_at = 0;

using namespace gdla::contractions;
using Point = std::array<double, 3>;
using Input = PeriodicGW<double>::Native;
using Basis = PeriodicGW<double>::Basis;
using Cell = PeriodicGW<double>::Cell;
const Basis ao{{3, 5}, {8, 7}}, aux{{3, 3}, {8, 4}};
const std::map<int, Point> positions{{3, {0, 0, 0}}, {8, {.5, .5, .5}}};
const std::array<Point, 3> lattice{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
const Cell period{2, 1, 1};

Input fixture(int field, int rank, int ranks, Cell cells = period) {
    Input result;
    int id = 0;
    for (auto [a, p] : ao)
        for (auto [b, q] : ao)
            for (int x = 0; x < cells[0]; ++x, ++id) {
                if (id % ranks != rank) continue;
                RI::Shape_Vector shape{p, q};
                if (field == 0) shape = {aux.at(a), p, q};
                if (field == 1) shape = {aux.at(a), aux.at(b)};
                RI::Tensor<double> t(shape);
                for (std::size_t i = 0; i < shape.get_shape_all(); ++i)
                    t.ptr()[i] = double((id * 7 + i * 3 + field) % 11 + 1) / 13;
                result[a][{b, Cell{x, 0, 0}}] = std::move(t);
            }
    return result;
}

void require_all(bool condition, const char* message) {
    int ok = condition;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!ok) throw std::runtime_error(message);
}

template<class Solver>
void check_setup_failure(Solver& solver, std::size_t bytes, int rank) {
    failed = false;
    if (rank == 0) fail_bytes = bytes;
    bool caught = false;
    try { solver.set_parallel(MPI_COMM_WORLD, positions, lattice, period); }
    catch (const std::exception&) { caught = true; }
    fail_bytes = 0;
    require_all(caught && failed == (rank == 0), "A setup allocation failure did not reach every rank");
}

std::vector<double> flatten(const Input& sigma) {
    std::vector<double> out;
    for (const auto& row : sigma)
        for (const auto& [key, tile] : row.second)
            out.insert(out.end(), tile.ptr(), tile.ptr() + tile.shape.get_shape_all());
    return out;
}
} // namespace

void* operator new(std::size_t count) {
    if (fail_worker.load() && omp_in_parallel() && fail_worker.exchange(false)) {
        failed = true;
        throw std::bad_alloc();
    }
    if (counting) ++counted;
    if (fail_at && --fail_at == 0) {
        failed = true;
        throw std::bad_alloc();
    }
    std::size_t armed = count;
    if (count && fail_bytes.compare_exchange_strong(armed, 0)) {
        failed = true;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(count ? count : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        const std::string mode = argc == 2 ? argv[1] : "";
        if (argc > 2 || (argc == 2 && mode != "--gpu"))
            throw std::runtime_error("usage: periodic_failure_test [--gpu]");
        // The solver, including any GPU context, ends before MPI_Finalize.
        {
            // Two terms per batch give many exchanges for a failure to interrupt.
            PeriodicGW<double> gw(ao, aux, 2);
            gw.use_gpu(!mode.empty());
            check_setup_failure(gw, 3 * sizeof(int), rank);
            check_setup_failure(gw, sizeof(periodic_detail::Comm), rank);
            gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
            gw.set_Cs(fixture(0, rank, ranks), 0, "c");
            gw.set_Ws(fixture(1, rank, ranks), 0, "w");
            gw.set_Gs(fixture(2, rank, ranks), 0, "g");
            gw.cal_Sigmas({"c", "w", "g"});
            const auto expected = flatten(gw.Sigmas);
#if DDLA_HAS_GPU
            if (!mode.empty())
                check_setup_failure(gw, sizeof(periodic_detail::PeriodicLoop3Device<double>), rank);
#endif
            require_all(flatten(gw.Sigmas) == expected, "Failed setup changed the previous Sigma");
            // Tile payload sizes of the inputs, intermediates and Sigma.
            std::set<std::size_t> sizes;
            for (auto [a, p] : ao)
                for (auto [b, q] : ao)
                    for (auto n : {p * q, aux.at(a) * p * q, aux.at(a) * aux.at(b), p * aux.at(b) * q})
                        sizes.insert(n * sizeof(double));
            int fired = 0;
            for (auto bytes : sizes)
                for (int victim = 0; victim < ranks; ++victim) {
                    failed = false;
                    if (rank == victim) fail_bytes = bytes;
                    bool caught = false;
                    try {
                        gw.cal_Sigmas({"c", "w", "g"});
                    } catch (const std::exception&) {
                        caught = true;
                    }
                    fail_bytes = 0;
                    int any = failed;
                    MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                    require_all(caught == bool(any), "A local failure did not reach every rank");
                    fired += any;
                }
            require_all(fired > 0, "No injected allocation failure was reached");
            gw.cal_Sigmas({"c", "w", "g"});
            require_all(flatten(gw.Sigmas) == expected, "Recomputed Sigma differs after failures");
            if (!rank)
                std::printf("Periodic GW failure agreement passed (%s, %d failures)\n",
                            mode.empty() ? "CPU" : mode.c_str() + 2, fired);
            // The names are built once: with the old libstdc++ string ABI each
            // std::string allocates, and that allocation would fail in the caller.
            const std::array<std::string, 3> names{"c", "w", "g"};
            if (mode.empty()) {
                // Fail each allocation of one CPU cal_Sigmas on one rank in turn,
                // the batch scheduler's and the result assembly's included. The
                // call computes a new Sigma from a negated W, and every rank owns
                // blocks that change, so a rank that publishes its new Sigma early
                // is seen. Every rank must throw and keep the previous Sigma, and
                // a later call must publish the new one.
                const std::array<std::string, 3> negated_names{"c", "negated", "g"};
                auto negated = fixture(1, rank, ranks);
                for (auto& row : negated)
                    for (auto& [key, tile] : row.second)
                        for (std::size_t i = 0; i < tile.shape.get_shape_all(); ++i) tile.ptr()[i] = -tile.ptr()[i];
                gw.set_Ws(negated, 0, "negated");
                gw.cal_Sigmas(negated_names);
                const auto changed = flatten(gw.Sigmas);
                require_all(changed != expected, "The negated W did not change every rank's Sigma");
                unsigned long long swept = 0, total = 0;
                for (int victim = 0; victim < ranks; ++victim) {
                    counted = 0;
                    counting = rank == victim;
                    gw.cal_Sigmas(negated_names);
                    counting = false;
                    unsigned long long allocations = counted;
                    MPI_Bcast(&allocations, 1, MPI_UNSIGNED_LONG_LONG, victim, MPI_COMM_WORLD);
                    total += allocations;
                    for (unsigned long long k = 1; k <= allocations; ++k) {
                        gw.cal_Sigmas(names); // Restore the previous Sigma.
                        failed = false;
                        if (rank == victim) fail_at = k;
                        bool caught = false;
                        try { gw.cal_Sigmas(negated_names); }
                        catch (const std::exception&) { caught = true; }
                        fail_at = 0;
                        int any = failed;
                        MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                        require_all(caught == bool(any) && flatten(gw.Sigmas) == expected,
                                    "A Sigma allocation failure did not reach every rank or changed Sigma");
                        swept += any;
                    }
                }
                require_all(swept == total, "Not every counted Sigma allocation failed");
                gw.cal_Sigmas(negated_names);
                require_all(flatten(gw.Sigmas) == changed, "The retry did not publish the new Sigma");
                if (!rank)
                    std::printf("Periodic GW allocation sweep passed (CPU, %llu of %llu allocations)\n",
                                swept, total);
            } else {
                // The GPU route clears Sigma before it runs. Target the middle
                // of the Sigma download allocations so minor host allocation
                // jitter inside async GPU event/driver runtimes cannot overshoot
                // the download phase. A failure there on one rank must throw on
                // every rank and leave every rank without a Sigma, and a later
                // call must succeed.
                require_all(!expected.empty(), "Every rank must own Sigma blocks");
                for (int victim = 0; victim < ranks; ++victim) {
                    gw.cal_Sigmas_device(names);
                    counted = 0;
                    counting = rank == victim;
                    gw.download_Sigmas();
                    counting = false;
                    const std::size_t dl_allocs = counted;
                    require_all(rank != victim || dl_allocs > 0, "Sigma download performed no host allocations");
                    counted = 0;
                    counting = rank == victim;
                    gw.cal_Sigmas(names);
                    counting = false;
                    const std::size_t last = counted;
                    const std::size_t target = last > dl_allocs / 2 ? last - dl_allocs / 2 : last;
                    failed = false;
                    if (rank == victim) fail_at = target;
                    bool caught = false;
                    try { gw.cal_Sigmas(names); }
                    catch (const std::exception&) { caught = true; }
                    fail_at = 0;
                    require_all(caught && failed == (rank == victim) && gw.Sigmas.empty(),
                                "A Sigma download failure did not reach every rank or left a Sigma");
                    gw.cal_Sigmas(names);
                    require_all(flatten(gw.Sigmas) == expected, "Recomputed Sigma differs after a download failure");
                }
                if (!rank) std::printf("Periodic GW download failure and retry passed (GPU)\n");
            }
        }
        {
            PeriodicPolarizability<double> chi(ao, aux);
            chi.use_gpu(!mode.empty());
            check_setup_failure(chi, 4 * sizeof(int), rank);
            check_setup_failure(chi, sizeof(periodic_detail::Comm), rank);
            chi.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
            chi.set_Cs(fixture(0, rank, ranks), 0);
            chi.set_Gs_pos(fixture(2, rank, ranks), 0);
            chi.set_Gs_neg(fixture(2, rank, ranks), 0);
            chi.cal_chi0s();
            const auto expected = flatten(chi.chi0s);
            check_setup_failure(chi, sizeof(periodic_detail::Comm), rank);
            require_all(flatten(chi.chi0s) == expected, "Failed setup changed the previous chi0");
            chi.cal_chi0s();
            require_all(flatten(chi.chi0s) == expected, "Recomputed chi0 differs after a setup failure");
            if (!rank) std::printf("Periodic chi0 setup failure and retry passed\n");
            {
                // The last allocation of set_Cs stores a new C. A failure there on
                // one rank must throw on every rank and store the C on none.
                const auto c = fixture(0, rank, ranks);
                for (int victim = 0; victim < ranks; ++victim) {
                    counted = 0;
                    counting = rank == victim;
                    chi.set_Cs(c, 0, "next");
                    counting = false;
                    const std::size_t last = counted;
                    chi.free_Cs("next");
                    failed = false;
                    if (rank == victim) fail_at = last;
                    bool caught = false;
                    try { chi.set_Cs(c, 0, "next"); }
                    catch (const std::exception&) { caught = true; }
                    fail_at = 0;
                    require_all(caught && failed == (rank == victim), "A set_Cs failure did not reach every rank");
                    caught = false;
                    try { chi.cal_chi0s({"next", "", ""}); }
                    catch (const std::exception&) { caught = true; }
                    require_all(caught, "chi0 used a C that failed to store");
                    chi.set_Cs(c, 0, "next");
                    chi.cal_chi0s({"next", "", ""});
                    require_all(flatten(chi.chi0s) == expected, "chi0 differs after a set_Cs failure");
                    chi.free_Cs("next");
                }
                if (!rank) std::printf("Periodic chi0 set_Cs failure and retry passed\n");
            }
            if (mode.empty()) {
                // The default test uses one thread; exercise an actual worker region.
                const int threads = omp_get_max_threads();
                omp_set_num_threads(2);
                failed = false;
                fail_worker = rank == 0;
                bool caught = false;
                try { chi.cal_chi0s(); }
                catch (const std::exception&) { caught = true; }
                fail_worker = false;
                require_all(caught && failed == (rank == 0), "A chi0 worker allocation failure did not reach every rank");
                require_all(flatten(chi.chi0s) == expected, "A chi0 worker failure changed the previous output");
                chi.cal_chi0s();
                require_all(flatten(chi.chi0s) == expected, "Recomputed chi0 differs after a worker failure");
                omp_set_num_threads(threads);
                if (!rank) std::printf("Periodic chi0 worker failure and retry passed\n");
            }
        }
        if (mode.empty() && ranks > 1) {
            // CPU shared X. Each atom's X spans two panels here, so every rank
            // produces panels. A failure before or after the X broadcasts must
            // throw on every rank, keep the previous output and allow a retry.
            const Cell cells{24, 1, 1};
            PeriodicPolarizability<double> chi(ao, aux);
            chi.use_translation_grid(true, true);
            chi.set_parallel(MPI_COMM_WORLD, positions, lattice, cells);
            chi.set_Cs(fixture(0, rank, ranks, cells), 0);
            chi.set_Gs_pos(fixture(2, rank, ranks, cells), 0);
            chi.set_Gs_neg(fixture(2, rank, ranks, cells), 0);
            chi.cal_chi0s();
            require_all(chi.last_dispatch().shared_x, "CPU chi0 did not share X");
            const auto expected = flatten(chi.chi0s);
            // Payload sizes of C, X, Y and chi0 tiles.
            std::set<std::size_t> sizes;
            for (auto [a, p] : ao)
                for (auto [b, q] : ao)
                    for (auto n : {aux.at(a) * p * q, aux.at(a) * aux.at(b)})
                        sizes.insert(n * sizeof(double));
            int fired = 0;
            for (auto bytes : sizes)
                for (int victim = 0; victim < ranks; ++victim) {
                    failed = false;
                    if (rank == victim) fail_bytes = bytes;
                    bool caught = false;
                    try { chi.cal_chi0s(); }
                    catch (const std::exception&) { caught = true; }
                    fail_bytes = 0;
                    int any = failed;
                    MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                    require_all(caught == bool(any), "A shared-X chi0 failure did not reach every rank");
                    require_all(flatten(chi.chi0s) == expected, "A shared-X chi0 failure changed the output");
                    fired += any;
                }
            require_all(fired > 0, "No injected shared-X chi0 failure was reached");
            const int threads = omp_get_max_threads();
            omp_set_num_threads(2);
            failed = false;
            fail_worker = rank == 0;
            bool caught = false;
            try { chi.cal_chi0s(); }
            catch (const std::exception&) { caught = true; }
            fail_worker = false;
            omp_set_num_threads(threads);
            require_all(caught && failed == (rank == 0) && flatten(chi.chi0s) == expected,
                        "A shared-X chi0 worker failure did not reach every rank or changed the output");
            chi.cal_chi0s();
            require_all(chi.last_dispatch().shared_x && flatten(chi.chi0s) == expected,
                        "Recomputed shared-X chi0 differs after failures");
            if (!rank) std::printf("Periodic chi0 shared-X failure agreement passed (CPU, %d failures)\n", fired + 1);
        }
        MPI_Finalize();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rank %d: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}

// A rank-local allocation failure during periodic GW must throw on every rank,
// rather than leave peers waiting in an exchange, and a later call must succeed.
#include <gdla/contractions/periodic_chi0.hpp>
#include <gdla/contractions/periodic_loop3.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <new>
#include <omp.h>
#include <set>
#include <string>
#include <unistd.h>

namespace {
std::atomic<std::size_t> fail_bytes{0};
std::atomic<bool> failed{false};
std::atomic<bool> fail_worker{false};
// Count this thread's allocations, or fail its fail_at-th allocation from
// now. Runtime threads keep their own zero copies and are never counted.
thread_local bool counting = false;
thread_local std::size_t counted = 0;
thread_local std::size_t fail_at = 0;
thread_local std::size_t arm_bytes = 0;
thread_local std::size_t arm_fail_bytes = 0;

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

std::size_t max_tile_bytes(const Input& m) {
    std::size_t best = 0;
    for (const auto& [a, row] : m)
        for (const auto& [br, tile] : row)
            best = std::max(best, tile.shape.get_shape_all() * sizeof(double));
    return best;
}

Input deep_copy(const Input& src) {
    Input dst;
    for (const auto& [a, row] : src) {
        for (const auto& [br, tile] : row) {
            RI::Tensor<double> copy(tile.shape);
            std::copy_n(tile.ptr(), tile.shape.get_shape_all(), copy.ptr());
            dst[a].emplace(br, std::move(copy));
        }
    }
    return dst;
}

struct HandleGuard {
    ddla::DdlaHandle_t handle = nullptr;
    ~HandleGuard() {
        if (handle) ddla::ddlaDestroy(handle);
    }
};

gdla::Axis make_ao_axis() {
    int total = 0;
    for (const auto& [_, w] : ao) total += int(w);
    return gdla::Axis::fixed(total, 4);
}

void fill_matrix_constant(gdla::Matrix<double>& mat, double v) {
    for (int r = 0; r < mat.rows().blocks(); ++r) {
        for (int c = 0; c < mat.cols().blocks(); ++c) {
            if (mat.owner(r, c) != mat.grid().rank() || !mat.stored_side(r, c)) continue;
            auto tile = gdla::make_tile<double>(mat.physical_rows(r), mat.physical_cols(c));
            std::fill_n(tile.ptr(), tile.data->size(), v);
            mat.set_tile_by_id(mat.rows().id(r), mat.cols().id(c), tile);
        }
    }
}

std::vector<double> read_matrix_local_flat(const gdla::Matrix<double>& mat) {
    std::vector<double> out;
    for (int r = 0; r < mat.rows().blocks(); ++r) {
        for (int c = 0; c < mat.cols().blocks(); ++c) {
            if (mat.owner(r, c) != mat.grid().rank() || !mat.stored_side(r, c)) continue;
            auto tile = mat.local_tile(r, c);
            for (int i = 0; i < mat.rows().width(r); ++i)
                for (int j = 0; j < mat.cols().width(c); ++j)
                    out.push_back(tile(i, j));
        }
    }
    return out;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return 1e30;
    double err = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) err = std::max(err, std::abs(a[i] - b[i]));
    return err;
}

double max_abs_vec(const std::vector<double>& a) {
    double v = 0.0;
    for (double x : a) v = std::max(v, std::abs(x));
    return v;
}

// Discards standard error, such as the memory report of every chi0 call, for its lifetime.
class QuietStderr {
public:
    QuietStderr() {
        std::fflush(stderr);
        saved_ = dup(2);
        const int null = open("/dev/null", O_WRONLY);
        dup2(null, 2);
        close(null);
    }
    ~QuietStderr() {
        std::fflush(stderr);
        dup2(saved_, 2);
        close(saved_);
    }
private:
    int saved_;
};

// Bytes the chi0 ledger holds in the buffers that live only during a call.
long long chi0_call_bytes() {
    using periodic_detail::ChiBuffer;
    const auto& ledger = periodic_detail::ChiMemoryLedger::instance();
    long long held = 0;
    for (auto b : {ChiBuffer::CFetch, ChiBuffer::G, ChiBuffer::XRound, ChiBuffer::Y, ChiBuffer::Output,
                   ChiBuffer::Scratch, ChiBuffer::DeviceX, ChiBuffer::DeviceY, ChiBuffer::DeviceOut})
        held += ledger.current(b);
    return held;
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
    if (arm_bytes && count == arm_bytes) {
        arm_bytes = 0;
        fail_bytes = arm_fail_bytes;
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
        std::string mode;
        gdla::Options cli_opts;
        for (int arg = 1; arg < argc; ++arg) {
            const std::string flag = argv[arg];
            if (flag == "--gpu") mode = flag;
            else if (flag == "--compact") cli_opts.periodic_gw.compact_gpu = true;
            else throw std::runtime_error("usage: periodic_failure_test [--gpu] [--compact]");
        }
        gdla::ScopedDefaultOptions cli_guard(cli_opts);
        // The solver, including any GPU context, ends before MPI_Finalize.
        {
            // Two terms per batch give many exchanges for a failure to interrupt.
            PeriodicGW<double> gw(ao, aux, 2);
            gw.use_gpu(!mode.empty());
            // Loop3 compares the atom id and three dimensions on each side.
            check_setup_failure(gw, positions.size() * 7 * sizeof(int), rank);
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

                // Sweep the paired call as well, including the two result
                // assemblies and lookups of names too long for small strings.
                if (gw.can_try_Sigmas_pair()) {
                    const std::string c_tag(48, 'c');
                    const std::array<std::string, 2> signs{"g", std::string(48, 'g')};
                    gw.set_Cs(fixture(0, rank, ranks), 0, c_tag);
                    gw.set_Gs(fixture(3, rank, ranks), 0, signs[1]);
                    gw.cal_Sigmas({c_tag, names[1], signs[1]});
                    const auto other = flatten(gw.Sigmas);
                    gw.cal_Sigmas(negated_names);
                    std::array<Input, 2> output;
                    auto run_pair = [&] {
                        return gw.try_cal_Sigmas_pair(c_tag, names[1], signs, output);
                    };
                    // Paired Close22 can form WC first. Check the result
                    // against separate signs, then require bitwise retries
                    // of the same paired operation after injected failures.
                    require_all(run_pair(), "Missing paired reference");
                    const auto plus = flatten(output[0]), minus = flatten(output[1]);
                    auto agrees = [](const auto& a, const auto& b) {
                        if (a.size() != b.size()) return false;
                        for (std::size_t i = 0; i < a.size(); ++i)
                            if (!(std::abs(a[i] - b[i]) <= 1.e-10)) return false;
                        return true;
                    };
                    require_all(agrees(plus, expected) && agrees(minus, other),
                                "Paired result differs from separate signs");
                    swept = total = 0;
                    for (int victim = 0; victim < ranks; ++victim) {
                        counted = 0;
                        counting = rank == victim;
                        const bool ran = run_pair();
                        counting = false;
                        unsigned long long allocations = counted;
                        MPI_Bcast(&allocations, 1, MPI_UNSIGNED_LONG_LONG, victim, MPI_COMM_WORLD);
                        require_all(ran && allocations && flatten(output[0]) == plus &&
                                    flatten(output[1]) == minus, "Invalid signed reference");
                        total += allocations;
                        output = {gw.Sigmas, gw.Sigmas};
                        for (unsigned long long k = 1; k <= allocations; ++k) {
                            failed = false;
                            if (rank == victim) fail_at = k;
                            bool caught = false;
                            try { run_pair(); }
                            catch (const std::exception&) { caught = true; }
                            fail_at = 0;
                            require_all(caught && failed == (rank == victim) &&
                                        flatten(output[0]) == changed && flatten(output[1]) == changed &&
                                        flatten(gw.Sigmas) == changed,
                                        "A paired allocation failure split ranks or published a partial Sigma");
                            ++swept;
                        }
                    }
                    require_all(run_pair() && flatten(output[0]) == plus && flatten(output[1]) == minus &&
                                flatten(gw.Sigmas) == changed, "Paired retry changed the wrong Sigma");
                    if (!rank) std::printf("Periodic GW pair retry passed (CPU, %llu of %llu allocations)\n",
                                           swept, total);
                }
            } else {
                // Runtime allocations can vary across GPU calls. Arm on the
                // host download buffer and fail a tile allocation during
                // assembly, just as in the Loop3 replace test below.
                const auto sigma_tile_bytes = max_tile_bytes(gw.Sigmas);
                require_all(!expected.empty() && sigma_tile_bytes, "Every rank must own Sigma blocks");
                for (int victim = 0; victim < ranks; ++victim) {
                    failed = false;
                    if (rank == victim) {
                        arm_bytes = expected.size() * sizeof(double);
                        arm_fail_bytes = sigma_tile_bytes;
                    }
                    bool caught = false;
                    try { gw.cal_Sigmas(names); }
                    catch (const std::exception&) { caught = true; }
                    arm_bytes = 0;
                    arm_fail_bytes = 0;
                    fail_bytes = 0;
                    require_all(caught && failed == (rank == victim) && gw.Sigmas.empty(),
                                "A Sigma download failure did not reach every rank or left a Sigma");
                    gw.cal_Sigmas(names);
                    require_all(flatten(gw.Sigmas) == expected, "Recomputed Sigma differs after a download failure");
                }
                // P1-3 regression: rank-local allocation failure inside PeriodicGW::download_Sigmas()
                // must throw collectively without splitting host Sigma availability, so an immediate
                // export_Sigmas(cpu_mat) rejects collectively without deadlock or sentinel mutation,
                // and a subsequent download_Sigmas() + export_Sigmas(cpu_mat) succeeds.
                {
                    HandleGuard cpu_guard;
                    ddla::DDLA_CHECK(ddla::ddlaInit(cpu_guard.handle, ddla::DdlaBackend::CPU));
                    ddla::DDLA_CHECK(ddla::ddlaSet(cpu_guard.handle, MPI_COMM_WORLD, 1, ranks));
                    const gdla::Grid cpu_grid(cpu_guard.handle);
                    const gdla::Axis ao_ax = make_ao_axis();
                    gdla::Matrix<double> cpu_s(cpu_grid, gdla::Storage::Dense, gdla::Partition::Fixed, ao_ax, ao_ax);

                    gw.cal_Sigmas(names);
                    gw.export_Sigmas(cpu_s, Cell{0, 0, 0});
                    const auto cpu_ref_flat = read_matrix_local_flat(cpu_s);
                    double local_max = max_abs_vec(cpu_ref_flat), global_max = 0.0;
                    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                    require_all(global_max > 1e-3, "Reference CPU Sigma Matrix must be nonzero");

                    for (int victim = 0; victim < ranks; ++victim) {
                        gw.cal_Sigmas_device(names);
                        counted = 0;
                        counting = rank == victim;
                        gw.download_Sigmas();
                        counting = false;
                        unsigned long long dl_allocs = counted;
                        MPI_Bcast(&dl_allocs, 1, MPI_UNSIGNED_LONG_LONG, victim, MPI_COMM_WORLD);
                        require_all(dl_allocs > 0, "download_Sigmas performed no host allocations");

                        const std::array<unsigned long long, 3> fail_points{
                            1ULL, std::max(1ULL, dl_allocs / 2ULL), dl_allocs
                        };
                        for (unsigned long long k : fail_points) {
                            gw.cal_Sigmas_device(names);
                            fill_matrix_constant(cpu_s, 9.25);
                            const auto sentinel_flat = read_matrix_local_flat(cpu_s);

                            failed = false;
                            if (rank == victim) fail_at = static_cast<std::size_t>(k);
                            bool dl_caught = false;
                            try { gw.download_Sigmas(); }
                            catch (const std::exception&) { dl_caught = true; }
                            fail_at = 0;
                            require_all(dl_caught && failed == (rank == victim) && gw.Sigmas.empty(),
                                        "download_Sigmas rank-local failure broke agreement or published partial Sigmas");

                            bool exp_rejected = false;
                            try { gw.export_Sigmas(cpu_s, Cell{0, 0, 0}); }
                            catch (const std::logic_error&) { exp_rejected = true; }
                            require_all(exp_rejected && read_matrix_local_flat(cpu_s) == sentinel_flat,
                                        "export_Sigmas after failed download_Sigmas did not reject collectively or mutated sentinel");

                            gw.download_Sigmas();
                            require_all(flatten(gw.Sigmas) == expected,
                                        "Retry download_Sigmas mismatched expected Sigma");
                            gw.export_Sigmas(cpu_s, Cell{0, 0, 0});
                            require_all(max_abs_diff(read_matrix_local_flat(cpu_s), cpu_ref_flat) <= 1e-11 * (1.0 + global_max),
                                        "export_Sigmas after retry download_Sigmas mismatched reference");
                        }
                    }

                    // Genuine empty contraction: export_Sigmas(cpu_s) rejects before download_Sigmas(),
                    // and exports zero after download_Sigmas().
                    const std::string empty_w_name = "empty_w";
                    const std::array<std::string, 3> empty_w_names{"c", "empty_w", "g"};
                    gw.set_Ws(Input{}, 0.0, empty_w_name);
                    gw.cal_Sigmas_device(empty_w_names);
                    fill_matrix_constant(cpu_s, 9.25);
                    const auto sentinel_flat = read_matrix_local_flat(cpu_s);
                    bool exp_rejected = false;
                    try { gw.export_Sigmas(cpu_s, Cell{0, 0, 0}); }
                    catch (const std::logic_error&) { exp_rejected = true; }
                    require_all(exp_rejected && read_matrix_local_flat(cpu_s) == sentinel_flat,
                                "Empty device-only Sigma must reject CPU export before download_Sigmas");
                    gw.download_Sigmas();
                    require_all(gw.Sigmas.empty(), "Empty contraction download_Sigmas must leave Sigmas empty");
                    gw.export_Sigmas(cpu_s, Cell{0, 0, 0});
                    require_all(max_abs_vec(read_matrix_local_flat(cpu_s)) == 0.0,
                                "Empty contraction export_Sigmas after download_Sigmas must zero CPU Matrix");
                    gw.free_Ws(empty_w_name);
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
        {
            // PeriodicLoop3 failure injection covering P1-2, P1-6, P1-7, P1-8, P1-9.
            using Pattern = PeriodicLoop3<double>::Pattern;
            using Link = PeriodicLoop3<double>::Link;
            const std::vector<Pattern> pats{Pattern::a0b0_a2b2, Pattern::a0b0_a1b1};

            PeriodicLoop3<double> loop3(ao, aux, 2);
            loop3.use_gpu(!mode.empty());
            loop3.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
            const auto c_in = fixture(0, rank, ranks);
            const auto w_in = fixture(1, rank, ranks);
            const auto g_in = fixture(2, rank, ranks);
            loop3.set_AB(c_in, 0.0);
            loop3.set_tensor(Link::a0b0, w_in, 0.0);
            loop3.set_tensor(Link::a1b1, g_in, 0.0);
            loop3.set_tensor(Link::a2b2, g_in, 0.0);

            const Input base = loop3.cal_loop3(Pattern::a0b0_a2b2);
            const auto base_flat = flatten(base);
            Input expected_sum = deep_copy(base);
            loop3.cal_loop3(pats, expected_sum, 0.5);
            const auto expected_sum_flat = flatten(expected_sum);
            require_all(expected_sum_flat != base_flat, "Loop3 accumulation must change the output");

            if (mode.empty()) {
                // P1-9: Full allocation sweep of distribute_shaped via set_tensor on CPU.
                // Build std::string outside the armed region so old libstdc++ ABI never fails in the caller.
                const std::string w_tmp_name = "w_tmp";
                const std::array<std::string, 4> w_tmp_probe{"", "", "w_tmp", ""};
                const std::map<Link, std::string> empty_names{};
                unsigned long long set_swept = 0, set_total = 0;
                for (int victim = 0; victim < ranks; ++victim) {
                    counted = 0;
                    counting = rank == victim;
                    loop3.set_tensor(Link::a0b0, w_in, 0.0, w_tmp_name);
                    counting = false;
                    loop3.free_tensor(Link::a0b0, w_tmp_name);
                    unsigned long long allocs = counted;
                    MPI_Bcast(&allocs, 1, MPI_UNSIGNED_LONG_LONG, victim, MPI_COMM_WORLD);
                    set_total += allocs;
                    for (unsigned long long k = 1; k <= allocs; ++k) {
                        failed = false;
                        if (rank == victim) fail_at = k;
                        bool caught = false;
                        try { loop3.set_tensor(Link::a0b0, w_in, 0.0, w_tmp_name); }
                        catch (const std::exception&) { caught = true; }
                        fail_at = 0;
                        int any = failed;
                        MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                        require_all(caught == bool(any), "A set_tensor/distribute_shaped failure did not reach every rank");
                        bool missing = false;
                        try { (void)loop3.cal_loop3(Pattern::a0b0_a2b2, w_tmp_probe); }
                        catch (const std::logic_error&) { missing = true; }
                        require_all(missing, "Failed set_tensor leaked field onto some rank");
                        set_swept += any;
                    }
                }
                require_all(set_swept == set_total && set_total > 0, "Not every set_tensor allocation failed");
                loop3.set_tensor(Link::a0b0, w_in, 0.0, w_tmp_name);
                loop3.free_tensor(Link::a0b0, w_tmp_name);

                // P1-6: Full allocation sweep of accumulating cal_loop3 on CPU with shared-buffer alias check.
                unsigned long long acc_swept = 0, acc_total = 0;
                for (int victim = 0; victim < ranks; ++victim) {
                    Input probe = deep_copy(base);
                    counted = 0;
                    counting = rank == victim;
                    loop3.cal_loop3(pats, probe, 0.5, empty_names);
                    counting = false;
                    unsigned long long allocs = counted;
                    MPI_Bcast(&allocs, 1, MPI_UNSIGNED_LONG_LONG, victim, MPI_COMM_WORLD);
                    acc_total += allocs;
                    for (unsigned long long k = 1; k <= allocs; ++k) {
                        Input acc = deep_copy(base);
                        Input alias = acc; // Shares RI::Tensor data pointers with acc.
                        failed = false;
                        if (rank == victim) fail_at = k;
                        bool caught = false;
                        try { loop3.cal_loop3(pats, acc, 0.5, empty_names); }
                        catch (const std::exception&) { caught = true; }
                        fail_at = 0;
                        int any = failed;
                        MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                        require_all(caught == bool(any) &&
                                    flatten(acc) == base_flat &&
                                    flatten(alias) == base_flat,
                                    "CPU accumulating Loop3 failure broke agreement or mutated acc/alias");
                        acc_swept += any;
                    }
                }
                require_all(acc_swept == acc_total && acc_total > 0, "Not every Loop3 accumulation allocation failed");
                Input acc = deep_copy(base);
                Input alias = acc;
                loop3.cal_loop3(pats, acc, 0.5);
                require_all(flatten(acc) == expected_sum_flat && flatten(alias) == base_flat,
                            "CPU accumulating Loop3 retry mismatched or mutated shared alias");
                if (!rank)
                    std::printf("Periodic Loop3 allocation sweep passed (CPU, %llu set_tensor + %llu accum allocations)\n",
                                set_swept, acc_swept);
            } else {
                // P1-7: Cold build_gpu_plan allocation failure on rank 0 must throw collectively
                // without leaving split-brain cached plan state across ranks.
                {
                    PeriodicLoop3<double> cold(ao, aux, 2);
                    cold.use_gpu(true);
                    cold.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
                    cold.set_AB(c_in, 0.0);
                    cold.set_tensor(Link::a0b0, w_in, 0.0);
                    cold.set_tensor(Link::a1b1, g_in, 0.0);
                    cold.set_tensor(Link::a2b2, g_in, 0.0);
                    // Inject failures in early host-only planning / build_gpu_plan allocations before GPU calls.
                    for (std::size_t k : {std::size_t(1), std::size_t(10), std::size_t(30), std::size_t(60)}) {
                        failed = false;
                        if (rank == 0) fail_at = k;
                        bool caught = false;
                        try { cold.cal_loop3_device(pats); }
                        catch (const std::exception&) { caught = true; }
                        fail_at = 0;
                        require_all(caught && failed == (rank == 0),
                                    "GPU build_gpu_plan failure did not reach every rank");
                    }
                    // Retry must succeed collectively without split-brain hang.
                    cold.cal_loop3_device(pats);
                    Input rep_ref = cold.download_result();
                    require_all(!flatten(rep_ref).empty(), "GPU cold retry produced empty result");
                }

                // P1-6 & P1-2: GPU accumulating cal_loop3 tail download/commit failure + alias protection.
                // Trigger arm_bytes on output_arena->download()'s host buffer allocation, then fail
                // on the largest local tile allocation inside commit_host_output (strictly after GPU sync).
                const std::map<Link, std::string> empty_names{};
                const PeriodicLoop3<double>::RoleNames empty_role_names{};
                const std::size_t acc_tile_bytes = max_tile_bytes(base);
                require_all(!expected_sum_flat.empty() && expected_sum_flat.size() == base_flat.size() && acc_tile_bytes > 0,
                            "Every rank must own Loop3 accumulation blocks");
                for (int victim = 0; victim < ranks; ++victim) {
                    {
                        Input warm = deep_copy(base);
                        loop3.cal_loop3(pats, warm, 0.5, empty_names);
                        require_all(flatten(warm) == expected_sum_flat,
                                    "GPU accumulating Loop3 warm-up mismatched");
                    }

                    Input acc = deep_copy(base);
                    Input alias = acc;
                    failed = false;
                    if (rank == victim) {
                        arm_bytes = expected_sum_flat.size() * sizeof(double);
                        arm_fail_bytes = acc_tile_bytes;
                    }
                    bool caught = false;
                    try { loop3.cal_loop3(pats, acc, 0.5, empty_names); }
                    catch (const std::exception&) { caught = true; }
                    arm_bytes = 0;
                    arm_fail_bytes = 0;
                    fail_bytes = 0;
                    require_all(caught && failed == (rank == victim) &&
                                flatten(acc) == base_flat &&
                                flatten(alias) == base_flat,
                                "GPU accumulating Loop3 download failure broke agreement or mutated acc/alias");
                    bool dl_rejected = false;
                    try { (void)loop3.download_result(); }
                    catch (const std::logic_error&) { dl_rejected = true; }
                    require_all(dl_rejected, "Failed GPU accumulating Loop3 left valid device result");

                    loop3.cal_loop3(pats, acc, 0.5, empty_names);
                    require_all(flatten(acc) == expected_sum_flat && flatten(alias) == base_flat,
                                "GPU accumulating Loop3 retry mismatched or mutated alias");
                    dl_rejected = false;
                    try { (void)loop3.download_result(); }
                    catch (const std::logic_error&) { dl_rejected = true; }
                    require_all(dl_rejected, "Accumulating GPU Loop3 must keep device result invalid");
                }

                // P1-2: GPU non-accumulating cal_loop3_replace tail download failure must not publish result_arena_.
                for (int victim = 0; victim < ranks; ++victim) {
                    loop3.cal_loop3_device(pats, empty_names);
                    const Input dev_ref = loop3.download_result();
                    const auto dev_expected = flatten(dev_ref);
                    const std::size_t rep_tile_bytes = max_tile_bytes(dev_ref);
                    require_all(!dev_expected.empty() && rep_tile_bytes > 0, "Every rank must own Loop3 replace blocks");
                    {
                        Input warm = deep_copy(base);
                        loop3.cal_loop3_replace(pats.data(), pats.size(), warm, empty_role_names);
                        require_all(flatten(warm) == dev_expected,
                                    "GPU cal_loop3_replace warm-up mismatched");
                    }

                    Input rep = deep_copy(base);
                    failed = false;
                    if (rank == victim) {
                        arm_bytes = dev_expected.size() * sizeof(double);
                        arm_fail_bytes = rep_tile_bytes;
                    }
                    bool caught = false;
                    try { loop3.cal_loop3_replace(pats.data(), pats.size(), rep, empty_role_names); }
                    catch (const std::exception&) { caught = true; }
                    arm_bytes = 0;
                    arm_fail_bytes = 0;
                    fail_bytes = 0;
                    require_all(caught && failed == (rank == victim) && flatten(rep) == base_flat,
                                "GPU cal_loop3_replace download failure broke agreement or mutated rep");
                    bool dl_rejected = false;
                    try { (void)loop3.download_result(); }
                    catch (const std::logic_error&) { dl_rejected = true; }
                    require_all(dl_rejected, "Failed GPU cal_loop3_replace published device result prematurely");

                    loop3.cal_loop3_replace(pats.data(), pats.size(), rep, empty_role_names);
                    require_all(flatten(rep) == dev_expected &&
                                flatten(loop3.download_result()) == dev_expected,
                                "GPU cal_loop3_replace retry did not restore host and device results");
                }

#if DDLA_HAS_GPU
                // P1-1 regression: warm-cache-miss build_gpu_plan() failure after a committed
                // nonzero device result must preserve all 3 device accessors (download_result,
                // for_each_device_result, export_result(gpu_mat)) intact, while failures inside
                // run_gpu_plan() collectively invalidate all 3 accessors and preserve gpu_mat sentinel.
                {
                    HandleGuard gpu_guard;
                    ddla::DDLA_CHECK(ddla::ddlaInit(gpu_guard.handle, ddla::DdlaBackend::GPU));
                    ddla::DDLA_CHECK(ddla::ddlaSet(gpu_guard.handle, MPI_COMM_WORLD, 1, ranks));
                    const gdla::Grid gpu_grid(gpu_guard.handle);
                    const gdla::Axis ao_ax = make_ao_axis();
                    gdla::Matrix<double> gpu_mat(gpu_grid, gdla::Storage::Dense, gdla::Partition::Fixed, ao_ax, ao_ax);

                    Input w_reduced;
                    for (const auto& [a, row] : w_in) {
                        if (a != 3) continue;
                        for (const auto& [br, tile] : row) {
                            RI::Tensor<double> copy(tile.shape);
                            std::copy_n(tile.ptr(), tile.shape.get_shape_all(), copy.ptr());
                            w_reduced[a].emplace(br, std::move(copy));
                        }
                    }

                    // Capture fresh reference for reduced W support.
                    PeriodicLoop3<double> red_ref_eng(ao, aux, 2);
                    red_ref_eng.use_gpu(true);
                    red_ref_eng.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
                    red_ref_eng.set_AB(c_in, 0.0);
                    red_ref_eng.set_tensor(Link::a0b0, w_reduced, 0.0);
                    red_ref_eng.set_tensor(Link::a1b1, g_in, 0.0);
                    red_ref_eng.set_tensor(Link::a2b2, g_in, 0.0);
                    const PeriodicLoop3<double>::RoleNames rn_full{};
                    red_ref_eng.cal_loop3_device(pats.data(), pats.size(), rn_full);
                    const auto red_flat = flatten(red_ref_eng.download_result());
                    red_ref_eng.export_result(gpu_mat, Cell{0, 0, 0});
                    const auto red_mat_flat = read_matrix_local_flat(gpu_mat);

                    const std::string a_sep_str = "a_sep";
                    const std::string b_sep_str = "b_sep";
                    const std::string w_red_str = "w_red";
                    PeriodicLoop3<double>::RoleNames rn_red{};
                    rn_red[PeriodicLoop3<double>::link_index(Link::a)] = a_sep_str;
                    rn_red[PeriodicLoop3<double>::link_index(Link::b)] = b_sep_str;
                    rn_red[PeriodicLoop3<double>::link_index(Link::a0b0)] = w_red_str;

                    const std::size_t routes_bytes =
                        5 * sizeof(periodic_detail::PeriodicLoop3Transport<double>::Route);
                    const std::size_t flat_panel_bytes = sizeof(periodic_detail::FlatPanel);
                    const std::size_t arena_bytes = sizeof(periodic_detail::Loop3Arena<double>);

                    for (int victim = 0; victim < ranks; ++victim) {
                        auto make_engine = [&]() {
                            PeriodicLoop3<double> eng(ao, aux, 2);
                            eng.use_gpu(true);
                            eng.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
                            eng.set_AB(c_in, 0.0);
                            eng.set_A(c_in, 0.0, a_sep_str);
                            eng.set_B(c_in, 0.0, b_sep_str);
                            eng.set_tensor(Link::a0b0, w_in, 0.0);
                            eng.set_tensor(Link::a0b0, w_reduced, 0.0, w_red_str);
                            eng.set_tensor(Link::a1b1, g_in, 0.0);
                            eng.set_tensor(Link::a2b2, g_in, 0.0);
                            return eng;
                        };

                        // Establish committed nonzero device result under full W (4 input slots).
                        auto rebuild_loop = make_engine();
                        rebuild_loop.cal_loop3_device(pats.data(), pats.size(), rn_full);
                        const Input prev_ref = rebuild_loop.download_result();
                        const auto prev_flat = flatten(prev_ref);
                        rebuild_loop.export_result(gpu_mat, Cell{0, 0, 0});
                        const auto prev_mat_flat = read_matrix_local_flat(gpu_mat);
                        double local_prev_max = max_abs_vec(prev_mat_flat), global_prev_max = 0.0;
                        MPI_Allreduce(&local_prev_max, &global_prev_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                        require_all(global_prev_max > 1e-3 && !prev_flat.empty() && prev_flat != red_flat,
                                    "Rebuild test requires distinct nonzero prior and reduced device results");

                        auto verify_preserved = [&](const PeriodicLoop3<double>& eng) {
                            require_all(flatten(eng.download_result()) == prev_flat,
                                        "download_result() mismatch after pre-run_gpu_plan failure");
                            std::size_t visited = 0;
                            bool keys_match = true;
                            eng.for_each_device_result(
                                [&](int a, int b, Cell c, const RI::Shape_Vector& dims, const double* ptr) {
                                    ++visited;
                                    const auto rit = prev_ref.find(a);
                                    if (rit == prev_ref.end()) { keys_match = false; return; }
                                    const auto cit = rit->second.find({b, c});
                                    bool same_shape = (cit != rit->second.end() && cit->second.shape.size() == dims.size());
                                    for (std::size_t d = 0; same_shape && d < dims.size(); ++d)
                                        if (cit->second.shape[d] != dims[d]) same_shape = false;
                                    if (!same_shape || ptr == nullptr)
                                        keys_match = false;
                                });
                            std::size_t expected_blocks = 0;
                            for (const auto& [_, row] : prev_ref) expected_blocks += row.size();
                            require_all(keys_match && visited == expected_blocks,
                                        "for_each_device_result() mismatch after pre-run_gpu_plan failure");
                            fill_matrix_constant(gpu_mat, 7.75);
                            eng.export_result(gpu_mat, Cell{0, 0, 0});
                            require_all(max_abs_diff(read_matrix_local_flat(gpu_mat), prev_mat_flat) <= 1e-11 * (1.0 + global_prev_max),
                                        "export_result(gpu_mat) mismatch (e.g. exported zero) after build_gpu_plan failure");
                        };

                        auto verify_invalidated = [&](const PeriodicLoop3<double>& eng) {
                            fill_matrix_constant(gpu_mat, 7.75);
                            const auto sentinel_flat = read_matrix_local_flat(gpu_mat);
                            bool dl_threw = false, fe_threw = false, ex_threw = false;
                            try { (void)eng.download_result(); } catch (const std::logic_error&) { dl_threw = true; }
                            try {
                                eng.for_each_device_result([](int, int, Cell, const RI::Shape_Vector&, const double*) {});
                            } catch (const std::logic_error&) { fe_threw = true; }
                            try { eng.export_result(gpu_mat, Cell{0, 0, 0}); } catch (const std::logic_error&) { ex_threw = true; }
                            require_all(dl_threw && fe_threw && ex_threw && read_matrix_local_flat(gpu_mat) == sentinel_flat,
                                        "Failure inside run_gpu_plan() must invalidate all 3 device accessors and preserve gpu_mat sentinel");
                        };

                        // 1. Fail at gpu_plan_.input_routes.resize(5) inside build_gpu_plan(),
                        // strictly after clear_gpu_plan() and gpu_plan_.out_owner reassignment.
                        failed = false;
                        if (rank == victim) fail_bytes = routes_bytes;
                        bool caught = false;
                        try { rebuild_loop.cal_loop3_device(pats.data(), pats.size(), rn_red); }
                        catch (const std::exception&) { caught = true; }
                        fail_bytes = 0;
                        require_all(caught && failed == (rank == victim),
                                    "build_gpu_plan input_routes failure did not fire or reach every rank");
                        verify_preserved(rebuild_loop);

                        // 2. Fail late in build_gpu_plan() inside build_flat_panels() after
                        // input_routes.resize(5) succeeds and right before verdict.agree().
                        rebuild_loop.cal_loop3_device(pats.data(), pats.size(), rn_full);
                        failed = false;
                        if (rank == victim) {
                            arm_bytes = routes_bytes;
                            arm_fail_bytes = flat_panel_bytes;
                        }
                        caught = false;
                        try { rebuild_loop.cal_loop3_device(pats.data(), pats.size(), rn_red); }
                        catch (const std::exception&) { caught = true; }
                        arm_bytes = 0;
                        arm_fail_bytes = 0;
                        fail_bytes = 0;
                        require_all(caught && failed == (rank == victim),
                                    "build_gpu_plan FlatPanel failure did not fire or reach every rank");
                        verify_preserved(rebuild_loop);

                        // 3. Fail inside run_gpu_plan() after device_result_.clear() completes
                        // (when allocating a Loop3Arena for halo exchange or output): all 3 device
                        // accessors must collectively throw and preserve gpu_mat sentinel.
                        auto run_fail_loop = make_engine();
                        run_fail_loop.cal_loop3_device(pats.data(), pats.size(), rn_full);
                        failed = false;
                        if (rank == victim) {
                            arm_bytes = routes_bytes;
                            arm_fail_bytes = arena_bytes;
                        }
                        caught = false;
                        try { run_fail_loop.cal_loop3_device(pats.data(), pats.size(), rn_red); }
                        catch (const std::exception&) { caught = true; }
                        arm_bytes = 0;
                        arm_fail_bytes = 0;
                        fail_bytes = 0;
                        require_all(caught && failed == (rank == victim),
                                    "run_gpu_plan Loop3Arena failure did not fire or reach every rank");
                        verify_invalidated(run_fail_loop);

                        // 4. Clean retry under reduced W must succeed and match fresh reference.
                        run_fail_loop.cal_loop3_device(pats.data(), pats.size(), rn_red);
                        require_all(flatten(run_fail_loop.download_result()) == red_flat,
                                    "Retry after build_gpu_plan/run_gpu_plan failures mismatched download_result");
                        run_fail_loop.export_result(gpu_mat, Cell{0, 0, 0});
                        require_all(max_abs_diff(read_matrix_local_flat(gpu_mat), red_mat_flat) <= 1e-11 * (1.0 + global_prev_max),
                                    "Retry after build_gpu_plan/run_gpu_plan failures mismatched export_result(gpu_mat)");
                    }
                }
#endif
                if (!rank) std::printf("Periodic Loop3 failure injection passed (GPU)\n");
            }
        }
        if (mode.empty()) {
            // Fail each allocation of one CPU cal_chi0s on one rank in turn:
            // planning, the work arrays of each sign, the X rounds, the
            // closures and the memory report. Shared X runs in rounds smaller
            // than one translation, with packed C cached (warm) and not (cold);
            // the atom-pair layout runs without shared X. The call computes a
            // new chi0 from a negated G-, and every rank owns blocks that
            // change. Every rank must throw, keep the previous chi0 and release
            // the per-call buffers, and a later call must publish the new one.
            // The sweep counts the main thread's allocations. With several
            // OpenMP threads the closures' scratch grows on whichever thread
            // takes a block (dynamic schedule), so the count would vary
            // between calls; one thread makes it exact and sweeps them all.
            const Cell cells{4, 1, 1};
            const int threads = omp_get_max_threads();
            omp_set_num_threads(1);
            gdla::Options chi_opts;
            chi_opts.periodic_chi0.x_round_mib = 0.002;
            chi_opts.periodic_chi0.memory_report = true;
            const std::array<std::string, 3> names{"", "", ""}, negated_names{"", "", "negated"};
            for (int pass = 0; pass < 3; ++pass) {
                const bool shared = pass < 2, cold = pass == 1;
                if (shared && ranks == 1) continue;
                PeriodicPolarizability<double> chi(ao, aux);
                chi.set_options(chi_opts);
                chi.use_translation_grid(shared, shared);
                chi.set_parallel(MPI_COMM_WORLD, positions, lattice, cells);
                const auto c = fixture(0, rank, ranks, cells);
                chi.set_Cs(c, 0);
                chi.set_Gs_pos(fixture(2, rank, ranks, cells), 0);
                chi.set_Gs_neg(fixture(2, rank, ranks, cells), 0);
                auto negated = fixture(2, rank, ranks, cells);
                for (auto& row : negated)
                    for (auto& [key, tile] : row.second)
                        for (std::size_t i = 0; i < tile.shape.get_shape_all(); ++i) tile.ptr()[i] = -tile.ptr()[i];
                chi.set_Gs_neg(negated, 0, "negated");
                unsigned long long swept = 0, total = 0;
                std::vector<double> expected, changed;
                {
                    QuietStderr quiet;
                    chi.cal_chi0s(negated_names);
                    changed = flatten(chi.chi0s);
                    chi.cal_chi0s(names);
                    expected = flatten(chi.chi0s);
                    // chi0 is linear in G-, and the second call reuses the packed C.
                    bool negated = changed.size() == expected.size() && changed != expected;
                    for (std::size_t i = 0; negated && i < changed.size(); ++i) negated = changed[i] == -expected[i];
                    require_all(negated, "The negated G- did not negate every rank's chi0 exactly");
                    require_all(!shared || chi.last_dispatch().shared_x, "The sweep did not share X");
                    for (int victim = 0; victim < ranks; ++victim) {
                        chi.cal_chi0s(names);
                        if (cold) chi.set_Cs(c, 0);
                        counted = 0;
                        counting = rank == victim;
                        chi.cal_chi0s(negated_names);
                        counting = false;
                        unsigned long long allocations = counted;
                        MPI_Bcast(&allocations, 1, MPI_UNSIGNED_LONG_LONG, victim, MPI_COMM_WORLD);
                        total += allocations;
                        for (unsigned long long k = 1; k <= allocations; ++k) {
                            chi.cal_chi0s(names); // Restore the previous chi0.
                            if (cold) chi.set_Cs(c, 0);
                            failed = false;
                            if (rank == victim) fail_at = k;
                            bool caught = false;
                            try { chi.cal_chi0s(negated_names); }
                            catch (const std::exception&) { caught = true; }
                            fail_at = 0;
                            int any = failed;
                            MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                            require_all(caught == bool(any) && flatten(chi.chi0s) == expected && chi0_call_bytes() == 0,
                                        "A chi0 allocation failure did not reach every rank, changed chi0 or kept buffers");
                            swept += any;
                        }
                    }
                    chi.cal_chi0s(negated_names);
                }
                require_all(swept == total, "Not every counted chi0 allocation failed");
                require_all(flatten(chi.chi0s) == changed, "The retry did not publish the new chi0");
                if (!rank)
                    std::printf("Periodic chi0 allocation sweep passed (CPU, %s%s, %llu of %llu allocations)\n",
                                shared ? "shared X in rounds" : "atom-pair", cold ? ", cold C" : "", swept, total);
            }
            omp_set_num_threads(threads);
        } else {
            // An X arena too small for any panel, set on one rank, becomes every
            // rank's arena in set_parallel, so cal_chi0s fails on every rank,
            // with and without shared X. Every per-call buffer is released,
            // and a solver with the default arena succeeds.
            for (int layout = 0; layout < 2; ++layout) {
#if !GDLA_HAS_SHARED_X
                if (layout == 1) continue;
#endif
                if (layout == 1 && ranks == 1) continue;
                for (bool tiny : {true, false}) {
                    PeriodicPolarizability<double> chi(ao, aux);
                    chi.use_gpu();
                    chi.use_translation_grid(layout == 1, layout == 1);
                    if (tiny && rank == ranks - 1) {
                        gdla::Options tiny_opts;
                        tiny_opts.periodic_chi0.device_x_mib = 0.00001;
                        chi.set_options(tiny_opts);
                    }
                    chi.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
                    chi.set_Cs(fixture(0, rank, ranks), 0);
                    chi.set_Gs_pos(fixture(2, rank, ranks), 0);
                    chi.set_Gs_neg(fixture(2, rank, ranks), 0);
                    bool caught = false;
                    try { chi.cal_chi0s(); }
                    catch (const std::exception&) { caught = true; }
                    require_all(caught == tiny && (!tiny || chi.chi0s.empty()) && chi0_call_bytes() == 0,
                                "A device arena failure did not reach every rank or kept buffers");
                }
            }
            if (!rank) std::printf("Periodic chi0 device arena failure passed (GPU)\n");
        }
        MPI_Finalize();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rank %d: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}

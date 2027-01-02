#include <gdla/contractions/periodic_exx.hpp>
#include <RI/physics/Exx.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>

namespace {
thread_local int input_sends = 0;
thread_local int panel_sends = 0;
thread_local int density_sends = 0;
thread_local int density_words = 0;
thread_local int partial_words = 0;
}

// Count the Loop3 exchanges, excluding the input distribution and trace.
extern "C" int MPI_Isend(const void* buf, int n, MPI_Datatype type, int to, int tag,
                         MPI_Comm comm, MPI_Request* req) {
    if (tag == 0) ++input_sends;
    if (tag == 3) {
        ++panel_sends;
        if (n == 4) ++density_sends;
    }
    if (tag == 4) density_words += n;
    if (tag == 5) partial_words += n;
    return PMPI_Isend(buf, n, type, to, tag, comm, req);
}

namespace {
using namespace gdla::contractions;
using namespace periodic_detail;
using Point = std::array<double, 3>;
const Basis ao{{0, 2}, {1, 1}}, aux{{0, 1}, {1, 2}};
const std::map<int, Point> positions{{0, {}}, {1, {.4, 0, 0}}};
const std::array<Point, 3> lattice{{{1,0,0}, {0,1,0}, {0,0,1}}};
const Cell period{3, 1, 1};

template<class T>
Native<T> field(Field f, int seed, int rank, int ranks, bool real = false) {
    Native<T> data;
    int seq = 0;
    for (int i : {0,1}) for (int j : {0,1}) for (int x = -1; x <= 1; ++x, ++seq) {
        if ((seq + seed) % 8 == 1 || (seq + seed) % ranks != rank) continue;
        Cell r{x, 0, 0};
        RI::Tensor<T> t(shape(f, key(i, j, r), ao, aux));
        for (int n = 0; n < count(t.shape); ++n) {
            double v = ((seq + seed * 3 + n) % 13 - 6) / 11.;
            if constexpr (std::is_same_v<T,double>) t.ptr()[n] = v;
            else t.ptr()[n] = T(v, real ? 0. : ((seq + seed + n * 5) % 7 - 3) / 8.);
        }
        data[i][{j, r}] = t;
    }
    return data;
}

template<class T>
void compare(const Native<T>& got, const Native<T>& ref, double& err) {
    for (int i : {0,1}) for (int j : {0,1}) for (int x = -1; x <= 1; ++x) {
        const auto jr = std::make_pair(j, Cell{x,0,0});
        const auto find = [&](const Native<T>& h) -> const T* {
            return h.count(i) && h.at(i).count(jr) ? h.at(i).at(jr).ptr() : nullptr;
        };
        std::vector<T> value(ao.at(i) * ao.at(j));
        if (auto* p = find(got)) std::copy_n(p, value.size(), value.data());
        MPI_Allreduce(MPI_IN_PLACE, value.data(), value.size(), datatype<T>(), MPI_SUM, MPI_COMM_WORLD);
        auto* expected = find(ref);
        for (std::size_t n = 0; n < value.size(); ++n) {
            double e = std::abs(value[n] - (expected ? expected[n] : T{}));
            if (!std::isfinite(e)) throw std::runtime_error("non-finite exchange");
            err = std::max(err, e);
        }
    }
}

// With real C and V a complex density uses real products for H only. The
// derivatives then read the same inputs again as complex tensors.
template<class T>
void verify(int rank, int ranks, bool gpu, bool real = false) {
    PeriodicEXX<T> solver(ao, aux);
    solver.use_gpu(gpu);
    RI::Exx<int,int,3,T> ref;
    ref.flag_save_result.dHs = ref.flag_save_result.dHRs = true;
    auto setup = [&](auto& s, MPI_Comm comm, int r, int nr) {
        s.set_parallel(comm, positions, lattice, period);
        s.set_Cs(field<T>(C, 2, r, nr, real), 0);
        s.set_Vs(field<T>(W, 4, r, nr, real), 0);
        s.set_Ds(field<T>(G, 5, r, nr), .22);
        typename PeriodicEXX<T>::Gradient dc, dv;
        typename PeriodicEXX<T>::Strain dcr, dvr;
        for (int i = 0; i < 3; ++i) {
            dc[i] = field<T>(C, 7+i, r, nr);
            dv[i] = field<T>(W, 10+i, r, nr);
            for (int j = 0; j < 3; ++j) {
                dcr[i][j] = field<T>(C, 14+3*i+j, r, nr);
                dvr[i][j] = field<T>(W, 25+3*i+j, r, nr);
            }
        }
        s.set_dCs(dc, 0); s.set_dVs(dv, 0);
        s.set_dCRs(dcr, 0); s.set_dVRs(dvr, 0);
        s.cal_Hs();
    };
    setup(ref, MPI_COMM_SELF, 0, 1);
    setup(solver, MPI_COMM_WORLD, rank, ranks);
    double err = 0;
    auto check = [&] {
        compare(solver.Hs, ref.Hs, err);
        err = std::max(err, std::abs(solver.energy - ref.energy));
    };
    check();

    // The same screened directory has the same four attachments for the
    // SCF Hamiltonian and for a trial density. G and X must remain private.
    const auto trial = field<T>(G, 5, rank, ranks);
    const auto bytes = solver.local_input_bytes();
    compare(solver.apply(trial, .22), ref.Hs, err);
    if (!solver.last_plan().reused || solver.local_input_bytes() != bytes)
        throw std::runtime_error("SCF to response plan reuse or temporary density lifetime");
    // RI tensors alias on copy. The LibRI delta update modifies ref.Hs in place.
    Native<T> subset;
    for (const auto& [jr, tile] : ref.Hs.at(0))
        if (jr.first == 1 && jr.second[0] != 0) subset[0][jr] = tile.copy();
    solver.set_symmetry(true, {{{0, 1}, {{-1, 0, 0}, {1, 0, 0}}}});
    compare(solver.apply(trial, .22), subset, err);
    // Same input keys, but a full trace must never reuse the sector plan.
    solver.cal_Hs();
    check();
    compare(solver.apply(trial, .22), subset, err);

    const auto check_derivatives = [&] {
        ref.cal_force(); ref.cal_stress();
        solver.cal_force(true); solver.cal_stress(true);
        for (int i = 0; i < 3; ++i) {
            for (int j : {0,1}) {
                compare(solver.dHs[i][j], ref.dHs[i][j], err);
                err = std::max(err, std::abs(solver.force[i].at(j) - ref.force[i].at(j)));
            }
            for (int j = 0; j < 3; ++j) {
                compare(solver.dHRs[i][j], ref.dHRs[i][j], err);
                err = std::max(err, std::abs(solver.stress(i,j) - ref.stress(i,j)));
            }
        }
    };
    check_derivatives();
    // Contract the same screened dH with a different unscreened sparse
    // density, distributed independently of the inner density.
    const auto outer = field<T>(G, 19, 0, 1);
    const auto original = ref.post_2D.saves.at("Ds_");
    ref.post_2D.saves["Ds_"] = ref.post_2D.set_tensors_map2(outer);
    ref.cal_force();
    solver.cal_force(field<T>(G, 19, rank, ranks), true);
    for (int i = 0; i < 3; ++i) for (int j : {0,1}) {
        compare(solver.dHs[i][j], ref.dHs[i][j], err);
        err = std::max(err, std::abs(solver.force[i].at(j) - ref.force[i].at(j)));
    }
    solver.cal_force(field<T>(G, 19, rank, ranks));
    for (int i = 0; i < 3; ++i) for (int j : {0,1})
        err = std::max(err, std::abs(solver.force[i].at(j) - ref.force[i].at(j)));
    ref.post_2D.saves["Ds_"] = original;
    ref.cal_force();
    solver.cal_force();
    solver.cal_stress();
    for (int i = 0; i < 3; ++i) {
        for (int j : {0,1})
            err = std::max(err, std::abs(solver.force[i].at(j) - ref.force[i].at(j)));
        for (int j = 0; j < 3; ++j)
            err = std::max(err, std::abs(solver.stress(i,j) - ref.stress(i,j)));
    }
    solver.cal_stress(false, true);
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j) {
            err = std::max(err, std::abs(solver.stress(i,j) - ref.stress(i,j)));
            err = std::max(err, std::abs(solver.stress(j,i) - solver.stress(i,j)));
        }
    for (int i : {6, 9, 10}) {
        double tol = i == 9 ? .35 : 0;
        ref.set_Ds_delta(field<T>(G, i, 0, 1), tol);
        solver.set_Ds_delta(field<T>(G, i, rank, ranks), tol);
        // Apply a different density between staging and consuming the delta.
        compare(solver.apply(trial, .22), subset, err);
        check();
        ref.cal_Hs();
        solver.cal_Hs();
        check();
    }
    // Repeating a calculation must not apply the same delta twice.
    solver.cal_Hs();
    check();
    solver.set_symmetry(false, {});
    if (!gpu) solver.set_cost_model({1., 1., 0., 0.});
    solver.set_Ds(field<T>(G, 10, rank, ranks), 0);
    solver.cal_Hs();
    check();
    // Reuse every derivative with a different density for the second spin.
    check_derivatives();
    solver.cal_Hs();
    if (!gpu && (!solver.last_plan().reused || !solver.placement_cost()))
        throw std::runtime_error("derivative contractions evicted the CWCG plan or its costs");
    check();
    if (!rank) std::cout << "EXX H/energy/delta/force/stress scalar=" << sizeof(T)
                         << " ranks=" << ranks << " gpu=" << gpu << " error=" << err << std::endl;
    if (!(err < 1e-10)) throw std::runtime_error("EXX reference mismatch");
}

// An atom grid need not replicate a complete field. A change of the
// consumer's keys or of its operand slot must invalidate a partial hit.
void check_cpu_halo_coverage() {
    using Halo = CpuHalo<double>;
    const Key here = key(0, 0, {});
    const Key cached = key(0, 1, {});
    const Key missing = key(1, 0, {});
    Store<double> field;
    field.owner = {{here, 0}, {cached, 1}, {missing, 1}};
    field.local.emplace(here, RI::Tensor<double>({1}));
    auto budget = std::make_shared<Halo::Budget>(2, Halo::Credit{1, 1});
    Halo halo(budget);
    std::vector<Term> terms(3);
    terms[0].input[1] = here;
    terms[1].input[1] = cached;
    terms[2].input[1] = cached;
    terms[0].input[2] = missing;
    if (!halo.covers(field, {}, 1) || halo.covers(field, terms, 1) ||
        !halo.receive(1, cached, 1, {1}) ||
        !halo.covers(field, terms, 1) || halo.covers(field, terms, 2))
        throw std::runtime_error("Incorrect rank-local EXX coverage");
    terms.back().input[1] = missing;
    if (halo.covers(field, terms, 1))
        throw std::runtime_error("New exchange keys inherited stale coverage");
}

// Replace one field at a time, keeping the keys and placement unchanged.
// An unrelated setter must not evict the other fields or retain a stale tile.
void check_cpu_halos(int rank, int ranks) {
    if (ranks < 2) return;
    for (int value : {-1, 1}) {
        gdla::Options opts;
        opts.periodic_exx.cpu_cache_mib = rank ? 0 : value;
        PeriodicEXX<> s(ao, aux);
        s.set_options(opts);
        bool rejected = false;
        try { s.set_parallel(MPI_COMM_WORLD, positions, lattice, period); }
        catch (const std::exception&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Inconsistent CPU EXX cache limit accepted");
    }
    auto input = [&](Field f, int seed, double scale) {
        auto data = field<double>(f, seed, rank, ranks);
        for (auto& [i, row] : data) for (auto& [jr, t] : row)
            for (int j = 0; j < count(t.shape); ++j) t.ptr()[j] *= scale;
        return data;
    };
    auto gradient = [&](Field f, int seed, double scale) {
        PeriodicEXX<>::Gradient data;
        for (int i = 0; i < 3; ++i) data[i] = input(f, seed + i, scale);
        return data;
    };
    auto run = [&](int mib, std::vector<double>& values) {
        gdla::Options opts;
        opts.periodic_exx.cpu_cache_mib = mib;
        PeriodicEXX<> s(ao, aux);
        s.set_options(opts);
        auto setup = [&] {
            s.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
            s.set_Cs(input(C, 2, 1.));
            s.set_Vs(input(W, 4, 1.));
        };
        auto apply = [&](double scale) {
            panel_sends = 0;
            const auto h = s.apply(input(G, 5, scale));
            for (const auto& [i, row] : h) for (const auto& [jr, t] : row)
                values.insert(values.end(), t.ptr(), t.ptr() + count(t.shape));
            return panel_sends;
        };
        auto force = [&] {
            panel_sends = 0;
            s.cal_force();
            for (const auto& axis : s.force) for (const auto& [i, v] : axis) values.push_back(v);
            return panel_sends;
        };
        std::array<int, 11> sends{};
        setup();
        sends[0] = apply(1.);
        sends[1] = apply(-.5);
        s.set_Cs(input(C, 2, 2.));
        sends[2] = apply(1.);
        s.set_Vs(input(W, 4, -.25));
        sends[3] = apply(1.);
        s.set_Ds(input(G, 5, 1.));
        s.set_dCs(gradient(C, 7, 1.));
        s.set_dVs(gradient(W, 10, 1.));
        force();
        sends[9] = force();
        // An LR consumer joins an already prepared KS geometry.
        auto policy = s.cpu_cache();
        if (!policy.C || !policy.V || policy.dC || policy.dV || policy.dCR || policy.dVR)
            throw std::runtime_error("Unexpected CPU EXX cache defaults");
        policy.dC = policy.dV = true;
        s.set_cpu_cache(policy);
        sends[10] = apply(1.);
        sends[4] = force();
        sends[5] = force();
        s.set_dCs(gradient(C, 7, -.5));
        sends[6] = force();
        s.set_dVs(gradient(W, 10, 2.));
        sends[7] = force();
        setup();
        sends[8] = apply(1.);
        MPI_Allreduce(MPI_IN_PLACE, sends.data(), int(sends.size()), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        return sends;
    };
    std::vector<double> ref, got;
    const auto off = run(0, ref);
    const auto on = run(1, got);
    if (!rank) {
        std::cout << "CPU EXX sends (off/cold/warm/replace C/replace V) " << off[0];
        for (int i = 0; i < 4; ++i) std::cout << ' ' << on[i];
        std::cout << " force (off/cold/warm/replace dC/replace dV) " << off[4];
        for (int i = 4; i < 8; ++i) std::cout << ' ' << on[i];
        std::cout << " reset " << on[8] << std::endl;
    }
    if (ref != got || on[8] != on[0] || on[10] != on[1] || on[9] <= on[5])
        throw std::runtime_error("EXX halo lifetime or value mismatch");
    for (int i : {0, 4}) {
        if (off[i] != off[i+1] || on[i] > off[i] || on[i+1] >= on[i+2] || on[i+1] >= on[i+3] ||
            on[i+2] >= on[i] || on[i+3] >= on[i] || on[i+2] + on[i+3] > on[i] + on[i+1])
            throw std::runtime_error("EXX halo did not reuse both fields independently");
    }
}

// Exercise policy changes without reinstalling or redistributing the inputs.
void check_cpu_policy(int rank, int ranks) {
    if (ranks < 2) return;
    gdla::Options opts;
    opts.periodic_exx.cpu_cache_mib = 0;
    PeriodicEXX<> s(ao, aux);
    s.set_options(opts);
    PeriodicEXX<>::CpuCache policy;
    policy.mib = 4; // The explicit setting takes precedence.
    s.set_cpu_cache(policy);
    s.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
    s.set_Cs(field<double>(C, 2, rank, ranks));
    s.set_Vs(field<double>(W, 4, rank, ranks));
    const auto d = field<double>(G, 5, rank, ranks);
    s.set_Ds(d);
    PeriodicEXX<>::Strain dc, dv;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        dc[i][j] = field<double>(C, 14+3*i+j, rank, ranks);
        dv[i][j] = field<double>(W, 25+3*i+j, rank, ranks);
    }
    s.set_dCRs(dc);
    s.set_dVRs(dv);
    auto traffic = [&](bool strain) {
        s.set_cpu_cache(policy);
        panel_sends = 0;
        if (strain) s.cal_stress();
        else s.apply(d);
        int n = panel_sends;
        MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        return n;
    };
    const int cold = traffic(false);
    const int hot = traffic(false);
    policy.C = false;
    const int only_v = traffic(false);
    policy.C = true;
    policy.V = false;
    traffic(false);
    const int only_c = traffic(false);
    if (!(hot < only_v && hot < only_c && hot < cold))
        throw std::runtime_error("Individual EXX input selection ignored");
    policy.V = true;
    traffic(true);
    const int neither = traffic(true);
    const auto expected = s.stress;
    policy.dCR = true;
    traffic(true);
    const int only_dc = traffic(true);
    policy.dVR = true;
    traffic(true);
    const int both = traffic(true);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
        if (s.stress(i,j) != expected(i,j)) throw std::runtime_error("Stress changed with CPU cache policy");
    for (int invalid : {-1, 4}) {
        auto bad = policy;
        bad.mib = invalid;
        bad.dCR = rank != 0;
        bool rejected = false;
        try { s.set_cpu_cache(bad); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Invalid CPU EXX cache update accepted");
    }
    if (traffic(true) != both) throw std::runtime_error("Failed policy change discarded warm tiles");
    policy.dCR = false;
    const int only_dv = traffic(true);
    policy.mib = 0;
    const int off = traffic(true);
    if (!(both < only_dc && both < only_dv && only_dc < neither && only_dv < neither && neither < off))
        throw std::runtime_error("Stress derivative selection or CPU cache resize ignored");
    if (!rank) std::cout << "EXX stress sends (off/CV/+dCR/+dVR/+both) "
                         << off << '/' << neither << '/' << only_dc << '/' << only_dv << '/' << both << std::endl;
}

void check_exx_panels() {
    // A communication round ends inside a W run. Do not read beyond
    // the resident input range even if the next panel shares its key.
    std::vector<Term> terms(9000);
    for (int i = 0; i < 9000; ++i) terms[i].input[1][0] = i / 3;
    RI::Tensor<double> x({1, 1, 1});
    RI::Tensor<double> w({1, 1});
    auto get = [&](int slot, const Key&) -> const auto& { return slot ? w : x; };
    if (exx_panel_end<double>(Stage::LeftCG, terms, 0, 9000, true, get) != 8192 ||
        exx_panel_end<double>(Stage::Close21, terms, 0, 9000, true, get) != 8193 ||
        exx_panel_end<double>(Stage::Close21, terms, 0, 9000, false, get) != 192 ||
        exx_panel_end<double>(Stage::Close12, terms, 0, 8192, true, get) != 8192)
        throw std::runtime_error("Incorrect EXX compute panel boundary");
    // A 16 MiB packed product permits two distinct W keys per panel.
    x = RI::Tensor<double>({1, 128, 128});
    w = RI::Tensor<double>({128, 128});
    if (exx_panel_end<double>(Stage::Close21, terms, 3, 9000, true, get) != 9)
        throw std::runtime_error("EXX compute panel exceeded W*X budget");
}

void check_local_schedule() {
    std::vector<Term> input;
    for (int i = 0; i < 8; ++i)
        input.push_back({key(i,0,{}), {key(0,i,{}), key(i,2,{}), key(3,i,{})}});
    CpuLocalStage small, full;
    small.capture(3, input, input.size()*sizeof(CpuLocalStage::Step));
    full.capture(3, input, 4096);
    if (small.ready || !small.steps.empty() || !full.ready)
        throw std::runtime_error("EXX local schedule did not respect its limit");
    std::vector<Term> output;
    full.expand(3, output);
    if (output.size() != input.size()) throw std::runtime_error("Incomplete CPU EXX schedule");
    for (std::size_t i = 0; i < input.size(); ++i)
        if (output[i].out != input[i].out || output[i].input != input[i].input)
            throw std::runtime_error("CPU EXX schedule changed a product");
}

// Two active ranks, other ranks idle. The non-owner holds 25 remote
// D scalars and 25 partial sums. Only three words remain for packing.
void check_exchange_rounds(int rank, int ranks) {
    if (ranks < 2) return;
    Basis basis, fitting;
    Directory c, resident, x;
    for (int i = 0; i < 5; ++i) {
        basis[i] = 1;
        fitting[i] = 3;
        c[key(i,i,{})] = 0;
        for (int j = 0; j < 5; ++j) {
            resident[key(i,j,{})] = 0;
            x[key(i,j,{})] = 1;
        }
    }
    auto plan = [&](std::size_t words) {
        return plan_cpu_exchange(rank, ranks, {1,1,1}, basis, fitting, c, c, resident, resident,
                                 {&x, &x, &x, true, true}, resident, {}, nullptr, words, {});
    };
    const auto routes = plan(53);
    if (routes.stage_words != 3 || routes.density.size() != 9 || routes.result.size() != 9 ||
        plan(50).stage_words != 0)
        throw std::runtime_error("Incorrect exchange workspace accounting");
    using Tiles = std::map<Key, RI::Tensor<double>>;
    Tiles local, copy;
    const auto dims = [](const Key&) { return RI::Shape_Vector{1,1}; };
    Verdict v(MPI_COMM_WORLD);
    auto deliver = [&] {
        exchange_tiles(MPI_COMM_WORLD, v, routes.density, dims, local, copy, false);
    };
    // A missing sender block must fail collectively, before MPI_Irecv.
    bool failed = false;
    try { deliver(); }
    catch (const std::exception&) { failed = true; }
    if (!failed) throw std::runtime_error("Did not propagate exchange packing failure");
    if (!rank) for (const auto& [k,r] : resident)
        local.try_emplace(k, dims(k)).first->second.ptr()[0] = 1 + k[0]*5 + k[1];
    deliver();
    exchange_tiles(MPI_COMM_WORLD, v, routes.result, dims, copy, local, true);
    if (copy.size() != (rank == 1 ? 25u : 0u)) throw std::runtime_error("Extra D recipient");
    for (const auto& [k,t] : local)
        if (t.ptr()[0] != 2*(1 + k[0]*5 + k[1])) throw std::runtime_error("Wrong packed K order");
}

// Synthetic interleaved nodes {0,2} and {1,3} also exercise the
// two-hop route on single-node CI. Every block is used on ranks 1 and 3.
void check_node_exchange(int rank, int ranks) {
    if (ranks < 4) return;
    std::vector<int> nodes(ranks);
    for (int i = 0; i < ranks; ++i) nodes[i] = i < 4 ? i%2 : i;
    Basis basis, fitting;
    Directory home, x;
    for (int i = 0; i < 4; ++i) {
        basis[i] = 1;
        fitting[i] = 3;
        for (int j = 0; j < 4; ++j) {
            home[key(i,j,{})] = 0;
            x[key(i,j,{})] = 1 + 2*((i+j)%2);
        }
    }
    const auto plan = plan_cpu_exchange(rank, ranks, {1,1,1}, basis, fitting, home, home, home, home,
                                        {&x, &x, &x, true, true}, home, {}, nullptr, 35, nodes);
    auto check_route = [&](const auto& route) {
        std::array<int,2> words{};
        for (const auto& round : route)
            for (const auto& [p,packet] : round.send)
                words[nodes[p] != nodes[rank]] += int(packet.words);
        MPI_Allreduce(MPI_IN_PLACE, words.data(), 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (words[0] != 16 || words[1] != 16)
            throw std::runtime_error("Expected one delivery per node and key");
    };
    check_route(plan.density);
    check_route(plan.result);
    const auto dims = [](const Key&) { return RI::Shape_Vector{1,1}; };
    std::map<Key, RI::Tensor<double>> local, partial;
    if (!rank) for (const auto& [k,r] : home)
        local.try_emplace(k, dims(k)).first->second.ptr()[0] = 1 + k[0]*4 + k[1];
    Verdict v(MPI_COMM_WORLD);
    exchange_tiles(MPI_COMM_WORLD, v, plan.density, dims, local, partial, false);
    if (partial.size() != (nodes[rank] == 1 ? 16u : 0u))
        throw std::runtime_error("Unexpected density relay");
    for (auto& [k,t] : partial) t.ptr()[0] *= rank;
    exchange_tiles(MPI_COMM_WORLD, v, plan.result, dims, partial, partial, true);
    if (!rank) for (const auto& [k,t] : local)
        if (partial.at(k).ptr()[0] != 4*t.ptr()[0])
            throw std::runtime_error("Incorrect node reduction");
}

// All AO blocks are on arbitrary atom labels. On a warm call, tag 3
// should carry neither X nor D. Each peer gets one packed D/K payload.
void check_local_exchange(int rank, int ranks) {
    if (ranks < 2) return;
    gdla::Options base_opts;
    base_opts.periodic_exx.cpu_cache_mib = 16;
    base_opts.periodic_gw.cpu_cache_mib = 4;
    const int n = 7;
    Basis basis, fitting;
    std::map<int, Point> pos;
    Native<double> c, v, d;
    for (int i = 0; i < n; ++i) {
        const int a = 3 * i + 1;
        basis[a] = 2;
        fitting[a] = 11;
        pos[a] = {double(i)/n,0,0};
        for (int j = 0; j < n; ++j) {
            if ((i * n + j) % ranks != rank) continue;
            const auto b = std::make_pair(3 * j + 1, Cell{});
            auto init = [&](auto& dst, const RI::Shape_Vector& shape) {
                auto& t = dst[a].try_emplace(b, shape).first->second;
                for (int m = 0; m < count(shape); ++m)
                    t.ptr()[m] = ((13*i + 9*j + m) % 29 - 11) / 37.;
            };
            if (i == j || i == (j + 1) % n) init(c, {11,2,2});
            init(v, {11,11});
            init(d, {2,2});
        }
    }
    {
        auto bad_opts = base_opts;
        bad_opts.periodic_exx.cpu_local = rank ? gdla::PeriodicExxCpuLocal::On : gdla::PeriodicExxCpuLocal::Off;
        PeriodicEXX<> inconsistent(basis, fitting);
        inconsistent.set_options(bad_opts);
        bool rejected = false;
        try { inconsistent.set_parallel(MPI_COMM_WORLD, pos, lattice, {1,1,1}); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Inconsistent local EXX mode accepted");
    }

    std::optional<PeriodicEXX<>> reference_opt, solver_opt;
    auto init_solver = [&](std::optional<PeriodicEXX<>>& slot, gdla::PeriodicExxCpuLocal mode, int scratch_mib) {
        auto opts = base_opts;
        opts.periodic_exx.cpu_local = mode;
        opts.periodic_gw.cpu_cache_mib = scratch_mib;
        slot.emplace(basis, fitting);
        slot->set_options(opts);
        slot->set_parallel(MPI_COMM_WORLD, pos, lattice, {1,1,1});
        slot->set_Cs(c);
        slot->set_Vs(v);
    };
    init_solver(reference_opt, gdla::PeriodicExxCpuLocal::Off, 4);
    init_solver(solver_opt, gdla::PeriodicExxCpuLocal::On, 4);
    auto& reference = *reference_opt;
    auto& solver = *solver_opt;
    auto compare_local = [&](const auto& actual, const auto& expected) {
        if (actual.size() != expected.size()) throw std::runtime_error("Wrong local K rows");
        for (const auto& [a, row] : actual) {
            if (row.size() != expected.at(a).size()) throw std::runtime_error("Wrong local K blocks");
            for (const auto& [b, tile] : row) {
                const auto& ref = expected.at(a).at(b);
                for (int j = 0; j < count(ref.shape); ++j)
                    if (!(std::abs(tile.ptr()[j] - ref.ptr()[j]) < 1.e-10))
                        throw std::runtime_error("Wrong local exchange sum");
            }
        }
    };
    for (int step = 0; step < 8; ++step) {
        if (step == 1)
            for (auto& [a,row] : d) for (auto& [b,t] : row) t.ptr()[0] += .625;
        // Keep the directories but replace the underlying geometry tiles.
        // A cached task stream must bind fresh pointers after each setter.
        if (step == 2) {
            for (auto& [a,row] : c) for (auto& [b,t] : row) t.ptr()[0] += .125;
            reference.set_Cs(c);
            solver.set_Cs(c);
        }
        if (step == 4) {
            for (auto& [a,row] : v) for (auto& [b,t] : row) t.ptr()[0] -= .25;
            reference.set_Vs(v);
            solver.set_Vs(v);
        }
        if (step == 6) d.erase(1); // Replace the support and the owner map.
        auto expected = reference.apply(d);
        panel_sends = density_words = partial_words = 0;
        auto actual = solver.apply(d);
        compare_local(actual, expected);
        if ((step == 3 || step == 5 || step == 7) && panel_sends)
            throw std::runtime_error("Unnecessary warm geometry transfer");
        if (step != 1) continue;
        std::array<int,3> words{panel_sends, density_words, partial_words};
        MPI_Allreduce(MPI_IN_PLACE, words.data(), 3, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        // Two ranks can both need the whole matrix. On the four-rank
        // atom grid the directed ring has a strict subset of readers.
        const int replicated = 4*n*n*(ranks-1);
        if (words[0] || !words[1] || !words[2] || words[1] > replicated ||
            (ranks == 4 && words[1] == replicated))
            throw std::runtime_error("Incorrect selective CPU exchange");
        if (!rank) std::cout << "Local EXX D/K words " << words[1] << '/' << words[2] << std::endl;
    }
    // Differentiate one side at a time. Removing a coefficient row
    // makes the two CG supports distinct even with a dense potential.
    auto dc = c;
    dc.erase(4);
    for (auto* s : {&reference, &solver}) {
        s->set_Ds(d);
        s->set_dCs({dc, c, dc});
        s->set_dVs({v, v, v});
    }
    reference.cal_force(true);
    density_words = partial_words = 0;
    solver.cal_force(true);
    std::array<int, 2> force_words{density_words, partial_words};
    MPI_Allreduce(MPI_IN_PLACE, force_words.data(), 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (!force_words[0] || !force_words[1])
        throw std::runtime_error("Signed derivatives bypassed local exchange");
    for (int i = 0; i < 3; ++i)
        for (int end : {0, 1}) compare_local(solver.dHs[i][end], reference.dHs[i][end]);
    auto outer = d;
    outer.erase(7);
    for (auto& [a,row] : outer) for (auto& [b,t] : row) t.ptr()[0] -= .375;
    reference.cal_force(outer);
    density_words = partial_words = 0;
    solver.cal_force(outer);
    if (partial_words) throw std::runtime_error("Force-only trace sent partial dH");
    for (int i = 0; i < 3; ++i) {
        for (int end : {0, 1})
            if (!solver.dHs[i][end].empty()) throw std::runtime_error("Stale saved derivative");
        for (const auto& [a, value] : reference.force[i])
            if (!(std::abs(solver.force[i].at(a) - value) < 1.e-10))
                throw std::runtime_error("Incorrect local force contraction");
    }
    init_solver(solver_opt, gdla::PeriodicExxCpuLocal::On, 0);
    auto expected = reference.apply(d);
    density_words = partial_words = 0;
    compare_local(solver_opt->apply(d), expected);
    if (density_words || partial_words) throw std::runtime_error("CPU workspace limit ignored");
}

// Seven translations fit a single 32-term panel on two or more ranks.
// Only D has four entries per tile. Count those sends to distinguish
// skipping RightCG from sharing the remote X of Close22 and Close21.
template<class T>
void check_cpu_closures(int rank, int ranks) {
    // Isolate the original ordered panel traffic, including RightCG.
    auto local_mode = gdla::PeriodicExxCpuLocal::Off;
    Native<T> c, v, d;
    for (int r = rank; r < 7; r += ranks) {
        const int x = r - 3;
        const auto jr = std::make_pair(0, Cell{x,0,0});
        RI::Tensor<T> a({3,2,2}), w({3,3}), g({2,2});
        for (int i = 0; i < 12; ++i) a.ptr()[i] = (1 + x + i) / 32.;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
            w(i,j) = (4 + i + j + x * (i - j)) / 16.;
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {
            g(i,j) = (5 + i + j + x * (i - j)) / 16.;
            if constexpr (std::is_same_v<T, std::complex<double>>)
                g(i,j) += T(0, (x + i - j) / 16.);
        }
        c[0][jr] = a;
        v[0][jr] = w;
        d[0][jr] = g;
    }
    int changed_cell = 0;
    using Values = std::array<T, 3 * 7 * 4>;
    auto run = [&](int mib, bool hermitian, Values& values) {
        gdla::Options opts;
        opts.periodic_exx.cpu_cache_mib = 1;
        opts.periodic_exx.cpu_local = local_mode;
        opts.periodic_gw.cpu_cache_mib = mib;
        opts.periodic_gw.cpu_hermitian = hermitian;
        PeriodicEXX<T> s({{0,2}}, {{0,3}});
        s.set_options(opts);
        s.set_parallel(MPI_COMM_WORLD, {{0,{}}}, lattice, {7,1,1});
        s.set_Cs(c);
        s.set_Vs(v);
        s.apply(d); // Populate the geometry cache and plan.
        std::array<int, 9> sends{};
        for (int step = 0; step < 3; ++step) {
            // Break and restore symmetry without changing a single key.
            if (rank == (3 + changed_cell) % ranks && step)
                d.at(0).at({0,{changed_cell,0,0}})(0,1) += step == 1 ? .25 : -.25;
            input_sends = panel_sends = density_sends = 0;
            const auto h = s.apply(d);
            if (!s.last_plan().reused) throw std::runtime_error("EXX closure plan lost");
            sends[step] = panel_sends;
            sends[step+3] = density_sends;
            sends[step+6] = input_sends;
            for (const auto& [i, row] : h) for (const auto& [jr, t] : row) {
                const auto offset = 4 * (7 * step + jr.second[0] + 3);
                std::copy_n(t.ptr(), 4, values.data() + offset);
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, values.data(), int(values.size()), datatype<T>(), MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, sends.data(), int(sends.size()), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        return sends;
    };
    Values ref{}, shared{}, checked{}, routed{}, mirrored{};
    const auto direct = run(0, false, ref);
    const auto cached = run(1, false, shared);
    const auto reduced = run(1, true, checked);
    local_mode = gdla::PeriodicExxCpuLocal::On;
    const auto moved = run(1, false, routed);
    const auto probed = run(1, true, mirrored);
    // Step 1 fails on a self-adjoint key. Only the input distribution
    // should remain on tag 0, just as with mirror detection disabled.
    if (probed[7] != moved[7] || reduced[7] != cached[7])
        throw std::runtime_error("Unnecessary remote mirror checks");
    // Now break only a distinct reverse pair. The local check passes,
    // but the full check must still disable the Hermitian shortcut.
    changed_cell = 1;
    Values displaced{}, full{};
    const auto unchecked = run(1, false, full);
    const auto cross = run(1, true, displaced);
    if (ranks > 2 && cross[7] <= unchecked[7])
        throw std::runtime_error("Missing remote mirror checks");
    for (std::size_t i = 0; i < full.size(); ++i)
        if (!(std::abs(displaced[i] - full[i]) < 1.e-11))
            throw std::runtime_error("Off-site residual ignored");
    if (ranks > 1 && moved[0] != 0)
        throw std::runtime_error("Remote intermediate in a warm local closure");
    if (!rank) std::cout << "EXX closure sends " << direct[0] << " -> " << cached[0]
                         << " D sends " << reduced[3] << '/' << reduced[4] << '/' << reduced[5] << std::endl;
    for (std::size_t i = 0; i < ref.size(); ++i)
        if (!(std::abs(shared[i] - ref[i]) < 1.e-11 && std::abs(checked[i] - ref[i]) < 1.e-11 &&
              std::abs(routed[i] - ref[i]) < 1.e-11 && std::abs(mirrored[i] - ref[i]) < 1.e-11))
            throw std::runtime_error("Incorrect EXX closure reuse");
    const bool skip_right = std::is_same_v<T, double> && ranks > 1;
    if ((ranks > 1 && cached[0] >= direct[0]) || reduced[1] != cached[1] ||
        reduced[3] != reduced[5] || reduced[4] != cached[4] ||
        (skip_right ? reduced[3] >= cached[3] : reduced[3] != cached[3]))
        throw std::runtime_error("Incorrect EXX closure traffic");
}

// On-site C = identity and V(R) = 1 give K[D](R) = 4 D(R). A reflection
// reverses the off-diagonal elements. The unrelated SCF density need not
// have this symmetry, even when it has exactly the same support.
// Compact GPU EXX restores X only from 16 blocks and a density without holes.
void response_stars(int rank, int ranks, bool gpu) {
    const Cell period{16, 1, 1};
    std::set<Cell> cells;
    for (int r = -8; r < 8; ++r) cells.insert({r, 0, 0});
    PeriodicEXX<> solver({{0, 2}}, {{0, 1}});
    solver.use_gpu(gpu);
    solver.set_parallel(MPI_COMM_WORLD, {{0, {}}}, lattice, period);
    Native<double> c, v, trial, scf;
    if (!rank) {
        RI::Tensor<double> identity({1, 2, 2});
        identity.ptr()[0] = identity.ptr()[3] = 1;
        c[0][{0, {}}] = identity;
        for (const auto& cell : cells) {
            const int r = cell[0];
            const auto jr = std::make_pair(0, cell);
            RI::Tensor<double> w({1, 1}), d({2, 2}), other({2, 2});
            w.ptr()[0] = 1;
            d(0, 0) = other(0, 0) = 1;
            d(0, 1) = r;
            other(0, 1) = 2 + r;
            v[0][jr] = w;
            trial[0][jr] = d;
            scf[0][jr] = other;
        }
    }
    solver.set_Cs(c);
    const auto bytes = solver.local_input_bytes();
    bool missing_v = false;
    try { solver.apply(trial); }
    catch (const std::exception&) { missing_v = true; }
    if (!missing_v || solver.local_input_bytes() != bytes)
        throw std::runtime_error("failed response retained trial density");
    solver.set_Vs(v);
    solver.set_symmetry(true, {{{0, 0}, cells}});
    PeriodicEXX<>::XStars stars;
    const auto a = stars.add_axis(1, [](int, int) { return 1.; });
    const auto b = stars.add_axis(2, [](int i, int j) { return i != j ? 0. : (i ? -1. : 1.); });
    for (int r = 1; r < 8; ++r) stars.add_image({0, 0, r, 0, 0}, {0, 0, -r, 0, 0}, a, b, b, false);
    solver.set_x_stars(std::move(stars));
    auto check = [&](const Native<double>& out, int shift) {
        int blocks = 0;
        for (const auto& [i, row] : out) for (const auto& [jr, t] : row) {
            ++blocks;
            if (t(0, 1) != 4 * (shift + jr.second[0]) || t(0, 0) != 4 || t(1, 0) || t(1, 1))
                throw std::runtime_error("wrong EXX image");
        }
        MPI_Allreduce(MPI_IN_PLACE, &blocks, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (blocks != int(cells.size())) throw std::runtime_error("missing EXX image");
    };
    check(solver.apply(trial), 0);
    if (ranks == 1 && (!gpu || solver.uses_compact_gpu()) && !solver.restored_x_blocks())
        throw std::runtime_error("EXX did not restore X");
    solver.set_Ds(scf);
    solver.cal_Hs();
    check(solver.Hs, 2);
    if (solver.restored_x_blocks()) throw std::runtime_error("SCF used response rotations");
    check(solver.apply(trial), 0);
}

// For symmetric D and V the two equivalent density legs contribute equally
// to d<D,H>. LibRI's raw derivatives contain one leg (no physical EXX sign).
void finite_difference(int rank, bool gpu) {
    Basis b{{0,1},{1,1}};
    PeriodicEXX<> s(b,b);
    s.use_gpu(gpu);
    s.set_parallel(MPI_COMM_WORLD, positions, lattice, {1,1,1});
    Native<double> d;
    PeriodicEXX<>::Gradient dc, dv;
    PeriodicEXX<>::Strain dcr, dvr;
    auto set = [&](double displacement, double strain) {
        Native<double> c, v;
        if (!rank) for (int i : {0,1}) for (int j : {0,1}) {
            const auto jr = std::make_pair(j, Cell{});
            const auto put = [&](Native<double>& data, bool coefficient, double x) {
                RI::Tensor<double> t = coefficient ? RI::Tensor<double>({1,1,1}) : RI::Tensor<double>({1,1});
                t.ptr()[0] = x;
                data[i][jr] = std::move(t);
            };
            const double u = .12 + .21*i - .04*j, w = .16*(j-i);
            const double p = .2 - .07*i + .03*j, q = .08*(i+j+1);
            put(d, false, .3 + .11*(i+j));
            put(dc[0], true, i==j ? 0 : u);
            put(dv[0], false, w);
            put(dcr[0][1], true, p);
            put(dvr[0][1], false, q);
            put(c, true, .24 + .13*i - .16*j + displacement*(j-i)*u + strain*p);
            put(v, false, .33 + .09*(i+j) + displacement*(j-i)*w + strain*q);
        }
        s.set_Cs(c);
        s.set_Vs(v);
    };
    set(0,0);
    s.set_Ds(d);
    s.set_dCs(dc);
    s.set_dVs(dv);
    s.set_dCRs(dcr);
    s.set_dVRs(dvr);
    s.cal_force();
    s.cal_stress();
    const double f = s.force[0].at(0), g = s.stress(0,1);
    auto energy = [&](double x, double y) { set(x,y); s.cal_Hs(); return s.energy; };
    const double h = 1e-5;
    const double fx = (energy(h,0)-energy(-h,0))/(4*h);
    const double gy = (energy(0,h)-energy(0,-h))/(4*h);
    if (!rank) std::cout << "EXX finite differences force=" << f << "/" << fx
                         << " stress=" << g << "/" << gy << std::endl;
    if (!(std::abs(f-fx)<1e-9 && std::abs(f+s.force[0].at(1))<1e-9 && std::abs(g-gy)<1e-9))
        throw std::runtime_error("EXX finite difference mismatch");
}
} // namespace

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        if (provided < MPI_THREAD_MULTIPLE) throw std::runtime_error("LibRI oracle requires MPI_THREAD_MULTIPLE");
        bool gpu = false;
        gdla::Options cli_opts;
        for (int arg = 1; arg < argc; ++arg) {
            const std::string flag = argv[arg];
            if (flag == "--gpu") gpu = true;
            else if (flag == "--compact") cli_opts.periodic_gw.compact_gpu = true;
            else throw std::invalid_argument("Unknown test argument " + flag);
        }
        gdla::ScopedDefaultOptions cli_guard(cli_opts);
        if (!gpu) {
            check_cpu_halo_coverage();
            check_exx_panels();
            check_local_schedule();
            check_exchange_rounds(rank, ranks);
            check_node_exchange(rank, ranks);
            check_local_exchange(rank, ranks);
            check_cpu_halos(rank, ranks);
            check_cpu_policy(rank, ranks);
            check_cpu_closures<double>(rank, ranks);
            check_cpu_closures<std::complex<double>>(rank, ranks);
        }
        response_stars(rank, ranks, gpu);
        finite_difference(rank, gpu);
        verify<double>(rank, ranks, gpu);
        verify<std::complex<double>>(rank, ranks, gpu);
        verify<std::complex<double>>(rank, ranks, gpu, true);
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}

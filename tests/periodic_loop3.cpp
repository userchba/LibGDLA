#include <gdla/contractions.hpp>
#include <RI/ri/LRI.h>
#include <RI/physics/GW.h>
#include <RI/physics/RPA.h>
#include <cmath>
#include <iostream>

namespace {
using namespace gdla::contractions;
using Point = std::array<double, 3>;
const std::array<Point, 3> lattice{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
const std::map<int, Point> positions{{3, {0, 0, 0}}, {8, {0.5, 0.5, 0.5}}};

// Six distinct basis maps so any axis permutation or dimension mismatch fails immediately.
const periodic_detail::Dims3 left_dims{{
    {{3, 2}, {8, 1}}, // l0
    {{3, 3}, {8, 2}}, // l1
    {{3, 1}, {8, 3}}, // l2
}};
const periodic_detail::Dims3 right_dims{{
    {{3, 4}, {8, 2}}, // r0
    {{3, 2}, {8, 3}}, // r1
    {{3, 3}, {8, 1}}, // r2
}};

template<class T>
using NativeMap = typename PeriodicLoop3<T>::Native;

template<class T>
NativeMap<T> make_fixture(RI::Label::ab role, const periodic_detail::Dims3& ldims,
                          const periodic_detail::Dims3& rdims,
                          int seed, int rank, int ranks, Cell period, bool split) {
    NativeMap<T> result;
    int id = 0;
    for (const auto& pa : positions) {
        const int a = pa.first;
        for (const auto& pb : positions) {
            const int b = pb.first;
            for (int x = 0; x < period[0]; ++x) {
                for (int y = 0; y < period[1]; ++y, ++id) {
                    if ((id + seed * 3) % 7 == 4) continue;
                    const auto k = periodic_detail::key(a, b, {x, y, 0});
                    const auto shape = periodic_detail::loop3_tensor_shape(role, k, ldims, rdims);
                    auto add = [&](int owner, Cell r, double fraction) {
                        if (rank != owner) return;
                        RI::Tensor<T> t(shape);
                        for (std::size_t i = 0; i < shape.get_shape_all(); ++i) {
                            double re = double((id * 5 + i * 3 + seed * 7) % 17 + 1) / 23.0;
                            if ((id + i + seed) % 3 == 0) re = -re;
                            if constexpr (std::is_same_v<T, double>) t.ptr()[i] = fraction * re;
                            else t.ptr()[i] = fraction * T(re, double(int((id + seed * 2 + i) % 7) - 3) / 13.0);
                        }
                        result[a][{b, r}] = std::move(t);
                    };
                    add(id % ranks, {x, y, 0}, split ? 0.3 : 1.0);
                    if (split) add((id + 1) % ranks, {x - period[0], y + period[1], 0}, 0.7);
                }
            }
        }
    }
    return result;
}

template<class T>
void compare_maps(const NativeMap<T>& local, const NativeMap<T>& ref,
                  const Basis& out_row, const Basis& out_col,
                  Cell period, int rank, double& max_err, int& bad) {
    for (const auto& [a, p] : out_row) {
        for (const auto& [b, q] : out_col) {
            for (int x = -period[0] / 2; x < (period[0] + 1) / 2; ++x) {
                for (int y = -period[1] / 2; y < (period[1] + 1) / 2; ++y) {
                    const auto k = std::make_pair(b, Cell{x, y, 0});
                    int present = local.count(a) && local.at(a).count(k);
                    std::vector<T> value(p * q);
                    if (present) {
                        const auto& t = local.at(a).at(k);
                        if (t.shape.size() != 2 || t.shape[0] != p || t.shape[1] != q) bad = 1;
                        else std::copy_n(t.ptr(), p * q, value.data());
                    }
                    MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, value.data(), int(p * q),
                                  periodic_detail::datatype<T>(), MPI_SUM, MPI_COMM_WORLD);
                    if (present > 1) bad = 1;
                    if (!rank) {
                        const auto row_it = ref.find(a);
                        const bool has_ref = row_it != ref.end() && row_it->second.count(k);
                        const T* rptr = has_ref ? row_it->second.at(k).ptr() : nullptr;
                        if (has_ref && row_it->second.at(k).norm(2) > 1e-12 && present != 1) bad = 1;
                        for (std::size_t i = 0; i < p * q; ++i) {
                            const double d = std::abs(value[i] - (rptr ? rptr[i] : T(0)));
                            if (!std::isfinite(d)) bad = 1;
                            max_err = std::max(max_err, d);
                        }
                    }
                }
            }
        }
    }
}

template<class T>
void verify_all_18(int rank, int ranks, Cell period, bool gpu) {
    PeriodicLoop3<T> solver(left_dims, right_dims, 7);
    solver.use_gpu(gpu);
    solver.set_parallel(MPI_COMM_WORLD, positions, lattice, period);

    const double threshold = 0.05;
    solver.set_A(make_fixture<T>(RI::Label::ab::a, left_dims, right_dims, 1, rank, ranks, period, true), threshold);
    solver.set_B(make_fixture<T>(RI::Label::ab::b, left_dims, right_dims, 2, rank, ranks, period, true), threshold);
    for (int i = 2; i < int(RI::Label::array_ab.size()); ++i) {
        const auto link = RI::Label::array_ab[i];
        solver.set_tensor(link,
            make_fixture<T>(link, left_dims, right_dims, i + 3, rank, ranks, period, true),
            threshold);
    }

    // Build independent serial LibRI reference on rank 0.
    RI::LRI<int, int, 3, T> lri;
    if (!rank) {
        std::vector<RI::Label::ab_ab> all_labels(RI::Label::array_ab_ab.begin(), RI::Label::array_ab_ab.end());
        lri.set_parallel(MPI_COMM_SELF, positions, lattice, period, all_labels);
        lri.set_tensors_map2(
            make_fixture<T>(RI::Label::ab::a, left_dims, right_dims, 1, 0, 1, period, false),
            {RI::Label::ab::a}, {{"threshold_filter", threshold}}, "A");
        lri.set_tensors_map2(
            make_fixture<T>(RI::Label::ab::b, left_dims, right_dims, 2, 0, 1, period, false),
            {RI::Label::ab::b}, {{"threshold_filter", threshold}}, "B");
        for (int i = 2; i < int(RI::Label::array_ab.size()); ++i) {
            const auto link = RI::Label::array_ab[i];
            lri.set_tensors_map2(
                make_fixture<T>(link, left_dims, right_dims, i + 3, 0, 1, period, false),
                {link}, {{"threshold_filter", threshold}}, "M" + std::to_string(i));
        }
    }

    double worst_error = 0.0;
    int bad = 0;
    for (const auto label : RI::Label::array_ab_ab) {
        const auto got = solver.cal_loop3(label);
        NativeMap<T> ref;
        if (!rank) lri.cal_loop3({label}, ref);
        const int ua = RI::Label_Tools::get_unused_a(label);
        const int ub = RI::Label_Tools::get_unused_b(label);
        double err = 0.0;
        compare_maps<T>(got, ref, left_dims[ua], right_dims[ub], period, rank, err, bad);
        worst_error = std::max(worst_error, err);
        if (!rank && err > 1e-10) {
            std::cerr << "FAIL label=" << int(label) << " err=" << err << std::endl;
        }
    }

    if (gpu) {
        // Test device-resident output + cache invalidation on Crossed and Close22 patterns.
        for (const auto label : {RI::Label::ab_ab::a1b2_a2b1, RI::Label::ab_ab::a1b1_a2b2}) {
            const auto host_ref = solver.cal_loop3(label);
            solver.cal_loop3_device(label);
            std::size_t visited = 0, expected = 0;
            for (const auto& [a, row] : host_ref) expected += row.size();
            solver.for_each_device_result([&](int a, int b, Cell r, const RI::Shape_Vector& dims, const T* ptr) {
                if (!ptr || !host_ref.count(a) || !host_ref.at(a).count({b, r}) ||
                    dims.get_shape_all() != host_ref.at(a).at({b, r}).shape.get_shape_all()) bad = 1;
                ++visited;
            });
            if (visited != expected) bad = 1;
            const auto dl = solver.download_result();
            if (dl.size() != host_ref.size()) bad = 1;
            for (const auto& [a, row] : host_ref)
                for (const auto& [br, t] : row)
                    if (!dl.count(a) || !dl.at(a).count(br) || (dl.at(a).at(br) - t).norm(2) > 1e-10) bad = 1;
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &worst_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!rank) {
        std::cout << "all-18 ranks=" << ranks << " period=" << period[0] << "x" << period[1]
                  << " scalar_bytes=" << sizeof(T) << " gpu=" << gpu
                  << " max_abs=" << worst_error << " bad=" << bad << std::endl;
    }
    if (bad || worst_error > 1e-10) MPI_Abort(MPI_COMM_WORLD, 2);
}

template<class T>
void verify_gw_and_rpa_batches(int rank, int ranks, Cell period, bool gpu) {
    const Basis ao{{3, 2}, {8, 1}}, aux{{3, 1}, {8, 2}};
    const periodic_detail::Dims3 sym{aux, ao, ao};
    const double threshold = 0.1;

    PeriodicLoop3<T> solver(ao, aux, 7);
    solver.use_gpu(gpu);
    solver.set_parallel(MPI_COMM_WORLD, positions, lattice, period);

    auto c_dist = make_fixture<T>(RI::Label::ab::a, sym, sym, 1, rank, ranks, period, true);
    auto w_dist = make_fixture<T>(RI::Label::ab::a0b0, sym, sym, 2, rank, ranks, period, true);
    auto gp_dist = make_fixture<T>(RI::Label::ab::a1b1, sym, sym, 3, rank, ranks, period, true);
    auto gn_dist = make_fixture<T>(RI::Label::ab::a1b1, sym, sym, 4, rank, ranks, period, true);

    solver.set_AB(c_dist, threshold, "C");
    solver.set_tensor(RI::Label::ab::a0b0, w_dist, threshold, "W");
    for (auto lk : {RI::Label::ab::a1b1, RI::Label::ab::a1b2, RI::Label::ab::a2b1, RI::Label::ab::a2b2}) {
        solver.set_tensor(lk, gp_dist, threshold, "Gp");
        solver.set_tensor(lk, gn_dist, threshold, "Gn");
    }

    // 1. GW 4-pattern batch vs RI::GW
    NativeMap<T> sigma;
    solver.cal_loop3(
        {RI::Label::ab_ab::a0b0_a1b1, RI::Label::ab_ab::a0b0_a1b2,
         RI::Label::ab_ab::a0b0_a2b1, RI::Label::ab_ab::a0b0_a2b2},
        sigma, 1.0,
        {{RI::Label::ab::a, "C"}, {RI::Label::ab::b, "C"}, {RI::Label::ab::a0b0, "W"},
         {RI::Label::ab::a1b1, "Gp"}, {RI::Label::ab::a1b2, "Gp"},
         {RI::Label::ab::a2b1, "Gp"}, {RI::Label::ab::a2b2, "Gp"}});

    NativeMap<T> gw_ref;
    if (!rank) {
        RI::GW<int, int, 3, T> orig;
        orig.set_parallel(MPI_COMM_SELF, positions, lattice, period);
        orig.set_symmetry(false, {});
        orig.set_Cs(make_fixture<T>(RI::Label::ab::a, sym, sym, 1, 0, 1, period, false), threshold);
        orig.set_Ws(make_fixture<T>(RI::Label::ab::a0b0, sym, sym, 2, 0, 1, period, false), threshold);
        orig.set_Gs(make_fixture<T>(RI::Label::ab::a1b1, sym, sym, 3, 0, 1, period, false), threshold);
        orig.cal_Sigmas();
        gw_ref = std::move(orig.Sigmas);
    }
    double gw_err = 0.0;
    int bad = 0;
    compare_maps<T>(sigma, gw_ref, ao, ao, period, rank, gw_err, bad);

    // 2. RPA chi0 2-pattern batch (accumulated over both signs) vs RI::RPA
    NativeMap<T> chi0;
    solver.cal_loop3(
        {RI::Label::ab_ab::a1b1_a2b2, RI::Label::ab_ab::a1b2_a2b1},
        chi0, 1.0,
        {{RI::Label::ab::a, "C"}, {RI::Label::ab::b, "C"},
         {RI::Label::ab::a1b1, "Gp"}, {RI::Label::ab::a2b2, "Gn"},
         {RI::Label::ab::a1b2, "Gp"}, {RI::Label::ab::a2b1, "Gn"}});
    solver.cal_loop3(
        {RI::Label::ab_ab::a1b1_a2b2, RI::Label::ab_ab::a1b2_a2b1},
        chi0, 1.0,
        {{RI::Label::ab::a, "C"}, {RI::Label::ab::b, "C"},
         {RI::Label::ab::a1b1, "Gn"}, {RI::Label::ab::a2b2, "Gp"},
         {RI::Label::ab::a1b2, "Gn"}, {RI::Label::ab::a2b1, "Gp"}});

    NativeMap<T> rpa_ref;
    if (!rank) {
        RI::RPA<int, int, 3, T> orig;
        orig.set_parallel(MPI_COMM_SELF, positions, lattice, period);
        orig.set_symmetry(false, {});
        orig.set_Cs(make_fixture<T>(RI::Label::ab::a, sym, sym, 1, 0, 1, period, false), threshold);
        orig.set_Gs_pos(make_fixture<T>(RI::Label::ab::a1b1, sym, sym, 3, 0, 1, period, false), threshold);
        orig.set_Gs_neg(make_fixture<T>(RI::Label::ab::a1b1, sym, sym, 4, 0, 1, period, false), threshold);
        orig.cal_chi0s();
        rpa_ref = std::move(orig.chi0s);
    }
    double rpa_err = 0.0;
    compare_maps<T>(chi0, rpa_ref, aux, aux, period, rank, rpa_err, bad);

    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &gw_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &rpa_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!rank) {
        std::cout << "batches ranks=" << ranks << " scalar_bytes=" << sizeof(T)
                  << " gpu=" << gpu << " gw_err=" << gw_err << " rpa_err=" << rpa_err
                  << " bad=" << bad << std::endl;
    }
    if (bad || gw_err > 1e-10 || rpa_err > 1e-10) MPI_Abort(MPI_COMM_WORLD, 3);
}
} // namespace

int main(int argc, char** argv) {
    int level, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &level);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        if (level < MPI_THREAD_MULTIPLE)
            throw std::runtime_error("LibRI reference needs MPI_THREAD_MULTIPLE");
        const bool gpu = argc > 1 && std::string(argv[1]) == "--gpu";
        verify_all_18<double>(rank, ranks, {2, 3, 1}, gpu);
        verify_all_18<std::complex<double>>(rank, ranks, {2, 3, 1}, gpu);
        verify_gw_and_rpa_batches<double>(rank, ranks, {2, 3, 1}, gpu);
        verify_gw_and_rpa_batches<std::complex<double>>(rank, ranks, {2, 3, 1}, gpu);
    } catch (const std::exception& e) {
        std::cerr << "rank " << rank << ": " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}

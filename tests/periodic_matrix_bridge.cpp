#include <gdla/contractions/periodic_gw.hpp>
#include <gdla/contractions/periodic_loop3.hpp>
#include <gdla/matrix.hpp>
#include "backend_args.hpp"

#include <cmath>
#include <complex>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using gdla::Axis;
using gdla::Format;
using gdla::Grid;
using gdla::Matrix;
using gdla::Partition;
using gdla::Storage;
using gdla::Structure;
using gdla::Uplo;
using gdla::contractions::PeriodicGW;
using gdla::contractions::periodic_detail::Native;
using gdla::contractions::PeriodicLoop3;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<class T>
T val(int seed, int i, int j, int k = 0) {
    const double re = ((7 * i + 11 * j + 5 * k + 3 * seed) % 19 - 9) / 16.0;
    if constexpr (std::is_same_v<T, double>) {
        return re;
    } else {
        const double im = ((13 * i + 3 * j + 7 * k + 5 * seed) % 17 - 8) / 16.0;
        return T(re, im);
    }
}

using Basis = std::map<int, std::size_t>;
using Cell = std::array<int, 3>;

struct LayoutSpec {
    Storage storage;
    Partition partition;
    const char* name;
};

constexpr LayoutSpec kLayouts[4] = {
    {Storage::Dense, Partition::Fixed, "Dense+Fixed"},
    {Storage::Dense, Partition::AtomPair, "Dense+AtomPair"},
    {Storage::Tiled, Partition::Fixed, "Tiled+Fixed"},
    {Storage::Tiled, Partition::AtomPair, "Tiled+AtomPair"},
};

Axis make_axis(const Basis& basis, Partition part, int fixed_block) {
    std::vector<int> widths;
    std::vector<int> ids;
    int total = 0;
    for (const auto& [atom, w] : basis) {
        widths.push_back(int(w));
        ids.push_back(atom);
        total += int(w);
    }
    if (part == Partition::AtomPair) return Axis::atom(widths, ids);
    return Axis::fixed(total, fixed_block);
}

// Compute atom -> global offset map matching Basis sorted-key order.
std::map<int, int> atom_offsets(const Basis& basis) {
    std::map<int, int> off;
    int cur = 0;
    for (const auto& [atom, w] : basis) {
        off[atom] = cur;
        cur += int(w);
    }
    return off;
}

template<class T>
std::vector<T> build_dense_global(const Basis& rb, const Basis& cb, int seed, bool symmetric = false) {
    int nr = 0, nc = 0;
    for (const auto& [_, w] : rb) nr += int(w);
    for (const auto& [_, w] : cb) nc += int(w);
    std::vector<T> mat(std::size_t(nr) * nc);
    for (int i = 0; i < nr; ++i) {
        for (int j = 0; j < nc; ++j) {
            if (symmetric) {
                const int a = std::min(i, j), b = std::max(i, j);
                mat[std::size_t(i) * nc + j] = val<T>(seed, a, b);
            } else {
                mat[std::size_t(i) * nc + j] = val<T>(seed, i, j);
            }
        }
    }
    return mat;
}

template<class T>
typename PeriodicLoop3<T>::Native native_from_global_2d(
    const Basis& rb, const Basis& cb, const std::vector<T>& global, Cell cell, int rank) {
    typename PeriodicLoop3<T>::Native out;
    if (rank != 0) return out;
    int nc = 0;
    for (const auto& [_, w] : cb) nc += int(w);
    const auto ro = atom_offsets(rb);
    const auto co = atom_offsets(cb);
    for (const auto& [a, nr_a] : rb) {
        for (const auto& [b, nc_b] : cb) {
            RI::Tensor<T> tile({nr_a, nc_b});
            for (std::size_t i = 0; i < nr_a; ++i)
                for (std::size_t j = 0; j < nc_b; ++j)
                    tile(i, j) = global[std::size_t(ro.at(a) + int(i)) * nc + (co.at(b) + int(j))];
            out[a].emplace(std::make_pair(b, cell), std::move(tile));
        }
    }
    return out;
}

template<class T>
typename PeriodicLoop3<T>::Native build_native_3d(
    const Basis& b0, const Basis& b1, const Basis& b2,
    const std::vector<Cell>& cells, int seed, int rank) {
    typename PeriodicLoop3<T>::Native out;
    if (rank != 0) return out;
    for (const auto& [a, n0] : b0) {
        const std::size_t n1 = b1.at(a);
        for (const auto& [b, n2] : b2) {
            for (const Cell& c : cells) {
                RI::Tensor<T> tile({n0, n1, n2});
                const int cseed = seed + 31 * c[0] + 17 * c[1] + 13 * c[2];
                for (std::size_t i = 0; i < n0; ++i)
                    for (std::size_t j = 0; j < n1; ++j)
                        for (std::size_t k = 0; k < n2; ++k)
                            tile(i, j, k) = val<T>(cseed + a * 7 + b * 11, int(i), int(j), int(k));
                out[a].emplace(std::make_pair(b, c), std::move(tile));
            }
        }
    }
    return out;
}

template<class T>
void fill_matrix_from_global(Matrix<T>& mat, const std::vector<T>& global, int nc) {
    for (int r = 0; r < mat.rows().blocks(); ++r) {
        for (int c = 0; c < mat.cols().blocks(); ++c) {
            if (mat.owner(r, c) != mat.grid().rank() || !mat.stored_side(r, c)) continue;
            auto tile = gdla::make_tile<T>(mat.physical_rows(r), mat.physical_cols(c));
            std::fill_n(tile.ptr(), tile.data->size(), T{});
            for (int i = 0; i < mat.rows().width(r); ++i)
                for (int j = 0; j < mat.cols().width(c); ++j)
                    tile(i, j) = global[std::size_t(mat.rows().offset(r) + i) * nc
                                        + (mat.cols().offset(c) + j)];
            mat.set_tile_by_id(mat.rows().id(r), mat.cols().id(c), tile);
        }
    }
}

// Gather distributed Native result for a single Cell into a dense global matrix on all ranks.
template<class T>
std::vector<T> gather_native_cell(MPI_Comm comm, const Basis& rb, const Basis& cb,
                                  const typename PeriodicLoop3<T>::Native& native,
                                  Cell target, Cell period = {1, 1, 1}) {
    target = gdla::contractions::periodic_detail::displacement(target, {0, 0, 0}, {0, 0, 0}, period);
    int nr = 0, nc = 0;
    for (const auto& [_, w] : rb) nr += int(w);
    for (const auto& [_, w] : cb) nc += int(w);
    const auto ro = atom_offsets(rb);
    const auto co = atom_offsets(cb);
    std::vector<double> local_re(std::size_t(nr) * nc, 0.0);
    std::vector<double> local_im(std::size_t(nr) * nc, 0.0);
    for (const auto& [a, row] : native) {
        for (const auto& [br, tile] : row) {
            if (br.second != target || tile.empty()) continue;
            const int b = br.first;
            const std::size_t nr_a = rb.at(a), nc_b = cb.at(b);
            for (std::size_t i = 0; i < nr_a; ++i) {
                for (std::size_t j = 0; j < nc_b; ++j) {
                    const std::size_t idx = std::size_t(ro.at(a) + int(i)) * nc + (co.at(b) + int(j));
                    if constexpr (std::is_same_v<T, double>) {
                        local_re[idx] += tile(i, j);
                    } else {
                        local_re[idx] += tile(i, j).real();
                        local_im[idx] += tile(i, j).imag();
                    }
                }
            }
        }
    }
    std::vector<double> sum_re(local_re.size(), 0.0);
    MPI_Allreduce(local_re.data(), sum_re.data(), int(local_re.size()), MPI_DOUBLE, MPI_SUM, comm);
    std::vector<T> out(local_re.size());
    if constexpr (std::is_same_v<T, double>) {
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = sum_re[i];
    } else {
        std::vector<double> sum_im(local_im.size(), 0.0);
        MPI_Allreduce(local_im.data(), sum_im.data(), int(local_im.size()), MPI_DOUBLE, MPI_SUM, comm);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = T(sum_re[i], sum_im[i]);
    }
    return out;
}

template<class T>
void verify_matrix_against_global(const Matrix<T>& mat, const std::vector<T>& ref, int nc,
                                  const std::string& label) {
    double max_err = 0.0;
    double max_ref = 0.0;
    for (int r = 0; r < mat.rows().blocks(); ++r) {
        for (int c = 0; c < mat.cols().blocks(); ++c) {
            if (mat.owner(r, c) != mat.grid().rank() || !mat.stored_side(r, c)) continue;
            const bool has = mat.has_local(r, c);
            auto tile = has ? mat.local_tile(r, c)
                            : gdla::make_tile<T>(mat.physical_rows(r), mat.physical_cols(c));
            if (!has) std::fill_n(tile.ptr(), tile.data->size(), T{});
            for (int i = 0; i < mat.rows().width(r); ++i) {
                for (int j = 0; j < mat.cols().width(c); ++j) {
                    const int gi = mat.rows().offset(r) + i;
                    const int gj = mat.cols().offset(c) + j;
                    const T expected = ref[std::size_t(gi) * nc + gj];
                    const T got = tile(i, j);
                    const double err = std::abs(got - expected);
                    max_err = std::max(max_err, err);
                    max_ref = std::max(max_ref, std::abs(expected));
                }
            }
        }
    }
    double global_err = 0.0, global_ref = 0.0;
    MPI_Allreduce(&max_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, mat.grid().comm());
    MPI_Allreduce(&max_ref, &global_ref, 1, MPI_DOUBLE, MPI_MAX, mat.grid().comm());
    const double tol = 1e-11 * (1.0 + global_ref);
    if (!(global_err <= tol)) {
        throw std::runtime_error(label + " mismatch: max_err=" + std::to_string(global_err)
                                 + " tol=" + std::to_string(tol));
    }
}

template<class T>
void test_periodic_gw_all_formats(const Grid& grid, bool use_gpu) {
    MPI_Comm comm = grid.comm();
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    const Basis ao{{0, 3}, {1, 5}, {2, 2}, {3, 4}};   // total 14
    const Basis aux{{0, 4}, {1, 3}, {2, 5}, {3, 2}};  // total 14
    const std::map<int, std::array<double, 3>> pos{
        {0, {0.0, 0.0, 0.0}}, {1, {1.2, 0.0, 0.0}},
        {2, {0.0, 1.3, 0.0}}, {3, {1.2, 1.3, 0.0}},
    };
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };
    const Cell period{1, 1, 1};
    const Cell origin{0, 0, 0};

    const auto C_nat = build_native_3d<T>(aux, ao, ao, {origin}, 11, rank);
    const auto W_glob = build_dense_global<T>(aux, aux, 23);
    const auto G_glob = build_dense_global<T>(ao, ao, 37);
    const auto W_nat = native_from_global_2d<T>(aux, aux, W_glob, origin, rank);
    const auto G_nat = native_from_global_2d<T>(ao, ao, G_glob, origin, rank);

    // Reference via Native path.
    PeriodicGW<T> ref_gw(ao, aux);
    if (use_gpu) ref_gw.use_gpu(true);
    ref_gw.set_parallel(comm, pos, lat, period);
    ref_gw.set_Cs(C_nat, 0.0);
    ref_gw.set_Ws(W_nat, 0.0);
    ref_gw.set_Gs(G_nat, 0.0);
    ref_gw.cal_Sigmas();
    const auto sigma_ref = gather_native_cell<T>(comm, ao, ao, ref_gw.Sigmas, origin);

    // Test all 4 Matrix<T> layouts: Dense/Tiled x Fixed/AtomPair.
    for (const auto& spec : kLayouts) {
        const Axis aux_ax = make_axis(aux, spec.partition, 3); // 3 does not align with {4,3,5,2}
        const Axis ao_ax = make_axis(ao, spec.partition, 4);   // 4 does not align with {3,5,2,4}
        Matrix<T> W_mat(grid, spec.storage, spec.partition, aux_ax, aux_ax);
        Matrix<T> G_mat(grid, spec.storage, spec.partition, ao_ax, ao_ax);
        Matrix<T> S_mat(grid, spec.storage, spec.partition, ao_ax, ao_ax);
        fill_matrix_from_global(W_mat, W_glob, 14);
        fill_matrix_from_global(G_mat, G_glob, 14);

        PeriodicGW<T> gw(ao, aux);
        if (use_gpu) gw.use_gpu(true);
        gw.set_parallel(comm, pos, lat, period);
        gw.set_Cs(C_nat, 0.0);
        gw.set_Ws(W_mat);
        gw.set_Gs(G_mat);
        gw.cal_Sigmas(S_mat);

        verify_matrix_against_global(S_mat, sigma_ref, 14,
            std::string("PeriodicGW ") + (std::is_same_v<T, double> ? "double " : "complex ") + spec.name);

        // Combine Matrix input, restricted outputs and the two-sign route.
        // Reusing the same solver after changing sectors must rebuild its plan.
        if (gw.can_try_Sigmas_pair()) {
            auto minus = G_glob;
            for (auto& elem : minus) elem *= -2.0;
            Matrix<T> G_minus(grid, spec.storage, spec.partition, ao_ax, ao_ax);
            fill_matrix_from_global(G_minus, minus, 14);
            gw.set_Gs(G_minus, 0.0, "minus");
            gw.set_symmetry(true, {{{0, 1}, {origin}}});
            std::array<typename PeriodicGW<T>::Native, 2> pair;
            require(gw.try_cal_Sigmas_pair("", "", {"", "minus"}, pair), "Matrix pair declined");
            for (int sign = 0; sign < 2; ++sign) {
                const auto got = gather_native_cell<T>(comm, ao, ao, pair[sign], origin);
                for (std::size_t i = 0; i < got.size(); ++i) {
                    const bool keep = i / 14 < ao.at(0) && i % 14 >= ao.at(0) && i % 14 < ao.at(0) + ao.at(1);
                    const T want = keep ? (sign ? -2.0 : 1.0) * sigma_ref[i] : T{};
                    require(std::abs(got[i] - want) <= 1e-11 * (1.0 + std::abs(want)),
                            "Restricted Matrix pair mismatch");
                }
            }
            gw.set_symmetry(false, {});
            gw.cal_Sigmas(S_mat);
            verify_matrix_against_global(S_mat, sigma_ref, 14, "Matrix after restoring all sectors");
        }
    }
}

template<class T>
void test_periodic_loop3_topologies(const Grid& grid, bool use_gpu) {
    MPI_Comm comm = grid.comm();
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    // Non-square left != right bases to verify row/col slicing independently.
    const Basis l0{{0, 3}, {1, 2}, {2, 4}}; // total 9
    const Basis l1{{0, 2}, {1, 4}, {2, 3}}; // total 9
    const Basis l2{{0, 4}, {1, 3}, {2, 2}}; // total 9
    const Basis r0{{0, 2}, {1, 3}, {2, 5}}; // total 10
    const Basis r1{{0, 3}, {1, 2}, {2, 3}}; // total 8
    const Basis r2{{0, 2}, {1, 4}, {2, 3}}; // total 9
    const typename PeriodicLoop3<T>::Dims left{l0, l1, l2};
    const typename PeriodicLoop3<T>::Dims right{r0, r1, r2};
    const std::map<int, std::array<double, 3>> pos{
        {0, {0.0, 0.0, 0.0}}, {1, {1.1, 0.0, 0.0}}, {2, {0.0, 1.1, 0.0}},
    };
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };
    const Cell period{1, 1, 1};
    const Cell origin{0, 0, 0};

    const auto A_nat = build_native_3d<T>(l0, l1, l2, {origin}, 5, rank);
    const auto B_nat = build_native_3d<T>(r0, r1, r2, {origin}, 13, rank);

    using Pattern = typename PeriodicLoop3<T>::Pattern;
    using Link = typename PeriodicLoop3<T>::Link;
    // One representative pattern from each of the 5 topologies:
    // Close22, Close21, Close12, Pair11, Crossed
    const std::vector<Pattern> patterns{
        Pattern::a0b0_a1b1, // Close22
        Pattern::a1b0_a2b1, // Close21
        Pattern::a0b1_a1b2, // Close12
        Pattern::a1b1_a2b2, // Pair11
        Pattern::a0b2_a2b0, // Crossed
    };
    {
        std::set<gdla::contractions::periodic_detail::Loop3Topology> seen;
        for (Pattern p : patterns)
            seen.insert(gdla::contractions::periodic_detail::canonicalize(p).topology);
        require(seen.size() == 5, "Topology test list must cover all 5 distinct Loop3 topologies");
    }

    auto total_size = [](const Basis& b) {
        int s = 0;
        for (const auto& [_, w] : b) s += int(w);
        return s;
    };

    for (Pattern pat : patterns) {
        const auto links = gdla::contractions::periodic_detail::loop3_links(pat);
        const auto cp = gdla::contractions::periodic_detail::canonicalize(pat);
        const Basis& out_rb = left[cp.unused_a];
        const Basis& out_cb = right[cp.unused_b];
        const int out_nc = total_size(out_cb);

        const int x0 = RI::Label_Tools::get_a(links[0]);
        const int y0 = RI::Label_Tools::get_b(links[0]);
        const int x1 = RI::Label_Tools::get_a(links[1]);
        const int y1 = RI::Label_Tools::get_b(links[1]);

        const auto M0_glob = build_dense_global<T>(left[x0], right[y0], 41 + int(pat));
        const auto M1_glob = build_dense_global<T>(left[x1], right[y1], 67 + int(pat));
        const auto M0_nat = native_from_global_2d<T>(left[x0], right[y0], M0_glob, origin, rank);
        const auto M1_nat = native_from_global_2d<T>(left[x1], right[y1], M1_glob, origin, rank);

        PeriodicLoop3<T> ref(left, right);
        if (use_gpu) ref.use_gpu(true);
        ref.set_parallel(comm, pos, lat, period);
        ref.set_A(A_nat, 0.0);
        ref.set_B(B_nat, 0.0);
        ref.set_tensor(links[0], M0_nat, 0.0);
        ref.set_tensor(links[1], M1_nat, 0.0);
        const auto nat_out = ref.cal_loop3(pat);
        const auto ref_glob = gather_native_cell<T>(comm, out_rb, out_cb, nat_out, origin);

        for (const auto& spec : kLayouts) {
            Matrix<T> M0_mat(grid, spec.storage, spec.partition,
                             make_axis(left[x0], spec.partition, 3),
                             make_axis(right[y0], spec.partition, 4));
            Matrix<T> M1_mat(grid, spec.storage, spec.partition,
                             make_axis(left[x1], spec.partition, 4),
                             make_axis(right[y1], spec.partition, 3));
            Matrix<T> out_mat(grid, spec.storage, spec.partition,
                              make_axis(out_rb, spec.partition, 3),
                              make_axis(out_cb, spec.partition, 4));
            fill_matrix_from_global(M0_mat, M0_glob, total_size(right[y0]));
            fill_matrix_from_global(M1_mat, M1_glob, total_size(right[y1]));

            PeriodicLoop3<T> eng(left, right);
            if (use_gpu) eng.use_gpu(true);
            eng.set_parallel(comm, pos, lat, period);
            eng.set_A(A_nat, 0.0);
            eng.set_B(B_nat, 0.0);
            eng.set_tensor(links[0], M0_mat);
            eng.set_tensor(links[1], M1_mat);
            eng.cal_loop3(pat, out_mat);

            verify_matrix_against_global(out_mat, ref_glob, out_nc,
                std::string("Loop3 pat=") + std::to_string(int(pat)) + " " + spec.name);
        }
    }
}

void test_hermitian_and_multicell(const Grid& grid, bool use_gpu) {
    MPI_Comm comm = grid.comm();
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    const Basis ao{{0, 3}, {1, 4}, {2, 2}};  // total 9
    const Basis aux{{0, 4}, {1, 2}, {2, 3}}; // total 9
    const std::map<int, std::array<double, 3>> pos{
        {0, {0.0, 0.0, 0.0}}, {1, {1.2, 0.0, 0.0}}, {2, {0.0, 1.2, 0.0}},
    };
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };

    // 1. Hermitian real Matrix<double> import (Upper & Lower) on Dense+Fixed and Tiled+AtomPair.
    {
        const Cell period{1, 1, 1}, origin{0, 0, 0};
        const auto C_nat = build_native_3d<double>(aux, ao, ao, {origin}, 17, rank);
        const auto W_glob = build_dense_global<double>(aux, aux, 29, true);
        const auto G_glob = build_dense_global<double>(ao, ao, 43, true);
        const auto W_nat = native_from_global_2d<double>(aux, aux, W_glob, origin, rank);
        const auto G_nat = native_from_global_2d<double>(ao, ao, G_glob, origin, rank);

        PeriodicGW<double> ref_gw(ao, aux);
        if (use_gpu) ref_gw.use_gpu(true);
        ref_gw.set_parallel(comm, pos, lat, period);
        ref_gw.set_Cs(C_nat, 0.0);
        ref_gw.set_Ws(W_nat, 0.0);
        ref_gw.set_Gs(G_nat, 0.0);
        ref_gw.cal_Sigmas();
        const auto sigma_ref = gather_native_cell<double>(comm, ao, ao, ref_gw.Sigmas, origin);

        for (Uplo uplo : {Uplo::Upper, Uplo::Lower}) {
            // gdla::Matrix supports Hermitian half-storage on Tiled formats (Tiled+Fixed and Tiled+AtomPair).
            for (const auto& spec : {kLayouts[2], kLayouts[3]}) {
                const Axis aux_ax = make_axis(aux, spec.partition, 4);
                const Axis ao_ax = make_axis(ao, spec.partition, 4);
                Matrix<double> W_mat(grid, spec.storage, spec.partition, aux_ax, aux_ax, Structure::Hermitian, uplo);
                Matrix<double> G_mat(grid, spec.storage, spec.partition, ao_ax, ao_ax, Structure::Hermitian, uplo);
                Matrix<double> S_mat(grid, spec.storage, spec.partition, ao_ax, ao_ax, Structure::General);
                fill_matrix_from_global(W_mat, W_glob, 9);
                fill_matrix_from_global(G_mat, G_glob, 9);

                PeriodicGW<double> gw(ao, aux);
                if (use_gpu) gw.use_gpu(true);
                gw.set_parallel(comm, pos, lat, period);
                gw.set_Cs(C_nat, 0.0);
                gw.set_Ws(W_mat);
                gw.set_Gs(G_mat);
                gw.cal_Sigmas(S_mat);
                verify_matrix_against_global(S_mat, sigma_ref, 9,
                    std::string("Hermitian ") + spec.name);
            }
        }
    }

    // 2. Multi-cell (period = {2,1,1}) single-Cell export via export_Sigmas(out, cell).
    {
        const Cell period{2, 1, 1}, c0{0, 0, 0}, c1{1, 0, 0};
        const auto C_nat = build_native_3d<double>(aux, ao, ao, {c0, c1}, 53, rank);
        const auto W0_glob = build_dense_global<double>(aux, aux, 59);
        const auto W1_glob = build_dense_global<double>(aux, aux, 61);
        const auto G0_glob = build_dense_global<double>(ao, ao, 71);
        const auto G1_glob = build_dense_global<double>(ao, ao, 73);
        auto W_nat = native_from_global_2d<double>(aux, aux, W0_glob, c0, rank);
        auto W1_nat = native_from_global_2d<double>(aux, aux, W1_glob, c1, rank);
        for (auto& [a, row] : W1_nat)
            for (auto& [br, t] : row) W_nat[a].emplace(br, std::move(t));
        auto G_nat = native_from_global_2d<double>(ao, ao, G0_glob, c0, rank);
        auto G1_nat = native_from_global_2d<double>(ao, ao, G1_glob, c1, rank);
        for (auto& [a, row] : G1_nat)
            for (auto& [br, t] : row) G_nat[a].emplace(br, std::move(t));

        PeriodicGW<double> gw(ao, aux);
        if (use_gpu) gw.use_gpu(true);
        gw.set_parallel(comm, pos, lat, period);
        gw.set_Cs(C_nat, 0.0);
        gw.set_Ws(W_nat, 0.0);
        gw.set_Gs(G_nat, 0.0);
        if (use_gpu) {
            gw.cal_Sigmas_device();
            gw.download_Sigmas();
        } else {
            gw.cal_Sigmas();
        }
        const auto ref_c0 = gather_native_cell<double>(comm, ao, ao, gw.Sigmas, c0, period);
        const auto ref_c1 = gather_native_cell<double>(comm, ao, ao, gw.Sigmas, c1, period);

        const Axis ao_ax = make_axis(ao, Partition::Fixed, 4);
        Matrix<double> out0(grid, Storage::Dense, Partition::Fixed, ao_ax, ao_ax);
        Matrix<double> out1(grid, Storage::Tiled, Partition::AtomPair,
                            make_axis(ao, Partition::AtomPair, 4),
                            make_axis(ao, Partition::AtomPair, 4));
        gw.export_Sigmas(out0, c0);
        gw.export_Sigmas(out1, c1);
        verify_matrix_against_global(out0, ref_c0, 9, "MultiCell export c0");
        verify_matrix_against_global(out1, ref_c1, 9, "MultiCell export c1");

        // P1 #6 regression: cal_Sigmas(Matrix&) preserves Sigmas on CPU & GPU for subsequent export_Sigmas.
        PeriodicGW<double> gw_direct(ao, aux);
        if (use_gpu) gw_direct.use_gpu(true);
        gw_direct.set_parallel(comm, pos, lat, period);
        gw_direct.set_Cs(C_nat, 0.0);
        gw_direct.set_Ws(W_nat, 0.0);
        gw_direct.set_Gs(G_nat, 0.0);
        Matrix<double> direct_c0(grid, Storage::Dense, Partition::Fixed, ao_ax, ao_ax);
        Matrix<double> direct_c1(grid, Storage::Tiled, Partition::AtomPair,
                                 make_axis(ao, Partition::AtomPair, 4),
                                 make_axis(ao, Partition::AtomPair, 4));
        gw_direct.cal_Sigmas(direct_c0);
        gw_direct.export_Sigmas(direct_c1, c1);
        verify_matrix_against_global(direct_c0, ref_c0, 9, "Direct cal_Sigmas(Matrix) c0");
        verify_matrix_against_global(direct_c1, ref_c1, 9, "Post-cal_Sigmas export_Sigmas c1");
    }
}

// P1 #1 regression: sparse Tiled Matrix where only a strict subset of ranks exchanges traffic.
void test_sparse_idle_ranks(const Grid& grid, bool use_gpu) {
    MPI_Comm comm = grid.comm();
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    const Basis ao{{0, 3}, {1, 2}, {2, 2}};
    const Basis aux{{0, 4}, {1, 2}, {2, 2}};
    const std::map<int, std::array<double, 3>> pos{
        {0, {0.0, 0.0, 0.0}}, {1, {1.2, 0.0, 0.0}}, {2, {0.0, 1.2, 0.0}},
    };
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };
    const Cell period{1, 1, 1}, origin{0, 0, 0};

    const auto C_nat = build_native_3d<double>(aux, ao, ao, {origin}, 11, rank);
    // Populate only atom pair (0, 0) in W and G so on 4 ranks only a strict subset has traffic.
    Native<double> W_nat, G_nat;
    if (rank == 0) {
        RI::Tensor<double> wt({4, 4});
        for (int i = 0; i < 16; ++i) wt.ptr()[i] = 0.2 + 0.05 * i;
        W_nat[0].emplace(std::make_pair(0, origin), std::move(wt));
        RI::Tensor<double> gt({3, 3});
        for (int i = 0; i < 9; ++i) gt.ptr()[i] = -0.3 + 0.07 * i;
        G_nat[0].emplace(std::make_pair(0, origin), std::move(gt));
    }

    PeriodicGW<double> ref_gw(ao, aux);
    if (use_gpu) ref_gw.use_gpu(true);
    ref_gw.set_parallel(comm, pos, lat, period);
    ref_gw.set_Cs(C_nat, 0.0);
    ref_gw.set_Ws(W_nat, 0.0);
    ref_gw.set_Gs(G_nat, 0.0);
    ref_gw.cal_Sigmas();
    const auto ref_glob = gather_native_cell<double>(comm, ao, ao, ref_gw.Sigmas, origin);

    const Axis aux_ax = make_axis(aux, Partition::AtomPair, 4);
    const Axis ao_ax = make_axis(ao, Partition::AtomPair, 3);
    Matrix<double> W_mat(grid, Storage::Tiled, Partition::AtomPair, aux_ax, aux_ax);
    Matrix<double> G_mat(grid, Storage::Tiled, Partition::AtomPair, ao_ax, ao_ax);
    Matrix<double> S_mat(grid, Storage::Tiled, Partition::AtomPair, ao_ax, ao_ax);
    if (W_mat.owner(0, 0) == rank) {
        RI::Tensor<double> wt({4, 4});
        for (int i = 0; i < 16; ++i) wt.ptr()[i] = 0.2 + 0.05 * i;
        W_mat.set_tile(0, 0, wt);
    }
    if (G_mat.owner(0, 0) == rank) {
        RI::Tensor<double> gt({3, 3});
        for (int i = 0; i < 9; ++i) gt.ptr()[i] = -0.3 + 0.07 * i;
        G_mat.set_tile(0, 0, gt);
    }

    PeriodicGW<double> gw(ao, aux);
    if (use_gpu) gw.use_gpu(true);
    gw.set_parallel(comm, pos, lat, period);
    gw.set_Cs(C_nat, 0.0);
    gw.set_Ws(W_mat);
    gw.set_Gs(G_mat);
    gw.cal_Sigmas(S_mat);
    verify_matrix_against_global(S_mat, ref_glob, 7, "Sparse idle-rank transport");
}

// P1 #2 regression: unified max-norm > threshold screening on CPU & GPU (real & complex).
template<class T>
void test_threshold_screening(const Grid& grid, bool use_gpu) {
    MPI_Comm comm = grid.comm();
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    const Basis ao{{0, 2}, {1, 2}, {2, 2}};  // total 6
    const Basis aux{{0, 2}, {1, 2}, {2, 2}}; // total 6
    const std::array<Basis, 3> left{ao, ao, ao};
    const std::array<Basis, 3> right{ao, ao, ao};
    const std::map<int, std::array<double, 3>> pos{
        {0, {0.0, 0.0, 0.0}}, {1, {1.1, 0.0, 0.0}}, {2, {0.0, 1.1, 0.0}},
    };
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };
    const Cell period{1, 1, 1}, origin{0, 0, 0};

    const auto A_nat = build_native_3d<T>(ao, ao, ao, {origin}, 7, rank);
    const auto B_nat = build_native_3d<T>(ao, ao, ao, {origin}, 19, rank);
    const auto M2_glob = build_dense_global<T>(ao, ao, 31);
    const auto M2_nat = native_from_global_2d<T>(ao, ao, M2_glob, origin, rank);

    // Construct M1 with controlled per-block max-norms: 0.0, 0.25 (< 0.5), 0.5 (== 0.5), 0.75 (> 0.5), 1.25 (> 0.5).
    std::vector<T> M1_glob(36, T{});
    auto set_blk = [&](int a, int b, T val) {
        const int r0 = a * 2, c0 = b * 2;
        M1_glob[r0 * 6 + c0] = val;
        M1_glob[(r0 + 1) * 6 + (c0 + 1)] = val * T(0.5);
    };
    auto make_val = [](double mag) -> T {
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            // (0.6*mag, 0.8*mag) has exact hypot = mag.
            return T(0.6 * mag, 0.8 * mag);
        } else {
            return T(mag);
        }
    };
    set_blk(0, 0, T{});               // max_norm = 0.0
    set_blk(0, 1, make_val(0.25));    // max_norm = 0.25 < 0.5
    set_blk(1, 1, make_val(0.50));    // max_norm = 0.50 == 0.5 (dropped by strict >)
    set_blk(1, 2, make_val(0.75));    // max_norm = 0.75 > 0.5
    set_blk(2, 2, make_val(1.25));    // max_norm = 1.25 > 0.5

    const auto M1_nat = native_from_global_2d<T>(ao, ao, M1_glob, origin, rank);
    using Pattern = typename PeriodicLoop3<T>::Pattern;
    using Link = typename PeriodicLoop3<T>::Link;

    std::vector<T> out_t0_ref;
    for (double thr : {0.0, 0.5}) {
        PeriodicLoop3<T> ref(left, right);
        if (use_gpu) ref.use_gpu(true);
        ref.set_parallel(comm, pos, lat, period);
        ref.set_A(A_nat, 0.0);
        ref.set_B(B_nat, 0.0);
        ref.set_tensor(Link::a1b1, M1_nat, thr);
        ref.set_tensor(Link::a2b2, M2_nat, 0.0);
        const auto nat_out = ref.cal_loop3(Pattern::a1b1_a2b2);
        const auto ref_glob = gather_native_cell<T>(comm, ao, ao, nat_out, origin);
        if (thr == 0.0) out_t0_ref = ref_glob;
        else {
            double diff = 0.0;
            for (std::size_t i = 0; i < ref_glob.size(); ++i)
                diff = std::max(diff, std::abs(ref_glob[i] - out_t0_ref[i]));
            require(diff > 1e-3, "Nonzero threshold test must actually screen blocks");
        }

        for (const auto& spec : {kLayouts[0], kLayouts[3]}) {
            const Axis ax = make_axis(ao, spec.partition, 3);
            Matrix<T> M1_mat(grid, spec.storage, spec.partition, ax, ax);
            Matrix<T> M2_mat(grid, spec.storage, spec.partition, ax, ax);
            Matrix<T> out_mat(grid, spec.storage, spec.partition, ax, ax);
            fill_matrix_from_global(M1_mat, M1_glob, 6);
            fill_matrix_from_global(M2_mat, M2_glob, 6);

            PeriodicLoop3<T> eng(left, right);
            if (use_gpu) eng.use_gpu(true);
            eng.set_parallel(comm, pos, lat, period);
            eng.set_A(A_nat, 0.0);
            eng.set_B(B_nat, 0.0);
            eng.set_tensor(Link::a1b1, M1_mat, thr);
            eng.set_tensor(Link::a2b2, M2_mat, 0.0);
            eng.cal_loop3(Pattern::a1b1_a2b2, out_mat);
            verify_matrix_against_global(out_mat, ref_glob, 6,
                std::string("Threshold=") + std::to_string(thr) + " " + spec.name);
        }
    }
}

// P1 #3 regression: GPU/CPU plan cache invalidation across empty->nonempty and nonempty->empty transitions.
void test_plan_cache_transitions(const Grid& grid, bool use_gpu) {
    MPI_Comm comm = grid.comm();
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    const Basis b{{0, 2}, {1, 3}};
    const std::array<Basis, 3> left{b, b, b};
    const std::array<Basis, 3> right{b, b, b};
    const std::map<int, std::array<double, 3>> pos{{0, {0.0, 0.0, 0.0}}, {1, {1.2, 0.0, 0.0}}};
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };
    const Cell period{1, 1, 1}, origin{0, 0, 0};

    const auto A_nat = build_native_3d<double>(b, b, b, {origin}, 3, rank);
    const auto B_nat = build_native_3d<double>(b, b, b, {origin}, 5, rank);
    const auto M11 = native_from_global_2d<double>(b, b, build_dense_global<double>(b, b, 11), origin, rank);
    const auto M22 = native_from_global_2d<double>(b, b, build_dense_global<double>(b, b, 13), origin, rank);
    const auto M12 = native_from_global_2d<double>(b, b, build_dense_global<double>(b, b, 17), origin, rank);
    const auto M21 = native_from_global_2d<double>(b, b, build_dense_global<double>(b, b, 19), origin, rank);
    const Native<double> empty_nat{};

    using Pattern = PeriodicLoop3<double>::Pattern;
    using Link = PeriodicLoop3<double>::Link;
    const std::vector<Pattern> pats{Pattern::a1b1_a2b2, Pattern::a1b2_a2b1};

    auto run_fresh = [&](const Native<double>& m21) {
        PeriodicLoop3<double> ref(left, right);
        if (use_gpu) ref.use_gpu(true);
        ref.set_parallel(comm, pos, lat, period);
        ref.set_A(A_nat, 0.0);
        ref.set_B(B_nat, 0.0);
        ref.set_tensor(Link::a1b1, M11, 0.0);
        ref.set_tensor(Link::a2b2, M22, 0.0);
        ref.set_tensor(Link::a1b2, M12, 0.0);
        ref.set_tensor(Link::a2b1, m21, 0.0);
        Native<double> out_nat;
        ref.cal_loop3(pats, out_nat);
        return gather_native_cell<double>(comm, b, b, out_nat, origin);
    };
    const auto ref_empty = run_fresh(empty_nat);
    const auto ref_full = run_fresh(M21);
    double delta = 0.0;
    for (std::size_t i = 0; i < ref_empty.size(); ++i)
        delta = std::max(delta, std::abs(ref_full[i] - ref_empty[i]));
    require(delta > 1e-3, "Plan transition test requires distinct empty vs full results");

    PeriodicLoop3<double> eng(left, right);
    if (use_gpu) eng.use_gpu(true);
    eng.set_parallel(comm, pos, lat, period);
    eng.set_A(A_nat, 0.0);
    eng.set_B(B_nat, 0.0);
    eng.set_tensor(Link::a1b1, M11, 0.0);
    eng.set_tensor(Link::a2b2, M22, 0.0);
    eng.set_tensor(Link::a1b2, M12, 0.0);
    eng.set_tensor(Link::a2b1, empty_nat, 0.0);

    const Axis ax = make_axis(b, Partition::AtomPair, 3);
    Matrix<double> out1(grid, Storage::Tiled, Partition::AtomPair, ax, ax);
    Matrix<double> out2(grid, Storage::Tiled, Partition::AtomPair, ax, ax);
    Matrix<double> out3(grid, Storage::Tiled, Partition::AtomPair, ax, ax);

    eng.cal_loop3(pats, out1);
    verify_matrix_against_global(out1, ref_empty, 5, "Plan cache initial empty");

    eng.set_tensor(Link::a2b1, M21, 0.0);
    eng.cal_loop3(pats, out2);
    verify_matrix_against_global(out2, ref_full, 5, "Plan cache empty->nonempty");

    eng.set_tensor(Link::a2b1, empty_nat, 0.0);
    eng.cal_loop3(pats, out3);
    verify_matrix_against_global(out3, ref_empty, 5, "Plan cache nonempty->empty");

    // Alias-transition regression: distinct A/B -> shared set_AB(C) -> distinct A/B
    // and distinct 2D links -> shared set_tensors -> distinct links with identical directories.
    {
        const auto C_nat = build_native_3d<double>(b, b, b, {origin}, 29, rank);
        auto run_alias_ref = [&](bool share_ab, bool share_2d) {
            PeriodicLoop3<double> ref(left, right);
            if (use_gpu) ref.use_gpu(true);
            ref.set_parallel(comm, pos, lat, period);
            if (share_ab) {
                ref.set_AB(C_nat, 0.0);
            } else {
                ref.set_A(A_nat, 0.0);
                ref.set_B(B_nat, 0.0);
            }
            if (share_2d) {
                ref.set_tensors({Link::a1b1, Link::a2b2}, M12, 0.0);
            } else {
                ref.set_tensor(Link::a1b1, M11, 0.0);
                ref.set_tensor(Link::a2b2, M22, 0.0);
            }
            return gather_native_cell<double>(comm, b, b, ref.cal_loop3(Pattern::a1b1_a2b2), origin);
        };
        const auto ref_sep_sep = run_alias_ref(false, false);
        const auto ref_shr_sep = run_alias_ref(true, false);
        const auto ref_shr_shr = run_alias_ref(true, true);

        PeriodicLoop3<double> alias_eng(left, right);
        if (use_gpu) alias_eng.use_gpu(true);
        alias_eng.set_parallel(comm, pos, lat, period);
        alias_eng.set_A(A_nat, 0.0);
        alias_eng.set_B(B_nat, 0.0);
        alias_eng.set_tensor(Link::a1b1, M11, 0.0);
        alias_eng.set_tensor(Link::a2b2, M22, 0.0);

        Matrix<double> aout(grid, Storage::Tiled, Partition::AtomPair, ax, ax);
        alias_eng.cal_loop3(Pattern::a1b1_a2b2, aout);
        verify_matrix_against_global(aout, ref_sep_sep, 5, "Plan alias initial separate A/B");

        alias_eng.set_AB(C_nat, 0.0);
        alias_eng.cal_loop3(Pattern::a1b1_a2b2, aout);
        verify_matrix_against_global(aout, ref_shr_sep, 5, "Plan alias separate->shared set_AB");

        alias_eng.set_tensors({Link::a1b1, Link::a2b2}, M12, 0.0);
        alias_eng.cal_loop3(Pattern::a1b1_a2b2, aout);
        verify_matrix_against_global(aout, ref_shr_shr, 5, "Plan alias separate->shared 2D links");

        alias_eng.set_A(A_nat, 0.0);
        alias_eng.set_B(B_nat, 0.0);
        alias_eng.set_tensor(Link::a1b1, M11, 0.0);
        alias_eng.set_tensor(Link::a2b2, M22, 0.0);
        alias_eng.cal_loop3(Pattern::a1b1_a2b2, aout);
        verify_matrix_against_global(aout, ref_sep_sep, 5, "Plan alias shared->separate");
    }
}

// P1 #4 & P1 #5 regression: missing A/B throws cleanly; set_tensors validates shared roles atomically.
void test_missing_inputs_and_shared_role_validation(const Grid& grid, bool use_gpu) {
    MPI_Comm comm = grid.comm();
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    const Basis b0{{0, 2}, {1, 2}};
    const Basis b1{{0, 3}, {1, 2}};
    const std::array<Basis, 3> left{b0, b1, b0};
    const std::array<Basis, 3> right{b0, b1, b0};
    const std::map<int, std::array<double, 3>> pos{{0, {0.0, 0.0, 0.0}}, {1, {1.2, 0.0, 0.0}}};
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };
    const Cell period{1, 1, 1}, origin{0, 0, 0};
    const auto A_nat = build_native_3d<double>(b0, b1, b0, {origin}, 3, rank);
    const auto B_nat = build_native_3d<double>(b0, b1, b0, {origin}, 5, rank);
    const auto M11 = native_from_global_2d<double>(b1, b1, build_dense_global<double>(b1, b1, 7), origin, rank);
    const auto M22 = native_from_global_2d<double>(b0, b0, build_dense_global<double>(b0, b0, 9), origin, rank);

    using Pattern = PeriodicLoop3<double>::Pattern;
    using Link = PeriodicLoop3<double>::Link;

    // Missing A
    {
        PeriodicLoop3<double> eng(left, right);
        if (use_gpu) eng.use_gpu(true);
        eng.set_parallel(comm, pos, lat, period);
        eng.set_B(B_nat, 0.0);
        eng.set_tensor(Link::a1b1, M11, 0.0);
        eng.set_tensor(Link::a2b2, M22, 0.0);
        bool threw = false;
        try {
            (void)eng.cal_loop3(Pattern::a1b1_a2b2);
        } catch (const std::logic_error&) {
            threw = true;
        }
        require(threw, "Missing A must throw std::logic_error collectively");
    }
    // Missing B
    {
        PeriodicLoop3<double> eng(left, right);
        if (use_gpu) eng.use_gpu(true);
        eng.set_parallel(comm, pos, lat, period);
        eng.set_A(A_nat, 0.0);
        eng.set_tensor(Link::a1b1, M11, 0.0);
        eng.set_tensor(Link::a2b2, M22, 0.0);
        bool threw = false;
        try {
            (void)eng.cal_loop3(Pattern::a1b1_a2b2);
        } catch (const std::logic_error&) {
            threw = true;
        }
        require(threw, "Missing B must throw std::logic_error collectively");
    }
    // Incompatible shared roles in set_tensors (Native & Matrix) must throw without mutating existing fields
    {
        PeriodicLoop3<double> eng(left, right);
        if (use_gpu) eng.use_gpu(true);
        eng.set_parallel(comm, pos, lat, period);
        eng.set_A(A_nat, 0.0);
        eng.set_B(B_nat, 0.0);
        eng.set_tensor(Link::a1b1, M11, 0.0);
        eng.set_tensor(Link::a2b2, M22, 0.0);

        bool threw_native = false;
        try {
            eng.set_tensors({Link::a1b1, Link::a2b2}, M11, 0.0);
        } catch (const std::invalid_argument&) {
            threw_native = true;
        }
        require(threw_native, "Incompatible Native set_tensors roles must throw std::invalid_argument");

        const Axis ax1 = make_axis(b1, Partition::AtomPair, 3);
        Matrix<double> mat1(grid, Storage::Tiled, Partition::AtomPair, ax1, ax1);
        fill_matrix_from_global(mat1, build_dense_global<double>(b1, b1, 7), 5);
        bool threw_mat = false;
        try {
            eng.set_tensors({Link::a1b1, Link::a2b2}, mat1, 0.0);
        } catch (const std::invalid_argument&) {
            threw_mat = true;
        }
        require(threw_mat, "Incompatible Matrix set_tensors roles must throw std::invalid_argument");

        // Verify previously set tensors were not mutated by failed set_tensors calls.
        const auto after = eng.cal_loop3(Pattern::a1b1_a2b2);
        require(!after.empty() || rank != 0, "Valid contraction must still succeed after failed set_tensors");
    }
}

struct HandleGuard {
    ddla::DdlaHandle_t handle = nullptr;
    ~HandleGuard() {
        if (handle) ddla::ddlaDestroy(handle);
    }
};

// P1-1 & P1-2 regression: host/device result residency consistency across PeriodicGW and PeriodicLoop3.
void test_device_only_sigma_and_loop3_consistency(const Grid& grid, bool use_gpu) {
    if (!use_gpu) return;
    MPI_Comm comm = grid.comm();
    int rank = 0, size = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    const int rows = (size % 2 == 0) ? 2 : 1;
    const int cols = size / rows;

    HandleGuard cpu_guard;
    ddla::DDLA_CHECK(ddla::ddlaInit(cpu_guard.handle, ddla::DdlaBackend::CPU));
    ddla::DDLA_CHECK(ddla::ddlaSet(cpu_guard.handle, comm, rows, cols));
    const Grid cpu_grid(cpu_guard.handle);

    const Basis ao{{0, 3}, {1, 2}};  // total 5
    const Basis aux{{0, 2}, {1, 3}}; // total 5
    const std::map<int, std::array<double, 3>> pos{{0, {0.0, 0.0, 0.0}}, {1, {1.2, 0.0, 0.0}}};
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };
    const Cell period{1, 1, 1}, origin{0, 0, 0};

    const auto C_nat = build_native_3d<double>(aux, ao, ao, {origin}, 11, rank);
    const auto W_nat = native_from_global_2d<double>(aux, aux, build_dense_global<double>(aux, aux, 23), origin, rank);
    const auto G_nat = native_from_global_2d<double>(ao, ao, build_dense_global<double>(ao, ao, 37), origin, rank);

    // P1-1: PeriodicGW::cal_Sigmas_device() -> export_Sigmas(cpu_mat) must throw until download_Sigmas().
    {
        PeriodicGW<double> gw(ao, aux);
        gw.use_gpu(true);
        gw.set_parallel(comm, pos, lat, period);
        gw.set_Cs(C_nat, 0.0);
        gw.set_Ws(W_nat, 0.0);
        gw.set_Gs(G_nat, 0.0);
        gw.cal_Sigmas_device();

        const Axis ao_ax = make_axis(ao, Partition::Fixed, 3);
        Matrix<double> cpu_s(cpu_grid, Storage::Dense, Partition::Fixed, ao_ax, ao_ax);
        const std::vector<double> sentinel(25, 9.25);
        fill_matrix_from_global(cpu_s, sentinel, 5);

        bool threw = false;
        try {
            gw.export_Sigmas(cpu_s, origin);
        } catch (const std::logic_error&) {
            threw = true;
        }
        require(threw, "PeriodicGW::export_Sigmas(cpu_mat) must throw after cal_Sigmas_device() without download");
        verify_matrix_against_global(cpu_s, sentinel, 5, "PeriodicGW device-only export sentinel preserved");

        gw.download_Sigmas();
        const auto sigma_ref = gather_native_cell<double>(comm, ao, ao, gw.Sigmas, origin);
        gw.export_Sigmas(cpu_s, origin);
        verify_matrix_against_global(cpu_s, sigma_ref, 5, "PeriodicGW export_Sigmas(cpu_mat) after download");
    }

    // P1-2: PeriodicLoop3 device result invalidation on fac_add != 1.0 or accumulation, restored by replace/device.
    {
        using Pattern = PeriodicLoop3<double>::Pattern;
        using Link = PeriodicLoop3<double>::Link;
        const std::array<Basis, 3> dims{aux, ao, ao};
        PeriodicLoop3<double> eng(dims, dims);
        eng.use_gpu(true);
        eng.set_parallel(comm, pos, lat, period);
        eng.set_AB(C_nat, 0.0);
        eng.set_tensor(Link::a0b0, W_nat, 0.0);
        eng.set_tensor(Link::a2b2, G_nat, 0.0);

        const Axis ao_ax = make_axis(ao, Partition::AtomPair, 3);
        Matrix<double> gpu_out(grid, Storage::Tiled, Partition::AtomPair, ao_ax, ao_ax);
        Matrix<double> cpu_out(cpu_grid, Storage::Tiled, Partition::AtomPair, ao_ax, ao_ax);

        eng.cal_loop3_device(Pattern::a0b0_a2b2);
        const auto dev_dl = eng.download_result();
        const auto ref_glob = gather_native_cell<double>(comm, ao, ao, dev_dl, origin);
        std::size_t visited = 0;
        eng.for_each_device_result([&](int, int, Cell, const RI::Shape_Vector&, const double*) { ++visited; });
        int total_visited = 0, local_visited = int(visited);
        MPI_Allreduce(&local_visited, &total_visited, 1, MPI_INT, MPI_SUM, comm);
        require(total_visited > 0, "for_each_device_result must visit blocks after cal_loop3_device");
        eng.export_result(gpu_out, origin);
        verify_matrix_against_global(gpu_out, ref_glob, 5, "Loop3 device export after cal_loop3_device");

        auto require_device_invalid = [&](const std::string& ctx) {
            bool dl_threw = false, fe_threw = false, ex_threw = false;
            try { (void)eng.download_result(); } catch (const std::logic_error&) { dl_threw = true; }
            try {
                eng.for_each_device_result([](int, int, Cell, const RI::Shape_Vector&, const double*) {});
            } catch (const std::logic_error&) { fe_threw = true; }
            try { eng.export_result(gpu_out, origin); } catch (const std::logic_error&) { ex_threw = true; }
            require(dl_threw && fe_threw && ex_threw, ctx + ": stale device result must be rejected");
        };

        // fac_add != 1.0 must invalidate device result.
        Native<double> host_res;
        eng.cal_loop3({Pattern::a0b0_a2b2}, host_res, 2.0);
        std::vector<double> ref_2x(ref_glob.size());
        for (std::size_t i = 0; i < ref_glob.size(); ++i) ref_2x[i] = 2.0 * ref_glob[i];
        eng.export_result(host_res, cpu_out, origin);
        verify_matrix_against_global(cpu_out, ref_2x, 5, "Loop3 host_res with fac_add=2.0");
        require_device_invalid("fac_add=2.0");

        // Accumulating into non-empty host_res with fac_add == 1.0 must also invalidate device result.
        eng.cal_loop3({Pattern::a0b0_a2b2}, host_res, 1.0);
        std::vector<double> ref_3x(ref_glob.size());
        for (std::size_t i = 0; i < ref_glob.size(); ++i) ref_3x[i] = 3.0 * ref_glob[i];
        eng.export_result(host_res, cpu_out, origin);
        verify_matrix_against_global(cpu_out, ref_3x, 5, "Loop3 accumulated host_res=3x");
        require_device_invalid("accumulate fac_add=1.0");

        // cal_loop3_replace restores device_result_valid_ = true.
        const Pattern pat = Pattern::a0b0_a2b2;
        eng.cal_loop3_replace(&pat, 1, host_res);
        const auto restored = gather_native_cell<double>(comm, ao, ao, eng.download_result(), origin);
        eng.export_result(gpu_out, origin);
        verify_matrix_against_global(gpu_out, ref_glob, 5, "Loop3 device export restored by cal_loop3_replace");
        for (std::size_t i = 0; i < ref_glob.size(); ++i)
            require(std::abs(restored[i] - ref_glob[i]) <= 1e-11 * (1.0 + std::abs(ref_glob[i])),
                    "Restored download_result mismatch");

        // Empty-pattern call with fac_add != 1.0 invalidates device result; empty cal_loop3_device keeps empty valid.
        eng.set_tensor(Link::a2b2, Native<double>{}, 0.0);
        eng.cal_loop3({Pattern::a0b0_a2b2}, host_res, 2.0);
        require_device_invalid("empty pattern fac_add=2.0");
        eng.cal_loop3_device(Pattern::a0b0_a2b2);
        require(eng.download_result().empty(), "Empty cal_loop3_device download_result must be empty");
    }
}

// P1-3, P1-4, P1-5 regression: collective accumulation agreement, single-owner preservation,
// shape validation (including same element count 2x6 vs 3x4), last_out basis preservation,
// and export_matrix_cpu validation.
void test_distributed_accumulation_and_validation(const Grid& grid, bool use_gpu) {
    MPI_Comm comm = grid.comm();
    int rank = 0, size = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    const int rows = (size % 2 == 0) ? 2 : 1;
    const int cols = size / rows;

    HandleGuard cpu_guard;
    const Grid* cpu_grid_ptr = &grid;
    if (use_gpu) {
        ddla::DDLA_CHECK(ddla::ddlaInit(cpu_guard.handle, ddla::DdlaBackend::CPU));
        ddla::DDLA_CHECK(ddla::ddlaSet(cpu_guard.handle, comm, rows, cols));
        cpu_grid_ptr = nullptr;
    }
    const Grid cpu_grid_owned = use_gpu ? Grid(cpu_guard.handle) : grid;
    const Grid& cpu_grid = use_gpu ? cpu_grid_owned : *cpu_grid_ptr;

    const std::map<int, std::array<double, 3>> pos{
        {0, {0.0, 0.0, 0.0}}, {1, {1.2, 0.0, 0.0}}, {2, {0.0, 1.3, 0.0}},
    };
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };
    const Cell period{1, 1, 1}, origin{0, 0, 0};

    using Pattern = PeriodicLoop3<double>::Pattern;
    using Link = PeriodicLoop3<double>::Link;

    // 1. P1-3: Partial-rank existing Native + cached GPU plan with conflicting owner -> pinned single-owner sum.
    {
        const Basis b{{0, 2}, {1, 3}, {2, 2}}; // total 7
        const std::array<Basis, 3> dims{b, b, b};
        const auto A_full = build_native_3d<double>(b, b, b, {origin}, 5, rank);
        const auto B_full = build_native_3d<double>(b, b, b, {origin}, 11, rank);
        const auto M11 = native_from_global_2d<double>(b, b, build_dense_global<double>(b, b, 17), origin, rank);
        const auto M22 = native_from_global_2d<double>(b, b, build_dense_global<double>(b, b, 23), origin, rank);

        PeriodicLoop3<double> eng(dims, dims);
        if (use_gpu) eng.use_gpu(true);
        eng.set_parallel(comm, pos, lat, period);
        eng.set_A(A_full, 0.0);
        eng.set_B(B_full, 0.0);
        eng.set_tensor(Link::a1b1, M11, 0.0);
        eng.set_tensor(Link::a2b2, M22, 0.0);

        // Warm up cached GPU plan with full support and inspect default owner of (0,0).
        const auto full_once = eng.cal_loop3(Pattern::a1b1_a2b2);
        const auto ref2 = gather_native_cell<double>(comm, b, b, full_once, origin);
        int local_owner00 = (full_once.count(0) && full_once.at(0).count({0, origin}) &&
                             !full_once.at(0).at({0, origin}).empty()) ? rank : -1;
        int default_owner00 = -1;
        MPI_Allreduce(&local_owner00, &default_owner00, 1, MPI_INT, MPI_MAX, comm);
        require(default_owner00 >= 0, "Expected (0,0) block in full_once");

        // Build acc with ONLY block (0,0) on a single rank that differs from default_owner00 (when size > 1),
        // guaranteeing both partial-rank accumulation and GPU plan out_owner conflict.
        const int pinned_owner = (size > 1) ? (default_owner00 + 1) % size : 0;
        Native<double> acc;
        if (rank == pinned_owner) {
            RI::Tensor<double> seed({2, 2});
            seed(0, 0) = 1.5; seed(0, 1) = -0.75; seed(1, 0) = 0.25; seed(1, 1) = 2.0;
            acc[0].emplace(std::make_pair(0, origin), std::move(seed));
        }
        const auto ref1 = gather_native_cell<double>(comm, b, b, acc, origin);

        eng.cal_loop3({Pattern::a1b1_a2b2}, acc, 0.5);

        // Verify global single-owner invariant and exact pinning of (0,0) to pinned_owner.
        for (int a = 0; a < 3; ++a) {
            for (int c = 0; c < 3; ++c) {
                const int has = (acc.count(a) && acc.at(a).count({c, origin}) &&
                                 !acc.at(a).at({c, origin}).empty()) ? 1 : 0;
                int owners = 0;
                MPI_Allreduce(&has, &owners, 1, MPI_INT, MPI_SUM, comm);
                require(owners == 1, "Accumulated Native must preserve global single-owner per block");
                if (a == 0 && c == 0) {
                    require(has == (rank == pinned_owner ? 1 : 0),
                            "Existing block owner must remain pinned during accumulation");
                }
            }
        }
        std::vector<double> expected(ref1.size());
        for (std::size_t i = 0; i < ref1.size(); ++i) expected[i] = ref1[i] + 0.5 * ref2[i];
        const auto got = gather_native_cell<double>(comm, b, b, acc, origin);
        for (std::size_t i = 0; i < expected.size(); ++i)
            require(std::abs(got[i] - expected[i]) <= 1e-11 * (1.0 + std::abs(expected[i])),
                    "Distributed accumulation sum mismatch");

        const Axis ax = make_axis(b, Partition::Fixed, 3);
        Matrix<double> cpu_out(cpu_grid, Storage::Dense, Partition::Fixed, ax, ax);
        eng.export_result(acc, cpu_out, origin);
        verify_matrix_against_global(cpu_out, expected, 7, "Distributed accumulation export_result");
    }

    // 2. P1-4 & P1-5: Same-element-count wrong-shape (2x6 vs 3x4) rejection, last_out preservation,
    // duplicate-owner rejection, and export_matrix_cpu validation.
    {
        const Basis l0{{0, 2}, {1, 2}}; // total 4
        const Basis l1{{0, 3}, {1, 2}}; // total 5
        const Basis l2{{0, 2}, {1, 3}}; // total 5
        const Basis r0{{0, 6}, {1, 2}}; // total 8
        const Basis r1{{0, 4}, {1, 2}}; // total 6
        const Basis r2{{0, 3}, {1, 2}}; // total 5
        const std::array<Basis, 3> left{l0, l1, l2};
        const std::array<Basis, 3> right{r0, r1, r2};
        const std::map<int, std::array<double, 3>> pos2{{0, {0.0, 0.0, 0.0}}, {1, {1.2, 0.0, 0.0}}};

        const auto A_nat = build_native_3d<double>(l0, l1, l2, {origin}, 3, rank);
        const auto B_nat = build_native_3d<double>(r0, r1, r2, {origin}, 7, rank);
        const auto M00 = native_from_global_2d<double>(l0, r0, build_dense_global<double>(l0, r0, 11), origin, rank);
        const auto M11 = native_from_global_2d<double>(l1, r1, build_dense_global<double>(l1, r1, 13), origin, rank);
        const auto M22 = native_from_global_2d<double>(l2, r2, build_dense_global<double>(l2, r2, 19), origin, rank);

        PeriodicLoop3<double> eng(left, right);
        if (use_gpu) eng.use_gpu(true);
        eng.set_parallel(comm, pos2, lat, period);
        eng.set_A(A_nat, 0.0);
        eng.set_B(B_nat, 0.0);
        eng.set_tensor(Link::a0b0, M00, 0.0);
        eng.set_tensor(Link::a1b1, M11, 0.0);
        eng.set_tensor(Link::a2b2, M22, 0.0);

        // Step 1: a1b1_a2b2 -> output basis (l0, r0), block (0,0) has shape {2, 6} (12 elements).
        Native<double> acc;
        eng.cal_loop3({Pattern::a1b1_a2b2}, acc, 1.0);
        const auto ref_00 = gather_native_cell<double>(comm, l0, r0, acc, origin);

        const Axis ax_l0 = make_axis(l0, Partition::Fixed, 2);
        const Axis ax_r0 = make_axis(r0, Partition::Fixed, 3);
        Matrix<double> cpu_mat(cpu_grid, Storage::Dense, Partition::Fixed, ax_l0, ax_r0);
        eng.export_result(acc, cpu_mat, origin);
        verify_matrix_against_global(cpu_mat, ref_00, 8, "Asymmetric initial export_result");

        // Step 2: Attempt accumulating a0b0_a2b2 (wants (l1, r1) with block (0,0) shape {3, 4} == 12 elements).
        bool threw_shape = false;
        try {
            eng.cal_loop3({Pattern::a0b0_a2b2}, acc, 1.0);
        } catch (const std::invalid_argument&) {
            threw_shape = true;
        }
        require(threw_shape, "Accumulating same-count wrong-shape (2x6 vs 3x4) must throw std::invalid_argument");
        const auto after_shape = gather_native_cell<double>(comm, l0, r0, acc, origin);
        for (std::size_t i = 0; i < ref_00.size(); ++i)
            require(after_shape[i] == ref_00[i], "Failed shape validation must not mutate acc");

        // P1-5: last_out_row_/last_out_col_ must still be (l0, r0), so export_result(acc, cpu_mat) still succeeds.
        eng.export_result(acc, cpu_mat, origin);
        verify_matrix_against_global(cpu_mat, ref_00, 8, "Post-failed-shape export_result preserves last_out bases");

        // P1-5: Failed missing-input contraction with different free-index bases preserves last_out bases.
        eng.free_tensor(Link::a0b0);
        bool threw_missing = false;
        try {
            (void)eng.cal_loop3(Pattern::a0b0_a2b2);
        } catch (const std::logic_error&) {
            threw_missing = true;
        }
        require(threw_missing, "Missing input after free_tensor must throw std::logic_error");
        eng.export_result(acc, cpu_mat, origin);
        verify_matrix_against_global(cpu_mat, ref_00, 8, "Post-missing-input export_result preserves last_out bases");

        // P1-3: Duplicate owner in acc must be rejected collectively.
        if (size > 1) {
            Native<double> dup_acc;
            if (rank == 0 || rank == 1) {
                RI::Tensor<double> t({2, 6});
                std::fill_n(t.ptr(), 12, 1.0);
                dup_acc[0].emplace(std::make_pair(0, origin), std::move(t));
            }
            bool threw_dup = false;
            try {
                eng.cal_loop3({Pattern::a1b1_a2b2}, dup_acc, 1.0);
            } catch (const std::invalid_argument&) {
                threw_dup = true;
            }
            require(threw_dup, "Duplicate owner in accumulating Native must throw std::invalid_argument");
        }

        // P1-5: export_matrix_cpu rejects wrong tile shape, unknown atom, and duplicate owners
        // while preserving destination Matrix sentinel.
        const std::vector<double> sentinel(4 * 8, 7.5);
        fill_matrix_from_global(cpu_mat, sentinel, 8);
        {
            Native<double> bad_shape;
            if (rank == 0) {
                RI::Tensor<double> t({3, 4}); // 12 elements, wrong 2D shape for (l0[0]=2, r0[0]=6)
                std::fill_n(t.ptr(), 12, 2.0);
                bad_shape[0].emplace(std::make_pair(0, origin), std::move(t));
            }
            bool threw = false;
            try { eng.export_result(bad_shape, cpu_mat, origin); }
            catch (const std::invalid_argument&) { threw = true; }
            require(threw, "export_result must reject wrong tile shape");
            verify_matrix_against_global(cpu_mat, sentinel, 8, "export_result wrong-shape preserves sentinel");
        }
        {
            Native<double> bad_atom;
            if (rank == 0) {
                RI::Tensor<double> t({2, 6});
                std::fill_n(t.ptr(), 12, 2.0);
                bad_atom[99].emplace(std::make_pair(0, origin), std::move(t));
            }
            bool threw = false;
            try { eng.export_result(bad_atom, cpu_mat, origin); }
            catch (const std::invalid_argument&) { threw = true; }
            require(threw, "export_result must reject unknown atom");
            verify_matrix_against_global(cpu_mat, sentinel, 8, "export_result unknown-atom preserves sentinel");
        }
        if (size > 1) {
            Native<double> dup_out;
            if (rank == 0 || rank == 1) {
                RI::Tensor<double> t({2, 6});
                std::fill_n(t.ptr(), 12, 2.0);
                dup_out[0].emplace(std::make_pair(0, origin), std::move(t));
            }
            bool threw = false;
            try { eng.export_result(dup_out, cpu_mat, origin); }
            catch (const std::invalid_argument&) { threw = true; }
            require(threw, "export_result must reject duplicate block owners");
            verify_matrix_against_global(cpu_mat, sentinel, 8, "export_result duplicate-owner preserves sentinel");
        }
    }
}

template<class T>
void test_backing_storage_validation(const Grid& grid, bool use_gpu) {
    MPI_Comm comm = grid.comm();
    int rank = 0, size = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    const int rows = (size % 2 == 0) ? 2 : 1;
    const int cols = size / rows;
    const int victim = (size > 1) ? (size - 1) : 0;

    HandleGuard cpu_guard;
    if (use_gpu) {
        ddla::DDLA_CHECK(ddla::ddlaInit(cpu_guard.handle, ddla::DdlaBackend::CPU));
        ddla::DDLA_CHECK(ddla::ddlaSet(cpu_guard.handle, comm, rows, cols));
    }
    const Grid cpu_grid_owned = use_gpu ? Grid(cpu_guard.handle) : grid;
    const Grid& cpu_grid = use_gpu ? cpu_grid_owned : grid;

    const Basis b{{0, 2}, {1, 3}}; // total 5
    const std::array<Basis, 3> dims{b, b, b};
    const std::map<int, std::array<double, 3>> pos{{0, {0.0, 0.0, 0.0}}, {1, {1.2, 0.0, 0.0}}};
    const std::array<std::array<double, 3>, 3> lat{
        std::array<double, 3>{4.0, 0.0, 0.0},
        std::array<double, 3>{0.0, 4.0, 0.0},
        std::array<double, 3>{0.0, 0.0, 4.0},
    };
    const Cell period{1, 1, 1}, origin{0, 0, 0};

    const auto A_nat = build_native_3d<T>(b, b, b, {origin}, 3, rank);
    const auto B_nat = build_native_3d<T>(b, b, b, {origin}, 7, rank);
    const auto M11 = native_from_global_2d<T>(b, b, build_dense_global<T>(b, b, 11), origin, rank);
    const auto M22 = native_from_global_2d<T>(b, b, build_dense_global<T>(b, b, 17), origin, rank);

    using Pattern = typename PeriodicLoop3<T>::Pattern;
    using Link = typename PeriodicLoop3<T>::Link;

    PeriodicLoop3<T> eng(dims, dims);
    if (use_gpu) eng.use_gpu(true);
    eng.set_parallel(comm, pos, lat, period);
    eng.set_A(A_nat, 0.0);
    eng.set_B(B_nat, 0.0);
    eng.set_tensor(Link::a1b1, M11, 0.0);
    eng.set_tensor(Link::a2b2, M22, 0.0);
    const auto base = eng.cal_loop3(Pattern::a1b1_a2b2);
    const auto ref_base = gather_native_cell<T>(comm, b, b, base, origin);

    auto make_bad_tiles = [](const RI::Shape_Vector& expected) {
        std::vector<RI::Tensor<T>> bad;
        // 1. Undersized backing storage (1 element < count(expected))
        {
            RI::Tensor<T> t(RI::Shape_Vector(std::vector<std::size_t>(expected.size(), 1)));
            t.shape = expected;
            bad.push_back(std::move(t));
        }
        // 2. Null backing storage with non-empty expected shape
        {
            RI::Tensor<T> t;
            t.shape = expected;
            bad.push_back(std::move(t));
        }
        // 3. Oversized backing storage (data->size() > count(expected))
        {
            RI::Tensor<T> t(RI::Shape_Vector{expected.get_shape_all() + 3});
            t.shape = expected;
            bad.push_back(std::move(t));
        }
        // 4. Empty shape with non-empty backing storage
        {
            RI::Tensor<T> t({2, 2});
            t.shape = RI::Shape_Vector{};
            bad.push_back(std::move(t));
        }
        return bad;
    };

    auto verify_vec_equal = [](const std::vector<T>& got, const std::vector<T>& exp, const std::string& label) {
        require(got.size() == exp.size(), label + " size mismatch");
        double max_err = 0.0, max_ref = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            max_err = std::max(max_err, std::abs(got[i] - exp[i]));
            max_ref = std::max(max_ref, std::abs(exp[i]));
        }
        require(max_err <= 1e-11 * (1.0 + max_ref), label + " mismatch");
    };

    // 1. Native setters (set_A 3D and set_tensor 2D) reject malformed backing storage on a single non-root rank.
    for (const auto& bad : make_bad_tiles(RI::Shape_Vector{2, 2, 2})) {
        Native<T> bad_A;
        if (rank == victim) bad_A[0].emplace(std::make_pair(0, origin), bad);
        bool threw = false;
        try { eng.set_A(bad_A, 0.0); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "set_A must collectively reject malformed RI::Tensor backing storage");
        const auto after = gather_native_cell<T>(comm, b, b, eng.cal_loop3(Pattern::a1b1_a2b2), origin);
        verify_vec_equal(after, ref_base, "Failed set_A preserved previous A");
    }
    for (const auto& bad : make_bad_tiles(RI::Shape_Vector{2, 2})) {
        Native<T> bad_M;
        if (rank == victim) bad_M[0].emplace(std::make_pair(0, origin), bad);
        bool threw = false;
        try { eng.set_tensor(Link::a1b1, bad_M, 0.0); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "set_tensor must collectively reject malformed RI::Tensor backing storage");
        const auto after = gather_native_cell<T>(comm, b, b, eng.cal_loop3(Pattern::a1b1_a2b2), origin);
        verify_vec_equal(after, ref_base, "Failed set_tensor preserved previous tensor");
    }

    // Deliberately absent RI::Tensor<T>{} tiles in Native setters must still succeed.
    {
        auto A_with_absent = A_nat;
        auto M11_with_absent = M11;
        if (rank == victim) {
            A_with_absent[0][{1, origin}] = RI::Tensor<T>{};
            M11_with_absent[0][{1, origin}] = RI::Tensor<T>{};
        }
        PeriodicLoop3<T> absent_eng(dims, dims);
        if (use_gpu) absent_eng.use_gpu(true);
        absent_eng.set_parallel(comm, pos, lat, period);
        absent_eng.set_A(A_with_absent, 0.0);
        absent_eng.set_B(B_nat, 0.0);
        absent_eng.set_tensor(Link::a1b1, M11_with_absent, 0.0);
        absent_eng.set_tensor(Link::a2b2, M22, 0.0);
        const auto out = absent_eng.cal_loop3(Pattern::a1b1_a2b2);
        // When size == 1, overwriting (0,1) on rank 0 removes that block; only compare full ref when size > 1.
        if (size > 1) {
            verify_vec_equal(gather_native_cell<T>(comm, b, b, out, origin), ref_base,
                             "Absent tile on non-root rank in Native setters");
        }
    }

    // 2. Accumulation (cal_loop3) rejects malformed backing storage on a single non-root rank
    // without mutating existing tiles or shared aliases, while accepting absent tiles.
    {
        auto make_seed_acc = [&]() {
            Native<T> acc;
            if (rank == 0) {
                RI::Tensor<T> seed({3, 3});
                for (std::size_t i = 0; i < 9; ++i) seed.ptr()[i] = val<T>(91, int(i), 1);
                acc[1].emplace(std::make_pair(1, origin), std::move(seed));
            }
            return acc;
        };
        Native<T> ref_acc = make_seed_acc();
        const auto seed_flat = gather_native_cell<T>(comm, b, b, ref_acc, origin);
        eng.cal_loop3({Pattern::a1b1_a2b2}, ref_acc, 0.5);
        const auto expected_acc = gather_native_cell<T>(comm, b, b, ref_acc, origin);

        for (const auto& bad : make_bad_tiles(RI::Shape_Vector{2, 2})) {
            Native<T> bad_acc = make_seed_acc();
            Native<T> bad_alias = bad_acc;
            if (rank == victim) bad_acc[0].emplace(std::make_pair(0, origin), bad);
            bool threw = false;
            try { eng.cal_loop3({Pattern::a1b1_a2b2}, bad_acc, 0.5); }
            catch (const std::invalid_argument&) { threw = true; }
            require(threw, "Accumulating cal_loop3 must collectively reject malformed RI::Tensor backing storage");
            if (rank == victim) bad_acc[0].erase({0, origin});
            verify_vec_equal(gather_native_cell<T>(comm, b, b, bad_acc, origin), seed_flat,
                             "Failed accumulation preserved existing acc");
            verify_vec_equal(gather_native_cell<T>(comm, b, b, bad_alias, origin), seed_flat,
                             "Failed accumulation preserved shared alias");
        }

        Native<T> absent_acc = make_seed_acc();
        if (rank == victim) absent_acc[0].emplace(std::make_pair(0, origin), RI::Tensor<T>{});
        eng.cal_loop3({Pattern::a1b1_a2b2}, absent_acc, 0.5);
        verify_vec_equal(gather_native_cell<T>(comm, b, b, absent_acc, origin), expected_acc,
                         "Accumulating cal_loop3 with absent tile");
    }

    // 3. Export (export_result) rejects malformed backing storage on a single non-root rank
    // while preserving Matrix sentinel, and accepts deliberately absent tiles.
    {
        const Axis ax = make_axis(b, Partition::Fixed, 3);
        Matrix<T> cpu_mat(cpu_grid, Storage::Dense, Partition::Fixed, ax, ax);
        T sentinel_val{};
        if constexpr (std::is_same_v<T, double>) sentinel_val = 7.25;
        else sentinel_val = T(7.25, -1.5);
        const std::vector<T> sentinel(25, sentinel_val);
        fill_matrix_from_global(cpu_mat, sentinel, 5);

        for (const auto& bad : make_bad_tiles(RI::Shape_Vector{2, 2})) {
            Native<T> bad_out;
            if (rank == victim) bad_out[0].emplace(std::make_pair(0, origin), bad);
            bool threw = false;
            try { eng.export_result(bad_out, cpu_mat, origin); }
            catch (const std::invalid_argument&) { threw = true; }
            require(threw, "export_result must collectively reject malformed RI::Tensor backing storage");
            verify_matrix_against_global(cpu_mat, sentinel, 5, "export_result malformed storage preserved sentinel");
        }

        Native<T> valid_with_absent;
        if (rank == 0) {
            RI::Tensor<T> t({2, 2});
            for (std::size_t i = 0; i < 4; ++i) t.ptr()[i] = val<T>(103, int(i), 2);
            valid_with_absent[0].emplace(std::make_pair(0, origin), std::move(t));
        }
        if (rank == victim) valid_with_absent[1].emplace(std::make_pair(1, origin), RI::Tensor<T>{});
        const auto absent_ref = gather_native_cell<T>(comm, b, b, valid_with_absent, origin);
        eng.export_result(valid_with_absent, cpu_mat, origin);
        verify_matrix_against_global(cpu_mat, absent_ref, 5, "export_result with absent tile");
    }
}

} // namespace

int main(int argc, char** argv) {
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    try {
        require(provided >= MPI_THREAD_FUNNELED, "MPI_THREAD_FUNNELED required");
        gdla::Options cli_opts;
        std::vector<char*> filtered{argv[0]};
        for (int arg = 1; arg < argc; ++arg) {
            if (std::string_view(argv[arg]) == "--compact") cli_opts.periodic_gw.compact_gpu = true;
            else filtered.push_back(argv[arg]);
        }
        gdla::ScopedDefaultOptions cli_guard(cli_opts);
        const auto config = gdla::test::backend_args(static_cast<int>(filtered.size()), filtered.data());
        const bool use_gpu = config.on_device();
        const int rows = (size % 2 == 0) ? 2 : 1;
        const int cols = size / rows;
        ddla::DdlaHandle_t handle = nullptr;
        ddla::DDLA_CHECK(ddla::ddlaInit(handle, config.backend));
        if (config.communication)
            ddla::DDLA_CHECK(ddla::ddlaSetCommunication(handle, *config.communication));
        ddla::DDLA_CHECK(ddla::ddlaSet(handle, MPI_COMM_WORLD, rows, cols));
        {
            const Grid grid(handle);
            test_periodic_gw_all_formats<double>(grid, use_gpu);
            test_periodic_gw_all_formats<std::complex<double>>(grid, use_gpu);
            test_periodic_loop3_topologies<double>(grid, use_gpu);
            test_periodic_loop3_topologies<std::complex<double>>(grid, use_gpu);
            test_hermitian_and_multicell(grid, use_gpu);
            test_sparse_idle_ranks(grid, use_gpu);
            test_threshold_screening<double>(grid, use_gpu);
            test_threshold_screening<std::complex<double>>(grid, use_gpu);
            test_plan_cache_transitions(grid, use_gpu);
            test_missing_inputs_and_shared_role_validation(grid, use_gpu);
            test_device_only_sigma_and_loop3_consistency(grid, use_gpu);
            test_distributed_accumulation_and_validation(grid, use_gpu);
            test_backing_storage_validation<double>(grid, use_gpu);
            test_backing_storage_validation<std::complex<double>>(grid, use_gpu);
        }
        ddla::DDLA_CHECK(ddla::ddlaDestroy(handle));
        if (rank == 0) {
            std::cout << "PASS periodic_matrix_bridge (" << (use_gpu ? "GPU D2D" : "CPU")
                      << ", " << size << " ranks, all 4 Matrix formats, real+complex, 5 topologies)\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << "Rank " << rank << ": " << ex.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}

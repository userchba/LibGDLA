#include <RI/global/Tensor.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <gdla/contractions/detail/AtomPair_Device.h>
#include <mpi.h>
#include <vector>
using namespace gdla::contractions::detail::Pair2D;
int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    for (int n : {1, 5}) {
        Atoms atoms;
        Sizes ao, aux;
        for (int i = 0; i < n; ++i) {
            atoms.push_back(i);
            ao[i] = i % 2 + 1;
            aux[i] = i % 3 + 1;
        }
        Grid grid(MPI_COMM_WORLD, atoms);
        Map c, w, g, dc, dw, e;
        auto make = [](int id, int a, int b, int k) {
            if ((id + 2 * a + b) % 7 == 6) return 0.;
            return std::sin(id * .812341 + a * 5.113 + 1.7 * b + .251 * k);
        };
        for (int id = 0; id < 6; ++id)
            for (int a : atoms)
                for (int b : atoms) {
                    if ((id + 2 * a + b) % 7 == 6) continue;
                    Tile t = id % 3 == 0   ? Tile({aux.at(a), ao.at(a), ao.at(b)})
                             : id % 3 == 1 ? Tile({aux.at(a), aux.at(b)})
                                           : Tile({ao.at(a), ao.at(b)});
                    for (size_t k = 0; k < t.shape.get_shape_all(); ++k)
                        t.ptr()[k] = make(id, a, b, k);
                    if ((a * n + b + id) % grid.size() == grid.rank())
                        std::array<Map *, 6>{&c, &w, &g, &dc, &dw, &e}[id]->emplace(std::make_pair(a, b), t);
                }
        for (Map *m : {&c, &w, &g, &dc, &dw, &e})
            *m = grid.to_owners(*m);
        GammaCache cache;
        for (const Map *density : {&g, &e, &g}) {
            Map fresh, reused;
            contract_device(grid, ao, aux, c, w, *density, fresh);
            contract_cached_device(grid, ao, aux, c, w, *density, reused, cache);
            if (fresh.size() != reused.size()) MPI_Abort(MPI_COMM_WORLD, 10);
            for (const auto &[key, tile] : fresh)
                for (size_t j = 0; j < tile.shape.get_shape_all(); ++j)
                    if (!(std::abs(tile.ptr()[j] - reused.at(key).ptr()[j]) < 1e-11))
                        MPI_Abort(MPI_COMM_WORLD, 11);
        }
        Map empty;
        std::array<std::map<int, double>, 3> gradient;
        exchange_gradient_device(grid, ao, aux, c, w, {&dc, &empty, &dc}, {&empty, &dw, &dw}, g, e, gradient);
        for (int mode = 0; mode < 3; ++mode) {
            std::map<int, double> partial;
            exchange_derivative_device(grid, ao, aux, c, w, mode == 1 ? empty : dc, mode == 0 ? empty : dw, g, e,
                                       partial);
            std::vector<double> result(n), ref(n), grouped(n);
            for (int i : atoms) grouped[i] = gradient[mode][i];
            MPI_Allreduce(MPI_IN_PLACE, grouped.data(), n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            for (int i : atoms)
                result[i] = partial[i];
            MPI_Allreduce(MPI_IN_PLACE, result.data(), n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            // Direct reference for each of the four orientation pairs.
            for (int i : atoms)
                for (int j : atoms)
                    for (int k : atoms)
                        for (int l : atoms)
                            for (int p = 0; p < ao[i]; ++p)
                                for (int q = 0; q < ao[j]; ++q)
                                    for (int r = 0; r < ao[k]; ++r)
                                        for (int s = 0; s < ao[l]; ++s)
                                            for (int x = 0; x < 2; ++x)
                                                for (int y = 0; y < 2; ++y) {
                                                    const int a = x ? i : k, h = x ? k : i, b = y ? j : l,
                                                              u = y ? l : j;
                                                    const double wt = make(2, k, l, r * ao[l] + s) *
                                                                      make(5, i, j, p * ao[j] + q);
                                                    for (int t = 0; t < aux[a]; ++t)
                                                        for (int z = 0; z < aux[b]; ++z) {
                                                            int ac =
                                                                (t * ao[a] + (x ? p : r)) * ao[h] + (x ? r : p);
                                                            int bc =
                                                                (z * ao[b] + (y ? q : s)) * ao[u] + (y ? s : q);
                                                            int ab = t * aux[b] + z;
                                                            double ca = make(0, a, h, ac), cb = make(0, b, u, bc),
                                                                   v = make(1, a, b, ab);
                                                            if (mode != 1) {
                                                                ref[i] +=
                                                                    wt * (x ? 1 : -1) * make(3, a, h, ac) * v * cb;
                                                                ref[j] +=
                                                                    wt * (y ? 1 : -1) * ca * v * make(3, b, u, bc);
                                                            }
                                                            if (mode != 0) {
                                                                const double term =
                                                                    wt * ca * make(4, a, b, ab) * cb;
                                                                if (x) ref[i] += term;
                                                                if (y) ref[j] -= term;
                                                            }
                                                        }
                                                }
            double err = 0.;
            for (int i : atoms) {
                if (!std::isfinite(result[i]) || !std::isfinite(grouped[i])) MPI_Abort(MPI_COMM_WORLD, 8);
                err = std::max({err, std::abs(ref[i] - result[i]), std::abs(ref[i] - grouped[i])});
            }
            if (!grid.rank()) printf("n=%d mode=%d max_error=%.5e\n", n, mode, err);
            if (err > 1e-10) MPI_Abort(MPI_COMM_WORLD, 9);
        }
        if (!grid.rank() && n == 5) puts("CHECK PASS");
    }
    MPI_Finalize();
}

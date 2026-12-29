#pragma once
#include "detail/periodic_fourier.hpp"
#include <algorithm>
#include <map>
#include <vector>

namespace gdla::contractions {

// C is uniquely distributed. Density (including k weights), V(q=0) and
// returned AO matrices are replicated, in atom order and row-major storage.
// The caller supplies the mesh origin phase in C for a shifted mesh.
class PeriodicHartree {
    using Mesh = periodic_detail::FourierMesh;
    using Z = Mesh::Z;
public:
    using Tile = Mesh::Tile;
    using Point = Mesh::Point;
    using Blocks = Mesh::Blocks;
    using Basis = periodic_detail::Basis;

    static std::vector<Tile> compute(MPI_Comm comm, const Basis& ao, const Basis& aux,
        const std::vector<Point>& k, const Blocks& cs, const Tile& metric,
        const std::vector<Tile>& density, bool gpu=false) {
        using namespace periodic_detail;
        Mesh mesh(comm,ao,aux,k,gpu);
        mesh.validate(cs,C);
        Verdict v(comm);
        Tile charge, potential;
        const std::size_t n=mesh.nao, m=mesh.naux, nk=k.size(), nn=n*n;
        struct LocalTile {
            int i, j;
            std::size_t r_idx;
            const Tile* c;
        };
        std::vector<Cell> cells;
        std::vector<LocalTile> tiles;
        std::vector<std::size_t> cell_offsets;
        std::vector<Z> p_plus, p_minus;
        // Bound real-space D(R) and H(R) chunk buffers to ~64 MiB (at least 1 R).
        const std::size_t r_chunk_cap = std::max<std::size_t>(1, (64u<<20) / std::max<std::size_t>(1, 2 * nn * sizeof(Z)));
        v.run([&] {
            if (density.size()!=nk || !has_valid_shape_and_storage(metric,{m,m}))
                throw std::invalid_argument("Invalid Hartree density count or metric");
            for (const auto& d : density)
                if (!has_valid_shape_and_storage(d,{n,n}))
                    throw std::invalid_argument("Invalid Hartree AO density");
            charge = Tile({m});
            potential = Tile({m});

            // Group local C blocks by unique real-space translation R so the
            // Fourier transforms D(k)->D(R) and H(R)->H(k) run once per unique R
            // via BLAS GEMM rather than per (i, j, R) tile.
            std::map<Cell, std::vector<std::tuple<int, int, const Tile*>>> by_cell;
            for (const auto& [i,row] : cs)
                for (const auto& [jr,c] : row)
                    by_cell[jr.second].emplace_back(i, jr.first, &c);
            const std::size_t nr = by_cell.size();
            cells.reserve(nr);
            cell_offsets.reserve(nr + 1);
            cell_offsets.push_back(0);
            for (const auto& [r, group] : by_cell) {
                const std::size_t r_idx = cells.size();
                cells.push_back(r);
                for (const auto& [i, j, cptr] : group)
                    tiles.push_back({i, j, r_idx, cptr});
                cell_offsets.push_back(tiles.size());
            }
            if (!nr) return;

            p_plus.resize(nr * nk);
            p_minus.resize(nr * nk);
            parallel_tiles(nr, [&](std::size_t ri) {
                for (std::size_t l = 0; l < nk; ++l) {
                    const Z ph = Mesh::phase(k[l], cells[ri]);
                    p_plus[ri * nk + l] = ph;
                    p_minus[ri * nk + l] = std::conj(ph);
                }
            });

            // Pack D(k) contiguously [nk, n*n] for batched D(k) -> D(R) GEMM.
            std::vector<Z> d_k(nk * nn);
            parallel_tiles(nk, [&](std::size_t l) {
                std::copy_n(density[l].ptr(), nn, d_k.data() + l * nn);
            });

            std::vector<Z> d_plus, d_minus;
            const std::size_t max_cols = static_cast<std::size_t>(INT_MAX);
            for (std::size_t r0 = 0; r0 < nr;) {
                const std::size_t r1 = std::min(nr, r0 + r_chunk_cap);
                const std::size_t rc = r1 - r0;
                d_plus.resize(rc * nn);
                d_minus.resize(rc * nn);
                for (std::size_t c0 = 0; c0 < nn;) {
                    const int ncols = static_cast<int>(std::min(nn - c0, max_cols));
                    // Row-major [rc, nk] * [nk, ncols] (strided if nn > INT_MAX).
                    if (nn <= max_cols) {
                        mesh.product(false, false, int(rc), ncols, int(nk),
                                     p_plus.data() + r0 * nk, d_k.data(), d_plus.data());
                        mesh.product(false, false, int(rc), ncols, int(nk),
                                     p_minus.data() + r0 * nk, d_k.data(), d_minus.data());
                    } else {
                        std::vector<Z> dk_strip(nk * ncols), dp_strip(rc * ncols), dm_strip(rc * ncols);
                        for (std::size_t l = 0; l < nk; ++l)
                            std::copy_n(d_k.data() + l * nn + c0, ncols, dk_strip.data() + l * ncols);
                        mesh.product(false, false, int(rc), ncols, int(nk),
                                     p_plus.data() + r0 * nk, dk_strip.data(), dp_strip.data());
                        mesh.product(false, false, int(rc), ncols, int(nk),
                                     p_minus.data() + r0 * nk, dk_strip.data(), dm_strip.data());
                        for (std::size_t ri = 0; ri < rc; ++ri) {
                            std::copy_n(dp_strip.data() + ri * ncols, ncols, d_plus.data() + ri * nn + c0);
                            std::copy_n(dm_strip.data() + ri * ncols, ncols, d_minus.data() + ri * nn + c0);
                        }
                    }
                    c0 += static_cast<std::size_t>(ncols);
                }
                const std::size_t t0 = cell_offsets[r0], t1 = cell_offsets[r1];
                const std::size_t nt = t1 - t0;
                if (!gpu && nt > 1) {
                    std::vector<std::vector<Z>> rhos(nt);
                    for (std::size_t idx = 0; idx < nt; ++idx)
                        rhos[idx].resize(2ull * aux.at(tiles[t0 + idx].i));
                    parallel_tiles(nt, [&](std::size_t idx) {
                        const auto& lt = tiles[t0 + idx];
                        const int p = int(ao.at(lt.i)), q = int(ao.at(lt.j)), b = int(aux.at(lt.i));
                        const int ax = mesh.a.at(lt.i), ay = mesh.a.at(lt.j);
                        const Z* dp = d_plus.data() + (lt.r_idx - r0) * nn;
                        const Z* dm = d_minus.data() + (lt.r_idx - r0) * nn;
                        std::vector<Z> pair(2ull * p * q);
                        for (int s = 0; s < p; ++s) {
                            const int x = ax + s;
                            for (int t = 0; t < q; ++t) {
                                const int y = ay + t;
                                auto* z = pair.data() + 2ull * (s * q + t);
                                z[0] = dp[std::size_t(y) * n + x];
                                z[1] = std::conj(dm[std::size_t(x) * n + y]);
                            }
                        }
                        gemm(false, false, b, 2, p * q, lt.c->ptr(), pair.data(), rhos[idx].data());
                    });
                    for (std::size_t idx = 0; idx < nt; ++idx) {
                        const auto& lt = tiles[t0 + idx];
                        const int b = int(aux.at(lt.i));
                        const int u0 = mesh.u.at(lt.i);
                        const auto& rho = rhos[idx];
                        for (int mu = 0; mu < b; ++mu)
                            charge.ptr()[u0 + mu] += rho[2 * mu] + std::conj(rho[2 * mu + 1]);
                    }
                } else {
                    std::vector<Z> pair, rho;
                    for (std::size_t idx = t0; idx < t1; ++idx) {
                        const auto& lt = tiles[idx];
                        const int p = int(ao.at(lt.i)), q = int(ao.at(lt.j)), b = int(aux.at(lt.i));
                        const int ax = mesh.a.at(lt.i), ay = mesh.a.at(lt.j);
                        const Z* dp = d_plus.data() + (lt.r_idx - r0) * nn;
                        const Z* dm = d_minus.data() + (lt.r_idx - r0) * nn;
                        pair.resize(2ull * p * q);
                        rho.resize(2ull * b);
                        for (int s = 0; s < p; ++s) {
                            const int x = ax + s;
                            for (int t = 0; t < q; ++t) {
                                const int y = ay + t;
                                auto* z = pair.data() + 2ull * (s * q + t);
                                z[0] = dp[std::size_t(y) * n + x];
                                z[1] = std::conj(dm[std::size_t(x) * n + y]);
                            }
                        }
                        mesh.product(false, false, b, 2, p * q, lt.c->ptr(), pair.data(), rho.data());
                        const int u0 = mesh.u.at(lt.i);
                        for (int mu = 0; mu < b; ++mu)
                            charge.ptr()[u0 + mu] += rho[2 * mu] + std::conj(rho[2 * mu + 1]);
                    }
                }
                r0 = r1;
            }
        });
        v.agree();
        mesh.sum(charge);

        std::vector<Z> h_flat;
        v.run([&] {
            mesh.product(false, false, int(m), 1, int(m), metric.ptr(), charge.ptr(), potential.ptr());
            h_flat.assign(nk * nn, Z{});
            const std::size_t nr = cells.size();
            if (!nr) return;

            std::map<int, std::vector<Z>> fields_by_atom;
            for (const auto& [i, row] : cs) {
                const int b = int(aux.at(i));
                const int u0 = mesh.u.at(i);
                auto& f = fields_by_atom[i];
                f.resize(2ull * b);
                for (int mu = 0; mu < b; ++mu) {
                    f[2 * mu] = potential.ptr()[u0 + mu];
                    f[2 * mu + 1] = std::conj(f[2 * mu]);
                }
            }

            std::vector<Z> h_plus, h_minus;
            const std::size_t max_cols = static_cast<std::size_t>(INT_MAX);
            bool add_h = false;
            for (std::size_t r0 = 0; r0 < nr;) {
                const std::size_t r1 = std::min(nr, r0 + r_chunk_cap);
                const std::size_t rc = r1 - r0;
                h_plus.assign(rc * nn, Z{});
                h_minus.assign(rc * nn, Z{});
                if (!gpu && rc > 1) {
                    parallel_tiles(rc, [&](std::size_t dr) {
                        const std::size_t ri = r0 + dr;
                        Z* hp = h_plus.data() + dr * nn;
                        Z* hm = h_minus.data() + dr * nn;
                        std::vector<Z> pair;
                        for (std::size_t idx = cell_offsets[ri]; idx < cell_offsets[ri + 1]; ++idx) {
                            const auto& lt = tiles[idx];
                            const int b = int(aux.at(lt.i)), p = int(ao.at(lt.i)), q = int(ao.at(lt.j));
                            const int ax = mesh.a.at(lt.i), ay = mesh.a.at(lt.j);
                            pair.resize(2ull * p * q);
                            gemm(true, false, p * q, 2, b, lt.c->ptr(),
                                 fields_by_atom.at(lt.i).data(), pair.data());
                            for (int s = 0; s < p; ++s) {
                                const int x = ax + s;
                                for (int t = 0; t < q; ++t) {
                                    const int y = ay + t;
                                    const auto* z = pair.data() + 2ull * (s * q + t);
                                    hp[std::size_t(x) * n + y] += z[0];
                                    hm[std::size_t(y) * n + x] += std::conj(z[1]);
                                }
                            }
                        }
                    });
                } else {
                    std::vector<Z> pair;
                    for (std::size_t idx = cell_offsets[r0]; idx < cell_offsets[r1]; ++idx) {
                        const auto& lt = tiles[idx];
                        const int b = int(aux.at(lt.i)), p = int(ao.at(lt.i)), q = int(ao.at(lt.j));
                        const int ax = mesh.a.at(lt.i), ay = mesh.a.at(lt.j);
                        pair.resize(2ull * p * q);
                        mesh.product(true, false, p * q, 2, b, lt.c->ptr(),
                                     fields_by_atom.at(lt.i).data(), pair.data());
                        Z* hp = h_plus.data() + (lt.r_idx - r0) * nn;
                        Z* hm = h_minus.data() + (lt.r_idx - r0) * nn;
                        for (int s = 0; s < p; ++s) {
                            const int x = ax + s;
                            for (int t = 0; t < q; ++t) {
                                const int y = ay + t;
                                const auto* z = pair.data() + 2ull * (s * q + t);
                                hp[std::size_t(x) * n + y] += z[0];
                                hm[std::size_t(y) * n + x] += std::conj(z[1]);
                            }
                        }
                    }
                }
                // H(k) += P^T * H_plus(R) + P^H * H_minus(R) (using P_minus = conj(P)).
                for (std::size_t c0 = 0; c0 < nn;) {
                    const int ncols = static_cast<int>(std::min(nn - c0, max_cols));
                    if (nn <= max_cols) {
                        mesh.product(true, false, int(nk), ncols, int(rc),
                                     p_plus.data() + r0 * nk, h_plus.data(), h_flat.data(), add_h);
                        mesh.product(true, false, int(nk), ncols, int(rc),
                                     p_minus.data() + r0 * nk, h_minus.data(), h_flat.data(), true);
                    } else {
                        std::vector<Z> hp_strip(rc * ncols), hm_strip(rc * ncols), hf_strip(nk * ncols);
                        for (std::size_t ri = 0; ri < rc; ++ri) {
                            std::copy_n(h_plus.data() + ri * nn + c0, ncols, hp_strip.data() + ri * ncols);
                            std::copy_n(h_minus.data() + ri * nn + c0, ncols, hm_strip.data() + ri * ncols);
                        }
                        if (add_h)
                            for (std::size_t l = 0; l < nk; ++l)
                                std::copy_n(h_flat.data() + l * nn + c0, ncols, hf_strip.data() + l * ncols);
                        mesh.product(true, false, int(nk), ncols, int(rc),
                                     p_plus.data() + r0 * nk, hp_strip.data(), hf_strip.data(), add_h);
                        mesh.product(true, false, int(nk), ncols, int(rc),
                                     p_minus.data() + r0 * nk, hm_strip.data(), hf_strip.data(), true);
                        for (std::size_t l = 0; l < nk; ++l)
                            std::copy_n(hf_strip.data() + l * ncols, ncols, h_flat.data() + l * nn + c0);
                    }
                    c0 += static_cast<std::size_t>(ncols);
                }
                add_h = true;
                r0 = r1;
            }
        });
        v.agree();
        // Single contiguous MPI_Allreduce across all nk matrices instead of nk collectives.
        mesh.sum_contiguous(h_flat.data(), h_flat.size());
        std::vector<Tile> out;
        v.run([&] {
            out.reserve(nk);
            for (std::size_t l = 0; l < nk; ++l) out.emplace_back(RI::Shape_Vector{n, n});
            parallel_tiles(nk, [&](std::size_t l) {
                std::copy_n(h_flat.data() + l * nn, nn, out[l].ptr());
            });
        });
        v.agree();
        return out;
    }
};
} // namespace gdla::contractions

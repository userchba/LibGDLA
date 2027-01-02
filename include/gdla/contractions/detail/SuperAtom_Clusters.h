#pragma once

#include "Pair2D_Grid.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gdla::contractions::detail::Pair2D {

using Position = std::array<double, 3>;
using Sizes = std::map<int, std::size_t>;

struct SuperAtomCluster {
    int id = 0;
    std::vector<int> members;
    std::size_t ao_total = 0;
    std::size_t aux_total = 0;
    std::size_t fused_total = 0;
};

struct SuperAtomPartition {
    int target_size = 0;
    int effective_size = 1;
    std::string strategy = "contiguous";
    std::vector<SuperAtomCluster> clusters;
    std::map<int, int> atom_to_cluster;
    std::map<int, int> atom_in_cluster;
    std::map<int, std::size_t> atom_ao_off;
    std::map<int, std::size_t> atom_aux_off;
    std::map<int, std::size_t> atom_fused_off;
    double atom_c_density = 0.0;
    double cluster_c_density = 0.0;
    std::vector<unsigned char> c_present;
    std::map<int, int> atom_ord;
    int dir_words_per_row = 0;
    std::vector<std::uint64_t> atom_c_dir_bits;

    int num_clusters() const { return static_cast<int>(clusters.size()); }
    bool atom_c_has_ord(int i, int j) const {
        if (i < 0 || j < 0 || dir_words_per_row <= 0) return false;
        return ((atom_c_dir_bits[std::size_t(i) * dir_words_per_row + (j >> 6)] >> (j & 63)) & 1ull) != 0;
    }
    bool atom_c_has(int a, int b) const {
        auto ita = atom_ord.find(a);
        auto itb = atom_ord.find(b);
        if (ita == atom_ord.end() || itb == atom_ord.end()) return false;
        return atom_c_has_ord(ita->second, itb->second);
    }
};

namespace superatom_detail {

inline int popcount64(std::uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    while (x) { x &= (x - 1); ++c; }
    return c;
#endif
}

inline void rcb_split(std::vector<int> &order, int begin, int end, int n_clusters,
                      const std::vector<Position> &coords, std::vector<int> &cluster_of,
                      int &next_cluster_id) {
    const int count = end - begin;
    if (count <= 0) return;
    if (n_clusters <= 1 || count <= 1) {
        const int cid = next_cluster_id++;
        for (int i = begin; i < end; ++i) cluster_of[order[i]] = cid;
        return;
    }
    int best_axis = 0;
    double best_span = -1.0;
    for (int axis = 0; axis < 3; ++axis) {
        double lo = coords[order[begin]][axis], hi = lo;
        for (int i = begin + 1; i < end; ++i) {
            const double v = coords[order[i]][axis];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        const double span = hi - lo;
        if (span > best_span) {
            best_span = span;
            best_axis = axis;
        }
    }
    const int left_clusters = n_clusters / 2;
    const int right_clusters = n_clusters - left_clusters;
    int left_count = static_cast<int>((static_cast<long long>(count) * left_clusters + n_clusters / 2) / n_clusters);
    left_count = std::max(left_clusters, std::min(count - right_clusters, left_count));
    const int mid = begin + left_count;
    std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end,
                     [&](int a, int b) {
                         const double va = coords[a][best_axis], vb = coords[b][best_axis];
                         if (va != vb) return va < vb;
                         return a < b;
                     });
    rcb_split(order, begin, mid, left_clusters, coords, cluster_of, next_cluster_id);
    rcb_split(order, mid, end, right_clusters, coords, cluster_of, next_cluster_id);
}

// Greedy neighbor-overlap clustering directly on the undirected C sparsity graph.
// Atoms sharing the largest number of common C neighbors are grouped together,
// which minimizes cluster-level fill-in even when caller coordinates are dummy zeros.
inline void graph_cluster(int n, int n_clusters, int words_per_row,
                          const std::vector<std::uint64_t> &adj_bits,
                          std::vector<int> &cluster_of) {
    cluster_of.assign(n, -1);
    std::vector<int> degree(n, 0);
    for (int i = 0; i < n; ++i) {
        int d = 0;
        const std::uint64_t *row = adj_bits.data() + std::size_t(i) * words_per_row;
        for (int w = 0; w < words_per_row; ++w) d += popcount64(row[w]);
        degree[i] = d;
    }

    std::vector<unsigned char> used(n, 0);
    std::vector<std::uint64_t> cur_mask(words_per_row, 0);
    std::vector<std::uint64_t> prev_mask(words_per_row, 0);
    int remaining = n;
    const int base_size = n / n_clusters;
    const int extra = n % n_clusters;

    for (int cid = 0; cid < n_clusters; ++cid) {
        const int cap = base_size + (cid < extra ? 1 : 0);
        if (cap <= 0 || remaining <= 0) break;

        // Pick seed: prefer unassigned atom connected to previous cluster (for cache/strip locality),
        // breaking ties by lowest degree (peripheral start, like RCM).
        int seed = -1;
        int best_prev_overlap = -1;
        int best_deg = std::numeric_limits<int>::max();
        for (int i = 0; i < n; ++i) {
            if (used[i]) continue;
            int ov = 0;
            if (cid > 0) {
                const std::uint64_t *row = adj_bits.data() + std::size_t(i) * words_per_row;
                for (int w = 0; w < words_per_row; ++w) ov += popcount64(row[w] & prev_mask[w]);
            }
            if (seed < 0 || ov > best_prev_overlap || (ov == best_prev_overlap && degree[i] < best_deg)) {
                seed = i;
                best_prev_overlap = ov;
                best_deg = degree[i];
            }
        }
        used[seed] = 1;
        cluster_of[seed] = cid;
        --remaining;
        std::copy_n(adj_bits.data() + std::size_t(seed) * words_per_row, words_per_row, cur_mask.data());

        for (int member = 1; member < cap && remaining > 0; ++member) {
            int best = -1;
            int best_inter = -1;
            int best_union = std::numeric_limits<int>::max();
            int best_direct = -1;
            for (int cand = 0; cand < n; ++cand) {
                if (used[cand]) continue;
                const std::uint64_t *row = adj_bits.data() + std::size_t(cand) * words_per_row;
                int inter = 0, uni = 0;
                for (int w = 0; w < words_per_row; ++w) {
                    inter += popcount64(row[w] & cur_mask[w]);
                    uni += popcount64(row[w] | cur_mask[w]);
                }
                const int direct = static_cast<int>((cur_mask[cand >> 6] >> (cand & 63)) & 1ull);
                if (best < 0 || inter > best_inter ||
                    (inter == best_inter && direct > best_direct) ||
                    (inter == best_inter && direct == best_direct && uni < best_union)) {
                    best = cand;
                    best_inter = inter;
                    best_direct = direct;
                    best_union = uni;
                }
            }
            used[best] = 1;
            cluster_of[best] = cid;
            --remaining;
            const std::uint64_t *row = adj_bits.data() + std::size_t(best) * words_per_row;
            for (int w = 0; w < words_per_row; ++w) cur_mask[w] |= row[w];
        }
        prev_mask.swap(cur_mask);
    }
}

} // namespace superatom_detail

inline SuperAtomPartition build_superatom_partition(const Pair2D_Grid &grid,
                                                    const Sizes &ao,
                                                    const Sizes &aux,
                                                    const std::map<int, Position> &positions,
                                                    const Pair2D_Grid::Map &c_tiles,
                                                    int target_size) {
    std::vector<int> atoms = grid.atoms();
    std::sort(atoms.begin(), atoms.end());
    const int n = static_cast<int>(atoms.size());
    SuperAtomPartition part;
    part.target_size = target_size;
    if (n == 0) return part;

    const int min_clusters = std::min(n, std::max(grid.nrows(), grid.ncols()));
    const int clamped_g = std::max(1, target_size);
    int n_clusters = (n + clamped_g - 1) / clamped_g;
    if (n_clusters < min_clusters) n_clusters = min_clusters;
    if (n_clusters > n) n_clusters = n;
    part.effective_size = (n + n_clusters - 1) / n_clusters;

    std::map<int, int> atom_ord;
    for (int i = 0; i < n; ++i) atom_ord.emplace(atoms[i], i);

    // Gather global directed C presence & undirected adjacency bitset across MPI ranks.
    const int words_per_row = (n + 63) / 64;
    const std::size_t total_words = std::size_t(n) * words_per_row;
    std::vector<std::uint64_t> dir_bits(total_words, 0);
    for (const auto &kv : c_tiles) {
        if (kv.second.empty()) continue;
        const int i = atom_ord.at(kv.first.first);
        const int j = atom_ord.at(kv.first.second);
        dir_bits[std::size_t(i) * words_per_row + (j >> 6)] |= (std::uint64_t(1) << (j & 63));
    }
    if (grid.size() > 1 && total_words > 0) {
        if (total_words > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("Super-atom adjacency bitset exceeds MPI count");
        MPI_Allreduce(MPI_IN_PLACE, dir_bits.data(), static_cast<int>(total_words),
                      MPI_UINT64_T, MPI_BOR, grid.comm());
    }

    std::uint64_t nnz_atom_pairs = 0;
    for (std::uint64_t w : dir_bits) nnz_atom_pairs += superatom_detail::popcount64(w);
    part.atom_c_density = static_cast<double>(nnz_atom_pairs) / (static_cast<double>(n) * n);

    std::vector<int> cluster_of(n, 0);
    int strategy_code = 0; // 0=contiguous, 1=spatial, 2=graph

    if (grid.rank() == 0) {
        std::vector<Position> coords(n, Position{0.0, 0.0, 0.0});
        bool have_positions = (positions.size() == static_cast<std::size_t>(n));
        if (have_positions) {
            for (int i = 0; i < n; ++i) {
                auto it = positions.find(atoms[i]);
                if (it == positions.end()) { have_positions = false; break; }
                coords[i] = it->second;
            }
        }
        double max_span = 0.0;
        if (have_positions) {
            for (int axis = 0; axis < 3; ++axis) {
                double lo = coords[0][axis], hi = lo;
                for (int i = 1; i < n; ++i) {
                    lo = std::min(lo, coords[i][axis]);
                    hi = std::max(hi, coords[i][axis]);
                }
                max_span = std::max(max_span, hi - lo);
            }
        }

        if (n_clusters == n) {
            for (int i = 0; i < n; ++i) cluster_of[i] = i;
            strategy_code = 0;
        } else if (have_positions && max_span > 1e-9) {
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            int next_id = 0;
            superatom_detail::rcb_split(order, 0, n, n_clusters, coords, cluster_of, next_id);
            strategy_code = 1;
        } else if (part.atom_c_density > 0.0 && part.atom_c_density < 0.95) {
            // Symmetrize adjacency bitset for undirected graph clustering.
            std::vector<std::uint64_t> sym_bits = dir_bits;
            for (int i = 0; i < n; ++i) {
                sym_bits[std::size_t(i) * words_per_row + (i >> 6)] |= (std::uint64_t(1) << (i & 63));
                for (int w = 0; w < words_per_row; ++w) {
                    std::uint64_t bits = dir_bits[std::size_t(i) * words_per_row + w];
                    while (bits) {
                        const int b = __builtin_ctzll(bits);
                        const int j = (w << 6) + b;
                        sym_bits[std::size_t(j) * words_per_row + (i >> 6)] |= (std::uint64_t(1) << (i & 63));
                        bits &= (bits - 1);
                    }
                }
            }
            superatom_detail::graph_cluster(n, n_clusters, words_per_row, sym_bits, cluster_of);
            strategy_code = 2;
        } else {
            const int base = n / n_clusters;
            const int extra = n % n_clusters;
            int pos = 0;
            for (int cid = 0; cid < n_clusters; ++cid) {
                const int cnt = base + (cid < extra ? 1 : 0);
                for (int k = 0; k < cnt; ++k) cluster_of[pos++] = cid;
            }
            strategy_code = 0;
        }
    }

    if (grid.size() > 1) {
        MPI_Bcast(&strategy_code, 1, MPI_INT, 0, grid.comm());
        MPI_Bcast(cluster_of.data(), n, MPI_INT, 0, grid.comm());
    }
    part.strategy = (strategy_code == 1) ? "spatial" : (strategy_code == 2 ? "graph" : "contiguous");

    part.clusters.resize(n_clusters);
    for (int cid = 0; cid < n_clusters; ++cid) part.clusters[cid].id = cid;
    for (int i = 0; i < n; ++i) {
        const int cid = cluster_of[i];
        const int atom = atoms[i];
        auto &cl = part.clusters[cid];
        const int local_idx = static_cast<int>(cl.members.size());
        const std::size_t na = ao.at(atom), nu = aux.at(atom);
        part.atom_to_cluster.emplace(atom, cid);
        part.atom_in_cluster.emplace(atom, local_idx);
        part.atom_ao_off.emplace(atom, cl.ao_total);
        part.atom_aux_off.emplace(atom, cl.aux_total);
        part.atom_fused_off.emplace(atom, cl.fused_total);
        cl.members.push_back(atom);
        cl.ao_total += na;
        cl.aux_total += nu;
        cl.fused_total += nu * na;
    }

    // Measure resulting cluster-level C density for diagnostics.
    std::vector<unsigned char> cl_present(std::size_t(n_clusters) * n_clusters, 0);
    for (int i = 0; i < n; ++i) {
        const int ci = cluster_of[i];
        for (int w = 0; w < words_per_row; ++w) {
            std::uint64_t bits = dir_bits[std::size_t(i) * words_per_row + w];
            while (bits) {
                const int b = __builtin_ctzll(bits);
                const int j = (w << 6) + b;
                cl_present[std::size_t(ci) * n_clusters + cluster_of[j]] = 1;
                bits &= (bits - 1);
            }
        }
    }
    std::size_t nnz_cl = 0;
    for (unsigned char v : cl_present) nnz_cl += v;
    part.cluster_c_density = static_cast<double>(nnz_cl) / (static_cast<double>(n_clusters) * n_clusters);
    part.c_present = std::move(cl_present);
    part.atom_ord = std::move(atom_ord);
    part.dir_words_per_row = words_per_row;
    part.atom_c_dir_bits = std::move(dir_bits);
    return part;
}

inline int superatom_env_cluster_size(MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int value = 0;
    if (rank == 0) {
        if (const char *env = std::getenv("GDLA_SUPERATOM_CLUSTER")) {
            char *end = nullptr;
            const long parsed = std::strtol(env, &end, 10);
            if (end && end != env && parsed >= 0 && parsed <= 1000000)
                value = static_cast<int>(parsed);
        }
    }
    MPI_Bcast(&value, 1, MPI_INT, 0, comm);
    return value;
}

} // namespace gdla::contractions::detail::Pair2D

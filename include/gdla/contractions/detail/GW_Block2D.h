// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "BlockCyclic_Matrix.h"
#include "Pair2D_Contraction.h"
#include "Pair2D_Contraction_GPU.h"
#if DDLA_HAS_GPU
#include "AtomPair_Device.h"
#endif
#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gdla::contractions::detail {
namespace Block2D {

using BlockCyclic::Layout;
using BlockCyclic::Matrix;
using Pair2D::Grid;
using Pair2D::Map;
using Pair2D::Sizes;
using Pair2D::Tile;

// Coordinate intervals of the atoms along one dense-matrix axis. Offsets are
// independent of MPI ownership; the dense blocks can cut through any interval.
struct Axis {
    std::vector<std::size_t> offsets{0};
    std::vector<std::size_t> atom;
    void append(std::size_t n) {
        if (n > atom.max_size() - atom.size())
            throw std::length_error("Block-cyclic basis exceeds addressable storage");
        atom.insert(atom.end(), n, offsets.size() - 1);
        offsets.push_back(atom.size());
    }
    std::size_t size() const { return atom.size(); }
    std::size_t width(std::size_t k) const { return offsets[k + 1] - offsets[k]; }
};

struct BasisAxes {
    Axis ao, aux, compound;
    std::map<int, std::size_t> index;
    BasisAxes(const Grid& grid, const Sizes& n, const Sizes& m) {
        Pair2D::detail::check_basis(grid, n, m);
        for (int a : grid.atoms()) {
            index.emplace(a, index.size());
            ao.append(n.at(a));
            aux.append(m.at(a));
            compound.append(m.at(a) * n.at(a));
        }
    }
};

namespace detail {

struct Orientation {
    const Axis &rows, &cols;
    bool reverse_keys; // Y(F[B], AO[A]) is consumed under native key (A,B).
    char role;

    Shape_Vector shape(const BasisAxes& axes, std::size_t r, std::size_t c) const {
        if (role == 'C' || role == 'Y')
            return {axes.aux.width(r), axes.ao.width(r), axes.ao.width(c)};
        if (role == 'H')
            return {axes.ao.width(r), axes.aux.width(c), axes.ao.width(c)};
        return {rows.width(r), cols.width(c)};
    }
};

inline Orientation orientation(const BasisAxes& a, char role) {
    switch (role) {
    case 'C': return {a.compound, a.ao, false, role}; // also X and T
    case 'Y': return {a.compound, a.ao, true,  role};
    case 'H': return {a.ao, a.compound, false, role};
    case 'W': return {a.aux, a.aux, false, role};
    case 'G': return {a.ao, a.ao, false, role}; // also Sigma
    default: throw std::invalid_argument("Unknown dense CWCG operand");
    }
}

} // namespace detail

// The input map has already passed native shape validation, periodic folding,
// duplicate summation and screening. A surviving atom block has exactly one
// sender. Missing blocks stay zero in the distributed numeric matrix.
inline Matrix from_pairs_oriented(const Layout& layout, const std::map<int,std::size_t>& index, const Map& source,
                                  const detail::Orientation& o, bool transpose) {
    Matrix result(layout, transpose ? o.cols.size() : o.rows.size(), transpose ? o.rows.size() : o.cols.size());
    const std::size_t block = layout.block();
    auto it = source.begin();
    std::size_t i = 0, j = 0, height = 0, width = 0, row0 = 0, col0 = 0;
    auto next = [&](BlockCyclic::Rect& part) {
        if (it == source.end()) return false;
        if (!i && !j) {
            const auto r = index.at(o.reverse_keys ? it->first.second : it->first.first);
            const auto c = index.at(o.reverse_keys ? it->first.first : it->first.second);
            row0 = o.rows.offsets[r];
            col0 = o.cols.offsets[c];
            height = o.rows.width(r);
            width = o.cols.width(c);
        }
        const auto gr = row0 + i, gc = col0 + j;
        const auto nr = std::min(height - i, block - gr % block);
        const auto nc = std::min(width - j, block - gc % block);
        const double* src = it->second.ptr() + i * width + j;
        if (transpose)
            part = {layout.owner(gc,gr), gc,gr, nc,nr, src, 1,width};
        else
            part = {layout.owner(gr,gc), gr,gc, nr,nc, src, width,1};
        j += nc;
        if (j == width) {
            j = 0;
            i += nr;
            if (i == height) { i = 0; ++it; }
        }
        return true;
    };
    BlockCyclic::transfer_rectangles<true>(layout, next, [&](const BlockCyclic::Rect& part) {
        auto* dest = result.data() + result.local_row(part.row) * result.local_cols()
                   + result.local_col(part.col);
        BlockCyclic::copy_rectangle(part, dest, result.local_cols());
    });
    return result;
}

inline Matrix from_pairs(const Layout& layout, const BasisAxes& axes, const Map& source, char role,
                         bool transpose = false) {
    return from_pairs_oriented(layout, axes.index, source, detail::orientation(axes, role), transpose);
}

// Route from the regular numeric blocks to the original, unique atom-pair
// owner. All-zero rectangles are omitted; a screened / empty physical field does
// not allocate a map filled with zero tensors. No floating-point cutoff here.
template<typename Shape>
inline Map to_pairs_oriented(const Grid& grid, const Layout& layout, const Matrix& source,
                             const detail::Orientation& o, Shape shape) {
    if (source.rows() != o.rows.size() || source.cols() != o.cols.size())
        throw std::invalid_argument("Incorrect dimensions in block-cyclic redistribution");
    const std::size_t block = layout.block();
    const auto nr = static_cast<std::size_t>(grid.nrows()), nc = static_cast<std::size_t>(grid.ncols());
    std::size_t lr = 0, lc = 0;
    auto next = [&](BlockCyclic::Rect& part) {
        while (lr < source.local_rows() && source.local_cols()) {
            const auto gr = source.global_row(lr), gc = source.global_col(lc);
            const auto r = o.rows.atom[gr], c = o.cols.atom[gc];
            const auto height = std::min(o.rows.offsets[r + 1] - gr, block - gr % block);
            const auto width = std::min(o.cols.offsets[c + 1] - gc, block - gc % block);
            const auto a = o.reverse_keys ? c : r, b = o.reverse_keys ? r : c;
            const auto* src = source.data() + lr * source.local_cols() + lc;
            part = {static_cast<int>((a % nr) * nc + b % nc), gr,gc,
                    height,width, src, source.local_cols(),1};
            lc += width;
            if (lc == source.local_cols()) { lc = 0; lr += height; }
            for (std::size_t i = 0; i < height; ++i) {
                const auto* row = src + i * source.local_cols();
                if (std::any_of(row, row + width, [](double value) { return value != 0.0; }))
                    return true;
            }
        }
        return false;
    };
    auto tiles = Pair2D::detail::slots(grid);
    BlockCyclic::transfer_rectangles<true>(layout, next, [&](const BlockCyclic::Rect& part) {
        const auto r = o.rows.atom[part.row], c = o.cols.atom[part.col];
        const auto a = o.reverse_keys ? c : r, b = o.reverse_keys ? r : c;
        const auto slot = (a / nr) * grid.col_atoms().size() + b / nc;
        auto& t = tiles[slot];
        if (t.empty()) t = Tile(shape(r,c));
        const auto width = o.cols.width(c);
        auto* dest = t.ptr() + (part.row - o.rows.offsets[r]) * width + part.col - o.cols.offsets[c];
        BlockCyclic::copy_rectangle(part, dest, width);
    });
    return Pair2D::detail::release(grid, tiles);
}

inline Map to_pairs(const Grid& grid, const Layout& layout, const Matrix& source,
                    const BasisAxes& axes, char role) {
    const auto o=detail::orientation(axes,role);
    return to_pairs_oriented(grid,layout,source,o,[&](std::size_t r,std::size_t c){ return o.shape(axes,r,c); });
}

namespace detail {

// Real, one-cell CWCG. The full matrix on the composite axis would be
// K[(A,u,p),(B,v,s)] = W[A,B](u,v) G[A,B](p,s). Its quadratic storage in
// the *compound* basis is avoided by the two center-local W stages.
template<class Multiply, class WeightX, class WeightY>
void contract_prepared(const Grid& grid, const Sizes& ao, const Sizes& aux,
                              const BasisAxes& axes, const Layout& layout,
                              const Matrix& c, const Matrix& g, const Map& center_c,
                              const Map& weights, const Map& center_g, Map& sigma, const Multiply& multiply,
                              const WeightX& weight_x, const WeightY& weight_y) {
    const auto n = axes.ao.size(), f = axes.compound.size();
    const auto local_weights = Pair2D::local_weights(grid, weights);
    Matrix result(layout, n, n);
    {
        // X[(A,u,p),j] = sum_i C[(A,u,p),i] G[i,j].
        auto x = [&]() {
            Matrix numeric(layout, f, n);
            multiply(c, g, numeric, 0.0);
            return to_pairs(grid, layout, numeric, axes, 'C');
        }();
        auto cells = Pair2D::detail::slots(grid);
        auto h = weight_x(grid, ao, aux, center_c, weights, center_g,
                                  local_weights, std::move(x), cells);
        result = from_pairs(layout, axes, Pair2D::detail::release(grid, cells), 'G');
        Matrix numeric_h = from_pairs(layout, axes, h, 'H');
        h.clear();
        // Adds a0b0_a1b1 and a0b0_a2b1 to the already accumulated a0b0_a2b2.
        multiply(numeric_h, c, result, 1.0);
    }
    {
        // Y[(B,v,s),p] = sum_j C[(B,v,s),j] G[p,j]. No symmetry of G is assumed.
        auto t = [&]() {
            Matrix numeric(layout, f, n);
            multiply(c, BlockCyclic::transpose(g), numeric, 0.0);
            return to_pairs(grid, layout, numeric, axes, 'Y');
        }();
        weight_y(grid, ao, aux, local_weights, t);
        // Route T directly into AO x compound orientation. C is the largest
        // input; transposing the much smaller AO result avoids a second C.
        Matrix t_transpose = from_pairs(layout, axes, t, 'C', true);
        t.clear();
        result = BlockCyclic::transpose(result);
        multiply(t_transpose, c, result, 1.0); // (C^T T)^T = T^T C
        result = BlockCyclic::transpose(result);
    }
    sigma = to_pairs(grid, layout, result, axes, 'G');
}

} // namespace detail

inline void contract_prepared(const Grid& grid, const Sizes& ao, const Sizes& aux,
                              const BasisAxes& axes, const Layout& layout,
                              const Matrix& c, const Matrix& g, const Map& center_c,
                              const Map& weights, const Map& center_g, Map& sigma) {
    detail::contract_prepared(grid, ao, aux, axes, layout, c, g, center_c, weights,
                              center_g, sigma, BlockCyclic::gemm, Pair2D::weight_x, Pair2D::weight_y);
}

inline void contract(const Grid& grid, const Sizes& ao, const Sizes& aux,
                     const BasisAxes& axes, const Layout& layout,
                     const Matrix& c, const Matrix& w, const Matrix& g, Map& sigma) {
    const auto n = axes.ao.size(), f = axes.compound.size();
    if (c.rows() != f || c.cols() != n || w.rows() != axes.aux.size() ||
        w.cols() != axes.aux.size() || g.rows() != n || g.cols() != n ||
        &c.layout() != &layout || &g.layout() != &layout || &w.layout() != &layout)
        throw std::invalid_argument("Incompatible CWCG matrix layouts or dimensions");
    const auto has_values = [](const Matrix& m) -> int {
        const auto count = m.local_rows() * m.local_cols();
        return count && std::any_of(m.data(), m.data() + count, [](double v) { return v != 0.0; });
    };
    int present[3] = {has_values(c), has_values(w), has_values(g)};
    MPI_Allreduce(MPI_IN_PLACE, present, 3, MPI_INT, MPI_MAX, grid.comm());
    if (!present[0] || !present[1] || !present[2]) { sigma.clear(); return; }
    const auto weights = to_pairs(grid, layout, w, axes, 'W');
    const auto center_c = to_pairs(grid, layout, c, axes, 'C');
    const auto center_g = to_pairs(grid, layout, g, axes, 'G');
    contract_prepared(grid, ao, aux, axes, layout, c, g, center_c, weights, center_g, sigma);
}

namespace detail {

// In the normal solver path the input redistribution has already delivered
// the screened atoms to their pair owners. Keep that representation for the
// weighted products. Only C and G participate in dense SUMMA.
template<class Multiply, class WeightX, class WeightY>
void contract_owned(const Grid& grid, const Sizes& ao, const Sizes& aux,
                           const BasisAxes& axes, const Layout& layout,
                           const Map& c, const Map& w, const Map& g, Map& sigma, const Multiply& multiply,
                           const WeightX& weight_x, const WeightY& weight_y) {
    int present[3] = {!c.empty(), !w.empty(), !g.empty()};
    MPI_Allreduce(MPI_IN_PLACE, present, 3, MPI_INT, MPI_MAX, grid.comm());
    if (!present[0] || !present[1] || !present[2]) { sigma.clear(); return; }
    const auto cm = from_pairs(layout, axes, c, 'C');
    const auto gm = from_pairs(layout, axes, g, 'G');
    contract_prepared(grid, ao, aux, axes, layout, cm, gm, c, w, g, sigma, multiply, weight_x, weight_y);
}

} // namespace detail

inline void contract_owned(const Grid& grid, const Sizes& ao, const Sizes& aux,
                           const BasisAxes& axes, const Layout& layout,
                           const Map& c, const Map& w, const Map& g, Map& sigma,
                           int tiles_per_panel = 1, bool overlap = false) {
    const auto multiply = [=](const Matrix& a, const Matrix& b, Matrix& out, double beta) {
        BlockCyclic::gemm_cpu(a, b, out, beta, tiles_per_panel, overlap);
    };
    detail::contract_owned(grid, ao, aux, axes, layout, c, w, g, sigma, multiply,
                           Pair2D::weight_x, Pair2D::weight_y);
}

#if DDLA_HAS_GPU
namespace detail {
inline void drop_zero_sigma_blocks(Map& sigma) {
    // Match to_pairs() at the public result boundary when a whole
    // orbital block cancels. Input and intermediate blocks stay dense.
    for (auto it = sigma.begin(); it != sigma.end();) {
        const auto& t = it->second;
        if (std::none_of(t.ptr(), t.ptr() + t.shape.get_shape_all(), [](double x) { return x != 0.0; }))
            it = sigma.erase(it);
        else
            ++it;
    }
}

inline void contract_owned_gpu(const Grid& grid, const Sizes& ao, const Sizes& aux,
                               const BasisAxes& axes, const Layout& layout,
                               const Map& c, const Map& w, const Map& g, Map& sigma,
                               BlockCyclic::detail::GPUSummaWorkspace& workspace,
                               Pair2D::GPUAtomPairBatches& batches,
                               [[maybe_unused]] Pair2D::DenseFixedCache* coefficients = nullptr) {
#if GDLA_HAS_ATOM_PAIR_KERNELS
    if (Pair2D::try_contract_dense_fixed_device(grid, ao, aux, c, w, g, sigma, workspace.queue(), coefficients)) {
        drop_zero_sigma_blocks(sigma);
        return;
    }
#endif
    contract_owned(grid, ao, aux, axes, layout, c, w, g, sigma,
        [&workspace](const Matrix& left, const Matrix& right, Matrix& result, double beta) {
            BlockCyclic::detail::gemm_gpu(left, right, result, workspace, beta);
        },
        [&batches](const Grid& g, const Sizes& ao, const Sizes& aux,
                   const Map& c, const Map& w, const Map& green,
                   const std::vector<const Tile*>& weights, Map x, std::vector<Tile>& result) {
            return Pair2D::weight_x_gpu(g, ao, aux, c, w, green, weights, std::move(x), result, batches);
        },
        [&batches](const Grid& g, const Sizes& ao, const Sizes& aux,
                   const std::vector<const Tile*>& weights, Map& y) {
            Pair2D::weight_local_gpu(g, ao, aux, weights, y, false, batches);
        });
}
} // namespace detail

inline void contract_owned_gpu(const Grid& grid, const Sizes& ao, const Sizes& aux,
                               const BasisAxes& axes, const Layout& layout,
                               const Map& c, const Map& w, const Map& g, Map& sigma,
                               GPU_Backend::Queue queue) {
    BlockCyclic::detail::GPUSummaWorkspace workspace(queue);
    Pair2D::GPUAtomPairBatches batches(queue);
    detail::contract_owned_gpu(grid, ao, aux, axes, layout, c, w, g, sigma, workspace, batches);
}
#endif

inline void contract(const Grid& grid, const Sizes& ao, const Sizes& aux,
                     const Map& c, const Map& w, const Map& g, Map& sigma, int block_size) {
    const BasisAxes axes(grid, ao, aux);
    Pair2D::detail::check_field(grid, c, ao, aux, 'C');
    Pair2D::detail::check_field(grid, w, ao, aux, 'W');
    Pair2D::detail::check_field(grid, g, ao, aux, 'G');
    const Layout layout(grid, block_size);
    const auto cm = from_pairs(layout, axes, c, 'C');
    const auto wm = from_pairs(layout, axes, w, 'W');
    const auto gm = from_pairs(layout, axes, g, 'G');
    contract(grid, ao, aux, axes, layout, cm, wm, gm, sigma);
}

} // namespace Block2D
} // namespace gdla::contractions::detail

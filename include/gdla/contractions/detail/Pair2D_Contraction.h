// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "Pair2D_Grid.h"
#include <RI/global/Blas_Interface.h>
#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gdla::contractions::detail {
namespace Pair2D {

using Grid = Pair2D_Grid;
using Map = Grid::Map;
using Atoms = Grid::Atoms;
using Scope = Grid::Scope;
using Tile = Tensor<double>;
using Sizes = std::map<int, std::size_t>;

inline const Tile* tensor(const Map& source, int first, int second) {
    auto entry = source.find({first, second});
    return entry == source.end() || entry->second.empty() ? nullptr : &entry->second;
}

// All pointers are contiguous, row-major arrays. BLAS_Interface handles Fortran storage.
inline void gemm(bool trans_a, bool trans_b, int m, int n, int k,
                 const double* a, const double* b, double* c, double beta = 0.0) {
    RI::Blas_Interface::gemm(trans_a ? 'T' : 'N', trans_b ? 'T' : 'N', m, n, k,
                         1.0, a, trans_a ? m : k, b, trans_b ? k : n, beta, c, n);
}

namespace detail {

struct Scratch {
    std::vector<double> first, second;
};

template<class Function>
void for_cells(const Grid& grid, const Function& work) {
    const Atoms& rows = grid.row_atoms();
    const Atoms& cols = grid.col_atoms();
    #pragma omp parallel
    {
        Scratch scratch;
        #pragma omp for schedule(static)
        for (std::size_t index = 0; index < rows.size() * cols.size(); ++index) {
            const auto x = index / cols.size(), y = index % cols.size();
            work(index, x, y, rows[x], cols[y], scratch);
        }
    }
}

inline std::vector<const Tile*> strip(const Map& source, const Atoms& atoms, int k, bool k_first) {
    std::vector<const Tile*> result;
    result.reserve(atoms.size());
    for (int a : atoms) result.push_back(k_first ? tensor(source, k, a) : tensor(source, a, k));
    return result;
}

inline std::vector<Tile> slots(const Grid& grid) {
    return std::vector<Tile>(grid.row_atoms().size() * grid.col_atoms().size());
}

inline Map release(const Grid& grid, std::vector<Tile>& blocks) {
    Map result;
    std::size_t index = 0;
    for (int row : grid.row_atoms()) for (int col : grid.col_atoms()) {
        if (!blocks[index].empty()) result.emplace(std::make_pair(row,col), std::move(blocks[index]));
        ++index;
    }
    blocks.clear();
    return result;
}

// Swap the first two axes of a rank-three tensor. Only a single contiguous AO row is copied at a time.
inline void swap01(const double* source, double* destination, int n0, int n1, int n2) {
    for (int a = 0; a < n0; ++a) for (int b = 0; b < n1; ++b)
        std::copy_n(source + (std::size_t(a) * n1 + b) * n2, n2, destination + (std::size_t(b) * n0 + a) * n2);
}

inline void allocate(Tile& tile, const Shape_Vector& dims) {
    if (tile.empty()) tile = Tile(dims);
}

inline void check_basis(const Grid& grid, const Sizes& ao, const Sizes& aux) {
    // All three replica tables must agree before a rank uses panel shapes from its peers.
    const auto& atoms = grid.atoms();
    const unsigned long long count = atoms.size();
    unsigned long long min_count = 0, max_count = 0;
    MPI_Allreduce(&count, &min_count, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, grid.comm());
    MPI_Allreduce(&count, &max_count, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, grid.comm());
    if (min_count != max_count || max_count > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument("Inconsistent or unsupported distributed atom count");
    std::vector<long long> dims, lower, upper;
    std::size_t largest = 0, largest_ao = 0;
    bool invalid = ao.size() != count || aux.size() != count;
    for (int atom : atoms) {
        const auto a = ao.find(atom), u = aux.find(atom);
        const std::size_t n = a == ao.end() ? 0 : a->second, m = u == aux.end() ? 0 : u->second;
        invalid = invalid || !n || !m || n > std::numeric_limits<int>::max() || m > std::numeric_limits<int>::max();
        largest_ao = std::max(largest_ao,n);
        largest = std::max({largest,n,m});
        dims.insert(dims.end(), {atom, static_cast<long long>(n), static_cast<long long>(m)});
    }
    invalid = invalid || (largest_ao && largest > std::numeric_limits<int>::max() / largest_ao);
    int bad = invalid, any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, grid.comm());
    if (any_bad) throw std::invalid_argument("Invalid atom basis or LP64 GEMM dimension");
    lower.resize(dims.size()); upper.resize(dims.size());
    MPI_Allreduce(dims.data(),lower.data(),static_cast<int>(dims.size()),MPI_LONG_LONG_INT,MPI_MIN,grid.comm());
    MPI_Allreduce(dims.data(),upper.data(),static_cast<int>(dims.size()),MPI_LONG_LONG_INT,MPI_MAX,grid.comm());
    if (lower != upper) throw std::invalid_argument("Ranks disagree on atom IDs or sizes");
}

template<class Owner>
inline void check_field_owner(const Grid& grid, const Map& field, const Sizes& ao, const Sizes& aux,
                              char kind, Owner owner) {
    bool invalid = false;
    for (const auto& item : field) {
        const int i = item.first.first, j = item.first.second;
        if (!ao.count(i) || !ao.count(j) || !aux.count(i) || !aux.count(j)) { invalid = true; continue; }
        const auto& dims = item.second.shape;
        bool valid = owner(i,j) == grid.rank() && item.second.data
            && dims.size() == (kind == 'C' ? 3u : 2u);
        if (valid && kind == 'C') valid = dims[0] == aux.at(i) && dims[1] == ao.at(i) && dims[2] == ao.at(j);
        if (valid && kind == 'G') valid = dims[0] == ao.at(i) && dims[1] == ao.at(j);
        if (valid && kind == 'W') valid = dims[0] == aux.at(i) && dims[1] == aux.at(j);
        if (!valid || dims.get_shape_all() != item.second.data->size()) invalid = true;
    }
    int bad = invalid, any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, grid.comm());
    if (any_bad) throw std::invalid_argument("Invalid owner or dimensions for 2D tensor");
}

inline void check_field(const Grid& grid, const Map& field, const Sizes& ao, const Sizes& aux, char kind) {
    check_field_owner(grid, field, ao, aux, kind, [&](int i, int j) { return grid.owner(i,j); });
}

} // namespace detail

// X[A,B](mu,p,s) = sum_I,i C[A,I](mu,p,i) G[I,B](i,s).
inline Map make_x(const Grid& grid, const Sizes& ao, const Sizes& aux, const Map& c, const Map& g) {
    auto result = detail::slots(grid);
    for (int k : grid.atoms()) {
        const auto left = grid.panel(c, grid.row_atoms(), Atoms{k}, Scope::Row);
        const auto right = grid.panel(g, Atoms{k}, grid.col_atoms(), Scope::Column);
        const auto l = detail::strip(left, grid.row_atoms(), k, false);
        const auto r = detail::strip(right, grid.col_atoms(), k, true);
        detail::for_cells(grid, [&](std::size_t index, std::size_t x, std::size_t y, int a, int b, detail::Scratch&) {
            if (!l[x] || !r[y]) return;
            auto& block = result[index];
            detail::allocate(block, {aux.at(a), ao.at(a), ao.at(b)});
            gemm(false, false, aux.at(a)*ao.at(a), ao.at(b), ao.at(k), l[x]->ptr(), r[y]->ptr(), block.ptr(), 1);
        });
    }
    return detail::release(grid, result);
}

// Y[A,B](nu,s,p) = sum_J,j C[B,J](nu,s,j) G[A,J](p,j).
inline Map make_y(const Grid& grid, const Sizes& ao, const Sizes& aux, const Map& g, const Map& c) {
    auto result = detail::slots(grid);
    for (int k : grid.atoms()) {
        const auto left = grid.panel(g, grid.row_atoms(), Atoms{k}, Scope::Row);
        const auto right = grid.panel(c, grid.col_atoms(), Atoms{k}, Scope::ColumnShared);
        const auto l = detail::strip(left, grid.row_atoms(), k, false);
        const auto r = detail::strip(right, grid.col_atoms(), k, false);
        detail::for_cells(grid, [&](std::size_t index, std::size_t x, std::size_t y, int a, int b, detail::Scratch&) {
            if (!l[x] || !r[y]) return;
            auto& block = result[index];
            detail::allocate(block, {aux.at(b), ao.at(b), ao.at(a)});
            gemm(false, true, aux.at(b)*ao.at(b), ao.at(a), ao.at(k), r[y]->ptr(), l[x]->ptr(), block.ptr(), 1);
        });
    }
    return detail::release(grid, result);
}

// The W-weighted contractions preserve the auxiliary center of each AO.
// Both the atom-pair and dense block-cyclic drivers reuse these local stages.
inline std::vector<const Tile*> local_weights(const Grid& grid, const Map& w) {
    std::vector<const Tile*> local_w;
    for (int a : grid.row_atoms()) for (int b : grid.col_atoms()) local_w.push_back(tensor(w,a,b));
    return local_w;
}

inline Map weight_x(const Grid& grid, const Sizes& ao, const Sizes& aux,
                    const Map& c, const Map& w, const Map& g,
                    const std::vector<const Tile*>& local_w,
                    Map xmap, std::vector<Tile>& result) {
    // a0b0_a2b2: W[A,B] remains at its owner while X[A,J] and C[B,J] pass through.
    {
        Grid::PackedPanel left, right;
        for (int j : grid.atoms()) {
            grid.atom_panel(xmap, j, Scope::Row, left);
            grid.atom_panel(c, j, Scope::ColumnShared, right, false, true);
            detail::for_cells(grid, [&](std::size_t index, std::size_t ix, std::size_t iy, int a, int b, detail::Scratch& scratch) {
                const auto* weight = local_w[index];
                if (!weight || left.offsets[ix] == left.offsets[ix+1] || right.offsets[iy] == right.offsets[iy+1]) return;
                const int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b), q = ao.at(j);
                // X[u,p,q]^T W[u,v] writes [p,q,v] directly. The shared C panel is [s,q,v].
                scratch.first.resize(std::size_t(p) * q * v);
                gemm(true,false,p*q,v,u,left.values.data()+left.offsets[ix],weight->ptr(),scratch.first.data());
                detail::allocate(result[index], {ao.at(a),ao.at(b)});
                gemm(false,true,p,s,q*v,scratch.first.data(),right.values.data()+right.offsets[iy],result[index].ptr(),1);
            });
        }
    }

    // a0b0_a2b1: replace X[A,B] by H[A,B](p,nu,s) = W[A,B]^T X[A,B].
    auto h = detail::slots(grid);
    {
        std::size_t n = 0;
        for (int a : grid.row_atoms()) for (int b : grid.col_atoms()) {
            auto it = xmap.find({a,b});
            if (it != xmap.end()) h[n] = std::move(it->second);
            ++n;
        }
        xmap.clear();
    }
    detail::for_cells(grid, [&](std::size_t index,std::size_t,std::size_t,int a,int b,detail::Scratch& scratch) {
        auto& block = h[index];
        if (block.empty() || !local_w[index]) { block = Tile(); return; }
        const int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
        scratch.first.resize(std::size_t(v) * p * s);
        gemm(true,false,v,p*s,u,local_w[index]->ptr(),block.ptr(),scratch.first.data());
        block = Tile({ao.at(a),aux.at(b),ao.at(b)});
        detail::swap01(scratch.first.data(),block.ptr(),v,p,s);
    });

    // a0b0_a1b1: add sum_A C[A,I]*W[A,B]*G[A,B] into H[I,B] with the same (i,nu,s) axes.
    for (int a : grid.atoms()) {
        const auto cp = grid.panel(c, Atoms{a}, grid.row_atoms(), Scope::RowShared);
        const auto wp = grid.panel(w, Atoms{a}, grid.col_atoms(), Scope::Column);
        const auto gp = grid.panel(g, Atoms{a}, grid.col_atoms(), Scope::Column);
        const auto cs = detail::strip(cp,grid.row_atoms(),a,true);
        const auto ws = detail::strip(wp,grid.col_atoms(),a,true);
        const auto gs = detail::strip(gp,grid.col_atoms(),a,true);
        detail::for_cells(grid, [&](std::size_t index,std::size_t ix,std::size_t iy,int i,int b,detail::Scratch& scratch) {
            if (!cs[ix] || !ws[iy] || !gs[iy]) return;
            const int p = ao.at(a), n = ao.at(i), v = aux.at(b), s = ao.at(b);
            // scratch[p,i,nu] = C[mu,p,i]^T W[mu,nu].
            scratch.first.resize(std::size_t(p) * n * v);
            gemm(true,false,p*n,v,aux.at(a), cs[ix]->ptr(), ws[iy]->ptr(), scratch.first.data());
            detail::allocate(h[index], {ao.at(i),aux.at(b),ao.at(b)});
            gemm(true,false,n*v,s,p,scratch.first.data(),gs[iy]->ptr(), h[index].ptr(),1);
        });
    }
    return detail::release(grid, h);
}

inline void weight_y(const Grid& grid, const Sizes& ao, const Sizes& aux,
                     const std::vector<const Tile*>& local_w, Map& tmap) {
    detail::for_cells(grid, [&](std::size_t index,std::size_t,std::size_t,int a,int b,detail::Scratch& scratch) {
        auto it = tmap.find({a,b});
        if (it == tmap.end()) return;
        auto& block = it->second;
        if (!local_w[index]) { block = Tile(); return; }
        const int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
        scratch.first.resize(std::size_t(u) * s * p);
        gemm(false,false,u,s*p,v,local_w[index]->ptr(),block.ptr(),scratch.first.data());
        block = Tile({aux.at(a),ao.at(a),ao.at(b)});
        for (int mu = 0; mu < u; ++mu) for (int first = 0; first < p; ++first)
            for (int second = 0; second < s; ++second)
                block.ptr()[(std::size_t(mu) * p + first) * s + second] = scratch.first[(std::size_t(mu) * s + second) * p + first];
    });
    for (auto it = tmap.begin(); it != tmap.end();) {
        if (it->second.empty()) it = tmap.erase(it); else ++it;
    }
}

inline void contract(const Grid& grid, const Sizes& ao, const Sizes& aux,
                     const Map& c, const Map& w, const Map& g, Map& sigma) {
    detail::check_basis(grid, ao, aux);
    detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, w, ao, aux, 'W');
    detail::check_field(grid, g, ao, aux, 'G');
    auto result = detail::slots(grid);
    const auto local_w = local_weights(grid, w);
    {
        auto hmap = weight_x(grid, ao, aux, c, w, g, local_w, make_x(grid, ao, aux, c, g), result);
        // a0b0_a1b1 + a0b0_a2b1: their last contraction with C[B,J] is identical.
        for (int b : grid.atoms()) {
            const auto left = grid.panel(hmap,grid.row_atoms(),Atoms{b},Scope::Row);
            const auto right = grid.panel(c,Atoms{b},grid.col_atoms(),Scope::Column);
            const auto l = detail::strip(left,grid.row_atoms(),b,false);
            const auto r = detail::strip(right,grid.col_atoms(),b,true);
            detail::for_cells(grid, [&](std::size_t index,std::size_t ix,std::size_t iy,int i,int j,detail::Scratch&) {
                if (!l[ix] || !r[iy]) return;
                detail::allocate(result[index], {ao.at(i),ao.at(j)});
                gemm(false,false,ao.at(i),ao.at(j),aux.at(b)*ao.at(b),l[ix]->ptr(),r[iy]->ptr(),result[index].ptr(),1);
            });
        }
    }

    // a0b0_a1b2: Y[A,B](nu,s,p) -> T[A,B](mu,p,s), then sum_A C[A,I]^T T[A,B].
    auto tmap = make_y(grid, ao, aux, g, c);
    weight_y(grid, ao, aux, local_w, tmap);
    for (int a : grid.atoms()) {
        const auto left = grid.panel(c,Atoms{a},grid.row_atoms(),Scope::RowShared);
        const auto right = grid.panel(tmap,Atoms{a},grid.col_atoms(),Scope::Column);
        const auto l = detail::strip(left,grid.row_atoms(),a,true);
        const auto r = detail::strip(right,grid.col_atoms(),a,true);
        detail::for_cells(grid, [&](std::size_t index,std::size_t ix,std::size_t iy,int i,int b,detail::Scratch&) {
            if (!l[ix] || !r[iy]) return;
            detail::allocate(result[index], {ao.at(i),ao.at(b)});
            gemm(true,false,ao.at(i),ao.at(b),aux.at(a)*ao.at(a),l[ix]->ptr(),r[iy]->ptr(),result[index].ptr(),1);
        });
    }
    sigma = detail::release(grid, result);
}

} // namespace Pair2D
} // namespace gdla::contractions::detail

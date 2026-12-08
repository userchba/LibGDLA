#pragma once

#include "panels.hpp"
#include <cstdint>

namespace gdla::detail {

// One contracted panel tile: op(A)(outer,k) for the left operand or
// op(B)(k,outer) for the right one, stored at A(row,col).
struct PanelTile {
    int outer, row, col, rows, cols;
    bool transpose, conjugate;
};

// Hermitian mirrors read the stored tile. Triangular mirrors are absent.
template <class T>
PanelTile panel_tile(const Matrix<T> &a, char op, bool left, int k, int i, int inner,
                     const Matrix<T> &out) {
    int row = left ? i : k, col = left ? k : i;
    bool transpose = op != 'N', conjugate = op == 'C';
    if (transpose)
        std::swap(row, col);
    if (!a.stored_side(row, col) && a.structure() == Structure::Hermitian) {
        std::swap(row, col);
        transpose = !transpose;
        conjugate = !conjugate;
    }
    return {i, row, col, left ? out.physical_rows(i) : inner, left ? inner : out.physical_cols(i),
            transpose, conjugate};
}

// Real data needs no conjugation. Complex data negates its imaginary parts.
template <class T> void conjugate_values(ddla::DdlaHandle_t, T *, std::size_t) {}

template <class R>
void conjugate_values(ddla::DdlaHandle_t h, std::complex<R> *values, std::size_t count) {
    R *imaginary = reinterpret_cast<R *>(values) + 1;
    while (count) {
        const int n = static_cast<int>(std::min<std::size_t>(count, INT_MAX));
        ddla::scal<R>(h, n, R(-1), imaginary, 2);
        imaginary += 2 * std::size_t(n);
        count -= n;
    }
}

// Write one padded row-major panel tile. Allocates nothing.
template <class T> void pack_device_tile(const Matrix<T> &a, const PanelTile &tile, T *dst) {
    const bool dense = a.format() == Format::Dense;
    const int i = tile.row, j = tile.col;
    const int nr = a.rows().width(i), nc = a.cols().width(j);
    const int rows = tile.transpose ? nc : nr, cols = tile.transpose ? nr : nc;
    const int ld = dense ? a.leading_dimension() : a.physical_cols(j);
    const T *src = dense ? a.dense_data() + a.local_dense_offset(i, j) : a.tile_data(i, j);
    const auto h = a.grid().handle();
    if (tile.rows != rows || tile.cols != cols)
        ddla::DDLA_CHECK(ddla::ddlaMemset(h, dst, 0, std::size_t(tile.rows) * tile.cols * sizeof(T)));
    // Row-major destination is viewed as its column-major transpose by BLAS.
    const bool transpose = tile.transpose != dense;
    if (!transpose) {
        ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(h, dst, tile.cols * sizeof(T), src, ld * sizeof(T),
                                            cols * sizeof(T), rows));
        if (tile.conjugate)
            conjugate_values(h, dst, std::size_t(tile.rows) * tile.cols);
    } else {
        ddla::geam<T>(h, tile.conjugate ? 'C' : 'T', 'N', cols, rows, T(1), src, ld, T{}, nullptr, 1,
                      dst, tile.cols);
    }
}

// One bit per (panel, outer block) operand tile. Each rank marks its stored
// tiles, and a single bitwise OR gives every rank the complete schedule.
class PanelPresence {
public:
    template <class T>
    PanelPresence(const Matrix<T> &a, char op_a, const Matrix<T> &b, char op_b, int panels, int rows,
                  int cols)
        : rows_(rows), cols_(cols), right_(std::size_t(panels) * rows) {
        bits_.assign((right_ + std::size_t(panels) * cols) / 64 + 1, 0);
        mark(a, op_a, true);
        mark(b, op_b, false);
    }

    void reduce(MPI_Comm comm) {
        for (std::size_t first = 0; first < bits_.size();) {
            const int n = static_cast<int>(std::min<std::size_t>(bits_.size() - first, INT_MAX));
            MPI_Allreduce(MPI_IN_PLACE, bits_.data() + first, n, MPI_UINT64_T, MPI_BOR, comm);
            first += n;
        }
    }

    bool test(bool left, int k, int i) const {
        const auto bit = index(left, k, i);
        return (bits_[bit / 64] >> (bit % 64)) & 1u;
    }

private:
    int rows_, cols_;
    std::size_t right_;
    std::vector<std::uint64_t> bits_;

    std::size_t index(bool left, int k, int i) const {
        return (left ? 0 : right_) + std::size_t(k) * (left ? rows_ : cols_) + i;
    }

    // A stored tile at logical A(p,q) serves op(A)(i,k) or op(B)(k,i).
    template <class T> void mark(const Matrix<T> &m, char op, bool left) {
        const bool direct = left == (op == 'N');
        auto logical = [&](int p, int q) {
            const auto bit = index(left, direct ? q : p, direct ? p : q);
            bits_[bit / 64] |= std::uint64_t(1) << (bit % 64);
        };
        auto stored = [&](int r, int c) {
            logical(r, c);
            if (m.structure() == Structure::Hermitian && r != c)
                logical(c, r);
        };
        if (m.format() == Format::Dense) {
            const auto &g = m.grid();
            for (int r = g.myrow(); r < m.rows().blocks(); r += g.nrows())
                for (int c = g.mycol(); c < m.cols().blocks(); c += g.ncols())
                    stored(r, c);
        } else {
            m.for_each_local_tile(stored);
        }
    }
};

#if DDLA_HAS_GPU
// LibDDLA's distributed copy of one contiguous segment between two grid
// ranks, over the handle's MPI or CCL transport. Collective on the grid.
template <class T>
void send_device_packet(const Grid &g, int sr, int sc, int dr, int dc, T *packet, std::size_t count,
                        T *dummy) {
    const bool source = g.myrow() == sr && g.mycol() == sc;
    const bool dest = g.myrow() == dr && g.mycol() == dc;
    const auto h = g.handle();
    const int limit = INT_MAX / std::max(g.nrows(), g.ncols());
    while (count) {
        const int n = static_cast<int>(std::min<std::size_t>(count, limit));
        std::array<int, ddla::DDLA_DLEN_> a{}, c{};
        ddla::DDLA_CHECK(ddla::ddlaDescInit(a.data(), h, n, 1, n, 1, sr, sc));
        ddla::DDLA_CHECK(ddla::ddlaDescInit(c.data(), h, n, 1, n, 1, dr, dc));
        ddla::pgeadd<T>(h, 'N', 'N', n, 1, T(1), source ? packet : dummy, 1, 1, a.data(), T{}, dummy, 1,
                        1, c.data(), dest ? packet : dummy, 1, 1, c.data());
        if (source || dest)
            packet += n;
        count -= n;
    }
}

// Moves one operand's panel to the GPU ranks that consume it: process row
// outer%P_r for A, process column outer%P_c for B. Every rank derives the same
// layout from the presence bits, so no sizes travel at run time and all
// LibGDLA storage is sized before C changes. A tile owned outside its
// destination row (column) first moves within the owner's process column
// (row). Each member then broadcasts the tiles it holds to its row (column).
// LibDDLA sends the numerical payload between devices using the handle's
// GPU-aware MPI or CCL transport.
template <class T> class DeviceSide {
public:
    DeviceSide(const Matrix<T> &a, char op, bool left, const Matrix<T> &out,
               const PanelPresence &presence)
        : a_(a), out_(out), presence_(presence), op_(op), left_(left),
          groups_(left ? out.grid().nrows() : out.grid().ncols()),
          members_(left ? out.grid().ncols() : out.grid().nrows()),
          group_(left ? out.grid().myrow() : out.grid().mycol()),
          position_(left ? out.grid().mycol() : out.grid().myrow()),
          outer_(left ? out.rows().blocks() : out.cols().blocks()),
          device_(out.grid().handle()), dummy_(out.grid().handle()) {
        routes_.reserve(std::size_t(groups_) * members_ * groups_);
        present_.reserve(outer_);
        receivers_.reserve(outer_);
        tiles_.reserve(outer_);
        buckets_.reserve(std::size_t(members_) * groups_ + 1);
        cursor_.reserve(buckets_.capacity());
        outgoing_.reserve(std::size_t(groups_) + 1);
        out_cursor_.reserve(outgoing_.capacity());
    }

    // Describe panel k. Returns the arena elements this rank uses for it.
    std::size_t layout(int k, int inner) {
        present_.clear();
        receivers_.clear();
        buckets_.assign(std::size_t(members_) * groups_ + 1, 0);
        outgoing_.assign(std::size_t(groups_) + 1, 0);
        routes_.assign(std::size_t(groups_) * members_ * groups_, 0);
        for (int i = 0; i < outer_; ++i) {
            if (!presence_.test(left_, k, i))
                continue;
            const auto t = panel_tile(a_, op_, left_, k, i, inner, out_);
            present_.push_back(t);
            const auto r = route(t);
            // Device copies are collective, so each rank sizes every group's.
            if (!r.in_place)
                add(routes_[route_index(r.group, r.member, r.owner)], extent(t));
            if (r.group == group_) {
                receivers_.push_back(i);
                if (!r.in_place)
                    add(buckets_[bucket(r.member, r.owner) + 1], extent(t));
            } else if (r.mine) {
                add(outgoing_[r.group + 1], extent(t));
            }
        }
        prefix(buckets_);
        prefix(outgoing_);
        auto total = buckets_.back();
        add(total, outgoing_.back());
        return total;
    }

    // Outer indices this rank's process row (A) or column (B) consumes.
    const std::vector<int> &receivers() const { return receivers_; }
    const std::vector<std::pair<int, const T *>> &tiles() const { return tiles_; }

    void allocate(std::size_t elements) {
        if (elements > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("GPU panel exceeds addressable memory");
        device_.resize(elements);
        dummy_.resize(1);
    }

    // Pack this rank's tiles for the current layout.
    void pack() {
        tiles_.clear();
        cursor_.assign(buckets_.begin(), buckets_.end());
        out_cursor_.assign(outgoing_.begin(), outgoing_.end());
        T *base = device_.data();
        const auto panel = buckets_.back();
        for (const auto &t : present_) {
            const auto r = route(t);
            if (r.group == group_) {
                if (r.in_place) {
                    tiles_.emplace_back(t.outer, a_.tile_data(t.row, t.col));
                    continue;
                }
                auto &offset = cursor_[bucket(r.member, r.owner)];
                T *dst = base + offset;
                offset += extent(t);
                if (r.mine)
                    pack_device_tile(a_, t, dst);
                tiles_.emplace_back(t.outer, dst);
            } else if (r.mine) {
                auto &offset = out_cursor_[r.group];
                pack_device_tile(a_, t, base + panel + offset);
                offset += extent(t);
            }
        }
    }

    // Queue the first hop and fan-out in a rank-independent order.
    // The numerical payload lands directly in the device arena.
    void exchange() {
        const auto &g = out_.grid();
        T *base = device_.data(), *dummy = dummy_.data();
        const auto panel = buckets_.back();
        auto local = [&](int group, int member, std::size_t offset) {
            return group == group_ && member == position_ ? base + offset : dummy;
        };
        for (int target = 0; target < groups_; ++target)
            for (int member = 0; member < members_; ++member)
                for (int owner = 0; owner < groups_; ++owner) {
                    const auto n = routes_[route_index(target, member, owner)];
                    if (owner == target || !n)
                        continue;
                    const auto [sr, sc] = coords(owner, member);
                    const auto [dr, dc] = coords(target, member);
                    T *p = local(owner, member, panel + outgoing_[target]);
                    if (p == dummy)
                        p = local(target, member, buckets_[bucket(member, owner)]);
                    send_device_packet(g, sr, sc, dr, dc, p, n, dummy);
                }
        for (int target = 0; target < groups_; ++target)
            for (int member = 0; member < members_; ++member) {
                std::size_t n = 0;
                for (int owner = 0; owner < groups_; ++owner)
                    n += routes_[route_index(target, member, owner)];
                if (!n)
                    continue;
                const auto [sr, sc] = coords(target, member);
                for (int q = 0; q < members_; ++q) {
                    if (q == member)
                        continue;
                    const auto [dr, dc] = coords(target, q);
                    T *p = target == group_ && (member == position_ || q == position_)
                               ? base + buckets_[bucket(member, 0)]
                               : dummy;
                    send_device_packet(g, sr, sc, dr, dc, p, n, dummy);
                }
            }
    }

private:
    struct Route {
        int group, owner, member;
        bool mine, in_place;
    };

    const Matrix<T> &a_;
    const Matrix<T> &out_;
    const PanelPresence &presence_;
    char op_;
    bool left_;
    int groups_, members_, group_, position_, outer_;
    std::vector<PanelTile> present_;
    std::vector<int> receivers_;
    std::vector<std::pair<int, const T *>> tiles_;
    // Panel buckets are ordered by broadcasting member, then owner group, so
    // each broadcast and each first-hop message is contiguous.
    std::vector<std::size_t> buckets_, cursor_, outgoing_, out_cursor_;
    // Device copies: elements of (destination group, member, owner group).
    std::vector<std::size_t> routes_;
    ddla::vector<T> device_, dummy_;

    std::size_t route_index(int group, int member, int owner) const {
        return (std::size_t(group) * members_ + member) * groups_ + owner;
    }
    // Rank (group, member) in grid coordinates.
    std::pair<int, int> coords(int group, int member) const {
        return left_ ? std::make_pair(group, member) : std::make_pair(member, group);
    }

    std::size_t bucket(int member, int owner) const {
        return std::size_t(member) * groups_ + owner;
    }
    static std::size_t extent(const PanelTile &t) { return std::size_t(t.rows) * t.cols; }
    static void add(std::size_t &sum, std::size_t value) {
        if (value > std::numeric_limits<std::size_t>::max() - sum)
            throw std::length_error("GPU panel exceeds addressable memory");
        sum += value;
    }
    static void prefix(std::vector<std::size_t> &v) {
        for (std::size_t i = 1; i < v.size(); ++i)
            add(v[i], v[i - 1]);
    }
    Route route(const PanelTile &t) const {
        const auto &g = out_.grid();
        const int sr = t.row % g.nrows(), sc = t.col % g.ncols();
        Route r{t.outer % groups_, left_ ? sr : sc, left_ ? sc : sr,
                sr == g.myrow() && sc == g.mycol(), false};
        // A sole consumer that owns the unchanged tile passes it to GEMM directly.
        r.in_place = members_ == 1 && r.owner == r.group && a_.format() != Format::Dense &&
                     !t.transpose && !t.conjugate && t.rows == a_.physical_rows(t.row) &&
                     t.cols == a_.physical_cols(t.col);
        return r;
    }
};
#endif

} // namespace gdla::detail

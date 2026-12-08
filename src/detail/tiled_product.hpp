#pragma once

#include "device_panel.hpp"
#include "output_triangle.hpp"
#include "kernels.hpp"
#include <optional>
#include <set>

namespace gdla::detail {

template <class T, class F>
void selected_spans(Matrix<T> &c, int i, int j, OutputTriangle tri, F visit) {
    const bool dense = c.format() == Format::Dense;
    const int m = c.rows().width(i), n = c.cols().width(j);
    const int ld = dense ? c.leading_dimension() : c.physical_cols(j);
    T *base = dense ? c.dense_data() + c.local_dense_offset(i, j) : c.tile_data(i, j);
    for (int line = 0; line < (dense ? n : m); ++line) {
        int first = 0, end = dense ? m : n;
        if (tri.selected()) {
            const int delta = dense ? c.cols().offset(j) + line - c.rows().offset(i)
                                    : c.rows().offset(i) + line - c.cols().offset(j);
            if ((tri.flag() == 'U') == dense)
                end = std::min(end, delta + 1);
            else
                first = std::max(first, delta);
        }
        if (first < end)
            visit(base + std::size_t(line) * ld + first, end - first, dense ? first : line,
                  dense ? line : first);
    }
}

// A zero beta overwrites without reading the old values.
template <class T> void scale_output(Matrix<T> &c, int i, int j, OutputTriangle tri, T beta) {
    if (beta == T(1))
        return;
    const auto h = c.grid().handle();
    if (tri.covers(c.rows(), c.cols(), i, j)) {
        if (c.format() != Format::Dense) {
            // A row-major tile is a column-major physical_cols x physical_rows block.
            const int ld = c.physical_cols(j), rows = c.physical_rows(i);
            if (beta == T{})
                ddla::DDLA_CHECK(ddla::ddlaMemset(h, c.tile_data(i, j), 0, std::size_t(ld) * rows * sizeof(T)));
            else
                ddla::scal<T>(h, ld, rows, beta, c.tile_data(i, j), ld);
            return;
        }
        if (c.on_device() && beta != T{}) {
            ddla::scal<T>(h, c.rows().width(i), c.cols().width(j), beta,
                          c.dense_data() + c.local_dense_offset(i, j), c.leading_dimension());
            return;
        }
    }
    selected_spans(c, i, j, tri, [&](T *p, int n, int, int) {
        if (beta == T{})
            ddla::DDLA_CHECK(ddla::ddlaMemset(h, p, 0, n * sizeof(T)));
        else
            ddla::scal(h, n, beta, p, 1);
    });
}

template <class T> void scale_local(Matrix<T> &c, OutputTriangle tri, T beta) {
    if (beta == T(1))
        return;
    const auto &g = c.grid();
    if (c.format() != Format::Dense) {
        c.for_each_local_tile([&](int i, int j) { scale_output(c, i, j, tri, beta); });
    } else if (!tri.selected()) {
        const int lr = c.local_dense_rows();
        const int lc = c.local_dense_cols();
        if (lr && lc && beta == T{})
            ddla::DDLA_CHECK(ddla::ddlaMemset(g.handle(), c.dense_data(), 0, c.dense_size() * sizeof(T)));
        else if (lr && lc)
            ddla::scal<T>(g.handle(), lr, lc, beta, c.dense_data(), c.leading_dimension());
    } else {
        for (int i = g.myrow(); i < c.rows().blocks(); i += g.nrows())
            for (int j = g.mycol(); j < c.cols().blocks(); j += g.ncols())
                scale_output(c, i, j, tri, beta);
    }
}

// One panel's products. A covered Dense block is updated in place in column-
// major order. Other blocks crossing the selected triangle accumulate through
// a zeroed row-major partial that add_partials copies into C.
template <class T, class Lhs, class Rhs, class Tile, class Partial>
void panel_products(Matrix<T> &c, OutputTriangle tri, int width, const Lhs &lhs, const Rhs &rhs,
                    std::vector<Product<T>> &tiles, std::vector<Product<T>> &blocks, Tile tile,
                    Partial partial) {
    const bool dense = c.format() == Format::Dense;
    const int ld = dense ? c.leading_dimension() : 0;
    for (const auto &[i, l] : lhs)
        for (const auto &[j, r] : rhs) {
            if (!tri.touches(c.rows(), c.cols(), i, j))
                continue;
            const int m = c.physical_rows(i), n = c.physical_cols(j);
            const bool covered = tri.covers(c.rows(), c.cols(), i, j);
            if (dense && covered) {
                blocks.push_back({c.rows().width(i), c.cols().width(j), width, l, r,
                                  c.dense_data() + c.local_dense_offset(i, j), n, ld});
                continue;
            }
            T *target = dense ? nullptr : tile(i, j);
            if (dense || !covered)
                target = partial(i, j, std::size_t(m) * n);
            tiles.push_back({m, n, width, l, r, target});
        }
}

template <class T> struct Pending {
    int i, j;
    const T *values;
};

template <class T>
void add_partials(Matrix<T> &c, OutputTriangle tri, const std::vector<Pending<T>> &partials) {
    const auto h = c.grid().handle();
    for (const auto &p : partials) {
        const int ld = c.physical_cols(p.j);
        selected_spans(c, p.i, p.j, tri, [&](T *dst, int count, int row, int col) {
            ddla::axpy(h, count, T(1), p.values + std::size_t(row) * ld + col,
                       c.format() == Format::Dense ? ld : 1, dst, 1);
        });
    }
}

// Release blocks with no contribution after a zero beta, complete Hermitian
// diagonals and restore zero padding.
template <class T> void finish_output(Matrix<T> &c, const std::vector<std::pair<int, int>> &discard) {
    const auto h = c.grid().handle();
    for (const auto &[i, j] : discard)
        MatrixAccess<T>::erase(c, i, j);
    if (c.format() != Format::Dense)
        c.for_each_local_tile([&](int i, int j) {
            T *tile = c.tile_data(i, j);
            const int m = c.rows().width(i), n = c.cols().width(j), ld = c.physical_cols(j);
            if (c.structure() == Structure::Hermitian && i == j)
                ddla::herm_complete(h, c.uplo() == Uplo::Upper ? 'L' : 'U', m, tile, ld);
            if (n < ld)
                for (int row = 0; row < m; ++row)
                    ddla::DDLA_CHECK(ddla::ddlaMemset(h, tile + std::size_t(row) * ld + n, 0,
                                                      (ld - n) * sizeof(T)));
            if (m < c.physical_rows(i))
                ddla::DDLA_CHECK(ddla::ddlaMemset(h, tile + std::size_t(m) * ld, 0,
                                                  std::size_t(c.physical_rows(i) - m) * ld * sizeof(T)));
        });
    ddla::DDLA_CHECK(ddla::ddlaSynchronize(h));
}

template <class T> int panel_width(const Matrix<T> &a, char oa, const Matrix<T> &b, char ob, int k) {
    const auto &inner = oa == 'N' ? a.cols() : a.rows();
    if (a.partition() == Partition::Fixed)
        return inner.fixed_size();
    if (b.partition() == Partition::Fixed)
        return (ob == 'N' ? b.rows() : b.cols()).fixed_size();
    return inner.width(k);
}

// CPU handles only: host pointer arrays.
template <class T> void host_column_major(ddla::DdlaHandle_t h, std::vector<Product<T>> &blocks, T alpha) {
    std::vector<const T *> a, b;
    std::vector<T *> c;
    column_major_groups(blocks, [&](std::size_t first, std::size_t last) {
        a.clear();
        b.clear();
        c.clear();
        for (auto i = first; i < last; ++i) {
            a.push_back(blocks[i].a);
            b.push_back(blocks[i].b);
            c.push_back(blocks[i].c);
        }
        const auto &p = blocks[first];
        ddla::gemmBatched<T>(h, 'T', 'T', p.m, p.n, p.k, alpha, a.data(), p.k, b.data(), p.ldb, T(1),
                             c.data(), p.ldc, static_cast<int>(last - first));
    });
}

// Host panel routing keeps the recoverable allocation contract through the
// caller's rollback copy: an exception here can follow a partial update.
template <class T>
void host_product(char oa, char ob, T alpha, const Matrix<T> &a, const Matrix<T> &b, T beta,
                  Matrix<T> &c, OutputTriangle tri) {
    const auto &g = c.grid();
    const auto h = g.handle();
    const auto &inner = oa == 'N' ? a.cols() : a.rows();
    const bool active = alpha != T{} && c.rows().size() && c.cols().size() && inner.size();
    std::set<std::pair<int, int>> discard;
    collective_try(g, [&] {
        if (c.format() != Format::Dense && beta == T{})
            c.for_each_local_tile([&](int i, int j) {
                if (c.structure() != Structure::General || tri.covers(c.rows(), c.cols(), i, j))
                    discard.emplace(i, j);
            });
        scale_local(c, tri, beta);
    });
    if (active) {
        std::optional<PanelIndices> left_index, right_index;
        collective_try(g, [&] {
            left_index.emplace(a, oa, true);
            right_index.emplace(b, ob, false);
        });
        PanelGrid routing(g);
        BatchKernel<T> kernel(h);
        for (int k = 0; k < inner.blocks(); ++k) {
            const int width = panel_width(a, oa, b, ob, k);
            auto host_left = operand_panel(routing, a, *left_index, oa, true, k, width, c);
            auto host_right = operand_panel(routing, b, *right_index, ob, false, k, width, c);
            collective_try(g, [&] {
                std::vector<std::pair<int, const T *>> lhs, rhs;
                for (const auto &[i, t] : host_left)
                    lhs.emplace_back(i, t.ptr());
                for (const auto &[j, t] : host_right)
                    rhs.emplace_back(j, t.ptr());
                std::vector<ddla::vector<T>> storage;
                std::vector<Pending<T>> partials;
                std::vector<Product<T>> tiles, blocks;
                panel_products(
                    c, tri, width, lhs, rhs, tiles, blocks,
                    [&](int i, int j) {
                        discard.erase({i, j});
                        return c.allocate_tile(i, j);
                    },
                    [&](int i, int j, std::size_t count) {
                        T *p = storage.emplace_back(h, count).data();
                        ddla::DDLA_CHECK(ddla::ddlaMemset(h, p, 0, count * sizeof(T)));
                        partials.push_back({i, j, p});
                        return p;
                    });
                kernel.accumulate(tiles, alpha);
                host_column_major(h, blocks, alpha);
                add_partials(c, tri, partials);
            });
        }
    }
    collective_try(g, [&] { finish_output(c, {discard.begin(), discard.end()}); });
}

#if DDLA_HAS_GPU
// Device pointer and dimension arrays, sized once per product. The host
// arrays alternate between two slots; each slot waits for its last upload
// before it is rewritten, so the panel loop needs no full synchronization.
template <class T> class DeviceBatches {
public:
    explicit DeviceBatches(ddla::DdlaHandle_t h) : h_(h), pointers_(h), dims_(h) {}
    DeviceBatches(const DeviceBatches &) = delete;
    DeviceBatches &operator=(const DeviceBatches &) = delete;
    ~DeviceBatches() {
        for (auto event : events_)
            if (event)
                (void)ddla::ddlaEventDestroy(h_, event);
    }

    void reserve(std::size_t jobs) {
        if (jobs > std::size_t(INT_MAX) / 3)
            throw std::length_error("GPU panel has too many tile products");
        for (int slot = 0; slot < 2; ++slot) {
            host_pointers_[slot].reserve(3 * jobs);
            host_dims_[slot].reserve(3 * jobs);
            ddla::DDLA_CHECK(ddla::ddlaEventCreate(h_, &events_[slot]));
        }
        pointers_.resize(3 * jobs);
        dims_.resize(3 * jobs);
    }

    // Row-major tiles: one batched or variable-size call, with column-major
    // C^T = B^T A^T. Column-major Dense blocks: one batched call per shape.
    void run(const std::vector<Product<T>> &tiles, std::vector<Product<T>> &blocks, T alpha) {
        auto &host_pointers = host_pointers_[slot_];
        auto &host_dims = host_dims_[slot_];
        if (recorded_[slot_])
            ddla::DDLA_CHECK(ddla::ddlaEventSynchronize(h_, events_[slot_]));
        recorded_[slot_] = false;
        host_pointers.clear();
        host_dims.clear();
        const int count = static_cast<int>(tiles.size());
        bool uniform = true;
        for (const auto &p : tiles)
            uniform = uniform && p.m == tiles[0].m && p.n == tiles[0].n && p.k == tiles[0].k;
        for (const auto &p : tiles)
            host_pointers.push_back(const_cast<T *>(p.b));
        for (const auto &p : tiles)
            host_pointers.push_back(const_cast<T *>(p.a));
        for (const auto &p : tiles)
            host_pointers.push_back(p.c);
        if (!uniform) {
            for (const auto &p : tiles)
                host_dims.push_back(p.n);
            for (const auto &p : tiles)
                host_dims.push_back(p.m);
            for (const auto &p : tiles)
                host_dims.push_back(p.k);
        }
        column_major_groups(blocks, [&](std::size_t first, std::size_t last) {
            for (auto i = first; i < last; ++i)
                host_pointers.push_back(const_cast<T *>(blocks[i].a));
            for (auto i = first; i < last; ++i)
                host_pointers.push_back(const_cast<T *>(blocks[i].b));
            for (auto i = first; i < last; ++i)
                host_pointers.push_back(blocks[i].c);
        });
        if (host_pointers.empty())
            return;
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(h_, pointers_.data(), host_pointers.data(),
                                          host_pointers.size() * sizeof(T *)));
        if (!host_dims.empty())
            ddla::DDLA_CHECK(
                ddla::ddlaMemcpy(h_, dims_.data(), host_dims.data(), host_dims.size() * sizeof(int)));
        ddla::DDLA_CHECK(ddla::ddlaEventRecord(h_, events_[slot_]));
        recorded_[slot_] = true;
        slot_ ^= 1;
        T **next = pointers_.data();
        if (count) {
            T **b = next, **a = b + count, **c = a + count;
            const auto &p = tiles[0];
            if (uniform) {
                ddla::gemmBatched<T>(h_, 'N', 'N', p.n, p.m, p.k, alpha, b, p.n, a, p.k, T(1), c, p.n,
                                     count);
            } else {
                int *m = dims_.data(), *n = m + count, *k = n + count;
                ddla::gemmVbatched<T>(h_, 'N', 'N', m, n, k, alpha, b, m, a, k, T(1), c, m, count);
            }
            next += 3 * std::size_t(count);
        }
        std::size_t first = 0;
        while (first < blocks.size()) {
            std::size_t last = first + 1;
            const auto &p = blocks[first];
            while (last < blocks.size() && blocks[last].m == p.m && blocks[last].n == p.n &&
                   blocks[last].k == p.k && blocks[last].ldb == p.ldb && blocks[last].ldc == p.ldc &&
                   last - first < INT_MAX)
                ++last;
            const int group = static_cast<int>(last - first);
            T **a = next, **b = a + group, **c = b + group;
            ddla::gemmBatched<T>(h_, 'T', 'T', p.m, p.n, p.k, alpha, a, p.k, b, p.ldb, T(1), c, p.ldc,
                                 group);
            next += 3 * std::size_t(group);
            first = last;
        }
    }

private:
    ddla::DdlaHandle_t h_;
    std::array<std::vector<T *>, 2> host_pointers_;
    std::array<std::vector<int>, 2> host_dims_;
    std::array<ddla::ddlaEvent_t, 2> events_{};
    std::array<bool, 2> recorded_{};
    int slot_ = 0;
    ddla::vector<T *> pointers_;
    ddla::vector<int> dims_;
};

// LibGDLA allocates panel arenas, pointer arrays, partial sums and C fill-in
// before C changes. All ranks agree on the allocation outcome. An
// allocation failure therefore leaves C as it was. A device fault during the
// panel loop leaves C unspecified.
template <class T>
void device_product(char oa, char ob, T alpha, const Matrix<T> &a, const Matrix<T> &b, T beta,
                    Matrix<T> &c, OutputTriangle tri) {
    const auto &g = c.grid();
    const auto h = g.handle();
    const int panels = (oa == 'N' ? a.cols() : a.rows()).blocks();
    const bool dense = c.format() == Format::Dense;
    std::optional<PanelPresence> presence;
    collective_try(g, [&] {
        presence.emplace(a, oa, b, ob, panels, c.rows().blocks(), c.cols().blocks());
    });
    presence->reduce(g.comm());
    std::optional<DeviceSide<T>> left, right;
    DeviceBatches<T> batches(h);
    ddla::vector<T> partial(h);
    std::vector<Product<T>> tiles, blocks;
    std::vector<Pending<T>> pending;
    std::vector<std::pair<int, int>> created, discard;
    auto prepare = [&] {
        left.emplace(a, oa, true, c, *presence);
        right.emplace(b, ob, false, c, *presence);
        // Local output blocks are (myrow + P_r i', mycol + P_c j').
        const int rows = std::max(0, (c.rows().blocks() - g.myrow() + g.nrows() - 1) / g.nrows());
        const int cols = std::max(0, (c.cols().blocks() - g.mycol() + g.ncols() - 1) / g.ncols());
        std::vector<char> needed(dense ? 0 : std::size_t(rows) * cols);
        std::size_t left_size = 0, right_size = 0;
        std::size_t jobs = 0, partial_size = 0;
        for (int k = 0; k < panels; ++k) {
            const int width = panel_width(a, oa, b, ob, k);
            left_size = std::max(left_size, left->layout(k, width));
            right_size = std::max(right_size, right->layout(k, width));
            const auto &lhs = left->receivers();
            const auto &rhs = right->receivers();
            jobs = std::max(jobs, lhs.size() * rhs.size());
            if (dense && !tri.selected())
                continue;
            std::size_t sum = 0;
            for (int i : lhs)
                for (int j : rhs) {
                    if (!tri.touches(c.rows(), c.cols(), i, j))
                        continue;
                    if (!dense)
                        needed[std::size_t(i / g.nrows()) * cols + j / g.ncols()] = 1;
                    if (!tri.covers(c.rows(), c.cols(), i, j))
                        sum += std::size_t(c.physical_rows(i)) * c.physical_cols(j);
                }
            partial_size = std::max(partial_size, sum);
        }
        if (!dense) {
            auto use = [&](int i, int j) {
                return needed[std::size_t(i / g.nrows()) * cols + j / g.ncols()] != 0;
            };
            if (beta == T{})
                c.for_each_local_tile([&](int i, int j) {
                    if ((c.structure() != Structure::General || tri.covers(c.rows(), c.cols(), i, j)) &&
                        !use(i, j))
                        discard.emplace_back(i, j);
                });
            created.reserve(std::count(needed.begin(), needed.end(), char(1)));
            for (int i = g.myrow(); i < c.rows().blocks(); i += g.nrows())
                for (int j = g.mycol(); j < c.cols().blocks(); j += g.ncols())
                    if (use(i, j) && !c.has_local(i, j)) {
                        c.allocate_tile(i, j);
                        created.emplace_back(i, j);
                    }
        }
        left->allocate(left_size);
        right->allocate(right_size);
        batches.reserve(jobs);
        tiles.reserve(jobs);
        blocks.reserve(jobs);
        pending.reserve(jobs);
        partial.resize(partial_size);
    };
    try {
        collective_try(g, prepare);
    } catch (...) {
        for (const auto &[i, j] : created)
            MatrixAccess<T>::erase(c, i, j);
        throw;
    }

    collective_try(g, [&] { scale_local(c, tri, beta); });
    int width = 0;
    auto finish = [&] {
        tiles.clear();
        blocks.clear();
        pending.clear();
        std::size_t used = 0;
        panel_products(
            c, tri, width, left->tiles(), right->tiles(), tiles, blocks,
            [&](int i, int j) { return c.tile_data(i, j); },
            [&](int i, int j, std::size_t count) {
                T *p = partial.data() + used;
                used += count;
                pending.push_back({i, j, p});
                return p;
            });
        if (used)
            ddla::DDLA_CHECK(ddla::ddlaMemset(h, partial.data(), 0, used * sizeof(T)));
        batches.run(tiles, blocks, alpha);
        add_partials(c, tri, pending);
    };
    // One agreement per panel: it covers the previous panel's products and
    // this panel's packing, and precedes the panel's communication. LibDDLA
    // orders the device transfers and products on the handle's queue.
    for (int k = 0; k <= panels; ++k) {
        collective_try(g, [&] {
            if (k)
                finish();
            if (k < panels) {
                width = panel_width(a, oa, b, ob, k);
                left->layout(k, width);
                right->layout(k, width);
                left->pack();
                right->pack();
            }
            if (k == panels)
                ddla::DDLA_CHECK(ddla::ddlaSynchronize(h));
        });
        if (k < panels) {
            left->exchange();
            right->exchange();
        }
    }
    collective_try(g, [&] { finish_output(c, discard); });
}
#endif

template <class T>
void tiled_product(char oa, char ob, T alpha, const Matrix<T> &a, const Matrix<T> &b, T beta,
                   Matrix<T> &c, OutputTriangle tri) {
    const auto &inner = oa == 'N' ? a.cols() : a.rows();
    const bool active = alpha != T{} && c.rows().size() && c.cols().size() && inner.size();
    if (!active && beta == T(1))
        return;
#if DDLA_HAS_GPU
    if (active && c.on_device()) {
        device_product(oa, ob, alpha, a, b, beta, c, tri);
        return;
    }
#endif
    host_product(oa, ob, alpha, a, b, beta, c, tri);
}
} // namespace gdla::detail

#pragma once

#include <gdla/matrix.hpp>
#include <climits>
#include <cstdint>
#include <cstring>
#include <exception>

namespace gdla::detail {

// Local allocations and preparation can fail on a subset of ranks. Agree
// before entering the next MPI phase so all callers can catch and recover.
template<class F>
void collective_try(const Grid& grid, F&& f) {
    std::exception_ptr error;
    try { f(); } catch (...) { error = std::current_exception(); }
    int failed = error ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, grid.comm());
    if (error) std::rethrow_exception(error);
    if (failed) throw std::runtime_error("LibGDLA operation failed on another MPI rank");
}

// Put each available operand tile on the correct process row (A) or column
// (B), then share only within that subgroup. The first hop is necessary for
// transposed and Hermitian tiles on rectangular grids.
class PanelGrid {
public:
    explicit PanelGrid(const Grid& grid) : grid_(grid) {
        MPI_Comm_dup(grid.comm(), &work_);
        MPI_Comm_split(work_, grid.myrow(), grid.mycol(), &row_);
        MPI_Comm_split(work_, grid.mycol(), grid.myrow(), &col_);
    }
    PanelGrid(const PanelGrid&) = delete;
    PanelGrid& operator=(const PanelGrid&) = delete;
    ~PanelGrid() {
        MPI_Comm_free(&col_);
        MPI_Comm_free(&row_);
        MPI_Comm_free(&work_);
    }

    using Bytes = std::vector<unsigned char>;
    using Mail = std::vector<Bytes>;

    // Packet sizes and offsets are independent of MPI's int count limit.
    template<class Pack, class Read>
    void share(bool left, Pack pack, Read read) const {
        const int peers = grid_.size(), self = grid_.rank();
        const int ranks = left ? grid_.ncols() : grid_.nrows();
        const int local = left ? grid_.mycol() : grid_.myrow();
        MPI_Comm sub = left ? row_ : col_;
        Mail mail;
        std::vector<unsigned long long> sent, received, subgroup_sizes;
        collective_try(grid_, [&] {
            mail.resize(peers);
            sent.resize(peers);
            received.resize(peers);
            subgroup_sizes.resize(ranks);
            pack(mail);
            for (int p = 0; p < peers; ++p) sent[p] = mail[p].size();
        });
        MPI_Alltoall(sent.data(), 1, MPI_UNSIGNED_LONG_LONG, received.data(), 1,
                     MPI_UNSIGNED_LONG_LONG, work_);

        Bytes panel, incoming;
        std::vector<std::size_t> offsets;
        std::vector<MPI_Request> requests;
        collective_try(grid_, [&] {
            offsets.resize(static_cast<std::size_t>(peers) + 1);
            std::size_t request_count = 0;
            for (int p = 0; p < peers; ++p) {
                if (received[p] > panel.max_size() - offsets[p])
                    throw std::length_error("MPI panel exceeds addressable storage");
                offsets[p+1] = offsets[p] + received[p];
                if (p == self) continue;
                for (const auto bytes : {received[p], sent[p]}) {
                    const auto chunks_needed = bytes / INT_MAX + (bytes % INT_MAX != 0);
                    if (chunks_needed > requests.max_size() - request_count)
                        throw std::length_error("MPI panel requires too many requests");
                    request_count += chunks_needed;
                }
            }
            requests.resize(request_count);
            panel.resize(offsets.back());
        });
        const unsigned long long panel_size = panel.size();
        MPI_Allgather(&panel_size, 1, MPI_UNSIGNED_LONG_LONG, subgroup_sizes.data(), 1,
                      MPI_UNSIGNED_LONG_LONG, sub);
        collective_try(grid_, [&] {
            unsigned long long largest_remote = 0;
            for (int p = 0; p < ranks; ++p)
                if (p != local) largest_remote = std::max(largest_remote, subgroup_sizes[p]);
            incoming.reserve(static_cast<std::size_t>(largest_remote));
        });

        // No allocation or user callback until every request has completed.
        std::size_t next_request = 0;
        for (int p = 0; p < peers; ++p) {
            if (received[p] == 0) continue;
            if (p == self) {
                std::memcpy(panel.data() + offsets[p], mail[p].data(), mail[p].size());
                continue;
            }
            chunks(received[p], [&](std::size_t start, int count) {
                MPI_Irecv(panel.data() + offsets[p] + start, count, MPI_BYTE, p, 0,
                          work_, &requests[next_request++]);
            });
        }
        for (int p = 0; p < peers; ++p) {
            if (p == self) continue;
            chunks(sent[p], [&](std::size_t start, int count) {
                MPI_Isend(mail[p].data() + start, count, MPI_BYTE, p, 0, work_,
                          &requests[next_request++]);
            });
        }
        chunks(requests.size(), [&](std::size_t start, int count) {
            MPI_Waitall(count, requests.data() + start, MPI_STATUSES_IGNORE);
        });

        // A decoder may allocate and fail. Finish the agreed broadcasts on
        // every subgroup before reporting that rank's first exception.
        std::exception_ptr decode_error;
        for (int root = 0; root < ranks; ++root) {
            const auto bytes = static_cast<std::size_t>(subgroup_sizes[root]);
            if (!bytes) continue;
            Bytes& payload = root == local ? panel : incoming;
            if (root != local) payload.resize(bytes);  // capacity agreed above
            chunks(bytes, [&](std::size_t start, int count) {
                MPI_Bcast(payload.data() + start, count, MPI_BYTE, root, sub);
            });
            if (!decode_error) {
                try { read(payload); } catch (...) { decode_error = std::current_exception(); }
            }
        }
        collective_try(grid_, [&] {
            if (decode_error) std::rethrow_exception(decode_error);
        });
    }

private:
    template<class Func>
    static void chunks(std::size_t size, Func f) {
        for (std::size_t offset = 0; offset < size;) {
            const auto count = static_cast<int>(std::min<std::size_t>(size - offset, INT_MAX));
            f(offset, count);
            offset += count;
        }
    }
    Grid grid_;
    MPI_Comm work_, row_, col_;
};

template<class T>
using Panel = std::vector<std::pair<int, RI::Tensor<T>>>;

// Index locally present sparse tiles once in the execution order. A Hermitian
// off-diagonal tile participates in two panels but retains one physical owner.
class PanelIndices {
public:
    template<class T>
    PanelIndices(const Matrix<T>& matrix, char op, bool left) {
        if (matrix.format() == Format::Dense) return;
        const bool contract_columns = left == (op == 'N');
        auto add = [&](int row, int col) {
            const int k = contract_columns ? col : row;
            sparse_[k].push_back(contract_columns ? row : col);
        };
        for (const auto& entry : matrix.local_tiles()) {
            const int row = matrix.rows().ordinal(entry.first.first);
            const int col = matrix.cols().ordinal(entry.first.second);
            add(row, col);
            if (matrix.structure() == Structure::Hermitian && row != col) add(col, row);
        }
    }

    template<class Func>
    void visit(int k, int outer_blocks, bool dense, Func f) const {
        if (dense) {
            for (int i = 0; i < outer_blocks; ++i) f(i);
        } else {
            const auto it = sparse_.find(k);
            if (it != sparse_.end())
                for (int i : it->second) f(i);
        }
    }

private:
    std::map<int, std::vector<int>> sparse_;
};

template<class T, class Indices>
Panel<T> operand_panel(const PanelGrid& routing, const Matrix<T>& operand,
                       const Indices& indices, char op, bool left, int k, int inner,
                       const Matrix<T>& output) {
    const auto& grid = operand.grid();
    const auto& outer = left ? output.rows() : output.cols();
    auto shape = [&](int i) {
        return left ? std::make_pair(output.physical_rows(i), inner)
                    : std::make_pair(inner, output.physical_cols(i));
    };
    const bool dense = operand.format() == Format::Dense;
    auto pack_one = [&](PanelGrid::Mail& mail, int i) {
        int row = left ? i : k, col = left ? k : i;
        bool transpose = op != 'N', conjugate = op == 'C';
        if (transpose) std::swap(row, col);
        if (!operand.stored_side(row,col)) {
            if (operand.structure() == Structure::Triangular) return;
            std::swap(row, col);
            transpose = !transpose;
            conjugate = !conjugate;
        }
        if (!operand.has_local(row,col)) return;
        // Sparse RI tensor copies borrow the payload; this path only reads it.
        const auto tile = dense ? operand.local_tile(row,col) :
            operand.local_tiles().at({operand.rows().id(row), operand.cols().id(col)});
        const int nr = operand.rows().width(row), nc = operand.cols().width(col);
        const auto [m,n] = shape(i);
        auto packed = make_tile<T>(m,n);
        for (int r = 0; r < nr; ++r)
            for (int c = 0; c < nc; ++c) {
                const T x = tile(r,c);
                packed(transpose ? c : r, transpose ? r : c) =
                    conjugate ? conjugate_tile_value(x) : x;
            }
        const int dest = left ? grid.rank_at(i % grid.nrows(), grid.mycol())
                              : grid.rank_at(grid.myrow(), i % grid.ncols());
        auto& packet = mail[dest];
        const auto offset = packet.size();
        const auto bytes = packed.data->size() * sizeof(T);
        if (bytes > packet.max_size() - sizeof(i) ||
            offset > packet.max_size() - sizeof(i) - bytes)
            throw std::length_error("MPI tile packet exceeds addressable storage");
        packet.resize(offset + sizeof(i) + bytes);
        std::memcpy(packet.data() + offset, &i, sizeof(i));
        std::memcpy(packet.data() + offset + sizeof(i), packed.ptr(), bytes);
    };
    auto pack = [&](PanelGrid::Mail& mail) {
        indices.visit(k, outer.blocks(), dense, [&](int i) { pack_one(mail, i); });
    };
    Panel<T> result;
    routing.share(left, pack, [&](const PanelGrid::Bytes& packet) {
        for (std::size_t pos = 0; pos < packet.size();) {
            int i;
            std::memcpy(&i, packet.data() + pos, sizeof(i));
            pos += sizeof(i);
            const auto [m,n] = shape(i);
            auto t = make_tile<T>(m,n);
            const auto bytes = t.data->size() * sizeof(T);
            std::memcpy(t.ptr(), packet.data() + pos, bytes);
            pos += bytes;
            result.emplace_back(i, std::move(t));
        }
    });
    return result;
}
} // namespace gdla::detail

// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
// FP64 matrices distributed block-cyclically over the scalar basis indices.
#pragma once
#include "Pair2D_Grid.h"
#include <RI/global/Blas_Interface.h>
#include <mpi.h>

#if DDLA_HAS_GPU
#include "GPU_Backend.h"
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gdla::contractions::detail {
namespace BlockCyclic {

class Layout {
public:
    Layout(const Pair2D_Grid& grid, int block) : grid_(grid), block_(block) {
        int lo = 0, hi = 0;
        MPI_Allreduce(&block, &lo, 1, MPI_INT, MPI_MIN, comm());
        MPI_Allreduce(&block, &hi, 1, MPI_INT, MPI_MAX, comm());
        if (lo != hi || lo <= 0)
            throw std::invalid_argument("CWCG block size must be positive and equal on all ranks");
        MPI_Comm_split(comm(), grid_.myrow(), grid_.mycol(), &row_);
        MPI_Comm_split(comm(), grid_.mycol(), grid_.myrow(), &col_);
    }
    Layout(const Layout&) = delete;
    Layout& operator=(const Layout&) = delete;
    ~Layout() {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
            MPI_Comm_free(&row_);
            MPI_Comm_free(&col_);
        }
    }
    int block() const { return block_; }
    int rank() const { return grid_.rank(); }
    int size() const { return grid_.size(); }
    int nrows() const { return grid_.nrows(); }
    int ncols() const { return grid_.ncols(); }
    int myrow() const { return grid_.myrow(); }
    int mycol() const { return grid_.mycol(); }
    MPI_Comm comm() const { return grid_.comm(); }
    MPI_Comm row_comm() const { return row_; }
    MPI_Comm col_comm() const { return col_; }
    int owner(std::size_t r, std::size_t c) const {
        return int((r / block_) % nrows()) * ncols() + int((c / block_) % ncols());
    }

private:
    const Pair2D_Grid& grid_;
    int block_;
    MPI_Comm row_, col_;
};

class Matrix {
public:
    // Replicated extents; data are row-major in local indices. Dimensions are
    // limited to LP64 BLAS range; all allocation/offset products use size_t.
    Matrix(const Layout& layout, std::size_t rows, std::size_t cols)
        : layout_(&layout), rows_(rows), cols_(cols),
          lr_(extent(rows, layout.block(), layout.nrows(), layout.myrow())),
          lc_(extent(cols, layout.block(), layout.ncols(), layout.mycol())) {
        if (rows > INT_MAX || cols > INT_MAX || (lc_ && lr_ > data_.max_size() / lc_))
            throw std::length_error("CWCG matrix size exceeds supported storage or BLAS range");
        data_.resize(lr_ * lc_);
    }
    const Layout& layout() const { return *layout_; }
    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t local_rows() const { return lr_; }
    std::size_t local_cols() const { return lc_; }
    std::size_t global_row(std::size_t lr) const {
        return global_index(lr, layout_->nrows(), layout_->myrow());
    }
    std::size_t global_col(std::size_t lc) const {
        return global_index(lc, layout_->ncols(), layout_->mycol());
    }
    // local_row/col require that the respective axis belongs to this process.
    std::size_t local_row(std::size_t r) const { return local_index(r, layout_->nrows()); }
    std::size_t local_col(std::size_t c) const { return local_index(c, layout_->ncols()); }
    double& local(std::size_t r, std::size_t c) { return data_[r * lc_ + c]; }
    const double& local(std::size_t r, std::size_t c) const { return data_[r * lc_ + c]; }
    double& at_owned(std::size_t r, std::size_t c) {
        return data_[owned_offset(r,c)];
    }
    const double& at_owned(std::size_t r, std::size_t c) const {
        return data_[owned_offset(r,c)];
    }
    double* data() { return data_.data(); }
    const double* data() const { return data_.data(); }

private:
    const Layout* layout_;
    std::size_t rows_, cols_, lr_, lc_;
    std::vector<double> data_;

    static std::size_t extent(std::size_t n, std::size_t block, int procs, int coord) {
        const std::size_t tiles = n / block;
        return (tiles / procs + (tiles % procs > std::size_t(coord))) * block
             + (tiles % procs == std::size_t(coord) ? n % block : 0);
    }
    std::size_t global_index(std::size_t local, int procs, int coord) const {
        const std::size_t b = layout_->block();
        return (local / b * procs + coord) * b + local % b;
    }
    std::size_t local_index(std::size_t global, int procs) const {
        const std::size_t b = layout_->block();
        return (global / b / procs) * b + global % b;
    }
    std::size_t owned_offset(std::size_t r, std::size_t c) const {
        if (r >= rows_ || c >= cols_ || layout_->owner(r,c) != layout_->rank())
            throw std::out_of_range("CWCG matrix element is outside the local partition");
        return local_row(r) * lc_ + local_col(c);
    }
};

namespace detail {
inline std::vector<int> displacements(const std::vector<int>& counts) {
    std::vector<int> offsets(counts.size());
    for (std::size_t i = 1; i < counts.size(); ++i)
        offsets[i] = offsets[i-1] + counts[i-1];
    return offsets;
}

inline void broadcast(double* data, std::size_t n, int root, MPI_Comm group) {
    while (n) {
        const int count = int(std::min<std::size_t>(n, INT_MAX));
        MPI_Bcast(data, count, MPI_DOUBLE, root, group);
        data += count;
        n -= count;
    }
}
} // namespace detail

// A single-owner rectangle, with numeric strides in elements. Orientations of
// the sender and receiver may differ, including a transposed source rectangle.
struct Rect {
    int dest;
    std::size_t row, col, rows, cols;
    const double* data;
    std::size_t row_stride, col_stride;
};

inline void copy_rectangle(const Rect& src, double* dst, std::size_t row_stride,
                           std::size_t col_stride = 1) {
    if (src.col_stride == 1 && col_stride == 1) {
        if (src.row_stride == src.cols && row_stride == src.cols)
            std::copy_n(src.data, src.rows * src.cols, dst);
        else
            for (std::size_t i = 0; i < src.rows; ++i)
                std::copy_n(src.data + i*src.row_stride, src.cols, dst + i*row_stride);
    } else {
        for (std::size_t i = 0; i < src.rows; ++i)
            for (std::size_t j = 0; j < src.cols; ++j)
                dst[i*row_stride + j*col_stride] = src.data[i*src.row_stride + j*src.col_stride];
    }
}

// The producer returns disjoint rectangles, clipping at destination ownership
// boundaries. Each wire header describes an entire rectangular fragment. The
// generator retains its rectangle data until next() is called again.
// Matrix and pair owners can additionally guarantee that all views stay
// valid until the exchange finishes. Pack those directly into MPI order.
template<bool stable_storage = false, class Next, class Put>
void transfer_rectangles(const Layout& layout, Next&& next, Put&& put) {
    Rect input{};
    const int p = layout.size(), me = layout.rank();
    if (p == 1) {
        while (next(input)) {
            if (input.dest != me) throw std::out_of_range("Invalid local CWCG rectangle");
            if (input.rows && input.cols) put(input);
        }
        return;
    }

    // Store the packet as aligned words so the receiver can pass its FP64
    // payload directly to the consumer. MPI_BYTE preserves header bits.
    struct Header { std::uint64_t row, col, rows, cols; };
    static_assert(sizeof(Header) % sizeof(double) == 0, "Unaligned CWCG packet");
    constexpr std::size_t hwords = sizeof(Header) / sizeof(double);
    constexpr std::size_t cap = (4u << 20) / sizeof(double);
    struct Packet { Rect source; std::size_t source_offset, dest_offset; };
    std::vector<double> raw, packed, received;
    std::vector<Packet> packets;
    std::vector<int> send(p), recv(p);
    std::size_t rr = 0, cc = 0;
    bool pending = false, done = false;

    auto unpack = [&](const double* wire, std::size_t words) {
        while (words) {
            Header h;
            if (words < hwords) throw std::logic_error("Incomplete CWCG rectangle header");
            std::memcpy(&h, wire, sizeof(h));
            wire += hwords;
            words -= hwords;
            if (!h.rows || !h.cols || h.rows > words / h.cols)
                throw std::logic_error("Incomplete CWCG rectangle data");
            put(Rect{me, std::size_t(h.row), std::size_t(h.col), std::size_t(h.rows),
                     std::size_t(h.cols), wire, std::size_t(h.cols), 1});
            const std::size_t length = h.rows*h.cols;
            wire += length;
            words -= length;
        }
    };
    while (true) {
        raw.clear();
        std::size_t used = 0;
        packets.clear();
        std::fill(send.begin(), send.end(), 0);
        int invalid = 0;
        while (!done && cap - used > hwords) {
            if (!pending) {
                if (!next(input)) { done = true; break; }
                if (input.dest < 0 || input.dest >= p) { invalid = 1; continue; }
                if (!input.rows || !input.cols) continue;
                if (input.dest == me) { put(input); continue; }
                rr = cc = 0;
                pending = true;
            }
            const std::size_t room = cap - used - hwords;
            const std::size_t nc = std::min(input.cols - cc, room);
            const std::size_t nr = nc == input.cols ? std::min(input.rows - rr, room/nc) : 1;
            const Rect part{input.dest, input.row+rr, input.col+cc, nr, nc,
                            input.data+rr*input.row_stride+cc*input.col_stride,
                            input.row_stride, input.col_stride};
            const auto words = hwords + nr*nc;
            packets.push_back({part, used, std::size_t(send[part.dest]) / sizeof(double)});
            if constexpr (!stable_storage) {
                raw.resize(used + words);
                const Header h{part.row, part.col, nr, nc};
                std::memcpy(raw.data() + used, &h, sizeof(h));
                copy_rectangle(part, raw.data() + used + hwords, nc);
            }
            send[part.dest] += int(words*sizeof(double));
            used += words;
            cc += nc;
            if (cc == input.cols) { rr += nr; cc = 0; }
            pending = rr != input.rows;
        }

        MPI_Alltoall(send.data(), 1, MPI_INT, recv.data(), 1, MPI_INT, layout.comm());
        std::size_t incoming = 0;
        for (int bytes : recv) incoming += bytes / sizeof(double);
        int state[3] = {!done, incoming > 4*cap, invalid};
        MPI_Allreduce(MPI_IN_PLACE, state, 3, MPI_INT, MPI_MAX, layout.comm());
        if (state[2]) throw std::out_of_range("Invalid CWCG rectangle destination");

        const auto offsets = detail::displacements(send);
        packed.resize(used);
        #pragma omp parallel for schedule(static) if(used >= 65536 && packets.size() >= 16)
        for (std::size_t i = 0; i < packets.size(); ++i) {
            const auto& item = packets[i];
            const auto& r = item.source;
            double* out = packed.data() + offsets[r.dest]/sizeof(double) + item.dest_offset;
            if constexpr (stable_storage) {
                const Header h{r.row, r.col, r.rows, r.cols};
                std::memcpy(out, &h, sizeof(h));
                copy_rectangle(r, out + hwords, r.cols);
            } else {
                const auto words = hwords + r.rows*r.cols;
                std::copy_n(raw.data()+item.source_offset, words, out);
            }
        }
        if (!state[1]) {
            const auto to = detail::displacements(recv);
            received.resize(incoming);
            MPI_Alltoallv(packed.data(), send.data(), offsets.data(), MPI_BYTE,
                          received.data(), recv.data(), to.data(), MPI_BYTE, layout.comm());
            unpack(received.data(), received.size());
        } else {
            // A highly skewed expansion could otherwise receive p full packets
            // in one process. Peer exchange also keeps int displacements bounded.
            for (int step = 1; step < p; ++step) {
                const int dest = (me+step)%p, src = (me-step+p)%p;
                const double* buffer = send[dest] ? packed.data()+offsets[dest]/sizeof(double) : nullptr;
                received.resize(recv[src]/sizeof(double));
                MPI_Sendrecv(buffer, send[dest], MPI_BYTE, dest, 0, received.data(),
                             recv[src], MPI_BYTE, src, 0, layout.comm(), MPI_STATUS_IGNORE);
                unpack(received.data(), received.size());
            }
        }
        if (!state[0]) return;
    }
}

inline Matrix transpose(const Matrix& a) {
    const auto& layout = a.layout();
    const std::size_t block = layout.block();
    Matrix t(layout, a.cols(), a.rows());
    std::size_t lr = 0, lc = 0;
    auto next = [&](Rect& rect) {
        if (lr == a.local_rows() || !a.local_cols()) return false;
        const auto nr = std::min(block, a.local_rows() - lr);
        const auto nc = std::min(block, a.local_cols() - lc);
        const auto i = a.global_col(lc), j = a.global_row(lr);
        rect = {layout.owner(i,j), i, j, nc, nr, &a.local(lr,lc), 1, a.local_cols()};
        lc += nc;
        if (lc == a.local_cols()) { lc = 0; lr += nr; }
        return true;
    };
    transfer_rectangles<true>(layout, next, [&](const Rect& r) {
        copy_rectangle(r, &t.at_owned(r.row, r.col), t.local_cols());
    });
    return t;
}

namespace detail {

struct SummaPanels {
    double* left;
    double* right;
};

inline bool summa_has_work(const Matrix& a, const Matrix& b, Matrix& c, double beta) {
    const auto& grid = a.layout();
    if (&grid != &b.layout() || &grid != &c.layout() || a.cols() != b.rows() ||
        a.rows() != c.rows() || b.cols() != c.cols() || &a == &c || &b == &c)
        throw std::invalid_argument("Incompatible block-cyclic GEMM operands");
    if (!c.rows() || !c.cols()) return false;
    if (a.cols()) return true;
    for (std::size_t i = 0; i < c.local_rows() * c.local_cols(); ++i)
        c.data()[i] = beta == 0.0 ? 0.0 : c.data()[i] * beta;
    return false;
}

struct SummaPanel {
    std::size_t first, blocks, stride, k;
    int a_root, b_root;
};

template<class Visit>
void for_summa_panel(const Matrix& a, std::size_t tiles, const Visit& visit) {
    const auto& grid = a.layout();
    const std::size_t width = grid.block(), blocks = (a.cols() + width - 1) / width;
    const std::size_t period = std::lcm(grid.nrows(), grid.ncols());
    // Blocks separated by the process-grid period share both broadcast roots.
    for (std::size_t base = 0; base < blocks; base += tiles * period) {
        for (std::size_t first = base; first < std::min(base + period, blocks); ++first) {
            const auto count = std::min(tiles, 1 + (blocks - 1 - first) / period);
            const auto last = first + (count - 1) * period;
            const auto k = (count - 1) * width + std::min(width, a.cols() - last * width);
            visit(SummaPanel{first, count, period, k, int(first % grid.ncols()), int(first % grid.nrows())});
        }
    }
}

inline void pack_summa_panel(const Matrix& a, const Matrix& b, const SummaPanel& panel, SummaPanels data) {
    const auto& grid = a.layout();
    const std::size_t m = a.local_rows(), n = b.local_cols(), width = grid.block();
    const std::size_t first = panel.first * width;
    if (grid.mycol() == panel.a_root && m) {
        if (panel.blocks == 1 || panel.stride == std::size_t(grid.ncols())) {
            const auto col = a.local_col(first);
            for (std::size_t row = 0; row < m; ++row)
                std::copy_n(a.data() + row * a.local_cols() + col, panel.k, data.left + row * panel.k);
        } else {
            for (std::size_t q = 0; q < panel.blocks; ++q) {
                const auto col = a.local_col(first + q * panel.stride * width);
                const auto k = std::min(width, panel.k - q * width);
                for (std::size_t row = 0; row < m; ++row)
                    std::copy_n(a.data() + row * a.local_cols() + col, k, data.left + row * panel.k + q * width);
            }
        }
    }
    if (grid.myrow() == panel.b_root && n) {
        if (panel.blocks == 1 || panel.stride == std::size_t(grid.nrows())) {
            std::copy_n(b.data() + b.local_row(first) * n, panel.k * n, data.right);
        } else {
            for (std::size_t q = 0; q < panel.blocks; ++q) {
                const auto row = b.local_row(first + q * panel.stride * width);
                const auto k = std::min(width, panel.k - q * width);
                std::copy_n(b.data() + row * n, k * n, data.right + q * width * n);
            }
        }
    }
}

template<class PreparePanels, class Multiply>
void summa(const Matrix& a, const Matrix& b, Matrix& c, double beta,
           const PreparePanels& prepare_panels, const Multiply& multiply, std::size_t tiles = 1) {
    if (!summa_has_work(a, b, c, beta)) return;
    const auto& grid = a.layout();
    const std::size_t m = c.local_rows(), n = c.local_cols();
    const auto capacity = std::min(tiles * grid.block(), a.cols());
    const auto data = prepare_panels(m * capacity, capacity * n);
    for_summa_panel(a, tiles, [&](const SummaPanel& panel) {
        pack_summa_panel(a, b, panel, data);
        detail::broadcast(data.left, m * panel.k, panel.a_root, grid.row_comm());
        detail::broadcast(data.right, panel.k * n, panel.b_root, grid.col_comm());
        if (m && n)
            multiply(data.left, data.right, int(m), int(n), int(panel.k), panel.first == 0 ? beta : 1.0);
    });
}

class PendingSummaPanel {
public:
    ~PendingSummaPanel() { wait(); }

    void reserve(std::size_t left, std::size_t right) {
        left_.resize(left);
        right_.resize(right);
        const auto requests = chunks(left) + chunks(right);
        if (requests > INT_MAX) throw std::length_error("Too many nonblocking CWCG broadcasts");
        requests_.resize(requests, MPI_REQUEST_NULL);
    }

    void start(const Matrix& a, const Matrix& b, const SummaPanel& panel) {
        panel_ = panel;
        pack_summa_panel(a, b, panel, {left_.data(), right_.data()});
        const auto& grid = a.layout();
        post(left_.data(), a.local_rows() * panel.k, panel.a_root, grid.row_comm());
        post(right_.data(), panel.k * b.local_cols(), panel.b_root, grid.col_comm());
    }

    template<class Multiply>
    void consume(int m, int n, double beta, const Multiply& multiply) {
        wait();
        if (m && n)
            multiply(left_.data(), right_.data(), m, n, int(panel_.k), panel_.first == 0 ? beta : 1.0);
    }

private:
    static std::size_t chunks(std::size_t n) { return n / INT_MAX + (n % INT_MAX != 0); }

    void post(double* data, std::size_t n, int root, MPI_Comm group) {
        while (n) {
            const int count = int(std::min<std::size_t>(n, INT_MAX));
            MPI_Ibcast(data, count, MPI_DOUBLE, root, group, &requests_[active_++]);
            data += count;
            n -= count;
        }
    }

    void wait() {
        if (active_) MPI_Waitall(active_, requests_.data(), MPI_STATUSES_IGNORE);
        active_ = 0;
    }

    std::vector<double> left_, right_;
    std::vector<MPI_Request> requests_;
    int active_ = 0;
    SummaPanel panel_{};
};

template<class Multiply>
void summa_overlapped(const Matrix& a, const Matrix& b, Matrix& c, double beta,
                      std::size_t tiles, const Multiply& multiply) {
    if (!summa_has_work(a, b, c, beta)) return;
    const std::size_t m = c.local_rows(), n = c.local_cols();
    const auto capacity = std::min(tiles * a.layout().block(), a.cols());
    std::array<PendingSummaPanel, 2> panels;
    std::exception_ptr error;
    try {
        for (auto& panel : panels) panel.reserve(m * capacity, capacity * n);
    } catch (...) {
        error = std::current_exception();
    }
    int failed = bool(error);
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, a.layout().comm());
    if (error) std::rethrow_exception(error);
    if (failed) throw std::runtime_error("Could not allocate CWCG panel buffers on a peer rank");

    auto* previous = &panels[0];
    auto* next = &panels[1];
    bool pending = false;
    for_summa_panel(a, tiles, [&](const SummaPanel& panel) {
        next->start(a, b, panel);
        // Post the next collectives before waiting for and multiplying the preceding panel.
        if (pending) previous->consume(int(m), int(n), beta, multiply);
        std::swap(previous, next);
        pending = true;
    });
    previous->consume(int(m), int(n), beta, multiply);
}

#if DDLA_HAS_GPU
class GPUSummaWorkspace {
public:
    explicit GPUSummaWorkspace(GPU_Backend::Queue queue) : queue_(queue) {}
    GPUSummaWorkspace(const GPUSummaWorkspace&) = delete;
    GPUSummaWorkspace& operator=(const GPUSummaWorkspace&) = delete;
    ~GPUSummaWorkspace() {
        if (storage_ || host_storage_) ddla::ddlaSynchronize(queue_);
        if (uploaded_) ddla::ddlaEventDestroy(queue_, uploaded_);
        if (host_storage_) ddla::ddlaFreeHost(queue_, host_storage_);
        if (storage_) ddla::ddlaFree(queue_, storage_);
    }

    GPU_Backend::Queue queue() const { return queue_; }
    ddla::ddlaEvent_t uploaded() const { return uploaded_; }
    SummaPanels host_panels() const {
        return {host_storage_, host_storage_ ? host_storage_ + left_capacity_ : nullptr};
    }

    SummaPanels reserve_host(std::size_t left, std::size_t right) {
        if (left > left_capacity_ || right > right_capacity_) {
            const auto left_capacity = std::max(left, left_capacity_);
            const auto right_capacity = std::max(right, right_capacity_);
            const auto max_count = std::numeric_limits<std::size_t>::max() / sizeof(double);
            if (left_capacity > max_count || right_capacity > max_count - left_capacity)
                throw std::length_error("GPU SUMMA host panels exceed addressable storage");
            double* storage = nullptr;
            ddla::DDLA_CHECK(ddla::ddlaMallocHost(queue_, &storage,
                                                 (left_capacity + right_capacity) * sizeof(double)));
            ddla::ddlaFreeHost(queue_, host_storage_);
            host_storage_ = storage;
            left_capacity_ = left_capacity;
            right_capacity_ = right_capacity;
        }
        if (left && right && !uploaded_)
            ddla::DDLA_CHECK(ddla::ddlaEventCreate(queue_, &uploaded_));
        return host_panels();
    }

    double* reserve(std::size_t count) {
        if (count > capacity_) {
            if (count > std::numeric_limits<std::size_t>::max() / sizeof(double))
                throw std::length_error("GPU SUMMA scratch exceeds addressable storage");
            GPU_Backend::free(storage_, queue_);
            storage_ = nullptr;
            capacity_ = 0;
            GPU_Backend::allocate(&storage_, count, queue_);
            capacity_ = count;
        }
        return storage_;
    }

private:
    GPU_Backend::Queue queue_;
    double* storage_ = nullptr;
    std::size_t capacity_ = 0;
    double* host_storage_ = nullptr;
    std::size_t left_capacity_ = 0;
    std::size_t right_capacity_ = 0;
    ddla::ddlaEvent_t uploaded_ = nullptr;
};

class GPUSummaProduct {
public:
    GPUSummaProduct(GPUSummaWorkspace& workspace, Matrix& target)
        : workspace(workspace), target(target) {}

    void multiply(const double* left, const double* right, int m, int n, int k, double beta) {
        const auto a = std::size_t(m) * k, b = std::size_t(k) * n;
        const auto queue = workspace.queue();
        if (!storage) {
            const auto c = target.local_rows() * target.local_cols();
            storage = workspace.reserve(a + b + c);
            // The first K panel is the widest, so its offsets serve later panels.
            device_right = storage + a;
            device_result = device_right + b;
            if (beta != 0.0) GPU_Backend::upload(c, target.data(), device_result, queue);
        }
        GPU_Backend::upload(a, left, storage, queue);
        GPU_Backend::upload(b, right, device_right, queue);
        ddla::DDLA_CHECK(ddla::ddlaEventRecord(queue, workspace.uploaded()));
        // Devices consume column-major B^T A^T for LibRI's row-major C.
        ddla::gemm(queue, 'N', 'N', n, m, k, 1.0, device_right, n, storage, k,
                   beta, device_result, n);
        // MPI can reuse the host panels after DMA. The queue orders the next
        // uploads after this GEMM so the device panels can use the same storage.
        ddla::DDLA_CHECK(ddla::ddlaEventSynchronize(queue, workspace.uploaded()));
    }

    void finish() {
        if (!storage) return;
        const auto c = target.local_rows() * target.local_cols();
        const auto queue = workspace.queue();
        GPU_Backend::download(c, device_result, target.data(), queue);
        GPU_Backend::sync(queue);
    }

private:
    GPUSummaWorkspace& workspace;
    Matrix& target;
    double* storage = nullptr;
    double* device_right = nullptr;
    double* device_result = nullptr;
};

inline void gemm_gpu(const Matrix& a, const Matrix& b, Matrix& c, GPUSummaWorkspace& workspace, double beta) {
    GPUSummaProduct product(workspace, c);
    std::exception_ptr error;
    summa(a, b, c, beta, [&](std::size_t left, std::size_t right) {
        SummaPanels panels{};
        try {
            panels = workspace.reserve_host(left, right);
        } catch (...) {
            error = std::current_exception();
        }
        int failed = static_cast<bool>(error);
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, a.layout().comm());
        if (error) std::rethrow_exception(error);
        if (failed) throw std::runtime_error("GPU SUMMA host panel allocation failed on a peer rank");
        return panels;
    },
                  [&](const double* left, const double* right, int m, int n, int k, double scale) {
        if (error) return;
        try {
            product.multiply(left, right, m, n, k, scale);
        } catch (...) {
            error = std::current_exception();
            ddla::ddlaSynchronize(workspace.queue());
        }
    });
    if (!error) {
        try {
            product.finish();
        } catch (...) {
            error = std::current_exception();
            ddla::ddlaSynchronize(workspace.queue());
        }
    }
    // Even after a device error, every rank participates in the panel broadcasts.
    int failed = static_cast<bool>(error);
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, a.layout().comm());
    if (error) std::rethrow_exception(error);
    if (failed) throw std::runtime_error("GPU SUMMA failed on a peer rank");
}
#endif

} // namespace detail

inline void gemm_cpu(const Matrix& a, const Matrix& b, Matrix& c, double beta,
                     int tiles_per_panel, bool overlap) {
    auto multiply = [&](const double* left, const double* right, int m, int n, int k, double scale) {
        RI::Blas_Interface::gemm('N', 'N', m, n, k, 1.0, left, k, right, n, scale, c.data(), n);
    };
    if (overlap && a.layout().size() > 1) {
        detail::summa_overlapped(a, b, c, beta, tiles_per_panel, multiply);
        return;
    }
    std::vector<double> left_panel, right_panel;
    detail::summa(a, b, c, beta, [&](std::size_t left, std::size_t right) {
        left_panel.resize(left);
        right_panel.resize(right);
        return detail::SummaPanels{left_panel.data(), right_panel.data()};
    }, multiply, tiles_per_panel);
}

inline void gemm(const Matrix& a, const Matrix& b, Matrix& c, double beta = 0.0) {
    gemm_cpu(a, b, c, beta, 1, false);
}

#if DDLA_HAS_GPU
inline void gemm_gpu(const Matrix& a, const Matrix& b, Matrix& c, GPU_Backend::Queue queue,
                     double beta = 0.0) {
    detail::GPUSummaWorkspace workspace(queue);
    detail::gemm_gpu(a, b, c, workspace, beta);
}
#endif

} // namespace BlockCyclic
} // namespace gdla::contractions::detail

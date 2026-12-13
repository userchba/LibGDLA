// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
// Device implementation for the real, period-one atom-pair CWCG path.
#include <gdla/contractions/detail/AtomPair_Device.h>
#include <gdla/pgemm.hpp>
#include <gdla/gdla_config.h>
#include "detail/atom_pair_gpu_api.hpp"
#include "detail/dense22_cuda.cuh"
#ifdef GDLA_HAS_PANEL_CCL
#include "detail/rccl_panels.hpp"
#endif
#include "detail/panel_offsets.hpp"
#include <RI/global/Tensor.hpp>
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <string_view>
namespace gdla::contractions::detail::Pair2D {
namespace {
void broadcast_panel(double *data, size_t words, int root, bool row);
void exchange_panel(int peer, const double *send, double *recv, size_t words);
const char *panel_transport_name();
void abort_panel_unwind() noexcept;

void check(gpu::Status status) {
    if (status != gpu::success)
        throw std::runtime_error(std::string("GPU CWCG: ") + GPU_RUNTIME(GetErrorString)(status));
}
void blas(gpu::BlasStatus status) {
    if (status != gpu::blas_success)
        throw std::runtime_error("GPU BLAS CWCG status " + std::to_string(static_cast<int>(status)));
}
template <class T> class Buffer {
    T *p_ = nullptr;
    size_t capacity_ = 0;

  public:
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() {
        abort_panel_unwind();
        if (p_)
            (void)GPU_RUNTIME(Free)(p_);
    }
    T *ptr() const { return p_; }
    void swap(Buffer &other) noexcept {
        std::swap(p_, other.p_);
        std::swap(capacity_, other.capacity_);
    }
    void release() {
        if (p_) check(GPU_RUNTIME(Free)(p_));
        p_ = nullptr;
        capacity_ = 0;
    }
    void reserve(size_t n) {
        if (n <= capacity_)
            return;
        if (n > SIZE_MAX / sizeof(T))
            throw std::length_error("GPU contraction buffer overflow");
        if (p_) {
            check(GPU_RUNTIME(Free)(p_));
            p_ = nullptr;
            capacity_ = 0;
        }
        check(GPU_RUNTIME(Malloc)(reinterpret_cast<void **>(&p_), n * sizeof(T)));
        capacity_ = n;
    }
    void upload(const T *x, size_t n) {
        reserve(n);
        if (n)
            check(GPU_RUNTIME(Memcpy)(p_, x, n * sizeof(T), gpu::host_to_device));
    }
    void upload(const std::vector<T> &x) { upload(x.data(), x.size()); }
};
using Pointers = std::vector<const Tile *>;
struct CoefficientPanelCounts {
    size_t resident = 0, uploaded = 0;
};
struct CoefficientPanels {
    const Map &host_map;
    const double *device_tiles;
    bool reversed_keys;
    CoefficientPanelCounts *audit;
};
struct FieldSegment {
    const double *source;
    size_t offset, words;
};

__global__ void gather_field(double *out, const FieldSegment *segments, size_t count) {
    for (size_t j = blockIdx.y; j < count; j += gridDim.y) {
        const auto segment = segments[j];
        for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < segment.words;
             i += size_t(gridDim.x) * blockDim.x)
            out[segment.offset + i] = segment.source[i];
    }
}

struct Panel {
    Buffer<double> data;
    Grid::PackedPanel packed;
    std::vector<double> &host = packed.values;
    const double *base = nullptr;
    Buffer<FieldSegment> segments;
    std::vector<FieldSegment> host_segments;
    PanelOffsetWindow window;
    const Panel *resident_weights = nullptr;

    double *weight_row(const Grid &grid, int atom) {
        const auto &rows = grid.row_atoms();
        const auto found = std::find(rows.begin(), rows.end(), atom);
        if (found == rows.end()) throw std::logic_error("incorrect weight row owner");
        const size_t cols = grid.col_atoms().size();
        const size_t first = size_t(found - rows.begin()) * cols;
        const auto &src = resident_weights->packed.offsets;
        packed.offsets.resize(cols + 1);
        for (size_t j = 0; j <= cols; ++j)
            packed.offsets[j] = src[first + j] - src[first];
        return packed.offsets.back() ? resident_weights->data.ptr() + src[first] : nullptr;
    }
    template <class Source> void share(const Grid &, const Source &, int, Scope, bool aux_last = false);
    void share(const Grid &grid, const CoefficientPanels &source, int atom, Scope scope) {
        if (!source.device_tiles) {
            share(grid, source.host_map, atom, scope);
            if (source.audit && !host.empty()) ++source.audit->uploaded;
            return;
        }
        // On one rank C is stored as [A,B,u,p,q] in grid ordinal order.
        // Reversing the keys exchanges A and B without changing tile contents.
        const auto &atoms = grid.atoms();
        const size_t n = atoms.size();
        const size_t k = std::find(atoms.begin(), atoms.end(), atom) - atoms.begin();
        const bool fixed_first = (scope == Scope::Column) != source.reversed_keys;
        const size_t first = fixed_first ? k * n : k;
        // The Y batch can use strided tile pointers directly. The optional
        // CT pretranspose consumes a contiguous panel (fixed first index).
        const size_t stride = (fixed_first ? 1 : n) * dense22::tile;
        base = source.device_tiles + first * dense22::tile;
        packed.offsets.resize(n + 1);
        for (size_t i = 0; i < n; ++i) packed.offsets[i] = i * stride;
        packed.offsets[n] = packed.offsets[n - 1] + dense22::tile;
        if (source.audit) ++source.audit->resident;
    }
    void set(const Pointers &tiles) {
        size_t count = 0;
        packed.offsets.resize(tiles.size() + 1);
        for (size_t j = 0; j < tiles.size(); ++j) {
            packed.offsets[j] = count;
            if (tiles[j] && !tiles[j]->empty())
                count += tiles[j]->shape.get_shape_all();
        }
        packed.offsets.back() = count;
        host.resize(count);
#pragma omp parallel for schedule(static) if (count > 65536)
        for (size_t j = 0; j < tiles.size(); ++j)
            if (tiles[j] && !tiles[j]->empty()) {
                const auto &t = *tiles[j];
                std::copy_n(t.ptr(), t.shape.get_shape_all(), host.data() + packed.offsets[j]);
            }
        data.upload(host);
        base = data.ptr();
    }
    const double *at(size_t j) const {
        return packed.offsets[j] != packed.offsets[j + 1] ? base + packed.offsets[j] : nullptr;
    }
};
void upload_coefficients(const Grid &grid, const Map &c, Panel &panel) {
    panel.set(local_weights(grid, c));
    std::vector<double>().swap(panel.host);
}

class BlasContext {
    gpu::BlasHandle handle_;

public:
    BlasContext() { blas(GPU_BLAS(Create)(&handle_)); }
    BlasContext(const BlasContext &) = delete;
    BlasContext &operator=(const BlasContext &) = delete;
    ~BlasContext() { (void) GPU_BLAS(Destroy)(handle_); }
    gpu::BlasHandle handle() const { return handle_; }
};
} // namespace

struct DenseFixedCoefficients {
    Panel tiles;
    std::optional<BlasContext> blas_context;
    std::shared_ptr<gdla::Matrix<double>> dense_transpose;
    DenseFixedCoefficients(const Grid &grid, const Map &c) { upload_coefficients(grid, c, tiles); }
};

namespace {
template <class Func> void cells(const Grid &grid, Func work) {
    size_t id = 0;
    for (size_t x = 0; x < grid.row_atoms().size(); ++x)
        for (size_t y = 0; y < grid.col_atoms().size(); ++y, ++id)
            work(id, x, y, grid.row_atoms()[x], grid.col_atoms()[y]);
}
// Keep output accumulators on device over the entire MPI inner-atom sweep.
// A missing atom-pair contribution is distinct from allocating a numerical zero.
// Pack only initialized, uniform output tiles for a bounded device-to-host copy.
__global__ void gather_output_tiles(const double *tiles, double *packed, const size_t *ids, size_t words) {
    const size_t tile = blockIdx.y;
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < words;
         i += size_t(gridDim.x)*blockDim.x)
        packed[tile*words+i] = tiles[ids[tile]*words+i];
}

class Field {
    std::vector<Shape_Vector> shapes_;
    std::vector<size_t> offsets_{0};
    std::vector<unsigned char> live_;
    Buffer<double> data_;

  public:
    template <class Shape> Field(const Grid &grid, Shape shape) {
        cells(grid, [&](size_t, size_t, size_t, int a, int b) {
            shapes_.push_back(shape(a, b));
            offsets_.push_back(offsets_.back() + shapes_.back().get_shape_all());
        });
        live_.resize(shapes_.size());
        data_.reserve(offsets_.back());
        if (offsets_.back())
            check(GPU_RUNTIME(Memset)(data_.ptr(), 0, offsets_.back() * sizeof(double)));
    }
    double *output(size_t j) {
        live_[j] = 1;
        return data_.ptr() + offsets_[j];
    }
    double *data() { return data_.ptr(); }
    void clear_live() {
        std::fill(live_.begin(), live_.end(), 0);
    }
    const double *at(size_t id) const { return live_[id] ? data_.ptr() + offsets_[id] : nullptr; }

    size_t tile_words(size_t index) const {
        return live_[index] ? offsets_[index + 1] - offsets_[index] : 0;
    }

    void pack_root(const Grid &grid, int atom, bool row, Panel &panel) const {
        const auto &fixed = row ? grid.col_atoms() : grid.row_atoms();
        const auto &axis = row ? grid.row_atoms() : grid.col_atoms();
        auto found = std::find(fixed.begin(), fixed.end(), atom);
        if (found == fixed.end()) throw std::logic_error("incorrect field panel owner");
        const size_t local = found - fixed.begin(), cols = grid.col_atoms().size();
        auto &offsets = panel.packed.offsets;
        offsets.resize(axis.size() + 1);
        offsets[0] = 0;
        auto &segments = panel.host_segments;
        segments.clear();
        for (size_t j = 0; j < axis.size(); ++j) {
            const size_t tile = row ? j * cols + local : local * cols + j;
            const size_t words = tile_words(tile);
            if (words) segments.push_back({at(tile), offsets[j], words});
            offsets[j + 1] = offsets[j] + words;
        }
        if (segments.empty()) return;
        panel.data.reserve(offsets.back());
        panel.segments.upload(segments);
        const dim3 blocks(16, std::min<size_t>(65535, segments.size()));
        GPU_LAUNCH(gather_field, blocks, dim3(256), 0, 0,
                   panel.data.ptr(), panel.segments.ptr(), segments.size());
        check(GPU_RUNTIME(GetLastError)());
    }
    std::vector<Tile> download_upper() {
        std::vector<Tile> result(shapes_.size());
        if (shapes_.empty()) return result;
        const size_t words = offsets_[1];
        if (!words || offsets_.back() != words*shapes_.size())
            throw std::logic_error("packed chi0 download requires uniform tiles");
        std::vector<size_t> ids;
        ids.reserve(shapes_.size());
        for (size_t tile = 0; tile < live_.size(); ++tile)
            if (live_[tile]) ids.push_back(tile);
        if (ids.empty()) return result;
        if (ids.size() == shapes_.size()) return download();

        const size_t bytes = words*sizeof(double);
        const size_t capacity = std::min({ids.size(), size_t(4096), std::max<size_t>(1, (32u<<20)/bytes)});
        Buffer<size_t> selected;
        selected.upload(ids);
        Buffer<double> packed;
        packed.reserve(capacity*words);
        std::unique_ptr<double[]> host(new double[capacity*words]);
        const auto blocks = std::min<size_t>(65535, (words+255)/256);
        for (size_t first = 0; first < ids.size(); first += capacity) {
            const size_t count = std::min(capacity, ids.size()-first);
            gather_output_tiles<<<dim3(blocks,count),256>>>(data_.ptr(), packed.ptr(), selected.ptr()+first, words);
            check(GPU_RUNTIME(GetLastError)());
            check(GPU_RUNTIME(Memcpy)(host.get(), packed.ptr(), count*bytes, gpu::device_to_host));
#pragma omp parallel for schedule(static) if (count*words > 65536)
            for (size_t i = 0; i < count; ++i) {
                const size_t tile = ids[first+i];
                result[tile] = Tile(shapes_[tile]);
                std::copy_n(host.get()+i*words, words, result[tile].ptr());
            }
        }
        return result;
    }

    std::vector<Tile> download() {
        std::vector<Tile> result(shapes_.size());
        std::vector<double> host(offsets_.back());
        if (!host.empty())
            check(GPU_RUNTIME(Memcpy)(host.data(), data_.ptr(), host.size() * sizeof(double),
                                      gpu::device_to_host));
#pragma omp parallel for schedule(static) if (host.size() > 65536)
        for (size_t i = 0; i < shapes_.size(); ++i)
            if (live_[i]) {
                result[i] = Tile(shapes_[i]);
                std::copy_n(host.data() + offsets_[i], offsets_[i + 1] - offsets_[i], result[i].ptr());
            }
        return result;
    }
};
void panel_offsets(const Grid &grid, const Map &field, size_t ordinal, bool row,
                   unsigned long long *offsets) {
    const int atom = grid.atoms()[ordinal];
    const auto &axis = row ? grid.row_atoms() : grid.col_atoms();
    for (size_t j = 0; j < axis.size(); ++j) {
        const auto key = row ? std::make_pair(axis[j], atom) : std::make_pair(atom, axis[j]);
        const auto tile = field.find(key);
        const size_t words = tile == field.end() ? 0 : tile->second.shape.get_shape_all();
        offsets[j + 1] = offsets[j] + words;
    }
}

void panel_offsets(const Grid &grid, const Field &field, size_t ordinal, bool row,
                   unsigned long long *offsets) {
    const auto &axis = row ? grid.row_atoms() : grid.col_atoms();
    const size_t local = ordinal / static_cast<size_t>(row ? grid.ncols() : grid.nrows());
    const size_t cols = grid.col_atoms().size();
    for (size_t j = 0; j < axis.size(); ++j) {
        const size_t tile = row ? j * cols + local : local * cols + j;
        offsets[j + 1] = offsets[j] + field.tile_words(tile);
    }
}
template <class Source>
void Panel::share(const Grid &grid, const Source &field, int atom, Scope scope, bool aux_last) {
    const bool row = scope == Scope::Row;
    if (!row && scope != Scope::Column) throw std::logic_error("unsupported GPU panel scope");
    const int root = grid.panel_root(atom, row);
    const bool owner = root == (row ? grid.mycol() : grid.myrow());
    double *payload = nullptr;
    if (owner) {
        if constexpr (std::is_same_v<Source, Field>) {
            field.pack_root(grid, atom, row, *this);
        } else if (resident_weights) {
            payload = weight_row(grid, atom);
        } else {
            grid.pack_local_map(field, atom, row, aux_last, packed);
            data.upload(host);
        }
    } else {
        packed.offsets.resize((row ? grid.row_atoms() : grid.col_atoms()).size() + 1);
    }
    if ((row ? grid.ncols() : grid.nrows()) > 1) {
        window.receive(grid, row, atom, packed.offsets, [&](size_t k, auto *out) {
            panel_offsets(grid, field, k, row, out);
        });
        const auto words = packed.offsets.back();
        if (words) {
            if (!payload) {
                data.reserve(words);
                payload = data.ptr();
            }
            broadcast_panel(payload, words, root, row);
        }
    }
    base = payload ? payload : data.ptr();
}
struct Operands {
    const double *a, *b;
    double *c;
};
struct Batch {
    using Shape = std::array<int, 5>;
    std::map<Shape, std::vector<Operands>> groups;
    void add(bool ta, bool tb, int m, int n, int k, const double *a, const double *b, double *c) {
        groups[{int(ta), int(tb), m, n, k}].push_back({a, b, c});
    }
};
struct Perm {
    const double *src;
    double *dst;
    int x, y, z;
    bool swap_last;
};
__global__ void permute(const Perm *ops) {
    const Perm t = ops[blockIdx.y];
    const size_t len = size_t(t.x) * t.y * t.z;
    for (size_t q = size_t(blockIdx.x) * blockDim.x + threadIdx.x; q < len;
         q += size_t(gridDim.x) * blockDim.x) {
        const size_t a = q / t.z / t.y, b = q / t.z % t.y, c = q % t.z;
        const size_t dst = t.swap_last ? (a * t.z + c) * t.y + b : (b * t.x + a) * t.z + c;
        t.dst[dst] = t.src[q];
    }
}
// Variable-shape atom-pair batches share one launch. Prefix sums map CTA
// indices to real output tiles; a single large tile never pads its peers.
struct VariableOp {
    Operands pointers;
    int m, n, k;
    bool trans_a, trans_b;
    std::uint64_t tile_end;
};
constexpr unsigned variable_edge = 16;
constexpr unsigned variable_half = variable_edge / 2;

// Each 8x8 workgroup forms a 16x16 output tile, four accumulators per
// thread. Output addresses within each half-row are contiguous. A/B reads
// are reused across the four accumulators, including transposed inputs.
__global__ void variable_gemm(const VariableOp *ops, int count, std::uint64_t tiles, double beta) {
    for (std::uint64_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        int lo = 0, hi = count;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (ops[mid].tile_end <= tile)
                lo = mid + 1;
            else
                hi = mid;
        }
        const VariableOp op = ops[lo];
        const auto index = tile - (lo ? ops[lo - 1].tile_end : 0);
        const auto ntiles = (std::uint64_t(op.n) + variable_edge - 1) / variable_edge;
        const auto r = (index / ntiles) * variable_edge + threadIdx.y;
        const auto c = (index % ntiles) * variable_edge + threadIdx.x;
        if (r >= op.m || c >= op.n)
            continue;
        const auto rr = r + variable_half, cc = c + variable_half;
        const size_t stride_a = op.trans_a ? op.m : 1, stride_b = op.trans_b ? 1 : op.n;
        const double *a0 = op.pointers.a + (op.trans_a ? r : r * op.k);
        const double *b0 = op.pointers.b + (op.trans_b ? c * op.k : c);
        const auto da = op.trans_a ? size_t(variable_half) : size_t(variable_half) * op.k;
        const auto db = op.trans_b ? size_t(variable_half) * op.k : size_t(variable_half);
        double sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;
        for (int k = 0; k < op.k; ++k) {
            const double a = a0[size_t(k) * stride_a], b = b0[size_t(k) * stride_b];
            const double other_a = rr < op.m ? a0[size_t(k) * stride_a + da] : 0;
            const double other_b = cc < op.n ? b0[size_t(k) * stride_b + db] : 0;
            sum00 += a * b;
            sum01 += a * other_b;
            sum10 += other_a * b;
            sum11 += other_a * other_b;
        }
        double *out = op.pointers.c + r * op.n + c;
        const auto second_row = size_t(variable_half) * op.n;
        out[0] = beta == 0 ? sum00 : sum00 + beta * out[0];
        if (cc < op.n)
            out[variable_half] = beta == 0 ? sum01 : sum01 + beta * out[variable_half];
        if (rr < op.m) {
            out[second_row] = beta == 0 ? sum10 : sum10 + beta * out[second_row];
            if (cc < op.n)
                out[second_row + variable_half] =
                    beta == 0 ? sum11 : sum11 + beta * out[second_row + variable_half];
        }
    }
}
// Reuse one packed table for the three pointer arrays of each batched GEMM.
class PointerTables {
    std::vector<const double *> host_;
    Buffer<const double *> device_;

  public:
    const double **upload(const std::vector<Operands> &operands) {
        const size_t count = operands.size();
        if (count > INT_MAX || count > host_.max_size() / 3)
            throw std::length_error("GPU contraction batch exceeds pointer-array limit");
        host_.resize(3 * count);
        for (size_t i = 0; i < count; ++i) {
            host_[i] = operands[i].a;
            host_[count + i] = operands[i].b;
            host_[2 * count + i] = operands[i].c;
        }
        device_.upload(host_);
        return device_.ptr();
    }
};
struct Engine {
    std::optional<BlasContext> owned_blas;
    gpu::BlasHandle handle;
    PointerTables pointer_arrays;
    size_t scratch_words;
    Buffer<Perm> perms;
    Buffer<double> tmp1;
    double *mpi_dense_payload = nullptr;
    Buffer<VariableOp> device_ops;
    std::vector<VariableOp> descriptions;
    explicit Engine(const BlasContext *context = nullptr) {
        size_t free_bytes = 0, total_bytes = 0;
        check(GPU_RUNTIME(MemGetInfo)(&free_bytes, &total_bytes));
        // The single shared scratch slab is reused across all center and partner
        // batches. Keep headroom for persistent fields and MPI panel buffers.
        scratch_words = std::max<size_t>(1, std::min<size_t>(256u << 20, free_bytes / 32) / sizeof(double));
        if (!context) context = &owned_blas.emplace();
        handle = context->handle();
    }
    void variable(Batch &batch, double beta) {
        descriptions.clear();
        std::uint64_t end = 0;
        for (const auto &group : batch.groups) {
            const auto &s = group.first;
            const auto rows = (std::uint64_t(s[2]) + variable_edge - 1) / variable_edge;
            const auto cols = (std::uint64_t(s[3]) + variable_edge - 1) / variable_edge;
            const auto tiles = rows * cols;
            for (const auto &dst : group.second) {
                if (tiles > UINT64_MAX - end)
                    throw std::length_error("GPU contraction variable batch tile overflow");
                end += tiles;
                descriptions.push_back({dst, s[2], s[3], s[4], s[0] != 0, s[1] != 0, end});
            }
        }
        if (descriptions.size() > INT_MAX)
            throw std::length_error("GPU contraction variable batch exceeds LP64 range");
        device_ops.upload(descriptions);
        const unsigned grid = static_cast<unsigned>(std::min<std::uint64_t>(end, 65535));
        GPU_LAUNCH(variable_gemm, dim3(grid), dim3(variable_half, variable_half), 0, 0, device_ops.ptr(),
                   static_cast<int>(descriptions.size()), end, beta);
        check(GPU_RUNTIME(GetLastError)());

        batch.groups.clear();
    }
    void run(Batch &batch, double beta) {
        if (batch.groups.size() > 1) {
            variable(batch, beta);
            return;
        }
        const double one = 1;
        for (const auto &group : batch.groups) {
            const auto &s = group.first;
            const auto &ops = group.second;
            const int m = s[2], n = s[3], k = s[4];
            const auto ta = s[0] ? gpu::transpose : gpu::no_transpose,
                       tb = s[1] ? gpu::transpose : gpu::no_transpose;
            const size_t count = ops.size();
            auto ap = pointer_arrays.upload(ops), bp = ap + count;
            auto cp = const_cast<double **>(bp + count);
            blas(GPU_BLAS(DgemmBatched)(handle, tb, ta, n, m, k, &one, bp, s[1] ? k : n, ap, s[0] ? m : k,
                                        &beta, cp, n, static_cast<int>(count)));
        }
        batch.groups.clear();
    }
    void swap(const std::vector<Perm> &list) {
        if (list.empty())
            return;
        perms.upload(list);
        for (size_t start = 0; start < list.size(); start += 65535) {
            const size_t chunk = std::min<size_t>(65535, list.size() - start);
            size_t largest = 0;
            for (size_t i = start; i < start + chunk; ++i)
                largest = std::max(largest, size_t(list[i].x) * list[i].y * list[i].z);
            dim3 blocks(std::max<size_t>(1, std::min<size_t>(65535, (largest + 255) / 256)), chunk);
            GPU_LAUNCH(permute, blocks, dim3(256), 0, 0, perms.ptr() + start);
            check(GPU_RUNTIME(GetLastError)());
        }
    }
};
struct BasisPair {
    int orbitals, auxiliaries;
};
std::vector<BasisPair> basis_on(const Atoms &atoms, const Sizes &ao, const Sizes &aux) {
    std::vector<BasisPair> result;
    for (int a : atoms)
        result.push_back({static_cast<int>(ao.at(a)), static_cast<int>(aux.at(a))});
    return result;
}
// Route C[b,a] to owner(a,b) once, preserving the tensor's original [aux,b,a] layout.
// Grid::to_owners shares same-owner tensors and exchanges remote tiles in bounded packets.
Map reversed_coefficients(const Grid &grid, const Map &c) {
    Map reversed;
    for (const auto &[key, tile] : c)
        reversed.emplace(std::make_pair(key.second, key.first), tile);
    return grid.to_owners(reversed);
}

enum class Product { X, Y, HC, CT };

// The C256 replay validated this CT layout on gfx906. Preserve the prior
// dispatch for other shapes, devices, and panels with fewer products.
constexpr int ct_orbitals = 13, ct_auxiliaries = 61;
constexpr std::size_t ct_min_partners = 64, ct_min_products = 8192;

bool supports_ct_pretranspose() {
#if defined(__HIP_PLATFORM_AMD__)
    int device;
    hipDeviceProp_t properties{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&properties, device));
    const std::string_view arch(properties.gcnArchName);
    return arch.substr(0, arch.find(':')) == "gfx906";
#else
    return false;
#endif
}

bool pretranspose_ct_panel(Panel &left, const Panel &right, std::vector<Perm> &transposes, Engine &engine) {
    constexpr int inner = ct_orbitals * ct_auxiliaries;
    constexpr std::size_t tile_words = ct_orbitals * inner;
    const auto words = left.packed.offsets.back();
    const auto partners = right.packed.offsets.back() / tile_words;
    // Each live left tile is reused across all live column partners.
    if (partners < ct_min_partners || words / tile_words <= (ct_min_products - 1) / partners ||
        words > engine.scratch_words)
        return false;
    engine.tmp1.reserve(words);
    transposes.clear();
    for (std::size_t row = 0; row + 1 < left.packed.offsets.size(); ++row)
        if (const auto *src = left.at(row))
            transposes.push_back({src, engine.tmp1.ptr() + left.packed.offsets[row], 1, inner, ct_orbitals, true});
    engine.swap(transposes);
    left.base = engine.tmp1.ptr();
    return true;
}
template <class Left, class Right>
void multiply(const Grid &grid, const Sizes &ao, const Sizes &aux, const Left &first, const Right &second,
              Product kind, Field &result, Engine &engine, bool upper_only = false) {
    const auto rows = basis_on(grid.row_atoms(), ao, aux), cols = basis_on(grid.col_atoms(), ao, aux);
    Panel left, right;
    std::vector<Perm> transposes;
    const auto matches = [](const BasisPair &basis) { return basis.orbitals == ct_orbitals; };
    const bool can_pretranspose = kind == Product::CT && cols.size() >= ct_min_partners &&
        std::all_of(rows.begin(), rows.end(), matches) && std::all_of(cols.begin(), cols.end(), matches) &&
        supports_ct_pretranspose();
    for (int k : grid.atoms()) {
        left.share(grid, first, k, Scope::Row);
        right.share(grid, second, k, Scope::Column);
        const int k_ao = ao.at(k), k_aux = aux.at(k);
        const bool pretransposed = can_pretranspose && k_ao == ct_orbitals && k_aux == ct_auxiliaries &&
            pretranspose_ct_panel(left, right, transposes, engine);
        Batch batch;
        cells(grid, [&](size_t id, size_t x, size_t y, int a, int b) {
            const auto *l = left.at(x), *r = right.at(y);
            if ((upper_only && a > b) || !l || !r)
                return;
            int m = rows[x].orbitals, n = cols[y].orbitals, inner = k_ao;
            if (kind == Product::Y) {
                batch.add(false, true, cols[y].auxiliaries * n, m, inner, r, l, result.output(id));
                return;
            }
            if (kind == Product::X)
                m *= rows[x].auxiliaries;
            else
                inner *= k_aux;
            batch.add(kind == Product::CT && !pretransposed, false, m, n, inner, l, r, result.output(id));
        });
        engine.run(batch, 1.0);
    }
}

enum class Weight { BothCenters, GroupedCenters, LeftPartner, RightPartner, Y };
struct WeightedCell {
    int u, v, p, s, q;
    const double *left, *right, *w;
    double *out;
    size_t words;
    const double *other_g = nullptr;
    double *other_h = nullptr;
};
// The left/right scratch belongs to one bounded block of cells. A single
// large physical cell is allowed even when it exceeds the staging target.
class WeightedBatch {
    Engine &engine_;
    Weight kind_;
    std::vector<WeightedCell> cells_;
    size_t words_ = 0;

  public:
    WeightedBatch(Engine &engine, Weight kind) : engine_(engine), kind_(kind) {}
    void push(const WeightedCell &cell) {
        const size_t target = engine_.scratch_words;
        if (!cells_.empty() && (cell.words > target - std::min(target, words_) || cells_.size() >= 32768))
            flush();
        cells_.push_back(cell);
        words_ += cell.words;
    }
    void flush() {
        if (cells_.empty())
            return;
        engine_.tmp1.reserve(words_);
        Batch first, second;
        std::vector<Perm> perms;
        size_t offset = 0;
        for (const auto &e : cells_) {
            auto *tmp = engine_.tmp1.ptr() + offset;
            if (kind_ == Weight::BothCenters || kind_ == Weight::GroupedCenters) {
                // X[u,p,q]^T W[u,v] gives tmp[p,q,v] directly. The C
                // panel is packed once as C[s,q,v], shared by every row.
                first.add(kind_ == Weight::BothCenters, false, e.p * e.q, e.v, e.u, e.left, e.w, tmp);
                second.add(false, true, e.p, e.s, e.q * e.v, tmp, e.right, e.out);
            } else if (kind_ == Weight::LeftPartner) {
                // H_11 contribution: tmp[p,i,v] = C[u,p,i]^T W[u,v].
                first.add(true, false, e.p * e.q, e.v, e.u, e.left, e.w, tmp);
                second.add(true, false, e.q * e.v, e.s, e.p, tmp, e.right, e.out);
                if (e.other_g)
                    second.add(true, false, e.q * e.v, e.s, e.p, tmp, e.other_g, e.other_h);
            } else if (kind_ == Weight::RightPartner) {
                first.add(true, false, e.v, e.p * e.s, e.u, e.w, e.left, tmp);
                perms.push_back({tmp, e.out, e.v, e.p, e.s, false});
            } else {
                first.add(false, false, e.u, e.s * e.p, e.v, e.w, e.left, tmp);
                perms.push_back({tmp, e.out, e.u, e.s, e.p, true});
            }
            offset += e.words;
        }
        engine_.run(first, 0.0);
        engine_.swap(perms);
        engine_.run(second, 1.0);
        cells_.clear();
        words_ = 0;
    }
};

void both_centers(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &reversed_c,
                  const Panel &weight, const Field &x, Field &result, Engine &engine) {
    const auto rows = basis_on(grid.row_atoms(), ao, aux), cols = basis_on(grid.col_atoms(), ao, aux);
    Panel left, right;
    for (int j : grid.atoms()) {
        left.share(grid, x, j, Scope::Row);
        right.share(grid, reversed_c, j, Scope::Column, true);
        WeightedBatch batch(engine, Weight::BothCenters);
        const int q = ao.at(j);
        cells(grid, [&](size_t id, size_t x, size_t y, int, int) {
            auto *l = left.at(x), *r = right.at(y), *wptr = weight.at(id);
            if (!l || !r || !wptr)
                return;
            int u = rows[x].auxiliaries, v = cols[y].auxiliaries, p = rows[x].orbitals,
                s = cols[y].orbitals;
            batch.push({u, v, p, s, q, l, r, wptr, result.output(id), size_t(v) * p * q});
        });
        batch.flush();
    }
}

void weighted_right(const Grid &grid, const Sizes &ao, const Sizes &aux, const Panel &weight,
                    const Field &x, Field &h, Engine &engine) {
    WeightedBatch batch(engine, Weight::RightPartner);
    cells(grid, [&](size_t id, size_t, size_t, int a, int b) {
        if (!x.at(id) || !weight.at(id)) return;
        const int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
        batch.push({u, v, p, s, 0, x.at(id), nullptr, weight.at(id), h.output(id), size_t(v) * p * s});
    });
    batch.flush();
}

size_t add_h11(const Grid &grid, const Sizes &ao, const Sizes &aux, const CoefficientPanels &reversed_c,
               const Map &w, const Map &g, const Panel &weight, Field &h, Engine &engine,
               const Map *other_g = nullptr, Field *other_h = nullptr) {
    const auto rows = basis_on(grid.row_atoms(), ao, aux), cols = basis_on(grid.col_atoms(), ao, aux);
    size_t products = 0;
    Panel cp, wp, gp, second_gp;
    wp.resident_weights = &weight;
    for (int a : grid.atoms()) {
        cp.share(grid, reversed_c, a, Scope::Row);
        wp.share(grid, w, a, Scope::Column);
        gp.share(grid, g, a, Scope::Column);
        if (other_g) second_gp.share(grid, *other_g, a, Scope::Column);
        WeightedBatch batch(engine, Weight::LeftPartner);
        const int u = aux.at(a), p = ao.at(a);
        cells(grid, [&](size_t id, size_t x, size_t y, int, int) {
            if (!cp.at(x) || !wp.at(y) || !gp.at(y)) return;
            const int v = cols[y].auxiliaries, s = cols[y].orbitals, q = rows[x].orbitals;
            batch.push({u, v, p, s, q, cp.at(x), gp.at(y), wp.at(y), h.output(id), size_t(p) * q * v,
                        other_g ? second_gp.at(y) : nullptr, other_h ? other_h->output(id) : nullptr});
            ++products;
        });
        batch.flush();
    }
    return products;
}
template <class Input>
void weighted_y(const Grid &grid, const Sizes &ao, const Sizes &aux, const Panel &weight, const Input &input,
                Field &out, Engine &engine) {
    WeightedBatch batch(engine, Weight::Y);
    cells(grid, [&](size_t id, size_t, size_t, int a, int b) {
        if (!weight.at(id) || !input.at(id))
            return;
        int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
        batch.push({u, v, p, s, 0, input.at(id), nullptr, weight.at(id), out.output(id), size_t(u) * s * p});
    });
    batch.flush();
}
bool experiment_flag(const char *name) {
    const char *value = std::getenv(name);
    return value && std::string_view(value) == "1";
}

bool supports_dense_fixed(const Grid &grid, const Sizes &ao, const Sizes &aux,
                          const Map &c, const Map &w, const Map &g) {
    const auto &atoms = grid.atoms();
    const size_t n = atoms.size();
    if (grid.nrows() != 1 || grid.ncols() != 1 || n == 0 || n > 128 ||
        c.size() != n*n || w.size() != n*n || g.size() != n*n)
        return false;
    for (int a : atoms)
        if (ao.at(a) != dense22::ao || aux.at(a) != dense22::aux)
            return false;
    // After check_field validates ownership and shapes, n*n entries guarantee
    // that each pair is present, including explicitly stored zero tensors.
    return true;
}

int dense22_panel(const Grid &grid, const Sizes &ao, const Sizes &aux,
                  const Map &c, const Map &w, const Map &g) {
    const char *value = std::getenv("GDLA_DENSE22_PANEL");
    if (!value || *value == '\0' || std::string_view(value) == "0") return 0;
    char *end = nullptr;
    const long width = std::strtol(value, &end, 10);
    if (*end || width <= 0 || width > 128)
        throw std::invalid_argument("GDLA_DENSE22_PANEL must be in [0,128]");
    if (!supports_dense_fixed(grid, ao, aux, c, w, g)) return 0;
    return std::min(static_cast<int>(grid.atoms().size()), static_cast<int>(width));
}

// Tile source/target offsets for [A,B,row,col] versus [(A,row),(B,col)].
// The C128 guard keeps both products and linear indices within signed int.
template<bool ToDense, bool ReverseAtomKeys = false>
__global__ void rearrange_atom_tiles(const double *src, double *dst, int n, int rows, int cols,
                                     int leading_dimension) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n*n*rows*cols) return;
    const int col = index % cols;
    const int row = index / cols % rows;
    const int tile = index / (cols*rows);
    const int a = ReverseAtomKeys ? tile % n : tile / n;
    const int b = ReverseAtomKeys ? tile / n : tile % n;
    const int dense = (a * rows + row) * leading_dimension + b * cols + col;
    if constexpr (ToDense) dst[dense] = src[index];
    else dst[index] = src[dense];
}

double *full_output(const Grid &grid, Field &field) {
    const size_t count = grid.atoms().size() * grid.atoms().size();
    for (size_t slot = 0; slot < count; ++slot) field.output(slot);
    return field.output(0);
}

template<bool ToDense, bool ReverseAtomKeys = false>
void convert_tiles(const double *src, double *dst, int n, int rows, int cols, int ld, dense22::Stream stream) {
    const int count = n * n * rows * cols;
    rearrange_atom_tiles<ToDense, ReverseAtomKeys><<<(count + 255) / 256, 256, 0, stream>>>(
        src, dst, n, rows, cols, ld);
    check(GPU_RUNTIME(GetLastError)());
}

// Pack the left HC or C^T T operand directly in [K, local atom, orbital]
// order. Threads read consecutive entries of each native AO × fused tile
// (fused × AO for C^T T), then write four neighboring atoms together.
template <bool transposed_tile, bool panel_major>
__device__ __forceinline__ void pack_closure_tile(const double *source, double *packed, int atoms, int ld) {
    constexpr int ao = dense22::ao, fused = dense22::aux * ao;
    constexpr int atom_group = 4, chunk = 32, rows = atom_group * ao;
    __shared__ double slab[rows][chunk + 1];
    const int first_k = blockIdx.x * chunk, first_atom = blockIdx.y * atom_group;
    const int panel_atom = blockIdx.z;
    for (int i = threadIdx.x; i < rows * chunk; i += blockDim.x) {
        const int atom = i / (ao * chunk), entry = i % (ao * chunk);
        const int orbital = transposed_tile ? entry % ao : entry / chunk;
        const int k = transposed_tile ? entry / ao : entry % chunk;
        if (first_atom + atom < atoms && first_k + k < fused) {
            // MPI strips arrive panel-first. A local H field has the two atom axes reversed.
            const size_t tile_index = panel_major
                ? size_t(panel_atom) * atoms + first_atom + atom
                : size_t(first_atom + atom) * atoms + panel_atom;
            const auto *tile = source + tile_index * ao * fused;
            slab[atom * ao + orbital][k] = tile[transposed_tile
                ? (first_k + k) * ao + orbital : orbital * fused + first_k + k];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < rows * chunk; i += blockDim.x) {
        const int k = i / rows, row = i % rows;
        if (first_atom * ao + row < atoms * ao && first_k + k < fused) {
            const size_t column = size_t(panel_atom) * fused + first_k + k;
            const size_t offset = panel_major ? (column * atoms + first_atom) * ao : column * ld + first_atom * ao;
            packed[offset + row] = slab[row][k];
        }
    }
}

__global__ void pack_dense_hc(const double *h, double *packed, int atoms, int ld) {
    pack_closure_tile<false, false>(h, packed, atoms, ld);
}

// Experimental dense X for the atom-pair route without a public dense/fixed queue.
void dense_x(const Grid &grid, const Map &g, const Panel &c_tiles, Field &x, Engine &engine) {
    const int n = static_cast<int>(grid.atoms().size()), ao = dense22::ao, compound = ao * dense22::aux;
    const int orbitals = n*ao, fused = n*compound;
    const int g_words = orbitals*orbitals, c_words = fused*orbitals;
    Panel g_tiles;
    g_tiles.set(local_weights(grid, g));
    Buffer<double> ct, gt, xt;
    ct.reserve(c_words);
    gt.reserve(g_words);
    xt.reserve(c_words);
    convert_tiles<true>(c_tiles.base, ct.ptr(), n, compound, ao, orbitals, nullptr);
    convert_tiles<true>(g_tiles.base, gt.ptr(), n, ao, ao, orbitals, nullptr);
    const double one = 1.0, zero = 0.0;
    blas(GPU_BLAS(Dgemm)(engine.handle, gpu::no_transpose, gpu::no_transpose, orbitals, fused, orbitals,
                         &one, gt.ptr(), orbitals, ct.ptr(), orbitals, &zero, xt.ptr(), orbitals));
    convert_tiles<false>(xt.ptr(), full_output(grid, x), n, compound, ao, orbitals, nullptr);
}

// Dense transposes are column-major GDLA matrices. Keep C^T and G^T across
// the four contractions, allocating one rectangular work matrix per product.
class DenseProducts {
    using Matrix = gdla::Matrix<double>;
    static constexpr int ao = dense22::ao, fused = dense22::aux * ao;
    const Grid &grid_;
    ddla::DdlaHandle_t queue_;
    dense22::Stream stream_;
    const int n_;
    const gdla::Axis orbital_axis_, fused_axis_;
    std::shared_ptr<Matrix> ct_;
    Matrix gt_, sigma_;

    void wait_for_fields() const {
        if (stream_) check(GPU_RUNTIME(StreamSynchronize)(nullptr));
    }
    void finish_field() const {
        if (stream_) ddla::DDLA_CHECK(ddla::ddlaSynchronize(queue_));
    }

  public:
    DenseProducts(const Grid &grid, ddla::DdlaHandle_t queue, const Panel &c, const Map &g,
                  const std::shared_ptr<Matrix> &same_c = {})
        : grid_(grid), queue_(queue), stream_(static_cast<dense22::Stream>(ddla::ddlaGetStream(queue))),
          n_(static_cast<int>(grid.atoms().size())),
          orbital_axis_(gdla::Axis::fixed(n_ * ao, ao, grid.atoms())),
          fused_axis_(gdla::Axis::fixed(n_ * fused, fused, grid.atoms())),
          ct_(same_c ? same_c :
              std::make_shared<Matrix>(queue, Storage::Dense, Partition::Fixed, orbital_axis_, fused_axis_)),
          gt_(queue, Storage::Dense, Partition::Fixed, orbital_axis_, orbital_axis_),
          sigma_(queue, Storage::Dense, Partition::Fixed, orbital_axis_, orbital_axis_) {
        Panel g_tiles;
        g_tiles.set(local_weights(grid_, g));
        wait_for_fields();
        if (!same_c)
            convert_tiles<true>(c.base, ct_->dense_data(), n_, fused, ao, ct_->leading_dimension(), stream_);
        convert_tiles<true>(g_tiles.base, gt_.dense_data(), n_, ao, ao, gt_.leading_dimension(), stream_);
        finish_field(); // g_tiles is released on the default stream.
    }

    const Matrix &green_transpose() const { return gt_; }
    const std::shared_ptr<Matrix> &coefficient_transpose() const { return ct_; }

    void green_product(Product kind, Field &field) const {
        const bool y = kind == Product::Y;
        Matrix result(queue_, Storage::Dense, Partition::Fixed, orbital_axis_, fused_axis_);
        wait_for_fields();
        // X[A,B,u,p,j] = (C G)[Aup,Bj]; Y[A,B,v,q,i] = (C G^T)[Bvq,Ai].
        gdla::pgemm(y ? 'T' : 'N', 'N', 1.0, gt_, *ct_, 0.0, result);
        double *tiles = full_output(grid_, field);
        if (y)
            convert_tiles<false, true>(result.dense_data(), tiles, n_, fused, ao, result.leading_dimension(), stream_);
        else
            convert_tiles<false>(result.dense_data(), tiles, n_, fused, ao, result.leading_dimension(), stream_);
        finish_field();
    }

    void add_hc(const Field &h, const Field &out) {
        const bool pack_nt = n_ >= 32 && supports_ct_pretranspose();
        Matrix packed_h(queue_, Storage::Dense, Partition::Fixed,
                        pack_nt ? orbital_axis_ : fused_axis_, pack_nt ? fused_axis_ : orbital_axis_);
        wait_for_fields();
        if (pack_nt) {
            const dim3 blocks((fused + 31) / 32, (n_ + 3) / 4, n_);
            pack_dense_hc<<<blocks, 256, 0, stream_>>>(h.at(0), packed_h.dense_data(), n_,
                                                       packed_h.leading_dimension());
            check(GPU_RUNTIME(GetLastError)());
        } else {
            convert_tiles<true>(h.at(0), packed_h.dense_data(), n_, ao, fused, packed_h.leading_dimension(), stream_);
        }
        convert_tiles<true>(out.at(0), sigma_.dense_data(), n_, ao, ao, sigma_.leading_dimension(), stream_);
        // H[A,K,p,v,s] * C[K,B,v,s,q] adds to the existing term 22.
        gdla::pgemm('N', pack_nt ? 'T' : 'N', 1.0, *ct_, packed_h, 1.0, sigma_);
        finish_field();
    }

    void add_ct(const Field &t, Field &out) {
        Matrix tt(queue_, Storage::Dense, Partition::Fixed, orbital_axis_, fused_axis_);
        wait_for_fields();
        convert_tiles<true>(t.at(0), tt.dense_data(), n_, fused, ao, tt.leading_dimension(), stream_);
        // C[K,A,u,p,i]^T * T[K,B,u,p,j] closes the last term.
        gdla::pgemm('N', 'T', 1.0, tt, *ct_, 1.0, sigma_);
        convert_tiles<false>(sigma_.dense_data(), full_output(grid_, out), n_, ao, ao, sigma_.leading_dimension(), stream_);
        finish_field();
    }
};

// Fold C[A,I,u,p,i] into [A,p,u,I,i] once for the whole B sweep.
__global__ void pack_h11_c(const double *tiles, double *packed, int n, int first_i, int count) {
    constexpr int ao = dense22::ao, aux = dense22::aux;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * count * dense22::tile) return;
    const int i = idx % ao, partner = idx / ao % count;
    const int u = idx / (ao * count) % aux, p = idx / (ao * count * aux) % ao;
    const int a = idx / (count * dense22::tile);
    packed[idx] = tiles[(((a * n + first_i + partner) * aux + u) * ao + p) * ao + i];
}

// For each B, pack the two signed G fields together. Their 26 orbitals
// form columns in the original layout and rows in the transposed layout.
template<bool transposed = false>
__global__ void pack_h11_g(const double *g0, const double *g1, double *packed, int n, int ld) {
    constexpr int ao = dense22::ao;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = n * ao;
    if (idx >= n * 2 * ao * k) return;
    const int b = idx / (2 * ao * k), column = idx / k % (2 * ao);
    const int row = idx % k;
    const int dst = transposed ? (b * k + row) * (2 * ao) + column : idx;
    packed[dst] = (column < ao ? g0 : g1)[row * ld + b * ao + column % ao];
}

// Scatter H11 to the two already-initialized H21 fields. Each output
// element has exactly one writer; all A and p were reduced by the GEMM.
template<bool transposed = false>
__global__ void add_h11_panel(const double *result, double *h0, double *h1,
                              int n, int b, int first_i, int count) {
    constexpr int ao = dense22::ao, aux = dense22::aux;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * count * dense22::tile) return;
    const int s = idx % ao, v = idx / ao % aux, i = idx / (ao * aux) % ao;
    const int partner = idx / dense22::tile % count, sign = idx / (count * dense22::tile);
    const int row = (v * count + partner) * ao + i, col = sign * ao + s;
    const int src = transposed ? row * (2 * ao) + col
                               : (((col * aux + v) * count + partner) * ao + i);
    const int slot = (first_i + partner) * n + b;
    (sign ? h1 : h0)[slot * dense22::tile + (i * aux + v) * ao + s] += result[src];
}

size_t dense_h11_pair(const Grid &grid, const double *c, const double *w, const DenseProducts &d0,
                      const DenseProducts &d1, Field &h0, Field &h1, Engine &engine, bool audit) {
    constexpr int ao = dense22::ao, aux = dense22::aux, tile = dense22::tile;
    const int n = static_cast<int>(grid.atoms().size()), k = n * ao;
    dense22::Stream stream;
    blas(GPU_BLAS(GetStream)(engine.handle, &stream));
    Buffer<double> greens, packed_c, weighted, result;
    const int g_words = n * n * 2 * ao * ao;
    greens.reserve(g_words);

    // Only one B slice of C^T W is live. Reduce the I panel if the complete
    // slice and the packed C would consume more than half of free memory.
    size_t free_bytes, total_bytes;
    check(GPU_RUNTIME(MemGetInfo)(&free_bytes, &total_bytes));
    const size_t bytes_per_i = size_t(2) * (n + 1) * tile * sizeof(double);
    const int width = static_cast<int>(std::clamp<size_t>(free_bytes / 2 / bytes_per_i, 1, n));
    // Pack both signs of G once in the layout used by the closure below.
    const bool transposed = n == 128 && width == n && supports_ct_pretranspose();
    const auto *g0 = d0.green_transpose().dense_data();
    const auto *g1 = d1.green_transpose().dense_data();
    const int ld = d0.green_transpose().leading_dimension();
    if (transposed)
        pack_h11_g<true><<<(g_words+255)/256,256,0,stream>>>(g0, g1, greens.ptr(), n, ld);
    else
        pack_h11_g<false><<<(g_words+255)/256,256,0,stream>>>(g0, g1, greens.ptr(), n, ld);
    check(GPU_RUNTIME(GetLastError)());
    packed_c.reserve(size_t(n) * width * tile);
    weighted.reserve(size_t(n) * width * tile);
    result.reserve(size_t(2) * width * tile);
    const double one = 1.0, zero = 0.0;
    double *out0 = full_output(grid, h0), *out1 = full_output(grid, h1);
    for (int first_i = 0; first_i < n; first_i += width) {
        const int count = std::min(width, n - first_i);
        const int rows = count * ao, m = rows * aux;
        const int words = n * count * tile;
        pack_h11_c<<<(words+255)/256,256,0,stream>>>(c, packed_c.ptr(), n, first_i, count);
        check(GPU_RUNTIME(GetLastError)());
        for (int b = 0; b < n; ++b) {
            // Each (A,p) writes [v,I,i]. Consequently the whole result is
            // already column-major T[(v,I,i),(A,p)], with no T permutation.
            for (int p = 0; p < ao; ++p) {
                blas(GPU_BLAS(DgemmStridedBatched)(engine.handle, gpu::no_transpose, gpu::transpose,
                    rows, aux, aux, &one, packed_c.ptr()+p*m, rows, ao*m,
                    w+b*aux*aux, aux, n*aux*aux, &zero, weighted.ptr()+p*m, rows, ao*m, n));
            }
            const double *gb = greens.ptr() + b*2*ao*k;
            const int blocks = (2*count*tile+255)/256;
            if (transposed) {
                // G^T weighted^T has 26 rows. Scatter its transposed output directly.
                blas(GPU_BLAS(Dgemm)(engine.handle, gpu::no_transpose, gpu::transpose,
                    2*ao, m, k, &one, gb, 2*ao, weighted.ptr(), m, &zero, result.ptr(), 2*ao));
                add_h11_panel<true><<<blocks,256,0,stream>>>(result.ptr(), out0, out1, n, b, first_i, count);
            } else {
                blas(GPU_BLAS(Dgemm)(engine.handle, gpu::no_transpose, gpu::no_transpose,
                    m, 2*ao, k, &one, weighted.ptr(), m, gb, k, &zero, result.ptr(), m));
                add_h11_panel<false><<<blocks,256,0,stream>>>(result.ptr(), out0, out1, n, b, first_i, count);
            }
            check(GPU_RUNTIME(GetLastError)());
        }
    }
    if (audit)
        std::fprintf(stderr, "GDLA_H11_DENSE n=%d i_panel=%d gemms=%d\n",
                     n, width, n * ((n + width - 1) / width));
    return size_t(n) * n * n;
}

// Repack [center,J,v,s,q] into [center,s,J,q,v]. A whole (J,q,v) slice
// can then be treated as the K dimension of one ordinary GEMM.
__global__ void pack_term22_panel(const double *source, double *dest, int n, int first_j, int count) {
    constexpr int ao = dense22::ao, aux = dense22::aux, tile = dense22::tile;
    __shared__ double block[32][33];
    const int center = blockIdx.z / count, j = blockIdx.z % count;
    const int sq0 = blockIdx.x * 32, v0 = blockIdx.y * 32;
    const double *input = source + (center * n + first_j + j) * tile;
    const int sq = sq0 + threadIdx.x;
    for (int r = threadIdx.y; r < 32; r += blockDim.y)
        if (v0 + r < aux && sq < ao * ao)
            block[r][threadIdx.x] = input[(v0 + r) * ao * ao + sq];
    __syncthreads();
    const int v = v0 + threadIdx.x;
    for (int r = threadIdx.y; r < 32; r += blockDim.y) {
        const int orbital_pair = sq0 + r;
        if (orbital_pair < ao * ao && v < aux) {
            const int s = orbital_pair / ao, q = orbital_pair % ao;
            dest[(((center * ao + s) * count + j) * ao + q) * aux + v] = block[threadIdx.x][r];
        }
    }
}

// result[(sign,p),(B,s)] is stored contiguously in (B,s). Several
// J panels contribute to the same Sigma[A,B,p,s] when memory is tight.
template<int parts = 1, bool transposed = false>
__global__ void add_term22_panel(const double *result, double *s0, double *s1, int output_first, int n) {
    constexpr int ao = dense22::ao;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * n * ao * ao) return;
    const int s = idx % ao, b = idx / ao % n;
    const int p = idx / (n * ao) % ao, sign = idx / (n * ao * ao);
    const int offset = transposed ? (b * ao + s) * (2 * ao) + sign * ao + p : idx;
    double value = result[offset];
    for (int part = 1; part < parts; ++part)
        value += result[part * (2 * n * ao * ao) + offset];
    (sign ? s1 : s0)[((output_first + b) * ao + p) * ao + s] += value;
}

constexpr int term22_nn_parts = 32;

// The measured interval uses the existing packed WC, with only X transposed.
// Gate by local geometry so adding atoms or ranks does not alter ownership.
bool use_term22_nn(bool enabled, int panel_atoms, int partners) {
    return enabled && panel_atoms == 32 && partners >= 4 && partners <= 128;
}

__global__ void transpose_term22_x(const double *source, double *out, int k) {
    constexpr int channels = 2 * dense22::ao;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k * channels) out[(i % k) * channels + i / k] = source[i];
}

void term22_nn_product(Engine &engine, const double *wc, const double *x, int orbitals, int k,
                       dense22::Stream stream, Buffer<double> &packed_x, Buffer<double> &partials) {
    constexpr int channels = 2 * dense22::ao;
    const int xwords = k * channels, outputs = orbitals * channels, chunk = k / term22_nn_parts;
    const double one = 1.0, zero = 0.0;
    packed_x.reserve(xwords);
    partials.reserve(size_t(outputs) * term22_nn_parts);
    transpose_term22_x<<<(xwords+255)/256,256,0,stream>>>(x,packed_x.ptr(),k);
    check(GPU_RUNTIME(GetLastError)());
    blas(GPU_BLAS(DgemmStridedBatched)(engine.handle, gpu::no_transpose, gpu::no_transpose,
        channels, orbitals, chunk, &one, packed_x.ptr(), channels, channels*chunk,
        wc, k, chunk, &zero, partials.ptr(), channels, outputs, term22_nn_parts));
}

void dense_term22_pair(const Grid &grid, const double *c, const double *w,
                       const Field &x0, const Field &x1, Field &s0, Field &s1, Engine &engine, bool audit) {
    constexpr int ao = dense22::ao, aux = dense22::aux, tile = dense22::tile;
    const int n = static_cast<int>(grid.atoms().size()), orbitals = n * ao;
    dense22::Stream stream;
    blas(GPU_BLAS(GetStream)(engine.handle, &stream));
    size_t free_bytes, total_bytes;
    check(GPU_RUNTIME(MemGetInfo)(&free_bytes, &total_bytes));
    const size_t bytes_per_j = size_t(2) * (n + 1) * tile * sizeof(double);
    int width = static_cast<int>(std::clamp<size_t>(free_bytes / 2 / bytes_per_j, 1, n));
    const bool tune_panel = n == 128 && supports_ct_pretranspose();
    if (const char *value = std::getenv("GDLA_TERM22_J_PANEL")) {
        char *end = nullptr;
        const long requested = std::strtol(value, &end, 10);
        if (end == value || *end || requested <= 0 || requested > 128)
            throw std::invalid_argument("GDLA_TERM22_J_PANEL must be in [1,128]");
        width = std::min(width, static_cast<int>(requested));
    } else if (tune_panel) {
        // The 32-atom panel outperformed the full-width reduction for C128 on gfx906.
        width = std::min(width, 32);
    }
    Buffer<double> packed_c, weighted, xs, result, transposed_x;
    const bool allow_nn = supports_ct_pretranspose() && !experiment_flag("GDLA_TERM22_DISABLE_NN");
    bool ran_nn = false;
    packed_c.reserve(size_t(n) * width * tile);
    weighted.reserve(size_t(n) * width * tile);
    xs.reserve(size_t(2) * width * tile);
    constexpr int parts = 16;
    const bool split_k = tune_panel && width == 32;
    const int outputs = 2 * n * ao * ao;
    const int reserved_parts = use_term22_nn(allow_nn,width,n) ? term22_nn_parts : (split_k ? parts : 1);
    result.reserve(size_t(outputs) * reserved_parts);
    const double one = 1.0, zero = 0.0;
    double *out0 = full_output(grid, s0), *out1 = full_output(grid, s1);
    const double *x[] = {x0.at(0), x1.at(0)};
    const dim3 threads(32, 8);
    for (int first_j = 0; first_j < n; first_j += width) {
        const int count = std::min(width, n - first_j), k = count * ao * aux;
        const dim3 c_blocks((ao * ao + 31) / 32, (aux + 31) / 32, n * count);
        const dim3 x_blocks(c_blocks.x, c_blocks.y, count);
        pack_term22_panel<<<c_blocks,threads,0,stream>>>(c, packed_c.ptr(), n, first_j, count);
        check(GPU_RUNTIME(GetLastError)());
        for (int a = 0; a < n; ++a) {
            // Raw W[A,B,u,v] is column-major [v,u] and must be transposed.
            // This writes R[B,s,J,q,u]; its (J,q,u) triple is already contiguous.
            blas(GPU_BLAS(DgemmStridedBatched)(engine.handle, gpu::transpose, gpu::no_transpose,
                aux, ao * count * ao, aux, &one, w + a*n*aux*aux, aux, aux*aux,
                packed_c.ptr(), aux, ao*k, &zero, weighted.ptr(), aux, ao*k, n));
            for (int sign = 0; sign < 2; ++sign) {
                pack_term22_panel<<<x_blocks,threads,0,stream>>>(
                    x[sign] + a*n*tile, xs.ptr() + sign*ao*k, n, first_j, count);
                check(GPU_RUNTIME(GetLastError)());
            }
            if (use_term22_nn(allow_nn, count, n)) {
                term22_nn_product(engine,weighted.ptr(),xs.ptr(),orbitals,k,stream,transposed_x,result);
                add_term22_panel<term22_nn_parts,true><<<(outputs+255)/256,256,0,stream>>>(
                    result.ptr(),out0,out1,a*n,n);
                ran_nn = true;
            } else if (split_k) {
                // Different slices of the long (J,q,u) axis are independent
                // until the existing scatter adds their partial sums to Sigma.
                const int chunk = k / parts;
                blas(GPU_BLAS(DgemmStridedBatched)(engine.handle, gpu::transpose, gpu::no_transpose,
                    orbitals, 2*ao, chunk, &one, weighted.ptr(), k, chunk, xs.ptr(), k, chunk,
                    &zero, result.ptr(), orbitals, outputs, parts));
                add_term22_panel<parts><<<(outputs+255)/256,256,0,stream>>>(result.ptr(), out0, out1, a*n, n);
            } else {
                blas(GPU_BLAS(Dgemm)(engine.handle, gpu::transpose, gpu::no_transpose,
                    orbitals, 2*ao, k, &one, weighted.ptr(), k, xs.ptr(), k,
                    &zero, result.ptr(), orbitals));
                add_term22_panel<1><<<(outputs+255)/256,256,0,stream>>>(result.ptr(), out0, out1, a*n, n);
            }
            check(GPU_RUNTIME(GetLastError)());
        }
    }
    if (audit)
        std::fprintf(stderr, "GDLA_TERM22_DENSE n=%d j_panel=%d gemms=%d term22_nn=%d\n",
                     n, width, n * ((n + width - 1) / width), int(ran_nn));
}

#include "detail/mpi_dense_pair.inc"
#include "detail/mpi_dense_products.inc"
#include "detail/term22_3d.inc"

void dense_both_centers(const Grid &grid, int width, const Map &reversed_c, const Panel &weight,
                        const Panel &c_tiles, const Field &x, Field &out, Engine &engine,
                        ddla::DdlaHandle_t queue) {
    const auto &atoms = grid.atoms();
    const int n = static_cast<int>(atoms.size());
    // The packed W[B,v ; A,u] remains on this device across all J and B panels.
    std::optional<gdla::Matrix<double>> wt;
    const bool separate_stream = queue && ddla::ddlaGetStream(queue);
    if (queue) {
        const auto axis = gdla::Axis::fixed(n * dense22::aux, dense22::aux, atoms);
        wt.emplace(queue, Storage::Dense, Partition::Fixed, axis, axis);
        if (separate_stream) ddla::DDLA_CHECK(ddla::ddlaSynchronize(queue));
    }
    dense22::Plan plan(engine.handle, n, width, weight.base, wt ? wt->dense_data() : nullptr,
                       wt ? wt->leading_dimension() : n * dense22::aux);
    Panel right;
    for (size_t j = 0; j < atoms.size(); ++j) {
        if (c_tiles.base)
            plan.add_raw_partner(static_cast<int>(j), x.at(0), c_tiles.base);
        else {
            right.share(grid, reversed_c, atoms[j], Scope::Column, true);
            plan.add_partner(static_cast<int>(j), x.at(0), right.base);
        }
    }
    plan.finish(full_output(grid, out));
    if (separate_stream) check(GPU_RUNTIME(StreamSynchronize)(nullptr));
}

using StageClock = std::chrono::steady_clock;
template<class Stage> double stage_ms(bool profile, Stage work) {
    if (!profile) {
        work();
        return 0.0;
    }
    check(GPU_RUNTIME(DeviceSynchronize)());
    const auto start = StageClock::now();
    work();
    check(GPU_RUNTIME(DeviceSynchronize)());
    return std::chrono::duration<double, std::milli>(StageClock::now()-start).count();
}

// A rank-local device failure can occur between grid.panel collectives.
// Peers may already be blocked inside the next panel, so a new allreduce here
// cannot reliably propagate the error. Report the failing rank and terminate
// the active communicator immediately. Single-rank callers receive the exception.
void fail_peers(const Grid &grid, const char *stage, const char *reason) {
    int size = 0, rank = 0;
    MPI_Comm_size(grid.comm(), &size);
    if (size < 2)
        return;
    MPI_Comm_rank(grid.comm(), &rank);
    std::fprintf(stderr, "LibGDLA atom-pair rank %d failed in %s: %s\n", rank, stage, reason);
    std::fflush(stderr);
    MPI_Abort(grid.comm(), 74);
}
template <class Work> auto run_sweep(const Grid &grid, const char *stage, Work work) -> decltype(work()) {
    try {
        return work();
    } catch (const std::exception &e) {
        fail_peers(grid, stage, e.what());
        throw;
    } catch (...) {
        fail_peers(grid, stage, "unknown failure");
        throw;
    }
}

class DevicePanelScope {
#ifdef GDLA_HAS_PANEL_CCL
    std::optional<rccl_panels::Communicators> transport_;
#endif
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
    static inline thread_local ddla::DdlaHandle_t queue_ = nullptr;
    ddla::DdlaHandle_t previous_ = queue_;
    std::shared_ptr<ddla::DdlaStream> ddla_;
    bool reused_ = false;
    static inline thread_local const DevicePanelScope *active_ccl_ = nullptr;
    const DevicePanelScope *previous_ccl_ = active_ccl_;
    const Grid &grid_;
    int exceptions_ = std::uncaught_exceptions();

    void activate_ddla() {
        queue_ = ddla_.get();
        if (ddla::ddlaGetCommunication(queue_)==ddla::DdlaCommunication::CCL) active_ccl_ = this;
    }

    bool connect_ddla(const Grid &grid, ddla::DdlaCommunication mode) {
        int hit = grid.device_transport() != nullptr;
        MPI_Allreduce(MPI_IN_PLACE, &hit, 1, MPI_INT, MPI_MIN, grid.comm());
        if (hit) {
            ddla_ = grid.device_transport();
            reused_ = true;
            ddla::DDLA_CHECK(ddla::ddlaSetDevice(ddla_.get()));
            activate_ddla();
            return true;
        }

        run_sweep(grid, "LibDDLA panel setup", [&] {
            auto handle = ddla::DdlaHandle_t{};
            ddla::DDLA_CHECK(ddla::ddlaInit(handle, ddla::DdlaBackend::GPU));
            ddla_.reset(handle, [mode](ddla::DdlaHandle_t queue) {
                int finalized = 0;
                if (mode==ddla::DdlaCommunication::CCL) MPI_Finalized(&finalized);
                if (!finalized) ddla::ddlaDestroy(queue);
            });
            int available = ddla::ddlaCommunicationAvailable(handle,mode);
            MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, grid.comm());
            if (!available) {
                ddla_.reset();
                return;
            }
            // Bind the same device as the native Gamma kernels before CCL initialization.
            ddla::DDLA_CHECK(ddla::ddlaSetCommunication(handle, ddla::DdlaCommunication::MPI));
            ddla::DDLA_CHECK(ddla::ddlaSet(handle, grid.comm(), grid.nrows(), grid.ncols(), 'R'));
#ifdef GDLA_HAS_PANEL_CCL
            if (mode==ddla::DdlaCommunication::CCL) {
                int device=-1;
                check(GPU_RUNTIME(GetDevice)(&device));
                if (!rccl_panels::distinct_devices(grid,device)) {
                    ddla_.reset();
                    return;
                }
                ddla::DDLA_CHECK(ddla::ddlaSetCommunication(handle,mode));
            }
#endif
            ddla::DDLA_CHECK(ddla::ddlaSetStream(handle, nullptr));
        });
        if (!ddla_) return false;
        grid.device_transport() = ddla_;
        activate_ddla();
        return true;
    }
#endif

public:
    explicit DevicePanelScope(const Grid &grid)
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
        : grid_(grid)
#endif
    {
        if (grid.size() == 1) return;
#ifdef GDLA_HAS_PANEL_MPI
#ifdef GDLA_HAS_PANEL_CCL
        int use_mpi = 1;
        if (grid.rank() == 0) {
            const char *transport = std::getenv("GDLA_GAMMA_GPU_TRANSPORT");
            use_mpi = !transport || std::string_view(transport) != "ccl";
        }
        MPI_Bcast(&use_mpi, 1, MPI_INT, 0, grid.comm());
        if (use_mpi && connect_ddla(grid,ddla::DdlaCommunication::MPI)) return;
#else
        if (connect_ddla(grid,ddla::DdlaCommunication::MPI)) return;
#endif
#endif
#ifdef GDLA_HAS_PANEL_CCL
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
        if (connect_ddla(grid,ddla::DdlaCommunication::CCL)) return;
#endif
        run_sweep(grid, "GPU panel transport setup", [&] {
            transport_.emplace(grid, true, rccl_panels::Communicators::Lifetime::Grid);
        });
        if (rccl_panels::Communicators::active()) return;
#endif
        throw std::runtime_error("Distributed Gamma GPU contractions require RCCL or NCCL with a distinct GPU "
                                 "per local rank, or a verified GPU-aware MPI build");
    }

    ~DevicePanelScope() {
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
        abort_if_unwinding();
        queue_ = previous_;
        active_ccl_ = previous_ccl_;
#endif
    }

    static void abort_if_unwinding() noexcept {
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
        if (active_ccl_ && std::uncaught_exceptions() > active_ccl_->exceptions_)
            MPI_Abort(active_ccl_->grid_.comm(),74);
#endif
    }

    bool reused() const {
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
        if (ddla_) return reused_;
#endif
#ifdef GDLA_HAS_PANEL_CCL
        return transport_ && transport_->reused();
#else
        return false;
#endif
    }

    bool uses_mpi() const {
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
        return ddla_ && ddla::ddlaGetCommunication(ddla_.get())==ddla::DdlaCommunication::MPI;
#else
        return false;
#endif
    }

#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
    static ddla::DdlaHandle_t queue() { return queue_; }
#endif
};

void abort_panel_unwind() noexcept {
    DevicePanelScope::abort_if_unwinding();
#ifdef GDLA_HAS_PANEL_CCL
    rccl_panels::Communicators::abort_if_unwinding();
#endif
}

void broadcast_panel([[maybe_unused]] double *data, [[maybe_unused]] size_t words,
                     [[maybe_unused]] int root, [[maybe_unused]] bool row) {
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
    if (auto queue = DevicePanelScope::queue()) {
        const auto scope = row ? ddla::DdlaCommScope::Row : ddla::DdlaCommScope::Col;
        ddla::DDLA_CHECK(ddla::ddlaBroadcast(queue, scope, data, words * sizeof(double), root));
        return;
    }
#endif
#ifdef GDLA_HAS_PANEL_CCL
    if (auto *transport = rccl_panels::Communicators::active()) {
        transport->broadcast(data, words, root, row);
        return;
    }
#endif
    throw std::logic_error("Missing transport for a distributed device panel");
}

void exchange_panel([[maybe_unused]] int peer, [[maybe_unused]] const double *send,
                    [[maybe_unused]] double *recv, [[maybe_unused]] size_t words) {
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
    if (auto queue = DevicePanelScope::queue()) {
        ddla::DDLA_CHECK(ddla::ddlaExchange(queue, ddla::DdlaCommScope::Grid, send, recv,
                                            words * sizeof(double), peer));
        return;
    }
#endif
#ifdef GDLA_HAS_PANEL_CCL
    if (auto *transport = rccl_panels::Communicators::active()) {
        transport->exchange_transpose(peer, send, recv, words);
        return;
    }
#endif
    throw std::logic_error("Missing transport for a distributed device exchange");
}

const char *panel_transport_name() {
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
    if (auto queue = DevicePanelScope::queue()) {
        if (ddla::ddlaGetCommunication(queue)==ddla::DdlaCommunication::MPI) return "MPI";
    }
#endif
#ifdef GDLA_HAS_PANEL_CCL
    return rccl_panels::transport_name;
#else
    return "none";
#endif
}

void contract_impl(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                   const Map &g, Map &sigma, int width, bool use_dense_x, ddla::DdlaHandle_t queue,
    DenseFixedCoefficients *resident = nullptr) {
    Engine engine;
    const auto reversed_c = resident ? Map{} : reversed_coefficients(grid, c);
    const auto *device_c = resident ? resident->tiles.base : nullptr;
    CoefficientPanelCounts counts;
    auto *audit = queue && experiment_flag("GDLA_DENSE22_AUDIT") ? &counts : nullptr;
    const CoefficientPanels forward{c, device_c, false, audit}, reversed{reversed_c, device_c, true, audit};
    Field out(grid, [&](int a, int b) { return Shape_Vector{ao.at(a), ao.at(b)}; });
    std::optional<DenseProducts> dense;
    Panel weight;
    weight.set(local_weights(grid, w));
    std::vector<double>().swap(weight.host);
    {
        Field h(grid, [&](int a, int b) { return Shape_Vector{ao.at(a), aux.at(b), ao.at(b)}; });
        {
            Field x(grid, [&](int a, int b) { return Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}; });
            const bool profile = experiment_flag("GDLA_DENSE22_PROFILE");
            if (experiment_flag("GDLA_DENSE22_AUDIT"))
                std::fprintf(stderr, "GDLA_DENSE22_ROUTE panel=%d dense_x=%d dense_fixed=%d\n",
                             width, int(use_dense_x), int(queue != nullptr));
            Panel local_c;
            const Panel &c_tiles = resident ? resident->tiles : local_c;
            const double x_ms = stage_ms(profile, [&] {
                if (use_dense_x) {
                    if (!resident) upload_coefficients(grid, c, local_c);
                    if (queue) {
                        auto previous = resident ? resident->dense_transpose : nullptr;
                        if (previous && previous->grid().handle() != queue) previous.reset();
                        dense.emplace(grid, queue, c_tiles, g, previous);
                        dense->green_product(Product::X, x);
                    } else dense_x(grid, g, c_tiles, x, engine);
                } else multiply(grid, ao, aux, c, g, Product::X, x, engine);
            });
            const double term22_ms = stage_ms(profile, [&] {
                if (width) dense_both_centers(grid, width, reversed_c, weight, c_tiles, x, out, engine, queue);
                else both_centers(grid, ao, aux, reversed_c, weight, x, out, engine);
            });
            if (profile)
                std::fprintf(stderr, "GDLA_DENSE22_STAGE panel=%d dense_x=%d x_ms=%.3f term22_ms=%.3f\n",
                             width, int(use_dense_x), x_ms, term22_ms);
            weighted_right(grid, ao, aux, weight, x, h, engine);
            add_h11(grid, ao, aux, reversed, w, g, weight, h, engine);
        }
        if (dense) dense->add_hc(h, out);
        else multiply(grid, ao, aux, h, forward, Product::HC, out, engine);
    }
    {
        Field t(grid, [&](int a, int b) { return Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}; });
        {
            Field y(grid, [&](int a, int b) { return Shape_Vector{aux.at(b), ao.at(b), ao.at(a)}; });
            if (dense) dense->green_product(Product::Y, y);
            else multiply(grid, ao, aux, g, reversed, Product::Y, y, engine);
            weighted_y(grid, ao, aux, weight, y, t, engine);
        }
        if (dense) dense->add_ct(t, out);
        else multiply(grid, ao, aux, reversed, t, Product::CT, out, engine);
    }
    auto tiles = out.download();
    sigma = detail::release(grid, tiles);
    if (resident && dense) resident->dense_transpose = dense->coefficient_transpose();
    if (audit)
        std::fprintf(stderr, "GDLA_DENSE_C_PANELS resident=%zu uploaded=%zu\n", counts.resident, counts.uploaded);
}

DenseFixedCache dense_coefficients(const Grid &grid, const Map &c, const DenseFixedCache *cache) {
    if (cache && *cache) {
        if (experiment_flag("GDLA_DENSE22_AUDIT")) std::fprintf(stderr, "GDLA_DENSE_C_REUSE\n");
        return *cache;
    }
    auto coefficients = std::make_shared<DenseFixedCoefficients>(grid, c);
    if (experiment_flag("GDLA_DENSE22_AUDIT"))
        std::fprintf(stderr, "GDLA_DENSE_C_UPLOAD bytes=%zu\n", c.size() * dense22::tile * sizeof(double));
    return coefficients;
}
} // namespace

void initialize_device_panels([[maybe_unused]] const Grid &grid) {
#if defined(GDLA_HAS_PANEL_MPI) || defined(GDLA_HAS_PANEL_CCL)
    DevicePanelScope panels(grid);
#endif
}

void contract_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                     const Map &g, Map &sigma) {
    detail::check_basis(grid, ao, aux);
    detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, w, ao, aux, 'W');
    detail::check_field(grid, g, ao, aux, 'G');
    const int width = dense22_panel(grid, ao, aux, c, w, g);
    const bool use_dense_x = width && experiment_flag("GDLA_DENSE22_X");
    DevicePanelScope collectives(grid);
    run_sweep(grid, "atom-pair contraction", [&] {
        contract_impl(grid, ao, aux, c, w, g, sigma, width, use_dense_x, nullptr);
    });
}

struct MpiDenseCoefficients {
    struct DeviceCopies {
        Buffer<double> forward, reversed;
        Buffer<double> panel_payload;
        std::optional<BlasContext> blas_context;
        std::unique_ptr<Term223DCache> term22_3d;
    };
    std::unique_ptr<DeviceCopies> device_copies;
    int device = -1;
    Atoms row_atoms, col_atoms;
    std::vector<Map::key_type> keys;
    std::vector<double> snapshot;

    // The atom-pair setter can share local caller buffers. A suffix generation,
    // pointer identity or a sampled checksum cannot detect all in-place updates.
    bool matches(const Grid &grid, const Map &c, int current_device) const {
        if (device != current_device || c.size() != keys.size() ||
            row_atoms != grid.row_atoms() || col_atoms != grid.col_atoms()) return false;
        size_t i = 0;
        for (const auto &[key, tile] : c) {
            if (key != keys[i] || std::memcmp(tile.ptr(), snapshot.data()+i*dense22::tile,
                                                dense22::tile*sizeof(double)) != 0) return false;
            ++i;
        }
        return true;
    }

    MpiDenseCoefficients(const Grid &grid, const Map &c, int current_device)
        : device(current_device), row_atoms(grid.row_atoms()), col_atoms(grid.col_atoms()) {
        keys.reserve(c.size());
        snapshot.resize(c.size()*dense22::tile);
        for (const auto &[key, tile] : c) {
            std::copy_n(tile.ptr(), dense22::tile, snapshot.data()+keys.size()*dense22::tile);
            keys.push_back(key);
        }
        device_copies = std::make_unique<DeviceCopies>();
        upload_fixed_owned(grid,c,dense22::tile,device_copies->forward);
        upload_fixed_owned(grid,reversed_coefficients(grid,c),dense22::tile,device_copies->reversed);
    }

    ~MpiDenseCoefficients() {
        int previous = -1;
        if (GPU_RUNTIME(GetDevice)(&previous) == gpu::success && previous != device &&
            GPU_RUNTIME(SetDevice)(device) == gpu::success) {
            device_copies.reset();
            (void) GPU_RUNTIME(SetDevice)(previous);
        }
    }
};

static bool compute_mpi_dense_pair(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                   const Map &c, const Map &w, const Map &g0, const Map &g1,
                                   std::array<Map,2> &sigma, MpiDenseCache *cache,
                                   bool term22_only = false) {
    const int n = static_cast<int>(grid.atoms().size());
    int supported = grid.size() > 1 && n <= 256 &&
                    n >= std::max(grid.nrows(),grid.ncols());
    for (int atom : grid.atoms()) {
        const auto p = ao.find(atom), u = aux.find(atom);
        if (p == ao.end() || u == aux.end() || p->second != dense22::ao || u->second != dense22::aux)
            supported = 0;
    }
    MPI_Allreduce(MPI_IN_PLACE,&supported,1,MPI_INT,MPI_MIN,grid.comm());
    if (!supported) return false;
    detail::check_basis(grid,ao,aux);
    detail::check_field(grid,c,ao,aux,'C');
    detail::check_field(grid,w,ao,aux,'W');
    detail::check_field(grid,g0,ao,aux,'G');
    detail::check_field(grid,g1,ao,aux,'G');
    int reuse_setup = 0;
    if (grid.rank() == 0) reuse_setup = !experiment_flag("GDLA_MPI_DENSE_REINIT");
    MPI_Bcast(&reuse_setup,1,MPI_INT,0,grid.comm());
    const Term223DConfig cfg3d = parse_term22_3d_config(grid);
    int profile_flag = 0;
    if (grid.rank() == 0) {
        if (const char *pv = std::getenv("GDLA_TERM22_3D_PROFILE")) {
            if (std::string_view(pv) == "1") profile_flag = 1;
            else if (std::string_view(pv) == "2") profile_flag = 2;
        }
    }
    MPI_Bcast(&profile_flag,1,MPI_INT,0,grid.comm());
    DevicePanelScope transports(grid);
    if (cfg3d.active) {
#ifdef GDLA_HAS_PANEL_CCL
        if (transports.uses_mpi() || !rccl_panels::Communicators::active()) {
            throw std::runtime_error(
                "3D J-parallel Term 22 currently requires RCCL or NCCL device transport with a distinct GPU per rank");
        }
#else
        throw std::runtime_error(
            "3D J-parallel Term 22 requires a build with RCCL or NCCL device transport enabled");
#endif
    }
    run_sweep(grid,"distributed dense signed pair",[&] {
        Term22Profile profile;
        profile.summary = (profile_flag >= 1);
        profile.enabled = (profile_flag == 1);
        if (profile.summary) check(GPU_RUNTIME(DeviceSynchronize)());
        const auto cwcg_t0 = std::chrono::steady_clock::now();
        const int width = mpi_dense_width(grid);
        // The C256, 2x2, J=32 geometry was benchmarked on gfx906.
        const bool c256_gfx906 = n == 256 && grid.nrows() == 2 && grid.ncols() == 2 &&
                                width == 32 && supports_ct_pretranspose();
        // Experiment with inputs independently verified to have symmetric W and G.
        // All ranks must select the same collective order.
        // Phase 1 3D Term 22 disables triangular symmetry optimizations to verify full-matrix contractions.
        int symmetry_options[3]{};
        if (n == 256 && grid.nrows() == 2 && grid.ncols() == 2 && width == 32) {
            symmetry_options[0] = c256_gfx906 && experiment_flag("GDLA_TEST_SYMMETRIC_CWCG");
            symmetry_options[1] = !cfg3d.active && symmetry_options[0] && experiment_flag("GDLA_TEST_TRIANGULAR_TERM22");
            symmetry_options[2] = !cfg3d.active && symmetry_options[1] && experiment_flag("GDLA_TEST_TRIANGULAR_H11");
            MPI_Allreduce(MPI_IN_PLACE,symmetry_options,3,MPI_INT,MPI_MIN,grid.comm());
        }
        const int symmetric_crossed = symmetry_options[0], triangular_term22 = symmetry_options[1];
        const bool triangular_h11 = symmetry_options[2];
        const int cells = static_cast<int>(grid.row_atoms().size()*grid.col_atoms().size());
        constexpr int p=dense22::ao, u=dense22::aux, tile=dense22::tile;
        Buffer<double> local_coeff, local_reversed, weights, g[2], x[2], h[2], out[2];
        if (cache) {
            int device;
            check(GPU_RUNTIME(GetDevice)(&device));
            int changed = !*cache || !(*cache)->matches(grid, c, device);
            MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX, grid.comm());
            if (changed) {
                // The transposed owner may have changed on a different rank.
                // Release the obsolete copies before allocating their replacements.
                cache->reset();
                *cache = std::make_shared<MpiDenseCoefficients>(grid,c,device);
            }
            if (grid.rank() == 0 && experiment_flag("GDLA_DENSE22_AUDIT"))
                std::fprintf(stderr,"GDLA_MPI_DENSE_C_CACHE rebuilt=%d\n",changed);
        } else {
            upload_fixed_owned(grid,c,tile,local_coeff);
            upload_fixed_owned(grid,reversed_coefficients(grid,c),tile,local_reversed);
        }
        const auto &coeff = cache ? (*cache)->device_copies->forward : local_coeff;
        const auto &reversed = cache ? (*cache)->device_copies->reversed : local_reversed;
        BlasContext *context = nullptr;
        bool reused_blas = false;
        if (cache && reuse_setup) {
            auto &saved = (*cache)->device_copies->blas_context;
            reused_blas = saved.has_value();
            context = saved ? &*saved : &saved.emplace();
        }
        Engine engine(context);
        Buffer<double> local_payload;
        if (transports.uses_mpi()) {
            const auto panel_words = [&](bool row) {
                const auto roots = static_cast<size_t>(row ? grid.ncols() : grid.nrows());
                const auto outer = (row ? grid.row_atoms() : grid.col_atoms()).size();
                const auto panel_atoms = static_cast<size_t>(std::min(n, width));
                return ((panel_atoms + roots - 1) / roots) * outer * tile;
            };
            auto &payload = cache ? (*cache)->device_copies->panel_payload : local_payload;
            payload.reserve(std::max(panel_words(true), panel_words(false)));
            engine.mpi_dense_payload = payload.ptr();
        }
        if (experiment_flag("GDLA_DENSE22_AUDIT"))
            std::fprintf(stderr,"GDLA_MPI_DENSE_SETUP rank=%d blas_reused=%d transport_reused=%d\n",
                         grid.rank(),int(reused_blas),int(transports.reused()));
        upload_fixed_owned(grid,w,u*u,weights);
        const Map *greens[2]={&g0,&g1};
        for (int z=0; z<2; ++z) {
            upload_fixed_owned(grid,*greens[z],p*p,g[z]);
            x[z].reserve(size_t(cells)*tile);
            out[z].reserve(size_t(cells)*p*p);
            check(GPU_RUNTIME(Memset)(out[z].ptr(),0,size_t(cells)*p*p*sizeof(double)));
            if (!c256_gfx906)
                mpi_dense_product(grid,coeff.ptr(),g[z].ptr(),Product::X,x[z].ptr(),width,engine);
        }
        if (c256_gfx906) mpi_dense_x_pair(grid,coeff.ptr(),g,x,width,engine);
        if (profile.summary) check(GPU_RUNTIME(DeviceSynchronize)());
        const auto t22_t0 = std::chrono::steady_clock::now();
        if (cfg3d.active) {
#ifdef GDLA_HAS_PANEL_CCL
            auto *c3d_slot = cache ? &(*cache)->device_copies->term22_3d : nullptr;
            mpi_term22_3d(grid,cfg3d,reversed.ptr(),weights.ptr(),x[0].ptr(),x[1].ptr(),
                          out[0].ptr(),out[1].ptr(),width,engine,c3d_slot,profile.summary ? &profile : nullptr);
#endif
        } else {
            mpi_term22(grid,reversed.ptr(),weights.ptr(),x[0].ptr(),x[1].ptr(),out[0].ptr(),out[1].ptr(),
                       width,triangular_term22,engine,profile.summary ? &profile : nullptr);
        }
        if (profile.summary) {
            check(GPU_RUNTIME(DeviceSynchronize)());
            profile.term22_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - t22_t0).count();
        }
        std::array<Map,2> completed;
        if (!term22_only) {
            if (triangular_term22 && !triangular_h11) mirror_mpi_term22(grid,out);
            for (int z=0; z<2; ++z) {
                h[z].reserve(size_t(cells)*tile);
                mpi_local_weighted(cells,weights.ptr(),x[z].ptr(),h[z].ptr(),true,engine);
                x[z].release();
            }
            if (symmetric_crossed) add_mpi_symmetric_crossed(grid,coeff.ptr(),h,out,width,engine);
            mpi_h11(grid,reversed.ptr(),weights.ptr(),g[0].ptr(),g[1].ptr(),h[0].ptr(),h[1].ptr(),
                    width,c256_gfx906,engine);
            for (int z=0; z<2; ++z) {
                mpi_dense_product(grid,h[z].ptr(),coeff.ptr(),Product::HC,out[z].ptr(),width,engine,dense22::ao,dense22::aux,triangular_h11);
                if (!symmetric_crossed) {
                    // Each sign now needs one Y field. Its completed H field can hold T.
                    x[z].reserve(size_t(cells)*tile);
                    mpi_dense_product(grid,g[z].ptr(),reversed.ptr(),Product::Y,x[z].ptr(),width,engine);
                    mpi_local_weighted(cells,weights.ptr(),x[z].ptr(),h[z].ptr(),false,engine);
                    mpi_dense_product(grid,reversed.ptr(),h[z].ptr(),Product::CT,out[z].ptr(),width,engine);
                    x[z].release();
                }
                h[z].release();
            }
            if (triangular_h11) mirror_mpi_term22(grid,out);
        } else {
            x[0].release();
            x[1].release();
        }
        for (int z=0; z<2; ++z) {
            std::vector<double> host(size_t(cells)*p*p);
            check(GPU_RUNTIME(Memcpy)(host.data(),out[z].ptr(),host.size()*sizeof(double),gpu::device_to_host));
            size_t offset=0;
            for (int a:grid.row_atoms()) for (int b:grid.col_atoms()) {
                const double *first=host.data()+offset;
                if (std::any_of(first,first+p*p,[](double v){return v!=0;})) {
                    Tile t(Shape_Vector{p,p});
                    std::copy_n(first,p*p,t.ptr());
                    completed[z].emplace(std::make_pair(a,b),std::move(t));
                }
                offset+=p*p;
            }
        }
        sigma=std::move(completed);
        if (profile.summary) {
            check(GPU_RUNTIME(DeviceSynchronize)());
            profile.total_cwcg_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - cwcg_t0).count();
            profile.report(grid, n, term22_only);
        }
        if (grid.rank()==0 && experiment_flag("GDLA_DENSE22_AUDIT"))
            std::fprintf(stderr,"GDLA_MPI_DENSE_PAIR n=%d grid=%dx%d panel=%d h11_gemm=1 term22_gemm=1 term22_3d=%d grid3d=%dx%dx%d map3d=%s h11_nt=%d x_share=%d symmetric_12=%d triangular_22=%d triangular_11=%d\n",
                         n,grid.nrows(),grid.ncols(),width,int(cfg3d.active),cfg3d.pa,cfg3d.pb,cfg3d.pj,cfg3d.map_name(),int(c256_gfx906),int(c256_gfx906),symmetric_crossed,triangular_term22,int(triangular_h11));
    });
    return true;
}

bool try_contract_mpi_dense_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                        const Map &c, const Map &w, const Map &g0, const Map &g1,
                                        std::array<Map,2> &sigma) {
    return compute_mpi_dense_pair(grid,ao,aux,c,w,g0,g1,sigma,nullptr);
}

bool try_contract_mpi_dense_cached_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                               const Map &c, const Map &w, const Map &g0, const Map &g1,
                                               std::array<Map,2> &sigma, MpiDenseCache &coefficients) {
    return compute_mpi_dense_pair(grid,ao,aux,c,w,g0,g1,sigma,&coefficients);
}

bool try_contract_mpi_term22_only_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                         const Map &c, const Map &w, const Map &g0, const Map &g1,
                                         std::array<Map,2> &sigma, MpiDenseCache *coefficients) {
    return compute_mpi_dense_pair(grid,ao,aux,c,w,g0,g1,sigma,coefficients,true);
}

bool try_contract_dense_fixed_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c,
                                     const Map &w, const Map &g, Map &sigma, ddla::DdlaHandle_t queue,
                                     DenseFixedCache *cache) {
    if (!queue || ddla::ddlaGetBackend(queue) != ddla::DdlaBackend::GPU ||
        ddla::ddlaGetSize(queue) != 1 || !supports_dense_fixed(grid, ao, aux, c, w, g))
        return false;
    detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, w, ao, aux, 'W');
    detail::check_field(grid, g, ao, aux, 'G');
    const int width = std::min(16, static_cast<int>(grid.atoms().size()));
    auto coefficients = cache ? dense_coefficients(grid, c, cache) : DenseFixedCache{};
    contract_impl(grid, ao, aux, c, w, g, sigma, width, true, queue, coefficients.get());
    if (cache) *cache = std::move(coefficients);
    return true;
}

bool try_contract_dense_fixed_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c,
                                     const Map &w, const Map &g, Map &sigma, ddla::DdlaHandle_t queue) {
    return try_contract_dense_fixed_device(grid, ao, aux, c, w, g, sigma, queue, nullptr);
}

bool try_contract_dense_fixed_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                          const Map &c, const Map &w, const Map &g0, const Map &g1,
                                          std::array<Map, 2> &sigma, ddla::DdlaHandle_t queue,
                                          DenseFixedCache *cache) {
    if (!queue || ddla::ddlaGetBackend(queue) != ddla::DdlaBackend::GPU ||
        ddla::ddlaGetSize(queue) != 1 || !supports_dense_fixed(grid, ao, aux, c, w, g0) ||
        !supports_dense_fixed(grid, ao, aux, c, w, g1))
        return false;
    detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, w, ao, aux, 'W');
    detail::check_field(grid, g0, ao, aux, 'G');
    detail::check_field(grid, g1, ao, aux, 'G');
    auto coefficients = dense_coefficients(grid, c, cache);
    const bool audit = experiment_flag("GDLA_DENSE22_AUDIT");
    const int width = std::min(16, static_cast<int>(grid.atoms().size()));
    CoefficientPanelCounts counts;
    const CoefficientPanels reversed{c, coefficients->tiles.base, true, audit ? &counts : nullptr};
    auto transposed_c = coefficients->dense_transpose;
    if (transposed_c && transposed_c->grid().handle() != queue) transposed_c.reset();
    BlasContext *context = nullptr;
    if (cache) {
        auto &saved = coefficients->blas_context;
        if (audit) std::fprintf(stderr,"GDLA_DENSE_PAIR_SETUP blas_reused=%d c_layout_reused=%d\n",
                               int(saved.has_value()),int(bool(transposed_c)));
        context = saved ? &*saved : &saved.emplace();
    }
    Engine engine(context);
    Panel weight;
    weight.set(local_weights(grid, w));
    std::vector<double>().swap(weight.host);
    const Map *greens[] = {&g0, &g1};
    std::array<std::optional<DenseProducts>, 2> dense;
    std::array<std::optional<Field>, 2> h, out;
    auto orbital_shape = [&](int a, int b) { return Shape_Vector{ao.at(a), ao.at(b)}; };
    auto x_shape = [&](int a, int b) { return Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}; };
    auto h_shape = [&](int a, int b) { return Shape_Vector{ao.at(a), aux.at(b), ao.at(b)}; };
    const bool large_term22 = experiment_flag("GDLA_TERM22_DENSE");
    const bool profile_term22 = experiment_flag("GDLA_TERM22_PROFILE");
    double term22_ms = 0.0;
    std::array<std::optional<Field>, 2> x;
    auto finish_x = [&](size_t sign) {
        h[sign].emplace(grid, h_shape);
        weighted_right(grid, ao, aux, weight, *x[sign], *h[sign], engine);
        x[sign].reset();
    };
    for (size_t sign = 0; sign < 2; ++sign) {
        if (audit) std::fprintf(stderr, "GDLA_DENSE22_ROUTE panel=%d dense_x=1 dense_fixed=1\n", width);
        out[sign].emplace(grid, orbital_shape);
        dense[sign].emplace(grid, queue, coefficients->tiles, *greens[sign], transposed_c);
        transposed_c = dense[sign]->coefficient_transpose();
        x[sign].emplace(grid, x_shape);
        dense[sign]->green_product(Product::X, *x[sign]);
        if (!large_term22) {
            term22_ms += stage_ms(profile_term22, [&] {
                dense_both_centers(grid, width, c, weight, coefficients->tiles, *x[sign], *out[sign], engine, queue);
            });
            finish_x(sign);
        }
    }
    if (large_term22) {
        term22_ms = stage_ms(profile_term22, [&] {
            dense_term22_pair(grid, coefficients->tiles.base, weight.base, *x[0], *x[1], *out[0], *out[1], engine, audit);
        });
        finish_x(0);
        finish_x(1);
    }
    if (profile_term22)
        std::fprintf(stderr, "GDLA_TERM22_MS dense=%d milliseconds=%.3f\n", int(large_term22), term22_ms);
    // Both H fields already contain H21. Share C^T W between the two signs.
    const bool large_h11 = experiment_flag("GDLA_H11_DENSE");
    const bool profile_h11 = experiment_flag("GDLA_H11_PROFILE");
    size_t shared = 0;
    const double h11_ms = stage_ms(profile_h11, [&] {
        shared = large_h11
            ? dense_h11_pair(grid, coefficients->tiles.base, weight.base, *dense[0], *dense[1], *h[0], *h[1], engine, audit)
            : add_h11(grid, ao, aux, reversed, w, g0, weight, *h[0], engine, &g1, &*h[1]);
    });
    if (profile_h11) std::fprintf(stderr, "GDLA_H11_MS dense=%d milliseconds=%.3f\n", int(large_h11), h11_ms);
    if (audit) std::fprintf(stderr, "GDLA_H11_PAIR cells=%zu\n", shared);
    for (size_t sign = 0; sign < 2; ++sign) {
        dense[sign]->add_hc(*h[sign], *out[sign]);
        h[sign].reset();
    }
    std::array<Map, 2> result;
    for (size_t sign = 0; sign < 2; ++sign) {
        Field t(grid, x_shape);
        {
            Field y(grid, [&](int a, int b) { return Shape_Vector{aux.at(b), ao.at(b), ao.at(a)}; });
            dense[sign]->green_product(Product::Y, y);
            weighted_y(grid, ao, aux, weight, y, t, engine);
        }
        dense[sign]->add_ct(t, *out[sign]);
        dense[sign].reset();
        auto tiles = out[sign]->download();
        result[sign] = detail::release(grid, tiles);
        out[sign].reset();
    }
    if (audit) {
        // The two signs share the first sign's C panels for the H11 sweep.
        std::fprintf(stderr, "GDLA_DENSE_C_PANELS resident=%zu uploaded=%zu\n", counts.resident, counts.uploaded);
        std::fprintf(stderr, "GDLA_DENSE_C_PANELS resident=0 uploaded=0\n");
    }
    sigma = std::move(result);
    if (cache) {
        coefficients->dense_transpose = std::move(transposed_c);
        *cache = std::move(coefficients);
    }
    return true;
}

namespace {
void chi0_cross(const Grid &grid, const Sizes &ao, const Sizes &aux, const Field &x, const Field &y,
                Field &sum, Engine &engine, bool upper_only = false, bool reverse_y = false) {
    // Chunk the Y permutation; X and the output stay resident throughout.
    struct Cell {
        size_t id;
        int u, v, p, s;
        const double *x;
        const double *y;
    };
    std::vector<Cell> pending;
    size_t words = 0;
    auto flush = [&] {
        if (pending.empty())
            return;
        engine.tmp1.reserve(words);
        std::vector<Perm> permutations;
        Batch batch;
        size_t offset = 0;
        for (auto &cell : pending) {
            auto *dst = engine.tmp1.ptr() + offset;
            const auto v = cell.v, p = cell.p, s = cell.s;
            permutations.push_back({cell.y, dst, v, s, p, true});
            batch.add(false, true, cell.u, v, p * s, cell.x, dst, sum.output(cell.id));
            offset += size_t(v) * p * s;
        }
        engine.swap(permutations);
        engine.run(batch, 1.);
        pending.clear();
        words = 0;
    };
    cells(grid, [&](size_t id, size_t row, size_t col, int a, int b) {
        const auto *xp = x.at(id);
        const auto *yp = y.at(reverse_y ? col*grid.col_atoms().size()+row : id);
        if ((upper_only && a > b) || !xp || !yp)
            return;
        const int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
        const size_t span = size_t(v) * p * s;
        if (words + span > engine.scratch_words || pending.size() >= 32768)
            flush();
        pending.push_back({id, u, v, p, s, xp, yp});
        words += span;
    });
    flush();
}

struct Chi0DirectPanel {
    std::vector<unsigned long long> offsets;
    Buffer<double> data;
};
using Chi0DirectPanels = std::map<int, Chi0DirectPanel>;

void chi0_direct(const Grid &grid, const Sizes &ao, const Sizes &aux, const Field &x, const Map &reversed_c,
                 const Map &gp, Field &sum, Engine &engine,
                 bool upper_only = false, Chi0DirectPanels *panels = nullptr) {
    Panel weight;
    weight.set(local_weights(grid, gp));
    std::vector<double>().swap(weight.host);
    Panel left, right;
    Buffer<double> lp, rp;
    for (int j : grid.atoms()) {
        left.share(grid, x, j, Scope::Row);
        auto *saved = panels ? &(*panels)[j] : nullptr;
        const bool pack_right = !saved || saved->offsets.empty();
        if (pack_right) {
            right.share(grid, reversed_c, j, Scope::Column);
            if (saved) saved->offsets = right.packed.offsets;
        }
        const auto &lo = left.packed.offsets;
        const auto &ro = saved ? saved->offsets : right.packed.offsets;
        auto &right_data = saved ? saved->data : rp;
        lp.reserve(lo.back());
        right_data.reserve(ro.back());
        std::vector<Perm> perms;
        const int q = ao.at(j);
        for (size_t ix = 0; ix < grid.row_atoms().size(); ++ix)
            if (left.at(ix)) {
                int a = grid.row_atoms()[ix];
                perms.push_back({left.at(ix), lp.ptr() + lo[ix], int(aux.at(a)), int(ao.at(a)), q, false});
            }
        for (size_t iy = 0; iy < grid.col_atoms().size(); ++iy)
            if (pack_right && ro[iy] != ro[iy + 1]) {
                int b = grid.col_atoms()[iy];
                perms.push_back({right.at(iy), right_data.ptr() + ro[iy], int(aux.at(b)), int(ao.at(b)), q, true});
            }
        engine.swap(perms);
        WeightedBatch batch(engine, Weight::BothCenters);
        cells(grid, [&](size_t id, size_t ix, size_t iy, int a, int b) {
            if ((upper_only && a > b) || !left.at(ix) || ro[iy] == ro[iy + 1] || !weight.at(id))
                return;
            int u = ao.at(a), p = aux.at(a), v = ao.at(b), s = aux.at(b);
            batch.push({u, v, p, s, q, lp.ptr() + lo[ix], right_data.ptr() + ro[iy], weight.at(id), sum.output(id),
                        size_t(v) * p * q});
        });
        batch.flush();
    }
}

#include "detail/dense_chi0.inc"
} // namespace

void release_chi0_coefficients(const Grid &grid) {
    int present = 0;
    Chi0Coefficients *value = nullptr;
    const int key = chi0_cache_key();
    if (MPI_Comm_get_attr(grid.comm(), key, &value, &present) != MPI_SUCCESS ||
        (present && MPI_Comm_delete_attr(grid.comm(), key) != MPI_SUCCESS))
        throw std::runtime_error("Failed to release the chi0 coefficient cache");
}

Map chi0_atom_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &plus,
                     const Map &minus) {
    DevicePanelScope collectives(grid);
    return run_sweep(grid, "atom pair chi0", [&] {
        bool triangle = false;
        if (const auto plan = dense_chi0_plan(grid, ao, aux, triangle))
            return chi0_dense(grid, ao, aux, *plan, c, plus, minus);
        const bool upper_only = triangle &&
            chi0_symmetric_g(grid, ao, plus, minus, chi0_coefficient_norm(grid, ao, aux, c));
        if (grid.rank() == 0 && experiment_flag("GDLA_DENSE_CHI0_AUDIT"))
            std::fprintf(stderr, "GDLA_TILED_CHI0 atoms=%zu upper_only=%d\n", grid.atoms().size(), int(upper_only));
        Engine engine;
        Field sum(grid, [&](int a, int b) { return Shape_Vector{aux.at(a), aux.at(b)}; });
        const auto reversed_c = reversed_coefficients(grid, c);
        auto accumulate = [&](const Map &gp, const Map &gn) {
            Field x(grid, [&](int a, int b) { return Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}; });
            multiply(grid, ao, aux, c, gn, Product::X, x, engine);
            {
                Field y(grid, [&](int a, int b) { return Shape_Vector{aux.at(b), ao.at(b), ao.at(a)}; });
                // Y(A,B) only feeds the crossed closure at (A,B). Every X(A,J)
                // can still contribute to an upper output through the direct sweep.
                multiply(grid, ao, aux, gp, reversed_c, Product::Y, y, engine, upper_only);
                chi0_cross(grid, ao, aux, x, y, sum, engine, upper_only);
            }
            chi0_direct(grid, ao, aux, x, reversed_c, gp, sum, engine, upper_only);
        };
        accumulate(plus, minus);
        accumulate(minus, plus);
        auto blocks = sum.download();
        auto result = detail::release(grid, blocks);
        if (upper_only) complete_chi0_triangle(grid, result);
        return result;
    });
}

} // namespace gdla::contractions::detail::Pair2D

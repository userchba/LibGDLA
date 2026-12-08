#pragma once

#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include <RI/global/Tensor.hpp>

#include <algorithm>
#include <array>
#include <complex>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <valarray>
#include <vector>

namespace gdla {

enum class Storage { Dense, Tiled };
enum class Partition { Fixed, AtomPair };
// Compatibility selector for the original three constructors.
enum class Format { Dense, Tiled, AtomPair };
enum class Structure { General, Triangular, Hermitian };
enum class Uplo { Upper, Lower };

namespace detail {
template <class T> struct MatrixAccess;

inline void require_device_transport(ddla::DdlaCommunication mode) {
    if (mode != ddla::DdlaCommunication::MPI && mode != ddla::DdlaCommunication::CCL)
        throw std::invalid_argument("LibGDLA GPU matrices require GPU-aware MPI or CCL communication");
}
}

// Borrow a configured LibDDLA handle. The caller owns its lifetime and must
// keep its grid fixed while any associated Grid or Matrix is in use.
class Grid {
public:
    explicit Grid(ddla::DdlaHandle_t handle) : handle_(handle) {
        if (!handle)
            throw std::invalid_argument("Grid requires a configured LibDDLA handle");
        ddla::ddlaGetGridDims(handle_, nrows_, ncols_);
        ddla::ddlaGetGridCoords(handle_, myrow_, mycol_);
        if (nrows_ <= 0 || ncols_ <= 0 || myrow_ < 0 || myrow_ >= nrows_ ||
            mycol_ < 0 || mycol_ >= ncols_ || comm() == MPI_COMM_NULL)
            throw std::invalid_argument("Invalid LibDDLA process grid");
    }

    bool on_device() const {
        return !host_workspace_ && ddla::ddlaGetBackend(handle_) == ddla::DdlaBackend::GPU;
    }
    ddla::DdlaHandle_t handle() const { return handle_; }
    MPI_Comm comm() const { return ddla::ddlaGetCommunicator(handle_); }
    int rank() const { return ddla::ddlaGetRank(handle_); }
    int size() const { return ddla::ddlaGetSize(handle_); }
    int nrows() const { return nrows_; }
    int ncols() const { return ncols_; }
    int myrow() const { return myrow_; }
    int mycol() const { return mycol_; }
    int rank_at(int row, int col) const {
        if (row < 0 || row >= nrows_ || col < 0 || col >= ncols_)
            throw std::out_of_range("Process coordinates outside the grid");
        return ddla::ddlaRcToRank(handle_, row, col);
    }

private:
  template <class T> friend struct detail::MatrixAccess;
  bool host_workspace_ = false;
  ddla::DdlaHandle_t handle_;
  int nrows_, ncols_, myrow_, mycol_;
};

// Logical partition and optional physical atom IDs in ownership order.
// A regular partition retains its nominal block width even if its only
// block is partial, or the logical extent is zero.
class Axis {
public:
    static Axis fixed(int extent, int block, std::vector<int> ids = {}) {
        if (extent < 0 || block <= 0)
            throw std::invalid_argument("Invalid fixed axis extent or block size");
        const int count = extent / block + (extent % block != 0);
        std::vector<int> widths(count, block);
        if (extent % block != 0)
            widths.back() = extent % block;
        return Axis(std::move(widths), std::move(ids), block);
    }

    static Axis atom(std::vector<int> widths, std::vector<int> ids = {}) {
        int regular = widths.empty() ? 1 : widths.front();
        if (!widths.empty() && (widths.back() > regular ||
            !std::all_of(widths.begin(), widths.end() - 1,
                         [regular](int n){ return n == regular; })))
            regular = 0;
        return Axis(std::move(widths), std::move(ids), regular);
    }

    int size() const { return offsets_.back(); }
    int blocks() const { return static_cast<int>(ids_.size()); }
    int fixed_size() const { return fixed_; }
    int offset(int block) const { return offsets_.at(block); }
    int width(int block) const {
        const int begin = offsets_.at(block);
        return offsets_.at(static_cast<std::size_t>(block) + 1) - begin;
    }
    int id(int block) const { return ids_.at(block); }
    int ordinal(int id) const { return ordinals_.at(id); }
    bool aligned(const Axis& other) const { return offsets_ == other.offsets_; }
    bool same_blocks(const Axis& other) const { return aligned(other) && ids_ == other.ids_; }
    bool operator==(const Axis& other) const {
        return fixed_ == other.fixed_ && same_blocks(other);
    }
    bool operator!=(const Axis& other) const { return !(*this == other); }

private:
    Axis(std::vector<int> widths, std::vector<int> ids, int fixed)
        : fixed_(fixed), ids_(std::move(ids)) {
        if (widths.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("Axis exceeds the supported block count");
        if (ids_.empty()) {
            ids_.resize(widths.size());
            std::iota(ids_.begin(), ids_.end(), 0);
        }
        if (ids_.size() != widths.size())
            throw std::invalid_argument("Axis requires one ID per block");
        offsets_.reserve(widths.size() + 1);
        offsets_.push_back(0);
        for (int i = 0; i < blocks(); ++i) {
            if (widths[i] <= 0)
                throw std::invalid_argument("Atom block size must be positive");
            if (offsets_.back() > std::numeric_limits<int>::max() - widths[i])
                throw std::length_error("Axis exceeds the LibDDLA integer range");
            if (!ordinals_.emplace(ids_[i], i).second)
                throw std::invalid_argument("Duplicate block ID in an axis");
            offsets_.push_back(offsets_.back() + widths[i]);
        }
    }

    int fixed_;
    std::vector<int> offsets_, ids_;
    std::map<int,int> ordinals_;
};

template<class T>
RI::Tensor<T> make_tile(int rows, int cols) {
    if (rows <= 0 || cols <= 0)
        throw std::invalid_argument("Stored tiles require positive dimensions");
    const auto nr = static_cast<std::size_t>(rows);
    const auto nc = static_cast<std::size_t>(cols);
    if (nr > std::numeric_limits<std::size_t>::max() / sizeof(T) / nc)
        throw std::length_error("Tile allocation exceeds addressable memory");
    // A newly stored edge or sparse output must start with zero padding.
    return RI::Tensor<T>({nr, nc}, std::make_shared<std::valarray<T>>(T{}, nr * nc));
}

namespace detail {
template<class T> struct MatrixAccess;
template<class T> T conjugate_tile_value(const T& x) { return x; }
template<class R> std::complex<R> conjugate_tile_value(const std::complex<R>& x) {
    return std::conj(x);
}
} // namespace detail

template<class T>
class Matrix {
public:
    using Tile = RI::Tensor<T>;
    using TileMap = std::map<std::pair<int,int>, Tile>;

    Matrix(ddla::DdlaHandle_t handle, Format format, Axis rows, Axis cols,
           Structure structure = Structure::General, Uplo uplo = Uplo::Lower)
        : Matrix(Grid(handle), format, std::move(rows), std::move(cols), structure, uplo) {}

    Matrix(const Grid& grid, Format format, Axis rows, Axis cols,
           Structure structure = Structure::General, Uplo uplo = Uplo::Lower)
        : Matrix(grid, format == Format::Dense ? Storage::Dense : Storage::Tiled,
                 format == Format::AtomPair ? Partition::AtomPair : Partition::Fixed,
                 std::move(rows), std::move(cols), structure, uplo) {}

    Matrix(ddla::DdlaHandle_t handle, Storage storage, Partition partition, Axis rows, Axis cols,
           Structure structure = Structure::General, Uplo uplo = Uplo::Lower)
        : Matrix(Grid(handle), storage, partition, std::move(rows), std::move(cols), structure, uplo) {}

    Matrix(const Grid& grid, Storage storage, Partition partition, Axis rows, Axis cols,
           Structure structure = Structure::General, Uplo uplo = Uplo::Lower)
        : grid_(grid), storage_(storage), partition_(partition), rows_(std::move(rows)), cols_(std::move(cols)),
          structure_(structure), uplo_(uplo), device_dense_(grid.handle()) {
        if (partition_ == Partition::Fixed && (!rows_.fixed_size() || !cols_.fixed_size()))
            throw std::invalid_argument("Fixed partitions require regular axes");
        if (structure_ != Structure::General) {
            if (storage_ == Storage::Dense)
                throw std::invalid_argument("Half storage requires Tiled or AtomPair format");
            if (!rows_.aligned(cols_) ||
                (partition_ == Partition::Fixed && rows_.fixed_size() != cols_.fixed_size()))
                throw std::invalid_argument("Structured matrices need matching tile partitions");
        }
        if (storage_ == Storage::Dense) {
            const int mb = rows_.fixed_size(), nb = cols_.fixed_size();
            if (has_descriptor()) {
                if (mb > std::numeric_limits<int>::max() / grid_.nrows() ||
                    nb > std::numeric_limits<int>::max() / grid_.ncols())
                    throw std::length_error("Dense block span exceeds the descriptor integer range");
                ddla::DDLA_CHECK(ddla::ddlaDescInit(desc_.data(), grid_.handle(), rows_.size(),
                                                    cols_.size(), mb, nb, 0, 0));
                local_rows_ = ddla::num_loc(rows_.size(), mb, grid_.myrow(), 0, grid_.nrows());
                local_cols_ = ddla::num_loc(cols_.size(), nb, grid_.mycol(), 0, grid_.ncols());
            } else {
                row_starts_ = local_starts(rows_, grid_.myrow(), grid_.nrows());
                col_starts_ = local_starts(cols_, grid_.mycol(), grid_.ncols());
                local_rows_ = row_starts_.back();
                local_cols_ = col_starts_.back();
            }
            const auto lld = static_cast<std::size_t>(leading_dimension());
            if (local_cols_ && lld > dense_.max_size() / local_cols_)
                throw std::length_error("Local dense matrix exceeds addressable memory");
            // Some BLAS libraries require a valid pointer even on empty ranks.
            const auto count = std::max<std::size_t>(1, lld * local_cols_);
            if (on_device()) {
                device_dense_.resize(count);
                ddla::DDLA_CHECK(
                    ddla::ddlaMemset(grid_.handle(), device_dense_.data(), 0, count * sizeof(T)));
            } else
                dense_.resize(count);
        }
    }

    // RI::Tensor copies normally share storage. Matrix has value semantics.
    Matrix(const Matrix& x)
        : grid_(x.grid_), storage_(x.storage_), partition_(x.partition_), rows_(x.rows_), cols_(x.cols_), structure_(x.structure_),
          uplo_(x.uplo_), desc_(x.desc_), local_rows_(x.local_rows_), local_cols_(x.local_cols_),
          row_starts_(x.row_starts_), col_starts_(x.col_starts_), dense_(x.dense_), device_dense_(x.grid_.handle()) {
        if (!x.device_dense_.empty())
            copy_buffer(device_dense_, x.device_dense_);
        for (const auto& [key, tile] : x.device_tiles_)
            copy_buffer(device_tiles_.try_emplace(key, grid_.handle()).first->second, tile);
        for (const auto& item : x.tiles_)
            tiles_.emplace(item.first, clone(item.second));
    }
    Matrix(Matrix&&) noexcept = default;
    Matrix& operator=(Matrix&&) noexcept = default;
    Matrix& operator=(const Matrix& other) {
        if (this != &other) *this = Matrix(other);
        return *this;
    }

    const Grid& grid() const { return grid_; }
    Storage storage() const { return storage_; }
    Partition partition() const { return partition_; }
    Format format() const {
        if (storage_ == Storage::Dense) return Format::Dense;
        return partition_ == Partition::Fixed ? Format::Tiled : Format::AtomPair;
    }
    Structure structure() const { return structure_; }
    Uplo uplo() const { return uplo_; }
    const Axis& rows() const { return rows_; }
    const Axis& cols() const { return cols_; }

    int owner(int row, int col) const {
        // Equivalent to LibRI's cyclic assignment of ordered atom slots.
        // ddlaRcToRank also handles column-major process numbering.
        const int row_start = rows_.offset(row);
        const int col_start = cols_.offset(col);
        if (row == rows_.blocks() || col == cols_.blocks())
            throw std::out_of_range("Block index outside matrix");
        if (partition_ == Partition::AtomPair)
            return grid_.rank_at(row % grid_.nrows(), col % grid_.ncols());
        return grid_.rank_at(ddla::indxg2p(row_start, rows_.fixed_size(), 0, grid_.nrows()),
                             ddla::indxg2p(col_start, cols_.fixed_size(), 0, grid_.ncols()));
    }
    bool stored_side(int row, int col) const {
        return structure_ == Structure::General || (uplo_ == Uplo::Lower ? row >= col : row <= col);
    }
    int physical_rows(int row) const {
        return partition_ == Partition::AtomPair ? rows_.width(row) : rows_.fixed_size();
    }
    int physical_cols(int col) const {
        return partition_ == Partition::AtomPair ? cols_.width(col) : cols_.fixed_size();
    }

    bool has_local(int row, int col) const {
        if (owner(row, col) != grid_.rank() || !stored_side(row, col)) return false;
        return storage_ == Storage::Dense ||
               (on_device() ? device_tiles_.count(key(row, col)) : tiles_.count(key(row, col)));
    }

    // The map uses physical IDs; all subscripted tile methods use ordinals.
    // Treat RI tensors exposed by this read-only view as immutable.
    bool on_device() const { return grid_.on_device(); }
    const TileMap& local_tiles() const {
        require_host();
        return tiles_;
    }
    const std::vector<T>& local_dense() const {
        require_dense();
        require_host();
        return dense_;
    }
    std::vector<T>& local_dense() {
        require_dense();
        require_host();
        return dense_;
    }

    // Backend pointers can be passed directly to operations on the grid handle.
    // Dense data is descriptor-local column-major. Sparse tiles are row-major.
    std::size_t local_dense_offset(int row, int col) const {
        require_dense();
        require_owner(row, col);
        return dense_start(row, col);
    }
    std::size_t dense_size() const {
        require_dense();
        return on_device() ? device_dense_.size() : dense_.size();
    }
    const T* dense_data() const {
        require_dense();
        return on_device() ? device_dense_.data() : dense_.data();
    }
    T* dense_data() { return const_cast<T*>(std::as_const(*this).dense_data()); }
    const T* tile_data(int row, int col) const {
        require_owner(row, col);
        if (storage_ == Storage::Dense)
            throw std::logic_error("Use dense_data for Dense");
        if (!has_local(row, col))
            return nullptr;
        return on_device() ? device_tiles_.at(key(row, col)).data() : tiles_.at(key(row, col)).ptr();
    }
    T* tile_data(int row, int col) { return const_cast<T*>(std::as_const(*this).tile_data(row, col)); }
    T* allocate_tile(int row, int col) {
        require_owner(row, col);
        if (storage_ == Storage::Dense || !stored_side(row, col))
            throw std::invalid_argument("Expected a stored sparse tile");
        if (!on_device())
            return detail::MatrixAccess<T>::ensure(*this, row, col).ptr();
        const auto id = key(row, col);
        auto it = device_tiles_.find(id);
        if (it == device_tiles_.end()) {
            ddla::vector<T> buf(grid_.handle(), std::size_t(physical_rows(row)) * physical_cols(col));
            ddla::DDLA_CHECK(ddla::ddlaMemset(grid_.handle(), buf.data(), 0, buf.size() * sizeof(T)));
            it = device_tiles_.emplace(id, std::move(buf)).first;
        }
        return it->second.data();
    }
    template <class F> void for_each_local_tile(F visit) const {
        if (storage_ == Storage::Dense)
            throw std::logic_error("Sparse tile enumeration requires sparse storage");
        auto each = [&](const auto& tiles) {
            for (const auto& item : tiles)
                visit(rows_.ordinal(item.first.first), cols_.ordinal(item.first.second));
        };
        if (on_device())
            each(device_tiles_);
        else
            each(tiles_);
    }
    bool has_descriptor() const {
        return storage_ == Storage::Dense && rows_.fixed_size() && cols_.fixed_size();
    }
    const int* descriptor() const {
        if (!has_descriptor()) throw std::logic_error("DDLA descriptor requires regular dense axes");
        return desc_.data();
    }
    int local_dense_rows() const { require_dense(); return local_rows_; }
    int local_dense_cols() const { require_dense(); return local_cols_; }
    int leading_dimension() const {
        require_dense();
        return has_descriptor() ? desc_[ddla::DDLA_LLD_] : std::max(1, local_rows_);
    }

    // Return an independent, row-major physical tile. Dense edge tiles are
    // padded on extraction. An absent local sparse block has an empty shape.
    Tile local_tile(int row, int col) const {
        require_owner(row, col);
        if (storage_ != Storage::Dense) {
            if (on_device()) {
                const T* src = tile_data(row, col);
                if (!src)
                    return {};
                auto out = make_tile<T>(physical_rows(row), physical_cols(col));
                transfer(out.ptr(), src, out.data->size());
                return out;
            }
            const auto it = tiles_.find(key(row, col));
            return it == tiles_.end() ? Tile{} : clone(it->second);
        }
        Tile out = make_tile<T>(physical_rows(row), physical_cols(col));
        const auto start = dense_start(row, col);
        if (on_device()) {
            const int nr = rows_.width(row), nc = cols_.width(col);
            std::vector<T> host(std::size_t(nr) * nc);
            copy_dense_tile(host.data(), row, col, false);
            for (int j = 0; j < nc; ++j)
                for (int i = 0; i < nr; ++i)
                    out(i, j) = host[i + std::size_t(j) * nr];
            return out;
        }
        for (int j = 0; j < cols_.width(col); ++j)
            for (int i = 0; i < rows_.width(row); ++i)
                out(i,j) = dense_[start + i + std::size_t(j) * leading_dimension()];
        return out;
    }

    // Import a logical or physically padded rank-local tile. Only valid
    // logical entries of the selected triangle are read from the source.
    void set_tile(int row, int col, const Tile& value) {
        require_owner(row, col);
        if (!stored_side(row, col))
            throw std::invalid_argument("Cannot store a tile outside selected UPLO");
        const int nr = rows_.width(row), nc = cols_.width(col);
        const int pr = physical_rows(row), pc = physical_cols(col);
        if (value.shape.size() != 2 || !value.data ||
            (value.shape[0] != std::size_t(nr) && value.shape[0] != std::size_t(pr)) ||
            (value.shape[1] != std::size_t(nc) && value.shape[1] != std::size_t(pc)) ||
            value.data->size() != value.shape[0] * value.shape[1])
            throw std::invalid_argument("Tile shape does not match matrix partition");
        if (storage_ == Storage::Dense) {
            if (on_device()) {
                std::vector<T> host(std::size_t(nr) * nc);
                for (int j = 0; j < nc; ++j)
                    for (int i = 0; i < nr; ++i)
                        host[i + std::size_t(j) * nr] = value(i, j);
                copy_dense_tile(host.data(), row, col, true);
                return;
            }
            const auto start = dense_start(row, col);
            for (int j = 0; j < nc; ++j)
                for (int i = 0; i < nr; ++i)
                    dense_[start + i + std::size_t(j) * leading_dimension()] = value(i,j);
            return;
        }
        Tile tile = make_tile<T>(pr, pc);
        if (structure_ == Structure::General || row != col) {
            for (int i = 0; i < nr; ++i)
                std::copy_n(value.ptr() + i * value.shape[1], nc, tile.ptr() + std::size_t(i) * pc);
        } else {
            for (int i = 0; i < nr; ++i) {
                tile(i,i) = structure_ == Structure::Hermitian ? T(std::real(value(i,i))) : value(i,i);
                const int first = uplo_ == Uplo::Lower ? 0 : i + 1;
                const int stop = uplo_ == Uplo::Lower ? i : nc;
                for (int j = first; j < stop; ++j) {
                    tile(i,j) = value(i,j);
                    if (structure_ == Structure::Hermitian)
                        tile(j,i) = detail::conjugate_tile_value(value(i,j));
                }
            }
        }
        if (on_device())
            transfer(allocate_tile(row, col), tile.ptr(), tile.data->size());
        else {
            auto inserted = tiles_.try_emplace(key(row, col), std::move(tile));
            if (!inserted.second)
                std::copy_n(tile.ptr(), tile.data->size(), inserted.first->second.ptr());
        }
    }

    void set_tile_by_id(int row_id, int col_id, const Tile& value) {
        set_tile(rows_.ordinal(row_id), cols_.ordinal(col_id), value);
    }

private:
    friend struct detail::MatrixAccess<T>;
    void require_host() const {
        if (on_device())
            throw std::logic_error(
                "GPU matrix: use dense_data, tile_data or local_tile for a host copy");
    }
    void copy_buffer(ddla::vector<T>& dst, const ddla::vector<T>& src) {
        dst.resize(src.size());
        ddla::DDLA_CHECK(
            ddla::ddlaMemcpy(grid_.handle(), dst.data(), src.data(), src.size() * sizeof(T)));
    }
    void transfer(T* dst, const T* src, std::size_t count) const {
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(grid_.handle(), dst, src, count * sizeof(T)));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(grid_.handle()));
    }
    void copy_dense_tile(T* host, int row, int col, bool upload) const {
        const std::size_t width = std::size_t(rows_.width(row)) * sizeof(T);
        const std::size_t pitch = std::size_t(leading_dimension()) * sizeof(T);
        T* device = const_cast<T*>(device_dense_.data()) + dense_start(row, col);
        ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(grid_.handle(), upload ? device : host,
                                            upload ? pitch : width, upload ? host : device,
                                            upload ? width : pitch, width, cols_.width(col)));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(grid_.handle()));
    }
    static Tile clone(const Tile& t) {
        return Tile(t.shape, std::make_shared<std::valarray<T>>(*t.data));
    }
    std::pair<int,int> key(int row, int col) const {
        return {rows_.id(row), cols_.id(col)};
    }
    void require_owner(int row, int col) const {
        if (owner(row, col) != grid_.rank())
            throw std::invalid_argument("Tile belongs to another MPI rank");
    }
    void require_dense() const {
        if (storage_ != Storage::Dense)
            throw std::logic_error("Dense buffer and descriptor require Dense format");
    }
    static std::vector<int> local_starts(const Axis& axis, int coordinate, int processes) {
        std::vector<int> starts{0};
        for (std::size_t i = coordinate; i < static_cast<std::size_t>(axis.blocks()); i += processes)
            starts.push_back(starts.back() + axis.width(static_cast<int>(i)));
        return starts;
    }
    std::size_t dense_start(int row, int col) const {
        if (!has_descriptor())
            return row_starts_[row / grid_.nrows()] +
                   std::size_t(col_starts_[col / grid_.ncols()]) * leading_dimension();
        const int lr = ddla::indxg2l(rows_.offset(row), rows_.fixed_size(), grid_.nrows());
        const int lc = ddla::indxg2l(cols_.offset(col), cols_.fixed_size(), grid_.ncols());
        return lr + std::size_t(lc) * leading_dimension();
    }

    Grid grid_;
    Storage storage_;
    Partition partition_;
    Axis rows_, cols_;
    Structure structure_;
    Uplo uplo_;
    std::array<int, ddla::DDLA_DLEN_> desc_{};
    int local_rows_ = 0, local_cols_ = 0;
    std::vector<int> row_starts_, col_starts_;
    std::vector<T> dense_;
    TileMap tiles_;
    ddla::vector<T> device_dense_;
    std::map<std::pair<int, int>, ddla::vector<T>> device_tiles_;
};

namespace detail {
// Internal writable access for rank-owned entries of sparse storage.
// Callers must preserve zero padding before exposing the matrix to users.
template<class T>
struct MatrixAccess {
    static void publish_host_tiles(Matrix<T>& dst, Matrix<T>& src) {
        for (auto it = dst.tiles_.begin(); it != dst.tiles_.end();) {
            auto updated = src.tiles_.find(it->first);
            if (updated == src.tiles_.end())
                it = dst.tiles_.erase(it);
            else {
                std::copy_n(updated->second.ptr(), updated->second.data->size(), it->second.ptr());
                src.tiles_.erase(updated);
                ++it;
            }
        }
        dst.tiles_.merge(src.tiles_);
    }
    static Grid host_workspace(Grid grid) {
        grid.host_workspace_ = true;
        return grid;
    }
    // A Hermitian input publishes its triangular factor in the same storage.
    static void set_structure(Matrix<T>& m, Structure structure, Uplo uplo) {
        m.structure_ = structure;
        m.uplo_ = uplo;
    }
    static Matrix<T> copy_to(const Matrix<T>& src, Grid grid) {
        Matrix<T> dst(grid, src.storage(), src.partition(), src.rows(), src.cols(), src.structure(), src.uplo());
        if (src.format() == Format::Dense)
            dst.transfer(dst.dense_data(), src.dense_data(), src.dense_size());
        else
            src.for_each_local_tile([&](int i, int j) {
                dst.transfer(dst.allocate_tile(i, j), src.tile_data(i, j),
                             std::size_t(src.physical_rows(i)) * src.physical_cols(j));
            });
        return dst;
    }
    static void erase(Matrix<T>& m, int i, int j) {
        if (m.on_device())
            m.device_tiles_.erase(m.key(i, j));
        else
            m.tiles_.erase(m.key(i, j));
    }
    static RI::Tensor<T>& ensure(Matrix<T>& matrix, int row, int col) {
        if (matrix.storage_ == Storage::Dense || !matrix.stored_side(row, col))
            throw std::logic_error("Tile accumulation requires a stored sparse output block");
        matrix.require_owner(row, col);
        const auto key = matrix.key(row, col);
        auto it = matrix.tiles_.lower_bound(key);
        if (it == matrix.tiles_.end() || it->first != key)
            it = matrix.tiles_.emplace_hint(it, key, make_tile<T>(
                matrix.physical_rows(row), matrix.physical_cols(col)));
        return it->second;
    }
};
} // namespace detail

} // namespace gdla

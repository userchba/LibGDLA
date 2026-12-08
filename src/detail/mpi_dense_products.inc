// Pack a cyclic atom strip into one row-major GEMM operand. Reversed C
// has already changed MPI owner. Only its orbital axes can transpose here.
__global__ void pack_mpi_product(const double *strip, double *matrix, int outer, int count,
                                 int rows, int cols, bool left, bool transpose_tile) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int words = rows * cols;
    if (i >= count * outer * words) return;
    const int matrix_cols = (left ? count : outer) * cols;
    const int matrix_row = i / matrix_cols, matrix_col = i % matrix_cols;
    const int block_row = matrix_row / rows, block_col = matrix_col / cols;
    const int tile = left ? block_col * outer + block_row : block_row * outer + block_col;
    const int row = matrix_row % rows, col = matrix_col % cols;
    matrix[i] = strip[size_t(tile) * words + (transpose_tile ? col * rows + row : row * cols + col)];
}

template <bool transposed_tile>
__global__ void pack_mpi_closure_left(const double *strip, double *packed, int atoms) {
    pack_closure_tile<transposed_tile, true>(strip, packed, atoms, 0);
}

// Restrict Y in column bands and the H11 closure in row bands.
constexpr int dense_product_band = 16;

struct DenseProductBand {
    int first_row, first_col, rows, columns;
};

__global__ void scatter_mpi_product(const double *matrix, double *tiles, int local_rows, int local_cols,
                                    int rows, int cols, bool transpose_tile, bool add,
                                    int row_rank = 0, int col_rank = 0, int row_stride = 0, int col_stride = 0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int words = rows * cols;
    if (i >= local_rows * local_cols * words) return;
    const int tile = i / words, entry = i % words;
    const int a = tile / local_cols, b = tile % local_cols;
    // A zero row stride selects the full product. When restricted, blocks
    // outside the upper triangle need not have initialized GEMM results.
    if (row_stride && row_rank + a*row_stride > col_rank + b*col_stride) return;
    const int row = transpose_tile ? entry % rows : entry / cols;
    const int col = transpose_tile ? entry / rows : entry % cols;
    const size_t matrix_row = size_t(a) * rows + row;
    const int matrix_col = b * cols + col;
    const double value = matrix[matrix_row * (local_cols * cols) + matrix_col];
    if (add) tiles[i] += value;
    else tiles[i] = value;
}

// X=C G, Y=G C^T (stored with transposed orbital axes), HC and C^T T.
// A process row shares left strips and a process column shares right
// strips; every process accumulates its own output matrix across K panels.
void mpi_dense_product(const Grid &grid, const double *first, const double *second, Product kind,
                       double *output, int width, Engine &engine,
                       int ao = dense22::ao, int aux = dense22::aux, bool upper = false) {
    const int fused = aux * ao;
    const bool x = kind == Product::X, y = kind == Product::Y;
    const int rows = x ? fused : ao, cols = y ? fused : ao;
    const int inner = (x || y) ? ao : fused;
    const int local_rows = static_cast<int>(grid.row_atoms().size());
    const int local_cols = static_cast<int>(grid.col_atoms().size());
    const int m = local_rows * rows, n = local_cols * cols;
    const int upper_offset = grid.myrow() > grid.mycol();
    const int atoms = static_cast<int>(grid.atoms().size());
    const double one = 1., zero = 0.;
    // These full K panels selected a much faster vendor NT kernel on gfx906.
    const bool closure_nt = !x && !y && local_rows == local_cols &&
        local_rows >= 32 && local_rows <= 128 && width >= 32 && supports_ct_pretranspose();
    MpiDenseStrip left(engine.mpi_dense_payload), right(engine.mpi_dense_payload);
    Buffer<double> a, b, result;
    result.reserve(size_t(m) * n);

    std::vector<DenseProductBand> bands;
    if (upper && y) {
        const auto &row_ids = grid.row_atoms(), &col_ids = grid.col_atoms();
        for (int first_col = 0; first_col < local_cols; first_col += dense_product_band) {
            const int end = std::min(local_cols, first_col + dense_product_band);
            const auto row_end = std::upper_bound(row_ids.begin(), row_ids.end(), col_ids[end - 1]);
            if (row_end != row_ids.begin())
                bands.push_back({0, first_col * cols, int(row_end - row_ids.begin()) * rows,
                                 (end - first_col) * cols});
        }
    } else if (upper) {
        for (int first = 0; first < local_rows; first += dense_product_band) {
            const int col = first + upper_offset;
            if (col < local_cols)
                bands.push_back({first * rows, col * cols,
                                 std::min(dense_product_band, local_rows - first) * rows,
                                 (local_cols - col) * cols});
        }
    } else {
        bands.push_back({0, 0, m, n});
    }

    for (int begin = 0; begin < atoms; begin += width) {
        const int count = std::min(atoms - begin, width), k = count * inner;
        const double *left_tiles = left.get(grid, first, rows * inner, true, begin, count);
        const double *right_tiles = right.get(grid, second, inner * cols, false, begin, count);
        a.reserve(size_t(m) * k);
        b.reserve(size_t(k) * n);
        const bool transpose_left = closure_nt && count == 32;
        if (transpose_left) {
            const dim3 blocks((fused + 31) / 32, (local_rows + 3) / 4, count);
            if (kind == Product::CT)
                pack_mpi_closure_left<true><<<blocks, 256>>>(left_tiles, a.ptr(), local_rows);
            else
                pack_mpi_closure_left<false><<<blocks, 256>>>(left_tiles, a.ptr(), local_rows);
        } else {
            pack_mpi_product<<<(m*k+255)/256, 256>>>(left_tiles, a.ptr(), local_rows, count,
                                                      rows, inner, true, kind == Product::CT);
        }
        check(GPU_RUNTIME(GetLastError)());
        pack_mpi_product<<<(k*n+255)/256, 256>>>(right_tiles, b.ptr(), local_cols, count,
                                                  inner, cols, false, y);
        check(GPU_RUNTIME(GetLastError)());
        // B^T A^T is column-major. The alternate pack stores A in column-major order.
        const auto op = transpose_left ? gpu::transpose : gpu::no_transpose;
        const auto *beta = begin == 0 ? &zero : &one;
        for (const auto &band : bands) {
            const auto *left = a.ptr() + (transpose_left ? size_t(band.first_row) : size_t(band.first_row) * k);
            blas(GPU_BLAS(Dgemm)(engine.handle, gpu::no_transpose, op,
                 band.columns, band.rows, k, &one, b.ptr() + band.first_col, n,
                 left, transpose_left ? m : k, beta,
                 result.ptr() + size_t(band.first_row) * n + band.first_col, n));
        }
    }
    scatter_mpi_product<<<(m*n+255)/256, 256>>>(result.ptr(), output, local_rows, local_cols,
                                                rows, cols, y, !x && !y, grid.myrow(), grid.mycol(),
                                                upper ? grid.nrows() : 0, grid.ncols());
    check(GPU_RUNTIME(GetLastError)());
}

// Consume the same packed C strip for both signed X fields. Keep each
// sign's GEMM accumulation in its X buffer and reuse one scratch buffer
// to permute the two completed fields back to atom-pair tile order.
void mpi_dense_x_pair(const Grid &grid, const double *coeff, const Buffer<double> (&g)[2],
                      Buffer<double> (&x)[2], int width, Engine &engine) {
    constexpr int ao = dense22::ao, fused = dense22::aux * ao;
    const int nr = grid.row_atoms().size(), nc = grid.col_atoms().size();
    const int m = nr * fused, n = nc * ao, atoms = grid.atoms().size();
    const double one = 1.0, zero = 0.0;
    MpiDenseStrip left(engine.mpi_dense_payload), right(engine.mpi_dense_payload);
    Buffer<double> packed_c, packed_g, tile_order;
    packed_c.reserve(size_t(m) * width * ao);
    packed_g.reserve(size_t(n) * width * ao);
    tile_order.reserve(size_t(m) * n);
    for (int begin = 0; begin < atoms; begin += width) {
        const int count = std::min(atoms - begin, width), k = count * ao;
        const auto *cs = left.get(grid, coeff, fused * ao, true, begin, count);
        pack_mpi_product<<<(m*k+255)/256,256>>>(cs, packed_c.ptr(), nr, count, fused, ao, true, false);
        check(GPU_RUNTIME(GetLastError)());
        for (int sign = 0; sign < 2; ++sign) {
            const auto *gs = right.get(grid, g[sign].ptr(), ao * ao, false, begin, count);
            pack_mpi_product<<<(k*n+255)/256,256>>>(gs, packed_g.ptr(), nc, count, ao, ao, false, false);
            check(GPU_RUNTIME(GetLastError)());
            blas(GPU_BLAS(Dgemm)(engine.handle, gpu::no_transpose, gpu::no_transpose,
                n, m, k, &one, packed_g.ptr(), n, packed_c.ptr(), k,
                begin == 0 ? &zero : &one, x[sign].ptr(), n));
        }
    }
    for (auto &field : x) {
        scatter_mpi_product<<<(m*n+255)/256,256>>>(
            field.ptr(), tile_order.ptr(), nr, nc, fused, ao, false, false);
        check(GPU_RUNTIME(GetLastError)());
        field.swap(tile_order);
    }
}

__global__ void add_symmetric_crossed_sigma(const double *sigma21, const double *peer,
                                           double *output, int local_atoms) {
    constexpr int ao = dense22::ao;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= local_atoms * local_atoms * ao * ao) return;
    const int q = i % ao, p = i / ao % ao;
    const int b = i / (ao*ao) % local_atoms, a = i / (ao*ao*local_atoms);
    const int mirror = ((b * local_atoms + a) * ao + q) * ao + p;
    output[i] += sigma21[i] + peer[mirror];
}

__global__ void fill_term22_lower(double *output, const double *peer, int local_atoms, int row, int col) {
    constexpr int ao = dense22::ao;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= local_atoms * local_atoms * ao * ao) return;
    const int q = i % ao, p = i / ao % ao;
    const int b = i / (ao*ao) % local_atoms, a = i / (ao*ao*local_atoms);
    if (2*a+row > 2*b+col)
        output[i] = peer[((b * local_atoms + a) * ao + q) * ao + p];
}

// The two off-diagonal ranks exchange complete AO tiles. On a diagonal
// rank the caller can read the local upper tiles directly.
class MpiSigmaTranspose {
    const Grid &grid_;
    int peer_, words_;
    Buffer<double> received_;

public:
    MpiSigmaTranspose(const Grid &grid, int words)
        : grid_(grid), peer_(grid.mycol() * grid.ncols() + grid.myrow()), words_(words) {}

    const double *exchange(const double *local, [[maybe_unused]] const char *stage,
                           [[maybe_unused]] int sign, [[maybe_unused]] bool audit) {
        if (peer_ == grid_.rank() || words_ == 0) return local;
        received_.reserve(words_);
        exchange_panel(peer_, local, received_.ptr(), words_);
        if (audit)
            std::fprintf(stderr,"GDLA_MPI_%s_EXCHANGE rank=%d sign=%d bytes=%zu transport=%s\n",
                         stage,grid_.rank(),sign,size_t(words_) * sizeof(double),panel_transport_name());
        return received_.ptr();
    }
};

void mirror_mpi_term22(const Grid &grid, Buffer<double> (&out)[2]) {
    constexpr int ao = dense22::ao;
    const int local_atoms = grid.row_atoms().size(), words = local_atoms * local_atoms * ao * ao;
    MpiSigmaTranspose transpose(grid,words);
    const bool audit = experiment_flag("GDLA_DENSE22_AUDIT");
    for (int sign = 0; sign < 2; ++sign) {
        auto *local = out[sign].ptr();
        const auto *peer = transpose.exchange(local,"TERM22",sign,audit);
        fill_term22_lower<<<(words+255)/256,256>>>(local,peer,local_atoms,grid.myrow(),grid.mycol());
        check(GPU_RUNTIME(GetLastError)());
    }
}

// Both signs have the same atom ownership. The two off-diagonal ranks
// exchange complete AO tiles, while the diagonal ranks transpose locally.
void add_mpi_symmetric_crossed(const Grid &grid, const double *coeff, Buffer<double> (&h)[2],
                             Buffer<double> (&out)[2], int width, Engine &engine) {
    constexpr int ao = dense22::ao, tile = dense22::tile;
    const int local_atoms = grid.row_atoms().size();
    const int cells = local_atoms * local_atoms, words = cells * ao * ao;
    MpiSigmaTranspose transpose(grid,words);
    Buffer<double> sigma21;
    sigma21.reserve(words);
    const bool audit = experiment_flag("GDLA_DENSE22_AUDIT");
    for (int sign = 0; sign < 2; ++sign) {
        check(GPU_RUNTIME(Memset)(sigma21.ptr(), 0, size_t(words) * sizeof(double)));
        mpi_dense_product(grid,h[sign].ptr(),coeff,Product::HC,sigma21.ptr(),width,engine);
        const auto *mirror = transpose.exchange(sigma21.ptr(),"SIGMA21",sign,audit);
        add_symmetric_crossed_sigma<<<(words+255)/256,256>>>(sigma21.ptr(),mirror,out[sign].ptr(),local_atoms);
        check(GPU_RUNTIME(GetLastError)());
        // Reuse the H21 buffer to accumulate H11 independently.
        check(GPU_RUNTIME(Memset)(h[sign].ptr(),0,size_t(cells)*tile*sizeof(double)));
    }
}

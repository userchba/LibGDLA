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

// Pack the left HC or C^T T strip directly in [K, local atom, orbital]
// order. Threads read consecutive entries of each native AO × fused tile
// (fused × AO for C^T T), then write four neighboring atoms together.
template <bool transposed_tile>
__global__ void pack_mpi_closure_left(const double *strip, double *packed, int atoms) {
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
            const auto *tile = strip + (size_t(panel_atom) * atoms + first_atom + atom) * ao * fused;
            slab[atom * ao + orbital][k] = tile[transposed_tile
                ? (first_k + k) * ao + orbital : orbital * fused + first_k + k];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < rows * chunk; i += blockDim.x) {
        const int k = i / rows, row = i % rows;
        if (first_atom * ao + row < atoms * ao && first_k + k < fused)
            packed[((size_t(panel_atom) * fused + first_k + k) * atoms + first_atom) * ao + row]
                = slab[row][k];
    }
}

__global__ void scatter_mpi_product(const double *matrix, double *tiles, int local_rows, int local_cols,
                                    int rows, int cols, bool transpose_tile, bool add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int words = rows * cols;
    if (i >= local_rows * local_cols * words) return;
    const int tile = i / words, entry = i % words;
    const int row = transpose_tile ? entry % rows : entry / cols;
    const int col = transpose_tile ? entry / rows : entry % cols;
    const size_t matrix_row = (tile / local_cols) * rows + row;
    const int matrix_col = (tile % local_cols) * cols + col;
    const double value = matrix[matrix_row * (local_cols * cols) + matrix_col];
    if (add) tiles[i] += value;
    else tiles[i] = value;
}

// X=C G, Y=G C^T (stored with transposed orbital axes), HC and C^T T.
// A process row shares left strips and a process column shares right
// strips; every process accumulates its own output matrix across K panels.
void mpi_dense_product(const Grid &grid, const double *first, const double *second, Product kind,
                       double *output, int width, Engine &engine) {
    constexpr int ao = dense22::ao, fused = dense22::aux * ao;
    const bool x = kind == Product::X, y = kind == Product::Y;
    const int rows = x ? fused : ao, cols = y ? fused : ao;
    const int inner = (x || y) ? ao : fused;
    const int local_rows = static_cast<int>(grid.row_atoms().size());
    const int local_cols = static_cast<int>(grid.col_atoms().size());
    const int m = local_rows * rows, n = local_cols * cols;
    const int atoms = static_cast<int>(grid.atoms().size());
    const double one = 1., zero = 0.;
    // These full K panels selected a much faster vendor NT kernel on gfx906.
    const bool closure_nt = !x && !y && local_rows == local_cols &&
        local_rows >= 32 && local_rows <= 128 && width >= 32 && supports_ct_pretranspose();
    MpiDenseStrip left, right;
    Buffer<double> a, b, result;
    result.reserve(size_t(m) * n);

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
        blas(GPU_BLAS(Dgemm)(engine.handle, gpu::no_transpose,
             transpose_left ? gpu::transpose : gpu::no_transpose, n, m, k, &one, b.ptr(), n,
             a.ptr(), transpose_left ? m : k, begin == 0 ? &zero : &one, result.ptr(), n));
    }
    scatter_mpi_product<<<(m*n+255)/256, 256>>>(result.ptr(), output, local_rows, local_cols,
                                                rows, cols, y, !x && !y);
    check(GPU_RUNTIME(GetLastError)());
}

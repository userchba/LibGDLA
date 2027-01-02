// Spatial / sparsity-graph super-atom cluster-blocked GPU contraction engine.
// Included inside namespace gdla::contractions::detail::Pair2D in atom_pair_gpu.cpp.

namespace superatom_gpu {

#if defined(__HIP_PLATFORM_AMD__)
using GpuStream = hipStream_t;
using GpuEvent = hipEvent_t;
inline constexpr unsigned int kStreamNonBlocking = hipStreamNonBlocking;
inline constexpr unsigned int kEventDisableTiming = hipEventDisableTiming;
inline void gpu_host_alloc(void **p, size_t bytes) { check(hipHostMalloc(p, bytes, hipHostMallocDefault)); }
inline void gpu_host_free(void *p) noexcept { if (p) (void)hipHostFree(p); }
#else
using GpuStream = cudaStream_t;
using GpuEvent = cudaEvent_t;
inline constexpr unsigned int kStreamNonBlocking = cudaStreamNonBlocking;
inline constexpr unsigned int kEventDisableTiming = cudaEventDisableTiming;
inline void gpu_host_alloc(void **p, size_t bytes) { check(cudaMallocHost(p, bytes)); }
inline void gpu_host_free(void *p) noexcept { if (p) (void)cudaFreeHost(p); }
#endif

struct PinnedDoubleGuard {
    double *ptr = nullptr;
    explicit PinnedDoubleGuard(size_t count) {
        if (count > 0) gpu_host_alloc(reinterpret_cast<void **>(&ptr), count * sizeof(double));
    }
    ~PinnedDoubleGuard() { gpu_host_free(ptr); }
    PinnedDoubleGuard(const PinnedDoubleGuard &) = delete;
    PinnedDoubleGuard &operator=(const PinnedDoubleGuard &) = delete;
};

__global__ void sa_check_tiles_nonzero(const double *mat, size_t cols,
                                       const size_t *r_offs, const int *r_dims, size_t n_r,
                                       const size_t *c_offs, const int *c_dims, size_t n_c,
                                       unsigned char *nonzero_out) {
    const size_t total_tiles = n_r * n_c;
    for (size_t tile_idx = size_t(blockIdx.x); tile_idx < total_tiles; tile_idx += size_t(gridDim.x)) {
        const size_t ri = tile_idx / n_c;
        const size_t ci = tile_idx % n_c;
        const size_t r0 = r_offs[ri], dr = static_cast<size_t>(r_dims[ri]);
        const size_t c0 = c_offs[ci], dc = static_cast<size_t>(c_dims[ci]);
        const size_t total = dr * dc;
        __shared__ int found;
        if (threadIdx.x == 0) found = 0;
        __syncthreads();
        for (size_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
            if (found) break;
            const size_t r = idx / dc, c = idx % dc;
            if (mat[(r0 + r) * cols + (c0 + c)] != 0.0) {
                found = 1;
                break;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) nonzero_out[tile_idx] = static_cast<unsigned char>(found);
    }
}

inline int safe_int(size_t v, const char *what) {
    if (v > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(std::string("Super-atom GPU dimension overflow: ") + what);
    return static_cast<int>(v);
}

inline unsigned int grid1d(size_t count, unsigned int threads = 256) {
    if (count == 0) return 0;
    const size_t blocks = (count + threads - 1) / threads;
    return static_cast<unsigned int>(std::min<size_t>(blocks, 65535u));
}

// ---------- GPU Kernels ----------

__global__ void sa_copy_col_slice(const double *src, size_t rows, size_t src_cols,
                                  size_t col_off, size_t width, double *dst) {
    const size_t total = rows * width;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        const size_t r = idx / width;
        const size_t c = idx % width;
        dst[idx] = src[r * src_cols + col_off + c];
    }
}

// One atom block of a coefficient panel. Without a source it is zero.
struct PackTile {
    size_t src, dst;
    int rows, cols;
};

__global__ void sa_pack_tiles(const double *base, const PackTile *tiles, size_t ntiles,
                              size_t ld, double *dst) {
    for (size_t t = blockIdx.y; t < ntiles; t += gridDim.y) {
        const PackTile d = tiles[t];
        const unsigned int w = d.cols, total = w * static_cast<unsigned int>(d.rows);
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
             i += gridDim.x * blockDim.x)
            dst[d.dst + size_t(i / w) * ld + i % w] = d.src == ~size_t(0) ? 0.0 : base[d.src + i];
    }
}

// Add rows of ncols elements to the columns [dst_col0, dst_col0 + ncols) of dst.
__global__ void sa_scatter_add_row_blocks(const double *src, double *dst,
                                          const size_t *src_row_offs, const size_t *dst_row_offs,
                                          const size_t *row_counts, size_t nblocks, size_t ncols,
                                          size_t dst_ncols, size_t dst_col0) {
    const bool whole = ncols == dst_ncols;
    for (size_t b = blockIdx.y; b < nblocks; b += gridDim.y) {
        const size_t nr = row_counts[b];
        const size_t total = nr * ncols;
        const size_t s0 = src_row_offs[b] * ncols;
        const size_t d0 = dst_row_offs[b] * dst_ncols + dst_col0;
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
             idx += size_t(gridDim.x) * blockDim.x) {
            const size_t at = whole ? idx : (idx / ncols) * dst_ncols + idx % ncols;
            dst[d0 + at] += src[s0 + idx];
        }
    }
}

__global__ void sa_scatter_add_col_blocks(const double *src, double *dst,
                                          const size_t *src_col_offs, const size_t *dst_col_offs,
                                          const size_t *col_counts, size_t nblocks,
                                          size_t nrows, size_t src_ncols, size_t dst_ncols) {
    for (size_t b = blockIdx.y; b < nblocks; b += gridDim.y) {
        const size_t w = col_counts[b];
        const size_t total = nrows * w;
        const size_t sc0 = src_col_offs[b];
        const size_t dc0 = dst_col_offs[b];
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
             idx += size_t(gridDim.x) * blockDim.x) {
            const size_t r = idx / w;
            const size_t c = idx % w;
            dst[r * dst_ncols + dc0 + c] += src[r * src_ncols + sc0 + c];
        }
    }
}

// Gather arbitrary columns from (nrows, src_cols) -> (nrows, dst_cols).
__global__ void sa_gather_cols(const double *src, size_t nrows, size_t src_cols,
                               const size_t *col_idx, size_t dst_cols, double *dst) {
    const size_t total = nrows * dst_cols;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        const size_t r = idx / dst_cols;
        const size_t c = idx % dst_cols;
        dst[idx] = src[r * src_cols + col_idx[c]];
    }
}

// Gather arbitrary rows of the columns [col_off, col_off + width).
__global__ void sa_gather_rows(const double *src, size_t src_cols, const size_t *row_idx, size_t nrows,
                               size_t col_off, size_t width, double *dst) {
    const size_t total = nrows * width;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x)
        dst[idx] = src[row_idx[idx / width] * src_cols + col_off + idx % width];
}

// Add row blocks of ncols elements to the columns col_idx of dst.
__global__ void sa_scatter_add_mapped(const double *src, double *dst, const size_t *src_row_offs,
                                      const size_t *dst_row_offs, const size_t *row_counts, size_t nblocks,
                                      const size_t *col_idx, size_t ncols, size_t dst_ncols) {
    for (size_t b = blockIdx.y; b < nblocks; b += gridDim.y) {
        const size_t total = row_counts[b] * ncols;
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
             idx += size_t(gridDim.x) * blockDim.x)
            dst[(dst_row_offs[b] + idx / ncols) * dst_ncols + col_idx[idx % ncols]] +=
                src[src_row_offs[b] * ncols + idx];
    }
}

// Compact + transpose C_rev[c, kappa](v_c, s_c, A_k) -> C_comp_T(s_c * A_act, v_c).
__global__ void sa_compact_c_rev_trans(const double *src, const int *q_map,
                                       size_t v_c, size_t s_c, size_t A_k, size_t A_act,
                                       double *dst) {
    const size_t total = s_c * A_act * v_c;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        const size_t nu = idx % v_c;
        const size_t sq = idx / v_c;
        const size_t q_act = sq % A_act;
        const size_t s = sq / A_act;
        const int q_src = q_map[q_act];
        dst[idx] = src[(nu * s_c + s) * A_k + static_cast<size_t>(q_src)];
    }
}

// Compact C_rev[c, kappa](v_c, s_c, A_k) -> C_comp(v_c, s_c * A_act) (q_act inner).
__global__ void sa_compact_c_rev_notrans(const double *src, const int *q_map,
                                         size_t v_c, size_t s_c, size_t A_k, size_t A_act,
                                         double *dst) {
    const size_t total = v_c * s_c * A_act;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        const size_t q_act = idx % A_act;
        const size_t vs = idx / A_act;
        const int q_src = q_map[q_act];
        dst[idx] = src[vs * A_k + static_cast<size_t>(q_src)];
    }
}

// Scatter rows of Z_a(p_a, A_act_sub, U_C) into Z_alpha(A_alpha, A_ichunk, U_C) at a_ao + p, rel_i[k].
__global__ void sa_scatter_z_rows(const double *Z_a, double *Z_alpha,
                                  const size_t *rel_i, size_t a_ao, size_t p_a,
                                  size_t A_act_sub, size_t A_ichunk, size_t U_C) {
    const size_t n_rows = p_a * A_act_sub;
    for (size_t row = blockIdx.y; row < n_rows; row += gridDim.y) {
        const size_t p = row / A_act_sub;
        const size_t k = row % A_act_sub;
        const double *s = Z_a + row * U_C;
        double *d = Z_alpha + ((a_ao + p) * A_ichunk + rel_i[k]) * U_C;
        for (size_t u = size_t(blockIdx.x) * blockDim.x + threadIdx.x; u < U_C;
             u += size_t(gridDim.x) * blockDim.x) {
            d[u] = s[u];
        }
    }
}

// Zero-permute, zero-fill-in, ZERO-SPILL Step D-a for chi0_direct:
//   T_c[(u_rel * s_c + s) * A_act + q_act] = sum_{p} X_panel[(r_fused + mu*p_r + p)*A_k + q_map[q_act]] * gp[(r_ao + p)*A_C + c_ao_off + s]
// Uses compile-time 8-wide s-tile so acc[8] lives 100% in VGPRs (zero scratch spill!).
// Launch with blockDim=(64, 4), gridDim=(n_q_tiles * n_s_tiles, min(n_r_chunk * max_u_blocks, 65535)).
__global__ void sa_chi0_direct_step_a(const double *X_panel, const double *gp, double *T_c,
                                      const size_t *row_fused_off, const size_t *row_ao_off,
                                      const size_t *row_aux_off, const int *row_aux, const int *row_ao,
                                      size_t r_beg, size_t n_r_chunk, size_t u_off, size_t max_u_blocks,
                                      size_t A_k, size_t A_C, size_t c_ao_off, size_t s_c,
                                      const int *q_map, size_t A_act, size_t n_q_tiles) {
    const size_t tx = threadIdx.x;
    const size_t ty = threadIdx.y;
    const size_t tid = ty * 64 + tx;
    const size_t q_tile = blockIdx.x % n_q_tiles;
    const size_t s_tile = blockIdx.x / n_q_tiles;
    const size_t q_act = q_tile * 64 + tx;
    const int q_src = (q_act < A_act) ? q_map[q_act] : -1;
    const size_t s_base = s_tile * 16;
    const size_t s_cnt = (s_base + 16 <= s_c) ? 16 : (s_c - s_base);

    __shared__ double smem_G[32][16];
    const size_t total_y = n_r_chunk * max_u_blocks;

    for (size_t by = blockIdx.y; by < total_y; by += gridDim.y) {
        const size_t r = r_beg + by / max_u_blocks;
        const size_t mb = by % max_u_blocks;
        const size_t u_r = static_cast<size_t>(row_aux[r]);
        const size_t mu_start = mb * 16;
        if (mu_start >= u_r) continue;
        const size_t mu_end = (mu_start + 16 < u_r) ? (mu_start + 16) : u_r;
        const size_t p_r = static_cast<size_t>(row_ao[r]);
        const size_t r_fused = row_fused_off[r];
        const size_t r_ao = row_ao_off[r];
        const size_t u_rel_base = row_aux_off[r] - u_off;

        for (size_t p_base = 0; p_base < p_r; p_base += 32) {
            const size_t p_cnt = (p_base + 32 <= p_r) ? 32 : (p_r - p_base);
            const size_t g_elems = p_cnt * 16;
            for (size_t idx = tid; idx < g_elems; idx += 256) {
                const size_t dp = idx >> 4;
                const size_t ds = idx & 15;
                smem_G[dp][ds] = (ds < s_cnt)
                    ? gp[(r_ao + p_base + dp) * A_C + c_ao_off + s_base + ds]
                    : 0.0;
            }
            __syncthreads();

            if (q_src >= 0) {
                const size_t q_src_u = static_cast<size_t>(q_src);
                for (size_t mu = mu_start + ty; mu < mu_end; mu += 4) {
                    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
                    double acc4 = 0.0, acc5 = 0.0, acc6 = 0.0, acc7 = 0.0;
                    double acc8 = 0.0, acc9 = 0.0, acc10 = 0.0, acc11 = 0.0;
                    double acc12 = 0.0, acc13 = 0.0, acc14 = 0.0, acc15 = 0.0;
                    const double *x_ptr = X_panel + (r_fused + mu * p_r + p_base) * A_k + q_src_u;
                    for (size_t dp = 0; dp < p_cnt; ++dp) {
                        const double xv = x_ptr[dp * A_k];
                        acc0  += xv * smem_G[dp][0];  acc1  += xv * smem_G[dp][1];
                        acc2  += xv * smem_G[dp][2];  acc3  += xv * smem_G[dp][3];
                        acc4  += xv * smem_G[dp][4];  acc5  += xv * smem_G[dp][5];
                        acc6  += xv * smem_G[dp][6];  acc7  += xv * smem_G[dp][7];
                        acc8  += xv * smem_G[dp][8];  acc9  += xv * smem_G[dp][9];
                        acc10 += xv * smem_G[dp][10]; acc11 += xv * smem_G[dp][11];
                        acc12 += xv * smem_G[dp][12]; acc13 += xv * smem_G[dp][13];
                        acc14 += xv * smem_G[dp][14]; acc15 += xv * smem_G[dp][15];
                    }
                    double *t_ptr = T_c + ((u_rel_base + mu) * s_c + s_base) * A_act + q_act;
                    if (p_base == 0) {
                        if (0  < s_cnt) t_ptr[0  * A_act] = acc0;
                        if (1  < s_cnt) t_ptr[1  * A_act] = acc1;
                        if (2  < s_cnt) t_ptr[2  * A_act] = acc2;
                        if (3  < s_cnt) t_ptr[3  * A_act] = acc3;
                        if (4  < s_cnt) t_ptr[4  * A_act] = acc4;
                        if (5  < s_cnt) t_ptr[5  * A_act] = acc5;
                        if (6  < s_cnt) t_ptr[6  * A_act] = acc6;
                        if (7  < s_cnt) t_ptr[7  * A_act] = acc7;
                        if (8  < s_cnt) t_ptr[8  * A_act] = acc8;
                        if (9  < s_cnt) t_ptr[9  * A_act] = acc9;
                        if (10 < s_cnt) t_ptr[10 * A_act] = acc10;
                        if (11 < s_cnt) t_ptr[11 * A_act] = acc11;
                        if (12 < s_cnt) t_ptr[12 * A_act] = acc12;
                        if (13 < s_cnt) t_ptr[13 * A_act] = acc13;
                        if (14 < s_cnt) t_ptr[14 * A_act] = acc14;
                        if (15 < s_cnt) t_ptr[15 * A_act] = acc15;
                    } else {
                        if (0  < s_cnt) t_ptr[0  * A_act] += acc0;
                        if (1  < s_cnt) t_ptr[1  * A_act] += acc1;
                        if (2  < s_cnt) t_ptr[2  * A_act] += acc2;
                        if (3  < s_cnt) t_ptr[3  * A_act] += acc3;
                        if (4  < s_cnt) t_ptr[4  * A_act] += acc4;
                        if (5  < s_cnt) t_ptr[5  * A_act] += acc5;
                        if (6  < s_cnt) t_ptr[6  * A_act] += acc6;
                        if (7  < s_cnt) t_ptr[7  * A_act] += acc7;
                        if (8  < s_cnt) t_ptr[8  * A_act] += acc8;
                        if (9  < s_cnt) t_ptr[9  * A_act] += acc9;
                        if (10 < s_cnt) t_ptr[10 * A_act] += acc10;
                        if (11 < s_cnt) t_ptr[11 * A_act] += acc11;
                        if (12 < s_cnt) t_ptr[12 * A_act] += acc12;
                        if (13 < s_cnt) t_ptr[13 * A_act] += acc13;
                        if (14 < s_cnt) t_ptr[14 * A_act] += acc14;
                        if (15 < s_cnt) t_ptr[15 * A_act] += acc15;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// v4 Batched fused Step D-a kernel for chi0_direct:
// Processes B_c <= 8 column atoms (S_batch <= 128) in a single pass over X_panel!
// Each thread holds x0..x15 in VGPRs (zero spill) and reuses them across all S_batch columns in LDS.
//   T_batch[(u_rel * S_batch + s) * A_act_u + q_act] =
//     sum_{p} X_panel[(r_fused + mu*p_r + p)*A_k + q_map[q_act]] * gp[(r_ao + p)*A_C + s_col_ao_off[s]]
// Launch with blockDim=(64, 4), gridDim=(n_q_tiles, min(n_r_chunk * max_u_blocks, 65535)).
__global__ void sa_chi0_direct_step_a_batched(
    const double *X_panel, const double *gp, double *T_batch,
    const size_t *row_fused_off, const size_t *row_ao_off,
    const size_t *row_aux_off, const int *row_aux, const int *row_ao,
    size_t r_beg, size_t n_r_chunk, size_t u_off, size_t max_u_blocks,
    size_t A_k, size_t A_C, const size_t *s_col_ao_off, size_t S_batch,
    const int *q_map, size_t A_act_u) {
    const size_t tx = threadIdx.x;
    const size_t ty = threadIdx.y;
    const size_t tid = ty * 64 + tx;
    const size_t q_act = size_t(blockIdx.x) * 64 + tx;
    const int q_src = (q_act < A_act_u) ? q_map[q_act] : -1;
    const size_t S_pad = (S_batch + 7) & ~size_t(7);

    __shared__ double smem_G[16][136];
    const size_t total_y = n_r_chunk * max_u_blocks;

    for (size_t by = blockIdx.y; by < total_y; by += gridDim.y) {
        const size_t r = r_beg + by / max_u_blocks;
        const size_t mb = by % max_u_blocks;
        const size_t u_r = static_cast<size_t>(row_aux[r]);
        const size_t mu_start = mb * 16;
        if (mu_start >= u_r) continue;
        const size_t mu_end = (mu_start + 16 < u_r) ? (mu_start + 16) : u_r;
        const size_t p_r = static_cast<size_t>(row_ao[r]);
        const size_t r_fused = row_fused_off[r];
        const size_t r_ao = row_ao_off[r];
        const size_t u_rel_base = row_aux_off[r] - u_off;

        for (size_t p_base = 0; p_base < p_r; p_base += 16) {
            const size_t p_cnt = (p_base + 16 <= p_r) ? 16 : (p_r - p_base);
            const size_t g_elems = 16 * S_pad;
            for (size_t idx = tid; idx < g_elems; idx += 256) {
                const size_t dp = idx / S_pad;
                const size_t ds = idx % S_pad;
                smem_G[dp][ds] = (dp < p_cnt && ds < S_batch)
                    ? gp[(r_ao + p_base + dp) * A_C + s_col_ao_off[ds]]
                    : 0.0;
            }
            __syncthreads();

            if (q_src >= 0) {
                const size_t q_src_u = static_cast<size_t>(q_src);
                for (size_t mu = mu_start + ty; mu < mu_end; mu += 4) {
                    const double *x_ptr = X_panel + (r_fused + mu * p_r + p_base) * A_k + q_src_u;
                    const double x0  = (0  < p_cnt) ? x_ptr[0  * A_k] : 0.0;
                    const double x1  = (1  < p_cnt) ? x_ptr[1  * A_k] : 0.0;
                    const double x2  = (2  < p_cnt) ? x_ptr[2  * A_k] : 0.0;
                    const double x3  = (3  < p_cnt) ? x_ptr[3  * A_k] : 0.0;
                    const double x4  = (4  < p_cnt) ? x_ptr[4  * A_k] : 0.0;
                    const double x5  = (5  < p_cnt) ? x_ptr[5  * A_k] : 0.0;
                    const double x6  = (6  < p_cnt) ? x_ptr[6  * A_k] : 0.0;
                    const double x7  = (7  < p_cnt) ? x_ptr[7  * A_k] : 0.0;
                    const double x8  = (8  < p_cnt) ? x_ptr[8  * A_k] : 0.0;
                    const double x9  = (9  < p_cnt) ? x_ptr[9  * A_k] : 0.0;
                    const double x10 = (10 < p_cnt) ? x_ptr[10 * A_k] : 0.0;
                    const double x11 = (11 < p_cnt) ? x_ptr[11 * A_k] : 0.0;
                    const double x12 = (12 < p_cnt) ? x_ptr[12 * A_k] : 0.0;
                    const double x13 = (13 < p_cnt) ? x_ptr[13 * A_k] : 0.0;
                    const double x14 = (14 < p_cnt) ? x_ptr[14 * A_k] : 0.0;
                    const double x15 = (15 < p_cnt) ? x_ptr[15 * A_k] : 0.0;

                    double *t_row = T_batch + (u_rel_base + mu) * S_batch * A_act_u + q_act;
                    for (size_t s_base = 0; s_base < S_batch; s_base += 8) {
                        const size_t s_cnt = (s_base + 8 <= S_batch) ? 8 : (S_batch - s_base);
                        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
                        double acc4 = 0.0, acc5 = 0.0, acc6 = 0.0, acc7 = 0.0;
#define SA_FMA_ROW(DP, XV) \
                        acc0 += (XV) * smem_G[DP][s_base + 0]; \
                        acc1 += (XV) * smem_G[DP][s_base + 1]; \
                        acc2 += (XV) * smem_G[DP][s_base + 2]; \
                        acc3 += (XV) * smem_G[DP][s_base + 3]; \
                        acc4 += (XV) * smem_G[DP][s_base + 4]; \
                        acc5 += (XV) * smem_G[DP][s_base + 5]; \
                        acc6 += (XV) * smem_G[DP][s_base + 6]; \
                        acc7 += (XV) * smem_G[DP][s_base + 7];
                        SA_FMA_ROW(0, x0)   SA_FMA_ROW(1, x1)   SA_FMA_ROW(2, x2)   SA_FMA_ROW(3, x3)
                        SA_FMA_ROW(4, x4)   SA_FMA_ROW(5, x5)   SA_FMA_ROW(6, x6)   SA_FMA_ROW(7, x7)
                        SA_FMA_ROW(8, x8)   SA_FMA_ROW(9, x9)   SA_FMA_ROW(10, x10) SA_FMA_ROW(11, x11)
                        SA_FMA_ROW(12, x12) SA_FMA_ROW(13, x13) SA_FMA_ROW(14, x14) SA_FMA_ROW(15, x15)
#undef SA_FMA_ROW
                        double *tp = t_row + s_base * A_act_u;
                        if (p_base == 0) {
                            if (0 < s_cnt) tp[0 * A_act_u] = acc0;
                            if (1 < s_cnt) tp[1 * A_act_u] = acc1;
                            if (2 < s_cnt) tp[2 * A_act_u] = acc2;
                            if (3 < s_cnt) tp[3 * A_act_u] = acc3;
                            if (4 < s_cnt) tp[4 * A_act_u] = acc4;
                            if (5 < s_cnt) tp[5 * A_act_u] = acc5;
                            if (6 < s_cnt) tp[6 * A_act_u] = acc6;
                            if (7 < s_cnt) tp[7 * A_act_u] = acc7;
                        } else {
                            if (0 < s_cnt) tp[0 * A_act_u] += acc0;
                            if (1 < s_cnt) tp[1 * A_act_u] += acc1;
                            if (2 < s_cnt) tp[2 * A_act_u] += acc2;
                            if (3 < s_cnt) tp[3 * A_act_u] += acc3;
                            if (4 < s_cnt) tp[4 * A_act_u] += acc4;
                            if (5 < s_cnt) tp[5 * A_act_u] += acc5;
                            if (6 < s_cnt) tp[6 * A_act_u] += acc6;
                            if (7 < s_cnt) tp[7 * A_act_u] += acc7;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// For 22 orbitals and an 88-column X panel, one block owns one
// (row atom, split-K) tile. Preserve the generic q-block, mu, q order.
// The 121 active lanes each own four outputs. All lanes stage data.
template <int NG, bool Mapped = false>
__global__ void sa_term22_full_panel(const double *x, const double *y, const double *wc,
                                     double *p0, double *p1, const int *nu,
                                     const size_t *uoff, int rows, int split,
                                     int x_ld, const int *map = nullptr, int width = 88,
                                     const size_t *xoff = nullptr) {
    const int id = threadIdx.x, r = blockIdx.x / split, k = blockIdx.x % split;
    const int p = id < 121 ? id / 11 : 0, s = id % 11;
    // Host bounds the chunk (including all 22 * x_ld strides) to INT_MAX.
    const int base = static_cast<int>(uoff[r] - uoff[0]);
    // Selected row atoms are contiguous in WC, but not in X.
    if (xoff) {
        const long long shift = (static_cast<long long>(xoff[r]) - 22LL * base) * x_ld;
        x += shift;
        if (NG == 2) y += shift;
    }
    const int begin = base + nu[r] * k / split, end = base + nu[r] * (k + 1) / split;
    __shared__ double X[22][33], Y[NG == 2 ? 22 : 1][33], W[22][33];
    double a[2][2] = {}, b[2][2] = {};
    const int j = (id % 16) * 2;
    const int active = Mapped ? width : 88;
    double2 vx[3], vy[3], vw[3];
    auto load = [&](int m, int q, int src) {
        #pragma unroll
        for (int z = 0; z < 3; ++z) {
            const int i = id / 16 + z * 8;
            if (i < 22 && q + j < active) {
                const int off = (m * 22 + i) * x_ld + src;
                vx[z] = *reinterpret_cast<const double2 *>(x + off);
                if (NG == 2) vy[z] = *reinterpret_cast<const double2 *>(y + off);
                vw[z] = *reinterpret_cast<const double2 *>(wc + (m * 22 + i) * active + q + j);
            } else {
                vx[z] = vy[z] = vw[z] = make_double2(0, 0);
            }
        }
    };
    for (int q = 0; q < active; q += 32) {
        // The host verifies aligned, consecutive pairs in each active
        // segment. The X panel keeps its stride, WC is already compact.
        const int src = Mapped && q + j < active ? map[q + j] : q + j;
        if (begin < end) load(begin, q, src);
        for (int m = begin; m < end; ++m) {
            #pragma unroll
            for (int z = 0; z < 3; ++z) {
                const int i = id / 16 + z * 8;
                if (i < 22) {
                    X[i][j] = vx[z].x;
                    X[i][j + 1] = vx[z].y;
                    if (NG == 2) {
                        Y[i][j] = vy[z].x;
                        Y[i][j + 1] = vy[z].y;
                    }
                    W[i][j] = vw[z].x;
                    W[i][j + 1] = vw[z].y;
                }
            }
            __syncthreads();
            if (m + 1 < end) load(m + 1, q, src);
            #pragma unroll
            for (int t = 0; t < 32; ++t) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        a[h][l] += X[p + h * 11][t] * W[s + l * 11][t];
                        if (NG == 2) b[h][l] += Y[p + h * 11][t] * W[s + l * 11][t];
                    }
                }
            }
            __syncthreads();
        }
    }
    if (id < 121) {
        for (int h = 0; h < 2; ++h) {
            for (int l = 0; l < 2; ++l) {
                const int idx = ((k * rows + r) * 22 + p + h * 11) * 22 + s + l * 11;
                p0[idx] = a[h][l];
                if (NG == 2) p1[idx] = b[h][l];
            }
        }
    }
}

// Direct chi0: stage all 22 rows of G together. Keep the two original
// partial sums (16 + 6) in registers instead of reading T back from HBM.
__global__ void sa_chi0_full_panel(const double *x, const double *g, double *out,
                                    const size_t *fused, const size_t *ao, const size_t *aux,
                                    const int *nu, size_t rows, size_t blocks_per_row,
                                    size_t ld, const size_t *cols) {
    __shared__ double panel[22][88];
    const unsigned int tid = threadIdx.x;
    const unsigned int q = tid % 88;
    for (size_t b = blockIdx.x; b < rows * blocks_per_row; b += gridDim.x) {
        const size_t r = b / blocks_per_row;
        const int first = (b % blocks_per_row) * 8;
        if (first >= nu[r]) continue;
        for (unsigned int i = tid; i < 22 * 88; i += 176)
            panel[i / 88][i % 88] = g[(ao[r] + i / 88) * ld + cols[i % 88]];
        __syncthreads();
        for (int m = first + tid / 88; m < first + 8 && m < nu[r]; m += 2) {
            const double *xp = x + (fused[r] + size_t(m) * 22) * 88 + q;
            double *dst = out + (aux[r] - aux[0] + m) * 88 * 88 + q;
            double xv[22];
            #pragma unroll
            for (int p = 0; p < 22; ++p) xv[p] = xp[p * 88];
            #pragma unroll 1
            for (int s = 0; s < 88; s += 8) {
                double a[8] = {}, b6[8] = {};
                #pragma unroll
                for (int p = 0; p < 22; ++p) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        (p < 16 ? a[j] : b6[j]) += xv[p] * panel[p][s + j];
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[(s + j) * 88] = a[j] + b6[j];
            }
        }
        __syncthreads();
    }
}

// Deterministic split-K LDS-tiled Step 22-b reduction (32-wide q tile, shares WC reads when NG == 2):
//   partial_g[(ks * A_chunk + r_ao_rel + p) * s_c + s] =
//     sum_{mu in split(ks), q_act} X_g[r, kappa](mu, p, q_map[q_act]) * WC_c(u_rel_base + mu, s, q_act)
// Launch with blockDim=(16, 16), gridDim=(max_p_tiles * n_s_tiles, min(n_r_chunk * splitK, 65535)).
template <int NG>
__global__ void sa_term22_reduce_x_wc(const double *X0, const double *X1, const double *WC,
                                      double *partial0, double *partial1,
                                      const size_t *row_fused_off, const size_t *row_ao_off,
                                      const size_t *row_aux_off, const int *row_aux, const int *row_ao,
                                      size_t r_beg, size_t n_r_chunk, size_t u_off, size_t a_off, size_t A_chunk,
                                      size_t x_ld, size_t s_c, const int *q_map, size_t A_act,
                                      size_t n_s_tiles, size_t splitK) {
    const size_t tx = threadIdx.x;
    const size_t ty = threadIdx.y;
    const size_t s_tile = blockIdx.x % n_s_tiles;
    const size_t p_tile = blockIdx.x / n_s_tiles;
    const size_t p_base = p_tile * 16;
    const size_t s_base = s_tile * 16;

    __shared__ double smem_X0[16][33];
    __shared__ double smem_X1[NG == 2 ? 16 : 1][33];
    __shared__ double smem_WC[16][33];
    __shared__ int smem_q[32];

    const size_t total_y = n_r_chunk * splitK;
    for (size_t by = blockIdx.y; by < total_y; by += gridDim.y) {
        const size_t r = r_beg + by / splitK;
        const size_t ks = by % splitK;
        const size_t p_r = static_cast<size_t>(row_ao[r]);
        if (p_base >= p_r) continue;
        const size_t u_r = static_cast<size_t>(row_aux[r]);
        const size_t mu_beg = (u_r * ks) / splitK;
        const size_t mu_end = (u_r * (ks + 1)) / splitK;
        const size_t r_fused = row_fused_off[r];
        const size_t r_ao_rel = row_ao_off[r] - a_off;
        const size_t u_rel_base = row_aux_off[r] - u_off;

        double acc0 = 0.0;
        double acc1 = 0.0;

        for (size_t q_blk = 0; q_blk < A_act; q_blk += 32) {
            if (ty < 2) {
                const size_t qi = ty * 16 + tx;
                smem_q[qi] = (q_blk + qi < A_act) ? q_map[q_blk + qi] : -1;
            }
            __syncthreads();
            const int q_src0 = smem_q[tx];
            const int q_src1 = smem_q[tx + 16];
            const bool vp_row = (p_base + ty < p_r);
            const bool vs_row = (s_base + ty < s_c);
            const bool vp0 = vp_row && (q_src0 >= 0);
            const bool vp1 = vp_row && (q_src1 >= 0);
            const bool vs0 = vs_row && (q_blk + tx < A_act);
            const bool vs1 = vs_row && (q_blk + tx + 16 < A_act);

            for (size_t mu = mu_beg; mu < mu_end; ++mu) {
                const size_t x_row = (r_fused + mu * p_r + p_base + ty) * x_ld;
                if (vp0) {
                    const size_t idx0 = x_row + static_cast<size_t>(q_src0);
                    smem_X0[ty][tx] = X0[idx0];
                    if (NG == 2) smem_X1[ty][tx] = X1[idx0];
                } else {
                    smem_X0[ty][tx] = 0.0;
                    if (NG == 2) smem_X1[ty][tx] = 0.0;
                }
                if (vp1) {
                    const size_t idx1 = x_row + static_cast<size_t>(q_src1);
                    smem_X0[ty][tx + 16] = X0[idx1];
                    if (NG == 2) smem_X1[ty][tx + 16] = X1[idx1];
                } else {
                    smem_X0[ty][tx + 16] = 0.0;
                    if (NG == 2) smem_X1[ty][tx + 16] = 0.0;
                }
                const size_t wc_row = ((u_rel_base + mu) * s_c + s_base + ty) * A_act + q_blk;
                smem_WC[ty][tx] = vs0 ? WC[wc_row + tx] : 0.0;
                smem_WC[ty][tx + 16] = vs1 ? WC[wc_row + tx + 16] : 0.0;
                __syncthreads();
                #pragma unroll
                for (int dq = 0; dq < 32; ++dq) {
                    const double wv = smem_WC[tx][dq];
                    acc0 += smem_X0[ty][dq] * wv;
                    if (NG == 2) acc1 += smem_X1[ty][dq] * wv;
                }
                __syncthreads();
            }
        }

        if (p_base + ty < p_r && s_base + tx < s_c) {
            const size_t pout = (ks * A_chunk + r_ao_rel + p_base + ty) * s_c + s_base + tx;
            partial0[pout] = acc0;
            if (NG == 2) partial1[pout] = acc1;
        }
    }
}

template <int NG>
__global__ void sa_term22_sum_partial(const double *partial0, const double *partial1,
                                      double *Sigma0, double *Sigma1,
                                      size_t a_off, size_t A_chunk, size_t c_ao_off,
                                      size_t s_c, size_t A_C, size_t splitK,
                                      const size_t *rows = nullptr) {
    const size_t total = A_chunk * s_c;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        double s0 = 0.0, s1 = 0.0;
        for (size_t ks = 0; ks < splitK; ++ks) {
            s0 += partial0[ks * total + idx];
            if (NG == 2) s1 += partial1[ks * total + idx];
        }
        const size_t p_rel = idx / s_c;
        const size_t s = idx % s_c;
        const size_t dst_idx = (rows ? rows[a_off + p_rel] : a_off + p_rel) * A_C + c_ao_off + s;
        Sigma0[dst_idx] += s0;
        if (NG == 2) Sigma1[dst_idx] += s1;
    }
}

// Zero-permute, ZERO-SPILL, cluster-batched coalesced Step 11-b for CWCG LeftPartner:
//   H_g[i_dst_rows[i_rel], c_fused + nu * s_c + s] += sum_{p=0}^{A_alpha-1} Z_alpha[(p*A_ichunk + i_rel)*U_C + c_aux + nu] * G_{g,alpha}[p*A_C + c_ao + s]
// Uses compile-time 8-wide s-tile (8 scalar register accumulators per G -> ZERO scratch spill!)
// and reduces across the entire cluster A_alpha before touching H_g ONCE (16x less HBM RMW!).
// Launch with blockDim=(16, 8), gridDim=(n_i_tiles * max_s_tiles, min(n_c_all * max_nu_tiles, 65535)).
template <int NG>
__global__ void sa_left_partner_fused_zg_to_h(const double *Z_alpha, const double *Ga0, const double *Ga1,
                                              double *H0, double *H1, const size_t *i_dst_rows,
                                              const size_t *col_aux_off, const size_t *col_ao_off,
                                              const size_t *col_fused_off, const int *col_aux, const int *col_ao,
                                              size_t n_c_all, size_t A_alpha, size_t A_ichunk,
                                              size_t U_C, size_t A_C, size_t F_C,
                                              size_t n_i_tiles, size_t max_nu_tiles) {
    const size_t tx = threadIdx.x;
    const size_t ty = threadIdx.y;
    const size_t tid = ty * 16 + tx;
    const size_t i_tile = blockIdx.x % n_i_tiles;
    const size_t s_tile = blockIdx.x / n_i_tiles;
    const size_t i_base = i_tile * 8;
    const size_t s_base = s_tile * 8;

    __shared__ double smem_G0[32][8];
    __shared__ double smem_G1[NG == 2 ? 32 : 1][8];
    __shared__ double smem_out[8][16][9];
    __shared__ size_t smem_dst_row[8];

    if (tid < 8) {
        smem_dst_row[tid] = (i_base + tid < A_ichunk) ? i_dst_rows[i_base + tid] : 0;
    }
    __syncthreads();

    const size_t total_y = n_c_all * max_nu_tiles;
    const size_t z_stride = A_ichunk * U_C;
    const size_t rows_in_tile = (i_base + 8 <= A_ichunk) ? 8 : (A_ichunk - i_base);

    for (size_t by = blockIdx.y; by < total_y; by += gridDim.y) {
        const size_t c = by / max_nu_tiles;
        const size_t nu_tile = by % max_nu_tiles;
        const size_t v_c = static_cast<size_t>(col_aux[c]);
        const size_t s_c = static_cast<size_t>(col_ao[c]);
        const size_t nu_base = nu_tile * 16;
        if (nu_base >= v_c || s_base >= s_c) continue;
        const size_t nu_cnt = (nu_base + 16 <= v_c) ? 16 : (v_c - nu_base);
        const size_t s_cnt = (s_base + 8 <= s_c) ? 8 : (s_c - s_base);
        const size_t c_aux = col_aux_off[c];
        const size_t c_ao = col_ao_off[c];
        const size_t c_fused = col_fused_off[c];

        double a0_0 = 0.0, a0_1 = 0.0, a0_2 = 0.0, a0_3 = 0.0;
        double a0_4 = 0.0, a0_5 = 0.0, a0_6 = 0.0, a0_7 = 0.0;
        double a1_0 = 0.0, a1_1 = 0.0, a1_2 = 0.0, a1_3 = 0.0;
        double a1_4 = 0.0, a1_5 = 0.0, a1_6 = 0.0, a1_7 = 0.0;

        const size_t i_rel = i_base + ty;
        const size_t nu = nu_base + tx;
        const bool active = (i_rel < A_ichunk) && (tx < nu_cnt);

        for (size_t p_base = 0; p_base < A_alpha; p_base += 32) {
            const size_t p_cnt = (p_base + 32 <= A_alpha) ? 32 : (A_alpha - p_base);
            const size_t g_elems = p_cnt * 8;
            for (size_t idx = tid; idx < g_elems; idx += 128) {
                const size_t dp = idx >> 3;
                const size_t ds = idx & 7;
                if (ds < s_cnt) {
                    const size_t g_idx = (p_base + dp) * A_C + c_ao + s_base + ds;
                    smem_G0[dp][ds] = Ga0[g_idx];
                    if (NG == 2) smem_G1[dp][ds] = Ga1[g_idx];
                } else {
                    smem_G0[dp][ds] = 0.0;
                    if (NG == 2) smem_G1[dp][ds] = 0.0;
                }
            }
            __syncthreads();

            if (active) {
                const double *z_base = Z_alpha + (p_base * A_ichunk + i_rel) * U_C + c_aux + nu;
                for (size_t dp = 0; dp < p_cnt; ++dp) {
                    const double zv = z_base[dp * z_stride];
                    a0_0 += zv * smem_G0[dp][0]; a0_1 += zv * smem_G0[dp][1];
                    a0_2 += zv * smem_G0[dp][2]; a0_3 += zv * smem_G0[dp][3];
                    a0_4 += zv * smem_G0[dp][4]; a0_5 += zv * smem_G0[dp][5];
                    a0_6 += zv * smem_G0[dp][6]; a0_7 += zv * smem_G0[dp][7];
                    if (NG == 2) {
                        a1_0 += zv * smem_G1[dp][0]; a1_1 += zv * smem_G1[dp][1];
                        a1_2 += zv * smem_G1[dp][2]; a1_3 += zv * smem_G1[dp][3];
                        a1_4 += zv * smem_G1[dp][4]; a1_5 += zv * smem_G1[dp][5];
                        a1_6 += zv * smem_G1[dp][6]; a1_7 += zv * smem_G1[dp][7];
                    }
                }
            }
            __syncthreads();
        }

        const size_t total_out = nu_cnt * s_cnt;
        // Coalesced RMW into H0
        if (ty < rows_in_tile && tx < nu_cnt) {
            smem_out[ty][tx][0] = a0_0; smem_out[ty][tx][1] = a0_1;
            smem_out[ty][tx][2] = a0_2; smem_out[ty][tx][3] = a0_3;
            smem_out[ty][tx][4] = a0_4; smem_out[ty][tx][5] = a0_5;
            smem_out[ty][tx][6] = a0_6; smem_out[ty][tx][7] = a0_7;
        }
        __syncthreads();
        for (size_t r_loc = 0; r_loc < rows_in_tile; ++r_loc) {
            const size_t dst_row = smem_dst_row[r_loc];
            double *h_row = H0 + dst_row * F_C + c_fused;
            for (size_t idx = tid; idx < total_out; idx += 128) {
                const size_t dnu = idx / s_cnt;
                const size_t ds = idx % s_cnt;
                h_row[(nu_base + dnu) * s_c + s_base + ds] += smem_out[r_loc][dnu][ds];
            }
        }
        __syncthreads();

        if (NG == 2) {
            if (ty < rows_in_tile && tx < nu_cnt) {
                smem_out[ty][tx][0] = a1_0; smem_out[ty][tx][1] = a1_1;
                smem_out[ty][tx][2] = a1_2; smem_out[ty][tx][3] = a1_3;
                smem_out[ty][tx][4] = a1_4; smem_out[ty][tx][5] = a1_5;
                smem_out[ty][tx][6] = a1_6; smem_out[ty][tx][7] = a1_7;
            }
            __syncthreads();
            for (size_t r_loc = 0; r_loc < rows_in_tile; ++r_loc) {
                const size_t dst_row = smem_dst_row[r_loc];
                double *h_row = H1 + dst_row * F_C + c_fused;
                for (size_t idx = tid; idx < total_out; idx += 128) {
                    const size_t dnu = idx / s_cnt;
                    const size_t ds = idx % s_cnt;
                    h_row[(nu_base + dnu) * s_c + s_base + ds] += smem_out[r_loc][dnu][ds];
                }
            }
            __syncthreads();
        }
    }
}

struct TileDesc {
    size_t tile_off;
    size_t off0;
    size_t off1;
    int d0;
    int d1;
    int d2;
};

struct NearWBlockDesc {
    size_t near_off;
    size_t mat_row;
    size_t mat_col;
    int u;
    int v;
};

__global__ void sa_extract_near_w_strip(const double *strip, size_t strip_ld, double *near_data,
                                        const NearWBlockDesc *descs, size_t n_descs) {
    for (size_t idx = blockIdx.y; idx < n_descs; idx += gridDim.y) {
        const NearWBlockDesc d = descs[idx];
        const size_t words = size_t(d.u) * d.v;
        for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x; t < words;
             t += size_t(gridDim.x) * blockDim.x) {
            const size_t r = t / d.v;
            const size_t c = t % d.v;
            near_data[d.near_off + t] = strip[(d.mat_row + r) * strip_ld + d.mat_col + c];
        }
    }
}

__global__ void sa_pack_near_w_panel(const double *near_data, double *panel, size_t panel_ld,
                                     const NearWBlockDesc *descs, size_t n_descs) {
    for (size_t idx = blockIdx.y; idx < n_descs; idx += gridDim.y) {
        const NearWBlockDesc d = descs[idx];
        const size_t words = size_t(d.u) * d.v;
        for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x; t < words;
             t += size_t(gridDim.x) * blockDim.x) {
            const size_t r = t / d.v;
            const size_t c = t % d.v;
            panel[(d.mat_row + r) * panel_ld + d.mat_col + c] = near_data[d.near_off + t];
        }
    }
}

// X(F_R, A_C) -> x_tiles[t] of shape (u_r, p_r, s_c)
__global__ void sa_pack_x_tiles(const double *X, size_t A_C, const TileDesc *descs,
                                size_t ntiles, double *out) {
    for (size_t t = blockIdx.y; t < ntiles; t += gridDim.y) {
        const TileDesc d = descs[t];
        const size_t u = d.d0, p = d.d1, s = d.d2;
        const size_t total = u * p * s;
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
             idx += size_t(gridDim.x) * blockDim.x) {
            const size_t si = idx % s;
            const size_t up = idx / s;
            out[d.tile_off + idx] = X[(d.off0 + up) * A_C + d.off1 + si];
        }
    }
}

// tmp[t]: (v_c, p_r, s_c) -> H(A_R, H_cols) at (r_ao_off + p, c_fused_off + nu * s_c + s)
__global__ void sa_scatter_right_partner_h(const double *tmp, const TileDesc *descs,
                                           size_t ntiles, double *H, size_t H_cols) {
    for (size_t t = blockIdx.y; t < ntiles; t += gridDim.y) {
        const TileDesc d = descs[t];
        const size_t v = d.d0, p = d.d1, s = d.d2;
        const size_t total = v * p * s;
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
             idx += size_t(gridDim.x) * blockDim.x) {
            const size_t si = idx % s;
            const size_t vp = idx / s;
            const size_t pi = vp % p;
            const size_t nu = vp / p;
            H[(d.off0 + pi) * H_cols + d.off1 + nu * s + si] = tmp[d.tile_off + idx];
        }
    }
}

// Y(F_C_chunk, A_R) -> y_tiles[t]:
//   transpose_sp == 0: (v_c, s_c, p_r)  [for weight_y]
//   transpose_sp == 1: (v_c, p_r, s_c)  [for chi0_cross]
__global__ void sa_pack_y_tiles(const double *Y, size_t A_R, const TileDesc *descs,
                                size_t ntiles, double *out, int transpose_sp) {
    for (size_t t = blockIdx.y; t < ntiles; t += gridDim.y) {
        const TileDesc d = descs[t];
        const size_t v = d.d0, p = d.d1, s = d.d2;
        const size_t total = v * p * s;
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
             idx += size_t(gridDim.x) * blockDim.x) {
            if (!transpose_sp) {
                const size_t pi = idx % p;
                const size_t vs = idx / p;
                out[d.tile_off + idx] = Y[(d.off1 + vs) * A_R + d.off0 + pi];
            } else {
                const size_t si = idx % s;
                const size_t vp = idx / s;
                const size_t pi = vp % p;
                const size_t nu = vp / p;
                out[d.tile_off + idx] = Y[(d.off1 + nu * s + si) * A_R + d.off0 + pi];
            }
        }
    }
}

// For uniform 22x22 planes, transpose in shared memory and write
// consecutive s coordinates to each row of the final CT input panel.
__global__ void sa_scatter_weight_y_22(const double *tmp, const TileDesc *descs,
                                       size_t ntiles, double *panel, size_t ld) {
    __shared__ double plane[22][23];
    for (size_t t = blockIdx.y; t < ntiles; t += gridDim.y) {
        const TileDesc d = descs[t];
        for (size_t mu = blockIdx.x; mu < size_t(d.d0); mu += gridDim.x) {
            for (unsigned int i = threadIdx.x; i < 484; i += blockDim.x)
                plane[i / 22][i % 22] = tmp[d.tile_off + mu * 484 + i];
            __syncthreads();
            for (unsigned int i = threadIdx.x; i < 484; i += blockDim.x)
                panel[(d.off0 + mu * 22 + i / 22) * ld + d.off1 + i % 22] = plane[i % 22][i / 22];
            __syncthreads();
        }
    }
}

// tmp[t]: (u_r, s_c, p_r) -> T_panel(F_kappa, A_C) at (r_fused_rel + mu * p_r + p, c_ao_off + s)
__global__ void sa_scatter_weight_y_t(const double *tmp, const TileDesc *descs,
                                      size_t ntiles, double *T_panel, size_t A_C) {
    for (size_t t = blockIdx.y; t < ntiles; t += gridDim.y) {
        const TileDesc d = descs[t];
        const size_t u = d.d0, p = d.d1, s = d.d2;
        const size_t total = u * p * s;
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
             idx += size_t(gridDim.x) * blockDim.x) {
            const size_t pi = idx % p;
            const size_t us = idx / p;
            const size_t si = us % s;
            const size_t mu = us / s;
            T_panel[(d.off0 + mu * p + pi) * A_C + d.off1 + si] = tmp[d.tile_off + idx];
        }
    }
}

// ---------- BLAS Helpers ----------

inline void rm_gemm(gpu::BlasHandle handle, bool ta, bool tb,
                    size_t m, size_t n, size_t k,
                    double alpha, const double *A, size_t lda,
                    const double *B, size_t ldb,
                    double beta, double *C, size_t ldc) {
    if (m == 0 || n == 0) return;
    if (k == 0) {
        if (beta == 0.0 && ldc == n) {
            check(GPU_RUNTIME(Memset)(C, 0, m * n * sizeof(double)));
        }
        return;
    }
    const auto op_a = ta ? gpu::transpose : gpu::no_transpose;
    const auto op_b = tb ? gpu::transpose : gpu::no_transpose;
    // On gfx906 rocBLAS/Tensile, NN DGEMM with moderate M,N and large K (>2048) hits a 7.6x cliff
    // (0.58 vs 4.41 TFLOP/s). Chunking K into <=1536 slabs stays on the 4.4 TFLOP/s kernel!
    const size_t k_slab = (!ta && !tb && m <= 4096 && n <= 4096 && k > 2048) ? 1536 : k;
    for (size_t k0 = 0; k0 < k; k0 += k_slab) {
        const size_t kc = std::min(k_slab, k - k0);
        const double *Ak = ta ? (A + k0 * lda) : (A + k0);
        const double *Bk = tb ? (B + k0) : (B + k0 * ldb);
        const double beta_cur = (k0 == 0) ? beta : 1.0;
        blas(GPU_BLAS(Dgemm)(handle, op_b, op_a,
                             safe_int(n, "gemm n"), safe_int(m, "gemm m"), safe_int(kc, "gemm k"),
                             &alpha, Bk, safe_int(ldb, "gemm ldb"),
                             Ak, safe_int(lda, "gemm lda"),
                             &beta_cur, C, safe_int(ldc, "gemm ldc")));
    }
}

struct BatchedGemmOp {
    const double *A;
    const double *B;
    double *C;
};

class BatchedGemmQueue {
    using Key = std::array<int, 10>; // ta, tb, m, n, k, lda, ldb, ldc, beta_one, neg_alpha
    std::map<Key, std::vector<BatchedGemmOp>> groups_;
    Buffer<const double *> ptr_buf_;
    std::vector<const double *> host_ptrs_;

  public:
    void push(bool ta, bool tb, size_t m, size_t n, size_t k,
              const double *A, size_t lda, const double *B, size_t ldb,
              double *C, size_t ldc, bool beta_one, bool neg_alpha = false) {
        if (m == 0 || n == 0 || k == 0) return;
        const Key key{int(ta), int(tb),
                      safe_int(m, "bg m"), safe_int(n, "bg n"), safe_int(k, "bg k"),
                      safe_int(lda, "bg lda"), safe_int(ldb, "bg ldb"), safe_int(ldc, "bg ldc"),
                      int(beta_one), int(neg_alpha)};
        groups_[key].push_back({A, B, C});
    }

    void flush(gpu::BlasHandle handle) {
        if (groups_.empty()) return;
        // One batched call runs its entries concurrently, so it must not write the same C twice:
        // k-slabs accumulating into one C (beta = 1) would lose updates. Split each group into
        // waves in which every C appears at most once; waves run in push order on the stream.
        struct Wave { const Key *key; std::vector<BatchedGemmOp> ops; };
        std::vector<Wave> waves;
        for (const auto &kv : groups_) {
            std::map<const double *, size_t> uses;
            const size_t first = waves.size();
            for (const auto &op : kv.second) {
                const size_t w = first + uses[op.C]++;
                if (w == waves.size()) waves.push_back({&kv.first, {}});
                waves[w].ops.push_back(op);
            }
        }
        size_t total_ptrs = 0;
        for (const auto &wv : waves) {
            if (wv.ops.size() > 1) total_ptrs += wv.ops.size() * 3;
        }
        host_ptrs_.clear();
        host_ptrs_.reserve(total_ptrs);
        std::vector<size_t> wave_offsets;
        wave_offsets.reserve(waves.size());
        for (const auto &wv : waves) {
            wave_offsets.push_back(host_ptrs_.size());
            if (wv.ops.size() > 1) {
                for (const auto &op : wv.ops) host_ptrs_.push_back(op.A);
                for (const auto &op : wv.ops) host_ptrs_.push_back(op.B);
                for (const auto &op : wv.ops) host_ptrs_.push_back(op.C);
            }
        }
        if (!host_ptrs_.empty()) ptr_buf_.upload(host_ptrs_);
        const double **dev_base = ptr_buf_.ptr();

        for (size_t wi = 0; wi < waves.size(); ++wi) {
            const Key &s = *waves[wi].key;
            const auto &ops = waves[wi].ops;
            const bool ta = s[0] != 0, tb = s[1] != 0;
            const int m = s[2], n = s[3], k = s[4];
            const int lda = s[5], ldb = s[6], ldc = s[7];
            const double alpha = s[9] ? -1.0 : 1.0, beta = s[8] ? 1.0 : 0.0;
            if (ops.size() == 1) {
                rm_gemm(handle, ta, tb, m, n, k, alpha, ops[0].A, lda, ops[0].B, ldb, beta, ops[0].C, ldc);
            } else {
                const size_t cnt = ops.size();
                const double **ap = dev_base + wave_offsets[wi];
                const double **bp = ap + cnt;
                double **cp = const_cast<double **>(bp + cnt);
                blas(GPU_BLAS(DgemmBatched)(handle,
                                            tb ? gpu::transpose : gpu::no_transpose,
                                            ta ? gpu::transpose : gpu::no_transpose,
                                            n, m, k, &alpha, bp, ldb, ap, lda, &beta, cp, ldc,
                                            safe_int(cnt, "bg count")));
            }
        }
        groups_.clear();
    }
};

// ---------- MPI Redistribution ----------

template <class OwnerFn>
Map exchange_map_by_owner(const Grid &grid, const Map &src, OwnerFn owner_of) {
    if (grid.size() == 1) return src;
    const int nprocs = grid.size();
    std::vector<std::vector<int>> s_meta(nprocs);
    // Count first: do not retain a second payload per peer while exchanging
    // the flat receive buffer. The input map stays immutable through packing.
    std::vector<size_t> send_words(nprocs, 0);

    for (const auto &kv : src) {
        const auto &t = kv.second;
        if (t.empty()) continue;
        const int dst = owner_of(kv.first.first, kv.first.second);
        auto &m = s_meta[dst];
        m.push_back(kv.first.first);
        m.push_back(kv.first.second);
        const int nd = static_cast<int>(t.shape.size());
        m.push_back(nd);
        for (int d = 0; d < 3; ++d) m.push_back(d < nd ? static_cast<int>(t.shape[d]) : 0);
        send_words[dst] += t.shape.get_shape_all();
    }

    std::vector<int> sc_meta(nprocs, 0), rc_meta(nprocs, 0);
    std::vector<int> sc_vals(nprocs, 0), rc_vals(nprocs, 0);
    for (int p = 0; p < nprocs; ++p) {
        sc_meta[p] = safe_int(s_meta[p].size(), "mpi meta send");
        sc_vals[p] = safe_int(send_words[p], "mpi val send");
    }
    MPI_Alltoall(sc_meta.data(), 1, MPI_INT, rc_meta.data(), 1, MPI_INT, grid.comm());
    MPI_Alltoall(sc_vals.data(), 1, MPI_INT, rc_vals.data(), 1, MPI_INT, grid.comm());

    std::vector<int> sd_meta(nprocs, 0), rd_meta(nprocs, 0);
    std::vector<int> sd_vals(nprocs, 0), rd_vals(nprocs, 0);
    size_t tot_sm = 0, tot_rm = 0, tot_sv = 0, tot_rv = 0;
    for (int p = 0; p < nprocs; ++p) {
        sd_meta[p] = safe_int(tot_sm, "sd_meta");
        rd_meta[p] = safe_int(tot_rm, "rd_meta");
        sd_vals[p] = safe_int(tot_sv, "sd_vals");
        rd_vals[p] = safe_int(tot_rv, "rd_vals");
        tot_sm += sc_meta[p];
        tot_rm += rc_meta[p];
        tot_sv += sc_vals[p];
        tot_rv += rc_vals[p];
    }

    std::vector<int> flat_sm(tot_sm), flat_rm(tot_rm);
    std::vector<double> flat_sv(tot_sv), flat_rv(tot_rv);
    for (int p = 0; p < nprocs; ++p) {
        if (sc_meta[p]) std::copy(s_meta[p].begin(), s_meta[p].end(), flat_sm.begin() + sd_meta[p]);
        send_words[p] = sd_vals[p];
    }
    for (const auto &kv : src) {
        const auto &t = kv.second;
        if (t.empty()) continue;
        size_t &at = send_words[owner_of(kv.first.first, kv.first.second)];
        const size_t words = t.shape.get_shape_all();
        std::copy_n(t.ptr(), words, flat_sv.data() + at);
        at += words;
    }
    MPI_Alltoallv(flat_sm.data(), sc_meta.data(), sd_meta.data(), MPI_INT,
                  flat_rm.data(), rc_meta.data(), rd_meta.data(), MPI_INT, grid.comm());
    MPI_Alltoallv(flat_sv.data(), sc_vals.data(), sd_vals.data(), MPI_DOUBLE,
                  flat_rv.data(), rc_vals.data(), rd_vals.data(), MPI_DOUBLE, grid.comm());

    std::vector<double>().swap(flat_sv);
    Map out;
    size_t vpos = 0;
    for (size_t mpos = 0; mpos < flat_rm.size(); mpos += 6) {
        const int a = flat_rm[mpos + 0];
        const int b = flat_rm[mpos + 1];
        const int nd = flat_rm[mpos + 2];
        const Shape_Vector shape = (nd == 3)
            ? Shape_Vector{static_cast<size_t>(flat_rm[mpos + 3]),
                           static_cast<size_t>(flat_rm[mpos + 4]),
                           static_cast<size_t>(flat_rm[mpos + 5])}
            : Shape_Vector{static_cast<size_t>(flat_rm[mpos + 3]),
                           static_cast<size_t>(flat_rm[mpos + 4])};
        Tile t(shape);
        const size_t words = shape.get_shape_all();
        std::copy_n(flat_rv.data() + vpos, words, t.ptr());
        vpos += words;
        out.emplace(std::make_pair(a, b), std::move(t));
    }
    return out;
}

inline void launch_copy_col_slice(const double *src, size_t rows, size_t src_cols,
                                  size_t col_off, size_t width, double *dst,
                                  GpuStream stream = nullptr) {
    const size_t total = rows * width;
    if (total == 0) return;
    GPU_LAUNCH(sa_copy_col_slice, grid1d(total), 256, 0, stream, src, rows, src_cols, col_off, width, dst);
}

inline void launch_scatter_add_rows(const double *src, double *dst,
                                    const std::vector<size_t> &src_offs,
                                    const std::vector<size_t> &dst_offs,
                                    const std::vector<size_t> &counts,
                                    size_t ncols, size_t dst_ncols, size_t dst_col0,
                                    Buffer<size_t> &d_src, Buffer<size_t> &d_dst, Buffer<size_t> &d_cnt) {
    if (counts.empty() || ncols == 0) return;
    d_src.upload(src_offs);
    d_dst.upload(dst_offs);
    d_cnt.upload(counts);
    size_t max_words = 0;
    for (size_t c : counts) max_words = std::max(max_words, c * ncols);
    dim3 blocks(grid1d(max_words), static_cast<unsigned int>(std::min<size_t>(counts.size(), 65535u)));
    GPU_LAUNCH(sa_scatter_add_row_blocks, blocks, 256, 0, 0,
               src, dst, d_src.ptr(), d_dst.ptr(), d_cnt.ptr(), counts.size(), ncols, dst_ncols, dst_col0);
}

inline void launch_scatter_add_mapped(const double *src, double *dst,
                                      const std::vector<size_t> &src_offs, const std::vector<size_t> &dst_offs,
                                      const std::vector<size_t> &counts, const size_t *col_idx,
                                      size_t ncols, size_t dst_ncols,
                                      Buffer<size_t> &d_src, Buffer<size_t> &d_dst, Buffer<size_t> &d_cnt) {
    if (counts.empty() || ncols == 0) return;
    d_src.upload(src_offs);
    d_dst.upload(dst_offs);
    d_cnt.upload(counts);
    const size_t max_words = *std::max_element(counts.begin(), counts.end()) * ncols;
    dim3 blocks(grid1d(max_words), static_cast<unsigned int>(std::min<size_t>(counts.size(), 65535u)));
    GPU_LAUNCH(sa_scatter_add_mapped, blocks, 256, 0, 0,
               src, dst, d_src.ptr(), d_dst.ptr(), d_cnt.ptr(), counts.size(), col_idx, ncols, dst_ncols);
}

inline void launch_scatter_add_cols(const double *src, double *dst,
                                    const std::vector<size_t> &src_offs,
                                    const std::vector<size_t> &dst_offs,
                                    const std::vector<size_t> &counts,
                                    size_t nrows, size_t src_ncols, size_t dst_ncols,
                                    Buffer<size_t> &d_src, Buffer<size_t> &d_dst, Buffer<size_t> &d_cnt) {
    if (counts.empty() || nrows == 0) return;
    d_src.upload(src_offs);
    d_dst.upload(dst_offs);
    d_cnt.upload(counts);
    size_t max_words = 0;
    for (size_t c : counts) max_words = std::max(max_words, nrows * c);
    dim3 blocks(grid1d(max_words), static_cast<unsigned int>(std::min<size_t>(counts.size(), 65535u)));
    GPU_LAUNCH(sa_scatter_add_col_blocks, blocks, 256, 0, 0,
               src, dst, d_src.ptr(), d_dst.ptr(), d_cnt.ptr(), counts.size(), nrows, src_ncols, dst_ncols);
}


struct PackOutTileDesc {
    size_t out_off;
    size_t r0;
    size_t c0;
    int dr;
    int dc;
    int transpose;
};

__global__ void sa_pack_output_tiles(const double *src, size_t cols,
                                     const PackOutTileDesc *descs, size_t n_tiles,
                                     double *dst) {
    for (size_t t = blockIdx.y; t < n_tiles; t += gridDim.y) {
        const PackOutTileDesc d = descs[t];
        const size_t dr = static_cast<size_t>(d.dr);
        const size_t dc = static_cast<size_t>(d.dc);
        const size_t n_elem = dr * dc;
        const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = size_t(gridDim.x) * blockDim.x;
        for (size_t idx = tid; idx < n_elem; idx += stride) {
            const size_t r = idx / dc;
            const size_t c = idx % dc;
            const double val = src[(d.r0 + r) * cols + (d.c0 + c)];
            if (d.transpose) {
                dst[d.out_off + c * dr + r] = val;
            } else {
                dst[d.out_off + idx] = val;
            }
        }
    }
}

struct LpColDesc {
    size_t z_off;
    size_t g_off;
    size_t c_off;
    size_t aux_off;
    size_t ao_off;
    size_t fused_off;
    int v_c;
    int s_c;
};

__global__ void sa_pack_lp_z(const double *Z_alpha, size_t A_sub, size_t A_ichunk, size_t U_C,
                             const LpColDesc *descs, size_t n_c, double *Z_pack) {
    for (size_t c = blockIdx.y; c < n_c; c += gridDim.y) {
        const LpColDesc d = descs[c];
        const size_t vc = static_cast<size_t>(d.v_c);
        const size_t n_elem = A_sub * A_ichunk * vc;
        const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = size_t(gridDim.x) * blockDim.x;
        for (size_t idx = tid; idx < n_elem; idx += stride) {
            const size_t nu = idx % vc;
            const size_t pi = idx / vc;
            const size_t i = pi % A_ichunk;
            const size_t p = pi / A_ichunk;
            Z_pack[d.z_off + idx] = Z_alpha[(p * A_ichunk + i) * U_C + d.aux_off + nu];
        }
    }
}

__global__ void sa_pack_lp_g(const double *Ga0, const double *Ga1, int n_g,
                             size_t A_sub, size_t A_C,
                             const LpColDesc *descs, size_t n_c, double *G_pack) {
    for (size_t c = blockIdx.y; c < n_c; c += gridDim.y) {
        const LpColDesc d = descs[c];
        const size_t sc_ao = static_cast<size_t>(d.s_c);
        const size_t n_elem = A_sub * size_t(n_g) * sc_ao;
        const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = size_t(gridDim.x) * blockDim.x;
        for (size_t idx = tid; idx < n_elem; idx += stride) {
            const size_t s = idx % sc_ao;
            const size_t pg = idx / sc_ao;
            const size_t g = pg % size_t(n_g);
            const size_t p = pg / size_t(n_g);
            const double *G = (g == 0) ? Ga0 : Ga1;
            G_pack[d.g_off + idx] = G[p * A_C + d.ao_off + s];
        }
    }
}

__global__ void sa_scatter_lp_h(const double *C_buf, double *H0, double *H1, int n_g,
                                const size_t *i_dst_rows, size_t A_ichunk, size_t F_C,
                                const LpColDesc *descs, size_t n_c) {
    for (size_t c = blockIdx.y; c < n_c; c += gridDim.y) {
        const LpColDesc d = descs[c];
        const size_t vc = static_cast<size_t>(d.v_c);
        const size_t sc_ao = static_cast<size_t>(d.s_c);
        const size_t n_elem = A_ichunk * vc * sc_ao;
        const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = size_t(gridDim.x) * blockDim.x;
        for (size_t idx = tid; idx < n_elem; idx += stride) {
            const size_t s = idx % sc_ao;
            const size_t inu = idx / sc_ao;
            const size_t nu = inu % vc;
            const size_t i = inu / vc;
            const size_t h_off = i_dst_rows[i] * F_C + d.fused_off + nu * sc_ao + s;
            const size_t c_base = d.c_off + inu * (size_t(n_g) * sc_ao);
            H0[h_off] += C_buf[c_base + s];
            if (n_g == 2) H1[h_off] += C_buf[c_base + sc_ao + s];
        }
    }
}

} // namespace superatom_gpu

namespace superatom_gpu { struct FarW; }

struct SuperAtomCoefficients {
    int target_cluster_size = 0;
    int nr = 0, nc = 0, myrow = 0, mycol = 0;
    size_t n_atoms = 0;
    SuperAtomPartition part;

    std::vector<int> row_clusters, col_clusters;
    std::vector<int> row_cluster_pos, col_cluster_pos;
    std::vector<int> local_row_atoms, local_col_atoms;
    std::map<int, size_t> row_atom_pos, col_atom_pos;

    std::vector<size_t> row_cl_ao_off, row_cl_aux_off, row_cl_fused_off;
    std::vector<size_t> col_cl_ao_off, col_cl_aux_off, col_cl_fused_off;
    size_t A_R = 0, U_R = 0, F_R = 0;
    size_t A_C = 0, U_C = 0, F_C = 0;

    std::vector<int> row_atom_ao, row_atom_aux;
    std::vector<size_t> row_atom_ao_off, row_atom_aux_off, row_atom_fused_off;
    std::vector<int> col_atom_ao, col_atom_aux;
    std::vector<size_t> col_atom_ao_off, col_atom_aux_off, col_atom_fused_off;

    Sizes ao_sizes, aux_sizes;

    // Device copies of local row and col atom metadata (uploaded once per cache build)
    Buffer<size_t> d_row_ao_off, d_row_aux_off, d_row_fused_off;
    Buffer<int> d_row_aux, d_row_ao;
    Buffer<size_t> d_col_ao_off, d_col_aux_off, d_col_fused_off;
    Buffer<int> d_col_aux, d_col_ao;

    // The atom blocks C[f; a] = (F_f x A_a) that exist, each contiguous. The fwd store holds f on this
    // process row and a on this process column, the rev store the opposite.
    // They stay on the device up to 6.0 GB. Larger ones are streamed from the host.
    struct CStore {
        std::vector<size_t> off; // local row atoms x local column atoms, SIZE_MAX if absent
        Buffer<double> device;
        std::vector<double> host;
    };
    bool c_on_device = true;
    CStore c_fwd, c_rev;

    // Global row/col cluster activity flags (identical on all ranks)
    std::vector<unsigned char> c_any_with_col; // any alpha with c_present[alpha, kappa]
    std::vector<unsigned char> c_any_with_row; // any beta with c_present[kappa, beta]

    BlasContext blas_ctx;

    // Compression of the far blocks of W, made from the first W that is contracted with this C
    std::shared_ptr<superatom_gpu::FarW> far_w;

    // Reuse pinned staging and device buffers across D2H calls.
    double c_norm = 0.0;
    mutable double *pinned_d2h = nullptr;
    mutable size_t pinned_d2h_cap = 0;
    mutable Buffer<double> d_pack_d2h;
    mutable Buffer<unsigned char> d_nz_d2h;
    mutable Buffer<superatom_gpu::PackOutTileDesc> d_pack_desc_d2h;

    double *reserve_pinned_d2h(size_t words) const {
        if (words > pinned_d2h_cap) {
            superatom_gpu::gpu_host_free(pinned_d2h);
            pinned_d2h = nullptr;
            pinned_d2h_cap = 0;
            if (words > 0) {
                superatom_gpu::gpu_host_alloc(reinterpret_cast<void **>(&pinned_d2h), words * sizeof(double));
                pinned_d2h_cap = words;
            }
        }
        return pinned_d2h;
    }

    void release_d2h_scratch() {
        superatom_gpu::gpu_host_free(pinned_d2h);
        pinned_d2h = nullptr;
        pinned_d2h_cap = 0;
        d_pack_d2h.release();
        d_nz_d2h.release();
        d_pack_desc_d2h.release();
    }

    ~SuperAtomCoefficients() {
        superatom_gpu::gpu_host_free(pinned_d2h);
    }
    SuperAtomCoefficients(const SuperAtomCoefficients &) = delete;
    SuperAtomCoefficients &operator=(const SuperAtomCoefficients &) = delete;

    int num_clusters() const { return part.num_clusters(); }
    int cluster_owner(int ca, int cb) const { return (ca % nr) * nc + (cb % nc); }
    int atom_owner(int a, int b) const {
        return cluster_owner(part.atom_to_cluster.at(a), part.atom_to_cluster.at(b));
    }
    bool c_has(int ca, int cb) const {
        return part.c_present[size_t(ca) * num_clusters() + cb] != 0;
    }
    size_t c_offset(bool fwd, int f, int a) const {
        const size_t row = row_atom_pos.at(fwd ? f : a), col = col_atom_pos.at(fwd ? a : f);
        return (fwd ? c_fwd : c_rev).off[row * local_col_atoms.size() + col];
    }
    size_t fused_size(int atom) const { return aux_sizes.at(atom) * ao_sizes.at(atom); }

    SuperAtomCoefficients(const Grid &grid, const Sizes &ao, const Sizes &aux,
                          const std::map<int, std::array<double, 3>> &positions,
                          const Map &c, int target_size)
        : target_cluster_size(target_size),
          nr(grid.nrows()), nc(grid.ncols()), myrow(grid.myrow()), mycol(grid.mycol()),
          n_atoms(grid.atoms().size()),
          part(build_superatom_partition(grid, ao, aux, positions, c, target_size)),
          ao_sizes(ao), aux_sizes(aux),
          c_norm(chi0_coefficient_norm(grid, ao, aux, c)) {
        const int M = part.num_clusters();
        row_cluster_pos.assign(M, -1);
        col_cluster_pos.assign(M, -1);
        for (int cid = 0; cid < M; ++cid) {
            if (cid % nr == myrow) {
                row_cluster_pos[cid] = static_cast<int>(row_clusters.size());
                row_clusters.push_back(cid);
            }
            if (cid % nc == mycol) {
                col_cluster_pos[cid] = static_cast<int>(col_clusters.size());
                col_clusters.push_back(cid);
            }
        }

        row_cl_ao_off.push_back(0);
        row_cl_aux_off.push_back(0);
        row_cl_fused_off.push_back(0);
        for (int cid : row_clusters) {
            const auto &cl = part.clusters[cid];
            for (int atom : cl.members) {
                const size_t idx = local_row_atoms.size();
                row_atom_pos.emplace(atom, idx);
                local_row_atoms.push_back(atom);
                const size_t na = ao.at(atom), nu = aux.at(atom);
                row_atom_ao.push_back(static_cast<int>(na));
                row_atom_aux.push_back(static_cast<int>(nu));
                row_atom_ao_off.push_back(A_R + part.atom_ao_off.at(atom));
                row_atom_aux_off.push_back(U_R + part.atom_aux_off.at(atom));
                row_atom_fused_off.push_back(F_R + part.atom_fused_off.at(atom));
            }
            A_R += cl.ao_total;
            U_R += cl.aux_total;
            F_R += cl.fused_total;
            row_cl_ao_off.push_back(A_R);
            row_cl_aux_off.push_back(U_R);
            row_cl_fused_off.push_back(F_R);
        }

        col_cl_ao_off.push_back(0);
        col_cl_aux_off.push_back(0);
        col_cl_fused_off.push_back(0);
        for (int cid : col_clusters) {
            const auto &cl = part.clusters[cid];
            for (int atom : cl.members) {
                const size_t idx = local_col_atoms.size();
                col_atom_pos.emplace(atom, idx);
                local_col_atoms.push_back(atom);
                const size_t na = ao.at(atom), nu = aux.at(atom);
                col_atom_ao.push_back(static_cast<int>(na));
                col_atom_aux.push_back(static_cast<int>(nu));
                col_atom_ao_off.push_back(A_C + part.atom_ao_off.at(atom));
                col_atom_aux_off.push_back(U_C + part.atom_aux_off.at(atom));
                col_atom_fused_off.push_back(F_C + part.atom_fused_off.at(atom));
            }
            A_C += cl.ao_total;
            U_C += cl.aux_total;
            F_C += cl.fused_total;
            col_cl_ao_off.push_back(A_C);
            col_cl_aux_off.push_back(U_C);
            col_cl_fused_off.push_back(F_C);
        }

        if (!local_row_atoms.empty()) {
            d_row_ao_off.upload(row_atom_ao_off);
            d_row_aux_off.upload(row_atom_aux_off);
            d_row_fused_off.upload(row_atom_fused_off);
            d_row_aux.upload(row_atom_aux);
            d_row_ao.upload(row_atom_ao);
        }
        if (!local_col_atoms.empty()) {
            d_col_ao_off.upload(col_atom_ao_off);
            d_col_aux_off.upload(col_atom_aux_off);
            d_col_fused_off.upload(col_atom_fused_off);
            d_col_aux.upload(col_atom_aux);
            d_col_ao.upload(col_atom_ao);
        }

        c_any_with_col.assign(M, 0);
        c_any_with_row.assign(M, 0);
        for (int a = 0; a < M; ++a) {
            for (int b = 0; b < M; ++b) {
                if (c_has(a, b)) {
                    c_any_with_row[a] = 1;
                    c_any_with_col[b] = 1;
                }
            }
        }

        const size_t n_r = local_row_atoms.size(), n_c = local_col_atoms.size();
        size_t fwd_words = 0, rev_words = 0;
        c_fwd.off.assign(n_r * n_c, SIZE_MAX);
        c_rev.off.assign(n_r * n_c, SIZE_MAX);
        for (size_t r = 0; r < n_r; ++r)
            for (size_t col = 0; col < n_c; ++col) {
                const int a = local_row_atoms[r], b = local_col_atoms[col];
                if (part.atom_c_has(a, b)) {
                    c_fwd.off[r * n_c + col] = fwd_words;
                    fwd_words += fused_size(a) * ao.at(b);
                }
                if (part.atom_c_has(b, a)) {
                    c_rev.off[r * n_c + col] = rev_words;
                    rev_words += fused_size(b) * ao.at(a);
                }
            }
        if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
            std::fprintf(stderr, "GDLA_COMPACT_C rank=%d fwd=%zu rev=%zu\n",
                         grid.rank(), fwd_words * sizeof(double), rev_words * sizeof(double));
        int stream = (fwd_words + rev_words) * sizeof(double) > 6000000000ULL ||
                     experiment_flag("GDLA_SUPERATOM_HOST_C");
        MPI_Allreduce(MPI_IN_PLACE, &stream, 1, MPI_INT, MPI_MAX, grid.comm());
        c_on_device = !stream;

        const int nprocs = grid.size();
        const int myrank = grid.rank();
        for (const bool fwd : {true, false}) {
            CStore &store = fwd ? c_fwd : c_rev;
            const size_t words = fwd ? fwd_words : rev_words;
            if (c_on_device) store.device.reserve(words);
            else store.host.assign(words, 0.0);

            auto place_tile = [&](int f, int a, const double *ptr, size_t n) {
                if (n == 0) return;
                const size_t at = c_offset(fwd, f, a);
                if (at == SIZE_MAX) throw std::logic_error("Super-atom C block is not in the pair list");
                if (c_on_device)
                    check(GPU_RUNTIME(Memcpy)(store.device.ptr() + at, ptr, n * sizeof(double),
                                              gpu::host_to_device));
                else std::copy_n(ptr, n, store.host.data() + at);
            };

            std::vector<std::vector<const Map::value_type *>> by_dst(nprocs);
            for (const auto &kv : c) {
                if (kv.second.empty()) continue;
                const int dst = fwd ? atom_owner(kv.first.first, kv.first.second)
                                    : atom_owner(kv.first.second, kv.first.first);
                by_dst[dst].push_back(&kv);
            }

            // Stream one peer step at a time directly into store (no full flat_sv + flat_rv + Map copy).
            constexpr size_t kMpiChunk = size_t(1) << 27; // 128M doubles = 1 GiB/msg (< INT_MAX)
            for (int step = 0; step < nprocs; ++step) {
                const int dst = (myrank + step) % nprocs;
                const int src_rank = (myrank - step + nprocs) % nprocs;
                if (step == 0) {
                    for (const auto *kv : by_dst[myrank]) {
                        place_tile(kv->first.first, kv->first.second, kv->second.ptr(),
                                   kv->second.shape.get_shape_all());
                    }
                    continue;
                }
                const auto &slist = by_dst[dst];
                std::vector<int64_t> smeta;
                smeta.reserve(slist.size() * 3);
                size_t s_words = 0;
                for (const auto *kv : slist) {
                    const size_t n = kv->second.shape.get_shape_all();
                    smeta.push_back(kv->first.first);
                    smeta.push_back(kv->first.second);
                    smeta.push_back(static_cast<int64_t>(n));
                    s_words += n;
                }
                uint64_t shdr[2] = {static_cast<uint64_t>(smeta.size()), static_cast<uint64_t>(s_words)};
                uint64_t rhdr[2] = {0, 0};
                MPI_Sendrecv(shdr, 2, MPI_UINT64_T, dst, 301,
                             rhdr, 2, MPI_UINT64_T, src_rank, 301, grid.comm(), MPI_STATUS_IGNORE);
                const size_t r_meta_n = static_cast<size_t>(rhdr[0]);
                const size_t r_words = static_cast<size_t>(rhdr[1]);

                std::vector<int64_t> rmeta(r_meta_n);
                {
                    std::vector<MPI_Request> reqs;
                    if (r_meta_n > 0) {
                        reqs.emplace_back();
                        MPI_Irecv(rmeta.data(), superatom_gpu::safe_int(r_meta_n, "c rmeta"),
                                  MPI_INT64_T, src_rank, 302, grid.comm(), &reqs.back());
                    }
                    if (!smeta.empty()) {
                        reqs.emplace_back();
                        MPI_Isend(smeta.data(), superatom_gpu::safe_int(smeta.size(), "c smeta"),
                                  MPI_INT64_T, dst, 302, grid.comm(), &reqs.back());
                    }
                    if (!reqs.empty()) MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
                }

                std::vector<double> svals(s_words);
                size_t spos = 0;
                for (const auto *kv : slist) {
                    const size_t n = kv->second.shape.get_shape_all();
                    std::copy_n(kv->second.ptr(), n, svals.data() + spos);
                    spos += n;
                }
                std::vector<double> rvals(r_words);
                {
                    std::vector<MPI_Request> reqs;
                    int tag = 303;
                    for (size_t off = 0; off < r_words; off += kMpiChunk, ++tag) {
                        const int cnt = static_cast<int>(std::min(kMpiChunk, r_words - off));
                        reqs.emplace_back();
                        MPI_Irecv(rvals.data() + off, cnt, MPI_DOUBLE, src_rank, tag, grid.comm(), &reqs.back());
                    }
                    tag = 303;
                    for (size_t off = 0; off < s_words; off += kMpiChunk, ++tag) {
                        const int cnt = static_cast<int>(std::min(kMpiChunk, s_words - off));
                        reqs.emplace_back();
                        MPI_Isend(svals.data() + off, cnt, MPI_DOUBLE, dst, tag, grid.comm(), &reqs.back());
                    }
                    if (!reqs.empty()) MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
                }
                std::vector<double>().swap(svals);

                size_t rpos = 0;
                for (size_t m = 0; m < r_meta_n; m += 3) {
                    const int f = static_cast<int>(rmeta[m + 0]);
                    const int a = static_cast<int>(rmeta[m + 1]);
                    const size_t n = static_cast<size_t>(rmeta[m + 2]);
                    place_tile(f, a, rvals.data() + rpos, n);
                    rpos += n;
                }
            }
        }
#ifdef __GLIBC__
        malloc_trim(0);
#endif
    }
};

namespace superatom_gpu {

inline SuperAtomCoefficients &ensure_cache(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                           const std::map<int, std::array<double, 3>> &positions,
                                           const Map &c, int target_size, SuperAtomCache &cache) {
    if (!cache || cache->target_cluster_size != target_size || cache->n_atoms != grid.atoms().size() ||
        cache->nr != grid.nrows() || cache->nc != grid.ncols()) {
        cache = std::make_shared<SuperAtomCoefficients>(grid, ao, aux, positions, c, target_size);
    }
    return *cache;
}

inline size_t w_upload_strip_bytes() {
    size_t strip_bytes = 64ULL * 1024ULL * 1024ULL;
    if (const char *env = std::getenv("GDLA_UPLOAD_STRIP_KB")) {
        const long long kb = std::atoll(env);
        if (kb > 0) strip_bytes = static_cast<size_t>(kb) * 1024ULL;
    }
    return strip_bytes;
}

template <class Fn>
inline void for_each_w_row_strip(const SuperAtomCoefficients &sc,
                                 const std::vector<std::vector<const Map::value_type *>> &by_row,
                                 size_t strip_bytes, Buffer<double> &d_strip, Fn fn) {
    const size_t n_r = sc.local_row_atoms.size();
    const size_t cols = sc.U_C;
    if (n_r == 0 || cols == 0) return;
    const size_t max_strip_rows = std::max<size_t>(1, strip_bytes / (cols * sizeof(double)));
    std::vector<double> strip;
    for (size_t r_beg = 0; r_beg < n_r;) {
        const size_t row_start = sc.row_atom_aux_off[r_beg];
        size_t r_end = r_beg + 1;
        size_t strip_rows = static_cast<size_t>(sc.row_atom_aux[r_beg]);
        while (r_end < n_r && sc.row_atom_aux_off[r_end] == row_start + strip_rows &&
               strip_rows + static_cast<size_t>(sc.row_atom_aux[r_end]) <= max_strip_rows) {
            strip_rows += static_cast<size_t>(sc.row_atom_aux[r_end]);
            ++r_end;
        }
        bool any_tile = false;
        for (size_t ri = r_beg; ri < r_end; ++ri) {
            if (!by_row[ri].empty()) { any_tile = true; break; }
        }
        if (any_tile) {
            const size_t strip_words = strip_rows * cols;
            strip.assign(strip_words, 0.0);
            for (size_t ri = r_beg; ri < r_end; ++ri) {
                const size_t local_r0 = sc.row_atom_aux_off[ri] - row_start;
                for (const auto *kv : by_row[ri]) {
                    const auto &t = kv->second;
                    const size_t ci = sc.col_atom_pos.at(kv->first.second);
                    const size_t c0 = sc.col_atom_aux_off[ci];
                    const size_t nr_t = t.shape[0], nc_t = t.shape[1];
                    const double *src_p = t.ptr();
                    for (size_t r = 0; r < nr_t; ++r) {
                        std::copy_n(src_p + r * nc_t, nc_t, strip.data() + (local_r0 + r) * cols + c0);
                    }
                }
            }
            d_strip.upload(strip);
        }
        fn(r_beg, r_end, row_start, strip_rows, any_tile);
        r_beg = r_end;
    }
}

inline void upload_matrix_2d(const Grid &grid, const SuperAtomCoefficients &sc,
                             const Map &field, bool is_aux, Buffer<double> &dev_buf, bool already_local = false) {
    const size_t rows = is_aux ? sc.U_R : sc.A_R;
    const size_t cols = is_aux ? sc.U_C : sc.A_C;
    Map exchanged;
    const Map *local_ptr = &field;
    if (grid.size() > 1 && !already_local) {
        exchanged = exchange_map_by_owner(
            grid, field, [&](int a, int b) { return sc.atom_owner(a, b); });
        local_ptr = &exchanged;
    }
    const size_t total = rows * cols;
    if (total == 0) return;
    const auto &r_offs = is_aux ? sc.row_atom_aux_off : sc.row_atom_ao_off;
    const auto &c_offs = is_aux ? sc.col_atom_aux_off : sc.col_atom_ao_off;
    const auto &r_dims = is_aux ? sc.row_atom_aux : sc.row_atom_ao;

    size_t strip_bytes = 64ULL * 1024ULL * 1024ULL;
    if (const char *env = std::getenv("GDLA_UPLOAD_STRIP_KB")) {
        const long long kb = std::atoll(env);
        if (kb > 0) strip_bytes = static_cast<size_t>(kb) * 1024ULL;
    }

    if (total * sizeof(double) <= strip_bytes) {
        std::vector<double> host(total, 0.0);
        for (const auto &kv : *local_ptr) {
            const auto &t = kv.second;
            if (t.empty()) continue;
            const size_t ri = sc.row_atom_pos.at(kv.first.first);
            const size_t ci = sc.col_atom_pos.at(kv.first.second);
            const size_t r0 = r_offs[ri], c0 = c_offs[ci];
            const size_t nr_t = t.shape[0], nc_t = t.shape[1];
            const double *src = t.ptr();
            for (size_t r = 0; r < nr_t; ++r) {
                std::copy_n(src + r * nc_t, nc_t, host.data() + (r0 + r) * cols + c0);
            }
        }
        dev_buf.upload(host);
        return;
    }

    // Stream row-atom strips (<= strip_bytes/rank) directly into dev_buf so host never allocates
    // a full dense W copy or triggers multi-GiB pageable H2D staging buffers.
    dev_buf.reserve(total);
    check(GPU_RUNTIME(Memset)(dev_buf.ptr(), 0, total * sizeof(double)));
    const size_t n_r = sc.local_row_atoms.size();
    std::vector<std::vector<const Map::value_type *>> by_row(n_r);
    for (const auto &kv : *local_ptr) {
        if (kv.second.empty()) continue;
        by_row[sc.row_atom_pos.at(kv.first.first)].push_back(&kv);
    }
    const size_t max_strip_rows = std::max<size_t>(1, strip_bytes / (cols * sizeof(double)));
    std::vector<double> strip;
    for (size_t r_beg = 0; r_beg < n_r;) {
        const size_t row_start = r_offs[r_beg];
        size_t r_end = r_beg + 1;
        size_t strip_rows = static_cast<size_t>(r_dims[r_beg]);
        while (r_end < n_r && r_offs[r_end] == row_start + strip_rows &&
               strip_rows + static_cast<size_t>(r_dims[r_end]) <= max_strip_rows) {
            strip_rows += static_cast<size_t>(r_dims[r_end]);
            ++r_end;
        }
        bool any_tile = false;
        for (size_t ri = r_beg; ri < r_end; ++ri) {
            if (!by_row[ri].empty()) { any_tile = true; break; }
        }
        if (any_tile) {
            const size_t strip_words = strip_rows * cols;
            strip.assign(strip_words, 0.0);
            for (size_t ri = r_beg; ri < r_end; ++ri) {
                const size_t local_r0 = r_offs[ri] - row_start;
                for (const auto *kv : by_row[ri]) {
                    const auto &t = kv->second;
                    const size_t ci = sc.col_atom_pos.at(kv->first.second);
                    const size_t c0 = c_offs[ci];
                    const size_t nr_t = t.shape[0], nc_t = t.shape[1];
                    const double *src = t.ptr();
                    for (size_t r = 0; r < nr_t; ++r) {
                        std::copy_n(src + r * nc_t, nc_t, strip.data() + (local_r0 + r) * cols + c0);
                    }
                }
            }
            check(GPU_RUNTIME(Memcpy)(dev_buf.ptr() + row_start * cols, strip.data(),
                                      strip_words * sizeof(double), gpu::host_to_device));
        }
        r_beg = r_end;
    }
}

inline Map download_matrix_2d(const Grid &grid, const SuperAtomCoefficients &sc,
                              const Buffer<double> &dev_buf, bool is_aux,
                              bool mirror_upper = false, bool local_upper = false) {
    const size_t rows = is_aux ? sc.U_R : sc.A_R;
    const size_t cols = is_aux ? sc.U_C : sc.A_C;
    Map cluster_out;
    if (rows > 0 && cols > 0) {
        const size_t n_r = sc.local_row_atoms.size();
        const size_t n_c = sc.local_col_atoms.size();
        const size_t total_tiles = n_r * n_c;
        const auto &r_dim = is_aux ? sc.row_atom_aux : sc.row_atom_ao;
        const auto &c_dim = is_aux ? sc.col_atom_aux : sc.col_atom_ao;
        const auto &r_offs = is_aux ? sc.row_atom_aux_off : sc.row_atom_ao_off;
        const auto &c_offs = is_aux ? sc.col_atom_aux_off : sc.col_atom_ao_off;

        // Reuse resident device metadata for GPU nonzero tile check (zero uploads)
        const auto &d_ro = is_aux ? sc.d_row_aux_off : sc.d_row_ao_off;
        const auto &d_co = is_aux ? sc.d_col_aux_off : sc.d_col_ao_off;
        const auto &d_rd = is_aux ? sc.d_row_aux : sc.d_row_ao;
        const auto &d_cd = is_aux ? sc.d_col_aux : sc.d_col_ao;
        sc.d_nz_d2h.reserve(total_tiles);
        const unsigned int nblocks = static_cast<unsigned int>(std::min<size_t>(total_tiles, 65535u));
        GPU_LAUNCH(sa_check_tiles_nonzero, nblocks, 128, 0, 0,
                   dev_buf.ptr(), cols, d_ro.ptr(), d_rd.ptr(), n_r,
                   d_co.ptr(), d_cd.ptr(), n_c, sc.d_nz_d2h.ptr());
        std::vector<unsigned char> nz_mask(total_tiles, 0);
        check(GPU_RUNTIME(Memcpy)(nz_mask.data(), sc.d_nz_d2h.ptr(), total_tiles, gpu::device_to_host));

        struct OutTileItem {
            int key_a, key_b;
            int out_dr, out_dc;
            size_t r0, c0;
            int src_dr, src_dc;
            int transpose;
        };
        std::vector<OutTileItem> items;
        items.reserve(mirror_upper ? total_tiles : total_tiles / 2 + 16);
        for (size_t ri = 0; ri < n_r; ++ri) {
            const int a = sc.local_row_atoms[ri];
            const int ca = mirror_upper ? sc.part.atom_to_cluster.at(a) : 0;
            const int dr = r_dim[ri];
            const size_t r0 = r_offs[ri];
            for (size_t ci = 0; ci < n_c; ++ci) {
                if (!nz_mask[ri * n_c + ci]) continue;
                const int b = sc.local_col_atoms[ci];
                const int cb = mirror_upper ? sc.part.atom_to_cluster.at(b) : 0;
                if (mirror_upper && ca > cb) continue;
                const int dc = c_dim[ci];
                const size_t c0 = c_offs[ci];
                // Cluster order and atom order need not agree. If the lower
                // cluster tile was omitted, retain its reflected atom block.
                if (!local_upper || a <= b)
                    items.push_back({a, b, dr, dc, r0, c0, dr, dc, 0});
                if (mirror_upper && ca < cb && (!local_upper || b < a)) {
                    items.push_back({b, a, dc, dr, r0, c0, dr, dc, 1});
                }
            }
        }

        if (!items.empty()) {
            std::sort(items.begin(), items.end(), [](const OutTileItem &x, const OutTileItem &y) {
                return (x.key_a != y.key_a) ? (x.key_a < y.key_a) : (x.key_b < y.key_b);
            });
            // Chunk GPU pack + pinned DMA to <= w_upload_strip_bytes() (default 64 MiB/rank)
            // so neither d_pack_d2h nor pinned_d2h grows as O(N^2 / P).
            const size_t max_chunk_words =
                std::max<size_t>(1, w_upload_strip_bytes() / sizeof(double));
            std::vector<PackOutTileDesc> batch_descs;
            for (size_t t0 = 0; t0 < items.size();) {
                batch_descs.clear();
                size_t batch_words = 0;
                size_t max_tile_words = 0;
                size_t t1 = t0;
                while (t1 < items.size()) {
                    const auto &it = items[t1];
                    const size_t w = size_t(it.src_dr) * size_t(it.src_dc);
                    if (t1 > t0 && batch_words + w > max_chunk_words) break;
                    batch_descs.push_back({batch_words, it.r0, it.c0, it.src_dr, it.src_dc, it.transpose});
                    batch_words += w;
                    max_tile_words = std::max(max_tile_words, w);
                    ++t1;
                }

                // Pack batch tiles contiguously on GPU (including upper->lower transposes).
                sc.d_pack_desc_d2h.upload(batch_descs);
                sc.d_pack_d2h.reserve(batch_words);
                dim3 pblocks(grid1d(max_tile_words),
                             static_cast<unsigned int>(std::min<size_t>(batch_descs.size(), 65535u)));
                GPU_LAUNCH(sa_pack_output_tiles, pblocks, 256, 0, 0,
                           dev_buf.ptr(), cols, sc.d_pack_desc_d2h.ptr(), batch_descs.size(), sc.d_pack_d2h.ptr());

                // Contiguous DMA into bounded pinned host staging buffer.
                double *pinned = sc.reserve_pinned_d2h(batch_words);
                check(GPU_RUNTIME(Memcpy)(pinned, sc.d_pack_d2h.ptr(), batch_words * sizeof(double),
                                          gpu::device_to_host));

                // Sequential memcpy + O(1) sorted emplace_hint into std::map.
                for (size_t k = 0; k < batch_descs.size(); ++k) {
                    const auto &it = items[t0 + k];
                    const size_t w = size_t(it.out_dr) * size_t(it.out_dc);
                    Tile tile({static_cast<size_t>(it.out_dr), static_cast<size_t>(it.out_dc)});
                    std::memcpy(tile.ptr(), pinned + batch_descs[k].out_off, w * sizeof(double));
                    cluster_out.emplace_hint(cluster_out.end(), std::make_pair(it.key_a, it.key_b), std::move(tile));
                }
                t0 = t1;
            }
        }
    }
    if (local_upper || grid.size() == 1) return cluster_out;
    return grid.to_owners(cluster_out);
}

// Reusable scratch buffers for panel broadcasts and permutations.
struct AsyncComm {
    GpuStream comm_stream = nullptr;
    GpuEvent bcast_done[2] = {nullptr, nullptr};
    GpuEvent slot_free[2] = {nullptr, nullptr};
    GpuEvent packed = nullptr;
    Buffer<double> db_a[2], db_b[2], db_c[2];
    Buffer<PackTile> pack_tiles;
    bool initialized = false;

    void ensure_init() {
        if (initialized) return;
        for (int i = 0; i < 2; ++i) {
            check(GPU_RUNTIME(EventCreateWithFlags)(&bcast_done[i], kEventDisableTiming));
            check(GPU_RUNTIME(EventCreateWithFlags)(&slot_free[i], kEventDisableTiming));
        }
        check(GPU_RUNTIME(EventCreateWithFlags)(&packed, kEventDisableTiming));
        initialized = true;
    }

    ~AsyncComm() {
        if (!initialized) return;
        for (int i = 0; i < 2; ++i) {
            if (bcast_done[i]) (void)GPU_RUNTIME(EventDestroy)(bcast_done[i]);
            if (slot_free[i]) (void)GPU_RUNTIME(EventDestroy)(slot_free[i]);
        }
        if (packed) (void)GPU_RUNTIME(EventDestroy)(packed);
    }

    AsyncComm() = default;
    AsyncComm(const AsyncComm &) = delete;
    AsyncComm &operator=(const AsyncComm &) = delete;
};

struct AsyncStreamGuard {
    AsyncComm &async;
    GpuStream stream = nullptr;
    bool owned_by_ddla = false;

    AsyncStreamGuard(AsyncComm &a, bool enable) : async(a) {
        if (!enable) return;
        check(GPU_RUNTIME(StreamCreateWithFlags)(&stream, kStreamNonBlocking));
        owned_by_ddla = bind_panel_stream(static_cast<void *>(stream));
        async.comm_stream = stream;
    }

    ~AsyncStreamGuard() {
        async.comm_stream = nullptr;
        if (!stream) return;
        (void)GPU_RUNTIME(StreamSynchronize)(stream);
        if (owned_by_ddla) {
            release_panel_stream();
        } else {
            (void)GPU_RUNTIME(StreamDestroy)(stream);
        }
    }

    AsyncStreamGuard(const AsyncStreamGuard &) = delete;
    AsyncStreamGuard &operator=(const AsyncStreamGuard &) = delete;
};

struct Workspace {
    Buffer<double> panel_c, gemm_out;
    Buffer<double> scratch1, scratch2, scratch3, scratch4;
    Buffer<size_t> u1, u2, u3;
    Buffer<int> i1;
    Buffer<TileDesc> tile_descs;
    Buffer<LpColDesc> lp_descs;
    BatchedGemmQueue bg;
    AsyncComm async;
    bool local_k = false;
    bool sub_audit = false;
    double ms_da = 0.0, ms_db = 0.0, ms_d_prep = 0.0;
    double ms_22a = 0.0, ms_22b = 0.0;
    double ms_rp = 0.0, ms_lp_11a = 0.0, ms_lp_11b = 0.0, ms_hc = 0.0;
};

inline bool sa_use_async_comm(const SuperAtomCoefficients &sc) {
    return panel_transport_is_ccl() && sc.c_on_device && (sc.nr > 1 || sc.nc > 1) &&
           !experiment_flag("GDLA_SUPERATOM_NO_ASYNC");
}

inline void sa_bcast(const SuperAtomCoefficients &sc, double *data, size_t words, int root, bool row,
                     GpuStream stream) {
    if (words == 0 || (row ? sc.nc : sc.nr) <= 1) return;
    if (stream) broadcast_panel_on_stream(data, words, root, row, static_cast<void *>(stream));
    else broadcast_panel(data, words, root, row);
}

// Communicate the panels of every step with send(step, slot, stream), then compute with use(step, slot).
// With overlap the panels of step i + 1 travel in the other slot while step i computes.
// local(step) is the part of a step that does not need its panels.
template <class Send, class Use, class Local = void (*)(size_t)>
inline void sweep_panels(Workspace &ws, bool overlap, size_t steps, Send send, Use use,
                         Local local = [](size_t) {}) {
    if (!steps) return;
    AsyncComm &async = ws.async;
    AsyncStreamGuard guard(async, overlap);
    if (!overlap) {
        for (size_t i = 0; i < steps; ++i) {
            send(i, 0, GpuStream(nullptr));
            local(i);
            use(i, 0);
        }
        return;
    }
    async.ensure_init();
    const GpuStream stream = async.comm_stream;
    // The first panels may read what the compute stream still writes.
    for (auto &event : async.slot_free) check(GPU_RUNTIME(EventRecord)(event, nullptr));
    auto enqueue = [&](size_t i) {
        const int slot = int(i & 1);
        check(GPU_RUNTIME(StreamWaitEvent)(stream, async.slot_free[slot], 0));
        send(i, slot, stream);
        check(GPU_RUNTIME(EventRecord)(async.bcast_done[slot], stream));
    };
    enqueue(0);
    for (size_t i = 0; i < steps; ++i) {
        const int slot = int(i & 1);
        if (i + 1 < steps) enqueue(i + 1);
        local(i);
        check(GPU_RUNTIME(StreamWaitEvent)(nullptr, async.bcast_done[slot], 0));
        use(i, slot);
        check(GPU_RUNTIME(EventRecord)(async.slot_free[slot], nullptr));
    }
    check(GPU_RUNTIME(StreamSynchronize)(stream));
}

// The C panels of one sweep. Each step owns a range of tiles, empty on ranks that only receive it.
struct CPanels {
    struct Step {
        size_t beg = 0, end = 0, max_words = 0;
        size_t rows = 0, ld = 0;
        size_t words() const { return rows * ld; }
    };
    const SuperAtomCoefficients &sc;
    const bool fwd;
    std::vector<PackTile> tiles;

    CPanels(const SuperAtomCoefficients &coefficients, bool forward) : sc(coefficients), fwd(forward) {}

    void add(Step &s, int f, size_t row, int a, size_t col) {
        const size_t rows = sc.fused_size(f), cols = sc.ao_sizes.at(a);
        tiles.push_back({sc.c_offset(fwd, f, a), row * s.ld + col, safe_int(rows, "C tile"),
                         safe_int(cols, "C tile")});
        s.max_words = std::max(s.max_words, rows * cols);
        s.end = tiles.size();
    }

    // C[f; k] over the atoms f of the given clusters that have a neighbor in cluster k.
    // keep(f, row, count) gets each of them.
    template <class Keep>
    Step atom_rows(const std::vector<int> &clusters, int k, bool root, Keep keep) {
        const auto &ck = sc.part.clusters[k];
        Step s;
        s.beg = s.end = tiles.size();
        s.ld = ck.ao_total;
        for (int c : clusters) {
            if (!sc.c_has(c, k)) continue;
            for (int f : sc.part.clusters[c].members) {
                if (std::none_of(ck.members.begin(), ck.members.end(),
                                 [&](int a) { return sc.part.atom_c_has(f, a); }))
                    continue;
                if (root)
                    for (int a : ck.members) add(s, f, s.rows, a, sc.part.atom_ao_off.at(a));
                keep(f, s.rows, sc.fused_size(f));
                s.rows += sc.fused_size(f);
            }
        }
        return s;
    }

    // C[k; a] over the atoms a of the given clusters that have a neighbor in cluster k.
    // keep(a, column, width) gets each of them.
    template <class Keep>
    Step cluster_row(const std::vector<int> &clusters, int k, bool root, Keep keep) {
        const auto &ck = sc.part.clusters[k];
        Step s;
        s.beg = s.end = tiles.size();
        std::vector<std::pair<int, size_t>> columns;
        for (int c : clusters) {
            if (!sc.c_has(k, c)) continue;
            for (int a : sc.part.clusters[c].members) {
                if (std::none_of(ck.members.begin(), ck.members.end(),
                                 [&](int f) { return sc.part.atom_c_has(f, a); }))
                    continue;
                const size_t width = sc.ao_sizes.at(a);
                columns.emplace_back(a, s.ld);
                keep(a, s.ld, width);
                s.ld += width;
            }
        }
        s.rows = s.ld ? ck.fused_total : 0;
        if (root)
            for (int f : ck.members)
                for (const auto &c : columns) add(s, f, sc.part.atom_fused_off.at(f), c.first, c.second);
        return s;
    }

    void upload(Workspace &ws) const {
        if (sc.c_on_device) ws.async.pack_tiles.upload(tiles);
    }

    void pack(const Step &s, const Workspace &ws, double *panel, GpuStream stream) const {
        if (s.beg == s.end) return;
        const auto &store = fwd ? sc.c_fwd : sc.c_rev;
        if (sc.c_on_device) {
            const size_t count = s.end - s.beg;
            dim3 blocks(grid1d(s.max_words), static_cast<unsigned int>(std::min<size_t>(count, 65535u)));
            GPU_LAUNCH(sa_pack_tiles, blocks, 256, 0, stream,
                       store.device.ptr(), ws.async.pack_tiles.ptr() + s.beg, count, s.ld, panel);
            return;
        }
        std::vector<double> host(s.words(), 0.0);
        for (size_t t = s.beg; t < s.end; ++t) {
            const PackTile &d = tiles[t];
            if (d.src == SIZE_MAX) continue;
            for (int r = 0; r < d.rows; ++r)
                std::copy_n(store.host.data() + d.src + size_t(r) * d.cols, d.cols,
                            host.data() + d.dst + r * s.ld);
        }
        check(GPU_RUNTIME(Memcpy)(panel, host.data(), host.size() * sizeof(double), gpu::host_to_device));
    }
};

// The local columns that belong to the global clusters [begin, end). X, H, Y and the products that
// need them can be computed one window after the other. Only broadcasts of C are repeated.
struct ColWindow {
    int begin = 0, end = 0;
    std::vector<int> clusters;
    size_t atom0 = 0, atoms = 0;
    size_t ao0 = 0, ao = 0, aux0 = 0, aux = 0, fused0 = 0, fused = 0;

    ColWindow(const SuperAtomCoefficients &sc, int first, int last) : begin(first), end(last) {
        const auto &all = sc.col_clusters;
        const size_t c0 = std::lower_bound(all.begin(), all.end(), begin) - all.begin();
        const size_t c1 = std::lower_bound(all.begin(), all.end(), end) - all.begin();
        clusters.assign(all.begin() + c0, all.begin() + c1);
        for (size_t c = 0; c < c1; ++c)
            (c < c0 ? atom0 : atoms) += sc.part.clusters[all[c]].members.size();
        ao0 = sc.col_cl_ao_off[c0], ao = sc.col_cl_ao_off[c1] - ao0;
        aux0 = sc.col_cl_aux_off[c0], aux = sc.col_cl_aux_off[c1] - aux0;
        fused0 = sc.col_cl_fused_off[c0], fused = sc.col_cl_fused_off[c1] - fused0;
    }
    bool has(int cluster) const { return cluster >= begin && cluster < end; }
};

// Split the columns so that the work matrices of n_g signs fit in the free device memory. While X is
// built, a product as large as one X is added to it. Afterwards other_bytes are needed next to them.
// 512 MiB stay free for the runtimes and small buffers. All ranks get the same windows.
inline std::vector<ColWindow> column_windows(const Grid &grid, const SuperAtomCoefficients &sc, int n_g,
                                             size_t other_bytes) {
    const int M = sc.num_clusters(), most = (M + sc.nc - 1) / sc.nc;
    const auto width = [&](int parts) { return (most + parts - 1) / parts; };
    int parts = 1;
    if (const char *value = std::getenv("GDLA_SUPERATOM_WINDOWS")) {
        parts = std::max(1, std::atoi(value));
    } else {
        size_t max_ao = 0, max_fused = 0, free_bytes = 0, total_bytes = 0;
        for (const auto &cluster : sc.part.clusters) {
            max_ao = std::max(max_ao, cluster.ao_total);
            max_fused = std::max(max_fused, cluster.fused_total);
        }
        check(GPU_RUNTIME(MemGetInfo)(&free_bytes, &total_bytes));
        const size_t one = std::max(sc.F_R * sc.A_C, sc.A_R * sc.F_C) * sizeof(double);
        // Two slots, each with a panel of X or H for every sign and one of C.
        const size_t panels = 2 * size_t(n_g + 1) * std::max(sc.F_R * max_ao, sc.A_R * max_fused) * sizeof(double);
        const auto need = [&](int n) {
            const size_t part = one / most * width(n);
            return size_t(n_g) * part + panels + std::max(part, other_bytes) + (size_t(1) << 29);
        };
        while (parts < most && need(parts) > free_bytes) ++parts;
        if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
            std::fprintf(stderr, "GDLA_WINDOWS rank=%d signs=%d parts=%d need=%zu free=%zu\n", grid.rank(), n_g,
                         parts, need(parts), free_bytes);
    }
    MPI_Allreduce(MPI_IN_PLACE, &parts, 1, MPI_INT, MPI_MAX, grid.comm());
    const int step = std::max(1, width(parts)) * sc.nc;
    std::vector<ColWindow> windows;
    for (int begin = 0; begin < M; begin += step) windows.emplace_back(sc, begin, std::min(M, begin + step));
    return windows;
}

// Index lists of one stage, uploaded together.
struct IndexPool {
    std::vector<size_t> host;
    Buffer<size_t> device;
    size_t add(const std::vector<size_t> &list) {
        const size_t at = host.size();
        host.insert(host.end(), list.begin(), list.end());
        return at;
    }
    void upload() { device.upload(host); }
    const size_t *at(size_t offset) const { return device.ptr() + offset; }
};

// Row atoms that take part for one column atom. aux_off and ao_off have no gaps, fused_off points
// into X. aux_rows and ao_rows are the local rows of W and Sigma, null if they are the packed ones.
struct RowList {
    std::vector<int> aux, ao;
    std::vector<size_t> aux_off, ao_off;
    size_t aux_total = 0, ao_total = 0;
    const int *d_aux = nullptr, *d_ao = nullptr;
    const size_t *d_aux_off = nullptr, *d_ao_off = nullptr, *d_fused_off = nullptr;
    const size_t *aux_rows = nullptr, *ao_rows = nullptr;
};

// Far blocks of W in a few functions per atom: W_IJ = P_I w_IJ P_J^T with w_IJ = Q_I^T W_IJ Q_J.
// Far means that C couples the two atoms in neither direction.
struct FarW {
    int rank = 0;
    bool any = false;                // false if all pairs are near
    std::vector<unsigned char> near; // local row atoms x local column atoms
    std::map<int, RowList> near_rows; // of every atom, local or not
    Buffer<int> row_sizes;
    IndexPool row_index;
    // P and Q of the local row and column atoms, each (aux x rank)
    struct Basis {
        std::vector<size_t> off;
        Buffer<double> p, q;
    } row, col;
    SuperAtomCache coefficients; // P^T C
};

// Compact column-atom-contiguous GPU storage for near blocks of W: O(N/P) device memory.
// For each local column atom c, all near row atoms r (in ascending order of r, identical to
// FarW::near_rows[atom]) are packed contiguously as a (near_rows.aux_total x v_c) row-major block.
struct NearWStore {
    size_t n_r = 0, n_c = 0, total_words = 0;
    std::vector<size_t> col_off;
    std::vector<size_t> block_off;
    Buffer<double> data;

    void init(const SuperAtomCoefficients &sc, const FarW &far) {
        n_r = sc.local_row_atoms.size();
        n_c = sc.local_col_atoms.size();
        col_off.assign(n_c + 1, 0);
        block_off.assign(n_r * n_c, SIZE_MAX);
        size_t cur = 0;
        for (size_t c = 0; c < n_c; ++c) {
            col_off[c] = cur;
            const size_t v = sc.col_atom_aux[c];
            for (size_t r = 0; r < n_r; ++r) {
                if (!far.near[r * n_c + c]) continue;
                block_off[r * n_c + c] = cur;
                cur += static_cast<size_t>(sc.row_atom_aux[r]) * v;
            }
        }
        col_off[n_c] = cur;
        total_words = cur;
        data.reserve(total_words);
        if (total_words) check(GPU_RUNTIME(Memset)(data.ptr(), 0, total_words * sizeof(double)));
    }
    const double *col_ptr(size_t c) const { return data.ptr() + col_off[c]; }
    const double *block_ptr(size_t r, size_t c) const { return data.ptr() + block_off[r * n_c + c]; }
    double *block_mut(size_t r, size_t c) { return data.ptr() + block_off[r * n_c + c]; }
    void release() {
        data.release();
        col_off.clear();
        block_off.clear();
        total_words = 0;
    }
};

// W(U_R x U_C). With near set, only the blocks of near atom pairs are different from zero.
// When sparse != nullptr, data is empty and near blocks reside compactly in *sparse.
struct WMatrix {
    const Buffer<double> &data;
    const FarW *near = nullptr;
    const NearWStore *sparse = nullptr;
    bool has(const SuperAtomCoefficients &sc, int a, int b) const {
        return !near || sc.part.atom_c_has(a, b) || sc.part.atom_c_has(b, a);
    }
    bool has_local(const SuperAtomCoefficients &sc, size_t row_atom, size_t col_atom) const {
        return !near || near->near[row_atom * sc.local_col_atoms.size() + col_atom];
    }
};

// Column atoms of a window that W couples to one cluster, packed without gaps.
struct ColList {
    std::vector<size_t> atoms, offsets;
    size_t width = 0;
    size_t map = 0; // local columns in an IndexPool, only used with a pattern

    ColList(const SuperAtomCoefficients &sc, const ColWindow &win, const WMatrix &W, int cluster, bool is_aux,
            IndexPool &pool) {
        const auto &sizes = is_aux ? sc.col_atom_aux : sc.col_atom_ao;
        const auto &local = is_aux ? sc.col_atom_aux_off : sc.col_atom_ao_off;
        const auto &members = sc.part.clusters[cluster].members;
        std::vector<size_t> columns;
        for (size_t c = win.atom0; c < win.atom0 + win.atoms; ++c) {
            if (std::none_of(members.begin(), members.end(),
                             [&](int a) { return W.has(sc, a, sc.local_col_atoms[c]); }))
                continue;
            atoms.push_back(c);
            offsets.push_back(width);
            width += sizes[c];
            for (int k = 0; W.near && k < sizes[c]; ++k) columns.push_back(local[c] + k);
        }
        map = pool.add(columns);
    }
};

struct ScatterBlocks {
    std::vector<size_t> src, dst, counts;
    void add(size_t s, size_t d, size_t n) {
        src.push_back(s);
        dst.push_back(d);
        counts.push_back(n);
    }
};

// Stage: X_g(F_R x A_win) = C * G_g for g=0..n_g-1
inline void compute_x(const SuperAtomCoefficients &sc, const ColWindow &win, int n_g,
                      const Buffer<double> *const *G_arr, Buffer<double> *const *X_arr,
                      Workspace &ws) {
    const size_t x_words = sc.F_R * win.ao;
    for (int gi = 0; gi < n_g; ++gi) {
        X_arr[gi]->reserve(x_words);
        if (x_words > 0) check(GPU_RUNTIME(Memset)(X_arr[gi]->ptr(), 0, x_words * sizeof(double)));
    }

    struct StepPlan {
        int kappa;
        CPanels::Step c;
        ScatterBlocks rows;
    };
    std::vector<StepPlan> plans;
    CPanels panels(sc, true);
    size_t max_a_words = 0, max_b_words = 0;
    for (int kappa = 0; kappa < sc.num_clusters(); ++kappa) {
        if (!sc.c_any_with_col[kappa]) continue;
        StepPlan sp;
        sp.kappa = kappa;
        sp.c = panels.atom_rows(sc.row_clusters, kappa, sc.mycol == kappa % sc.nc,
                                [&](int a, size_t row, size_t count) {
                                    sp.rows.add(row, sc.row_atom_fused_off[sc.row_atom_pos.at(a)], count);
                                });
        max_a_words = std::max(max_a_words, sp.c.words());
        max_b_words = std::max(max_b_words, size_t(n_g) * sp.c.ld * win.ao);
        plans.push_back(std::move(sp));
    }

    const bool overlap = sa_use_async_comm(sc);
    auto &c_panel = ws.async.db_a;
    auto &g_panel = ws.async.db_b;
    for (int slot = 0; slot < (overlap ? 2 : 1); ++slot) {
        c_panel[slot].reserve(max_a_words);
        g_panel[slot].reserve(max_b_words);
    }
    panels.upload(ws);
    sweep_panels(ws, overlap, plans.size(), [&](size_t i, int slot, GpuStream stream) {
        const auto &sp = plans[i];
        panels.pack(sp.c, ws, c_panel[slot].ptr(), stream);
        sa_bcast(sc, c_panel[slot].ptr(), sp.c.words(), sp.kappa % sc.nc, true, stream);
        const int root_row = sp.kappa % sc.nr;
        const size_t g_words = sp.c.ld * win.ao;
        if (sc.myrow == root_row) {
            const size_t r0 = sc.row_cl_ao_off[sc.row_cluster_pos[sp.kappa]];
            for (int gi = 0; gi < n_g; ++gi)
                launch_copy_col_slice(G_arr[gi]->ptr() + r0 * sc.A_C, sp.c.ld, sc.A_C, win.ao0, win.ao,
                                      g_panel[slot].ptr() + size_t(gi) * g_words, stream);
        }
        sa_bcast(sc, g_panel[slot].ptr(), size_t(n_g) * g_words, root_row, false, stream);
    }, [&](size_t i, int slot) {
        const auto &sp = plans[i];
        if (!sp.c.rows || !win.ao) return;
        ws.gemm_out.reserve(sp.c.rows * win.ao);
        for (int gi = 0; gi < n_g; ++gi) {
            rm_gemm(sc.blas_ctx.handle(), false, false, sp.c.rows, win.ao, sp.c.ld,
                    1.0, c_panel[slot].ptr(), sp.c.ld,
                    g_panel[slot].ptr() + size_t(gi) * sp.c.ld * win.ao, win.ao,
                    0.0, ws.gemm_out.ptr(), win.ao);
            launch_scatter_add_rows(ws.gemm_out.ptr(), X_arr[gi]->ptr(),
                                    sp.rows.src, sp.rows.dst, sp.rows.counts, win.ao, win.ao, 0,
                                    ws.u1, ws.u2, ws.u3);
        }
    });
}

// Stage: Y_g(F_win x A_R) = C_rev * G_g^T for g=0..n_g-1
inline void compute_y(const SuperAtomCoefficients &sc, const ColWindow &win, int n_g,
                      const Buffer<double> *const *G_arr, Buffer<double> *const *Y_arr,
                      Workspace &ws, const WMatrix *W = nullptr) {
    const size_t y_words = win.fused * sc.A_R;
    for (int gi = 0; gi < n_g; ++gi) {
        Y_arr[gi]->reserve(y_words);
        if (y_words > 0) check(GPU_RUNTIME(Memset)(Y_arr[gi]->ptr(), 0, y_words * sizeof(double)));
    }

    // With a pattern of W, only Y[c; a] of its blocks (a, c) is needed. The rows of one cluster
    // of c atoms are then multiplied with the a atoms of that cluster only.
    struct Group {
        size_t row0 = 0, rows = 0, cols = 0, map = 0;
        ScatterBlocks add;
    };
    struct StepPlan {
        int kappa;
        CPanels::Step c;
        ScatterBlocks rows;
        std::vector<Group> groups;
    };
    const bool sparse = W && W->near;
    IndexPool pool;
    std::vector<StepPlan> plans;
    CPanels panels(sc, false);
    size_t max_a_words = 0, max_b_words = 0;
    for (int kappa = 0; kappa < sc.num_clusters(); ++kappa) {
        bool any = false;
        for (int cb = win.begin; cb < win.end && !any; ++cb) any = sc.c_has(cb, kappa);
        if (!any) continue;
        StepPlan sp;
        sp.kappa = kappa;
        std::vector<size_t> atoms;
        sp.c = panels.atom_rows(win.clusters, kappa, sc.myrow == kappa % sc.nr,
                                [&](int c, size_t row, size_t count) {
                                    atoms.push_back(sc.col_atom_pos.at(c));
                                    sp.rows.add(row, sc.col_atom_fused_off[atoms.back()] - win.fused0, count);
                                });
        const auto cluster_of = [&](size_t i) { return sc.part.atom_to_cluster.at(sc.local_col_atoms[atoms[i]]); };
        for (size_t i = 0, end; sparse && i < atoms.size(); i = end) {
            Group g;
            g.row0 = sp.rows.src[i];
            for (end = i; end < atoms.size() && cluster_of(end) == cluster_of(i); ++end) {
                g.add.add(sp.rows.src[end] - g.row0, sp.rows.dst[end], sp.rows.counts[end]);
                g.rows += sp.rows.counts[end];
            }
            std::vector<size_t> columns;
            for (size_t a = 0; a < sc.local_row_atoms.size(); ++a)
                if (std::any_of(atoms.begin() + i, atoms.begin() + end,
                                [&](size_t c) { return W->has_local(sc, a, c); }))
                    for (int k = 0; k < sc.row_atom_ao[a]; ++k) columns.push_back(sc.row_atom_ao_off[a] + k);
            g.cols = columns.size();
            g.map = pool.add(columns);
            if (g.cols) sp.groups.push_back(std::move(g));
        }
        max_a_words = std::max(max_a_words, size_t(n_g) * sc.A_R * sp.c.ld);
        max_b_words = std::max(max_b_words, sp.c.words());
        plans.push_back(std::move(sp));
    }

    const bool overlap = sa_use_async_comm(sc);
    auto &g_panel = ws.async.db_a;
    auto &c_panel = ws.async.db_b;
    for (int slot = 0; slot < (overlap ? 2 : 1); ++slot) {
        g_panel[slot].reserve(max_a_words);
        c_panel[slot].reserve(max_b_words);
    }
    panels.upload(ws);
    pool.upload();
    sweep_panels(ws, overlap, plans.size(), [&](size_t i, int slot, GpuStream stream) {
        const auto &sp = plans[i];
        const int root_col = sp.kappa % sc.nc;
        const size_t g_words = sc.A_R * sp.c.ld;
        if (sc.mycol == root_col) {
            const size_t c0 = sc.col_cl_ao_off[sc.col_cluster_pos[sp.kappa]];
            for (int gi = 0; gi < n_g; ++gi)
                launch_copy_col_slice(G_arr[gi]->ptr(), sc.A_R, sc.A_C, c0, sp.c.ld,
                                      g_panel[slot].ptr() + size_t(gi) * g_words, stream);
        }
        sa_bcast(sc, g_panel[slot].ptr(), size_t(n_g) * g_words, root_col, true, stream);
        panels.pack(sp.c, ws, c_panel[slot].ptr(), stream);
        sa_bcast(sc, c_panel[slot].ptr(), sp.c.words(), sp.kappa % sc.nr, false, stream);
    }, [&](size_t i, int slot) {
        const auto &sp = plans[i];
        if (!sp.c.rows || !sc.A_R) return;
        for (const Group &g : sp.groups) {
            ws.scratch1.reserve(g.cols * sp.c.ld);
            ws.gemm_out.reserve(g.rows * g.cols);
            for (int gi = 0; gi < n_g; ++gi) {
                GPU_LAUNCH(sa_gather_rows, grid1d(g.cols * sp.c.ld), 256, 0, 0,
                           g_panel[slot].ptr() + size_t(gi) * sc.A_R * sp.c.ld, sp.c.ld,
                           pool.at(g.map), g.cols, 0, sp.c.ld, ws.scratch1.ptr());
                rm_gemm(sc.blas_ctx.handle(), false, true, g.rows, g.cols, sp.c.ld,
                        1.0, c_panel[slot].ptr() + g.row0 * sp.c.ld, sp.c.ld, ws.scratch1.ptr(), sp.c.ld,
                        0.0, ws.gemm_out.ptr(), g.cols);
                launch_scatter_add_mapped(ws.gemm_out.ptr(), Y_arr[gi]->ptr(), g.add.src, g.add.dst, g.add.counts,
                                          pool.at(g.map), g.cols, sc.A_R, ws.u1, ws.u2, ws.u3);
            }
        }
        if (sparse) return;
        ws.gemm_out.reserve(sp.c.rows * sc.A_R);
        for (int gi = 0; gi < n_g; ++gi) {
            rm_gemm(sc.blas_ctx.handle(), false, true, sp.c.rows, sc.A_R, sp.c.ld,
                    1.0, c_panel[slot].ptr(), sp.c.ld,
                    g_panel[slot].ptr() + size_t(gi) * sc.A_R * sp.c.ld, sp.c.ld,
                    0.0, ws.gemm_out.ptr(), sc.A_R);
            launch_scatter_add_rows(ws.gemm_out.ptr(), Y_arr[gi]->ptr(),
                                    sp.rows.src, sp.rows.dst, sp.rows.counts, sc.A_R, sc.A_R, 0,
                                    ws.u1, ws.u2, ws.u3);
        }
    });
}

// Broadcast X_g[:, k] along the rows and C[c; k] along the columns for every cluster k of the window.
// use(k, x, c, atoms) gets the local atoms c with a neighbor in k and their offsets in the C panel.
template <class Use>
inline void sweep_x_and_c(const SuperAtomCoefficients &sc, const ColWindow &win, int n_g,
                          const Buffer<double> *const *X_arr, Workspace &ws, Use use) {
    struct Plan {
        int kappa;
        CPanels::Step c;
        std::vector<std::pair<int, size_t>> atoms;
    };
    std::vector<Plan> plans;
    CPanels panels(sc, false);
    size_t max_x_words = 0, max_c_words = 0;
    for (int kappa = win.begin; kappa < win.end; ++kappa) {
        if (!sc.c_any_with_col[kappa]) continue;
        const size_t A_k = sc.part.clusters[kappa].ao_total;
        Plan sp;
        sp.kappa = kappa;
        sp.c = panels.atom_rows(sc.col_clusters, kappa, sc.myrow == kappa % sc.nr,
                                [&](int c, size_t row, size_t) { sp.atoms.emplace_back(c, row * A_k); });
        max_x_words = std::max(max_x_words, size_t(n_g) * sc.F_R * A_k);
        max_c_words = std::max(max_c_words, sp.c.words());
        plans.push_back(std::move(sp));
    }

    const bool overlap = sa_use_async_comm(sc);
    auto &x_panel = ws.async.db_a;
    auto &c_panel = ws.async.db_b;
    for (int slot = 0; slot < (overlap ? 2 : 1); ++slot) {
        x_panel[slot].reserve(max_x_words);
        c_panel[slot].reserve(max_c_words);
    }
    panels.upload(ws);
    sweep_panels(ws, overlap, plans.size(), [&](size_t i, int slot, GpuStream stream) {
        const auto &sp = plans[i];
        const int root_col = sp.kappa % sc.nc;
        const size_t x_words = sc.F_R * sp.c.ld;
        if (sc.mycol == root_col) {
            const size_t c0 = sc.col_cl_ao_off[sc.col_cluster_pos[sp.kappa]] - win.ao0;
            for (int gi = 0; gi < n_g; ++gi)
                launch_copy_col_slice(X_arr[gi]->ptr(), sc.F_R, win.ao, c0, sp.c.ld,
                                      x_panel[slot].ptr() + size_t(gi) * x_words, stream);
        }
        sa_bcast(sc, x_panel[slot].ptr(), size_t(n_g) * x_words, root_col, true, stream);
        panels.pack(sp.c, ws, c_panel[slot].ptr(), stream);
        sa_bcast(sc, c_panel[slot].ptr(), sp.c.words(), sp.kappa % sc.nr, false, stream);
    }, [&](size_t i, int slot) {
        const auto &sp = plans[i];
        if (sc.F_R && sp.c.rows) use(sp.kappa, x_panel[slot].ptr(), c_panel[slot].ptr(), sp.atoms);
    });
}

__global__ void sa_add_sigma_pair(const double *pair, double *pos, double *neg, size_t words) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += size_t(gridDim.x) * blockDim.x) {
        pos[i] += pair[i];
        neg[i] += pair[words + i];
    }
}

// Broadcast W[:, b] along the rows and C[b; k] along the columns for every cluster b and the local clusters k
// of the window. use(k, c, w, c_block) gets every atom c of b with a neighbor in k and its rows of W.
template <class Rows, class Use>
inline void sweep_w_and_c(const SuperAtomCoefficients &sc, const ColWindow &win, const WMatrix &W,
                          const Rows &rows_of, Workspace &ws, Use use) {
    struct Plan {
        int b, turn;
        bool first;
        int kappa = -1;
        CPanels::Step c;
        std::vector<std::pair<int, size_t>> atoms;
    };
    std::vector<Plan> plans;
    std::map<int, size_t> w_off; // of every atom in the W panel of its cluster
    std::vector<size_t> w_words;
    CPanels panels(sc, true);
    size_t max_c_words = 0;
    for (int b = 0; b < sc.num_clusters(); ++b) {
        if (!sc.c_any_with_row[b]) continue;
        size_t words = 0;
        for (int atom : sc.part.clusters[b].members) {
            w_off[atom] = words;
            words += rows_of(atom).aux_total * sc.aux_sizes.at(atom);
        }
        const int turn = safe_int(w_words.size(), "W panels");
        w_words.push_back(words);
        bool first = true;
        for (int kappa : win.clusters) {
            if (!sc.c_has(b, kappa)) continue;
            Plan sp{b, turn, first, kappa, {}, {}};
            sp.c = panels.atom_rows({b}, kappa, sc.myrow == b % sc.nr, [&](int c, size_t row, size_t) {
                sp.atoms.emplace_back(c, row * sc.part.clusters[kappa].ao_total);
            });
            max_c_words = std::max(max_c_words, sp.c.words());
            plans.push_back(std::move(sp));
            first = false;
        }
        // The other processes of the row can still need the W panel.
        if (first) plans.push_back({b, turn, true, -1, {}, {}});
    }

    // Steps of one cluster b share its W panel. It is free again after the steps of the next cluster.
    auto &w_panel = ws.async.db_a;
    auto &c_panel = ws.async.db_b;
    for (int slot = 0; slot < 2; ++slot) {
        w_panel[slot].reserve(w_words.empty() ? 0 : *std::max_element(w_words.begin(), w_words.end()));
        c_panel[slot].reserve(max_c_words);
    }
    panels.upload(ws);
    sweep_panels(ws, true, plans.size(), [&](size_t i, int slot, GpuStream stream) {
        const auto &sp = plans[i];
        if (sp.first && w_words[sp.turn]) {
            double *panel = w_panel[sp.turn & 1].ptr();
            if (sc.mycol == sp.b % sc.nc)
                for (int atom : sc.part.clusters[sp.b].members) {
                    const RowList &rows = rows_of(atom);
                    const size_t c = sc.col_atom_pos.at(atom), v = sc.col_atom_aux[c];
                    if (!rows.aux_total) continue;
                    if (W.sparse)
                        check(GPU_RUNTIME(MemcpyAsync)(panel + w_off.at(atom), W.sparse->col_ptr(c),
                                                       rows.aux_total * v * sizeof(double),
                                                       gpu::device_to_device, stream));
                    else if (rows.aux_rows)
                        GPU_LAUNCH(sa_gather_rows, grid1d(rows.aux_total * v), 256, 0, stream, W.data.ptr(), sc.U_C,
                                   rows.aux_rows, rows.aux_total, sc.col_atom_aux_off[c], v, panel + w_off.at(atom));
                    else
                        launch_copy_col_slice(W.data.ptr(), rows.aux_total, sc.U_C, sc.col_atom_aux_off[c], v,
                                              panel + w_off.at(atom), stream);
                }
            sa_bcast(sc, panel, w_words[sp.turn], sp.b % sc.nc, true, stream);
        }
        panels.pack(sp.c, ws, c_panel[slot].ptr(), stream);
        sa_bcast(sc, c_panel[slot].ptr(), sp.c.words(), sp.b % sc.nr, false, stream);
    }, [&](size_t i, int slot) {
        const auto &sp = plans[i];
        if (!sc.F_R) return;
        for (const auto &[atom, c_off] : sp.atoms)
            use(sp.kappa, atom, w_panel[sp.turn & 1].ptr() + w_off.at(atom), c_panel[slot].ptr() + c_off);
    });
}

// Every process of a row (or column) holds a part of the sum of all Sigma blocks of that row (column), in sums as
// one block of both signs for each of them. Send the parts to their owners and add those that arrive.
inline void exchange_sums(const SuperAtomCoefficients &sc, bool row, const double *sums, double *received,
                          Buffer<double> *const *sigma) {
    const size_t words = sc.A_R * sc.A_C;
    const int peers = row ? sc.nc : sc.nr, me = row ? sc.mycol : sc.myrow;
    // XOR pairs are disjoint at each step.
    for (int mask = 0; mask < peers; ++mask) {
        const int peer = me ^ mask;
        const double *pair = sums + peer * 2 * words;
        if (mask) {
            exchange_panel(row ? sc.myrow * sc.nc + peer : peer * sc.nc + sc.mycol, pair, received, 2 * words);
            pair = received;
        }
        GPU_LAUNCH(sa_add_sigma_pair, grid1d(words), 256, 0, 0, pair, sigma[0]->ptr(), sigma[1]->ptr(), words);
    }
}

// CWCG Term 22 v2: zero fill-in, zero permute, full-U_R Step 22-a (shared across n_g) + fused split-K Step 22-b!
// With local K the sum runs over the local columns of X. Otherwise X is broadcast along the rows.
inline void run_cwcg_term22(const SuperAtomCoefficients &sc, const ColWindow &win, const WMatrix &W,
                            int n_g, const Buffer<double> *const *X_arr,
                            Buffer<double> *const *Sigma_arr, Workspace &ws) {
    const bool rows22 = std::all_of(sc.row_atom_ao.begin(), sc.row_atom_ao.end(),
                                    [](int n) { return n == 22; });
    size_t full_panels = 0, mapped_panels = 0, split_gemms = 0;
    const size_t max_chunk_bytes = 256ULL * 1024ULL * 1024ULL;
    RowList all;
    all.aux_total = sc.U_R;
    all.aux = sc.row_atom_aux;
    all.ao = sc.row_atom_ao;
    all.aux_off = sc.row_atom_aux_off;
    all.ao_off = sc.row_atom_ao_off;
    all.ao_total = sc.A_R;
    all.d_aux = sc.d_row_aux.ptr();
    all.d_ao = sc.d_row_ao.ptr();
    all.d_aux_off = sc.d_row_aux_off.ptr();
    all.d_ao_off = sc.d_row_ao_off.ptr();
    all.d_fused_off = sc.d_row_fused_off.ptr();

    const auto rows_of = [&](int atom) -> const RowList & {
        return W.near ? W.near->near_rows.at(atom) : all;
    };

    // Sigma[r; c] += X[r; kappa] (W[r; c] C[c; kappa])^T for one atom c. w_rows(first, count) gives rows of W[:, c].
    const auto add_block = [&](int kappa, int atom_c, const double *C_rev_c, std::array<const double *, 2> x,
                               size_t x_ld, const auto &w_rows, std::array<double *, 2> out, size_t c_ao_off) {
        const auto &cl_k = sc.part.clusters[kappa];
        const size_t A_k = cl_k.ao_total;
        const auto [xp0, xp1] = x;
        const RowList &rows = rows_of(atom_c);
        const size_t n_r = rows.aux.size();
        if (!n_r) return;
        // Build exact active q_map for (atom_c, b in kappa) — zero fill-in!
        std::vector<int> q_map;
        q_map.reserve(A_k);
        for (int atom_b : cl_k.members) {
            if (!sc.part.atom_c_has(atom_c, atom_b)) continue;
            const size_t q0 = sc.part.atom_ao_off.at(atom_b);
            const size_t qb = sc.ao_sizes.at(atom_b);
            for (size_t q = 0; q < qb; ++q) q_map.push_back(static_cast<int>(q0 + q));
        }
        const size_t A_act = q_map.size();
        if (A_act == 0) return;

        const size_t v_c = sc.aux_sizes.at(atom_c);
        const size_t s_c = sc.ao_sizes.at(atom_c);
        const size_t K_dim = s_c * A_act;

        bool full = rows22 && s_c == 22 && A_k == 88 && A_act == 88;
        for (size_t i = 0; full && i < A_act; ++i)
            full = q_map[i] == static_cast<int>(i);
        bool mapped = n_g == 2 && rows22 && s_c == 22 && A_k == 88 &&
                      A_act < 88 && A_act % 2 == 0;
        for (size_t i = 0; mapped && i < A_act; i += 2)
            mapped = q_map[i] % 2 == 0 && q_map[i + 1] == q_map[i] + 1;

        // Identity panels are already in GEMM order.
        if (!full) {
            ws.i1.upload(q_map);
            ws.scratch2.reserve(v_c * K_dim);
            GPU_LAUNCH(sa_compact_c_rev_notrans, grid1d(v_c * K_dim), 256, 0, 0,
                       C_rev_c, ws.i1.ptr(), v_c, s_c, A_k, A_act, ws.scratch2.ptr());
        }

        const size_t bytes_per_u = K_dim * sizeof(double);
        const size_t max_u_chunk = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(1, bytes_per_u));
        const size_t n_s_tiles = (s_c + 15) / 16;

        size_t r_beg = 0;
        while (r_beg < n_r) {
            size_t r_end = r_beg;
            size_t U_chunk = 0;
            size_t max_u_r = 0, max_p_r = 0;
            while (r_end < n_r && (U_chunk == 0 || U_chunk + rows.aux[r_end] <= max_u_chunk)) {
                U_chunk += rows.aux[r_end];
                max_u_r = std::max(max_u_r, static_cast<size_t>(rows.aux[r_end]));
                max_p_r = std::max(max_p_r, static_cast<size_t>(rows.ao[r_end]));
                ++r_end;
            }
            const size_t u_off = rows.aux_off[r_beg];
            const size_t a_off = rows.ao_off[r_beg];
            const size_t A_chunk = ((r_end < n_r) ? rows.ao_off[r_end] : rows.ao_total) - a_off;
            const size_t n_r_chunk = r_end - r_beg;

            const double *w = w_rows(u_off, U_chunk);

            auto t22_0 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
            // Step 22-a (shared across n_g): WC_c(U_chunk x s_c*A_act) = W_col * C_comp
            ws.scratch1.reserve(U_chunk * K_dim);
            // Two disjoint output slabs avoid a slow BLAS shape
            // on full panels. Splitting narrower panels loses time.
            const bool split = n_g == 2 && full && U_chunk >= 7168 && U_chunk <= 9216 &&
                               v_c >= 199 && v_c <= 220;
            if (split) ++split_gemms;
            const size_t block = split ? (U_chunk + 1) / 2 : U_chunk;
            for (size_t u = 0; u < U_chunk; u += block)
                rm_gemm(sc.blas_ctx.handle(), false, false, std::min(block, U_chunk - u), K_dim, v_c,
                        1.0, w + u * v_c, v_c, full ? C_rev_c : ws.scratch2.ptr(), K_dim,
                        0.0, ws.scratch1.ptr() + u * K_dim, K_dim);
            auto t22_1 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
            if (ws.sub_audit) ws.ms_22a += std::chrono::duration<double, std::milli>(t22_1 - t22_0).count();

            // Step 22-b: deterministic split-K fused reduction directly into Sigma_g[r, c]
            const size_t target_sk = (n_r_chunk < 64) ? 8 : 4;
            const size_t splitK = std::max<size_t>(1, std::min<size_t>(target_sk, max_u_r));
            const size_t max_p_tiles = (max_p_r + 15) / 16;
            const size_t partial_words = splitK * A_chunk * s_c;
            ws.scratch3.reserve(partial_words);
            if (n_g == 2) ws.scratch4.reserve(partial_words);

            dim3 rblocks(static_cast<unsigned int>(max_p_tiles * n_s_tiles),
                         static_cast<unsigned int>(std::min<size_t>(n_r_chunk * splitK, 65535u)));
            dim3 rthreads(16, 16);
            // Fused rows have width 22 on this path, so advancing X
            // by the first local fused row rebases all chunk offsets.
            const auto aligned = [](const double *ptr) {
                return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;
            };
            const bool use_vector = (full || mapped) && n_r_chunk * splitK <= 65535 &&
                U_chunk <= 2147483647u / (22 * x_ld) && x_ld % 2 == 0 &&
                aligned(xp0) && (n_g == 1 || aligned(xp1)) && aligned(ws.scratch1.ptr());
            if (!use_vector && full) ws.i1.upload(q_map);
            if (use_vector) {
                if (mapped) ++mapped_panels;
                else ++full_panels;
                // Selected rows are found by the kernel.
                const size_t *x_rows = rows.aux_rows ? rows.d_fused_off + r_beg : nullptr;
                const size_t offset = x_rows ? 0 : sc.row_atom_fused_off[r_beg] * x_ld;
                const unsigned int count = static_cast<unsigned int>(n_r_chunk * splitK);
                if (mapped) {
                    GPU_LAUNCH((sa_term22_full_panel<2, true>), count, 128, 0, 0,
                               xp0 + offset, xp1 + offset, ws.scratch1.ptr(),
                               ws.scratch3.ptr(), ws.scratch4.ptr(),
                               rows.d_aux + r_beg, rows.d_aux_off + r_beg,
                               static_cast<int>(n_r_chunk), static_cast<int>(splitK), static_cast<int>(x_ld),
                               ws.i1.ptr(), static_cast<int>(A_act), x_rows);
                } else if (n_g == 2) {
                    GPU_LAUNCH(sa_term22_full_panel<2>, count, 128, 0, 0,
                               xp0 + offset, xp1 + offset, ws.scratch1.ptr(),
                               ws.scratch3.ptr(), ws.scratch4.ptr(),
                               rows.d_aux + r_beg, rows.d_aux_off + r_beg,
                               static_cast<int>(n_r_chunk), static_cast<int>(splitK), static_cast<int>(x_ld),
                               nullptr, 88, x_rows);
                } else {
                    GPU_LAUNCH(sa_term22_full_panel<1>, count, 128, 0, 0,
                               xp0 + offset, nullptr, ws.scratch1.ptr(),
                               ws.scratch3.ptr(), nullptr,
                               rows.d_aux + r_beg, rows.d_aux_off + r_beg,
                               static_cast<int>(n_r_chunk), static_cast<int>(splitK), static_cast<int>(x_ld),
                               nullptr, 88, x_rows);
                }
            } else if (n_g == 2) {
                GPU_LAUNCH(sa_term22_reduce_x_wc<2>, rblocks, rthreads, 0, 0,
                           xp0, xp1, ws.scratch1.ptr(),
                           ws.scratch3.ptr(), ws.scratch4.ptr(),
                           rows.d_fused_off, rows.d_ao_off, rows.d_aux_off, rows.d_aux, rows.d_ao,
                           r_beg, n_r_chunk, u_off, a_off, A_chunk,
                           x_ld, s_c, ws.i1.ptr(), A_act, n_s_tiles, splitK);
            } else {
                GPU_LAUNCH(sa_term22_reduce_x_wc<1>, rblocks, rthreads, 0, 0,
                           xp0, nullptr, ws.scratch1.ptr(),
                           ws.scratch3.ptr(), nullptr,
                           rows.d_fused_off, rows.d_ao_off, rows.d_aux_off, rows.d_aux, rows.d_ao,
                           r_beg, n_r_chunk, u_off, a_off, A_chunk,
                           x_ld, s_c, ws.i1.ptr(), A_act, n_s_tiles, splitK);
            }
            if (n_g == 2) {
                GPU_LAUNCH(sa_term22_sum_partial<2>, grid1d(A_chunk * s_c), 256, 0, 0,
                           ws.scratch3.ptr(), ws.scratch4.ptr(),
                           out[0], out[1],
                           a_off, A_chunk, c_ao_off, s_c, sc.A_C, splitK, rows.ao_rows);
            } else {
                GPU_LAUNCH(sa_term22_sum_partial<1>, grid1d(A_chunk * s_c), 256, 0, 0,
                           ws.scratch3.ptr(), nullptr,
                           out[0], nullptr,
                           a_off, A_chunk, c_ao_off, s_c, sc.A_C, splitK, rows.ao_rows);
            }
            if (ws.sub_audit) { check(GPU_RUNTIME(DeviceSynchronize)()); ws.ms_22b += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t22_1).count(); }
            r_beg = r_end;
        }
    };

    if (ws.local_k) {
        const size_t words = sc.A_R * sc.A_C;
        // AO offset of every cluster on the process column that keeps it
        std::vector<size_t> ao_off(sc.num_clusters()), filled(sc.nc, 0);
        for (int b = 0; b < sc.num_clusters(); ++b) {
            ao_off[b] = filled[b % sc.nc];
            filled[b % sc.nc] += sc.part.clusters[b].ao_total;
        }
        Buffer<double> sums;
        sums.reserve(2 * words * sc.nc);
        check(GPU_RUNTIME(Memset)(sums.ptr(), 0, 2 * words * sc.nc * sizeof(double)));
        sweep_w_and_c(sc, win, W, rows_of, ws, [&](int kappa, int c, const double *w, const double *c_block) {
            const int b = sc.part.atom_to_cluster.at(c);
            const size_t v = sc.aux_sizes.at(c), k0 = sc.col_cl_ao_off[sc.col_cluster_pos[kappa]] - win.ao0;
            double *out = sums.ptr() + (b % sc.nc) * 2 * words;
            add_block(kappa, c, c_block, {X_arr[0]->ptr() + k0, X_arr[1]->ptr() + k0}, win.ao,
                      [&](size_t first, size_t) { return w + first * v; }, {out, out + words},
                      ao_off[b] + sc.part.atom_ao_off.at(c));
        });
        ws.async.db_a[0].reserve(2 * words);
        exchange_sums(sc, true, sums.ptr(), ws.async.db_a[0].ptr(), Sigma_arr);
    } else {
        sweep_x_and_c(sc, win, n_g, X_arr, ws, [&](int kappa, const double *x, const double *c_base,
                                                   const std::vector<std::pair<int, size_t>> &atoms) {
            const size_t A_k = sc.part.clusters[kappa].ao_total;
            for (const auto &[c, c_off] : atoms) {
                const size_t cpos = sc.col_atom_pos.at(c), v = sc.col_atom_aux[cpos], c0 = sc.col_atom_aux_off[cpos];
                const RowList &rows = rows_of(c);
                // Pack W[rows, c] contiguously for peak Step 22-a DGEMM throughput
                const auto w_rows = [&](size_t first, size_t count) -> const double * {
                    if (W.sparse) return W.sparse->col_ptr(cpos) + first * v;
                    ws.panel_c.reserve(count * v);
                    if (rows.aux_rows)
                        GPU_LAUNCH(sa_gather_rows, grid1d(count * v), 256, 0, 0, W.data.ptr(), sc.U_C,
                                   rows.aux_rows + first, count, c0, v, ws.panel_c.ptr());
                    else
                        launch_copy_col_slice(W.data.ptr() + first * sc.U_C, count, sc.U_C, c0, v, ws.panel_c.ptr());
                    return ws.panel_c.ptr();
                };
                add_block(kappa, c, c_base + c_off, {x, n_g == 2 ? x + sc.F_R * A_k : nullptr}, A_k, w_rows,
                          {Sigma_arr[0]->ptr(), n_g == 2 ? Sigma_arr[1]->ptr() : nullptr}, sc.col_atom_ao_off[cpos]);
            }
        });
    }
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_FULL_PANEL t22=%zu mapped=%zu split_wc=%zu\n", full_panels, mapped_panels, split_gemms);
}

// CWCG RightPartner: H[r, c](p_r, nu_c, s_c) = swap01(W[r, c]^T * X[r, c]) for the columns c of a window.
// H(A_R x F_win) replaces X(F_R x A_win) in the same buffer.
inline void run_cwcg_right_partner(const SuperAtomCoefficients &sc, const ColWindow &win,
                                   const WMatrix &W, Buffer<double> &XH, Workspace &ws) {
    if (sc.A_R == 0 || !win.atoms) return;
    const size_t max_tile_bytes = 128ULL * 1024ULL * 1024ULL;
    const size_t n_r = sc.local_row_atoms.size();

    // Pack a complete row interval before writing H. Input and output are
    // contiguous in row-atom order, but their byte boundaries can differ.
    // When H ends at or before X, visit intervals in ascending order. Any
    // skipped earlier interval ended H *after* X, so our write starts past
    // its input. Visit the rest in reverse: each previous remaining input
    // ends before the current write and all subsequent inputs are packed.
    using Range = std::pair<size_t, size_t>;
    std::vector<Range> forward, reverse;
    for (size_t first = 0; first < n_r;) {
        size_t last = first, x_count = 0, h_count = 0;
        while (last < n_r) {
            const size_t p = sc.row_atom_ao[last];
            const size_t x_next = x_count + p * sc.row_atom_aux[last] * win.ao;
            const size_t h_next = h_count + p * win.fused;
            if (last > first && std::max(x_next, h_next) > max_tile_bytes / sizeof(double))
                break;
            x_count = x_next;
            h_count = h_next;
            ++last;
        }
        const size_t x_end = sc.row_atom_fused_off[first] * win.ao + x_count;
        const size_t h_end = sc.row_atom_ao_off[first] * win.fused + h_count;
        (h_end > x_end ? reverse : forward).emplace_back(first, last);
        first = last;
    }
    forward.insert(forward.end(), reverse.rbegin(), reverse.rend());
    for (const auto &range : forward) {
        const size_t r_beg = range.first, r_end = range.second;
        std::vector<TileDesc> x_descs, h_descs;
        size_t x_words = 0, tmp_words = 0;
        for (size_t r = r_beg; r < r_end; ++r) {
            for (size_t cpos = win.atom0; cpos < win.atom0 + win.atoms; ++cpos) {
                const int u = sc.row_atom_aux[r], p = sc.row_atom_ao[r];
                const int v = sc.col_atom_aux[cpos], s = sc.col_atom_ao[cpos];
                h_descs.push_back({tmp_words, sc.row_atom_ao_off[r], sc.col_atom_fused_off[cpos] - win.fused0, v, p, s});
                tmp_words += size_t(v) * p * s;
                if (!W.has_local(sc, r, cpos)) continue;
                x_descs.push_back({x_words, sc.row_atom_fused_off[r], sc.col_atom_ao_off[cpos] - win.ao0, u, p, s});
                x_words += size_t(u) * p * s;
            }
        }
        ws.scratch1.reserve(x_words);
        ws.scratch2.reserve(tmp_words);
        // Blocks without W give H = 0.
        if (x_descs.size() < h_descs.size())
            check(GPU_RUNTIME(Memset)(ws.scratch2.ptr(), 0, tmp_words * sizeof(double)));
        ws.tile_descs.upload(x_descs);
        size_t max_w = 0;
        for (const auto &d : x_descs) max_w = std::max(max_w, size_t(d.d0) * d.d1 * d.d2);
        dim3 b1(grid1d(max_w), static_cast<unsigned int>(std::min<size_t>(x_descs.size(), 65535u)));
        if (!x_descs.empty())
            GPU_LAUNCH(sa_pack_x_tiles, b1, 256, 0, 0, XH.ptr(), win.ao, ws.tile_descs.ptr(), x_descs.size(), ws.scratch1.ptr());

        size_t idx = 0, h = 0;
        for (size_t r = r_beg; r < r_end; ++r) {
            const size_t u = sc.row_atom_aux[r], p = sc.row_atom_ao[r];
            for (size_t cpos = win.atom0; cpos < win.atom0 + win.atoms; ++cpos, ++h) {
                if (!W.has_local(sc, r, cpos)) continue;
                const size_t v = sc.col_atom_aux[cpos], s = sc.col_atom_ao[cpos];
                const double *W_ptr = W.sparse ? W.sparse->block_ptr(r, cpos)
                                               : W.data.ptr() + sc.row_atom_aux_off[r] * sc.U_C + sc.col_atom_aux_off[cpos];
                const size_t ld_w = W.sparse ? v : sc.U_C;
                ws.bg.push(true, false, v, p * s, u,
                           W_ptr, ld_w, ws.scratch1.ptr() + x_descs[idx].tile_off, p * s,
                           ws.scratch2.ptr() + h_descs[h].tile_off, p * s, false);
                ++idx;
            }
        }
        ws.bg.flush(sc.blas_ctx.handle());

        ws.tile_descs.upload(h_descs);
        size_t max_hw = 0;
        for (const auto &d : h_descs) max_hw = std::max(max_hw, size_t(d.d0) * d.d1 * d.d2);
        dim3 b2(grid1d(max_hw), static_cast<unsigned int>(std::min<size_t>(h_descs.size(), 65535u)));
        GPU_LAUNCH(sa_scatter_right_partner_h, b2, 256, 0, 0,
                   ws.scratch2.ptr(), ws.tile_descs.ptr(), h_descs.size(), XH.ptr(), win.fused);
    }
}

// CWCG LeftPartner (H11) v3: zero fill-in Step 11-a + cluster-batched Z_alpha + zero-spill Step 11-b (16x less H RMW!).
inline void run_cwcg_left_partner(const SuperAtomCoefficients &sc, const ColWindow &win, const WMatrix &W,
                                  int n_g, const Buffer<double> *const *G_arr,
                                  Buffer<double> *const *H_arr, Workspace &ws) {
    size_t direct_chunks = 0;
    // One product per row of C is only efficient for wide blocks of W. Compressed ones are packed.
    const bool paired22 = n_g == 2 && sc.U_C >= 64 * sc.local_col_atoms.size() &&
                          std::all_of(sc.col_atom_ao.begin(), sc.col_atom_ao.end(), [](int n) { return n == 22; });

    struct LpPlan {
        int alpha;
        CPanels::Step c;
        // Atom and row of H of every column of the C panel
        std::vector<int> act_atom_i;
        std::vector<size_t> act_dst_row;
        ColList cols; // columns of the W panel
        size_t near_desc_off = 0;
        size_t near_desc_cnt = 0;
        size_t near_max_words = 0;
    };
    IndexPool pool;
    std::vector<NearWBlockDesc> near_descs_host;
    std::vector<LpPlan> plans;
    CPanels panels(sc, false);
    size_t max_a_words = 0, max_b_words = 0, max_c_words = 0;
    const size_t n_c_local = sc.local_col_atoms.size();
    for (int alpha = 0; alpha < sc.num_clusters(); ++alpha) {
        if (!sc.c_any_with_row[alpha]) continue;
        const auto &cl_a = sc.part.clusters[alpha];
        LpPlan sp{alpha, {}, {}, {}, ColList(sc, win, W, alpha, true, pool)};
        sp.c = panels.cluster_row(sc.row_clusters, alpha, sc.mycol == alpha % sc.nc, [&](int i, size_t, size_t width) {
            const size_t row = sc.row_atom_ao_off[sc.row_atom_pos.at(i)];
            for (size_t d = 0; d < width; ++d) {
                sp.act_atom_i.push_back(i);
                sp.act_dst_row.push_back(row + d);
            }
        });
        if (W.sparse && sc.myrow == alpha % sc.nr && sp.cols.width > 0) {
            const size_t ri = sc.row_cluster_pos[alpha];
            const size_t cl_r0 = sc.row_cl_aux_off[ri];
            sp.near_desc_off = near_descs_host.size();
            for (int atom_r : cl_a.members) {
                const size_t r = sc.row_atom_pos.at(atom_r);
                const size_t dst_r = sc.row_atom_aux_off[r] - cl_r0;
                const int u = sc.row_atom_aux[r];
                for (size_t j = 0; j < sp.cols.atoms.size(); ++j) {
                    const size_t c = sp.cols.atoms[j];
                    if (!W.has_local(sc, r, c)) continue;
                    const int v = sc.col_atom_aux[c];
                    near_descs_host.push_back({W.sparse->block_off[r * n_c_local + c], dst_r, sp.cols.offsets[j], u, v});
                    sp.near_max_words = std::max(sp.near_max_words, size_t(u) * v);
                }
            }
            sp.near_desc_cnt = near_descs_host.size() - sp.near_desc_off;
        }
        max_a_words = std::max(max_a_words, sp.c.words());
        max_b_words = std::max(max_b_words, cl_a.aux_total * sp.cols.width);
        max_c_words = std::max(max_c_words, size_t(n_g) * cl_a.ao_total * win.ao);
        plans.push_back(std::move(sp));
    }

    const bool overlap = sa_use_async_comm(sc);
    auto &c_panel = ws.async.db_a;
    auto &w_panel = ws.async.db_b;
    auto &g_panel = ws.async.db_c;
    for (int slot = 0; slot < (overlap ? 2 : 1); ++slot) {
        c_panel[slot].reserve(max_a_words);
        w_panel[slot].reserve(max_b_words);
        g_panel[slot].reserve(max_c_words);
    }
    panels.upload(ws);
    pool.upload();
    Buffer<NearWBlockDesc> near_descs_dev;
    if (!near_descs_host.empty()) near_descs_dev.upload(near_descs_host);
    sweep_panels(ws, overlap, plans.size(), [&](size_t i, int slot, GpuStream stream) {
        const auto &sp = plans[i];
        const auto &cl_a = sc.part.clusters[sp.alpha];
        panels.pack(sp.c, ws, c_panel[slot].ptr(), stream);
        sa_bcast(sc, c_panel[slot].ptr(), sp.c.words(), sp.alpha % sc.nc, true, stream);
        const int root_row = sp.alpha % sc.nr;
        const size_t g_words = cl_a.ao_total * win.ao;
        if (sc.myrow == root_row) {
            const size_t ri = sc.row_cluster_pos[sp.alpha];
            if (W.sparse) {
                if (sp.cols.width) {
                    check(GPU_RUNTIME(MemsetAsync)(w_panel[slot].ptr(), 0,
                                                   cl_a.aux_total * sp.cols.width * sizeof(double), stream));
                    if (sp.near_desc_cnt) {
                        dim3 grid_p(grid1d(sp.near_max_words),
                                    static_cast<unsigned int>(std::min<size_t>(sp.near_desc_cnt, 65535u)));
                        GPU_LAUNCH(sa_pack_near_w_panel, grid_p, 256, 0, stream,
                                   W.sparse->data.ptr(), w_panel[slot].ptr(), sp.cols.width,
                                   near_descs_dev.ptr() + sp.near_desc_off, sp.near_desc_cnt);
                    }
                }
            } else {
                const double *w = W.data.ptr() + sc.row_cl_aux_off[ri] * sc.U_C;
                if (!W.near)
                    launch_copy_col_slice(w, cl_a.aux_total, sc.U_C, win.aux0, win.aux, w_panel[slot].ptr(), stream);
                else if (sp.cols.width)
                    GPU_LAUNCH(sa_gather_cols, grid1d(cl_a.aux_total * sp.cols.width), 256, 0, stream, w,
                               cl_a.aux_total, sc.U_C, pool.at(sp.cols.map), sp.cols.width, w_panel[slot].ptr());
            }
            for (int gi = 0; gi < n_g; ++gi)
                launch_copy_col_slice(G_arr[gi]->ptr() + sc.row_cl_ao_off[ri] * sc.A_C, cl_a.ao_total, sc.A_C,
                                      win.ao0, win.ao, g_panel[slot].ptr() + size_t(gi) * g_words, stream);
        }
        sa_bcast(sc, w_panel[slot].ptr(), cl_a.aux_total * sp.cols.width, root_row, false, stream);
        sa_bcast(sc, g_panel[slot].ptr(), size_t(n_g) * g_words, root_row, false, stream);
    }, [&](size_t step, int slot) {
        const auto &sp = plans[step];
        const auto &cols = sp.cols.atoms, &w_off = sp.cols.offsets;
        const size_t w_cols = sp.cols.width;
        if (!sp.c.rows || cols.empty()) return;
        const auto &cl_a = sc.part.clusters[sp.alpha];
        const auto &act_atom_i = sp.act_atom_i;
        const auto &act_dst_row = sp.act_dst_row;
        const size_t A_act_R = sp.c.ld;
        const size_t c_last = cols.size();
        const double *c_horiz_base = c_panel[slot].ptr();
        const double *w_base = w_panel[slot].ptr();
        const double *gp0 = g_panel[slot].ptr();
        const double *gp1 = (n_g == 2) ? (gp0 + cl_a.ao_total * win.ao) : nullptr;

        // Sub-batch atoms in cl_a (up to 4 atoms per sub-batch) to balance:
        //   (1) large A_ichunk -> high-TFLOP/s Step 11-a DGEMM, and
        //   (2) 4x less HBM RMW on H_g in Step 11-b.
        const size_t n_members = cl_a.members.size();
        const size_t batch_atoms = 8;
        const size_t sub_z_budget = size_t(512) * 1024 * 1024;
        for (size_t m_beg = 0; m_beg < n_members; m_beg += batch_atoms) {
            const size_t m_end = std::min(n_members, m_beg + batch_atoms);
            const size_t sub_ao_base = sc.part.atom_ao_off.at(cl_a.members[m_beg]);
            size_t A_sub = 0;
            for (size_t mi = m_beg; mi < m_end; ++mi) A_sub += sc.ao_sizes.at(cl_a.members[mi]);
            const size_t target_ichunk = std::max<size_t>(
                1, sub_z_budget / std::max<size_t>(1, A_sub * w_cols * sizeof(double)));

            const double *Ga0 = gp0 + sub_ao_base * win.ao;
            const double *Ga1 = (n_g == 2) ? (gp1 + sub_ao_base * win.ao) : nullptr;

            for (size_t i_beg = 0; i_beg < A_act_R; i_beg += target_ichunk) {
                const size_t A_ichunk = std::min(target_ichunk, A_act_R - i_beg);
                std::vector<size_t> chunk_dst(act_dst_row.begin() + i_beg, act_dst_row.begin() + i_beg + A_ichunk);
                ws.u2.upload(chunk_dst);

                const size_t z_sub_words = A_sub * A_ichunk * w_cols;
                ws.scratch2.reserve(z_sub_words);

                bool any_active_in_chunk = false;
                for (size_t mi = m_beg; mi < m_end; ++mi) {
                    const int atom_a = cl_a.members[mi];
                    const size_t u_a = sc.aux_sizes.at(atom_a);
                    const size_t p_a = sc.ao_sizes.at(atom_a);
                    const size_t a_ao_rel = sc.part.atom_ao_off.at(atom_a) - sub_ao_base;
                    const size_t a_aux = sc.part.atom_aux_off.at(atom_a);
                    const size_t a_fused = sc.part.atom_fused_off.at(atom_a);
                    const double *Wa = w_base + a_aux * w_cols;

                    std::vector<size_t> i_src_col, i_rel_dst;
                    i_src_col.reserve(A_ichunk);
                    i_rel_dst.reserve(A_ichunk);
                    for (size_t rel = 0; rel < A_ichunk; ++rel) {
                        if (sc.part.atom_c_has(atom_a, act_atom_i[i_beg + rel])) {
                            i_src_col.push_back(i_beg + rel);
                            i_rel_dst.push_back(rel);
                        }
                    }
                    const size_t A_act_sub = i_src_col.size();
                    double *Z_dst = ws.scratch2.ptr() + a_ao_rel * A_ichunk * w_cols;
                    if (A_act_sub == 0) {
                        check(GPU_RUNTIME(Memset)(Z_dst, 0, p_a * A_ichunk * w_cols * sizeof(double)));
                        continue;
                    }
                    any_active_in_chunk = true;

                    auto tlp0 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
                    const size_t ca_rows = u_a * p_a;
                    ws.panel_c.reserve(ca_rows * A_act_sub);
                    if (A_act_sub == A_ichunk) {
                        launch_copy_col_slice(c_horiz_base + a_fused * A_act_R, ca_rows, A_act_R,
                                              i_beg, A_ichunk, ws.panel_c.ptr());
                        // Overwrites Z_dst completely (beta=0.0) — zero memset & zero scatter!
                        rm_gemm(sc.blas_ctx.handle(), true, false, p_a * A_ichunk, w_cols, u_a,
                                1.0, ws.panel_c.ptr(), p_a * A_ichunk, Wa, w_cols,
                                0.0, Z_dst, w_cols);
                    } else {
                        check(GPU_RUNTIME(Memset)(Z_dst, 0, p_a * A_ichunk * w_cols * sizeof(double)));
                        ws.u1.upload(i_src_col);
                        ws.u3.upload(i_rel_dst);
                        GPU_LAUNCH(sa_gather_cols, grid1d(ca_rows * A_act_sub), 256, 0, 0,
                                   c_horiz_base + a_fused * A_act_R, ca_rows, A_act_R,
                                   ws.u1.ptr(), A_act_sub, ws.panel_c.ptr());
                        const size_t pa_i = p_a * A_act_sub;
                        ws.scratch1.reserve(pa_i * w_cols);
                        rm_gemm(sc.blas_ctx.handle(), true, false, pa_i, w_cols, u_a,
                                1.0, ws.panel_c.ptr(), pa_i, Wa, w_cols,
                                0.0, ws.scratch1.ptr(), w_cols);
                        dim3 sblocks(grid1d(w_cols), static_cast<unsigned int>(std::min<size_t>(pa_i, 65535u)));
                        GPU_LAUNCH(sa_scatter_z_rows, sblocks, 256, 0, 0,
                                   ws.scratch1.ptr(), ws.scratch2.ptr(), ws.u3.ptr(),
                                   a_ao_rel, p_a, A_act_sub, A_ichunk, w_cols);
                    }
                    if (ws.sub_audit) {
                        check(GPU_RUNTIME(DeviceSynchronize)());
                        ws.ms_lp_11a += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tlp0).count();
                    }
                }

                if (!any_active_in_chunk) continue;

                // Step 11-b: batched GEMM over column atoms.
                auto tlp1 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
                if (paired22 && A_sub == 88 && A_ichunk <= 2147483647u / w_cols) {
                    // Z[p,i,nu] is a strided p x v_c matrix at fixed i.
                    // Multiply its transpose by each sign of G and add
                    // straight to H[i,c]. The row map is injective and
                    // atom blocks and signs have disjoint destinations.
                    ++direct_chunks;
                    size_t queued = 0;
                    for (size_t at = 0; at < c_last; ++at) {
                        const size_t c = cols[at];
                        for (size_t i = 0; i < A_ichunk; ++i) {
                            const auto *z = ws.scratch2.ptr() + i * w_cols + w_off[at];
                            const size_t off = chunk_dst[i] * win.fused + sc.col_atom_fused_off[c] - win.fused0;
                            for (int gi = 0; gi < n_g; ++gi)
                                ws.bg.push(true, false, sc.col_atom_aux[c], 22, A_sub,
                                           z, A_ichunk * w_cols,
                                           (gi ? Ga1 : Ga0) + sc.col_atom_ao_off[c] - win.ao0, win.ao,
                                           H_arr[gi]->ptr() + off, 22, true);
                            queued += 2;
                            if (queued == 8192) {
                                ws.bg.flush(sc.blas_ctx.handle());
                                queued = 0;
                            }
                        }
                    }
                    ws.bg.flush(sc.blas_ctx.handle());
                } else {
                    const size_t max_c_chunk_bytes = 256ULL * 1024ULL * 1024ULL;
                    size_t c_beg = 0;
                    while (c_beg < c_last) {
                        std::vector<LpColDesc> descs;
                        size_t z_words = 0, g_words = 0, c_words = 0;
                        size_t max_z_elem = 0, max_g_elem = 0, max_h_elem = 0;
                        size_t c_end = c_beg;
                        while (c_end < c_last) {
                            const size_t c = cols[c_end];
                            const int vc = sc.col_atom_aux[c];
                            const int sc_ao = sc.col_atom_ao[c];
                            const size_t dz = A_sub * A_ichunk * size_t(vc);
                            const size_t dg = A_sub * size_t(n_g) * size_t(sc_ao);
                            const size_t dc = A_ichunk * size_t(vc) * size_t(n_g) * size_t(sc_ao);
                            if (c_end > c_beg && (c_words + dc) * sizeof(double) > max_c_chunk_bytes) break;
                            descs.push_back({z_words, g_words, c_words,
                                             w_off[c_end],
                                             sc.col_atom_ao_off[c] - win.ao0,
                                             sc.col_atom_fused_off[c] - win.fused0, vc, sc_ao});
                            z_words += dz;
                            g_words += dg;
                            c_words += dc;
                            max_z_elem = std::max(max_z_elem, dz);
                            max_g_elem = std::max(max_g_elem, dg);
                            max_h_elem = std::max(max_h_elem, A_ichunk * size_t(vc) * size_t(sc_ao));
                            ++c_end;
                        }
                        const size_t n_c_chunk = descs.size();
                        ws.lp_descs.upload(descs);
                        ws.scratch3.reserve(z_words);
                        ws.gemm_out.reserve(g_words);
                        ws.scratch4.reserve(c_words);

                        dim3 zb(grid1d(max_z_elem), static_cast<unsigned int>(std::min<size_t>(n_c_chunk, 65535u)));
                        GPU_LAUNCH(sa_pack_lp_z, zb, 256, 0, 0,
                                   ws.scratch2.ptr(), A_sub, A_ichunk, w_cols,
                                   ws.lp_descs.ptr(), n_c_chunk, ws.scratch3.ptr());

                        dim3 gb(grid1d(max_g_elem), static_cast<unsigned int>(std::min<size_t>(n_c_chunk, 65535u)));
                        GPU_LAUNCH(sa_pack_lp_g, gb, 256, 0, 0,
                                   Ga0, Ga1, n_g, A_sub, win.ao,
                                   ws.lp_descs.ptr(), n_c_chunk, ws.gemm_out.ptr());

                        for (size_t k = 0; k < n_c_chunk; ++k) {
                            const auto &d = descs[k];
                            const size_t M_c = A_ichunk * size_t(d.v_c);
                            const size_t N_c = size_t(n_g) * size_t(d.s_c);
                            ws.bg.push(true, false, M_c, N_c, A_sub,
                                       ws.scratch3.ptr() + d.z_off, M_c,
                                       ws.gemm_out.ptr() + d.g_off, N_c,
                                       ws.scratch4.ptr() + d.c_off, N_c, false);
                        }
                        ws.bg.flush(sc.blas_ctx.handle());

                        dim3 hb(grid1d(max_h_elem), static_cast<unsigned int>(std::min<size_t>(n_c_chunk, 65535u)));
                        GPU_LAUNCH(sa_scatter_lp_h, hb, 256, 0, 0,
                                   ws.scratch4.ptr(), H_arr[0]->ptr(), (n_g == 2) ? H_arr[1]->ptr() : nullptr, n_g,
                                   ws.u2.ptr(), A_ichunk, win.fused,
                                   ws.lp_descs.ptr(), n_c_chunk);
                        c_beg = c_end;
                    }
                }
                if (ws.sub_audit) {
                    check(GPU_RUNTIME(DeviceSynchronize)());
                    ws.ms_lp_11b += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tlp1).count();
                }
            }
        }
    });
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_LP_DIRECT signs=%d chunks=%zu\n", n_g, direct_chunks);
}

// CWCG HC: Sigma[:, active_C] += H[:, kappa] * C_fwd[kappa, active_C]
// Fused n_g packed H_panel broadcast + single (n_g * A_R) x F_k GEMM + double-buffered async comm_stream overlap.
// HC holds H[r,k] and C_rev[b,k] on process column k. C^T T holds T[k,c]
// and C_fwd[k,b] on process row k. Broadcast only C within that line. Each
// rank accumulates one partial Sigma block for every process of the
// perpendicular line and exchanges them there. nr is a multiple of nc, as
// MPI_Dims_create gives it, so b % nr also fixes the process column of b.
inline bool can_keep_local_k(const SuperAtomCoefficients &sc, int n_g) {
    const int p = sc.nr;
    if (n_g != 2 || p < 2 || (p & (p - 1)) != 0 || p % sc.nc != 0 || !sa_use_async_comm(sc)) return false;
    // Use replicated cluster metadata only. Equal AO totals allow matched
    // pair exchanges. Bound the partial sums by the retired second H slot or 512 MiB.
    std::vector<size_t> ao(p, 0);
    std::vector<double> work(p, 0.0);
    size_t max_f = 0;
    double total = 0;
    for (int k = 0; k < sc.num_clusters(); ++k) {
        ao[k % p] += sc.part.clusters[k].ao_total;
        if (!sc.c_any_with_row[k]) continue;
        const size_t f = sc.part.clusters[k].fused_total;
        max_f = std::max(max_f, f);
        size_t cols = 0;
        for (int b = 0; b < sc.num_clusters(); ++b)
            if (sc.c_has(k, b)) cols += sc.part.clusters[b].ao_total;
        work[k % p] += double(f) * cols;
        total += double(f) * cols;
    }
    const size_t sum_words = 2 * ao[0] * (ao[0] * p / sc.nc) * p; // of C^T T, the larger ones
    if (!ao[0] || (ao[0] > max_f / p && sum_words > (size_t(64) << 20))) return false;
    for (int i = 0; i < p; ++i)
        if (ao[i] != ao[0] || work[i] > 1.2 * total / p) return false;
    return true;
}

template <bool CT, class Prepare>
inline void contract_local_k(const SuperAtomCoefficients &sc, const ColWindow &win,
                             Buffer<double> *const *sigma, Workspace &ws, Prepare prepare,
                             const std::map<int, ColList> &cols = {}, const IndexPool *pool = nullptr) {
    const int peers = CT ? sc.nr : sc.nc;
    const int line = CT ? sc.mycol : sc.myrow;
    const size_t words = sc.A_R * sc.A_C;
    const auto panel_ao = [&](int k) { return CT ? cols.at(k).width : sc.A_R; };
    // Clusters of every process row and the offsets of their AOs on the process that keeps them
    std::vector<std::vector<int>> owned(sc.nr);
    std::vector<size_t> ao_off(sc.num_clusters()), filled(peers, 0);
    for (int b = 0; b < sc.num_clusters(); ++b) {
        owned[b % sc.nr].push_back(b);
        ao_off[b] = filled[b % peers];
        filled[b % peers] += sc.part.clusters[b].ao_total;
    }

    struct Step {
        int k, root, peer;
        CPanels::Step c;
        ScatterBlocks add;
    };
    std::vector<Step> steps;
    CPanels panels(sc, CT);
    size_t max_c = 0, max_panel = 0, max_out = 0;
    for (int k : CT ? sc.row_clusters : win.clusters) {
        if (!sc.c_any_with_row[k]) continue;
        max_panel = std::max(max_panel, 2 * panel_ao(k) * sc.part.clusters[k].fused_total);
        for (int row = 0; row < sc.nr; ++row) {
            const int root = CT ? row % sc.nc : row;
            Step s{k, root, row % peers, {}, {}};
            s.c = panels.cluster_row(owned[row], k, line == root,
                                     [&](int b, size_t col, size_t n) {
                                         s.add.add(col, ao_off[sc.part.atom_to_cluster.at(b)] +
                                                            sc.part.atom_ao_off.at(b), n);
                                     });
            if (!s.c.ld) continue;
            max_c = std::max(max_c, s.c.words());
            max_out = std::max(max_out, (CT ? 1 : 2) * panel_ao(k) * s.c.ld);
            steps.push_back(std::move(s));
        }
    }

    auto &async = ws.async;
    auto &panel = async.db_a[0];
    auto &sums = async.db_a[1];
    panel.reserve(std::max(max_panel, 2 * words));
    sums.reserve(2 * words * peers);
    check(GPU_RUNTIME(Memset)(sums.ptr(), 0, 2 * words * peers * sizeof(double)));
    ws.gemm_out.reserve(max_out);
    for (auto &c : async.db_b) c.reserve(max_c);
    panels.upload(ws);
    sweep_panels(ws, true, steps.size(), [&](size_t i, int slot, GpuStream stream) {
        const auto &s = steps[i];
        panels.pack(s.c, ws, async.db_b[slot].ptr(), stream);
        sa_bcast(sc, async.db_b[slot].ptr(), s.c.words(), s.root, CT, stream);
    }, [&](size_t i, int slot) {
        const auto &s = steps[i];
        const size_t f = s.c.rows, width = s.c.ld;
        const auto *c = async.db_b[slot].ptr();
        auto *out = ws.gemm_out.ptr();
        auto *sum = sums.ptr() + s.peer * 2 * words;
        if (!CT) {
            rm_gemm(sc.blas_ctx.handle(), false, false, 2 * sc.A_R, width, f, 1.0,
                    panel.ptr(), f, c, width, 0.0, out, width);
            launch_scatter_add_cols(out, sum, s.add.src, s.add.dst, s.add.counts, 2 * sc.A_R, width, sc.A_C,
                                    ws.u1, ws.u2, ws.u3);
        } else if (const size_t n = panel_ao(s.k)) {
            for (int g = 0; g < 2; ++g) {
                rm_gemm(sc.blas_ctx.handle(), true, false, width, n, f, 1.0, c, width,
                        panel.ptr() + g * f * n, n, 0.0, out, n);
                if (pool)
                    launch_scatter_add_mapped(out, sum + g * words, s.add.src, s.add.dst, s.add.counts,
                                              pool->at(cols.at(s.k).map), n, sc.A_C, ws.u1, ws.u2, ws.u3);
                else
                    launch_scatter_add_rows(out, sum + g * words, s.add.src, s.add.dst, s.add.counts,
                                            n, sc.A_C, win.ao0, ws.u1, ws.u2, ws.u3);
            }
        }
    }, [&](size_t i) {
        if (!i || steps[i].k != steps[i - 1].k) prepare(steps[i].k, panel);
    });

    // The default stream is current again. Reuse the now idle H/T panel as the receive buffer.
    exchange_sums(sc, !CT, sums.ptr(), panel.ptr(), sigma);
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_LOCAL_K phase=%s row=%d col=%d panels=%zu peers=%d bytes_per_peer=%zu\n",
                     CT ? "CT" : "HC", sc.myrow, sc.mycol, steps.size(), peers - 1, 2 * words * sizeof(double));
}

inline void run_cwcg_hc(const SuperAtomCoefficients &sc, const ColWindow &win, int n_g,
                        const Buffer<double> *const *H_arr,
                        Buffer<double> *const *Sigma_arr, Workspace &ws) {
    const auto copy_h = [&](int k, double *panel, GpuStream stream) {
        const size_t f = sc.part.clusters[k].fused_total;
        const size_t f0 = sc.col_cl_fused_off[sc.col_cluster_pos[k]] - win.fused0;
        for (int gi = 0; gi < n_g; ++gi)
            launch_copy_col_slice(H_arr[gi]->ptr(), sc.A_R, win.fused, f0, f,
                                  panel + size_t(gi) * sc.A_R * f, stream);
    };
    if (ws.local_k) {
        contract_local_k<false>(sc, win, Sigma_arr, ws,
                                [&](int k, Buffer<double> &panel) { copy_h(k, panel.ptr(), nullptr); });
        return;
    }

    struct HcPlan {
        int kappa;
        CPanels::Step c;
        ScatterBlocks cols;
    };
    std::vector<HcPlan> plans;
    CPanels panels(sc, true);
    size_t max_h_words = 0, max_c_words = 0;
    for (int kappa = win.begin; kappa < win.end; ++kappa) {
        if (!sc.c_any_with_row[kappa]) continue;
        HcPlan sp;
        sp.kappa = kappa;
        sp.c = panels.cluster_row(sc.col_clusters, kappa, sc.myrow == kappa % sc.nr,
                                  [&](int b, size_t col, size_t width) {
                                      sp.cols.add(col, sc.col_atom_ao_off[sc.col_atom_pos.at(b)], width);
                                  });
        max_h_words = std::max(max_h_words, size_t(n_g) * sc.A_R * sc.part.clusters[kappa].fused_total);
        max_c_words = std::max(max_c_words, sp.c.words());
        plans.push_back(std::move(sp));
    }

    const bool overlap = sa_use_async_comm(sc);
    auto &h_panel = ws.async.db_a;
    auto &c_panel = ws.async.db_b;
    for (int slot = 0; slot < (overlap ? 2 : 1); ++slot) {
        h_panel[slot].reserve(max_h_words);
        c_panel[slot].reserve(max_c_words);
    }
    panels.upload(ws);
    sweep_panels(ws, overlap, plans.size(), [&](size_t i, int slot, GpuStream stream) {
        const auto &sp = plans[i];
        const int root_col = sp.kappa % sc.nc;
        panels.pack(sp.c, ws, c_panel[slot].ptr(), stream);
        sa_bcast(sc, c_panel[slot].ptr(), sp.c.words(), sp.kappa % sc.nr, false, stream);
        if (sc.mycol == root_col) copy_h(sp.kappa, h_panel[slot].ptr(), stream);
        sa_bcast(sc, h_panel[slot].ptr(), size_t(n_g) * sc.A_R * sc.part.clusters[sp.kappa].fused_total,
                 root_col, true, stream);
    }, [&](size_t i, int slot) {
        const auto &sp = plans[i];
        if (!sc.A_R || !sp.c.rows) return;
        const size_t rows = size_t(n_g) * sc.A_R, width = sp.c.ld;
        ws.gemm_out.reserve(rows * width);
        rm_gemm(sc.blas_ctx.handle(), false, false, rows, width, sp.c.rows,
                1.0, h_panel[slot].ptr(), sp.c.rows, c_panel[slot].ptr(), width,
                0.0, ws.gemm_out.ptr(), width);
        for (int gi = 0; gi < n_g; ++gi)
            launch_scatter_add_cols(ws.gemm_out.ptr() + size_t(gi) * sc.A_R * width, Sigma_arr[gi]->ptr(),
                                    sp.cols.src, sp.cols.dst, sp.cols.counts, sc.A_R, width, sc.A_C,
                                    ws.u1, ws.u2, ws.u3);
    });
}

// CWCG weight_y + CT: streams T_panel(F_kappa x A_win) one row-cluster kappa at a time (zero full T allocation!)
inline void prepare_weighted_y(const SuperAtomCoefficients &sc, const ColWindow &win, const WMatrix &W,
                               int n_g, const Buffer<double> *const *Y_arr, int kappa,
                               double *t_panel, Workspace &ws, const ColList &cols) {
    const auto &cl_k = sc.part.clusters[kappa];
    const size_t t_words = cl_k.fused_total * cols.width;
    const size_t ri_k = sc.row_cluster_pos[kappa];
    const size_t base_r_fused = sc.row_cl_fused_off[ri_k];
    std::vector<size_t> r_indices;
    for (int atom_r : cl_k.members) r_indices.push_back(sc.row_atom_pos.at(atom_r));

    const size_t max_tile_bytes = 128ULL * 1024ULL * 1024ULL;
    const size_t n_c = cols.atoms.size();
    if (W.near && n_c) check(GPU_RUNTIME(Memset)(t_panel, 0, size_t(n_g) * t_words * sizeof(double)));
    size_t c_beg = 0;
    while (c_beg < n_c) {
        std::vector<TileDesc> y_descs, t_descs;
        size_t y_words = 0, tmp_words = 0;
        size_t c_end = c_beg;
        while (c_end < n_c) {
            size_t add_y = 0, add_t = 0;
            const size_t c = cols.atoms[c_end], v = sc.col_atom_aux[c], sc_ao = sc.col_atom_ao[c];
            for (size_t rpos : r_indices) {
                if (!W.has_local(sc, rpos, c)) continue;
                add_y += v * sc_ao * sc.row_atom_ao[rpos];
                add_t += size_t(sc.row_atom_aux[rpos]) * sc_ao * sc.row_atom_ao[rpos];
            }
            if (c_end > c_beg && std::max(y_words + add_y, tmp_words + add_t) * sizeof(double) > max_tile_bytes)
                break;
            for (size_t rpos : r_indices) {
                if (!W.has_local(sc, rpos, c)) continue;
                const int u = sc.row_atom_aux[rpos], p = sc.row_atom_ao[rpos];
                const int vi = sc.col_atom_aux[c], si = sc.col_atom_ao[c];
                y_descs.push_back({y_words, sc.row_atom_ao_off[rpos], sc.col_atom_fused_off[c] - win.fused0, vi, p, si});
                t_descs.push_back({tmp_words, sc.row_atom_fused_off[rpos] - base_r_fused, cols.offsets[c_end], u, p, si});
                y_words += size_t(vi) * p * si;
                tmp_words += size_t(u) * p * si;
            }
            ++c_end;
        }
        ws.scratch1.reserve(y_words);
        ws.scratch2.reserve(tmp_words);
        const bool square22 = std::all_of(t_descs.begin(), t_descs.end(),
            [](const TileDesc &d) { return d.d1 == 22 && d.d2 == 22; });
        size_t max_yw = 0, max_tw = 0;
        for (const auto &d : y_descs) max_yw = std::max(max_yw, size_t(d.d0) * d.d1 * d.d2);
        for (const auto &d : t_descs) max_tw = std::max(max_tw, size_t(d.d0) * d.d1 * d.d2);
        dim3 b1(grid1d(max_yw), static_cast<unsigned int>(std::min<size_t>(y_descs.size(), 65535u)));
        dim3 b2(grid1d(max_tw), static_cast<unsigned int>(std::min<size_t>(t_descs.size(), 65535u)));

        for (int gi = 0; gi < n_g; ++gi) {
            ws.tile_descs.upload(y_descs);
            GPU_LAUNCH(sa_pack_y_tiles, b1, 256, 0, 0,
                       Y_arr[gi]->ptr(), sc.A_R, ws.tile_descs.ptr(), y_descs.size(), ws.scratch1.ptr(), 0);

            size_t idx = 0;
            for (size_t at = c_beg; at < c_end; ++at) {
                const size_t cpos = cols.atoms[at];
                const size_t v = sc.col_atom_aux[cpos], sc_ao = sc.col_atom_ao[cpos];
                for (size_t rpos : r_indices) {
                    if (!W.has_local(sc, rpos, cpos)) continue;
                    const size_t u = sc.row_atom_aux[rpos], p = sc.row_atom_ao[rpos];
                    const double *W_ptr = W.sparse ? W.sparse->block_ptr(rpos, cpos)
                                                   : W.data.ptr() + sc.row_atom_aux_off[rpos] * sc.U_C + sc.col_atom_aux_off[cpos];
                    const size_t ld_w = W.sparse ? v : sc.U_C;
                    ws.bg.push(false, false, u, sc_ao * p, v,
                               W_ptr, ld_w, ws.scratch1.ptr() + y_descs[idx].tile_off, sc_ao * p,
                               ws.scratch2.ptr() + t_descs[idx].tile_off, sc_ao * p, false);
                    ++idx;
                }
            }
            ws.bg.flush(sc.blas_ctx.handle());

            ws.tile_descs.upload(t_descs);
            if (square22) {
                dim3 planes(static_cast<unsigned int>(std::min<size_t>(max_tw / 484, 65535)), b2.y);
                GPU_LAUNCH(sa_scatter_weight_y_22, planes, 256, 0, 0,
                           ws.scratch2.ptr(), ws.tile_descs.ptr(), t_descs.size(),
                           t_panel + size_t(gi) * t_words, cols.width);
            } else {
                GPU_LAUNCH(sa_scatter_weight_y_t, b2, 256, 0, 0,
                           ws.scratch2.ptr(), ws.tile_descs.ptr(), t_descs.size(),
                           t_panel + size_t(gi) * t_words, cols.width);
            }
        }
        c_beg = c_end;
    }
}

inline void run_cwcg_weight_y_ct(const SuperAtomCoefficients &sc, const ColWindow &win, const WMatrix &W,
                                 int n_g, const Buffer<double> *const *Y_arr,
                                 Buffer<double> *const *Sigma_arr, Workspace &ws) {
    IndexPool pool;
    std::map<int, ColList> cols;
    for (int k = 0; k < sc.num_clusters(); ++k)
        if (sc.c_any_with_row[k] && (!ws.local_k || k % sc.nr == sc.myrow))
            cols.emplace(k, ColList(sc, win, W, k, false, pool));
    pool.upload();
    if (ws.local_k) {
        contract_local_k<true>(sc, win, Sigma_arr, ws, [&](int k, Buffer<double> &panel) {
            prepare_weighted_y(sc, win, W, n_g, Y_arr, k, panel.ptr(), ws, cols.at(k));
        }, cols, W.near ? &pool : nullptr);
        return;
    }

    struct CtPlan {
        int kappa;
        CPanels::Step c;
        ScatterBlocks rows;
    };
    std::vector<CtPlan> plans;
    CPanels panels(sc, false);
    size_t max_t_words = 0, max_c_words = 0;
    for (int kappa = 0; kappa < sc.num_clusters(); ++kappa) {
        if (!sc.c_any_with_row[kappa]) continue;
        CtPlan sp;
        sp.kappa = kappa;
        sp.c = panels.cluster_row(sc.row_clusters, kappa, sc.mycol == kappa % sc.nc,
                                  [&](int a, size_t col, size_t width) {
                                      sp.rows.add(col, sc.row_atom_ao_off[sc.row_atom_pos.at(a)], width);
                                  });
        max_t_words = std::max(max_t_words, size_t(n_g) * sc.part.clusters[kappa].fused_total * cols.at(kappa).width);
        max_c_words = std::max(max_c_words, sp.c.words());
        plans.push_back(std::move(sp));
    }

    const bool overlap = sa_use_async_comm(sc);
    auto &t_panel = ws.async.db_a;
    auto &c_panel = ws.async.db_b;
    for (int slot = 0; slot < (overlap ? 2 : 1); ++slot) {
        t_panel[slot].reserve(max_t_words);
        c_panel[slot].reserve(max_c_words);
    }
    panels.upload(ws);
    sweep_panels(ws, overlap, plans.size(), [&](size_t i, int slot, GpuStream stream) {
        const auto &sp = plans[i];
        panels.pack(sp.c, ws, c_panel[slot].ptr(), stream);
        sa_bcast(sc, c_panel[slot].ptr(), sp.c.words(), sp.kappa % sc.nc, true, stream);
        const int root_row = sp.kappa % sc.nr;
        if (sc.myrow == root_row) {
            // T is computed on the default stream, after the last use of this slot.
            prepare_weighted_y(sc, win, W, n_g, Y_arr, sp.kappa, t_panel[slot].ptr(), ws, cols.at(sp.kappa));
            if (stream) {
                check(GPU_RUNTIME(EventRecord)(ws.async.packed, nullptr));
                check(GPU_RUNTIME(StreamWaitEvent)(stream, ws.async.packed, 0));
            }
        }
        sa_bcast(sc, t_panel[slot].ptr(), size_t(n_g) * sc.part.clusters[sp.kappa].fused_total * cols.at(sp.kappa).width,
                 root_row, false, stream);
    }, [&](size_t i, int slot) {
        const auto &sp = plans[i];
        const size_t n = cols.at(sp.kappa).width;
        if (!sp.c.rows || !n) return;
        ws.gemm_out.reserve(sp.c.ld * n);
        for (int gi = 0; gi < n_g; ++gi) {
            rm_gemm(sc.blas_ctx.handle(), true, false, sp.c.ld, n, sp.c.rows,
                    1.0, c_panel[slot].ptr(), sp.c.ld,
                    t_panel[slot].ptr() + size_t(gi) * sp.c.rows * n, n,
                    0.0, ws.gemm_out.ptr(), n);
            if (W.near)
                launch_scatter_add_mapped(ws.gemm_out.ptr(), Sigma_arr[gi]->ptr(),
                                          sp.rows.src, sp.rows.dst, sp.rows.counts,
                                          pool.at(cols.at(sp.kappa).map), n, sc.A_C, ws.u1, ws.u2, ws.u3);
            else
                launch_scatter_add_rows(ws.gemm_out.ptr(), Sigma_arr[gi]->ptr(),
                                        sp.rows.src, sp.rows.dst, sp.rows.counts, n, sc.A_C, win.ao0,
                                        ws.u1, ws.u2, ws.u3);
        }
    });
}

// chi0_cross for the columns of Y(F_ywin x A_R), which are part of the columns of X(F_R x A_win)
inline void run_chi0_cross(const SuperAtomCoefficients &sc, const ColWindow &win, const Buffer<double> &X,
                           const ColWindow &ywin, const Buffer<double> &Y, Buffer<double> &chi0,
                           Workspace &ws, bool upper_only) {
    if (sc.A_R == 0 || !ywin.atoms) return;
    const size_t max_tile_bytes = 128ULL * 1024ULL * 1024ULL;
    const size_t n_r = sc.local_row_atoms.size();
    const size_t c_first = ywin.atom0, c_last = ywin.atom0 + ywin.atoms;
    std::vector<int> r_clusters(n_r, 0), c_clusters(c_last, 0);
    if (upper_only) {
        for (size_t r = 0; r < n_r; ++r) r_clusters[r] = sc.part.atom_to_cluster.at(sc.local_row_atoms[r]);
        for (size_t c = c_first; c < c_last; ++c) c_clusters[c] = sc.part.atom_to_cluster.at(sc.local_col_atoms[c]);
    }
    size_t r_beg = 0;
    while (r_beg < n_r) {
        std::vector<TileDesc> x_descs, y_descs;
        size_t x_words = 0, y_words = 0;
        size_t r_end = r_beg;
        while (r_end < n_r) {
            size_t add_x = 0, add_y = 0;
            const size_t u = sc.row_atom_aux[r_end], p = sc.row_atom_ao[r_end];
            const int ca = r_clusters[r_end];
            for (size_t cpos = c_first; cpos < c_last; ++cpos) {
                if (upper_only && ca > c_clusters[cpos]) continue;
                add_x += u * p * sc.col_atom_ao[cpos];
                add_y += size_t(sc.col_atom_aux[cpos]) * p * sc.col_atom_ao[cpos];
            }
            if (r_end > r_beg && std::max(x_words + add_x, y_words + add_y) * sizeof(double) > max_tile_bytes)
                break;
            for (size_t cpos = c_first; cpos < c_last; ++cpos) {
                if (upper_only && ca > c_clusters[cpos]) continue;
                const int ui = sc.row_atom_aux[r_end], pi = sc.row_atom_ao[r_end];
                const int vi = sc.col_atom_aux[cpos], si = sc.col_atom_ao[cpos];
                x_descs.push_back({x_words, sc.row_atom_fused_off[r_end], sc.col_atom_ao_off[cpos] - win.ao0, ui, pi, si});
                y_descs.push_back({y_words, sc.row_atom_ao_off[r_end], sc.col_atom_fused_off[cpos] - ywin.fused0, vi, pi, si});
                x_words += size_t(ui) * pi * si;
                y_words += size_t(vi) * pi * si;
            }
            ++r_end;
        }
        if (x_descs.empty()) {
            r_beg = r_end;
            continue;
        }
        ws.scratch1.reserve(x_words);
        ws.scratch2.reserve(y_words);

        ws.tile_descs.upload(x_descs);
        size_t max_xw = 0;
        for (const auto &d : x_descs) max_xw = std::max(max_xw, size_t(d.d0) * d.d1 * d.d2);
        dim3 b1(grid1d(max_xw), static_cast<unsigned int>(std::min<size_t>(x_descs.size(), 65535u)));
        GPU_LAUNCH(sa_pack_x_tiles, b1, 256, 0, 0, X.ptr(), win.ao, ws.tile_descs.ptr(), x_descs.size(), ws.scratch1.ptr());

        ws.tile_descs.upload(y_descs);
        size_t max_yw = 0;
        for (const auto &d : y_descs) max_yw = std::max(max_yw, size_t(d.d0) * d.d1 * d.d2);
        dim3 b2(grid1d(max_yw), static_cast<unsigned int>(std::min<size_t>(y_descs.size(), 65535u)));
        GPU_LAUNCH(sa_pack_y_tiles, b2, 256, 0, 0,
                   Y.ptr(), sc.A_R, ws.tile_descs.ptr(), y_descs.size(), ws.scratch2.ptr(), 1);

        size_t idx = 0;
        for (size_t r = r_beg; r < r_end; ++r) {
            const size_t u = sc.row_atom_aux[r], p = sc.row_atom_ao[r];
            const int ca = r_clusters[r];
            for (size_t cpos = c_first; cpos < c_last; ++cpos) {
                if (upper_only && ca > c_clusters[cpos]) continue;
                const size_t v = sc.col_atom_aux[cpos], s = sc.col_atom_ao[cpos];
                double *chi_ptr = chi0.ptr() + sc.row_atom_aux_off[r] * sc.U_C + sc.col_atom_aux_off[cpos];
                ws.bg.push(false, true, u, v, p * s,
                           ws.scratch1.ptr() + x_descs[idx].tile_off, p * s,
                           ws.scratch2.ptr() + y_descs[idx].tile_off, p * s,
                           chi_ptr, sc.U_C, true);
                ++idx;
            }
        }
        ws.bg.flush(sc.blas_ctx.handle());
        r_beg = r_end;
    }
}

// chi0_direct v4: column-atom batching (up to 8 atoms / 128 AO cols per pass over X_panel)
// with register-tiled X_panel reuse (8x less HBM reads) + batched NN Step D-b!
inline void run_chi0_direct(const SuperAtomCoefficients &sc, const ColWindow &win, int n_g,
                            const Buffer<double> *const *X_arr,
                            const Buffer<double> *const *G_arr,
                            Buffer<double> *const *chi0_arr, Workspace &ws, bool upper_only) {
    const bool rows22 = std::all_of(sc.row_atom_ao.begin(), sc.row_atom_ao.end(),
                                    [](int n) { return n == 22; });
    size_t full_panels = 0;
    const size_t max_chunk_bytes = 256ULL * 1024ULL * 1024ULL;
    const size_t n_r = sc.local_row_atoms.size();

    struct ActiveColAtom {
        int atom_c;
        const double *c_rev;
        size_t v_c, s_c, c_ao_off, c_aux_off;
        std::vector<int> q_map;
    };

    sweep_x_and_c(sc, win, n_g, X_arr, ws, [&](int kappa, const double *x_base, const double *c_base,
                                               const std::vector<std::pair<int, size_t>> &atoms) {
        const auto &cl_k = sc.part.clusters[kappa];
        const size_t A_k = cl_k.ao_total;
        const size_t x_stride = sc.F_R * A_k;
        std::vector<ActiveColAtom> act_atoms;
        act_atoms.reserve(atoms.size());
        for (const auto &[atom_c, c_off] : atoms) {
            std::vector<int> q_map;
            q_map.reserve(A_k);
            for (int atom_b : cl_k.members) {
                if (!sc.part.atom_c_has(atom_c, atom_b)) continue;
                const size_t q0 = sc.part.atom_ao_off.at(atom_b);
                const size_t qb = sc.ao_sizes.at(atom_b);
                for (size_t q = 0; q < qb; ++q) q_map.push_back(static_cast<int>(q0 + q));
            }
            const size_t cpos = sc.col_atom_pos.at(atom_c);
            act_atoms.push_back({atom_c, c_base + c_off,
                                 static_cast<size_t>(sc.col_atom_aux[cpos]), static_cast<size_t>(sc.col_atom_ao[cpos]),
                                 sc.col_atom_ao_off[cpos], sc.col_atom_aux_off[cpos], std::move(q_map)});
        }

        size_t idx_a = 0;
        while (idx_a < act_atoms.size()) {
            if (act_atoms[idx_a].s_c > 128) {
                const auto &at = act_atoms[idx_a++];
                const size_t A_act = at.q_map.size();
                const size_t K_dim = at.s_c * A_act;
                ws.i1.upload(at.q_map);
                ws.scratch2.reserve(K_dim * at.v_c);
                const double *C_rev_c = at.c_rev;
                GPU_LAUNCH(sa_compact_c_rev_trans, grid1d(K_dim * at.v_c), 256, 0, 0,
                           C_rev_c, ws.i1.ptr(), at.v_c, at.s_c, A_k, A_act, ws.scratch2.ptr());

                const size_t max_u_chunk = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(1, K_dim * sizeof(double)));
                const size_t n_s_tiles = (at.s_c + 15) / 16;
                const size_t n_q_tiles = (A_act + 63) / 64; // the kernel takes 64-wide q tiles
                size_t r_beg = 0;
                while (r_beg < n_r) {
                    size_t r_end = r_beg, U_chunk = 0, max_u_r = 0;
                    while (r_end < n_r && (U_chunk == 0 || U_chunk + sc.row_atom_aux[r_end] <= max_u_chunk)) {
                        U_chunk += sc.row_atom_aux[r_end];
                        max_u_r = std::max(max_u_r, static_cast<size_t>(sc.row_atom_aux[r_end]));
                        ++r_end;
                    }
                    const size_t u_off = sc.row_atom_aux_off[r_beg];
                    const size_t n_r_chunk = r_end - r_beg;
                    const size_t max_u_blocks = (max_u_r + 15) / 16;
                    ws.scratch1.reserve(U_chunk * K_dim);
                    dim3 blocks(static_cast<unsigned int>(n_s_tiles * n_q_tiles),
                                static_cast<unsigned int>(std::min<size_t>(n_r_chunk * max_u_blocks, 65535u)));
                    for (int gi = 0; gi < n_g; ++gi) {
                        GPU_LAUNCH(sa_chi0_direct_step_a, blocks, dim3(64, 4), 0, 0,
                                   x_base + size_t(gi) * x_stride, G_arr[gi]->ptr(), ws.scratch1.ptr(),
                                   sc.d_row_fused_off.ptr(), sc.d_row_ao_off.ptr(), sc.d_row_aux_off.ptr(),
                                   sc.d_row_aux.ptr(), sc.d_row_ao.ptr(),
                                   r_beg, n_r_chunk, u_off, max_u_blocks,
                                   A_k, sc.A_C, at.c_ao_off, at.s_c,
                                   ws.i1.ptr(), A_act, n_q_tiles);
                        double *Ch = chi0_arr[gi]->ptr() + u_off * sc.U_C + at.c_aux_off;
                        rm_gemm(sc.blas_ctx.handle(), false, false, U_chunk, at.v_c, K_dim,
                                1.0, ws.scratch1.ptr(), K_dim, ws.scratch2.ptr(), at.v_c,
                                1.0, Ch, sc.U_C);
                    }
                    r_beg = r_end;
                }
                continue;
            }

            // Greedily build batch of column atoms (<= 8 atoms, S_batch <= 128, union fill-in <= 1.30x)
            size_t b_beg = idx_a;
            size_t b_end = b_beg + 1;
            size_t S_batch = act_atoms[b_beg].s_c;
            size_t sum_s_q = act_atoms[b_beg].s_c * act_atoms[b_beg].q_map.size();
            std::vector<uint8_t> q_in_union(A_k, 0);
            for (int q : act_atoms[b_beg].q_map) q_in_union[q] = 1;
            size_t union_q_cnt = act_atoms[b_beg].q_map.size();

            const int batch_cb = sc.part.atom_to_cluster.at(act_atoms[b_beg].atom_c);
            while (b_end < act_atoms.size() && (b_end - b_beg) < 8) {
                const auto &cand = act_atoms[b_end];
                if (sc.part.atom_to_cluster.at(cand.atom_c) != batch_cb) break;
                if (S_batch + cand.s_c > 128) break;
                size_t new_union_q = union_q_cnt;
                for (int q : cand.q_map) {
                    if (!q_in_union[q]) ++new_union_q;
                }
                const size_t new_S = S_batch + cand.s_c;
                const size_t new_sum = sum_s_q + cand.s_c * cand.q_map.size();
                if (new_S * new_union_q * 10 > new_sum * 13) break;
                for (int q : cand.q_map) q_in_union[q] = 1;
                union_q_cnt = new_union_q;
                S_batch = new_S;
                sum_s_q = new_sum;
                ++b_end;
            }
            idx_a = b_end;

            std::vector<int> q_map_union;
            q_map_union.reserve(union_q_cnt);
            for (size_t q = 0; q < A_k; ++q) {
                if (q_in_union[q]) q_map_union.push_back(static_cast<int>(q));
            }
            const size_t A_act_u = q_map_union.size();
            const size_t K_batch = S_batch * A_act_u;

            std::vector<size_t> s_col_ao_off;
            s_col_ao_off.reserve(S_batch);
            std::vector<size_t> batch_s_off, batch_c_off;
            size_t cur_s = 0, total_c_comp = 0;
            for (size_t j = b_beg; j < b_end; ++j) {
                const auto &at = act_atoms[j];
                batch_s_off.push_back(cur_s);
                batch_c_off.push_back(total_c_comp);
                for (size_t s_i = 0; s_i < at.s_c; ++s_i) s_col_ao_off.push_back(at.c_ao_off + s_i);
                cur_s += at.s_c;
                total_c_comp += at.s_c * A_act_u * at.v_c;
            }

            size_t n_r_eff = n_r;
            if (upper_only) {
                n_r_eff = 0;
                while (n_r_eff < n_r && sc.part.atom_to_cluster.at(sc.local_row_atoms[n_r_eff]) <= batch_cb)
                    ++n_r_eff;
                if (n_r_eff == 0) continue;
            }

            // Shared C_comp_T compaction across all n_g!
            auto ts0 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
            ws.i1.upload(q_map_union);
            ws.u1.upload(s_col_ao_off);
            ws.scratch2.reserve(total_c_comp);
            for (size_t j = b_beg; j < b_end; ++j) {
                const auto &at = act_atoms[j];
                const size_t K_j = at.s_c * A_act_u;
                const double *C_rev_c = at.c_rev;
                GPU_LAUNCH(sa_compact_c_rev_trans, grid1d(K_j * at.v_c), 256, 0, 0,
                           C_rev_c, ws.i1.ptr(), at.v_c, at.s_c, A_k, A_act_u,
                           ws.scratch2.ptr() + batch_c_off[j - b_beg]);
            }
            if (ws.sub_audit) { check(GPU_RUNTIME(DeviceSynchronize)()); ws.ms_d_prep += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count(); }

            const size_t bytes_per_u = K_batch * sizeof(double);
            const size_t max_u_chunk = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(1, bytes_per_u));
            const size_t n_q_tiles = (A_act_u + 63) / 64;

            size_t r_beg = 0;
            while (r_beg < n_r_eff) {
                size_t r_end = r_beg, U_chunk = 0, max_u_r = 0;
                while (r_end < n_r_eff && (U_chunk == 0 || U_chunk + sc.row_atom_aux[r_end] <= max_u_chunk)) {
                    U_chunk += sc.row_atom_aux[r_end];
                    max_u_r = std::max(max_u_r, static_cast<size_t>(sc.row_atom_aux[r_end]));
                    ++r_end;
                }
                const size_t u_off = sc.row_atom_aux_off[r_beg];
                const size_t n_r_chunk = r_end - r_beg;
                const size_t max_u_blocks = (max_u_r + 15) / 16;
                ws.scratch1.reserve(U_chunk * K_batch);

                dim3 blocks(static_cast<unsigned int>(n_q_tiles),
                            static_cast<unsigned int>(std::min<size_t>(n_r_chunk * max_u_blocks, 65535u)));
                dim3 threads(64, 4);

                for (int gi = 0; gi < n_g; ++gi) {
                    auto ta0 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
                    // The union map is sorted and unique. With 88 of 88
                    // entries it is the identity, even after screening.
                    if (rows22 && A_k == 88 && A_act_u == 88 && S_batch == 88) {
                        ++full_panels;
                        const size_t per_row = (max_u_r + 7) / 8;
                        const auto count = static_cast<unsigned int>(
                            std::min<size_t>(n_r_chunk * per_row, 65535));
                        GPU_LAUNCH(sa_chi0_full_panel, count, 176, 0, 0,
                                   x_base + size_t(gi) * x_stride, G_arr[gi]->ptr(), ws.scratch1.ptr(),
                                   sc.d_row_fused_off.ptr() + r_beg, sc.d_row_ao_off.ptr() + r_beg,
                                   sc.d_row_aux_off.ptr() + r_beg, sc.d_row_aux.ptr() + r_beg,
                                   n_r_chunk, per_row, sc.A_C, ws.u1.ptr());
                    } else {
                        GPU_LAUNCH(sa_chi0_direct_step_a_batched, blocks, threads, 0, 0,
                                   x_base + size_t(gi) * x_stride, G_arr[gi]->ptr(), ws.scratch1.ptr(),
                                   sc.d_row_fused_off.ptr(), sc.d_row_ao_off.ptr(), sc.d_row_aux_off.ptr(),
                                   sc.d_row_aux.ptr(), sc.d_row_ao.ptr(),
                                   r_beg, n_r_chunk, u_off, max_u_blocks,
                                   A_k, sc.A_C, ws.u1.ptr(), S_batch,
                                   ws.i1.ptr(), A_act_u);
                    }
                    auto ta1 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};

                    if (b_end - b_beg == 1) {
                        const auto &at = act_atoms[b_beg];
                        double *Ch = chi0_arr[gi]->ptr() + u_off * sc.U_C + at.c_aux_off;
                        rm_gemm(sc.blas_ctx.handle(), false, false, U_chunk, at.v_c, at.s_c * A_act_u,
                                1.0, ws.scratch1.ptr(), K_batch, ws.scratch2.ptr(), at.v_c,
                                1.0, Ch, sc.U_C);
                    } else {
                        for (size_t j = b_beg; j < b_end; ++j) {
                            const auto &at = act_atoms[j];
                            const size_t K_j = at.s_c * A_act_u;
                            const double *A_j = ws.scratch1.ptr() + batch_s_off[j - b_beg] * A_act_u;
                            const double *B_j = ws.scratch2.ptr() + batch_c_off[j - b_beg];
                            double *Ch = chi0_arr[gi]->ptr() + u_off * sc.U_C + at.c_aux_off;
                            const size_t k_slab = (K_j > 2048) ? 1536 : K_j;
                            for (size_t k0 = 0; k0 < K_j; k0 += k_slab) {
                                const size_t kc = std::min(k_slab, K_j - k0);
                                ws.bg.push(false, false, U_chunk, at.v_c, kc,
                                           A_j + k0, K_batch, B_j + k0 * at.v_c, at.v_c,
                                           Ch, sc.U_C, true);
                            }
                        }
                        ws.bg.flush(sc.blas_ctx.handle());
                    }
                    if (ws.sub_audit) {
                        check(GPU_RUNTIME(DeviceSynchronize)());
                        auto ta2 = std::chrono::steady_clock::now();
                        ws.ms_da += std::chrono::duration<double, std::milli>(ta1 - ta0).count();
                        ws.ms_db += std::chrono::duration<double, std::milli>(ta2 - ta1).count();
                    }
                }
                r_beg = r_end;
            }
        }
    });
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_FULL_PANEL chi0=%zu\n", full_panels);
}

// Split a window, the same on all ranks, so that one Y takes at most about 768 MiB.
inline std::vector<ColWindow> y_windows(const SuperAtomCoefficients &sc, const ColWindow &win) {
    std::vector<size_t> row_ao(sc.nr, 0);
    for (int k = 0; k < sc.num_clusters(); ++k) row_ao[k % sc.nr] += sc.part.clusters[k].ao_total;
    const size_t max_a_r = std::max<size_t>(1, *std::max_element(row_ao.begin(), row_ao.end()));
    const size_t max_fused = (size_t(768) << 20) / (max_a_r * sizeof(double));
    std::vector<ColWindow> windows;
    for (int begin = win.begin, end; begin < win.end; begin = end) {
        std::vector<size_t> col_fused(sc.nc, 0);
        for (end = begin; end < win.end; ++end) {
            size_t &fused = col_fused[end % sc.nc];
            fused += sc.part.clusters[end].fused_total;
            if (end > begin && fused > max_fused) break;
        }
        windows.emplace_back(sc, begin, end);
    }
    return windows;
}

// Functions per atom for the far blocks of W, 0 to contract W as it is.
inline int far_w_rank(const Grid &grid) {
    int rank = 0;
    if (const char *value = std::getenv("GDLA_SIGMA_FAR_RANK")) rank = std::max(0, std::atoi(value));
    MPI_Bcast(&rank, 1, MPI_INT, 0, grid.comm());
    return rank;
}

// P and Q (n x k, row major) of one atom from the Gram matrix S of its coefficients and
// M = sum_J W_IJ S_J W_IJ^T over the far atoms J. With S = L L^T they are L^-T V and L V, where V
// holds the k dominant eigenvectors of L^T M L. This is the best choice for C^T W C, not for W.
inline void far_w_basis(int n, int k, std::vector<double> S, const double *M, double *P, double *Q) {
    const auto eigen = [n](std::vector<double> &a) { // eigenvectors in the rows, ascending
        std::vector<double> w(n);
        if (RI::Lapack_Interface::heev('V', 'U', n, a.data(), w.data()))
            throw std::runtime_error("Eigenvalues of the far W basis did not converge");
        return w;
    };
    std::vector<double> w = eigen(S), T(size_t(n) * n, 0.0), K(size_t(n) * n, 0.0);
    for (double &x : w) x = std::sqrt(std::max(x, 1e-12 * std::max(w.back(), 1e-300)));
    for (int i = 0; i < n; ++i)
        for (int l = 0; l < n; ++l)
            for (int j = 0; j < n; ++j) T[size_t(i) * n + j] += S[size_t(i) * n + l] * M[size_t(l) * n + j];
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) {
            double sum = 0;
            for (int l = 0; l < n; ++l) sum += T[size_t(i) * n + l] * S[size_t(j) * n + l];
            K[size_t(i) * n + j] = K[size_t(j) * n + i] = sum * w[i] * w[j];
        }
    eigen(K);
    std::fill_n(P, size_t(n) * k, 0.0);
    std::fill_n(Q, size_t(n) * k, 0.0);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            for (int t = 0; t < k; ++t) {
                const double x = S[size_t(j) * n + i] * K[size_t(n - 1 - t) * n + j];
                P[size_t(i) * k + t] += x / w[j];
                Q[size_t(i) * k + t] += x * w[j];
            }
}

inline bool has_any_far_pair(const Grid &grid, const SuperAtomCoefficients &sc) {
    const size_t n_r = sc.local_row_atoms.size(), n_c = sc.local_col_atoms.size();
    int any = 0;
    for (size_t r = 0; r < n_r && !any; ++r)
        for (size_t c = 0; c < n_c && !any; ++c) {
            const int a = sc.local_row_atoms[r], b = sc.local_col_atoms[c];
            if (!sc.part.atom_c_has(a, b) && !sc.part.atom_c_has(b, a)) any = 1;
        }
    MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, grid.comm());
    return any != 0;
}

inline std::shared_ptr<FarW> make_far_w(const Grid &grid, const SuperAtomCoefficients &sc, const Sizes &ao,
                                        const Sizes &aux, const std::map<int, std::array<double, 3>> &positions,
                                        const std::vector<std::vector<const Map::value_type *>> &by_row, int rank,
                                        const double *w_dev = nullptr) {
    auto far = std::make_shared<FarW>();
    far->rank = rank;
    const size_t n_r = sc.local_row_atoms.size(), n_c = sc.local_col_atoms.size();
    const auto handle = sc.blas_ctx.handle();
    far->near.resize(n_r * n_c);
    int any = 0;
    for (size_t r = 0; r < n_r; ++r)
        for (size_t c = 0; c < n_c; ++c) {
            const int a = sc.local_row_atoms[r], b = sc.local_col_atoms[c];
            const bool near = sc.part.atom_c_has(a, b) || sc.part.atom_c_has(b, a);
            far->near[r * n_c + c] = near;
            any |= !near;
        }
    MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, grid.comm());
    far->any = any != 0;
    if (!far->any) return far;

    // Near rows of every atom
    std::vector<int> sizes;
    std::map<int, std::array<size_t, 6>> at;
    for (const auto &entry : ao) {
        const int b = entry.first;
        RowList &list = far->near_rows[b];
        std::vector<size_t> fused, aux_rows, ao_rows;
        for (size_t r = 0; r < n_r; ++r) {
            const int a = sc.local_row_atoms[r];
            if (!sc.part.atom_c_has(a, b) && !sc.part.atom_c_has(b, a)) continue;
            list.aux.push_back(sc.row_atom_aux[r]);
            list.ao.push_back(sc.row_atom_ao[r]);
            list.aux_off.push_back(aux_rows.size());
            list.ao_off.push_back(ao_rows.size());
            fused.push_back(sc.row_atom_fused_off[r]);
            for (int k = 0; k < sc.row_atom_aux[r]; ++k) aux_rows.push_back(sc.row_atom_aux_off[r] + k);
            for (int k = 0; k < sc.row_atom_ao[r]; ++k) ao_rows.push_back(sc.row_atom_ao_off[r] + k);
        }
        list.aux_total = aux_rows.size();
        list.ao_total = ao_rows.size();
        at[b] = {sizes.size(), far->row_index.add(list.aux_off), far->row_index.add(list.ao_off),
                 far->row_index.add(fused), far->row_index.add(aux_rows), far->row_index.add(ao_rows)};
        sizes.insert(sizes.end(), list.aux.begin(), list.aux.end());
        sizes.insert(sizes.end(), list.ao.begin(), list.ao.end());
    }
    far->row_sizes.upload(sizes);
    far->row_index.upload();
    for (auto &[b, list] : far->near_rows) {
        const auto &offset = at.at(b);
        list.d_aux = far->row_sizes.ptr() + offset[0];
        list.d_ao = list.d_aux + list.aux.size();
        list.d_aux_off = far->row_index.at(offset[1]);
        list.d_ao_off = far->row_index.at(offset[2]);
        list.d_fused_off = far->row_index.at(offset[3]);
        list.aux_rows = far->row_index.at(offset[4]);
        list.ao_rows = far->row_index.at(offset[5]);
    }

    // S = sum C C^T for the atoms on one axis. Their coefficients are spread over the other axis.
    const auto sum_over = [&](bool row, std::vector<double> &x) {
        MPI_Allreduce(MPI_IN_PLACE, x.data(), safe_int(x.size(), "far W Gram matrices"), MPI_DOUBLE, MPI_SUM,
                      grid.panel_group(row));
    };
    const auto squares = [](const std::vector<int> &n) {
        std::vector<size_t> off(1, 0);
        for (int k : n) off.push_back(off.back() + size_t(k) * k);
        return off;
    };
    const auto zeros = [](Buffer<double> &b, size_t words) {
        b.reserve(words);
        if (words) check(GPU_RUNTIME(Memset)(b.ptr(), 0, words * sizeof(double)));
    };
    const auto download = [](const Buffer<double> &b, size_t words) {
        std::vector<double> host(words);
        if (words) check(GPU_RUNTIME(Memcpy)(host.data(), b.ptr(), words * sizeof(double), gpu::device_to_host));
        return host;
    };
    // visit(f, a, block) for the local blocks C[f; a] with f on the rows (fwd) or on the columns
    Buffer<double> staged;
    const auto each_c = [&](bool fwd, const auto &visit) {
        for (size_t r = 0; r < n_r; ++r)
            for (size_t c = 0; c < n_c; ++c) {
                const auto &store = fwd ? sc.c_fwd : sc.c_rev;
                const size_t off = store.off[r * n_c + c];
                if (off == SIZE_MAX) continue;
                const double *block = sc.c_on_device ? store.device.ptr() + off : nullptr;
                const size_t f = fwd ? r : c, a = fwd ? c : r;
                if (!block) {
                    const size_t words = sc.fused_size(fwd ? sc.local_row_atoms[f] : sc.local_col_atoms[f]) *
                                         size_t(fwd ? sc.col_atom_ao[a] : sc.row_atom_ao[a]);
                    staged.upload(store.host.data() + off, words);
                    block = staged.ptr();
                }
                visit(f, a, block);
            }
    };
    const auto row_sq = squares(sc.row_atom_aux), col_sq = squares(sc.col_atom_aux);
    const auto gram = [&](bool fwd) {
        const auto &off = fwd ? row_sq : col_sq;
        const auto &nu = fwd ? sc.row_atom_aux : sc.col_atom_aux;
        const auto &p = fwd ? sc.row_atom_ao : sc.col_atom_ao, &q = fwd ? sc.col_atom_ao : sc.row_atom_ao;
        Buffer<double> s;
        zeros(s, off.back());
        each_c(fwd, [&](size_t f, size_t a, const double *block) {
            const size_t n = nu[f], pq = size_t(p[f]) * q[a];
            rm_gemm(handle, false, true, n, n, pq, 1.0, block, pq, block, pq, 1.0, s.ptr() + off[f], n);
        });
        auto host = download(s, off.back());
        sum_over(fwd, host);
        return host;
    };
    const std::vector<double> s_row = gram(true), s_col = gram(false);
    Buffer<double> d_s, d_m, ws_t;
    d_s.upload(s_col);
    zeros(d_m, row_sq.back());
    BatchedGemmQueue bg;
    if (n_r && n_c) {
        if (w_dev != nullptr) {
            for (size_t r = 0; r < n_r; ++r) {
                const size_t u = sc.row_atom_aux[r];
                const double *w = w_dev + sc.row_atom_aux_off[r] * sc.U_C;
                zeros(ws_t, u * sc.U_C);
                for (size_t c = 0; c < n_c; ++c) {
                    const size_t v = sc.col_atom_aux[c], c0 = sc.col_atom_aux_off[c];
                    if (!far->near[r * n_c + c])
                        bg.push(false, false, u, v, v, w + c0, sc.U_C, d_s.ptr() + col_sq[c], v,
                                ws_t.ptr() + c0, sc.U_C, false);
                }
                bg.flush(handle);
                rm_gemm(handle, false, true, u, u, sc.U_C, 1.0, ws_t.ptr(), sc.U_C,
                        w, sc.U_C, 0.0, d_m.ptr() + row_sq[r], u);
            }
        } else {
        Buffer<double> d_strip;
        for_each_w_row_strip(sc, by_row, w_upload_strip_bytes(), d_strip,
                             [&](size_t r_beg, size_t r_end, size_t row_start, size_t, bool any_tile) {
                                 if (!any_tile) return;
                                 for (size_t r = r_beg; r < r_end; ++r) {
                                     const size_t u = sc.row_atom_aux[r];
                                     const double *w = d_strip.ptr() + (sc.row_atom_aux_off[r] - row_start) * sc.U_C;
                                     zeros(ws_t, u * sc.U_C);
                                     for (size_t c = 0; c < n_c; ++c) {
                                         const size_t v = sc.col_atom_aux[c], c0 = sc.col_atom_aux_off[c];
                                         if (!far->near[r * n_c + c])
                                             bg.push(false, false, u, v, v, w + c0, sc.U_C, d_s.ptr() + col_sq[c], v,
                                                     ws_t.ptr() + c0, sc.U_C, false);
                                     }
                                     bg.flush(handle);
                                     rm_gemm(handle, false, true, u, u, sc.U_C, 1.0, ws_t.ptr(), sc.U_C,
                                             w, sc.U_C, 0.0, d_m.ptr() + row_sq[r], u);
                                 }
                             });
        }
    }
    std::vector<double> m = n_c ? download(d_m, row_sq.back()) : std::vector<double>(row_sq.back(), 0.0);
    sum_over(true, m);

    // One rank makes the basis of an atom, because eigenvectors depend on the last bits of M.
    std::vector<double> basis[2]; // row and column atoms, for each atom P and then Q
    for (const bool row : {true, false}) {
        auto &off = (row ? far->row : far->col).off;
        size_t words = 0;
        for (int n : row ? sc.row_atom_aux : sc.col_atom_aux) {
            off.push_back(words);
            words += size_t(n) * std::min(n, rank);
        }
        off.push_back(words);
        basis[row ? 0 : 1].assign(2 * words, 0.0);
    }
    for (int k : sc.row_clusters) {
        if (k % sc.nc != sc.mycol) continue;
        for (int atom : sc.part.clusters[k].members) {
            const size_t r = sc.row_atom_pos.at(atom), c = sc.col_atom_pos.at(atom);
            const int n = sc.row_atom_aux[r], f = std::min(n, rank);
            double *p = basis[0].data() + 2 * far->row.off[r], *q = p + size_t(n) * f;
            far_w_basis(n, f, std::vector<double>(s_row.begin() + row_sq[r], s_row.begin() + row_sq[r + 1]),
                        m.data() + row_sq[r], p, q);
            std::copy_n(p, 2 * size_t(n) * f, basis[1].data() + 2 * far->col.off[c]);
        }
    }
    for (const bool row : {true, false}) {
        auto &b = row ? far->row : far->col;
        auto &host = basis[row ? 0 : 1];
        const auto &pos = row ? sc.row_atom_pos : sc.col_atom_pos;
        for (int k : row ? sc.row_clusters : sc.col_clusters)
            for (int atom : sc.part.clusters[k].members) {
                const size_t i = pos.at(atom);
                MPI_Bcast(host.data() + 2 * b.off[i], safe_int(2 * (b.off[i + 1] - b.off[i]), "far W basis"),
                          MPI_DOUBLE, row ? k % sc.nc : k % sc.nr, grid.panel_group(row));
            }
        std::vector<double> p(b.off.back()), q(b.off.back());
        for (size_t i = 0; i + 1 < b.off.size(); ++i) {
            const size_t n = b.off[i + 1] - b.off[i];
            std::copy_n(host.data() + 2 * b.off[i], n, p.data() + b.off[i]);
            std::copy_n(host.data() + 2 * b.off[i] + n, n, q.data() + b.off[i]);
        }
        b.p.upload(p);
        b.q.upload(q);
    }

    // P^T C on the owners of the forward blocks
    Sizes small;
    for (const auto &entry : aux) small.emplace(entry.first, std::min<size_t>(entry.second, rank));
    Map c_small;
    Buffer<double> d_c;
    each_c(true, [&](size_t r, size_t c, const double *block) {
        const int a = sc.local_row_atoms[r], b = sc.local_col_atoms[c];
        const size_t n = sc.row_atom_aux[r], f = small.at(a), p = sc.row_atom_ao[r], q = sc.col_atom_ao[c];
        d_c.reserve(f * p * q);
        rm_gemm(handle, true, false, f, p * q, n, 1.0, far->row.p.ptr() + far->row.off[r], f, block, p * q,
                0.0, d_c.ptr(), p * q);
        Tile t({f, p, q});
        check(GPU_RUNTIME(Memcpy)(t.ptr(), d_c.ptr(), f * p * q * sizeof(double), gpu::device_to_host));
        c_small.emplace(std::make_pair(a, b), std::move(t));
    });
    far->coefficients = std::make_shared<SuperAtomCoefficients>(grid, ao, small, positions, c_small,
                                                                sc.target_cluster_size);
    int same = far->coefficients->local_row_atoms == sc.local_row_atoms &&
               far->coefficients->local_col_atoms == sc.local_col_atoms;
    MPI_Allreduce(MPI_IN_PLACE, &same, 1, MPI_INT, MPI_MIN, grid.comm());
    if (!same) throw std::logic_error("Super-atom clusters of the compressed coefficients differ");
    return far;
}

// Subtract P_r * w_far(r, c) * P_c^T from near blocks only (<= 32 MiB temporary buffer).
inline void subtract_far_from_near_w(const SuperAtomCoefficients &sc, const FarW &far,
                                     const Buffer<double> &w_far, NearWStore &near_w,
                                     bool upper_cluster_only = false) {
    const auto &small = *far.coefficients;
    const size_t n_r = sc.local_row_atoms.size(), n_c = sc.local_col_atoms.size();
    if (!sc.U_R || !sc.U_C || !near_w.total_words) return;
    const auto include_pair = [&](size_t r, size_t c) {
        if (!far.near[r * n_c + c]) return false;
        if (!upper_cluster_only) return true;
        return sc.part.atom_to_cluster.at(sc.local_row_atoms[r]) <=
               sc.part.atom_to_cluster.at(sc.local_col_atoms[c]);
    };
    const auto handle = sc.blas_ctx.handle();
    BatchedGemmQueue bg;
    const size_t max_tmp_words = 4ULL * 1024ULL * 1024ULL;
    Buffer<double> d_tmp;
    for (size_t r_beg = 0; r_beg < n_r;) {
        size_t r_end = r_beg, tmp_words = 0;
        while (r_end < n_r) {
            size_t add = 0;
            const size_t k_r = small.row_atom_aux[r_end];
            for (size_t c = 0; c < n_c; ++c)
                if (include_pair(r_end, c)) add += k_r * sc.col_atom_aux[c];
            if (r_end > r_beg && tmp_words + add > max_tmp_words) break;
            tmp_words += add;
            ++r_end;
        }
        if (tmp_words > 0) {
            d_tmp.reserve(tmp_words);
            size_t off = 0;
            for (size_t r = r_beg; r < r_end; ++r) {
                const size_t k_r = small.row_atom_aux[r];
                const size_t w_r0 = small.row_atom_aux_off[r] * small.U_C;
                for (size_t c = 0; c < n_c; ++c) {
                    if (!include_pair(r, c)) continue;
                    const size_t v_c = sc.col_atom_aux[c], k_c = small.col_atom_aux[c];
                    bg.push(false, true, k_r, v_c, k_c,
                            w_far.ptr() + w_r0 + small.col_atom_aux_off[c], small.U_C,
                            far.col.p.ptr() + far.col.off[c], k_c,
                            d_tmp.ptr() + off, v_c, false);
                    off += k_r * v_c;
                }
            }
            bg.flush(handle);
            off = 0;
            for (size_t r = r_beg; r < r_end; ++r) {
                const size_t u_r = sc.row_atom_aux[r], k_r = small.row_atom_aux[r];
                const double *p_r = far.row.p.ptr() + far.row.off[r];
                for (size_t c = 0; c < n_c; ++c) {
                    if (!include_pair(r, c)) continue;
                    const size_t v_c = sc.col_atom_aux[c];
                    bg.push(false, false, u_r, v_c, k_r,
                            p_r, k_r, d_tmp.ptr() + off, v_c,
                            near_w.block_mut(r, c), v_c, true, true);
                    off += k_r * v_c;
                }
            }
            bg.flush(handle);
        }
        r_beg = r_end;
    }
}

// Stream W row strips directly into compact O(N/P) NearWStore + low-rank w_far = Q^T W Q,
// then subtract P_r w_far(r, c) P_c^T in-place on near blocks only. Never allocates dense W_dev or half.
inline void upload_and_split_far_w(const SuperAtomCoefficients &sc, const FarW &far,
                                   const std::vector<std::vector<const Map::value_type *>> &by_row,
                                   NearWStore &near_w, Buffer<double> &w_far) {
    const auto &small = *far.coefficients;
    const size_t n_r = sc.local_row_atoms.size(), n_c = sc.local_col_atoms.size();
    near_w.init(sc, far);
    const size_t w_far_words = small.U_R * small.U_C;
    w_far.reserve(w_far_words);
    if (w_far_words) check(GPU_RUNTIME(Memset)(w_far.ptr(), 0, w_far_words * sizeof(double)));
    if (!sc.U_R || !sc.U_C) return;

    const auto handle = sc.blas_ctx.handle();
    Buffer<double> d_strip, d_half;
    Buffer<NearWBlockDesc> d_descs;
    BatchedGemmQueue bg;
    for_each_w_row_strip(sc, by_row, w_upload_strip_bytes(), d_strip,
                         [&](size_t r_beg, size_t r_end, size_t row_start, size_t, bool any_tile) {
                             if (!any_tile) return;
                             const size_t small_row_start = small.row_atom_aux_off[r_beg];
                             size_t small_strip_rows = 0;
                             for (size_t r = r_beg; r < r_end; ++r) small_strip_rows += small.row_atom_aux[r];
                             d_half.reserve(small_strip_rows * sc.U_C);
                             for (size_t r = r_beg; r < r_end; ++r) {
                                 const size_t u = sc.row_atom_aux[r], k = small.row_atom_aux[r];
                                 const double *w_r = d_strip.ptr() + (sc.row_atom_aux_off[r] - row_start) * sc.U_C;
                                 double *h_r = d_half.ptr() + (small.row_atom_aux_off[r] - small_row_start) * sc.U_C;
                                 bg.push(true, false, k, sc.U_C, u, far.row.q.ptr() + far.row.off[r], k,
                                         w_r, sc.U_C, h_r, sc.U_C, false);
                             }
                             bg.flush(handle);
                             for (size_t c = 0; c < n_c; ++c) {
                                 const size_t v = sc.col_atom_aux[c], k = small.col_atom_aux[c];
                                 bg.push(false, false, small_strip_rows, k, v,
                                         d_half.ptr() + sc.col_atom_aux_off[c], sc.U_C,
                                         far.col.q.ptr() + far.col.off[c], k,
                                         w_far.ptr() + small_row_start * small.U_C + small.col_atom_aux_off[c],
                                         small.U_C, false);
                             }
                             bg.flush(handle);
                             std::vector<NearWBlockDesc> descs;
                             size_t max_words = 0;
                             for (size_t r = r_beg; r < r_end; ++r) {
                                 const size_t local_r0 = sc.row_atom_aux_off[r] - row_start;
                                 const int u = sc.row_atom_aux[r];
                                 for (size_t c = 0; c < n_c; ++c) {
                                     if (!far.near[r * n_c + c]) continue;
                                     const int v = sc.col_atom_aux[c];
                                     descs.push_back({near_w.block_off[r * n_c + c], local_r0,
                                                      sc.col_atom_aux_off[c], u, v});
                                     max_words = std::max(max_words, size_t(u) * v);
                                 }
                             }
                             if (!descs.empty()) {
                                 d_descs.upload(descs);
                                 dim3 grid_e(grid1d(max_words),
                                             static_cast<unsigned int>(std::min<size_t>(descs.size(), 65535u)));
                                 GPU_LAUNCH(sa_extract_near_w_strip, grid_e, 256, 0, 0,
                                            d_strip.ptr(), sc.U_C, near_w.data.ptr(),
                                            d_descs.ptr(), descs.size());
                             }
                         });
    d_strip.release();
    d_half.release();
    d_descs.release();

    subtract_far_from_near_w(sc, far, w_far, near_w);
}

// Split an already GPU-resident dense W_dev (sc.U_R x sc.U_C, row-major) into compact
// NearWStore + low-rank w_far = Q^T W Q in bounded strips without touching host memory.
inline void split_far_w_from_device(const SuperAtomCoefficients &sc, const FarW &far,
                                    const double *w_dev,
                                    NearWStore &near_w, Buffer<double> &w_far) {
    const auto &small = *far.coefficients;
    const size_t n_r = sc.local_row_atoms.size(), n_c = sc.local_col_atoms.size();
    near_w.init(sc, far);
    const size_t w_far_words = small.U_R * small.U_C;
    w_far.reserve(w_far_words);
    if (w_far_words) check(GPU_RUNTIME(Memset)(w_far.ptr(), 0, w_far_words * sizeof(double)));
    if (!sc.U_R || !sc.U_C) return;

    const auto handle = sc.blas_ctx.handle();
    const size_t max_strip_rows = std::max<size_t>(1, w_upload_strip_bytes() / (sc.U_C * sizeof(double)));
    Buffer<double> d_half;
    Buffer<NearWBlockDesc> d_descs;
    BatchedGemmQueue bg;
    for (size_t r_beg = 0; r_beg < n_r;) {
        size_t r_end = r_beg + 1;
        size_t strip_rows = static_cast<size_t>(sc.row_atom_aux[r_beg]);
        size_t small_strip_rows = static_cast<size_t>(small.row_atom_aux[r_beg]);
        while (r_end < n_r && strip_rows + static_cast<size_t>(sc.row_atom_aux[r_end]) <= max_strip_rows) {
            strip_rows += static_cast<size_t>(sc.row_atom_aux[r_end]);
            small_strip_rows += static_cast<size_t>(small.row_atom_aux[r_end]);
            ++r_end;
        }
        const size_t small_row_start = small.row_atom_aux_off[r_beg];
        d_half.reserve(small_strip_rows * sc.U_C);
        for (size_t r = r_beg; r < r_end; ++r) {
            const size_t u = sc.row_atom_aux[r], k = small.row_atom_aux[r];
            const double *w_r = w_dev + sc.row_atom_aux_off[r] * sc.U_C;
            double *h_r = d_half.ptr() + (small.row_atom_aux_off[r] - small_row_start) * sc.U_C;
            bg.push(true, false, k, sc.U_C, u, far.row.q.ptr() + far.row.off[r], k,
                    w_r, sc.U_C, h_r, sc.U_C, false);
        }
        bg.flush(handle);
        for (size_t c = 0; c < n_c; ++c) {
            const size_t v = sc.col_atom_aux[c], k = small.col_atom_aux[c];
            bg.push(false, false, small_strip_rows, k, v,
                    d_half.ptr() + sc.col_atom_aux_off[c], sc.U_C,
                    far.col.q.ptr() + far.col.off[c], k,
                    w_far.ptr() + small_row_start * small.U_C + small.col_atom_aux_off[c],
                    small.U_C, false);
        }
        bg.flush(handle);
        std::vector<NearWBlockDesc> descs;
        size_t max_words = 0;
        for (size_t r = r_beg; r < r_end; ++r) {
            const size_t r0 = sc.row_atom_aux_off[r];
            const int u = sc.row_atom_aux[r];
            for (size_t c = 0; c < n_c; ++c) {
                if (!far.near[r * n_c + c]) continue;
                const int v = sc.col_atom_aux[c];
                descs.push_back({near_w.block_off[r * n_c + c], r0, sc.col_atom_aux_off[c], u, v});
                max_words = std::max(max_words, size_t(u) * v);
            }
        }
        if (!descs.empty()) {
            d_descs.upload(descs);
            dim3 grid_e(grid1d(max_words),
                        static_cast<unsigned int>(std::min<size_t>(descs.size(), 65535u)));
            GPU_LAUNCH(sa_extract_near_w_strip, grid_e, 256, 0, 0,
                       w_dev, sc.U_C, near_w.data.ptr(),
                       d_descs.ptr(), descs.size());
        }
        r_beg = r_end;
    }
    d_half.release();
    d_descs.release();

    subtract_far_from_near_w(sc, far, w_far, near_w);
}

inline void upload_near_and_far_w(const Grid &grid, const SuperAtomCoefficients &sc, const FarW &far,
                                  const Map &near_map, const Map &w_far_map,
                                  NearWStore &near_w, Buffer<double> &w_far) {
    const auto &small = *far.coefficients;
    const size_t n_r = sc.local_row_atoms.size(), n_c = sc.local_col_atoms.size();
    near_w.init(sc, far);
    upload_matrix_2d(grid, small, w_far_map, true, w_far, true);
    if (!sc.U_R || !sc.U_C || near_w.total_words == 0) return;

    std::vector<std::vector<const Map::value_type *>> by_col(n_c);
    for (const auto &kv : near_map) {
        if (kv.second.empty()) continue;
        const size_t r = sc.row_atom_pos.at(kv.first.first);
        const size_t c = sc.col_atom_pos.at(kv.first.second);
        if (far.near[r * n_c + c]) by_col[c].push_back(&kv);
    }
    const size_t max_chunk_words = std::max<size_t>(1, w_upload_strip_bytes() / sizeof(double));
    std::vector<double> buf;
    for (size_t c_beg = 0; c_beg < n_c;) {
        const size_t base_off = near_w.col_off[c_beg];
        size_t c_end = c_beg + 1;
        while (c_end < n_c && (near_w.col_off[c_end + 1] - base_off) <= max_chunk_words) ++c_end;
        const size_t chunk_words = near_w.col_off[c_end] - base_off;
        bool any_tile = false;
        for (size_t c = c_beg; c < c_end; ++c)
            if (!by_col[c].empty()) { any_tile = true; break; }
        if (any_tile && chunk_words > 0) {
            buf.assign(chunk_words, 0.0);
            for (size_t c = c_beg; c < c_end; ++c) {
                for (const auto *kv : by_col[c]) {
                    const size_t r = sc.row_atom_pos.at(kv->first.first);
                    const size_t dst_off = near_w.block_off[r * n_c + c] - base_off;
                    const auto &t = kv->second;
                    std::copy_n(t.ptr(), t.shape[0] * t.shape[1], buf.data() + dst_off);
                }
            }
            check(GPU_RUNTIME(Memcpy)(near_w.data.ptr() + base_off, buf.data(),
                                      chunk_words * sizeof(double), gpu::host_to_device));
        }
        c_beg = c_end;
    }
    subtract_far_from_near_w(sc, far, w_far, near_w);
}

inline void contract_cwcg_prepared_impl(const Grid &grid, const SuperAtomCoefficients &sc,
                                        int target_cluster_size, const FarW *far,
                                        Buffer<double> &W_dev, NearWStore &near_w, Buffer<double> &w_far,
                                        int n_g, Buffer<double> G_dev[2], Buffer<double> Sigma_dev[2],
                                        Map *const sigma_maps[2],
                                        std::chrono::steady_clock::time_point t0,
                                        std::chrono::steady_clock::time_point t_cache,
                                        std::chrono::steady_clock::time_point t_upload,
                                        std::chrono::steady_clock::time_point t_far);

inline void contract_cwcg_impl(const Grid &grid, const Sizes &ao, const Sizes &aux,
                               const std::map<int, std::array<double, 3>> &positions,
                               const Map &c, const Map &w,
                               int n_g, const Map *const g_maps[2], Map *const sigma_maps[2],
                               int target_cluster_size, SuperAtomCache &cache,
                               const Map *w_far_map = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    SuperAtomCoefficients &sc = ensure_cache(grid, ao, aux, positions, c, target_cluster_size, cache);
    const auto t_cache = std::chrono::steady_clock::now();

    Buffer<double> W_dev;
    NearWStore near_w;
    Buffer<double> w_far;
    Buffer<double> G_dev[2], Sigma_dev[2], work_dev[2];
    // All ranks must take the same route, including ranks without W tiles.
    // A mixture of the two owner conventions can duplicate or lose a tile.
    int local_w = 1;
    for (const auto &entry : w) {
        const int a = entry.first.first, b = entry.first.second;
        if (!ao.count(a) || !ao.count(b) || sc.atom_owner(a, b) != grid.rank()) {
            local_w = 0;
            break;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &local_w, 1, MPI_INT, MPI_MIN, grid.comm());
    if (local_w) {
        detail::check_field_owner(grid, w, ao, aux, 'W', [&](int a, int b) { return sc.atom_owner(a, b); });
    } else {
        detail::check_field(grid, w, ao, aux, 'W');
    }
    Map exchanged_w;
    const Map *local_w_ptr = &w;
    if (grid.size() > 1 && !local_w) {
        exchanged_w = exchange_map_by_owner(grid, w, [&](int a, int b) { return sc.atom_owner(a, b); });
        local_w_ptr = &exchanged_w;
    }

    const int far_rank = w_far_map && sc.far_w ? sc.far_w->rank : far_w_rank(grid);
    const bool use_far = far_rank > 0 && has_any_far_pair(grid, sc);
    if (w_far_map && (!use_far || !sc.far_w || !sc.far_w->any || !local_w))
        throw std::logic_error("Split W contraction requires cached active FarW and local W tiles");
    if (!use_far) {
        if (!far_rank) {
            sc.far_w.reset();
        } else if (!sc.far_w || sc.far_w->rank != far_rank) {
            auto empty_far = std::make_shared<FarW>();
            empty_far->rank = far_rank;
            empty_far->any = false;
            sc.far_w = std::move(empty_far);
        }
        upload_matrix_2d(grid, sc, *local_w_ptr, true, W_dev, true);
        exchanged_w.clear();
    }
    for (int gi = 0; gi < n_g; ++gi) {
        upload_matrix_2d(grid, sc, *g_maps[gi], false, G_dev[gi]);
        Sigma_dev[gi].reserve(sc.A_R * sc.A_C);
        if (sc.A_R * sc.A_C > 0)
            check(GPU_RUNTIME(Memset)(Sigma_dev[gi].ptr(), 0, sc.A_R * sc.A_C * sizeof(double)));
    }

    const auto t_upload = std::chrono::steady_clock::now();
    const FarW *far = nullptr;
    if (use_far) {
        if (w_far_map) {
            far = sc.far_w.get();
            upload_near_and_far_w(grid, sc, *far, *local_w_ptr, *w_far_map, near_w, w_far);
        } else {
            const size_t n_r = sc.local_row_atoms.size();
            std::vector<std::vector<const Map::value_type *>> by_row(n_r);
            for (const auto &kv : *local_w_ptr) {
                if (kv.second.empty()) continue;
                by_row[sc.row_atom_pos.at(kv.first.first)].push_back(&kv);
            }
            if (!sc.far_w || sc.far_w->rank != far_rank)
                sc.far_w = make_far_w(grid, sc, ao, aux, positions, by_row, far_rank);
            far = sc.far_w && sc.far_w->any ? sc.far_w.get() : nullptr;
            if (far) upload_and_split_far_w(sc, *far, by_row, near_w, w_far);
        }
        exchanged_w.clear();
        if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT") && far) {
            const size_t dense_bytes = sc.U_R * sc.U_C * sizeof(double);
            const size_t near_bytes = near_w.total_words * sizeof(double);
            const size_t far_bytes = far->coefficients->U_R * far->coefficients->U_C * sizeof(double);
            std::fprintf(stderr, "GDLA_SPARSE_W rank=0 dense_MB=%.1f near_MB=%.1f far_MB=%.1f ratio=%.3f\n",
                         dense_bytes / 1048576.0, near_bytes / 1048576.0, far_bytes / 1048576.0,
                         dense_bytes ? double(near_bytes + far_bytes) / double(dense_bytes) : 0.0);
        }
    }
    check(GPU_RUNTIME(DeviceSynchronize)());
    const auto t_far = std::chrono::steady_clock::now();
    contract_cwcg_prepared_impl(grid, sc, target_cluster_size, far, W_dev, near_w, w_far,
                                n_g, G_dev, Sigma_dev, sigma_maps, t0, t_cache, t_upload, t_far);
}

inline void contract_cwcg_prepared_impl(const Grid &grid, const SuperAtomCoefficients &sc,
                                        int target_cluster_size, const FarW *far,
                                        Buffer<double> &W_dev, NearWStore &near_w, Buffer<double> &w_far,
                                        int n_g, Buffer<double> G_dev[2], Buffer<double> Sigma_dev[2],
                                        Map *const sigma_maps[2],
                                        std::chrono::steady_clock::time_point t0,
                                        std::chrono::steady_clock::time_point t_cache,
                                        std::chrono::steady_clock::time_point t_upload,
                                        std::chrono::steady_clock::time_point t_far) {
    Buffer<double> work_dev[2];
    const auto contract = [&](const SuperAtomCoefficients &sc, const WMatrix &W, const char *part) {
        const auto t_part = std::chrono::steady_clock::now();
        Workspace ws;
        ws.sub_audit = experiment_flag("GDLA_SUPERATOM_SUBTIMING");
        int local_k = can_keep_local_k(sc, n_g);
        MPI_Allreduce(MPI_IN_PLACE, &local_k, 1, MPI_INT, MPI_MIN, grid.comm());
        ws.local_k = local_k != 0;
        const auto windows = column_windows(grid, sc, n_g, size_t(3) << 29);
        if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
            std::fprintf(stderr, "GDLA_COMPACT_GW rank=%d signs=%d X=%zu H=%zu windows=%zu\n", grid.rank(), n_g,
                         sc.F_R * sc.A_C * sizeof(double), sc.A_R * sc.F_C * sizeof(double), windows.size());

        const Buffer<double> *G_ptrs[2] = {&G_dev[0], &G_dev[1]};
        Buffer<double> *S_ptrs[2] = {&Sigma_dev[0], &Sigma_dev[1]};
        // X, H and Y of a window take turns in the same buffers.
        Buffer<double> *work[2] = {&work_dev[0], &work_dev[1]};
        const Buffer<double> *work_const[2] = {&work_dev[0], &work_dev[1]};
        const auto release_scratch = [&] {
            for (auto *b : {&ws.scratch1, &ws.scratch2, &ws.scratch3, &ws.scratch4, &ws.panel_c, &ws.gemm_out})
                b->release();
            for (auto &panel : ws.async.db_c) panel.release();
        };
        double ms_x = 0.0, ms_t22 = 0.0, ms_h = 0.0, ms_y = 0.0;
        auto last = std::chrono::steady_clock::now();
        const auto lap = [&](double &sum) {
            const auto now = std::chrono::steady_clock::now();
            sum += std::chrono::duration<double, std::milli>(now - last).count();
            last = now;
        };
        const auto timed = [&](double &sum, const auto &stage) {
            if (!ws.sub_audit) return stage();
            check(GPU_RUNTIME(DeviceSynchronize)());
            const auto start = std::chrono::steady_clock::now();
            stage();
            check(GPU_RUNTIME(DeviceSynchronize)());
            sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };
        for (const auto &win : windows) {
            for (int gi = 0; gi < n_g; ++gi)
                work[gi]->reserve(std::max(sc.F_R * win.ao, sc.A_R * win.fused));
            compute_x(sc, win, n_g, G_ptrs, work, ws);
            // The large accumulation buffer is dead before term 22.
            ws.gemm_out.release();
            lap(ms_x);

            run_cwcg_term22(sc, win, W, n_g, work_const, S_ptrs, ws);
            lap(ms_t22);

            timed(ws.ms_rp, [&] {
                for (int gi = 0; gi < n_g; ++gi) run_cwcg_right_partner(sc, win, W, *work[gi], ws);
            });
            run_cwcg_left_partner(sc, win, W, n_g, G_ptrs, work, ws);
            timed(ws.ms_hc, [&] { run_cwcg_hc(sc, win, n_g, work_const, S_ptrs, ws); });
            // Do not carry the left-partner workspaces into the Y build.
            release_scratch();
            lap(ms_h);

            compute_y(sc, win, n_g, G_ptrs, work, ws, &W);
            ws.gemm_out.release();
            run_cwcg_weight_y_ct(sc, win, W, n_g, work_const, S_ptrs, ws);
            release_scratch();
            lap(ms_y);
        }
        for (auto *b : work) b->release();
        check(GPU_RUNTIME(DeviceSynchronize)());
        lap(ms_y);
        if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT")) {
            std::fprintf(stderr,
                         "GDLA_SUPERATOM_CWCG%s ng=%d N=%zu M=%d g_req=%d g_eff=%d strat=%s "
                         "atom_dens=%.3f cl_dens=%.3f windows=%zu "
                         "X=%.1fms T22=%.1fms H+HC=%.1fms Y+CT=%.1fms total=%.1fms\n",
                         part, n_g, sc.n_atoms, sc.num_clusters(), target_cluster_size, sc.part.effective_size,
                         sc.part.strategy.c_str(), sc.part.atom_c_density, sc.part.cluster_c_density, windows.size(),
                         ms_x, ms_t22, ms_h, ms_y,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_part).count());
            if (ws.sub_audit) {
                std::fprintf(stderr, "  SUB_CWCG%s 22a=%.1fms 22b=%.1fms rp=%.1fms lp11a=%.1fms lp11b=%.1fms hc=%.1fms\n",
                             part, ws.ms_22a, ws.ms_22b, ws.ms_rp, ws.ms_lp_11a, ws.ms_lp_11b, ws.ms_hc);
            }
        }
    };
    contract(sc, WMatrix{W_dev, far, far ? &near_w : nullptr}, far ? "_NEAR" : "");
    if (far) {
        near_w.release();
        W_dev.release();
        contract(*far->coefficients, WMatrix{w_far}, "_FAR");
    }

    for (int gi = 0; gi < n_g; ++gi) {
        *sigma_maps[gi] = download_matrix_2d(grid, sc, Sigma_dev[gi], false);
    }
    if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT")) {
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::fprintf(stderr, "GDLA_SUPERATOM_CWCG_ALL cache=%.1fms upload=%.1fms far_split=%.1fms total=%.1fms\n",
                     ms(t0, t_cache), ms(t_cache, t_upload), ms(t_upload, t_far),
                     ms(t0, std::chrono::steady_clock::now()));
    }
}

} // namespace superatom_gpu

static Map chi0_superatom_impl(const Grid &grid, const Sizes &ao, const Sizes &aux,
                          const std::map<int, std::array<double, 3>> &positions,
                          const Map &c, const Map &positive, const Map &negative,
                          int target_cluster_size, SuperAtomCache &cache, bool local_upper) {
    detail::check_basis(grid, ao, aux);
    if (!cache || !c.empty()) detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, positive, ao, aux, 'G');
    detail::check_field(grid, negative, ao, aux, 'G');
    DevicePanelScope collectives(grid);
    return run_sweep(grid, "super-atom chi0", [&] {
        const auto t0 = std::chrono::steady_clock::now();
        SuperAtomCoefficients &sc = superatom_gpu::ensure_cache(grid, ao, aux, positions, c, target_cluster_size, cache);
        const auto t_cache = std::chrono::steady_clock::now();

        Buffer<double> Gp_dev, Gn_dev, chi0_dev;
        superatom_gpu::upload_matrix_2d(grid, sc, positive, false, Gp_dev);
        superatom_gpu::upload_matrix_2d(grid, sc, negative, false, Gn_dev);
        chi0_dev.reserve(sc.U_R * sc.U_C);
        if (sc.U_R * sc.U_C > 0)
            check(GPU_RUNTIME(Memset)(chi0_dev.ptr(), 0, sc.U_R * sc.U_C * sizeof(double)));

        const bool upper_only = !experiment_flag("GDLA_SUPERATOM_NO_UPPER") &&
            chi0_symmetric_g(grid, ao, positive, negative, sc.c_norm);

        superatom_gpu::Workspace ws;
        ws.sub_audit = experiment_flag("GDLA_SUPERATOM_SUBTIMING");
        // Two Y, the product added to them and two sets of tiles, see y_windows and run_chi0_cross.
        const auto windows = superatom_gpu::column_windows(grid, sc, 2, size_t(5) << 29);

        // Both products of G at once halve all C broadcasts and C_comp_T.
        Buffer<double> X_dev[2], Y_dev[2];
        const Buffer<double> *G_x[2] = {&Gn_dev, &Gp_dev}, *G_y[2] = {&Gp_dev, &Gn_dev};
        const Buffer<double> *X_const[2] = {&X_dev[0], &X_dev[1]};
        Buffer<double> *X_mut[2] = {&X_dev[0], &X_dev[1]}, *Y_mut[2] = {&Y_dev[0], &Y_dev[1]};
        Buffer<double> *Chi_arr[2] = {&chi0_dev, &chi0_dev};
        double ms_x = 0.0, ms_cross = 0.0, ms_direct = 0.0;
        size_t y_chunks = 0;
        for (const auto &win : windows) {
            const auto p0 = std::chrono::steady_clock::now();
            superatom_gpu::compute_x(sc, win, 2, G_x, X_mut, ws);
            ws.gemm_out.release();
            const auto p1 = std::chrono::steady_clock::now();
            for (const auto &ywin : superatom_gpu::y_windows(sc, win)) {
                superatom_gpu::compute_y(sc, ywin, 2, G_y, Y_mut, ws);
                for (int gi = 0; gi < 2; ++gi)
                    superatom_gpu::run_chi0_cross(sc, win, X_dev[gi], ywin, Y_dev[gi], chi0_dev, ws, upper_only);
                ++y_chunks;
            }
            for (auto &y : Y_dev) y.release();
            const auto p2 = std::chrono::steady_clock::now();
            superatom_gpu::run_chi0_direct(sc, win, 2, X_const, G_y, Chi_arr, ws, upper_only);
            for (auto *b : {&ws.scratch1, &ws.scratch2, &ws.gemm_out}) b->release();
            const auto p3 = std::chrono::steady_clock::now();
            ms_x += std::chrono::duration<double, std::milli>(p1 - p0).count();
            ms_cross += std::chrono::duration<double, std::milli>(p2 - p1).count();
            ms_direct += std::chrono::duration<double, std::milli>(p3 - p2).count();
        }
        check(GPU_RUNTIME(DeviceSynchronize)());
        const auto t_comp = std::chrono::steady_clock::now();
        Map out = superatom_gpu::download_matrix_2d(grid, sc, chi0_dev, true, upper_only, local_upper);
        const auto t_end = std::chrono::steady_clock::now();

        if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT")) {
            auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "GDLA_SUPERATOM_CHI0 N=%zu M=%d g_req=%d g_eff=%d strat=%s "
                         "atom_dens=%.3f cl_dens=%.3f windows=%zu y_chunks=%zu upper=%d "
                         "cache=%.1fms X=%.1fms Y+cross=%.1fms direct=%.1fms d2h=%.1fms total=%.1fms\n",
                         sc.n_atoms, sc.num_clusters(), target_cluster_size, sc.part.effective_size,
                         sc.part.strategy.c_str(), sc.part.atom_c_density, sc.part.cluster_c_density,
                         windows.size(), y_chunks, int(upper_only), ms(t0, t_cache), ms_x, ms_cross, ms_direct, ms(t_comp, t_end), ms(t0, t_end));
            if (ws.sub_audit) {
                std::fprintf(stderr, "  SUB_CHI0 d_prep=%.1fms Da=%.1fms Db=%.1fms\n",
                             ws.ms_d_prep, ws.ms_da, ws.ms_db);
            }
        }
        return out;
    });
}

Map chi0_superatom_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                          const std::map<int, std::array<double, 3>> &positions,
                          const Map &c, const Map &positive, const Map &negative,
                          int target_cluster_size, SuperAtomCache &cache) {
    return chi0_superatom_impl(grid, ao, aux, positions, c, positive, negative, target_cluster_size, cache, false);
}

Map chi0_superatom_upper_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                          const std::map<int, std::array<double, 3>> &positions,
                          const Map &c, const Map &positive, const Map &negative,
                          int target_cluster_size, SuperAtomCache &cache) {
    return chi0_superatom_impl(grid, ao, aux, positions, c, positive, negative, target_cluster_size, cache, true);
}

std::vector<Map> chi0_superatom_batch_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                             const std::map<int, std::array<double, 3>> &positions,
                                             const Map &c,
                                             const std::vector<const Map *> &positives,
                                             const std::vector<const Map *> &negatives,
                                             int target_cluster_size, SuperAtomCache &cache) {
    if (positives.size() != negatives.size())
        throw std::invalid_argument("chi0_superatom_batch_device: positives/negatives size mismatch");
    const size_t B = positives.size();
    if (B == 0) return {};
    if (B == 1) {
        return {chi0_superatom_device(grid, ao, aux, positions, c, *positives[0], *negatives[0],
                                      target_cluster_size, cache)};
    }
    detail::check_basis(grid, ao, aux);
    if (!cache || !c.empty()) detail::check_field(grid, c, ao, aux, 'C');
    for (size_t b = 0; b < B; ++b) {
        detail::check_field(grid, *positives[b], ao, aux, 'G');
        detail::check_field(grid, *negatives[b], ao, aux, 'G');
    }
    DevicePanelScope collectives(grid);
    return run_sweep(grid, "super-atom chi0 batch", [&] {
        const auto t0 = std::chrono::steady_clock::now();
        SuperAtomCoefficients &sc = superatom_gpu::ensure_cache(grid, ao, aux, positions, c, target_cluster_size, cache);
        const auto t_cache = std::chrono::steady_clock::now();

        superatom_gpu::Workspace ws;
        ws.sub_audit = experiment_flag("GDLA_SUPERATOM_SUBTIMING");
        const superatom_gpu::ColWindow all(sc, 0, sc.num_clusters());
        const auto y_ranges = superatom_gpu::y_windows(sc, all);

        size_t max_f_chunk = 0;
        for (const auto &ywin : y_ranges) max_f_chunk = std::max(max_f_chunk, ywin.fused);

        const size_t budget_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL;
        const size_t per_tau_x = 2ULL * sc.F_R * sc.A_C * sizeof(double);
        const size_t per_tau_y = 2ULL * max_f_chunk * sc.A_R * sizeof(double);
        const size_t per_tau_xy = std::max<size_t>(1, per_tau_x + per_tau_y);
        int local_bsub = static_cast<int>(std::min<size_t>(B, budget_bytes / per_tau_xy));
        int b_sub = 0;
        MPI_Allreduce(&local_bsub, &b_sub, 1, MPI_INT, MPI_MIN, grid.comm());

        if (b_sub <= 0) {
            std::vector<Map> outs;
            outs.reserve(B);
            for (size_t b = 0; b < B; ++b) {
                outs.push_back(chi0_superatom_device(grid, ao, aux, positions, c, *positives[b], *negatives[b],
                                                     target_cluster_size, cache));
            }
            return outs;
        }

        bool upper_only = !experiment_flag("GDLA_SUPERATOM_NO_UPPER");
        if (upper_only) {
            const double c_norm = sc.c_norm;
            for (size_t b = 0; b < B; ++b) {
                if (!chi0_symmetric_g(grid, ao, *positives[b], *negatives[b], c_norm)) {
                    upper_only = false;
                    break;
                }
            }
        }

        std::vector<Map> outs;
        outs.reserve(B);
        double ms_x = 0.0, ms_cross = 0.0, ms_direct = 0.0, ms_d2h = 0.0;

        for (size_t b0 = 0; b0 < B; b0 += static_cast<size_t>(b_sub)) {
            const size_t bs = std::min<size_t>(static_cast<size_t>(b_sub), B - b0);
            const int n_g = static_cast<int>(2 * bs);

            std::vector<Buffer<double>> Gp_dev(bs), Gn_dev(bs), chi0_dev(bs);
            std::vector<Buffer<double>> X_dev(n_g), Y_chunk(n_g);
            for (size_t k = 0; k < bs; ++k) {
                superatom_gpu::upload_matrix_2d(grid, sc, *positives[b0 + k], false, Gp_dev[k]);
                superatom_gpu::upload_matrix_2d(grid, sc, *negatives[b0 + k], false, Gn_dev[k]);
                chi0_dev[k].reserve(sc.U_R * sc.U_C);
                if (sc.U_R * sc.U_C > 0)
                    check(GPU_RUNTIME(Memset)(chi0_dev[k].ptr(), 0, sc.U_R * sc.U_C * sizeof(double)));
            }

            std::vector<const Buffer<double> *> G_x(n_g), G_y(n_g), X_const(n_g);
            std::vector<Buffer<double> *> X_mut(n_g), Y_mut(n_g), Chi_arr(n_g);
            for (size_t k = 0; k < bs; ++k) {
                G_x[2 * k] = &Gn_dev[k];
                G_x[2 * k + 1] = &Gp_dev[k];
                G_y[2 * k] = &Gp_dev[k];
                G_y[2 * k + 1] = &Gn_dev[k];
                X_mut[2 * k] = &X_dev[2 * k];
                X_mut[2 * k + 1] = &X_dev[2 * k + 1];
                X_const[2 * k] = &X_dev[2 * k];
                X_const[2 * k + 1] = &X_dev[2 * k + 1];
                Y_mut[2 * k] = &Y_chunk[2 * k];
                Y_mut[2 * k + 1] = &Y_chunk[2 * k + 1];
                Chi_arr[2 * k] = &chi0_dev[k];
                Chi_arr[2 * k + 1] = &chi0_dev[k];
            }

            const auto p0 = std::chrono::steady_clock::now();
            superatom_gpu::compute_x(sc, all, n_g, G_x.data(), X_mut.data(), ws);
            const auto p1 = std::chrono::steady_clock::now();
            for (const auto &ywin : y_ranges) {
                superatom_gpu::compute_y(sc, ywin, n_g, G_y.data(), Y_mut.data(), ws);
                for (int gi = 0; gi < n_g; ++gi)
                    superatom_gpu::run_chi0_cross(sc, all, X_dev[gi], ywin, Y_chunk[gi], *Chi_arr[gi], ws, upper_only);
            }
            for (int gi = 0; gi < n_g; ++gi) Y_chunk[gi].release();
            const auto p2 = std::chrono::steady_clock::now();
            superatom_gpu::run_chi0_direct(sc, all, n_g, X_const.data(), G_y.data(), Chi_arr.data(), ws, upper_only);
            check(GPU_RUNTIME(DeviceSynchronize)());
            const auto p3 = std::chrono::steady_clock::now();
            for (int gi = 0; gi < n_g; ++gi) X_dev[gi].release();
            for (size_t k = 0; k < bs; ++k) {
                outs.push_back(superatom_gpu::download_matrix_2d(grid, sc, chi0_dev[k], true, upper_only));
            }
            const auto p4 = std::chrono::steady_clock::now();

            ms_x += std::chrono::duration<double, std::milli>(p1 - p0).count();
            ms_cross += std::chrono::duration<double, std::milli>(p2 - p1).count();
            ms_direct += std::chrono::duration<double, std::milli>(p3 - p2).count();
            ms_d2h += std::chrono::duration<double, std::milli>(p4 - p3).count();
        }
        const auto t_end = std::chrono::steady_clock::now();

        if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT")) {
            auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "GDLA_SUPERATOM_CHI0_BATCH B=%zu B_sub=%d N=%zu M=%d g_req=%d g_eff=%d strat=%s "
                         "atom_dens=%.3f cl_dens=%.3f y_chunks=%zu "
                         "cache=%.1fms X=%.1fms Y+cross=%.1fms direct=%.1fms d2h=%.1fms total=%.1fms per_tau=%.1fms\n",
                         B, b_sub, sc.n_atoms, sc.num_clusters(), target_cluster_size, sc.part.effective_size,
                         sc.part.strategy.c_str(), sc.part.atom_c_density, sc.part.cluster_c_density,
                         y_ranges.size(), ms(t0, t_cache), ms_x, ms_cross, ms_direct, ms_d2h,
                         ms(t0, t_end), ms(t0, t_end) / static_cast<double>(B));
        }
        return outs;
    });
}

SuperAtomCache build_superatom_cache(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                     const std::map<int, std::array<double, 3>> &positions,
                                     const Map &c, int target_cluster_size) {
    detail::check_basis(grid, ao, aux);
    detail::check_field(grid, c, ao, aux, 'C');
    SuperAtomCache cache;
    run_sweep(grid, "super-atom build cache", [&] {
        superatom_gpu::ensure_cache(grid, ao, aux, positions, c, target_cluster_size, cache);
    });
    return cache;
}

bool superatom_cache_matches(const Grid &grid, const Sizes &ao, const Sizes &aux,
                             int target_cluster_size, const SuperAtomCache &cache) {
    int ok = (cache &&
              cache->target_cluster_size == target_cluster_size &&
              cache->n_atoms == grid.atoms().size() &&
              cache->nr == grid.nrows() &&
              cache->nc == grid.ncols() &&
              cache->myrow == grid.myrow() &&
              cache->mycol == grid.mycol() &&
              cache->ao_sizes == ao &&
              cache->aux_sizes == aux)
                 ? 1
                 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, grid.comm());
    return ok != 0;
}

void release_superatom_d2h_scratch(SuperAtomCache &cache) {
    if (cache) cache->release_d2h_scratch();
}

std::map<int, std::array<int, 2>> superatom_cache_w_axes(const Grid &grid,
                                                         const SuperAtomCache &cache) {
    std::map<int, std::array<int, 2>> axes;
    if (!cache) return axes;
    for (const auto &[atom, cid] : cache->part.atom_to_cluster)
        axes.emplace(atom, std::array<int, 2>{(cid % grid.nrows()) * grid.ncols(), cid % grid.ncols()});
    return axes;
}

bool superatom_cache_c_adjacency(const SuperAtomCache &cache, int natom,
                                 std::vector<std::uint8_t> &adj) {
    if (!cache || natom <= 0) return false;
    adj.assign(static_cast<size_t>(natom) * static_cast<size_t>(natom), 0);
    for (int i = 0; i < natom; ++i) {
        adj[static_cast<size_t>(i) * natom + i] = 1;
        for (int j = 0; j < natom; ++j) {
            if (cache->part.atom_c_has(i, j)) {
                adj[static_cast<size_t>(i) * natom + j] = 1;
                adj[static_cast<size_t>(j) * natom + i] = 1;
            }
        }
    }
    return true;
}

void contract_superatom_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                               const std::map<int, std::array<double, 3>> &positions,
                               const Map &c, const Map &w, const Map &g, Map &sigma,
                               int target_cluster_size, SuperAtomCache &cache) {
    detail::check_basis(grid, ao, aux);
    if (!cache || !c.empty()) detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, g, ao, aux, 'G');
    DevicePanelScope collectives(grid);
    run_sweep(grid, "super-atom CWCG", [&] {
        const Map *g_maps[2] = {&g, nullptr};
        Map *s_maps[2] = {&sigma, nullptr};
        superatom_gpu::contract_cwcg_impl(grid, ao, aux, positions, c, w, 1, g_maps, s_maps, target_cluster_size, cache);
    });
}

void contract_superatom_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                    const std::map<int, std::array<double, 3>> &positions,
                                    const Map &c, const Map &w, const Map &g0, const Map &g1,
                                    std::array<Map, 2> &sigma, int target_cluster_size,
                                    SuperAtomCache &cache) {
    detail::check_basis(grid, ao, aux);
    if (!cache || !c.empty()) detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, g0, ao, aux, 'G');
    detail::check_field(grid, g1, ao, aux, 'G');
    DevicePanelScope collectives(grid);
    run_sweep(grid, "super-atom paired CWCG", [&] {
        const Map *g_maps[2] = {&g0, &g1};
        Map *s_maps[2] = {&sigma[0], &sigma[1]};
        superatom_gpu::contract_cwcg_impl(grid, ao, aux, positions, c, w, 2, g_maps, s_maps, target_cluster_size, cache);
    });
}

bool superatom_far_w_query(const Grid &grid, const SuperAtomCache &cache,
                           int &far_rank,
                           std::vector<std::pair<int, int>> &near_pairs,
                           std::map<int, std::vector<double>> &atom_Q) {
    int ok = (cache && cache->far_w && cache->far_w->any) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, grid.comm());
    if (!ok) return false;
    const auto &sc = *cache;
    const auto &far = *sc.far_w;
    far_rank = far.rank;
    near_pairs.clear();
    atom_Q.clear();
    std::vector<int> atoms;
    atoms.reserve(sc.part.atom_to_cluster.size());
    for (const auto &kv : sc.part.atom_to_cluster) atoms.push_back(kv.first);
    for (int a : atoms)
        for (int b : atoms)
            if (sc.part.atom_c_has(a, b) || sc.part.atom_c_has(b, a))
                near_pairs.emplace_back(a, b);
    for (int k = 0; k < sc.num_clusters(); ++k) {
        const int root = (k % sc.nr) * sc.nc + (k % sc.nc);
        for (int atom : sc.part.clusters[k].members) {
            const size_t u = sc.aux_sizes.at(atom);
            const size_t f = std::min<size_t>(u, static_cast<size_t>(far.rank));
            std::vector<double> q(u * f, 0.0);
            if (grid.rank() == root) {
                const size_t r = sc.row_atom_pos.at(atom);
                check(GPU_RUNTIME(Memcpy)(q.data(), far.row.q.ptr() + far.row.off[r],
                                          u * f * sizeof(double), gpu::device_to_host));
            }
            MPI_Bcast(q.data(), superatom_gpu::safe_int(u * f, "far W query Q"), MPI_DOUBLE, root, grid.comm());
            atom_Q.emplace(atom, std::move(q));
        }
    }
    return true;
}

void contract_superatom_pair_split_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                          const std::map<int, std::array<double, 3>> &positions,
                                          const Map &c, const Map &w_near, const Map &w_far_map,
                                          const Map &g0, const Map &g1,
                                          std::array<Map, 2> &sigma, int target_cluster_size,
                                          SuperAtomCache &cache) {
    detail::check_basis(grid, ao, aux);
    if (!cache || !c.empty()) detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, g0, ao, aux, 'G');
    detail::check_field(grid, g1, ao, aux, 'G');
    DevicePanelScope collectives(grid);
    run_sweep(grid, "super-atom paired split CWCG", [&] {
        const Map *g_maps[2] = {&g0, &g1};
        Map *s_maps[2] = {&sigma[0], &sigma[1]};
        superatom_gpu::contract_cwcg_impl(grid, ao, aux, positions, c, w_near, 2, g_maps, s_maps,
                                          target_cluster_size, cache, &w_far_map);
    });
}

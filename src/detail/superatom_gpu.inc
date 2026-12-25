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

__global__ void sa_pack_blocks_vert(const double *base, const size_t *src_offs,
                                    const size_t *dst_offs, const size_t *words,
                                    size_t nblocks, double *dst) {
    for (size_t b = blockIdx.y; b < nblocks; b += gridDim.y) {
        const size_t w = words[b];
        const double *s = base + src_offs[b];
        double *d = dst + dst_offs[b];
        for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < w;
             i += size_t(gridDim.x) * blockDim.x) {
            d[i] = s[i];
        }
    }
}

__global__ void sa_pack_blocks_horiz(const double *base, const size_t *src_offs,
                                     const size_t *dst_col_offs, const size_t *col_widths,
                                     size_t nblocks, size_t nrows, size_t total_cols, double *dst) {
    for (size_t b = blockIdx.y; b < nblocks; b += gridDim.y) {
        const size_t w = col_widths[b];
        const size_t total = nrows * w;
        const double *s = base + src_offs[b];
        const size_t col0 = dst_col_offs[b];
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
             idx += size_t(gridDim.x) * blockDim.x) {
            const size_t r = idx / w;
            const size_t c = idx % w;
            dst[r * total_cols + col0 + c] = s[idx];
        }
    }
}

__global__ void sa_scatter_add_row_blocks(const double *src, double *dst,
                                          const size_t *src_row_offs, const size_t *dst_row_offs,
                                          const size_t *row_counts, size_t nblocks, size_t ncols) {
    for (size_t b = blockIdx.y; b < nblocks; b += gridDim.y) {
        const size_t nr = row_counts[b];
        const size_t total = nr * ncols;
        const size_t s0 = src_row_offs[b] * ncols;
        const size_t d0 = dst_row_offs[b] * ncols;
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
             idx += size_t(gridDim.x) * blockDim.x) {
            dst[d0 + idx] += src[s0 + idx];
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
                                     const int *map = nullptr, int width = 88) {
    const int id = threadIdx.x, r = blockIdx.x / split, k = blockIdx.x % split;
    const int p = id < 121 ? id / 11 : 0, s = id % 11;
    // Host bounds the chunk (including all 22*88 strides) to INT_MAX.
    const int base = static_cast<int>(uoff[r] - uoff[0]);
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
                const int off = (m * 22 + i) * 88 + src;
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
                                      size_t A_k, size_t s_c, const int *q_map, size_t A_act,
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
                const size_t x_row = (r_fused + mu * p_r + p_base + ty) * A_k;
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
                                      size_t s_c, size_t A_C, size_t splitK) {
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
        const size_t dst_idx = (a_off + p_rel) * A_C + c_ao_off + s;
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
                                           size_t ntiles, double *H, size_t H_cols, int add_mode) {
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
            const double val = tmp[d.tile_off + idx];
            double &dst = H[(d.off0 + pi) * H_cols + d.off1 + nu * s + si];
            if (add_mode) dst += val;
            else dst = val;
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
    using Key = std::array<int, 9>; // ta, tb, m, n, k, lda, ldb, ldc, beta_one
    std::map<Key, std::vector<BatchedGemmOp>> groups_;
    Buffer<const double *> ptr_buf_;
    std::vector<const double *> host_ptrs_;

  public:
    void push(bool ta, bool tb, size_t m, size_t n, size_t k,
              const double *A, size_t lda, const double *B, size_t ldb,
              double *C, size_t ldc, bool beta_one) {
        if (m == 0 || n == 0 || k == 0) return;
        const Key key{int(ta), int(tb),
                      safe_int(m, "bg m"), safe_int(n, "bg n"), safe_int(k, "bg k"),
                      safe_int(lda, "bg lda"), safe_int(ldb, "bg ldb"), safe_int(ldc, "bg ldc"),
                      int(beta_one)};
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
            const double one = 1.0, beta = s[8] ? 1.0 : 0.0;
            if (ops.size() == 1) {
                rm_gemm(handle, ta, tb, m, n, k, one, ops[0].A, lda, ops[0].B, ldb, beta, ops[0].C, ldc);
            } else {
                const size_t cnt = ops.size();
                const double **ap = dev_base + wave_offsets[wi];
                const double **bp = ap + cnt;
                double **cp = const_cast<double **>(bp + cnt);
                blas(GPU_BLAS(DgemmBatched)(handle,
                                            tb ? gpu::transpose : gpu::no_transpose,
                                            ta ? gpu::transpose : gpu::no_transpose,
                                            n, m, k, &one, bp, ldb, ap, lda, &beta, cp, ldc,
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
                                    size_t ncols,
                                    Buffer<size_t> &d_src, Buffer<size_t> &d_dst, Buffer<size_t> &d_cnt) {
    if (counts.empty() || ncols == 0) return;
    d_src.upload(src_offs);
    d_dst.upload(dst_offs);
    d_cnt.upload(counts);
    size_t max_words = 0;
    for (size_t c : counts) max_words = std::max(max_words, c * ncols);
    dim3 blocks(grid1d(max_words), static_cast<unsigned int>(std::min<size_t>(counts.size(), 65535u)));
    GPU_LAUNCH(sa_scatter_add_row_blocks, blocks, 256, 0, 0,
               src, dst, d_src.ptr(), d_dst.ptr(), d_cnt.ptr(), counts.size(), ncols);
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

    // Sparse cluster-blocked C_fwd[ri, ci] (F_alpha x A_beta) and C_rev[ri, ci] (F_beta x A_alpha).
    // Kept resident in GPU VRAM when <= 6.0 GB; streamed from host RAM on large supercells (e.g. C512).
    bool c_on_device = true;
    Buffer<double> c_fwd_data, c_rev_data;
    std::vector<double> c_fwd_host, c_rev_host;
    std::vector<size_t> c_fwd_off, c_rev_off; // SIZE_MAX if absent

    // Global row/col cluster activity flags (identical on all ranks)
    std::vector<unsigned char> c_any_with_col; // any alpha with c_present[alpha, kappa]
    std::vector<unsigned char> c_any_with_row; // any beta with c_present[kappa, beta]

    BlasContext blas_ctx;

    // Reuse pinned staging and device buffers across D2H calls.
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

    SuperAtomCoefficients(const Grid &grid, const Sizes &ao, const Sizes &aux,
                          const std::map<int, std::array<double, 3>> &positions,
                          const Map &c, int target_size)
        : target_cluster_size(target_size),
          nr(grid.nrows()), nc(grid.ncols()), myrow(grid.myrow()), mycol(grid.mycol()),
          n_atoms(grid.atoms().size()),
          part(build_superatom_partition(grid, ao, aux, positions, c, target_size)),
          ao_sizes(ao), aux_sizes(aux) {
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

        // Allocate sparse cluster-blocked host buffers for C_fwd and C_rev
        const size_t nrc = row_clusters.size();
        const size_t ncc = col_clusters.size();
        c_fwd_off.assign(nrc * ncc, SIZE_MAX);
        c_rev_off.assign(nrc * ncc, SIZE_MAX);
        size_t fwd_words = 0, rev_words = 0;
        for (size_t ri = 0; ri < nrc; ++ri) {
            const int ca = row_clusters[ri];
            for (size_t ci = 0; ci < ncc; ++ci) {
                const int cb = col_clusters[ci];
                if (c_has(ca, cb)) {
                    c_fwd_off[ri * ncc + ci] = fwd_words;
                    fwd_words += part.clusters[ca].fused_total * part.clusters[cb].ao_total;
                }
                if (c_has(cb, ca)) {
                    c_rev_off[ri * ncc + ci] = rev_words;
                    rev_words += part.clusters[cb].fused_total * part.clusters[ca].ao_total;
                }
            }
        }

        // Redistribute C for C_fwd (owner = (cid[a], cid[b])) and C_rev (owner = (cid[b], cid[a]))
        {
            const Map c_fwd_map = superatom_gpu::exchange_map_by_owner(
                grid, c, [&](int a, int b) { return atom_owner(a, b); });
            std::vector<double> host_fwd(fwd_words, 0.0);
            for (const auto &kv : c_fwd_map) {
                const auto &t = kv.second;
                if (t.empty()) continue;
                const int a = kv.first.first, b = kv.first.second;
                const int ca = part.atom_to_cluster.at(a), cb = part.atom_to_cluster.at(b);
                const int ri = row_cluster_pos[ca], ci = col_cluster_pos[cb];
                const size_t blk_off = c_fwd_off[size_t(ri) * ncc + ci];
                const size_t A_cb = part.clusters[cb].ao_total;
                const size_t f_off = part.atom_fused_off.at(a);
                const size_t q_off = part.atom_ao_off.at(b);
                const size_t nf = t.shape[0] * t.shape[1];
                const size_t nq = t.shape[2];
                const double *src = t.ptr();
                for (size_t f = 0; f < nf; ++f) {
                    std::copy_n(src + f * nq, nq, host_fwd.data() + blk_off + (f_off + f) * A_cb + q_off);
                }
            }
            if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
                std::fprintf(stderr, "GDLA_COMPACT_C rank=%d fwd=%zu rev=%zu\n",
                             grid.rank(), fwd_words * sizeof(double), rev_words * sizeof(double));
            const size_t total_c_bytes = (fwd_words + rev_words) * sizeof(double);
            int local_stream = (total_c_bytes > 6000000000ULL) ? 1 : 0;
            int any_stream = 0;
            if (grid.size() > 1) MPI_Allreduce(&local_stream, &any_stream, 1, MPI_INT, MPI_MAX, grid.comm());
            else any_stream = local_stream;
            c_on_device = (any_stream == 0);
            if (fwd_words > 0) {
                if (c_on_device) c_fwd_data.upload(host_fwd);
                else c_fwd_host = std::move(host_fwd);
            }
        }

        const Map c_rev_map = superatom_gpu::exchange_map_by_owner(
            grid, c, [&](int a, int b) { return atom_owner(b, a); });
        {
            std::vector<double> host_rev(rev_words, 0.0);
            for (const auto &kv : c_rev_map) {
                const auto &t = kv.second;
                if (t.empty()) continue;
                // kv.first = (b, a), stored in C_rev[row=cid[a], col=cid[b]] of shape (F_{cid[b]}, A_{cid[a]})
                const int b = kv.first.first, a = kv.first.second;
                const int ca = part.atom_to_cluster.at(a), cb = part.atom_to_cluster.at(b);
                const int ri = row_cluster_pos[ca], ci = col_cluster_pos[cb];
                const size_t blk_off = c_rev_off[size_t(ri) * ncc + ci];
                const size_t A_ca = part.clusters[ca].ao_total;
                const size_t f_off = part.atom_fused_off.at(b);
                const size_t p_off = part.atom_ao_off.at(a);
                const size_t nf = t.shape[0] * t.shape[1];
                const size_t np = t.shape[2];
                const double *src = t.ptr();
                for (size_t f = 0; f < nf; ++f) {
                    std::copy_n(src + f * np, np, host_rev.data() + blk_off + (f_off + f) * A_ca + p_off);
                }
            }
            if (rev_words > 0) {
                if (c_on_device) c_rev_data.upload(host_rev);
                else c_rev_host = std::move(host_rev);
            }
        }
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
    std::vector<double> host(total, 0.0);
    const auto &r_offs = is_aux ? sc.row_atom_aux_off : sc.row_atom_ao_off;
    const auto &c_offs = is_aux ? sc.col_atom_aux_off : sc.col_atom_ao_off;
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
            std::vector<PackOutTileDesc> descs;
            descs.reserve(items.size());
            size_t total_words = 0;
            size_t max_tile_words = 0;
            for (const auto &it : items) {
                const size_t w = size_t(it.src_dr) * size_t(it.src_dc);
                descs.push_back({total_words, it.r0, it.c0, it.src_dr, it.src_dc, it.transpose});
                total_words += w;
                max_tile_words = std::max(max_tile_words, w);
            }

            // Pack all nonzero tiles contiguously on DCU (including upper->lower transposes)
            sc.d_pack_desc_d2h.upload(descs);
            sc.d_pack_d2h.reserve(total_words);
            dim3 pblocks(grid1d(max_tile_words),
                         static_cast<unsigned int>(std::min<size_t>(descs.size(), 65535u)));
            GPU_LAUNCH(sa_pack_output_tiles, pblocks, 256, 0, 0,
                       dev_buf.ptr(), cols, sc.d_pack_desc_d2h.ptr(), descs.size(), sc.d_pack_d2h.ptr());

            // Single contiguous DMA into cached pinned host buffer
            double *pinned = sc.reserve_pinned_d2h(total_words);
            check(GPU_RUNTIME(Memcpy)(pinned, sc.d_pack_d2h.ptr(), total_words * sizeof(double), gpu::device_to_host));

            // Sequential memcpy + O(1) sorted emplace_hint into std::map
            for (size_t t = 0; t < items.size(); ++t) {
                const auto &it = items[t];
                const size_t w = size_t(it.out_dr) * size_t(it.out_dc);
                Tile tile({static_cast<size_t>(it.out_dr), static_cast<size_t>(it.out_dc)});
                std::memcpy(tile.ptr(), pinned + descs[t].out_off, w * sizeof(double));
                cluster_out.emplace_hint(cluster_out.end(), std::make_pair(it.key_a, it.key_b), std::move(tile));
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
    Buffer<double> db_a[2], db_b[2], db_c[2];
    Buffer<size_t> pack_src_all, pack_dst_all, pack_words_all;
    bool initialized = false;

    void ensure_init() {
        if (initialized) return;
        for (int i = 0; i < 2; ++i) {
            check(GPU_RUNTIME(EventCreateWithFlags)(&bcast_done[i], kEventDisableTiming));
            check(GPU_RUNTIME(EventCreateWithFlags)(&slot_free[i], kEventDisableTiming));
        }
        initialized = true;
    }

    ~AsyncComm() {
        if (!initialized) return;
        for (int i = 0; i < 2; ++i) {
            if (bcast_done[i]) (void)GPU_RUNTIME(EventDestroy)(bcast_done[i]);
            if (slot_free[i]) (void)GPU_RUNTIME(EventDestroy)(slot_free[i]);
        }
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
    Buffer<double> panel_a, panel_b, panel_c, panel_d, gemm_out;
    Buffer<double> scratch1, scratch2, scratch3, scratch4;
    Buffer<size_t> u1, u2, u3, u4, u5;
    Buffer<int> i1, i2, i3;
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

inline void sa_bcast(const SuperAtomCoefficients &sc, double *data, size_t words, int root, bool row) {
    if (words == 0) return;
    if ((row ? sc.nc : sc.nr) <= 1) return;
    broadcast_panel(data, words, root, row);
}

inline void sa_bcast_stream(const SuperAtomCoefficients &sc, double *data, size_t words,
                            int root, bool row, GpuStream stream) {
    if (words == 0) return;
    if ((row ? sc.nc : sc.nr) <= 1) return;
    broadcast_panel_on_stream(data, words, root, row, static_cast<void *>(stream));
}

// Broadcast C_fwd[active_rows, kappa] (F_active x A_kappa) along process row (root = kappa % nc).
inline size_t bcast_c_fwd_col(const SuperAtomCoefficients &sc, int kappa, Workspace &ws,
                              std::vector<size_t> &src_row_offs,
                              std::vector<size_t> &dst_row_offs,
                              std::vector<size_t> &row_counts) {
    src_row_offs.clear();
    dst_row_offs.clear();
    row_counts.clear();
    const size_t A_k = sc.part.clusters[kappa].ao_total;
    const size_t ncc = sc.col_clusters.size();
    const int root_col = kappa % sc.nc;
    size_t F_act = 0;
    std::vector<size_t> pack_src, pack_dst, pack_words;
    const int ci_k = sc.col_cluster_pos[kappa];
    for (size_t ri = 0; ri < sc.row_clusters.size(); ++ri) {
        const int ca = sc.row_clusters[ri];
        if (!sc.c_has(ca, kappa)) continue;
        const size_t F_a = sc.part.clusters[ca].fused_total;
        src_row_offs.push_back(F_act);
        dst_row_offs.push_back(sc.row_cl_fused_off[ri]);
        row_counts.push_back(F_a);
        if (sc.mycol == root_col) {
            pack_src.push_back(sc.c_fwd_off[ri * ncc + ci_k]);
            pack_dst.push_back(F_act * A_k);
            pack_words.push_back(F_a * A_k);
        }
        F_act += F_a;
    }
    if (F_act == 0) return 0;
    ws.panel_a.reserve(F_act * A_k);
    if (sc.mycol == root_col) {
        if (sc.c_on_device) {
            ws.u1.upload(pack_src);
            ws.u2.upload(pack_dst);
            ws.u3.upload(pack_words);
            size_t max_w = 0;
            for (size_t w : pack_words) max_w = std::max(max_w, w);
            dim3 blocks(grid1d(max_w), static_cast<unsigned int>(std::min<size_t>(pack_words.size(), 65535u)));
            GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, 0,
                       sc.c_fwd_data.ptr(), ws.u1.ptr(), ws.u2.ptr(), ws.u3.ptr(), pack_words.size(), ws.panel_a.ptr());
        } else {
            std::vector<double> hbuf(F_act * A_k);
            for (size_t b = 0; b < pack_words.size(); ++b)
                std::copy_n(sc.c_fwd_host.data() + pack_src[b], pack_words[b], hbuf.data() + pack_dst[b]);
            ws.panel_a.upload(hbuf);
        }
    }
    sa_bcast(sc, ws.panel_a.ptr(), F_act * A_k, root_col, true);
    return F_act;
}

// Broadcast C_rev[kappa, active_cols_in_range] (F_active_C x A_kappa) along process col (root = kappa % nr).
// Returns F_active_C, and populates active_col_indices (indices into sc.col_clusters) + offsets.
inline size_t bcast_c_rev_row(const SuperAtomCoefficients &sc, int kappa,
                              int cl_begin, int cl_end, Workspace &ws,
                              std::vector<size_t> &active_ci,
                              std::vector<size_t> &src_row_offs,
                              std::vector<size_t> &dst_row_offs,
                              std::vector<size_t> &row_counts,
                              size_t dst_base_fused) {
    active_ci.clear();
    src_row_offs.clear();
    dst_row_offs.clear();
    row_counts.clear();
    const size_t A_k = sc.part.clusters[kappa].ao_total;
    const size_t ncc = sc.col_clusters.size();
    const int root_row = kappa % sc.nr;
    const int ri_k = sc.row_cluster_pos[kappa];
    size_t F_act = 0;
    std::vector<size_t> pack_src, pack_dst, pack_words;
    for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
        const int cb = sc.col_clusters[ci];
        if (cb < cl_begin || cb >= cl_end) continue;
        if (!sc.c_has(cb, kappa)) continue;
        const size_t F_b = sc.part.clusters[cb].fused_total;
        active_ci.push_back(ci);
        src_row_offs.push_back(F_act);
        dst_row_offs.push_back(sc.col_cl_fused_off[ci] - dst_base_fused);
        row_counts.push_back(F_b);
        if (sc.myrow == root_row) {
            pack_src.push_back(sc.c_rev_off[size_t(ri_k) * ncc + ci]);
            pack_dst.push_back(F_act * A_k);
            pack_words.push_back(F_b * A_k);
        }
        F_act += F_b;
    }
    if (F_act == 0) return 0;
    ws.panel_b.reserve(F_act * A_k);
    if (sc.myrow == root_row) {
        if (sc.c_on_device) {
            ws.u1.upload(pack_src);
            ws.u2.upload(pack_dst);
            ws.u3.upload(pack_words);
            size_t max_w = 0;
            for (size_t w : pack_words) max_w = std::max(max_w, w);
            dim3 blocks(grid1d(max_w), static_cast<unsigned int>(std::min<size_t>(pack_words.size(), 65535u)));
            GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, 0,
                       sc.c_rev_data.ptr(), ws.u1.ptr(), ws.u2.ptr(), ws.u3.ptr(), pack_words.size(), ws.panel_b.ptr());
        } else {
            std::vector<double> hbuf(F_act * A_k);
            for (size_t b = 0; b < pack_words.size(); ++b)
                std::copy_n(sc.c_rev_host.data() + pack_src[b], pack_words[b], hbuf.data() + pack_dst[b]);
            ws.panel_b.upload(hbuf);
        }
    }
    sa_bcast(sc, ws.panel_b.ptr(), F_act * A_k, root_row, false);
    return F_act;
}

// v4.1: Atom-row zero-skip broadcast of C_rev[kappa, active_col_atoms] along process col.
// Skips column atoms with zero active neighbors in kappa (cuts inter-node broadcast ~35-50% on sparse supercells).
// Populates atom_panel_off[cpos] (offset in doubles into ws.panel_b, or SIZE_MAX if skipped).
inline size_t bcast_c_rev_atoms(const SuperAtomCoefficients &sc, int kappa,
                                int cl_begin, int cl_end, Workspace &ws,
                                std::vector<size_t> &active_ci,
                                std::vector<size_t> &atom_panel_off) {
    active_ci.clear();
    atom_panel_off.assign(sc.local_col_atoms.size(), SIZE_MAX);
    const auto &cl_k = sc.part.clusters[kappa];
    const size_t A_k = cl_k.ao_total;
    const size_t ncc = sc.col_clusters.size();
    const int root_row = kappa % sc.nr;
    const int ri_k = sc.row_cluster_pos[kappa];
    size_t F_act = 0;
    std::vector<size_t> pack_src, pack_dst, pack_words;
    for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
        const int cb = sc.col_clusters[ci];
        if (cb < cl_begin || cb >= cl_end) continue;
        if (!sc.c_has(cb, kappa)) continue;
        const auto &cl_b = sc.part.clusters[cb];
        const size_t cl_src_base = (sc.myrow == root_row) ? sc.c_rev_off[size_t(ri_k) * ncc + ci] : 0;
        bool any_atom = false;
        for (int atom_c : cl_b.members) {
            bool has_b = false;
            for (int atom_b : cl_k.members) {
                if (sc.part.atom_c_has(atom_c, atom_b)) { has_b = true; break; }
            }
            if (!has_b) continue;
            any_atom = true;
            const size_t cpos = sc.col_atom_pos.at(atom_c);
            const size_t c_fused_in_cl = sc.part.atom_fused_off.at(atom_c);
            const size_t F_atom = static_cast<size_t>(sc.col_atom_aux[cpos]) * static_cast<size_t>(sc.col_atom_ao[cpos]);
            atom_panel_off[cpos] = F_act * A_k;
            if (sc.myrow == root_row) {
                pack_src.push_back(cl_src_base + c_fused_in_cl * A_k);
                pack_dst.push_back(F_act * A_k);
                pack_words.push_back(F_atom * A_k);
            }
            F_act += F_atom;
        }
        if (any_atom) active_ci.push_back(ci);
    }
    if (F_act == 0) return 0;
    ws.panel_b.reserve(F_act * A_k);
    if (sc.myrow == root_row) {
        if (sc.c_on_device) {
            ws.u1.upload(pack_src);
            ws.u2.upload(pack_dst);
            ws.u3.upload(pack_words);
            size_t max_w = 0;
            for (size_t w : pack_words) max_w = std::max(max_w, w);
            dim3 blocks(grid1d(max_w), static_cast<unsigned int>(std::min<size_t>(pack_words.size(), 65535u)));
            GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, 0,
                       sc.c_rev_data.ptr(), ws.u1.ptr(), ws.u2.ptr(), ws.u3.ptr(), pack_words.size(), ws.panel_b.ptr());
        } else {
            std::vector<double> hbuf(F_act * A_k);
            for (size_t b = 0; b < pack_words.size(); ++b)
                std::copy_n(sc.c_rev_host.data() + pack_src[b], pack_words[b], hbuf.data() + pack_dst[b]);
            ws.panel_b.upload(hbuf);
        }
    }
    sa_bcast(sc, ws.panel_b.ptr(), F_act * A_k, root_row, false);
    return F_act;
}

// Broadcast C_fwd[kappa, active_cols] packed horizontally as (F_kappa x A_active_C) along col (root = kappa % nr).
inline size_t bcast_c_fwd_horiz(const SuperAtomCoefficients &sc, int kappa, Workspace &ws,
                                std::vector<size_t> &src_col_offs,
                                std::vector<size_t> &dst_col_offs,
                                std::vector<size_t> &col_counts) {
    src_col_offs.clear();
    dst_col_offs.clear();
    col_counts.clear();
    const size_t F_k = sc.part.clusters[kappa].fused_total;
    const size_t ncc = sc.col_clusters.size();
    const int root_row = kappa % sc.nr;
    const int ri_k = sc.row_cluster_pos[kappa];
    size_t A_act = 0;
    std::vector<size_t> pack_src;
    for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
        const int cb = sc.col_clusters[ci];
        if (!sc.c_has(kappa, cb)) continue;
        const size_t A_b = sc.part.clusters[cb].ao_total;
        src_col_offs.push_back(A_act);
        dst_col_offs.push_back(sc.col_cl_ao_off[ci]);
        col_counts.push_back(A_b);
        if (sc.myrow == root_row) pack_src.push_back(sc.c_fwd_off[size_t(ri_k) * ncc + ci]);
        A_act += A_b;
    }
    if (A_act == 0) return 0;
    ws.panel_b.reserve(F_k * A_act);
    if (sc.myrow == root_row) {
        if (sc.c_on_device) {
            ws.u1.upload(pack_src);
            ws.u2.upload(src_col_offs);
            ws.u3.upload(col_counts);
            size_t max_w = 0;
            for (size_t w : col_counts) max_w = std::max(max_w, F_k * w);
            dim3 blocks(grid1d(max_w), static_cast<unsigned int>(std::min<size_t>(col_counts.size(), 65535u)));
            GPU_LAUNCH(sa_pack_blocks_horiz, blocks, 256, 0, 0,
                       sc.c_fwd_data.ptr(), ws.u1.ptr(), ws.u2.ptr(), ws.u3.ptr(),
                       col_counts.size(), F_k, A_act, ws.panel_b.ptr());
        } else {
            std::vector<double> hbuf(F_k * A_act);
            for (size_t b = 0; b < col_counts.size(); ++b) {
                const size_t w = col_counts[b], c0 = src_col_offs[b];
                const double *s = sc.c_fwd_host.data() + pack_src[b];
                for (size_t r = 0; r < F_k; ++r)
                    std::copy_n(s + r * w, w, hbuf.data() + r * A_act + c0);
            }
            ws.panel_b.upload(hbuf);
        }
    }
    sa_bcast(sc, ws.panel_b.ptr(), F_k * A_act, root_row, false);
    return A_act;
}

// Broadcast C_rev[active_rows, kappa] (= C[kappa, active_rows]) packed horizontally as (F_kappa x A_active_R) along row (root = kappa % nc).
inline size_t bcast_c_rev_horiz(const SuperAtomCoefficients &sc, int kappa, Workspace &ws,
                                Buffer<double> &panel,
                                std::vector<size_t> &src_row_offs,
                                std::vector<size_t> &dst_row_offs,
                                std::vector<size_t> &row_counts) {
    src_row_offs.clear();
    dst_row_offs.clear();
    row_counts.clear();
    const size_t F_k = sc.part.clusters[kappa].fused_total;
    const size_t ncc = sc.col_clusters.size();
    const int root_col = kappa % sc.nc;
    const int ci_k = sc.col_cluster_pos[kappa];
    size_t A_act = 0;
    std::vector<size_t> pack_src;
    for (size_t ri = 0; ri < sc.row_clusters.size(); ++ri) {
        const int ca = sc.row_clusters[ri];
        if (!sc.c_has(kappa, ca)) continue;
        const size_t A_a = sc.part.clusters[ca].ao_total;
        src_row_offs.push_back(A_act);
        dst_row_offs.push_back(sc.row_cl_ao_off[ri]);
        row_counts.push_back(A_a);
        if (sc.mycol == root_col) pack_src.push_back(sc.c_rev_off[ri * ncc + ci_k]);
        A_act += A_a;
    }
    if (A_act == 0) return 0;
    panel.reserve(F_k * A_act);
    if (sc.mycol == root_col) {
        if (sc.c_on_device) {
            ws.u1.upload(pack_src);
            ws.u2.upload(src_row_offs);
            ws.u3.upload(row_counts);
            size_t max_w = 0;
            for (size_t w : row_counts) max_w = std::max(max_w, F_k * w);
            dim3 blocks(grid1d(max_w), static_cast<unsigned int>(std::min<size_t>(row_counts.size(), 65535u)));
            GPU_LAUNCH(sa_pack_blocks_horiz, blocks, 256, 0, 0,
                       sc.c_rev_data.ptr(), ws.u1.ptr(), ws.u2.ptr(), ws.u3.ptr(),
                       row_counts.size(), F_k, A_act, panel.ptr());
        } else {
            std::vector<double> hbuf(F_k * A_act);
            for (size_t b = 0; b < row_counts.size(); ++b) {
                const size_t w = row_counts[b], c0 = src_row_offs[b];
                const double *s = sc.c_rev_host.data() + pack_src[b];
                for (size_t r = 0; r < F_k; ++r)
                    std::copy_n(s + r * w, w, hbuf.data() + r * A_act + c0);
            }
            panel.upload(hbuf);
        }
    }
    if (auto stream = ws.async.comm_stream) {
        // Pack and the preceding GEMM both use the default stream. Protect
        // receivers too: panel_a may still be read by the previous GEMM.
        check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[0], nullptr));
        check(GPU_RUNTIME(StreamWaitEvent)(stream, ws.async.slot_free[0], 0));
        sa_bcast_stream(sc, panel.ptr(), F_k * A_act, root_col, true, stream);
    } else {
        sa_bcast(sc, panel.ptr(), F_k * A_act, root_col, true);
    }
    return A_act;
}

// Stage: X_g(F_R x A_C) = C * G_g for g=0..n_g-1
// v5a: fused n_g (shares C_fwd bcast + packs G slices into 1 bcast) + async double-buffered comm_stream overlap!
inline void compute_x_multi(const SuperAtomCoefficients &sc, int n_g,
                            const Buffer<double> *const *G_arr, Buffer<double> *const *X_arr,
                            Workspace &ws) {
    const size_t x_words = sc.F_R * sc.A_C;
    for (int gi = 0; gi < n_g; ++gi) {
        X_arr[gi]->reserve(x_words);
        if (x_words > 0) check(GPU_RUNTIME(Memset)(X_arr[gi]->ptr(), 0, x_words * sizeof(double)));
    }
    const int M = sc.num_clusters();
    const size_t ncc = sc.col_clusters.size();
    const bool use_async = sa_use_async_comm(sc);

    struct StepPlan {
        int kappa = 0;
        size_t A_k = 0, F_act = 0;
        size_t pack_beg = 0, pack_cnt = 0, pack_max_w = 0;
        std::vector<size_t> s_offs, d_offs, counts;
    };
    std::vector<StepPlan> plans;
    plans.reserve(M);
    std::vector<size_t> all_pack_src, all_pack_dst, all_pack_words;
    size_t max_a_words = 0, max_b_words = 0;

    for (int kappa = 0; kappa < M; ++kappa) {
        if (!sc.c_any_with_col[kappa]) continue;
        StepPlan sp;
        sp.kappa = kappa;
        const auto &cl_k = sc.part.clusters[kappa];
        sp.A_k = cl_k.ao_total;
        const int root_col = kappa % sc.nc;
        const int ci_k = sc.col_cluster_pos[kappa];
        sp.pack_beg = all_pack_src.size();

        for (size_t ri = 0; ri < sc.row_clusters.size(); ++ri) {
            const int ca = sc.row_clusters[ri];
            if (!sc.c_has(ca, kappa)) continue;
            const auto &cl_a = sc.part.clusters[ca];
            const size_t cl_src_base = (sc.mycol == root_col) ? sc.c_fwd_off[ri * ncc + ci_k] : 0;
            const size_t cl_dst_base = sc.row_cl_fused_off[ri];
            for (int atom_a : cl_a.members) {
                bool has_b = false;
                for (int atom_b : cl_k.members) {
                    if (sc.part.atom_c_has(atom_a, atom_b)) { has_b = true; break; }
                }
                if (!has_b) continue;
                const size_t a_fused_in_cl = sc.part.atom_fused_off.at(atom_a);
                const size_t F_atom = sc.aux_sizes.at(atom_a) * sc.ao_sizes.at(atom_a);
                sp.s_offs.push_back(sp.F_act);
                sp.d_offs.push_back(cl_dst_base + a_fused_in_cl);
                sp.counts.push_back(F_atom);
                if (sc.mycol == root_col) {
                    const size_t w = F_atom * sp.A_k;
                    all_pack_src.push_back(cl_src_base + a_fused_in_cl * sp.A_k);
                    all_pack_dst.push_back(sp.F_act * sp.A_k);
                    all_pack_words.push_back(w);
                    sp.pack_max_w = std::max(sp.pack_max_w, w);
                }
                sp.F_act += F_atom;
            }
        }
        sp.pack_cnt = all_pack_src.size() - sp.pack_beg;
        max_a_words = std::max(max_a_words, sp.F_act * sp.A_k);
        max_b_words = std::max(max_b_words, size_t(n_g) * sp.A_k * sc.A_C);
        plans.push_back(std::move(sp));
    }
    if (plans.empty()) return;

    AsyncStreamGuard async_stream_guard(ws.async, use_async);
    if (use_async) {
        ws.async.ensure_init();
        if (!all_pack_src.empty()) {
            ws.async.pack_src_all.upload(all_pack_src);
            ws.async.pack_dst_all.upload(all_pack_dst);
            ws.async.pack_words_all.upload(all_pack_words);
        }
        for (int s_idx = 0; s_idx < 2; ++s_idx) {
            ws.async.db_a[s_idx].reserve(max_a_words);
            ws.async.db_b[s_idx].reserve(max_b_words);
            check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[s_idx], nullptr));
        }
        auto enqueue = [&](size_t idx) {
            const auto &sp = plans[idx];
            const int slot = static_cast<int>(idx & 1);
            GpuStream cs = ws.async.comm_stream;
            check(GPU_RUNTIME(StreamWaitEvent)(cs, ws.async.slot_free[slot], 0));
            if (sp.F_act > 0) {
                const int root_col = sp.kappa % sc.nc;
                if (sc.mycol == root_col && sp.pack_cnt > 0) {
                    dim3 blocks(grid1d(sp.pack_max_w),
                                static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                    GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, cs,
                               sc.c_fwd_data.ptr(),
                               ws.async.pack_src_all.ptr() + sp.pack_beg,
                               ws.async.pack_dst_all.ptr() + sp.pack_beg,
                               ws.async.pack_words_all.ptr() + sp.pack_beg,
                               sp.pack_cnt, ws.async.db_a[slot].ptr());
                }
                sa_bcast_stream(sc, ws.async.db_a[slot].ptr(), sp.F_act * sp.A_k, root_col, true, cs);
            }
            if (sc.A_C > 0) {
                const int root_row = sp.kappa % sc.nr;
                const size_t g_words = sp.A_k * sc.A_C;
                if (sc.myrow == root_row) {
                    const size_t r0 = sc.row_cl_ao_off[sc.row_cluster_pos[sp.kappa]];
                    for (int gi = 0; gi < n_g; ++gi) {
                        check(GPU_RUNTIME(MemcpyAsync)(ws.async.db_b[slot].ptr() + size_t(gi) * g_words,
                                                       G_arr[gi]->ptr() + r0 * sc.A_C,
                                                       g_words * sizeof(double), gpu::device_to_device, cs));
                    }
                }
                sa_bcast_stream(sc, ws.async.db_b[slot].ptr(), size_t(n_g) * g_words, root_row, false, cs);
            }
            check(GPU_RUNTIME(EventRecord)(ws.async.bcast_done[slot], cs));
        };

        enqueue(0);
        for (size_t idx = 0; idx < plans.size(); ++idx) {
            if (idx + 1 < plans.size()) enqueue(idx + 1);
            const auto &sp = plans[idx];
            const int slot = static_cast<int>(idx & 1);
            check(GPU_RUNTIME(StreamWaitEvent)(nullptr, ws.async.bcast_done[slot], 0));
            if (sp.F_act > 0 && sc.A_C > 0) {
                ws.gemm_out.reserve(sp.F_act * sc.A_C);
                const size_t g_words = sp.A_k * sc.A_C;
                for (int gi = 0; gi < n_g; ++gi) {
                    rm_gemm(sc.blas_ctx.handle(), false, false, sp.F_act, sc.A_C, sp.A_k,
                            1.0, ws.async.db_a[slot].ptr(), sp.A_k,
                            ws.async.db_b[slot].ptr() + size_t(gi) * g_words, sc.A_C,
                            0.0, ws.gemm_out.ptr(), sc.A_C);
                    launch_scatter_add_rows(ws.gemm_out.ptr(), X_arr[gi]->ptr(),
                                            sp.s_offs, sp.d_offs, sp.counts, sc.A_C, ws.u1, ws.u2, ws.u3);
                }
            }
            check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[slot], nullptr));
        }
        check(GPU_RUNTIME(StreamSynchronize)(ws.async.comm_stream));
        return;
    }

    // Synchronous path (single-DCU, MPI transport, or host-C fallback)
    if (sc.c_on_device && !all_pack_src.empty()) {
        ws.async.pack_src_all.upload(all_pack_src);
        ws.async.pack_dst_all.upload(all_pack_dst);
        ws.async.pack_words_all.upload(all_pack_words);
    }
    ws.panel_a.reserve(max_a_words);
    ws.panel_b.reserve(max_b_words);
    for (const auto &sp : plans) {
        if (sp.F_act > 0) {
            const int root_col = sp.kappa % sc.nc;
            if (sc.mycol == root_col && sp.pack_cnt > 0) {
                if (sc.c_on_device) {
                    dim3 blocks(grid1d(sp.pack_max_w),
                                static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                    GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, 0,
                               sc.c_fwd_data.ptr(),
                               ws.async.pack_src_all.ptr() + sp.pack_beg,
                               ws.async.pack_dst_all.ptr() + sp.pack_beg,
                               ws.async.pack_words_all.ptr() + sp.pack_beg,
                               sp.pack_cnt, ws.panel_a.ptr());
                } else {
                    std::vector<double> hbuf(sp.F_act * sp.A_k);
                    for (size_t b = 0; b < sp.pack_cnt; ++b) {
                        std::copy_n(sc.c_fwd_host.data() + all_pack_src[sp.pack_beg + b],
                                    all_pack_words[sp.pack_beg + b],
                                    hbuf.data() + all_pack_dst[sp.pack_beg + b]);
                    }
                    ws.panel_a.upload(hbuf);
                }
            }
            sa_bcast(sc, ws.panel_a.ptr(), sp.F_act * sp.A_k, root_col, true);
        }
        if (sc.A_C > 0) {
            const int root_row = sp.kappa % sc.nr;
            const size_t g_words = sp.A_k * sc.A_C;
            if (sc.myrow == root_row) {
                const size_t r0 = sc.row_cl_ao_off[sc.row_cluster_pos[sp.kappa]];
                for (int gi = 0; gi < n_g; ++gi) {
                    check(GPU_RUNTIME(Memcpy)(ws.panel_b.ptr() + size_t(gi) * g_words,
                                              G_arr[gi]->ptr() + r0 * sc.A_C,
                                              g_words * sizeof(double), gpu::device_to_device));
                }
            }
            sa_bcast(sc, ws.panel_b.ptr(), size_t(n_g) * g_words, root_row, false);
        }
        if (sp.F_act > 0 && sc.A_C > 0) {
            ws.gemm_out.reserve(sp.F_act * sc.A_C);
            const size_t g_words = sp.A_k * sc.A_C;
            for (int gi = 0; gi < n_g; ++gi) {
                rm_gemm(sc.blas_ctx.handle(), false, false, sp.F_act, sc.A_C, sp.A_k,
                        1.0, ws.panel_a.ptr(), sp.A_k,
                        ws.panel_b.ptr() + size_t(gi) * g_words, sc.A_C,
                        0.0, ws.gemm_out.ptr(), sc.A_C);
                launch_scatter_add_rows(ws.gemm_out.ptr(), X_arr[gi]->ptr(),
                                        sp.s_offs, sp.d_offs, sp.counts, sc.A_C, ws.u1, ws.u2, ws.u3);
            }
        }
    }
}

inline void compute_x(const SuperAtomCoefficients &sc, const Buffer<double> &G,
                      Buffer<double> &X, Workspace &ws) {
    const Buffer<double> *G_arr[1] = {&G};
    Buffer<double> *X_arr[1] = {&X};
    compute_x_multi(sc, 1, G_arr, X_arr, ws);
}

// Stage: Y_chunk_g(F_C_chunk x A_R) = C_rev * G_g^T for g=0..n_g-1
// v5a: fused n_g (shares C_rev bcast + packs G slices into 1 bcast) + async double-buffered comm_stream overlap!
inline void compute_y_chunk_multi(const SuperAtomCoefficients &sc, int n_g,
                                  const Buffer<double> *const *G_arr,
                                  int cl_begin, int cl_end, size_t F_chunk, size_t base_fused,
                                  Buffer<double> *const *Y_arr, Workspace &ws) {
    const size_t y_words = F_chunk * sc.A_R;
    for (int gi = 0; gi < n_g; ++gi) {
        Y_arr[gi]->reserve(y_words);
        if (y_words > 0) check(GPU_RUNTIME(Memset)(Y_arr[gi]->ptr(), 0, y_words * sizeof(double)));
    }
    const int M = sc.num_clusters();
    const size_t ncc = sc.col_clusters.size();
    const bool use_async = sa_use_async_comm(sc);

    struct StepPlan {
        int kappa = 0;
        size_t A_k = 0, F_act = 0;
        size_t pack_beg = 0, pack_cnt = 0, pack_max_w = 0;
        std::vector<size_t> s_offs, d_offs, counts;
    };
    std::vector<StepPlan> plans;
    plans.reserve(M);
    std::vector<size_t> all_pack_src, all_pack_dst, all_pack_words;
    size_t max_a_words = 0, max_b_words = 0;

    for (int kappa = 0; kappa < M; ++kappa) {
        bool any_in_chunk = false;
        for (int cb = cl_begin; cb < cl_end; ++cb) {
            if (sc.c_has(cb, kappa)) { any_in_chunk = true; break; }
        }
        if (!any_in_chunk) continue;
        StepPlan sp;
        sp.kappa = kappa;
        const auto &cl_k = sc.part.clusters[kappa];
        sp.A_k = cl_k.ao_total;
        const int root_row = kappa % sc.nr;
        const int ri_k = sc.row_cluster_pos[kappa];
        sp.pack_beg = all_pack_src.size();

        for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
            const int cb = sc.col_clusters[ci];
            if (cb < cl_begin || cb >= cl_end) continue;
            if (!sc.c_has(cb, kappa)) continue;
            const auto &cl_b = sc.part.clusters[cb];
            const size_t cl_src_base = (sc.myrow == root_row) ? sc.c_rev_off[size_t(ri_k) * ncc + ci] : 0;
            const size_t cl_dst_base = sc.col_cl_fused_off[ci] - base_fused;
            for (int atom_c : cl_b.members) {
                bool has_b = false;
                for (int atom_b : cl_k.members) {
                    if (sc.part.atom_c_has(atom_c, atom_b)) { has_b = true; break; }
                }
                if (!has_b) continue;
                const size_t c_fused_in_cl = sc.part.atom_fused_off.at(atom_c);
                const size_t F_atom = sc.aux_sizes.at(atom_c) * sc.ao_sizes.at(atom_c);
                sp.s_offs.push_back(sp.F_act);
                sp.d_offs.push_back(cl_dst_base + c_fused_in_cl);
                sp.counts.push_back(F_atom);
                if (sc.myrow == root_row) {
                    const size_t w = F_atom * sp.A_k;
                    all_pack_src.push_back(cl_src_base + c_fused_in_cl * sp.A_k);
                    all_pack_dst.push_back(sp.F_act * sp.A_k);
                    all_pack_words.push_back(w);
                    sp.pack_max_w = std::max(sp.pack_max_w, w);
                }
                sp.F_act += F_atom;
            }
        }
        sp.pack_cnt = all_pack_src.size() - sp.pack_beg;
        max_a_words = std::max(max_a_words, size_t(n_g) * sc.A_R * sp.A_k);
        max_b_words = std::max(max_b_words, sp.F_act * sp.A_k);
        plans.push_back(std::move(sp));
    }
    if (plans.empty()) return;

    AsyncStreamGuard async_stream_guard(ws.async, use_async);
    if (use_async) {
        ws.async.ensure_init();
        if (!all_pack_src.empty()) {
            ws.async.pack_src_all.upload(all_pack_src);
            ws.async.pack_dst_all.upload(all_pack_dst);
            ws.async.pack_words_all.upload(all_pack_words);
        }
        for (int s_idx = 0; s_idx < 2; ++s_idx) {
            ws.async.db_a[s_idx].reserve(max_a_words);
            ws.async.db_b[s_idx].reserve(max_b_words);
            check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[s_idx], nullptr));
        }
        auto enqueue = [&](size_t idx) {
            const auto &sp = plans[idx];
            const int slot = static_cast<int>(idx & 1);
            GpuStream cs = ws.async.comm_stream;
            check(GPU_RUNTIME(StreamWaitEvent)(cs, ws.async.slot_free[slot], 0));
            if (sc.A_R > 0) {
                const int root_col = sp.kappa % sc.nc;
                const size_t g_words = sc.A_R * sp.A_k;
                if (sc.mycol == root_col) {
                    const size_t c0 = sc.col_cl_ao_off[sc.col_cluster_pos[sp.kappa]];
                    for (int gi = 0; gi < n_g; ++gi) {
                        launch_copy_col_slice(G_arr[gi]->ptr(), sc.A_R, sc.A_C, c0, sp.A_k,
                                              ws.async.db_a[slot].ptr() + size_t(gi) * g_words, cs);
                    }
                }
                sa_bcast_stream(sc, ws.async.db_a[slot].ptr(), size_t(n_g) * g_words, root_col, true, cs);
            }
            if (sp.F_act > 0) {
                const int root_row = sp.kappa % sc.nr;
                if (sc.myrow == root_row && sp.pack_cnt > 0) {
                    dim3 blocks(grid1d(sp.pack_max_w),
                                static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                    GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, cs,
                               sc.c_rev_data.ptr(),
                               ws.async.pack_src_all.ptr() + sp.pack_beg,
                               ws.async.pack_dst_all.ptr() + sp.pack_beg,
                               ws.async.pack_words_all.ptr() + sp.pack_beg,
                               sp.pack_cnt, ws.async.db_b[slot].ptr());
                }
                sa_bcast_stream(sc, ws.async.db_b[slot].ptr(), sp.F_act * sp.A_k, root_row, false, cs);
            }
            check(GPU_RUNTIME(EventRecord)(ws.async.bcast_done[slot], cs));
        };

        enqueue(0);
        for (size_t idx = 0; idx < plans.size(); ++idx) {
            if (idx + 1 < plans.size()) enqueue(idx + 1);
            const auto &sp = plans[idx];
            const int slot = static_cast<int>(idx & 1);
            check(GPU_RUNTIME(StreamWaitEvent)(nullptr, ws.async.bcast_done[slot], 0));
            if (sp.F_act > 0 && sc.A_R > 0) {
                ws.gemm_out.reserve(sp.F_act * sc.A_R);
                const size_t g_words = sc.A_R * sp.A_k;
                for (int gi = 0; gi < n_g; ++gi) {
                    rm_gemm(sc.blas_ctx.handle(), false, true, sp.F_act, sc.A_R, sp.A_k,
                            1.0, ws.async.db_b[slot].ptr(), sp.A_k,
                            ws.async.db_a[slot].ptr() + size_t(gi) * g_words, sp.A_k,
                            0.0, ws.gemm_out.ptr(), sc.A_R);
                    launch_scatter_add_rows(ws.gemm_out.ptr(), Y_arr[gi]->ptr(),
                                            sp.s_offs, sp.d_offs, sp.counts, sc.A_R, ws.u1, ws.u2, ws.u3);
                }
            }
            check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[slot], nullptr));
        }
        check(GPU_RUNTIME(StreamSynchronize)(ws.async.comm_stream));
        return;
    }

    // Synchronous path
    if (sc.c_on_device && !all_pack_src.empty()) {
        ws.async.pack_src_all.upload(all_pack_src);
        ws.async.pack_dst_all.upload(all_pack_dst);
        ws.async.pack_words_all.upload(all_pack_words);
    }
    ws.panel_a.reserve(max_a_words);
    ws.panel_b.reserve(max_b_words);
    for (const auto &sp : plans) {
        if (sc.A_R > 0) {
            const int root_col = sp.kappa % sc.nc;
            const size_t g_words = sc.A_R * sp.A_k;
            if (sc.mycol == root_col) {
                const size_t c0 = sc.col_cl_ao_off[sc.col_cluster_pos[sp.kappa]];
                for (int gi = 0; gi < n_g; ++gi) {
                    launch_copy_col_slice(G_arr[gi]->ptr(), sc.A_R, sc.A_C, c0, sp.A_k,
                                          ws.panel_a.ptr() + size_t(gi) * g_words);
                }
            }
            sa_bcast(sc, ws.panel_a.ptr(), size_t(n_g) * g_words, root_col, true);
        }
        if (sp.F_act > 0) {
            const int root_row = sp.kappa % sc.nr;
            if (sc.myrow == root_row && sp.pack_cnt > 0) {
                if (sc.c_on_device) {
                    dim3 blocks(grid1d(sp.pack_max_w),
                                static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                    GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, 0,
                               sc.c_rev_data.ptr(),
                               ws.async.pack_src_all.ptr() + sp.pack_beg,
                               ws.async.pack_dst_all.ptr() + sp.pack_beg,
                               ws.async.pack_words_all.ptr() + sp.pack_beg,
                               sp.pack_cnt, ws.panel_b.ptr());
                } else {
                    std::vector<double> hbuf(sp.F_act * sp.A_k);
                    for (size_t b = 0; b < sp.pack_cnt; ++b) {
                        std::copy_n(sc.c_rev_host.data() + all_pack_src[sp.pack_beg + b],
                                    all_pack_words[sp.pack_beg + b],
                                    hbuf.data() + all_pack_dst[sp.pack_beg + b]);
                    }
                    ws.panel_b.upload(hbuf);
                }
            }
            sa_bcast(sc, ws.panel_b.ptr(), sp.F_act * sp.A_k, root_row, false);
        }
        if (sp.F_act > 0 && sc.A_R > 0) {
            ws.gemm_out.reserve(sp.F_act * sc.A_R);
            const size_t g_words = sc.A_R * sp.A_k;
            for (int gi = 0; gi < n_g; ++gi) {
                rm_gemm(sc.blas_ctx.handle(), false, true, sp.F_act, sc.A_R, sp.A_k,
                        1.0, ws.panel_b.ptr(), sp.A_k,
                        ws.panel_a.ptr() + size_t(gi) * g_words, sp.A_k,
                        0.0, ws.gemm_out.ptr(), sc.A_R);
                launch_scatter_add_rows(ws.gemm_out.ptr(), Y_arr[gi]->ptr(),
                                        sp.s_offs, sp.d_offs, sp.counts, sc.A_R, ws.u1, ws.u2, ws.u3);
            }
        }
    }
}

inline void compute_y_chunk(const SuperAtomCoefficients &sc, const Buffer<double> &G,
                            int cl_begin, int cl_end, size_t F_chunk, size_t base_fused,
                            Buffer<double> &Y, Workspace &ws) {
    const Buffer<double> *G_arr[1] = {&G};
    Buffer<double> *Y_arr[1] = {&Y};
    compute_y_chunk_multi(sc, 1, G_arr, cl_begin, cl_end, F_chunk, base_fused, Y_arr, ws);
}

// CWCG Term 22 v2: zero fill-in, zero permute, full-U_R Step 22-a (shared across n_g) + fused split-K Step 22-b!
inline void run_cwcg_term22(const SuperAtomCoefficients &sc, const Buffer<double> &W,
                            int n_g, const Buffer<double> *const X_arr[2],
                            Buffer<double> *const Sigma_arr[2], Workspace &ws) {
    const bool rows22 = std::all_of(sc.row_atom_ao.begin(), sc.row_atom_ao.end(),
                                    [](int n) { return n == 22; });
    size_t full_panels = 0, mapped_panels = 0, split_gemms = 0;
    const int M = sc.num_clusters();
    const size_t max_chunk_bytes = 256ULL * 1024ULL * 1024ULL;
    const size_t ncc = sc.col_clusters.size();
    const bool use_async = sa_use_async_comm(sc);

    struct T22Plan {
        int kappa = 0;
        size_t A_k = 0, F_act = 0;
        size_t pack_beg = 0, pack_cnt = 0, pack_max_w = 0;
        std::vector<size_t> active_ci;
        std::vector<size_t> atom_panel_off;
    };
    std::vector<T22Plan> plans;
    plans.reserve(M);
    std::vector<size_t> all_pack_src, all_pack_dst, all_pack_words;
    size_t max_x_words = 0, max_c_words = 0;

    for (int kappa = 0; kappa < M; ++kappa) {
        if (!sc.c_any_with_col[kappa]) continue;
        T22Plan sp;
        sp.kappa = kappa;
        const auto &cl_k = sc.part.clusters[kappa];
        sp.A_k = cl_k.ao_total;
        const int root_row = kappa % sc.nr;
        const int ri_k = sc.row_cluster_pos[kappa];
        sp.atom_panel_off.assign(sc.local_col_atoms.size(), SIZE_MAX);
        sp.pack_beg = all_pack_src.size();

        for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
            const int cb = sc.col_clusters[ci];
            if (!sc.c_has(cb, kappa)) continue;
            const auto &cl_b = sc.part.clusters[cb];
            const size_t cl_src_base = (sc.myrow == root_row) ? sc.c_rev_off[size_t(ri_k) * ncc + ci] : 0;
            bool any_atom = false;
            for (int atom_c : cl_b.members) {
                bool has_b = false;
                for (int atom_b : cl_k.members) {
                    if (sc.part.atom_c_has(atom_c, atom_b)) { has_b = true; break; }
                }
                if (!has_b) continue;
                any_atom = true;
                const size_t cpos = sc.col_atom_pos.at(atom_c);
                const size_t c_fused_in_cl = sc.part.atom_fused_off.at(atom_c);
                const size_t F_atom = static_cast<size_t>(sc.col_atom_aux[cpos]) * static_cast<size_t>(sc.col_atom_ao[cpos]);
                sp.atom_panel_off[cpos] = sp.F_act * sp.A_k;
                if (sc.myrow == root_row) {
                    const size_t w = F_atom * sp.A_k;
                    all_pack_src.push_back(cl_src_base + c_fused_in_cl * sp.A_k);
                    all_pack_dst.push_back(sp.F_act * sp.A_k);
                    all_pack_words.push_back(w);
                    sp.pack_max_w = std::max(sp.pack_max_w, w);
                }
                sp.F_act += F_atom;
            }
            if (any_atom) sp.active_ci.push_back(ci);
        }
        sp.pack_cnt = all_pack_src.size() - sp.pack_beg;
        max_x_words = std::max(max_x_words, size_t(n_g) * sc.F_R * sp.A_k);
        max_c_words = std::max(max_c_words, sp.F_act * sp.A_k);
        plans.push_back(std::move(sp));
    }
    if (plans.empty()) return;

    AsyncStreamGuard async_stream_guard(ws.async, use_async);
    if (use_async) {
        ws.async.ensure_init();
        if (!all_pack_src.empty()) {
            ws.async.pack_src_all.upload(all_pack_src);
            ws.async.pack_dst_all.upload(all_pack_dst);
            ws.async.pack_words_all.upload(all_pack_words);
        }
        for (int s_idx = 0; s_idx < 2; ++s_idx) {
            ws.async.db_a[s_idx].reserve(max_x_words);
            ws.async.db_b[s_idx].reserve(max_c_words);
            check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[s_idx], nullptr));
        }
    } else {
        if (sc.c_on_device && !all_pack_src.empty()) {
            ws.async.pack_src_all.upload(all_pack_src);
            ws.async.pack_dst_all.upload(all_pack_dst);
            ws.async.pack_words_all.upload(all_pack_words);
        }
        ws.panel_a.reserve(max_x_words);
        ws.panel_b.reserve(max_c_words);
    }

    auto enqueue_t22 = [&](size_t idx) {
        const auto &sp = plans[idx];
        const int slot = static_cast<int>(idx & 1);
        GpuStream cs = ws.async.comm_stream;
        check(GPU_RUNTIME(StreamWaitEvent)(cs, ws.async.slot_free[slot], 0));
        if (sc.F_R > 0) {
            const int root_col = sp.kappa % sc.nc;
            const size_t x_w = sc.F_R * sp.A_k;
            if (sc.mycol == root_col) {
                const size_t c0 = sc.col_cl_ao_off[sc.col_cluster_pos[sp.kappa]];
                for (int gi = 0; gi < n_g; ++gi) {
                    launch_copy_col_slice(X_arr[gi]->ptr(), sc.F_R, sc.A_C, c0, sp.A_k,
                                          ws.async.db_a[slot].ptr() + size_t(gi) * x_w, cs);
                }
            }
            sa_bcast_stream(sc, ws.async.db_a[slot].ptr(), size_t(n_g) * x_w, root_col, true, cs);
        }
        if (sp.F_act > 0) {
            const int root_row = sp.kappa % sc.nr;
            if (sc.myrow == root_row && sp.pack_cnt > 0) {
                dim3 blocks(grid1d(sp.pack_max_w),
                            static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, cs,
                           sc.c_rev_data.ptr(),
                           ws.async.pack_src_all.ptr() + sp.pack_beg,
                           ws.async.pack_dst_all.ptr() + sp.pack_beg,
                           ws.async.pack_words_all.ptr() + sp.pack_beg,
                           sp.pack_cnt, ws.async.db_b[slot].ptr());
            }
            sa_bcast_stream(sc, ws.async.db_b[slot].ptr(), sp.F_act * sp.A_k, root_row, false, cs);
        }
        check(GPU_RUNTIME(EventRecord)(ws.async.bcast_done[slot], cs));
    };

    if (use_async) enqueue_t22(0);

    for (size_t step = 0; step < plans.size(); ++step) {
        if (use_async && step + 1 < plans.size()) enqueue_t22(step + 1);
        const auto &sp = plans[step];
        const int kappa = sp.kappa;
        const auto &cl_k = sc.part.clusters[kappa];
        const size_t A_k = sp.A_k;
        const size_t F_act = sp.F_act;
        const auto &active_ci = sp.active_ci;
        const auto &atom_panel_off = sp.atom_panel_off;
        const int slot = static_cast<int>(step & 1);

        const double *x_base = nullptr;
        const double *c_base = nullptr;
        if (use_async) {
            check(GPU_RUNTIME(StreamWaitEvent)(nullptr, ws.async.bcast_done[slot], 0));
            x_base = ws.async.db_a[slot].ptr();
            c_base = ws.async.db_b[slot].ptr();
        } else {
            if (sc.F_R > 0) {
                const int root_col = kappa % sc.nc;
                const size_t x_w = sc.F_R * A_k;
                if (sc.mycol == root_col) {
                    const size_t c0 = sc.col_cl_ao_off[sc.col_cluster_pos[kappa]];
                    for (int gi = 0; gi < n_g; ++gi) {
                        launch_copy_col_slice(X_arr[gi]->ptr(), sc.F_R, sc.A_C, c0, A_k,
                                              ws.panel_a.ptr() + size_t(gi) * x_w);
                    }
                }
                sa_bcast(sc, ws.panel_a.ptr(), size_t(n_g) * x_w, root_col, true);
            }
            if (F_act > 0) {
                const int root_row = kappa % sc.nr;
                if (sc.myrow == root_row && sp.pack_cnt > 0) {
                    if (sc.c_on_device) {
                        dim3 blocks(grid1d(sp.pack_max_w),
                                    static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                        GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, 0,
                                   sc.c_rev_data.ptr(),
                                   ws.async.pack_src_all.ptr() + sp.pack_beg,
                                   ws.async.pack_dst_all.ptr() + sp.pack_beg,
                                   ws.async.pack_words_all.ptr() + sp.pack_beg,
                                   sp.pack_cnt, ws.panel_b.ptr());
                    } else {
                        std::vector<double> hbuf(F_act * A_k);
                        for (size_t b = 0; b < sp.pack_cnt; ++b) {
                            std::copy_n(sc.c_rev_host.data() + all_pack_src[sp.pack_beg + b],
                                        all_pack_words[sp.pack_beg + b],
                                        hbuf.data() + all_pack_dst[sp.pack_beg + b]);
                        }
                        ws.panel_b.upload(hbuf);
                    }
                }
                sa_bcast(sc, ws.panel_b.ptr(), F_act * A_k, root_row, false);
            }
            x_base = ws.panel_a.ptr();
            c_base = ws.panel_b.ptr();
        }
        const double *xp0 = x_base;
        const double *xp1 = (n_g == 2) ? (x_base + sc.F_R * A_k) : nullptr;
        if (sc.F_R == 0 || F_act == 0) {
            if (use_async) check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[slot], nullptr));
            continue;
        }

        const size_t n_r = sc.local_row_atoms.size();
        for (size_t ai = 0; ai < active_ci.size(); ++ai) {
            const size_t ci = active_ci[ai];
            const int cb = sc.col_clusters[ci];
            const auto &cl_b = sc.part.clusters[cb];

            for (int atom_c : cl_b.members) {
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
                if (A_act == 0) continue;

                const size_t cpos = sc.col_atom_pos.at(atom_c);
                const size_t v_c = static_cast<size_t>(sc.col_atom_aux[cpos]);
                const size_t s_c = static_cast<size_t>(sc.col_atom_ao[cpos]);
                const size_t c_ao_off = sc.col_atom_ao_off[cpos];
                const size_t c_aux_off = sc.col_atom_aux_off[cpos];
                const size_t c_fused_in_beta = sc.part.atom_fused_off.at(atom_c);
                const size_t K_dim = s_c * A_act;

                bool full = rows22 && s_c == 22 && A_k == 88 && A_act == 88;
                for (size_t i = 0; full && i < A_act; ++i)
                    full = q_map[i] == static_cast<int>(i);
                bool mapped = n_g == 2 && rows22 && s_c == 22 && A_k == 88 &&
                              A_act < 88 && A_act % 2 == 0;
                for (size_t i = 0; mapped && i < A_act; i += 2)
                    mapped = q_map[i] % 2 == 0 && q_map[i + 1] == q_map[i] + 1;

                // Identity panels are already in GEMM order.
                const double *C_rev_c = c_base + atom_panel_off[cpos];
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
                    while (r_end < n_r && (U_chunk == 0 || U_chunk + sc.row_atom_aux[r_end] <= max_u_chunk)) {
                        U_chunk += sc.row_atom_aux[r_end];
                        max_u_r = std::max(max_u_r, static_cast<size_t>(sc.row_atom_aux[r_end]));
                        max_p_r = std::max(max_p_r, static_cast<size_t>(sc.row_atom_ao[r_end]));
                        ++r_end;
                    }
                    const size_t u_off = sc.row_atom_aux_off[r_beg];
                    const size_t a_off = sc.row_atom_ao_off[r_beg];
                    const size_t A_chunk = ((r_end < n_r) ? sc.row_atom_ao_off[r_end] : sc.A_R) - a_off;
                    const size_t n_r_chunk = r_end - r_beg;

                    // Pack W_col(U_chunk, v_c) contiguously for peak Step 22-a DGEMM throughput
                    ws.panel_c.reserve(U_chunk * v_c);
                    launch_copy_col_slice(W.ptr() + u_off * sc.U_C, U_chunk, sc.U_C, c_aux_off, v_c, ws.panel_c.ptr());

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
                                1.0, ws.panel_c.ptr() + u * v_c, v_c, full ? C_rev_c : ws.scratch2.ptr(), K_dim,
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
                        U_chunk <= 2147483647u / (22 * 88) &&
                        aligned(xp0) && (n_g == 1 || aligned(xp1)) && aligned(ws.scratch1.ptr());
                    if (!use_vector && full) ws.i1.upload(q_map);
                    if (use_vector) {
                        if (mapped) ++mapped_panels;
                        else ++full_panels;
                        const size_t offset = sc.row_atom_fused_off[r_beg] * A_k;
                        const unsigned int count = static_cast<unsigned int>(n_r_chunk * splitK);
                        if (mapped) {
                            GPU_LAUNCH((sa_term22_full_panel<2, true>), count, 128, 0, 0,
                                       xp0 + offset, xp1 + offset, ws.scratch1.ptr(),
                                       ws.scratch3.ptr(), ws.scratch4.ptr(),
                                       sc.d_row_aux.ptr() + r_beg, sc.d_row_aux_off.ptr() + r_beg,
                                       static_cast<int>(n_r_chunk), static_cast<int>(splitK),
                                       ws.i1.ptr(), static_cast<int>(A_act));
                        } else if (n_g == 2) {
                            GPU_LAUNCH(sa_term22_full_panel<2>, count, 128, 0, 0,
                                       xp0 + offset, xp1 + offset, ws.scratch1.ptr(),
                                       ws.scratch3.ptr(), ws.scratch4.ptr(),
                                       sc.d_row_aux.ptr() + r_beg, sc.d_row_aux_off.ptr() + r_beg,
                                       static_cast<int>(n_r_chunk), static_cast<int>(splitK));
                        } else {
                            GPU_LAUNCH(sa_term22_full_panel<1>, count, 128, 0, 0,
                                       xp0 + offset, nullptr, ws.scratch1.ptr(),
                                       ws.scratch3.ptr(), nullptr,
                                       sc.d_row_aux.ptr() + r_beg, sc.d_row_aux_off.ptr() + r_beg,
                                       static_cast<int>(n_r_chunk), static_cast<int>(splitK));
                        }
                    } else if (n_g == 2) {
                        GPU_LAUNCH(sa_term22_reduce_x_wc<2>, rblocks, rthreads, 0, 0,
                                   xp0, xp1, ws.scratch1.ptr(),
                                   ws.scratch3.ptr(), ws.scratch4.ptr(),
                                   sc.d_row_fused_off.ptr(), sc.d_row_ao_off.ptr(), sc.d_row_aux_off.ptr(),
                                   sc.d_row_aux.ptr(), sc.d_row_ao.ptr(),
                                   r_beg, n_r_chunk, u_off, a_off, A_chunk,
                                   A_k, s_c, ws.i1.ptr(), A_act, n_s_tiles, splitK);
                    } else {
                        GPU_LAUNCH(sa_term22_reduce_x_wc<1>, rblocks, rthreads, 0, 0,
                                   xp0, nullptr, ws.scratch1.ptr(),
                                   ws.scratch3.ptr(), nullptr,
                                   sc.d_row_fused_off.ptr(), sc.d_row_ao_off.ptr(), sc.d_row_aux_off.ptr(),
                                   sc.d_row_aux.ptr(), sc.d_row_ao.ptr(),
                                   r_beg, n_r_chunk, u_off, a_off, A_chunk,
                                   A_k, s_c, ws.i1.ptr(), A_act, n_s_tiles, splitK);
                    }
                    if (n_g == 2) {
                        GPU_LAUNCH(sa_term22_sum_partial<2>, grid1d(A_chunk * s_c), 256, 0, 0,
                                   ws.scratch3.ptr(), ws.scratch4.ptr(),
                                   Sigma_arr[0]->ptr(), Sigma_arr[1]->ptr(),
                                   a_off, A_chunk, c_ao_off, s_c, sc.A_C, splitK);
                    } else {
                        GPU_LAUNCH(sa_term22_sum_partial<1>, grid1d(A_chunk * s_c), 256, 0, 0,
                                   ws.scratch3.ptr(), nullptr,
                                   Sigma_arr[0]->ptr(), nullptr,
                                   a_off, A_chunk, c_ao_off, s_c, sc.A_C, splitK);
                    }
                    if (ws.sub_audit) { check(GPU_RUNTIME(DeviceSynchronize)()); ws.ms_22b += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t22_1).count(); }
                    r_beg = r_end;
                }
            }
        }
        if (use_async) check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[slot], nullptr));
    }
    if (use_async) check(GPU_RUNTIME(StreamSynchronize)(ws.async.comm_stream));
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_FULL_PANEL t22=%zu mapped=%zu split_wc=%zu\n", full_panels, mapped_panels, split_gemms);
}

// CWCG RightPartner: H[r, c](p_r, nu_c, s_c) = swap01(W[r, c]^T * X[r, c])
// Processes local col clusters [ci_beg, ci_end) into H_out of shape (A_R, H_cols) with relative col offset base_c_fused.
inline void run_cwcg_right_partner(const SuperAtomCoefficients &sc, const Buffer<double> &W,
                                   const Buffer<double> &X, Buffer<double> &H_out,
                                   size_t H_cols, size_t ci_beg, size_t ci_end,
                                   size_t base_c_fused, bool add_mode, Workspace &ws) {
    if (sc.A_R == 0 || ci_beg >= ci_end) return;
    // Collect local col atoms in [ci_beg, ci_end)
    std::vector<size_t> c_indices;
    for (size_t ci = ci_beg; ci < ci_end; ++ci) {
        const auto &cl = sc.part.clusters[sc.col_clusters[ci]];
        for (int atom_c : cl.members) c_indices.push_back(sc.col_atom_pos.at(atom_c));
    }
    const size_t max_tile_bytes = 128ULL * 1024ULL * 1024ULL;
    const size_t n_r = sc.local_row_atoms.size();
    const bool inplace = &X == &H_out;
    if (inplace && (add_mode || ci_beg || ci_end != sc.col_clusters.size() ||
                    base_c_fused || H_cols != sc.F_C))
        throw std::logic_error("In-place right partner requires complete row replacement");

    // Pack a complete row interval before writing H. Input and output are
    // contiguous in row-atom order, but their byte boundaries can differ.
    // When H ends at or before X, visit intervals in ascending order. Any
    // skipped earlier interval ended H *after* X, so our write starts past
    // its input. Visit the rest in reverse: each previous remaining input
    // ends before the current write and all subsequent inputs are packed.
    using Range = std::pair<size_t, size_t>;
    std::vector<Range> forward, reverse;
    size_t col_ao = 0, col_fused = 0;
    for (size_t cpos : c_indices) {
        col_ao += sc.col_atom_ao[cpos];
        col_fused += size_t(sc.col_atom_aux[cpos]) * sc.col_atom_ao[cpos];
    }
    for (size_t first = 0; first < n_r;) {
        size_t last = first, x_count = 0, h_count = 0;
        while (last < n_r) {
            const size_t p = sc.row_atom_ao[last];
            const size_t x_next = x_count + p * sc.row_atom_aux[last] * col_ao;
            const size_t h_next = h_count + p * col_fused;
            if (last > first && std::max(x_next, h_next) > max_tile_bytes / sizeof(double))
                break;
            x_count = x_next;
            h_count = h_next;
            ++last;
        }
        const size_t x_end = sc.row_atom_fused_off[first] * sc.A_C + x_count;
        const size_t h_end = sc.row_atom_ao_off[first] * H_cols + h_count;
        (inplace && h_end > x_end ? reverse : forward).emplace_back(first, last);
        first = last;
    }
    forward.insert(forward.end(), reverse.rbegin(), reverse.rend());
    for (const auto &range : forward) {
        const size_t r_beg = range.first, r_end = range.second;
        std::vector<TileDesc> x_descs, h_descs;
        size_t x_words = 0, tmp_words = 0;
        for (size_t r = r_beg; r < r_end; ++r) {
            for (size_t cpos : c_indices) {
                const int u = sc.row_atom_aux[r], p = sc.row_atom_ao[r];
                const int v = sc.col_atom_aux[cpos], s = sc.col_atom_ao[cpos];
                x_descs.push_back({x_words, sc.row_atom_fused_off[r], sc.col_atom_ao_off[cpos], u, p, s});
                h_descs.push_back({tmp_words, sc.row_atom_ao_off[r], sc.col_atom_fused_off[cpos] - base_c_fused, v, p, s});
                x_words += size_t(u) * p * s;
                tmp_words += size_t(v) * p * s;
            }
        }
        ws.scratch1.reserve(x_words);
        ws.scratch2.reserve(tmp_words);
        ws.tile_descs.upload(x_descs);
        size_t max_w = 0;
        for (const auto &d : x_descs) max_w = std::max(max_w, size_t(d.d0) * d.d1 * d.d2);
        dim3 b1(grid1d(max_w), static_cast<unsigned int>(std::min<size_t>(x_descs.size(), 65535u)));
        GPU_LAUNCH(sa_pack_x_tiles, b1, 256, 0, 0, X.ptr(), sc.A_C, ws.tile_descs.ptr(), x_descs.size(), ws.scratch1.ptr());

        size_t idx = 0;
        for (size_t r = r_beg; r < r_end; ++r) {
            const size_t u = sc.row_atom_aux[r], p = sc.row_atom_ao[r];
            for (size_t cpos : c_indices) {
                const size_t v = sc.col_atom_aux[cpos], s = sc.col_atom_ao[cpos];
                const double *W_ptr = W.ptr() + sc.row_atom_aux_off[r] * sc.U_C + sc.col_atom_aux_off[cpos];
                ws.bg.push(true, false, v, p * s, u,
                           W_ptr, sc.U_C, ws.scratch1.ptr() + x_descs[idx].tile_off, p * s,
                           ws.scratch2.ptr() + h_descs[idx].tile_off, p * s, false);
                ++idx;
            }
        }
        ws.bg.flush(sc.blas_ctx.handle());

        ws.tile_descs.upload(h_descs);
        size_t max_hw = 0;
        for (const auto &d : h_descs) max_hw = std::max(max_hw, size_t(d.d0) * d.d1 * d.d2);
        dim3 b2(grid1d(max_hw), static_cast<unsigned int>(std::min<size_t>(h_descs.size(), 65535u)));
        GPU_LAUNCH(sa_scatter_right_partner_h, b2, 256, 0, 0,
                   ws.scratch2.ptr(), ws.tile_descs.ptr(), h_descs.size(), H_out.ptr(), H_cols, int(add_mode));
    }
}

// CWCG LeftPartner (H11) v3: zero fill-in Step 11-a + cluster-batched Z_alpha + zero-spill Step 11-b (16x less H RMW!).
inline void run_cwcg_left_partner(const SuperAtomCoefficients &sc, const Buffer<double> &W,
                                  int n_g, const Buffer<double> *const G_arr[2],
                                  Buffer<double> *const H_arr[2], Workspace &ws) {
    const int M = sc.num_clusters();
    const size_t max_z_bytes = 384ULL * 1024ULL * 1024ULL;
    const size_t ncc = sc.col_clusters.size();
    const bool use_async = sa_use_async_comm(sc);

    size_t direct_chunks = 0;
    const bool paired22 = n_g == 2 && std::all_of(sc.col_atom_ao.begin(), sc.col_atom_ao.end(),
                                                 [](int n) { return n == 22; });
    size_t max_v_c = 0, max_s_c = 0;
    for (size_t c = 0; c < sc.local_col_atoms.size(); ++c) {
        max_v_c = std::max(max_v_c, static_cast<size_t>(sc.col_atom_aux[c]));
        max_s_c = std::max(max_s_c, static_cast<size_t>(sc.col_atom_ao[c]));
    }

    struct LpPlan {
        int alpha = 0;
        size_t A_alpha = 0, U_alpha = 0, F_alpha = 0, A_act_R = 0;
        size_t pack_beg = 0, pack_cnt = 0, pack_max_w = 0;
        std::vector<size_t> active_ri, d_offs;
    };
    std::vector<LpPlan> plans;
    plans.reserve(M);
    std::vector<size_t> all_pack_src, all_pack_dst_col, all_pack_widths;
    size_t max_a_words = 0, max_b_words = 0, max_c_words = 0;

    for (int alpha = 0; alpha < M; ++alpha) {
        if (!sc.c_any_with_row[alpha]) continue;
        LpPlan sp;
        sp.alpha = alpha;
        const auto &cl_a = sc.part.clusters[alpha];
        sp.A_alpha = cl_a.ao_total;
        sp.U_alpha = cl_a.aux_total;
        sp.F_alpha = cl_a.fused_total;
        const int root_col = alpha % sc.nc;
        const int ci_k = sc.col_cluster_pos[alpha];
        sp.pack_beg = all_pack_src.size();

        for (size_t ri = 0; ri < sc.row_clusters.size(); ++ri) {
            const int ca = sc.row_clusters[ri];
            if (!sc.c_has(alpha, ca)) continue;
            const size_t A_a = sc.part.clusters[ca].ao_total;
            sp.active_ri.push_back(ri);
            sp.d_offs.push_back(sc.row_cl_ao_off[ri]);
            if (sc.mycol == root_col) {
                all_pack_src.push_back(sc.c_rev_off[ri * ncc + ci_k]);
                all_pack_dst_col.push_back(sp.A_act_R);
                all_pack_widths.push_back(A_a);
                sp.pack_max_w = std::max(sp.pack_max_w, sp.F_alpha * A_a);
            }
            sp.A_act_R += A_a;
        }
        sp.pack_cnt = all_pack_src.size() - sp.pack_beg;
        max_a_words = std::max(max_a_words, sp.F_alpha * sp.A_act_R);
        max_b_words = std::max(max_b_words, sp.U_alpha * sc.U_C);
        max_c_words = std::max(max_c_words, size_t(n_g) * sp.A_alpha * sc.A_C);
        plans.push_back(std::move(sp));
    }
    if (plans.empty()) return;

    AsyncStreamGuard async_stream_guard(ws.async, use_async);
    if (use_async) {
        ws.async.ensure_init();
        if (!all_pack_src.empty()) {
            ws.async.pack_src_all.upload(all_pack_src);
            ws.async.pack_dst_all.upload(all_pack_dst_col);
            ws.async.pack_words_all.upload(all_pack_widths);
        }
        for (int s_idx = 0; s_idx < 2; ++s_idx) {
            ws.async.db_a[s_idx].reserve(max_a_words);
            ws.async.db_b[s_idx].reserve(max_b_words);
            ws.async.db_c[s_idx].reserve(max_c_words);
            check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[s_idx], nullptr));
        }
    } else {
        if (sc.c_on_device && !all_pack_src.empty()) {
            ws.async.pack_src_all.upload(all_pack_src);
            ws.async.pack_dst_all.upload(all_pack_dst_col);
            ws.async.pack_words_all.upload(all_pack_widths);
        }
        ws.panel_a.reserve(max_a_words);
        ws.panel_b.reserve(max_b_words);
        ws.panel_d.reserve(max_c_words);
    }

    auto enqueue_lp = [&](size_t idx) {
        const auto &sp = plans[idx];
        const int slot = static_cast<int>(idx & 1);
        GpuStream cs = ws.async.comm_stream;
        check(GPU_RUNTIME(StreamWaitEvent)(cs, ws.async.slot_free[slot], 0));
        if (sp.A_act_R > 0) {
            const int root_col = sp.alpha % sc.nc;
            if (sc.mycol == root_col && sp.pack_cnt > 0) {
                dim3 blocks(grid1d(sp.pack_max_w),
                            static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                GPU_LAUNCH(sa_pack_blocks_horiz, blocks, 256, 0, cs,
                           sc.c_rev_data.ptr(),
                           ws.async.pack_src_all.ptr() + sp.pack_beg,
                           ws.async.pack_dst_all.ptr() + sp.pack_beg,
                           ws.async.pack_words_all.ptr() + sp.pack_beg,
                           sp.pack_cnt, sp.F_alpha, sp.A_act_R, ws.async.db_a[slot].ptr());
            }
            sa_bcast_stream(sc, ws.async.db_a[slot].ptr(), sp.F_alpha * sp.A_act_R, root_col, true, cs);
        }
        const int root_row = sp.alpha % sc.nr;
        if (sc.U_C > 0) {
            if (sc.myrow == root_row) {
                const size_t u0 = sc.row_cl_aux_off[sc.row_cluster_pos[sp.alpha]];
                check(GPU_RUNTIME(MemcpyAsync)(ws.async.db_b[slot].ptr(), W.ptr() + u0 * sc.U_C,
                                               sp.U_alpha * sc.U_C * sizeof(double), gpu::device_to_device, cs));
            }
            sa_bcast_stream(sc, ws.async.db_b[slot].ptr(), sp.U_alpha * sc.U_C, root_row, false, cs);
        }
        if (sc.A_C > 0) {
            const size_t g_w = sp.A_alpha * sc.A_C;
            if (sc.myrow == root_row) {
                const size_t a0 = sc.row_cl_ao_off[sc.row_cluster_pos[sp.alpha]];
                for (int gi = 0; gi < n_g; ++gi) {
                    check(GPU_RUNTIME(MemcpyAsync)(ws.async.db_c[slot].ptr() + size_t(gi) * g_w,
                                                   G_arr[gi]->ptr() + a0 * sc.A_C,
                                                   g_w * sizeof(double), gpu::device_to_device, cs));
                }
            }
            sa_bcast_stream(sc, ws.async.db_c[slot].ptr(), size_t(n_g) * g_w, root_row, false, cs);
        }
        check(GPU_RUNTIME(EventRecord)(ws.async.bcast_done[slot], cs));
    };

    if (use_async) enqueue_lp(0);

    for (size_t step = 0; step < plans.size(); ++step) {
        if (use_async && step + 1 < plans.size()) enqueue_lp(step + 1);
        const auto &sp = plans[step];
        const int alpha = sp.alpha;
        const auto &cl_a = sc.part.clusters[alpha];
        const size_t A_alpha = sp.A_alpha;
        const size_t U_alpha = sp.U_alpha;
        const size_t A_act_R = sp.A_act_R;
        const auto &active_ri = sp.active_ri;
        const auto &d_offs = sp.d_offs;
        const int slot = static_cast<int>(step & 1);

        const double *c_horiz_base = nullptr;
        const double *w_base = nullptr;
        const double *g_base = nullptr;
        if (use_async) {
            check(GPU_RUNTIME(StreamWaitEvent)(nullptr, ws.async.bcast_done[slot], 0));
            c_horiz_base = ws.async.db_a[slot].ptr();
            w_base = ws.async.db_b[slot].ptr();
            g_base = ws.async.db_c[slot].ptr();
        } else {
            if (A_act_R > 0) {
                const int root_col = alpha % sc.nc;
                if (sc.mycol == root_col && sp.pack_cnt > 0) {
                    if (sc.c_on_device) {
                        dim3 blocks(grid1d(sp.pack_max_w),
                                    static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                        GPU_LAUNCH(sa_pack_blocks_horiz, blocks, 256, 0, 0,
                                   sc.c_rev_data.ptr(),
                                   ws.async.pack_src_all.ptr() + sp.pack_beg,
                                   ws.async.pack_dst_all.ptr() + sp.pack_beg,
                                   ws.async.pack_words_all.ptr() + sp.pack_beg,
                                   sp.pack_cnt, sp.F_alpha, A_act_R, ws.panel_a.ptr());
                    } else {
                        std::vector<double> hbuf(sp.F_alpha * A_act_R);
                        for (size_t b = 0; b < sp.pack_cnt; ++b) {
                            const size_t w = all_pack_widths[sp.pack_beg + b];
                            const size_t c0 = all_pack_dst_col[sp.pack_beg + b];
                            const double *src_p = sc.c_rev_host.data() + all_pack_src[sp.pack_beg + b];
                            for (size_t r = 0; r < sp.F_alpha; ++r)
                                std::copy_n(src_p + r * w, w, hbuf.data() + r * A_act_R + c0);
                        }
                        ws.panel_a.upload(hbuf);
                    }
                }
                sa_bcast(sc, ws.panel_a.ptr(), sp.F_alpha * A_act_R, root_col, true);
            }
            const int root_row = alpha % sc.nr;
            if (sc.U_C > 0) {
                if (sc.myrow == root_row) {
                    const size_t u0 = sc.row_cl_aux_off[sc.row_cluster_pos[alpha]];
                    check(GPU_RUNTIME(Memcpy)(ws.panel_b.ptr(), W.ptr() + u0 * sc.U_C,
                                              U_alpha * sc.U_C * sizeof(double), gpu::device_to_device));
                }
                sa_bcast(sc, ws.panel_b.ptr(), U_alpha * sc.U_C, root_row, false);
            }
            if (sc.A_C > 0) {
                const size_t g_w = A_alpha * sc.A_C;
                if (sc.myrow == root_row) {
                    const size_t a0 = sc.row_cl_ao_off[sc.row_cluster_pos[alpha]];
                    for (int gi = 0; gi < n_g; ++gi) {
                        check(GPU_RUNTIME(Memcpy)(ws.panel_d.ptr() + size_t(gi) * g_w,
                                                  G_arr[gi]->ptr() + a0 * sc.A_C,
                                                  g_w * sizeof(double), gpu::device_to_device));
                    }
                }
                sa_bcast(sc, ws.panel_d.ptr(), size_t(n_g) * g_w, root_row, false);
            }
            c_horiz_base = ws.panel_a.ptr();
            w_base = ws.panel_b.ptr();
            g_base = ws.panel_d.ptr();
        }
        const double *gp0 = g_base;
        const double *gp1 = (n_g == 2) ? (g_base + A_alpha * sc.A_C) : nullptr;
        if (A_act_R == 0 || sc.A_C == 0 || sc.U_C == 0) {
            if (use_async) check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[slot], nullptr));
            continue;
        }

        // Map each index in 0..A_act_R-1 to its atom_i and global destination row in H_g
        std::vector<int> act_atom_i;
        std::vector<size_t> act_dst_row;
        act_atom_i.reserve(A_act_R);
        act_dst_row.reserve(A_act_R);
        for (size_t k = 0; k < active_ri.size(); ++k) {
            const int ca = sc.row_clusters[active_ri[k]];
            const auto &cl_i = sc.part.clusters[ca];
            for (int atom_i : cl_i.members) {
                const size_t p_i = sc.ao_sizes.at(atom_i);
                const size_t dst0 = d_offs[k] + sc.part.atom_ao_off.at(atom_i);
                for (size_t d = 0; d < p_i; ++d) {
                    act_atom_i.push_back(atom_i);
                    act_dst_row.push_back(dst0 + d);
                }
            }
        }

        const size_t n_c_all = sc.local_col_atoms.size();
        const size_t max_nu_tiles = (max_v_c + 15) / 16;
        const size_t max_s_tiles = (max_s_c + 7) / 8;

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
                1, sub_z_budget / std::max<size_t>(1, A_sub * sc.U_C * sizeof(double)));

            const double *Ga0 = gp0 + sub_ao_base * sc.A_C;
            const double *Ga1 = (n_g == 2) ? (gp1 + sub_ao_base * sc.A_C) : nullptr;

            for (size_t i_beg = 0; i_beg < A_act_R; i_beg += target_ichunk) {
                const size_t A_ichunk = std::min(target_ichunk, A_act_R - i_beg);
                std::vector<size_t> chunk_dst(act_dst_row.begin() + i_beg, act_dst_row.begin() + i_beg + A_ichunk);
                ws.u2.upload(chunk_dst);

                const size_t z_sub_words = A_sub * A_ichunk * sc.U_C;
                ws.scratch2.reserve(z_sub_words);

                bool any_active_in_chunk = false;
                for (size_t mi = m_beg; mi < m_end; ++mi) {
                    const int atom_a = cl_a.members[mi];
                    const size_t u_a = sc.aux_sizes.at(atom_a);
                    const size_t p_a = sc.ao_sizes.at(atom_a);
                    const size_t a_ao_rel = sc.part.atom_ao_off.at(atom_a) - sub_ao_base;
                    const size_t a_aux = sc.part.atom_aux_off.at(atom_a);
                    const size_t a_fused = sc.part.atom_fused_off.at(atom_a);
                    const double *Wa = w_base + a_aux * sc.U_C;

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
                    double *Z_dst = ws.scratch2.ptr() + a_ao_rel * A_ichunk * sc.U_C;
                    if (A_act_sub == 0) {
                        check(GPU_RUNTIME(Memset)(Z_dst, 0, p_a * A_ichunk * sc.U_C * sizeof(double)));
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
                        rm_gemm(sc.blas_ctx.handle(), true, false, p_a * A_ichunk, sc.U_C, u_a,
                                1.0, ws.panel_c.ptr(), p_a * A_ichunk, Wa, sc.U_C,
                                0.0, Z_dst, sc.U_C);
                    } else {
                        check(GPU_RUNTIME(Memset)(Z_dst, 0, p_a * A_ichunk * sc.U_C * sizeof(double)));
                        ws.u1.upload(i_src_col);
                        ws.u3.upload(i_rel_dst);
                        GPU_LAUNCH(sa_gather_cols, grid1d(ca_rows * A_act_sub), 256, 0, 0,
                                   c_horiz_base + a_fused * A_act_R, ca_rows, A_act_R,
                                   ws.u1.ptr(), A_act_sub, ws.panel_c.ptr());
                        const size_t pa_i = p_a * A_act_sub;
                        ws.scratch1.reserve(pa_i * sc.U_C);
                        rm_gemm(sc.blas_ctx.handle(), true, false, pa_i, sc.U_C, u_a,
                                1.0, ws.panel_c.ptr(), pa_i, Wa, sc.U_C,
                                0.0, ws.scratch1.ptr(), sc.U_C);
                        dim3 sblocks(grid1d(sc.U_C), static_cast<unsigned int>(std::min<size_t>(pa_i, 65535u)));
                        GPU_LAUNCH(sa_scatter_z_rows, sblocks, 256, 0, 0,
                                   ws.scratch1.ptr(), ws.scratch2.ptr(), ws.u3.ptr(),
                                   a_ao_rel, p_a, A_act_sub, A_ichunk, sc.U_C);
                    }
                    if (ws.sub_audit) {
                        check(GPU_RUNTIME(DeviceSynchronize)());
                        ws.ms_lp_11a += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tlp0).count();
                    }
                }

                if (!any_active_in_chunk) continue;

                // Step 11-b: batched GEMM over column atoms.
                auto tlp1 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
                if (paired22 && A_sub == 88 && A_ichunk <= 2147483647u / sc.U_C) {
                    // Z[p,i,nu] is a strided p x v_c matrix at fixed i.
                    // Multiply its transpose by each sign of G and add
                    // straight to H[i,c]. The row map is injective and
                    // atom blocks and signs have disjoint destinations.
                    ++direct_chunks;
                    size_t queued = 0;
                    for (size_t c = 0; c < n_c_all; ++c) {
                        for (size_t i = 0; i < A_ichunk; ++i) {
                            const auto *z = ws.scratch2.ptr() + i * sc.U_C + sc.col_atom_aux_off[c];
                            const size_t off = chunk_dst[i] * sc.F_C + sc.col_atom_fused_off[c];
                            for (int gi = 0; gi < n_g; ++gi)
                                ws.bg.push(true, false, sc.col_atom_aux[c], 22, A_sub,
                                           z, A_ichunk * sc.U_C,
                                           (gi ? Ga1 : Ga0) + sc.col_atom_ao_off[c], sc.A_C,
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
                    while (c_beg < n_c_all) {
                        std::vector<LpColDesc> descs;
                        size_t z_words = 0, g_words = 0, c_words = 0;
                        size_t max_z_elem = 0, max_g_elem = 0, max_h_elem = 0;
                        size_t c_end = c_beg;
                        while (c_end < n_c_all) {
                            const int vc = sc.col_atom_aux[c_end];
                            const int sc_ao = sc.col_atom_ao[c_end];
                            const size_t dz = A_sub * A_ichunk * size_t(vc);
                            const size_t dg = A_sub * size_t(n_g) * size_t(sc_ao);
                            const size_t dc = A_ichunk * size_t(vc) * size_t(n_g) * size_t(sc_ao);
                            if (c_end > c_beg && (c_words + dc) * sizeof(double) > max_c_chunk_bytes) break;
                            descs.push_back({z_words, g_words, c_words,
                                             sc.col_atom_aux_off[c_end], sc.col_atom_ao_off[c_end],
                                             sc.col_atom_fused_off[c_end], vc, sc_ao});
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
                                   ws.scratch2.ptr(), A_sub, A_ichunk, sc.U_C,
                                   ws.lp_descs.ptr(), n_c_chunk, ws.scratch3.ptr());

                        dim3 gb(grid1d(max_g_elem), static_cast<unsigned int>(std::min<size_t>(n_c_chunk, 65535u)));
                        GPU_LAUNCH(sa_pack_lp_g, gb, 256, 0, 0,
                                   Ga0, Ga1, n_g, A_sub, sc.A_C,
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
                                   ws.u2.ptr(), A_ichunk, sc.F_C,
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
        if (use_async) check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[slot], nullptr));
    }
    if (use_async) check(GPU_RUNTIME(StreamSynchronize)(ws.async.comm_stream));
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_LP_DIRECT signs=%d chunks=%zu\n", n_g, direct_chunks);
}

// CWCG HC: Sigma[:, active_C] += H[:, kappa] * C_fwd[kappa, active_C]
// Fused n_g packed H_panel broadcast + single (n_g * A_R) x F_k GEMM + double-buffered async comm_stream overlap.
// With p x p cyclic ownership, HC holds H[r,k] and C_rev[b,k] on
// process column k. C^T T holds T[k,c] and C_fwd[k,b] on process row k.
// Broadcast only C within that line. Each rank accumulates p partial
// Sigma blocks and exchanges them across the perpendicular line.
inline bool can_keep_local_k(const SuperAtomCoefficients &sc, int n_g) {
    const int p = sc.nr;
    if (n_g != 2 || p != sc.nc || p < 2 || (p & (p - 1)) != 0 || !sa_use_async_comm(sc)) return false;
    // Use replicated cluster metadata only. Equal AO totals allow matched
    // pair exchanges. Bound the partial sums by the retired second H slot.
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
    if (!ao[0] || ao[0] > max_f / p) return false;
    for (int i = 0; i < p; ++i)
        if (ao[i] != ao[0] || work[i] > 1.2 * total / p) return false;
    return true;
}

__global__ void sa_add_sigma_pair(const double *pair, double *pos, double *neg, size_t words) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += size_t(gridDim.x) * blockDim.x) {
        pos[i] += pair[i];
        neg[i] += pair[words + i];
    }
}

template <bool CT, class Prepare>
inline void contract_local_k(const SuperAtomCoefficients &sc, Buffer<double> *const *sigma,
                             Workspace &ws, Prepare prepare) {
    const int p = sc.nr;
    const int me = CT ? sc.myrow : sc.mycol;
    const int line = CT ? sc.mycol : sc.myrow;
    const size_t a = sc.A_R, words = a * a;
    const auto &coeff = CT ? sc.c_fwd_data : sc.c_rev_data;
    const auto &offset = CT ? sc.c_fwd_off : sc.c_rev_off;
    const auto &ks = CT ? sc.row_clusters : sc.col_clusters;
    struct Step {
        int k, root;
        size_t f, width = 0, start = 0, max_pack = 0;
        std::vector<size_t> src, dst, count;
    };
    std::vector<Step> steps;
    std::vector<size_t> pack;
    size_t max_c = 0, max_panel = 0, max_out = 0;
    for (int k : ks) {
        if (!sc.c_any_with_row[k]) continue;
        const size_t f = sc.part.clusters[k].fused_total;
        max_panel = std::max(max_panel, 2 * a * f);
        for (int root = 0; root < p; ++root) {
            Step s{};
            s.k = k;
            s.f = f;
            s.root = root;
            s.start = pack.size();
            size_t dst = 0;
            for (int b = root; b < sc.num_clusters(); b += p) {
                const size_t n = sc.part.clusters[b].ao_total;
                if (sc.c_has(k, b) && n) {
                    if (line == root) {
                        const size_t row = (CT ? k : b) / p, col = (CT ? b : k) / p;
                        pack.push_back(offset[row * sc.col_clusters.size() + col]);
                    }
                    s.src.push_back(s.width);
                    s.dst.push_back(dst);
                    s.count.push_back(n);
                    s.max_pack = std::max(s.max_pack, f * n);
                    s.width += n;
                }
                dst += n;
            }
            if (!s.width) continue;
            max_c = std::max(max_c, f * s.width);
            max_out = std::max(max_out, (CT ? a : 2 * a) * s.width);
            steps.push_back(std::move(s));
        }
    }

    auto &async = ws.async;
    async.ensure_init();
    auto &panel = async.db_a[0];
    auto &sums = async.db_a[1];
    panel.reserve(std::max(max_panel, 2 * words));
    sums.reserve(2 * words * p);
    check(GPU_RUNTIME(Memset)(sums.ptr(), 0, 2 * words * p * sizeof(double)));
    ws.gemm_out.reserve(max_out);
    if (!steps.empty()) {
        AsyncStreamGuard guard(async, true);
        const auto stream = async.comm_stream;
        async.pack_src_all.upload(pack);
        std::vector<size_t> dest, widths;
        for (const auto &s : steps) if (line == s.root) {
            dest.insert(dest.end(), s.src.begin(), s.src.end());
            widths.insert(widths.end(), s.count.begin(), s.count.end());
        }
        async.pack_dst_all.upload(dest);
        async.pack_words_all.upload(widths);
        for (int i = 0; i < 2; ++i) {
            async.db_b[i].reserve(max_c);
            check(GPU_RUNTIME(EventRecord)(async.slot_free[i], nullptr));
        }
        auto enqueue = [&](size_t i) {
            const auto &s = steps[i];
            const int slot = int(i % 2);
            auto *c = async.db_b[slot].ptr();
            check(GPU_RUNTIME(StreamWaitEvent)(stream, async.slot_free[slot], 0));
            if (line == s.root) {
                dim3 grid(grid1d(s.max_pack), static_cast<unsigned>(std::min<size_t>(s.count.size(), 65535)));
                GPU_LAUNCH(sa_pack_blocks_horiz, grid, 256, 0, stream, coeff.ptr(),
                           async.pack_src_all.ptr() + s.start, async.pack_dst_all.ptr() + s.start,
                           async.pack_words_all.ptr() + s.start, s.count.size(), s.f, s.width, c);
            }
            sa_bcast_stream(sc, c, s.f * s.width, s.root, CT, stream);
            check(GPU_RUNTIME(EventRecord)(async.bcast_done[slot], stream));
        };
        enqueue(0);
        for (size_t i = 0; i < steps.size(); ++i) {
            if (i + 1 < steps.size()) enqueue(i + 1);
            const auto &s = steps[i];
            const int slot = int(i % 2);
            if (!i || s.k != steps[i - 1].k) prepare(s.k, panel);
            check(GPU_RUNTIME(StreamWaitEvent)(nullptr, async.bcast_done[slot], 0));
            const auto *c = async.db_b[slot].ptr();
            auto *out = ws.gemm_out.ptr();
            auto *sum = sums.ptr() + s.root * 2 * words;
            if (CT) {
                for (int g = 0; g < 2; ++g) {
                    rm_gemm(sc.blas_ctx.handle(), true, false, s.width, a, s.f, 1.0, c, s.width,
                            panel.ptr() + g * s.f * a, a, 0.0, out, a);
                    launch_scatter_add_rows(out, sum + g * words, s.src, s.dst, s.count, a,
                                            ws.u1, ws.u2, ws.u3);
                }
            } else {
                rm_gemm(sc.blas_ctx.handle(), false, false, 2 * a, s.width, s.f, 1.0,
                        panel.ptr(), s.f, c, s.width, 0.0, out, s.width);
                launch_scatter_add_cols(out, sum, s.src, s.dst, s.count, 2 * a, s.width, a,
                                        ws.u1, ws.u2, ws.u3);
            }
            check(GPU_RUNTIME(EventRecord)(async.slot_free[slot], nullptr));
        }
    }

    // The guard restored the default stream. XOR pairs are disjoint at
    // each step. Reuse the now idle H/T panel as the receive buffer.
    for (int mask = 0; mask < p; ++mask) {
        const int peer = me ^ mask;
        const double *pair = sums.ptr() + peer * 2 * words;
        if (mask) {
            exchange_panel(CT ? peer * p + line : line * p + peer, pair, panel.ptr(), 2 * words);
            pair = panel.ptr();
        }
        GPU_LAUNCH(sa_add_sigma_pair, grid1d(words), 256, 0, 0, pair, sigma[0]->ptr(), sigma[1]->ptr(), words);
    }
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_LOCAL_K phase=%s row=%d col=%d panels=%zu peers=%d bytes_per_peer=%zu\n",
                     CT ? "CT" : "HC", sc.myrow, sc.mycol, steps.size(), p - 1, 2 * words * sizeof(double));
}

inline void run_cwcg_hc(const SuperAtomCoefficients &sc, int n_g,
                        const Buffer<double> *const H_arr[2],
                        Buffer<double> *const Sigma_arr[2], Workspace &ws) {
    if (ws.local_k) {
        contract_local_k<false>(sc, Sigma_arr, ws, [&](int k, Buffer<double> &panel) {
            const size_t f = sc.part.clusters[k].fused_total;
            const size_t start = sc.col_cl_fused_off[sc.col_cluster_pos[k]];
            for (int g = 0; g < n_g; ++g)
                launch_copy_col_slice(H_arr[g]->ptr(), sc.A_R, sc.F_C, start, f,
                                      panel.ptr() + g * sc.A_R * f);
        });
        return;
    }
    const int M = sc.num_clusters();
    const size_t ncc = sc.col_clusters.size();
    const bool use_async = sa_use_async_comm(sc) && sc.c_on_device;

    struct HcPlan {
        int kappa = 0;
        size_t F_k = 0, A_act_C = 0;
        size_t pack_beg = 0, pack_cnt = 0, pack_max_w = 0;
        std::vector<size_t> s_offs, d_offs, counts;
    };
    std::vector<HcPlan> plans;
    plans.reserve(M);
    std::vector<size_t> all_src, all_dst_col, all_cnt;
    size_t max_h_words = 0, max_c_words = 0;

    for (int kappa = 0; kappa < M; ++kappa) {
        if (!sc.c_any_with_row[kappa]) continue;
        HcPlan sp;
        sp.kappa = kappa;
        sp.F_k = sc.part.clusters[kappa].fused_total;
        const int root_row = kappa % sc.nr;
        const int ri_k = sc.row_cluster_pos[kappa];
        sp.pack_beg = all_src.size();
        for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
            const int cb = sc.col_clusters[ci];
            if (!sc.c_has(kappa, cb)) continue;
            const size_t A_b = sc.part.clusters[cb].ao_total;
            sp.s_offs.push_back(sp.A_act_C);
            sp.d_offs.push_back(sc.col_cl_ao_off[ci]);
            sp.counts.push_back(A_b);
            if (sc.myrow == root_row) {
                all_src.push_back(sc.c_fwd_off[size_t(ri_k) * ncc + ci]);
                all_dst_col.push_back(sp.A_act_C);
                all_cnt.push_back(A_b);
                sp.pack_max_w = std::max(sp.pack_max_w, sp.F_k * A_b);
            }
            sp.A_act_C += A_b;
        }
        sp.pack_cnt = all_src.size() - sp.pack_beg;
        if (sp.A_act_C > 0) max_c_words = std::max(max_c_words, sp.F_k * sp.A_act_C);
        if (sc.A_R > 0) max_h_words = std::max(max_h_words, size_t(n_g) * sc.A_R * sp.F_k);
        plans.push_back(std::move(sp));
    }
    if (plans.empty()) return;

    AsyncStreamGuard async_stream_guard(ws.async, use_async);
    if (use_async) {
        ws.async.ensure_init();
        ws.async.db_a[0].reserve(max_h_words);
        ws.async.db_a[1].reserve(max_h_words);
        ws.async.db_b[0].reserve(max_c_words);
        ws.async.db_b[1].reserve(max_c_words);
        if (!all_src.empty()) {
            ws.async.pack_src_all.upload(all_src);
            ws.async.pack_dst_all.upload(all_dst_col);
            ws.async.pack_words_all.upload(all_cnt);
        }
        // Ensure H_arr produced on default stream is visible to comm_stream before launching copies.
        check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[0], nullptr));
        check(GPU_RUNTIME(StreamWaitEvent)(ws.async.comm_stream, ws.async.slot_free[0], 0));

        auto launch_comm = [&](size_t pi, int slot) {
            const auto &sp = plans[pi];
            if (pi >= 2) check(GPU_RUNTIME(StreamWaitEvent)(ws.async.comm_stream, ws.async.slot_free[slot], 0));
            const int root_row = sp.kappa % sc.nr;
            const int root_col = sp.kappa % sc.nc;
            if (sp.A_act_C > 0) {
                if (sc.myrow == root_row && sp.pack_cnt > 0) {
                    dim3 blocks(grid1d(sp.pack_max_w),
                                static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                    GPU_LAUNCH(sa_pack_blocks_horiz, blocks, 256, 0, ws.async.comm_stream,
                               sc.c_fwd_data.ptr(),
                               ws.async.pack_src_all.ptr() + sp.pack_beg,
                               ws.async.pack_dst_all.ptr() + sp.pack_beg,
                               ws.async.pack_words_all.ptr() + sp.pack_beg,
                               sp.pack_cnt, sp.F_k, sp.A_act_C, ws.async.db_b[slot].ptr());
                }
                sa_bcast_stream(sc, ws.async.db_b[slot].ptr(), sp.F_k * sp.A_act_C, root_row, false, ws.async.comm_stream);
            }
            if (sc.A_R > 0) {
                const size_t h_one = sc.A_R * sp.F_k;
                if (sc.mycol == root_col) {
                    const size_t f0 = sc.col_cl_fused_off[sc.col_cluster_pos[sp.kappa]];
                    for (int gi = 0; gi < n_g; ++gi) {
                        launch_copy_col_slice(H_arr[gi]->ptr(), sc.A_R, sc.F_C, f0, sp.F_k,
                                              ws.async.db_a[slot].ptr() + size_t(gi) * h_one, ws.async.comm_stream);
                    }
                }
                sa_bcast_stream(sc, ws.async.db_a[slot].ptr(), size_t(n_g) * h_one, root_col, true, ws.async.comm_stream);
            }
            check(GPU_RUNTIME(EventRecord)(ws.async.bcast_done[slot], ws.async.comm_stream));
        };

        launch_comm(0, 0);
        for (size_t pi = 0; pi < plans.size(); ++pi) {
            const int slot = static_cast<int>(pi & 1);
            if (pi + 1 < plans.size()) launch_comm(pi + 1, slot ^ 1);
            const auto &sp = plans[pi];
            check(GPU_RUNTIME(StreamWaitEvent)(nullptr, ws.async.bcast_done[slot], 0));
            if (sc.A_R > 0 && sp.A_act_C > 0) {
                const size_t m_tot = size_t(n_g) * sc.A_R;
                ws.gemm_out.reserve(m_tot * sp.A_act_C);
                rm_gemm(sc.blas_ctx.handle(), false, false, m_tot, sp.A_act_C, sp.F_k,
                        1.0, ws.async.db_a[slot].ptr(), sp.F_k, ws.async.db_b[slot].ptr(), sp.A_act_C,
                        0.0, ws.gemm_out.ptr(), sp.A_act_C);
                for (int gi = 0; gi < n_g; ++gi) {
                    launch_scatter_add_cols(ws.gemm_out.ptr() + size_t(gi) * sc.A_R * sp.A_act_C,
                                            Sigma_arr[gi]->ptr(),
                                            sp.s_offs, sp.d_offs, sp.counts, sc.A_R, sp.A_act_C, sc.A_C,
                                            ws.u1, ws.u2, ws.u3);
                }
            }
            check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[slot], nullptr));
        }
        check(GPU_RUNTIME(StreamSynchronize)(ws.async.comm_stream));
        return;
    }

    std::vector<size_t> s_offs, d_offs, counts;
    for (int kappa = 0; kappa < M; ++kappa) {
        if (!sc.c_any_with_row[kappa]) continue;
        const size_t F_k = sc.part.clusters[kappa].fused_total;
        const size_t A_act_C = bcast_c_fwd_horiz(sc, kappa, ws, s_offs, d_offs, counts);
        if (sc.A_R > 0) {
            const int root_col = kappa % sc.nc;
            const size_t h_one = sc.A_R * F_k;
            ws.panel_a.reserve(size_t(n_g) * h_one);
            if (sc.mycol == root_col) {
                const size_t f0 = sc.col_cl_fused_off[sc.col_cluster_pos[kappa]];
                for (int gi = 0; gi < n_g; ++gi) {
                    launch_copy_col_slice(H_arr[gi]->ptr(), sc.A_R, sc.F_C, f0, F_k,
                                          ws.panel_a.ptr() + size_t(gi) * h_one);
                }
            }
            sa_bcast(sc, ws.panel_a.ptr(), size_t(n_g) * h_one, root_col, true);
            if (A_act_C > 0) {
                const size_t m_tot = size_t(n_g) * sc.A_R;
                ws.gemm_out.reserve(m_tot * A_act_C);
                rm_gemm(sc.blas_ctx.handle(), false, false, m_tot, A_act_C, F_k,
                        1.0, ws.panel_a.ptr(), F_k, ws.panel_b.ptr(), A_act_C,
                        0.0, ws.gemm_out.ptr(), A_act_C);
                for (int gi = 0; gi < n_g; ++gi) {
                    launch_scatter_add_cols(ws.gemm_out.ptr() + size_t(gi) * sc.A_R * A_act_C,
                                            Sigma_arr[gi]->ptr(),
                                            s_offs, d_offs, counts, sc.A_R, A_act_C, sc.A_C,
                                            ws.u1, ws.u2, ws.u3);
                }
            }
        }
    }
}

// Low-memory path: compute RightPartner per cluster kappa directly into H_panel(A_R x F_kappa) and contract with C_fwd[kappa, active_C]
inline void run_cwcg_right_partner_hc_direct(const SuperAtomCoefficients &sc, const Buffer<double> &W,
                                             int n_g, const Buffer<double> *const X_arr[2],
                                             Buffer<double> *const Sigma_arr[2], Workspace &ws) {
    const int M = sc.num_clusters();
    std::vector<size_t> s_offs, d_offs, counts;
    for (int kappa = 0; kappa < M; ++kappa) {
        if (!sc.c_any_with_row[kappa]) continue;
        const size_t F_k = sc.part.clusters[kappa].fused_total;
        const size_t A_act_C = bcast_c_fwd_horiz(sc, kappa, ws, s_offs, d_offs, counts);
        if (sc.A_R > 0) {
            const int root_col = kappa % sc.nc;
            ws.panel_a.reserve(sc.A_R * F_k);
            for (int gi = 0; gi < n_g; ++gi) {
                if (sc.mycol == root_col) {
                    const size_t ci = sc.col_cluster_pos[kappa];
                    run_cwcg_right_partner(sc, W, *X_arr[gi], ws.panel_a, F_k, ci, ci + 1,
                                           sc.col_cl_fused_off[ci], false, ws);
                }
                sa_bcast(sc, ws.panel_a.ptr(), sc.A_R * F_k, root_col, true);
                if (A_act_C > 0) {
                    ws.gemm_out.reserve(sc.A_R * A_act_C);
                    rm_gemm(sc.blas_ctx.handle(), false, false, sc.A_R, A_act_C, F_k,
                            1.0, ws.panel_a.ptr(), F_k, ws.panel_b.ptr(), A_act_C,
                            0.0, ws.gemm_out.ptr(), A_act_C);
                    launch_scatter_add_cols(ws.gemm_out.ptr(), Sigma_arr[gi]->ptr(),
                                            s_offs, d_offs, counts, sc.A_R, A_act_C, sc.A_C,
                                            ws.u1, ws.u2, ws.u3);
                }
            }
        }
    }
}

// CWCG weight_y + CT: streams T_panel(F_kappa x A_C) one row-cluster kappa at a time (zero full T allocation!)
inline void prepare_weighted_y(const SuperAtomCoefficients &sc, const Buffer<double> &W,
                               int n_g, const Buffer<double> *const *Y_arr, int kappa,
                               Buffer<double> &t_panel, Workspace &ws) {
    const auto &cl_k = sc.part.clusters[kappa];
    const size_t t_words = cl_k.fused_total * sc.A_C;
    const size_t ri_k = sc.row_cluster_pos[kappa];
    const size_t base_r_fused = sc.row_cl_fused_off[ri_k];
    std::vector<size_t> r_indices;
    for (int atom_r : cl_k.members) r_indices.push_back(sc.row_atom_pos.at(atom_r));

    const size_t max_tile_bytes = 128ULL * 1024ULL * 1024ULL;
    const size_t n_c = sc.local_col_atoms.size();
    size_t c_beg = 0;
    while (c_beg < n_c) {
        std::vector<TileDesc> y_descs, t_descs;
        size_t y_words = 0, tmp_words = 0;
        size_t c_end = c_beg;
        while (c_end < n_c) {
            size_t add_y = 0, add_t = 0;
            const size_t v = sc.col_atom_aux[c_end], sc_ao = sc.col_atom_ao[c_end];
            for (size_t rpos : r_indices) {
                add_y += v * sc_ao * sc.row_atom_ao[rpos];
                add_t += size_t(sc.row_atom_aux[rpos]) * sc_ao * sc.row_atom_ao[rpos];
            }
            if (c_end > c_beg && std::max(y_words + add_y, tmp_words + add_t) * sizeof(double) > max_tile_bytes)
                break;
            for (size_t rpos : r_indices) {
                const int u = sc.row_atom_aux[rpos], p = sc.row_atom_ao[rpos];
                const int vi = sc.col_atom_aux[c_end], si = sc.col_atom_ao[c_end];
                y_descs.push_back({y_words, sc.row_atom_ao_off[rpos], sc.col_atom_fused_off[c_end], vi, p, si});
                t_descs.push_back({tmp_words, sc.row_atom_fused_off[rpos] - base_r_fused, sc.col_atom_ao_off[c_end], u, p, si});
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
            for (size_t cpos = c_beg; cpos < c_end; ++cpos) {
                const size_t v = sc.col_atom_aux[cpos], sc_ao = sc.col_atom_ao[cpos];
                for (size_t rpos : r_indices) {
                    const size_t u = sc.row_atom_aux[rpos], p = sc.row_atom_ao[rpos];
                    const double *W_ptr = W.ptr() + sc.row_atom_aux_off[rpos] * sc.U_C + sc.col_atom_aux_off[cpos];
                    ws.bg.push(false, false, u, sc_ao * p, v,
                               W_ptr, sc.U_C, ws.scratch1.ptr() + y_descs[idx].tile_off, sc_ao * p,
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
                           t_panel.ptr() + size_t(gi) * t_words, sc.A_C);
            } else {
                GPU_LAUNCH(sa_scatter_weight_y_t, b2, 256, 0, 0,
                           ws.scratch2.ptr(), ws.tile_descs.ptr(), t_descs.size(),
                           t_panel.ptr() + size_t(gi) * t_words, sc.A_C);
            }
        }
        c_beg = c_end;
    }
}

inline void run_cwcg_weight_y_ct_multi(const SuperAtomCoefficients &sc, const Buffer<double> &W,
                                       int n_g, const Buffer<double> *const *Y_arr,
                                       Buffer<double> *const *Sigma_arr, Workspace &ws) {
    if (ws.local_k) {
        contract_local_k<true>(sc, Sigma_arr, ws, [&](int k, Buffer<double> &panel) {
            prepare_weighted_y(sc, W, n_g, Y_arr, k, panel, ws);
        });
        return;
    }
    const int M = sc.num_clusters();
    const bool overlap = sa_use_async_comm(sc) && sc.nc > 1;
    AsyncStreamGuard guard(ws.async, overlap);
    if (overlap) ws.async.ensure_init();

    // Reuse the idle HC and Y slots with the panel roles reversed. An
    // uneven grid may not have room. In that case keep the original
    // single-panel schedule. The collective order is identical on all ranks.
    bool pipeline = overlap;
    for (int k = 0; pipeline && k < M; ++k) {
        if (!sc.c_any_with_row[k]) continue;
        const size_t f = sc.part.clusters[k].fused_total;
        size_t rows = 0;
        for (int ca : sc.row_clusters)
            if (sc.c_has(k, ca)) rows += sc.part.clusters[ca].ao_total;
        for (int i = 0; i < 2; ++i)
            if (ws.async.db_a[i].capacity() < size_t(n_g) * f * sc.A_C ||
                ws.async.db_b[i].capacity() < f * rows) pipeline = false;
    }
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_CT_PIPELINE row=%d col=%d signs=%d slots=%d\n",
                     sc.myrow, sc.mycol, n_g, pipeline ? 2 : 1);

    struct Panel {
        Buffer<double> *c, *t;
        size_t rows = 0, fused = 0;
        std::vector<size_t> src, dst, counts;
    };
    Panel panels[2];
    for (int i = 0; i < 2; ++i) {
        panels[i].c = pipeline ? &ws.async.db_b[i] : &ws.panel_a;
        panels[i].t = pipeline ? &ws.async.db_a[i] : &ws.panel_b;
    }
    auto consume = [&](int slot) {
        const auto &p = panels[slot];
        if (overlap) check(GPU_RUNTIME(StreamWaitEvent)(nullptr, ws.async.bcast_done[slot], 0));
        if (!p.rows || !sc.A_C) return;
        ws.gemm_out.reserve(p.rows * sc.A_C);
        for (int gi = 0; gi < n_g; ++gi) {
            rm_gemm(sc.blas_ctx.handle(), true, false, p.rows, sc.A_C, p.fused,
                    1.0, p.c->ptr(), p.rows,
                    p.t->ptr() + size_t(gi) * p.fused * sc.A_C, sc.A_C,
                    0.0, ws.gemm_out.ptr(), sc.A_C);
            launch_scatter_add_rows(ws.gemm_out.ptr(), Sigma_arr[gi]->ptr(),
                                    p.src, p.dst, p.counts, sc.A_C, ws.u1, ws.u2, ws.u3);
        }
    };

    int pending = -1;
    for (int kappa = 0; kappa < M; ++kappa) {
        if (!sc.c_any_with_row[kappa]) continue;
        const auto &cl_k = sc.part.clusters[kappa];
        const size_t F_k = cl_k.fused_total;
        const int slot = pending == 0 ? 1 : 0;
        auto &p = panels[slot];
        p.fused = F_k;
        p.rows = bcast_c_rev_horiz(sc, kappa, ws, *p.c, p.src, p.dst, p.counts);
        auto &t_panel = *p.t;

        // Compute T_panel[0..n_g-1](F_k x A_C) on owner row and broadcast all n_g in ONE bcast!
        if (sc.A_C > 0) {
            const int root_row = kappa % sc.nr;
            const size_t t_words = F_k * sc.A_C;
            t_panel.reserve(size_t(n_g) * t_words);
            if (sc.myrow == root_row) {
                prepare_weighted_y(sc, W, n_g, Y_arr, kappa, t_panel, ws);
            }
            if (overlap) {
                check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[1], nullptr));
                check(GPU_RUNTIME(StreamWaitEvent)(ws.async.comm_stream, ws.async.slot_free[1], 0));
                sa_bcast_stream(sc, t_panel.ptr(), size_t(n_g) * t_words, root_row, false,
                                ws.async.comm_stream);
            } else {
                sa_bcast(sc, t_panel.ptr(), size_t(n_g) * t_words, root_row, false);
            }
        }

        // Both slot_free events are recorded on the compute stream
        // after its previous reads of this slot and the new local packs.
        // Queue both broadcasts before waiting for the previous panel.
        if (overlap)
            check(GPU_RUNTIME(EventRecord)(ws.async.bcast_done[slot], ws.async.comm_stream));
        if (pipeline) {
            if (pending >= 0) consume(pending);
            pending = slot;
        } else {
            consume(slot);
        }
    }
    if (pending >= 0) consume(pending);
}

inline void run_cwcg_weight_y_ct(const SuperAtomCoefficients &sc, const Buffer<double> &W,
                                 const Buffer<double> &Y, Buffer<double> &Sigma, Workspace &ws) {
    const Buffer<double> *Y_arr[1] = {&Y};
    Buffer<double> *S_arr[1] = {&Sigma};
    run_cwcg_weight_y_ct_multi(sc, W, 1, Y_arr, S_arr, ws);
}

// chi0_cross for col clusters in [cl_begin, cl_end) using Y_chunk(F_chunk x A_R)
inline void run_chi0_cross_chunk(const SuperAtomCoefficients &sc, const Buffer<double> &X,
                                 const Buffer<double> &Y_chunk, Buffer<double> &chi0,
                                 int cl_begin, int cl_end, size_t base_c_fused, Workspace &ws,
                                 bool upper_only = false) {
    if (sc.A_R == 0 || sc.A_C == 0) return;
    std::vector<size_t> c_indices;
    std::vector<int> c_clusters;
    for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
        const int cb = sc.col_clusters[ci];
        if (cb < cl_begin || cb >= cl_end) continue;
        for (int atom_c : sc.part.clusters[cb].members) {
            c_indices.push_back(sc.col_atom_pos.at(atom_c));
            c_clusters.push_back(cb);
        }
    }
    if (c_indices.empty()) return;

    const size_t max_tile_bytes = 128ULL * 1024ULL * 1024ULL;
    const size_t n_r = sc.local_row_atoms.size();
    std::vector<int> r_clusters(n_r, 0);
    if (upper_only) {
        for (size_t r = 0; r < n_r; ++r) r_clusters[r] = sc.part.atom_to_cluster.at(sc.local_row_atoms[r]);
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
            for (size_t ci = 0; ci < c_indices.size(); ++ci) {
                if (upper_only && ca > c_clusters[ci]) continue;
                const size_t cpos = c_indices[ci];
                add_x += u * p * sc.col_atom_ao[cpos];
                add_y += size_t(sc.col_atom_aux[cpos]) * p * sc.col_atom_ao[cpos];
            }
            if (r_end > r_beg && std::max(x_words + add_x, y_words + add_y) * sizeof(double) > max_tile_bytes)
                break;
            for (size_t ci = 0; ci < c_indices.size(); ++ci) {
                if (upper_only && ca > c_clusters[ci]) continue;
                const size_t cpos = c_indices[ci];
                const int ui = sc.row_atom_aux[r_end], pi = sc.row_atom_ao[r_end];
                const int vi = sc.col_atom_aux[cpos], si = sc.col_atom_ao[cpos];
                x_descs.push_back({x_words, sc.row_atom_fused_off[r_end], sc.col_atom_ao_off[cpos], ui, pi, si});
                y_descs.push_back({y_words, sc.row_atom_ao_off[r_end], sc.col_atom_fused_off[cpos] - base_c_fused, vi, pi, si});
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
        GPU_LAUNCH(sa_pack_x_tiles, b1, 256, 0, 0, X.ptr(), sc.A_C, ws.tile_descs.ptr(), x_descs.size(), ws.scratch1.ptr());

        ws.tile_descs.upload(y_descs);
        size_t max_yw = 0;
        for (const auto &d : y_descs) max_yw = std::max(max_yw, size_t(d.d0) * d.d1 * d.d2);
        dim3 b2(grid1d(max_yw), static_cast<unsigned int>(std::min<size_t>(y_descs.size(), 65535u)));
        GPU_LAUNCH(sa_pack_y_tiles, b2, 256, 0, 0,
                   Y_chunk.ptr(), sc.A_R, ws.tile_descs.ptr(), y_descs.size(), ws.scratch2.ptr(), 1);

        size_t idx = 0;
        for (size_t r = r_beg; r < r_end; ++r) {
            const size_t u = sc.row_atom_aux[r], p = sc.row_atom_ao[r];
            const int ca = r_clusters[r];
            for (size_t ci = 0; ci < c_indices.size(); ++ci) {
                if (upper_only && ca > c_clusters[ci]) continue;
                const size_t cpos = c_indices[ci];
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
inline void run_chi0_direct_multi(const SuperAtomCoefficients &sc, int n_g,
                                  const Buffer<double> *const *X_arr,
                                  const Buffer<double> *const *G_arr,
                                  Buffer<double> *const *chi0_arr, Workspace &ws,
                                  bool upper_only = false) {
    const bool rows22 = std::all_of(sc.row_atom_ao.begin(), sc.row_atom_ao.end(),
                                    [](int n) { return n == 22; });
    size_t full_panels = 0;
    const int M = sc.num_clusters();
    const size_t max_chunk_bytes = 256ULL * 1024ULL * 1024ULL;
    const size_t ncc = sc.col_clusters.size();
    const bool use_async = sa_use_async_comm(sc);

    struct ActiveColAtom {
        int atom_c;
        size_t cpos, v_c, s_c, c_ao_off, c_aux_off, c_fused_in_beta;
        std::vector<int> q_map;
    };

    struct DirectPlan {
        int kappa = 0;
        size_t A_k = 0, F_act = 0;
        size_t pack_beg = 0, pack_cnt = 0, pack_max_w = 0;
        std::vector<size_t> active_ci;
        std::vector<size_t> atom_panel_off;
    };
    std::vector<DirectPlan> plans;
    plans.reserve(M);
    std::vector<size_t> all_pack_src, all_pack_dst, all_pack_words;
    size_t max_x_words = 0, max_c_words = 0;

    for (int kappa = 0; kappa < M; ++kappa) {
        if (!sc.c_any_with_col[kappa]) continue;
        DirectPlan sp;
        sp.kappa = kappa;
        const auto &cl_k = sc.part.clusters[kappa];
        sp.A_k = cl_k.ao_total;
        const int root_row = kappa % sc.nr;
        const int ri_k = sc.row_cluster_pos[kappa];
        sp.atom_panel_off.assign(sc.local_col_atoms.size(), SIZE_MAX);
        sp.pack_beg = all_pack_src.size();

        for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
            const int cb = sc.col_clusters[ci];
            if (!sc.c_has(cb, kappa)) continue;
            const auto &cl_b = sc.part.clusters[cb];
            const size_t cl_src_base = (sc.myrow == root_row) ? sc.c_rev_off[size_t(ri_k) * ncc + ci] : 0;
            bool any_atom = false;
            for (int atom_c : cl_b.members) {
                bool has_b = false;
                for (int atom_b : cl_k.members) {
                    if (sc.part.atom_c_has(atom_c, atom_b)) { has_b = true; break; }
                }
                if (!has_b) continue;
                any_atom = true;
                const size_t cpos = sc.col_atom_pos.at(atom_c);
                const size_t c_fused_in_cl = sc.part.atom_fused_off.at(atom_c);
                const size_t F_atom = static_cast<size_t>(sc.col_atom_aux[cpos]) * static_cast<size_t>(sc.col_atom_ao[cpos]);
                sp.atom_panel_off[cpos] = sp.F_act * sp.A_k;
                if (sc.myrow == root_row) {
                    const size_t w = F_atom * sp.A_k;
                    all_pack_src.push_back(cl_src_base + c_fused_in_cl * sp.A_k);
                    all_pack_dst.push_back(sp.F_act * sp.A_k);
                    all_pack_words.push_back(w);
                    sp.pack_max_w = std::max(sp.pack_max_w, w);
                }
                sp.F_act += F_atom;
            }
            if (any_atom) sp.active_ci.push_back(ci);
        }
        sp.pack_cnt = all_pack_src.size() - sp.pack_beg;
        max_x_words = std::max(max_x_words, size_t(n_g) * sc.F_R * sp.A_k);
        max_c_words = std::max(max_c_words, sp.F_act * sp.A_k);
        plans.push_back(std::move(sp));
    }
    if (plans.empty()) return;

    AsyncStreamGuard async_stream_guard(ws.async, use_async);
    if (use_async) {
        ws.async.ensure_init();
        if (!all_pack_src.empty()) {
            ws.async.pack_src_all.upload(all_pack_src);
            ws.async.pack_dst_all.upload(all_pack_dst);
            ws.async.pack_words_all.upload(all_pack_words);
        }
        for (int s_idx = 0; s_idx < 2; ++s_idx) {
            ws.async.db_a[s_idx].reserve(max_x_words);
            ws.async.db_b[s_idx].reserve(max_c_words);
            check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[s_idx], nullptr));
        }
    } else {
        if (sc.c_on_device && !all_pack_src.empty()) {
            ws.async.pack_src_all.upload(all_pack_src);
            ws.async.pack_dst_all.upload(all_pack_dst);
            ws.async.pack_words_all.upload(all_pack_words);
        }
        ws.panel_a.reserve(max_x_words);
        ws.panel_b.reserve(max_c_words);
    }

    auto enqueue_cd = [&](size_t idx) {
        const auto &sp = plans[idx];
        const int slot = static_cast<int>(idx & 1);
        GpuStream cs = ws.async.comm_stream;
        check(GPU_RUNTIME(StreamWaitEvent)(cs, ws.async.slot_free[slot], 0));
        if (sc.F_R > 0) {
            const int root_col = sp.kappa % sc.nc;
            const size_t x_w = sc.F_R * sp.A_k;
            if (sc.mycol == root_col) {
                const size_t c0 = sc.col_cl_ao_off[sc.col_cluster_pos[sp.kappa]];
                for (int gi = 0; gi < n_g; ++gi) {
                    launch_copy_col_slice(X_arr[gi]->ptr(), sc.F_R, sc.A_C, c0, sp.A_k,
                                          ws.async.db_a[slot].ptr() + size_t(gi) * x_w, cs);
                }
            }
            sa_bcast_stream(sc, ws.async.db_a[slot].ptr(), size_t(n_g) * x_w, root_col, true, cs);
        }
        if (sp.F_act > 0) {
            const int root_row = sp.kappa % sc.nr;
            if (sc.myrow == root_row && sp.pack_cnt > 0) {
                dim3 blocks(grid1d(sp.pack_max_w),
                            static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, cs,
                           sc.c_rev_data.ptr(),
                           ws.async.pack_src_all.ptr() + sp.pack_beg,
                           ws.async.pack_dst_all.ptr() + sp.pack_beg,
                           ws.async.pack_words_all.ptr() + sp.pack_beg,
                           sp.pack_cnt, ws.async.db_b[slot].ptr());
            }
            sa_bcast_stream(sc, ws.async.db_b[slot].ptr(), sp.F_act * sp.A_k, root_row, false, cs);
        }
        check(GPU_RUNTIME(EventRecord)(ws.async.bcast_done[slot], cs));
    };

    if (use_async) enqueue_cd(0);

    for (size_t step = 0; step < plans.size(); ++step) {
        if (use_async && step + 1 < plans.size()) enqueue_cd(step + 1);
        const auto &sp = plans[step];
        const int kappa = sp.kappa;
        const auto &cl_k = sc.part.clusters[kappa];
        const size_t A_k = sp.A_k;
        const size_t F_act = sp.F_act;
        const auto &active_ci = sp.active_ci;
        const auto &atom_panel_off = sp.atom_panel_off;
        const int slot = static_cast<int>(step & 1);

        const double *x_base = nullptr;
        const double *c_base = nullptr;
        if (use_async) {
            check(GPU_RUNTIME(StreamWaitEvent)(nullptr, ws.async.bcast_done[slot], 0));
            x_base = ws.async.db_a[slot].ptr();
            c_base = ws.async.db_b[slot].ptr();
        } else {
            if (sc.F_R > 0) {
                const int root_col = kappa % sc.nc;
                const size_t x_w = sc.F_R * A_k;
                if (sc.mycol == root_col) {
                    const size_t c0 = sc.col_cl_ao_off[sc.col_cluster_pos[kappa]];
                    for (int gi = 0; gi < n_g; ++gi) {
                        launch_copy_col_slice(X_arr[gi]->ptr(), sc.F_R, sc.A_C, c0, A_k,
                                              ws.panel_a.ptr() + size_t(gi) * x_w);
                    }
                }
                sa_bcast(sc, ws.panel_a.ptr(), size_t(n_g) * x_w, root_col, true);
            }
            if (F_act > 0) {
                const int root_row = kappa % sc.nr;
                if (sc.myrow == root_row && sp.pack_cnt > 0) {
                    if (sc.c_on_device) {
                        dim3 blocks(grid1d(sp.pack_max_w),
                                    static_cast<unsigned int>(std::min<size_t>(sp.pack_cnt, 65535u)));
                        GPU_LAUNCH(sa_pack_blocks_vert, blocks, 256, 0, 0,
                                   sc.c_rev_data.ptr(),
                                   ws.async.pack_src_all.ptr() + sp.pack_beg,
                                   ws.async.pack_dst_all.ptr() + sp.pack_beg,
                                   ws.async.pack_words_all.ptr() + sp.pack_beg,
                                   sp.pack_cnt, ws.panel_b.ptr());
                    } else {
                        std::vector<double> hbuf(F_act * A_k);
                        for (size_t b = 0; b < sp.pack_cnt; ++b) {
                            std::copy_n(sc.c_rev_host.data() + all_pack_src[sp.pack_beg + b],
                                        all_pack_words[sp.pack_beg + b],
                                        hbuf.data() + all_pack_dst[sp.pack_beg + b]);
                        }
                        ws.panel_b.upload(hbuf);
                    }
                }
                sa_bcast(sc, ws.panel_b.ptr(), F_act * A_k, root_row, false);
            }
            x_base = ws.panel_a.ptr();
            c_base = ws.panel_b.ptr();
        }
        if (sc.F_R == 0 || F_act == 0) {
            if (use_async) check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[slot], nullptr));
            continue;
        }
        const size_t x_stride = sc.F_R * A_k;
        const size_t n_r = sc.local_row_atoms.size();
        for (size_t ai = 0; ai < active_ci.size(); ++ai) {
            const size_t ci = active_ci[ai];
            const int cb = sc.col_clusters[ci];
            const auto &cl_b = sc.part.clusters[cb];

            std::vector<ActiveColAtom> act_atoms;
            act_atoms.reserve(cl_b.members.size());
            for (int atom_c : cl_b.members) {
                std::vector<int> q_map;
                q_map.reserve(A_k);
                for (int atom_b : cl_k.members) {
                    if (!sc.part.atom_c_has(atom_c, atom_b)) continue;
                    const size_t q0 = sc.part.atom_ao_off.at(atom_b);
                    const size_t qb = sc.ao_sizes.at(atom_b);
                    for (size_t q = 0; q < qb; ++q) q_map.push_back(static_cast<int>(q0 + q));
                }
                if (q_map.empty()) continue;
                const size_t cpos = sc.col_atom_pos.at(atom_c);
                act_atoms.push_back(ActiveColAtom{
                    atom_c, cpos,
                    static_cast<size_t>(sc.col_atom_aux[cpos]),
                    static_cast<size_t>(sc.col_atom_ao[cpos]),
                    sc.col_atom_ao_off[cpos],
                    sc.col_atom_aux_off[cpos],
                    sc.part.atom_fused_off.at(atom_c),
                    std::move(q_map)
                });
            }

            size_t idx_a = 0;
            while (idx_a < act_atoms.size()) {
                if (act_atoms[idx_a].s_c > 128) {
                    const auto &at = act_atoms[idx_a++];
                    const size_t A_act = at.q_map.size();
                    const size_t K_dim = at.s_c * A_act;
                    ws.i1.upload(at.q_map);
                    ws.scratch2.reserve(K_dim * at.v_c);
                    const double *C_rev_c = c_base + atom_panel_off[at.cpos];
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

                const int batch_cb = upper_only ? sc.part.atom_to_cluster.at(act_atoms[b_beg].atom_c) : 0;
                while (b_end < act_atoms.size() && (b_end - b_beg) < 8) {
                    const auto &cand = act_atoms[b_end];
                    if (upper_only && sc.part.atom_to_cluster.at(cand.atom_c) != batch_cb) break;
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
                    const double *C_rev_c = c_base + atom_panel_off[at.cpos];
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
        }
        if (use_async) check(GPU_RUNTIME(EventRecord)(ws.async.slot_free[slot], nullptr));
    }
    if (use_async) check(GPU_RUNTIME(StreamSynchronize)(ws.async.comm_stream));
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_FULL_PANEL chi0=%zu\n", full_panels);
}

inline void run_chi0_direct(const SuperAtomCoefficients &sc, const Buffer<double> &X,
                            const Buffer<double> &gp, Buffer<double> &chi0, Workspace &ws,
                            bool upper_only = false) {
    const Buffer<double> *X_arr[1] = {&X};
    const Buffer<double> *G_arr[1] = {&gp};
    Buffer<double> *C_arr[1] = {&chi0};
    run_chi0_direct_multi(sc, 1, X_arr, G_arr, C_arr, ws, upper_only);
}

// Compute globally-synchronized col-cluster ranges for chunked Y so Y_chunk <= ~768 MiB per rank.
inline std::vector<std::pair<int, int>> build_y_chunk_ranges(const SuperAtomCoefficients &sc) {
    const int M = sc.num_clusters();
    std::vector<std::pair<int, int>> ranges;
    if (M == 0) return ranges;
    size_t max_A_R = 0;
    for (int r = 0; r < sc.nr; ++r) {
        size_t a_r = 0;
        for (int cid = r; cid < M; cid += sc.nr) a_r += sc.part.clusters[cid].ao_total;
        max_A_R = std::max(max_A_R, a_r);
    }
    const size_t max_y_bytes = 768ULL * 1024ULL * 1024ULL;
    const size_t max_F_chunk = std::max<size_t>(1, max_y_bytes / std::max<size_t>(1, max_A_R * sizeof(double)));

    int beg = 0;
    while (beg < M) {
        int end = beg;
        std::vector<size_t> col_f(sc.nc, 0);
        while (end < M) {
            const int c = end % sc.nc;
            const size_t next_f = col_f[c] + sc.part.clusters[end].fused_total;
            if (end > beg && next_f > max_F_chunk) break;
            col_f[c] = next_f;
            ++end;
        }
        ranges.emplace_back(beg, end);
        beg = end;
    }
    return ranges;
}

inline void contract_cwcg_impl(const Grid &grid, const Sizes &ao, const Sizes &aux,
                               const std::map<int, std::array<double, 3>> &positions,
                               const Map &c, const Map &w,
                               int n_g, const Map *const g_maps[2], Map *const sigma_maps[2],
                               int target_cluster_size, SuperAtomCache &cache) {
    const auto t0 = std::chrono::steady_clock::now();
    SuperAtomCoefficients &sc = ensure_cache(grid, ao, aux, positions, c, target_cluster_size, cache);
    const auto t_cache = std::chrono::steady_clock::now();

    Buffer<double> W_dev;
    Buffer<double> G_dev[2], Sigma_dev[2], X_dev[2];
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
    upload_matrix_2d(grid, sc, w, true, W_dev, local_w != 0);
    for (int gi = 0; gi < n_g; ++gi) {
        upload_matrix_2d(grid, sc, *g_maps[gi], false, G_dev[gi]);
        Sigma_dev[gi].reserve(sc.A_R * sc.A_C);
        if (sc.A_R * sc.A_C > 0)
            check(GPU_RUNTIME(Memset)(Sigma_dev[gi].ptr(), 0, sc.A_R * sc.A_C * sizeof(double)));
    }

    Workspace ws;
    ws.sub_audit = experiment_flag("GDLA_SUPERATOM_SUBTIMING");
    const Buffer<double> *X_ptrs[2] = {&X_dev[0], &X_dev[1]};
    Buffer<double> *X_mut_ptrs[2] = {&X_dev[0], &X_dev[1]};
    const Buffer<double> *G_ptrs[2] = {&G_dev[0], &G_dev[1]};
    Buffer<double> *S_ptrs[2] = {&Sigma_dev[0], &Sigma_dev[1]};

    // Decide collectively whether to split RightPartner+HC to keep peak VRAM low on large supercells.
    const size_t x_bytes = sc.F_R * sc.A_C * sizeof(double);
    int local_split = (x_bytes * size_t(n_g) >= 4500000000ULL) ? 1 : 0;
    int flags[2] = {local_split, !can_keep_local_k(sc, n_g)};
    MPI_Allreduce(MPI_IN_PLACE, flags, 2, MPI_INT, MPI_MAX, grid.comm());
    const bool split_h_right = flags[0] != 0;
    ws.local_k = !split_h_right && !flags[1];

    const size_t x_words = sc.F_R * sc.A_C;
    const size_t h_words = sc.A_R * sc.F_C;
    if (!split_h_right)
        for (int gi = 0; gi < n_g; ++gi)
            X_dev[gi].reserve(std::max(x_words, h_words));
    if (experiment_flag("GDLA_SUPERATOM_AUDIT"))
        std::fprintf(stderr, "GDLA_COMPACT_GW rank=%d signs=%d X=%zu H=%zu inplace=%d\n",
                     grid.rank(), n_g, x_bytes, h_words * sizeof(double), !split_h_right);

    const auto t_x0 = std::chrono::steady_clock::now();
    compute_x_multi(sc, n_g, G_ptrs, X_mut_ptrs, ws);
    // The large accumulation buffer is dead before term 22.
    ws.gemm_out.release();
    const auto t_x1 = std::chrono::steady_clock::now();

    run_cwcg_term22(sc, W_dev, n_g, X_ptrs, S_ptrs, ws);
    const auto t_22 = std::chrono::steady_clock::now();

    if (split_h_right) {
        run_cwcg_right_partner_hc_direct(sc, W_dev, n_g, X_ptrs, S_ptrs, ws);
        for (int gi = 0; gi < n_g; ++gi) X_dev[gi].release();
        Buffer<double> H_dev[2];
        for (int gi = 0; gi < n_g; ++gi) {
            H_dev[gi].reserve(sc.A_R * sc.F_C);
            if (sc.A_R * sc.F_C > 0)
                check(GPU_RUNTIME(Memset)(H_dev[gi].ptr(), 0, sc.A_R * sc.F_C * sizeof(double)));
        }
        Buffer<double> *H_ptrs[2] = {&H_dev[0], &H_dev[1]};
        const Buffer<double> *Hc_ptrs[2] = {&H_dev[0], &H_dev[1]};
        run_cwcg_left_partner(sc, W_dev, n_g, G_ptrs, H_ptrs, ws);
        run_cwcg_hc(sc, n_g, Hc_ptrs, S_ptrs, ws);
        for (int gi = 0; gi < n_g; ++gi) H_dev[gi].release();
    } else {
        Buffer<double> H_dev[2];
        auto trp0 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
        for (int gi = 0; gi < n_g; ++gi) {
            // All X readers in term 22 have finished enqueueing on the
            // compute stream. The communication stream joined at its exit.
            H_dev[gi].swap(X_dev[gi]);
            run_cwcg_right_partner(sc, W_dev, H_dev[gi], H_dev[gi], sc.F_C, 0,
                                   sc.col_clusters.size(), 0, false, ws);
        }
        if (ws.sub_audit) { check(GPU_RUNTIME(DeviceSynchronize)()); ws.ms_rp += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trp0).count(); }
        Buffer<double> *H_ptrs[2] = {&H_dev[0], &H_dev[1]};
        const Buffer<double> *Hc_ptrs[2] = {&H_dev[0], &H_dev[1]};
        run_cwcg_left_partner(sc, W_dev, n_g, G_ptrs, H_ptrs, ws);
        auto thc0 = ws.sub_audit ? (check(GPU_RUNTIME(DeviceSynchronize)()), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
        run_cwcg_hc(sc, n_g, Hc_ptrs, S_ptrs, ws);
        if (ws.sub_audit) { check(GPU_RUNTIME(DeviceSynchronize)()); ws.ms_hc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - thc0).count(); }
        for (int gi = 0; gi < n_g; ++gi) H_dev[gi].release();
    }
    // Do not carry the left-partner workspaces into the full Y build.
    ws.scratch1.release();
    ws.scratch2.release();
    ws.scratch3.release();
    ws.scratch4.release();
    ws.panel_c.release();
    for (auto &panel : ws.async.db_c) panel.release();
    const auto t_hc = std::chrono::steady_clock::now();

    // Y + weight_y + CT: fuse n_g when Y_dev[0..n_g-1] fits comfortably in VRAM (X & H already freed!)
    const int M = sc.num_clusters();
    const size_t y_total_bytes = size_t(n_g) * sc.F_C * sc.A_R * sizeof(double);
    int local_fuse_y = (n_g > 1 && y_total_bytes <= 6ULL * 1024ULL * 1024ULL * 1024ULL) ? 1 : 0;
    int fuse_y = 0;
    MPI_Allreduce(&local_fuse_y, &fuse_y, 1, MPI_INT, MPI_MIN, grid.comm());
    if (fuse_y) {
        Buffer<double> Y_dev[2];
        Buffer<double> *Y_mut[2] = {&Y_dev[0], &Y_dev[1]};
        const Buffer<double> *Y_const[2] = {&Y_dev[0], &Y_dev[1]};
        compute_y_chunk_multi(sc, n_g, G_ptrs, 0, M, sc.F_C, 0, Y_mut, ws);
        ws.gemm_out.release();
        run_cwcg_weight_y_ct_multi(sc, W_dev, n_g, Y_const, S_ptrs, ws);
        for (int gi = 0; gi < n_g; ++gi) Y_dev[gi].release();
    } else {
        for (int gi = 0; gi < n_g; ++gi) {
            Buffer<double> Y_dev;
            compute_y_chunk(sc, G_dev[gi], 0, M, sc.F_C, 0, Y_dev, ws);
            ws.gemm_out.release();
            run_cwcg_weight_y_ct(sc, W_dev, Y_dev, Sigma_dev[gi], ws);
            Y_dev.release();
        }
    }
    check(GPU_RUNTIME(DeviceSynchronize)());
    const auto t_ct = std::chrono::steady_clock::now();

    for (int gi = 0; gi < n_g; ++gi) {
        *sigma_maps[gi] = download_matrix_2d(grid, sc, Sigma_dev[gi], false);
    }
    const auto t_end = std::chrono::steady_clock::now();

    if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT")) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr,
                     "GDLA_SUPERATOM_CWCG ng=%d N=%zu M=%d g_req=%d g_eff=%d strat=%s "
                     "atom_dens=%.3f cl_dens=%.3f split=%d "
                     "cache=%.1fms X=%.1fms T22=%.1fms H+HC=%.1fms Y+CT=%.1fms total=%.1fms\n",
                     n_g, sc.n_atoms, M, target_cluster_size, sc.part.effective_size, sc.part.strategy.c_str(),
                     sc.part.atom_c_density, sc.part.cluster_c_density, split_h_right,
                     ms(t0, t_cache), ms(t_x0, t_x1), ms(t_x1, t_22), ms(t_22, t_hc), ms(t_hc, t_ct), ms(t0, t_end));
        if (ws.sub_audit) {
            std::fprintf(stderr, "  SUB_CWCG 22a=%.1fms 22b=%.1fms rp=%.1fms lp11a=%.1fms lp11b=%.1fms hc=%.1fms\n",
                         ws.ms_22a, ws.ms_22b, ws.ms_rp, ws.ms_lp_11a, ws.ms_lp_11b, ws.ms_hc);
        }
    }
}

} // namespace superatom_gpu

static Map chi0_superatom_impl(const Grid &grid, const Sizes &ao, const Sizes &aux,
                          const std::map<int, std::array<double, 3>> &positions,
                          const Map &c, const Map &positive, const Map &negative,
                          int target_cluster_size, SuperAtomCache &cache, bool local_upper) {
    detail::check_basis(grid, ao, aux);
    detail::check_field(grid, c, ao, aux, 'C');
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
            chi0_symmetric_g(grid, ao, positive, negative, chi0_coefficient_norm(grid, ao, aux, c));

        superatom_gpu::Workspace ws;
        ws.sub_audit = experiment_flag("GDLA_SUPERATOM_SUBTIMING");
        const auto y_ranges = superatom_gpu::build_y_chunk_ranges(sc);

        // v5a: Fuse Pass 1 (Gp, Gn) and Pass 2 (Gn, Gp) to halve all C broadcasts & C_comp_T!
        const size_t two_x_bytes = 2ULL * sc.F_R * sc.A_C * sizeof(double);
        int local_fuse_chi0 = (two_x_bytes <= 6ULL * 1024ULL * 1024ULL * 1024ULL) ? 1 : 0;
        int fuse_chi0 = 0;
        MPI_Allreduce(&local_fuse_chi0, &fuse_chi0, 1, MPI_INT, MPI_MIN, grid.comm());

        double ms_x = 0.0, ms_cross = 0.0, ms_direct = 0.0;
        if (fuse_chi0) {
            Buffer<double> X_dev[2], Y_chunk[2];
            const Buffer<double> *G_x[2] = {&Gn_dev, &Gp_dev};
            const Buffer<double> *G_y[2] = {&Gp_dev, &Gn_dev};
            Buffer<double> *X_mut[2] = {&X_dev[0], &X_dev[1]};
            const Buffer<double> *X_const[2] = {&X_dev[0], &X_dev[1]};
            Buffer<double> *Y_mut[2] = {&Y_chunk[0], &Y_chunk[1]};
            Buffer<double> *Chi_arr[2] = {&chi0_dev, &chi0_dev};

            const auto p0 = std::chrono::steady_clock::now();
            superatom_gpu::compute_x_multi(sc, 2, G_x, X_mut, ws);
            ws.gemm_out.release();
            const auto p1 = std::chrono::steady_clock::now();
            for (const auto &rg : y_ranges) {
                size_t F_chunk = 0, base_fused = SIZE_MAX;
                for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
                    const int cb = sc.col_clusters[ci];
                    if (cb >= rg.first && cb < rg.second) {
                        if (base_fused == SIZE_MAX) base_fused = sc.col_cl_fused_off[ci];
                        F_chunk += sc.part.clusters[cb].fused_total;
                    }
                }
                if (base_fused == SIZE_MAX) base_fused = 0;
                superatom_gpu::compute_y_chunk_multi(sc, 2, G_y, rg.first, rg.second, F_chunk, base_fused, Y_mut, ws);
                superatom_gpu::run_chi0_cross_chunk(sc, X_dev[0], Y_chunk[0], chi0_dev, rg.first, rg.second, base_fused, ws, upper_only);
                superatom_gpu::run_chi0_cross_chunk(sc, X_dev[1], Y_chunk[1], chi0_dev, rg.first, rg.second, base_fused, ws, upper_only);
            }
            Y_chunk[0].release();
            Y_chunk[1].release();
            const auto p2 = std::chrono::steady_clock::now();
            superatom_gpu::run_chi0_direct_multi(sc, 2, X_const, G_y, Chi_arr, ws, upper_only);
            const auto p3 = std::chrono::steady_clock::now();
            ms_x = std::chrono::duration<double, std::milli>(p1 - p0).count();
            ms_cross = std::chrono::duration<double, std::milli>(p2 - p1).count();
            ms_direct = std::chrono::duration<double, std::milli>(p3 - p2).count();
        } else {
            Buffer<double> X_dev, Y_chunk;
            auto run_pass = [&](const Buffer<double> &gp, const Buffer<double> &gn) {
                const auto p0 = std::chrono::steady_clock::now();
                superatom_gpu::compute_x(sc, gn, X_dev, ws);
                ws.gemm_out.release();
                const auto p1 = std::chrono::steady_clock::now();
                for (const auto &rg : y_ranges) {
                    size_t F_chunk = 0, base_fused = SIZE_MAX;
                    for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
                        const int cb = sc.col_clusters[ci];
                        if (cb >= rg.first && cb < rg.second) {
                            if (base_fused == SIZE_MAX) base_fused = sc.col_cl_fused_off[ci];
                            F_chunk += sc.part.clusters[cb].fused_total;
                        }
                    }
                    if (base_fused == SIZE_MAX) base_fused = 0;
                    superatom_gpu::compute_y_chunk(sc, gp, rg.first, rg.second, F_chunk, base_fused, Y_chunk, ws);
                    superatom_gpu::run_chi0_cross_chunk(sc, X_dev, Y_chunk, chi0_dev, rg.first, rg.second, base_fused, ws, upper_only);
                }
                Y_chunk.release();
                const auto p2 = std::chrono::steady_clock::now();
                superatom_gpu::run_chi0_direct(sc, X_dev, gp, chi0_dev, ws, upper_only);
                const auto p3 = std::chrono::steady_clock::now();
                ms_x += std::chrono::duration<double, std::milli>(p1 - p0).count();
                ms_cross += std::chrono::duration<double, std::milli>(p2 - p1).count();
                ms_direct += std::chrono::duration<double, std::milli>(p3 - p2).count();
            };
            run_pass(Gp_dev, Gn_dev);
            run_pass(Gn_dev, Gp_dev);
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
                         "atom_dens=%.3f cl_dens=%.3f y_chunks=%zu upper=%d "
                         "cache=%.1fms X=%.1fms Y+cross=%.1fms direct=%.1fms d2h=%.1fms total=%.1fms\n",
                         sc.n_atoms, sc.num_clusters(), target_cluster_size, sc.part.effective_size,
                         sc.part.strategy.c_str(), sc.part.atom_c_density, sc.part.cluster_c_density,
                         y_ranges.size(), int(upper_only), ms(t0, t_cache), ms_x, ms_cross, ms_direct, ms(t_comp, t_end), ms(t0, t_end));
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
    detail::check_field(grid, c, ao, aux, 'C');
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
        const auto y_ranges = superatom_gpu::build_y_chunk_ranges(sc);

        size_t max_f_chunk = 0;
        for (const auto &rg : y_ranges) {
            size_t fc = 0;
            for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
                const int cb = sc.col_clusters[ci];
                if (cb >= rg.first && cb < rg.second) fc += sc.part.clusters[cb].fused_total;
            }
            max_f_chunk = std::max(max_f_chunk, fc);
        }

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
            const double c_norm = chi0_coefficient_norm(grid, ao, aux, c);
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
            superatom_gpu::compute_x_multi(sc, n_g, G_x.data(), X_mut.data(), ws);
            const auto p1 = std::chrono::steady_clock::now();
            for (const auto &rg : y_ranges) {
                size_t F_chunk = 0, base_fused = SIZE_MAX;
                for (size_t ci = 0; ci < sc.col_clusters.size(); ++ci) {
                    const int cb = sc.col_clusters[ci];
                    if (cb >= rg.first && cb < rg.second) {
                        if (base_fused == SIZE_MAX) base_fused = sc.col_cl_fused_off[ci];
                        F_chunk += sc.part.clusters[cb].fused_total;
                    }
                }
                if (base_fused == SIZE_MAX) base_fused = 0;
                superatom_gpu::compute_y_chunk_multi(sc, n_g, G_y.data(), rg.first, rg.second, F_chunk, base_fused, Y_mut.data(), ws);
                for (int gi = 0; gi < n_g; ++gi) {
                    superatom_gpu::run_chi0_cross_chunk(sc, X_dev[gi], Y_chunk[gi], *Chi_arr[gi], rg.first, rg.second, base_fused, ws, upper_only);
                }
            }
            for (int gi = 0; gi < n_g; ++gi) Y_chunk[gi].release();
            const auto p2 = std::chrono::steady_clock::now();
            superatom_gpu::run_chi0_direct_multi(sc, n_g, X_const.data(), G_y.data(), Chi_arr.data(), ws, upper_only);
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

void contract_superatom_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                               const std::map<int, std::array<double, 3>> &positions,
                               const Map &c, const Map &w, const Map &g, Map &sigma,
                               int target_cluster_size, SuperAtomCache &cache) {
    detail::check_basis(grid, ao, aux);
    detail::check_field(grid, c, ao, aux, 'C');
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
    detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, g0, ao, aux, 'G');
    detail::check_field(grid, g1, ao, aux, 'G');
    DevicePanelScope collectives(grid);
    run_sweep(grid, "super-atom paired CWCG", [&] {
        const Map *g_maps[2] = {&g0, &g1};
        Map *s_maps[2] = {&sigma[0], &sigma[1]};
        superatom_gpu::contract_cwcg_impl(grid, ao, aux, positions, c, w, 2, g_maps, s_maps, target_cluster_size, cache);
    });
}

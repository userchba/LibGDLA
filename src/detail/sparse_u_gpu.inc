// Full-VRAM GPU-Direct (RCCL/NCCL) block-sparse U contraction engine for
// Gamma super-atom chi0 shrink (factor * U * chi0 * U^T) and Wc unfold (U^T * W_small * U).
// Included inside namespace gdla::contractions::detail::Pair2D in atom_pair_gpu.cpp.

namespace sparse_u_gpu {

using superatom_gpu::grid1d;
using superatom_gpu::safe_int;

// ---------- Device Kernels (single-source HIP + CUDA) ----------

// Gather arbitrary columns from col-major src(nrows x src_cols, ld=src_ld)
// into compact col-major dst(nrows x dst_cols, ld=nrows).
__global__ void su_gather_cols_cm(const double *src, size_t nrows, size_t src_ld,
                                  const int *col_idx, size_t dst_cols, double *dst) {
    const size_t total = nrows * dst_cols;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        const size_t r = idx % nrows;
        const size_t c = idx / nrows;
        dst[idx] = src[r + size_t(col_idx[c]) * src_ld];
    }
}

// Scatter-add col-major src(k x ncols, ld=k) into col-major dst(dst_ld x ncols, ld=dst_ld)
// using sorted target row indices row_idx[0..k-1].
__global__ void su_scatter_add_rows_cm(const double *src, size_t k, size_t ncols,
                                       const int *row_idx, double *dst, size_t dst_ld) {
    const size_t total = k * ncols;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        const size_t i = idx % k;
        const size_t c = idx / k;
        dst[size_t(row_idx[i]) + c * dst_ld] += src[idx];
    }
}

// Copy col-major src(nrows x ncols, ld=src_ld) to col-major dst(nrows x ncols, ld=dst_ld).
__global__ void su_copy_cm(const double *src, size_t nrows, size_t ncols, size_t src_ld,
                           double *dst, size_t dst_ld) {
    const size_t total = nrows * ncols;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        const size_t r = idx % nrows;
        const size_t c = idx / nrows;
        dst[r + c * dst_ld] = src[r + c * src_ld];
    }
}

struct BlockPackDesc {
    size_t buf_off;
    size_t mat_row;
    size_t mat_col;
    int rows;
    int cols;
};

// Pack row-major subblocks of src(ld=src_ld) into contiguous segments in dst.
__global__ void su_pack_rm_blocks(const double *src, size_t src_ld,
                                  const BlockPackDesc *descs, size_t n_descs,
                                  double *dst) {
    for (size_t b = blockIdx.y; b < n_descs; b += gridDim.y) {
        const BlockPackDesc d = descs[b];
        const size_t nr = static_cast<size_t>(d.rows);
        const size_t nc = static_cast<size_t>(d.cols);
        const size_t words = nr * nc;
        for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x; t < words;
             t += size_t(gridDim.x) * blockDim.x) {
            const size_t r = t / nc;
            const size_t c = t % nc;
            dst[d.buf_off + t] = src[(d.mat_row + r) * src_ld + d.mat_col + c];
        }
    }
}

// Unpack contiguous row-major blocks from src into row-major dst(ld=dst_ld),
// optionally transposing each (rows x cols) source block into (cols x rows) at (mat_row, mat_col).
__global__ void su_unpack_rm_blocks(const double *src,
                                    const BlockPackDesc *descs, size_t n_descs,
                                    double *dst, size_t dst_ld, int transpose) {
    for (size_t b = blockIdx.y; b < n_descs; b += gridDim.y) {
        const BlockPackDesc d = descs[b];
        const size_t nr = static_cast<size_t>(d.rows);
        const size_t nc = static_cast<size_t>(d.cols);
        const size_t words = nr * nc;
        for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x; t < words;
             t += size_t(gridDim.x) * blockDim.x) {
            const size_t r = t / nc;
            const size_t c = t % nc;
            const double val = src[d.buf_off + t];
            if (transpose) {
                dst[(d.mat_row + c) * dst_ld + d.mat_col + r] = val;
            } else {
                dst[(d.mat_row + r) * dst_ld + d.mat_col + c] = val;
            }
        }
    }
}

struct NearCopyDesc {
    size_t src_off;
    size_t dst_off;
    int rows;
    int cols;
};

// Copy (optionally transposing) contiguous row-major blocks between flat buffers (e.g. recv <-> NearWStore).
__global__ void su_copy_flat_blocks(const double *src, double *dst,
                                    const NearCopyDesc *descs, size_t n_descs,
                                    int transpose) {
    for (size_t b = blockIdx.y; b < n_descs; b += gridDim.y) {
        const NearCopyDesc d = descs[b];
        const size_t nr = static_cast<size_t>(d.rows);
        const size_t nc = static_cast<size_t>(d.cols);
        const size_t words = nr * nc;
        for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x; t < words;
             t += size_t(gridDim.x) * blockDim.x) {
            const size_t r = t / nc;
            const size_t c = t % nc;
            const double val = src[d.src_off + t];
            if (transpose) {
                dst[d.dst_off + c * nr + r] = val;
            } else {
                dst[d.dst_off + t] = val;
            }
        }
    }
}

// ---------- GPU-Direct Collectives with Automatic Shared-GPU Fallback ----------

inline const char *su_transport_label(const Grid &grid) {
    if (grid.size() <= 1) return "local";
#ifdef GDLA_HAS_PANEL_CCL
    auto *pg = rccl_panels::grid_panel_groups(grid.comm(), rccl_panels::panel_groups_key());
    if (pg && pg->enabled()) return rccl_panels::transport_name;
    return "ccl-lazy";
#else
    return "host-mpi-fallback";
#endif
}

// Collectively ensure RCCL/NCCL panel groups are attached to grid.comm() ONCE before
// any panel-local loops (so su_reduce_scatter never runs a world MPI_Allreduce inside loops).
inline void su_ensure_panel_groups(const Grid &grid) {
    if (grid.size() <= 1) return;
#ifdef GDLA_HAS_PANEL_CCL
    int dev = 0;
    check(GPU_RUNTIME(GetDevice)(&dev));
    bool reused = false;
    (void)rccl_panels::retain_panel_groups(grid, dev, reused);
#endif
}

inline void su_reduce_scatter(const Grid &grid, const double *d_send, double *d_recv,
                              size_t recv_count, bool row) {
    if (recv_count == 0) return;
    const int psize = row ? grid.ncols() : grid.nrows();
    if (psize <= 1) {
        if (d_send != d_recv) {
            check(GPU_RUNTIME(Memcpy)(d_recv, d_send, recv_count * sizeof(double),
                                      gpu::device_to_device));
        }
        return;
    }
#ifdef GDLA_HAS_PANEL_CCL
    if (auto *pg = rccl_panels::grid_panel_groups(grid.comm(), rccl_panels::panel_groups_key());
        pg && pg->enabled()) {
        pg->reduce_scatter(d_send, d_recv, recv_count, row, nullptr);
        return;
    }
#endif
    // Fallback when ranks share a single GPU (e.g. single-GPU unit tests) or CCL is disabled.
    const size_t total = static_cast<size_t>(psize) * recv_count;
    std::vector<double> h_send(total), h_recv(recv_count);
    check(GPU_RUNTIME(Memcpy)(h_send.data(), d_send, total * sizeof(double), gpu::device_to_host));
    MPI_Comm comm = grid.panel_group(row);
    constexpr size_t kChunk = size_t(1) << 26; // 64M doubles
    if (recv_count <= kChunk) {
        MPI_Reduce_scatter_block(h_send.data(), h_recv.data(), static_cast<int>(recv_count),
                                 MPI_DOUBLE, MPI_SUM, comm);
    } else {
        std::vector<double> c_send(static_cast<size_t>(psize) * kChunk);
        for (size_t off = 0; off < recv_count; off += kChunk) {
            const size_t cnt = std::min(kChunk, recv_count - off);
            for (int p = 0; p < psize; ++p) {
                std::copy_n(h_send.data() + static_cast<size_t>(p) * recv_count + off, cnt,
                            c_send.data() + static_cast<size_t>(p) * cnt);
            }
            MPI_Reduce_scatter_block(c_send.data(), h_recv.data() + off, static_cast<int>(cnt),
                                     MPI_DOUBLE, MPI_SUM, comm);
        }
    }
    check(GPU_RUNTIME(Memcpy)(d_recv, h_recv.data(), recv_count * sizeof(double), gpu::host_to_device));
}

inline void su_world_alltoallv(const Grid &grid, const double *d_send,
                               const std::vector<size_t> &scounts,
                               const std::vector<size_t> &sdispls,
                               double *d_recv,
                               const std::vector<size_t> &rcounts,
                               const std::vector<size_t> &rdispls) {
    const int nprocs = grid.size();
    const int myrank = grid.rank();
    if (nprocs <= 1) {
        if (!scounts.empty() && scounts[0] > 0) {
            check(GPU_RUNTIME(Memcpy)(d_recv + rdispls[0], d_send + sdispls[0],
                                      scounts[0] * sizeof(double), gpu::device_to_device));
        }
        return;
    }
#ifdef GDLA_HAS_PANEL_CCL
    if (auto *pg = rccl_panels::grid_panel_groups(grid.comm(), rccl_panels::panel_groups_key());
        pg && pg->enabled()) {
        pg->world_alltoallv(d_send, scounts, sdispls, d_recv, rcounts, rdispls, myrank, nullptr);
        return;
    }
#endif
    const size_t stot = sdispls.back() + scounts.back();
    const size_t rtot = rdispls.back() + rcounts.back();
    std::vector<double> h_send(stot), h_recv(rtot);
    if (stot > 0)
        check(GPU_RUNTIME(Memcpy)(h_send.data(), d_send, stot * sizeof(double), gpu::device_to_host));
    if (scounts[myrank] > 0)
        std::copy_n(h_send.data() + sdispls[myrank], scounts[myrank], h_recv.data() + rdispls[myrank]);
    constexpr size_t kMpiChunk = size_t(1) << 27;
    for (int step = 1; step < nprocs; ++step) {
        const int dst = (myrank + step) % nprocs;
        const int src = (myrank - step + nprocs) % nprocs;
        std::vector<MPI_Request> reqs;
        int tag = 510;
        for (size_t off = 0; off < rcounts[src]; off += kMpiChunk, ++tag) {
            const int cnt = static_cast<int>(std::min(kMpiChunk, rcounts[src] - off));
            reqs.emplace_back();
            MPI_Irecv(h_recv.data() + rdispls[src] + off, cnt, MPI_DOUBLE, src, tag, grid.comm(), &reqs.back());
        }
        tag = 510;
        for (size_t off = 0; off < scounts[dst]; off += kMpiChunk, ++tag) {
            const int cnt = static_cast<int>(std::min(kMpiChunk, scounts[dst] - off));
            reqs.emplace_back();
            MPI_Isend(h_send.data() + sdispls[dst] + off, cnt, MPI_DOUBLE, dst, tag, grid.comm(), &reqs.back());
        }
        if (!reqs.empty()) MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
    }
    if (rtot > 0)
        check(GPU_RUNTIME(Memcpy)(d_recv, h_recv.data(), rtot * sizeof(double), gpu::host_to_device));
}

// ---------- Host MPI Helpers for Plan Construction (chunk-safe > INT_MAX) ----------

template <class T>
inline void mpi_alltoallv_chunked(MPI_Comm comm, MPI_Datatype dtype,
                                  const std::vector<std::vector<T>> &by_dst,
                                  std::vector<T> &out) {
    int nprocs = 1, myrank = 0;
    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &myrank);
    std::vector<uint64_t> sc(nprocs, 0), rc(nprocs, 0);
    for (int p = 0; p < nprocs; ++p) sc[p] = static_cast<uint64_t>(by_dst[p].size());
    MPI_Alltoall(sc.data(), 1, MPI_UINT64_T, rc.data(), 1, MPI_UINT64_T, comm);
    std::vector<size_t> rdisp(nprocs + 1, 0);
    for (int p = 0; p < nprocs; ++p) rdisp[p + 1] = rdisp[p] + static_cast<size_t>(rc[p]);
    out.resize(rdisp.back());
    if (sc[myrank] > 0) std::copy_n(by_dst[myrank].data(), static_cast<size_t>(sc[myrank]), out.data() + rdisp[myrank]);
    constexpr size_t kChunk = size_t(1) << 27;
    for (int step = 1; step < nprocs; ++step) {
        const int dst = (myrank + step) % nprocs;
        const int src = (myrank - step + nprocs) % nprocs;
        const size_t s_n = static_cast<size_t>(sc[dst]);
        const size_t r_n = static_cast<size_t>(rc[src]);
        std::vector<MPI_Request> reqs;
        int tag = 601;
        for (size_t off = 0; off < r_n; off += kChunk, ++tag) {
            const int cnt = static_cast<int>(std::min(kChunk, r_n - off));
            reqs.emplace_back();
            MPI_Irecv(out.data() + rdisp[src] + off, cnt, dtype, src, tag, comm, &reqs.back());
        }
        tag = 601;
        for (size_t off = 0; off < s_n; off += kChunk, ++tag) {
            const int cnt = static_cast<int>(std::min(kChunk, s_n - off));
            reqs.emplace_back();
            MPI_Isend(by_dst[dst].data() + off, cnt, dtype, dst, tag, comm, &reqs.back());
        }
        if (!reqs.empty()) MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
    }
}

template <class T>
inline void mpi_allgatherv_chunked(MPI_Comm comm, MPI_Datatype dtype,
                                   const std::vector<T> &in,
                                   std::vector<T> &out) {
    int nprocs = 1, myrank = 0;
    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &myrank);
    if (nprocs == 1) {
        out = in;
        return;
    }
    uint64_t mine = static_cast<uint64_t>(in.size());
    std::vector<uint64_t> counts(nprocs, 0);
    MPI_Allgather(&mine, 1, MPI_UINT64_T, counts.data(), 1, MPI_UINT64_T, comm);
    std::vector<size_t> disp(nprocs + 1, 0);
    for (int p = 0; p < nprocs; ++p) disp[p + 1] = disp[p] + static_cast<size_t>(counts[p]);
    out.resize(disp.back());
    constexpr size_t kChunk = size_t(1) << 27;
    if (disp.back() <= static_cast<size_t>(INT_MAX)) {
        std::vector<int> ic(nprocs), id(nprocs);
        for (int p = 0; p < nprocs; ++p) {
            ic[p] = static_cast<int>(counts[p]);
            id[p] = static_cast<int>(disp[p]);
        }
        MPI_Allgatherv(in.data(), ic[myrank], dtype, out.data(), ic.data(), id.data(), dtype, comm);
        return;
    }
    if (mine > 0) std::copy_n(in.data(), static_cast<size_t>(mine), out.data() + disp[myrank]);
    for (int root = 0; root < nprocs; ++root) {
        const size_t n = static_cast<size_t>(counts[root]);
        for (size_t off = 0; off < n; off += kChunk) {
            const int cnt = static_cast<int>(std::min(kChunk, n - off));
            MPI_Bcast(out.data() + disp[root] + off, cnt, dtype, root, comm);
        }
    }
}

inline int numroc_local(int n, int nb, int iproc, int nprocs) {
    if (n <= 0 || nprocs <= 0 || nb <= 0) return 0;
    const int nblocks = n / nb;
    int loc = (nblocks / nprocs) * nb;
    const int extra = nblocks % nprocs;
    if (iproc < extra) loc += nb;
    else if (iproc == extra) loc += n % nb;
    return loc;
}

// Compact GPU-resident cluster-dense block table for one axis of U.
struct CompactUTable {
    struct Entry {
        int k = 0;        // number of active small indices
        int u_cl = 0;     // cluster aux dimension
        size_t idx_off = 0;
        size_t val_off = 0;
    };
    std::vector<Entry> entries;
    Buffer<int> d_idx;
    Buffer<double> d_vals;

    void build_from_triples(int n_slots, const std::vector<int> &slot_u_cl,
                            int max_small_loc, bool transpose_u_first,
                            std::vector<uint64_t> &keys, std::vector<double> &vals) {
        // Key encoding: (uint64_t(slot) << 36) | (uint64_t(s_idx) << 18) | uint64_t(u_in_cl)
        entries.assign(n_slots, Entry{});
        for (int s = 0; s < n_slots; ++s) entries[s].u_cl = slot_u_cl[s];

        std::vector<std::vector<size_t>> by_slot(n_slots);
        for (size_t i = 0; i < keys.size(); ++i) {
            const int slot = static_cast<int>(keys[i] >> 36);
            by_slot[slot].push_back(i);
        }

        std::vector<int> h_idx;
        std::vector<int> s_to_pos(std::max(1, max_small_loc), -1);
        std::vector<int> touched;
        size_t total_val_words = 0;

        // Pass 1: determine sorted active small indices per slot and total dense buffer size.
        for (int s = 0; s < n_slots; ++s) {
            const auto &list = by_slot[s];
            if (list.empty() || slot_u_cl[s] <= 0) continue;
            touched.clear();
            for (size_t pos : list) {
                const int si = static_cast<int>((keys[pos] >> 18) & 0x3FFFFu);
                if (s_to_pos[si] < 0) {
                    s_to_pos[si] = 1;
                    touched.push_back(si);
                }
            }
            std::sort(touched.begin(), touched.end());
            entries[s].k = static_cast<int>(touched.size());
            entries[s].idx_off = h_idx.size();
            entries[s].val_off = total_val_words;
            h_idx.insert(h_idx.end(), touched.begin(), touched.end());
            total_val_words += static_cast<size_t>(entries[s].k) * static_cast<size_t>(slot_u_cl[s]);
            for (int si : touched) s_to_pos[si] = -1;
        }

        // Pass 2: fill flat dense host array and upload once to GPU.
        std::vector<double> h_vals(total_val_words, 0.0);
        for (int s = 0; s < n_slots; ++s) {
            const int k = entries[s].k;
            const int u = entries[s].u_cl;
            if (k == 0 || u == 0) continue;
            const int *idx_ptr = h_idx.data() + entries[s].idx_off;
            for (int i = 0; i < k; ++i) s_to_pos[idx_ptr[i]] = i;
            double *dst = h_vals.data() + entries[s].val_off;
            for (size_t pos : by_slot[s]) {
                const uint64_t key = keys[pos];
                const int si = static_cast<int>((key >> 18) & 0x3FFFFu);
                const int ui = static_cast<int>(key & 0x3FFFFu);
                const int ki = s_to_pos[si];
                if (transpose_u_first) {
                    // Col-major (u x k): index = ui + ki * u
                    dst[static_cast<size_t>(ui) + static_cast<size_t>(ki) * static_cast<size_t>(u)] = vals[pos];
                } else {
                    // Col-major (k x u): index = ki + ui * k
                    dst[static_cast<size_t>(ki) + static_cast<size_t>(ui) * static_cast<size_t>(k)] = vals[pos];
                }
            }
            for (int i = 0; i < k; ++i) s_to_pos[idx_ptr[i]] = -1;
            std::vector<size_t>().swap(by_slot[s]);
        }

        std::vector<uint64_t>().swap(keys);
        std::vector<double>().swap(vals);
        if (!h_idx.empty()) d_idx.upload(h_idx);
        if (!h_vals.empty()) d_vals.upload(h_vals);
    }

    size_t device_bytes() const {
        return d_idx.capacity() * sizeof(int) + d_vals.capacity() * sizeof(double);
    }
};

} // namespace sparse_u_gpu

struct SparseUPlanImpl {
    SparseUMode mode = SparseUMode::Chi0Shrink;
    int nr = 0, nc = 0, myrow = 0, mycol = 0;
    int n_small = 0, n_large = 0;
    int mb = 0, nb = 0;
    int m_s_loc = 0, n_s_loc = 0;
    int m_s_max = 0, n_s_max = 0;
    std::vector<int> m_s_by_row;
    std::vector<int> n_s_by_col;
    int num_clusters = 0;
    double density = 0.0;

    // Chi0Shrink mode:
    //   chi_col: slots q * n_cc + ci  (q in [0, nc), ci in [0, sc.col_clusters.size())), col-major (k x u_cl)
    //   chi_row: slots p * n_rc + ri  (p in [0, nr), ri in [0, sc.row_clusters.size())), col-major (k x u_cl)
    sparse_u_gpu::CompactUTable chi_col;
    sparse_u_gpu::CompactUTable chi_row;

    // WcUnfold mode:
    //   wc_col: slots c in [0, M), rows = mycol BLACS cols, col-major (u_cl x k) [transposed for NT Step 1]
    //   wc_row: slots c in [0, M), rows = myrow BLACS rows, col-major (k x u_cl) [for NN Step 2]
    sparse_u_gpu::CompactUTable wc_col;
    sparse_u_gpu::CompactUTable wc_row;
};

namespace sparse_u_gpu {

inline bool env_flag_default(const char *name, bool def_val) {
    const char *v = std::getenv(name);
    if (!v || !*v) return def_val;
    return std::atoi(v) != 0;
}

inline double env_double_default(const char *name, double def_val) {
    const char *v = std::getenv(name);
    if (!v || !*v) return def_val;
    const double val = std::atof(v);
    return val > 0.0 ? val : def_val;
}

inline void mirror_chi0_upper_device(const Grid &grid, const SuperAtomCoefficients &sc,
                                     Buffer<double> &chi0_dev) {
    su_ensure_panel_groups(grid);
    const int nprocs = grid.size();
    const size_t n_rc = sc.row_clusters.size();
    const size_t n_cc = sc.col_clusters.size();
    if (n_rc == 0 && n_cc == 0) return;

    struct TileRef {
        int dst_rank;
        int ca, cb;
        size_t r0, c0;
        int u_a, u_b;
    };
    std::vector<std::vector<TileRef>> send_by_dst(nprocs);
    std::vector<std::vector<TileRef>> recv_by_src(nprocs);

    for (size_t ri = 0; ri < n_rc; ++ri) {
        const int ca = sc.row_clusters[ri];
        const int u_a = static_cast<int>(sc.part.clusters[ca].aux_total);
        const size_t r0 = sc.row_cl_aux_off[ri];
        for (size_t ci = 0; ci < n_cc; ++ci) {
            const int cb = sc.col_clusters[ci];
            const int u_b = static_cast<int>(sc.part.clusters[cb].aux_total);
            const size_t c0 = sc.col_cl_aux_off[ci];
            if (ca < cb) {
                const int dst = sc.cluster_owner(cb, ca);
                send_by_dst[dst].push_back({dst, ca, cb, r0, c0, u_a, u_b});
            } else if (ca > cb) {
                // We receive the mirrored (cb, ca) tile (whose source shape is u_b x u_a) from owner(cb, ca)
                // and transpose-unpack it into (r0, c0) of shape u_a x u_b.
                const int src = sc.cluster_owner(cb, ca);
                recv_by_src[src].push_back({src, cb, ca, r0, c0, u_b, u_a});
            }
        }
    }

    // Sort deterministically by (ca, cb) so sender and receiver layouts match identically!
    auto cmp_tile = [](const TileRef &x, const TileRef &y) {
        return (x.ca != y.ca) ? (x.ca < y.ca) : (x.cb < y.cb);
    };
    for (int p = 0; p < nprocs; ++p) {
        std::sort(send_by_dst[p].begin(), send_by_dst[p].end(), cmp_tile);
        std::sort(recv_by_src[p].begin(), recv_by_src[p].end(), cmp_tile);
    }

    // Split into 2 rounds when local send > 256 MiB to keep transient mirror VRAM bounded.
    size_t total_send_words = 0;
    for (int p = 0; p < nprocs; ++p)
        for (const auto &t : send_by_dst[p]) total_send_words += size_t(t.u_a) * size_t(t.u_b);
    uint64_t max_send = static_cast<uint64_t>(total_send_words);
    MPI_Allreduce(MPI_IN_PLACE, &max_send, 1, MPI_UINT64_T, MPI_MAX, grid.comm());
    const int n_rounds = (max_send * sizeof(double) > (size_t(256) << 20)) ? 2 : 1;

    Buffer<double> d_send, d_recv;
    Buffer<BlockPackDesc> d_descs;
    for (int round = 0; round < n_rounds; ++round) {
        std::vector<size_t> scounts(nprocs, 0), sdispls(nprocs, 0);
        std::vector<size_t> rcounts(nprocs, 0), rdispls(nprocs, 0);
        std::vector<BlockPackDesc> sdescs, rdescs;
        size_t s_off = 0, r_off = 0;
        size_t max_sw = 0, max_rw = 0;
        for (int p = 0; p < nprocs; ++p) {
            sdispls[p] = s_off;
            for (const auto &t : send_by_dst[p]) {
                if ((t.ca % n_rounds) != round) continue;
                const size_t w = size_t(t.u_a) * size_t(t.u_b);
                sdescs.push_back({s_off, t.r0, t.c0, t.u_a, t.u_b});
                s_off += w;
                max_sw = std::max(max_sw, w);
            }
            scounts[p] = s_off - sdispls[p];

            rdispls[p] = r_off;
            for (const auto &t : recv_by_src[p]) {
                if ((t.ca % n_rounds) != round) continue;
                const size_t w = size_t(t.u_a) * size_t(t.u_b);
                rdescs.push_back({r_off, t.r0, t.c0, t.u_a, t.u_b});
                r_off += w;
                max_rw = std::max(max_rw, w);
            }
            rcounts[p] = r_off - rdispls[p];
        }
        d_send.reserve(s_off);
        d_recv.reserve(r_off);
        if (!sdescs.empty()) {
            d_descs.upload(sdescs);
            dim3 blk(grid1d(max_sw), static_cast<unsigned int>(std::min<size_t>(sdescs.size(), 65535u)));
            GPU_LAUNCH(su_pack_rm_blocks, blk, 256, 0, 0,
                       chi0_dev.ptr(), sc.U_C, d_descs.ptr(), sdescs.size(), d_send.ptr());
            check(GPU_RUNTIME(GetLastError)());
        }
        su_world_alltoallv(grid, d_send.ptr(), scounts, sdispls, d_recv.ptr(), rcounts, rdispls);
        if (!rdescs.empty()) {
            d_descs.upload(rdescs);
            dim3 blk(grid1d(max_rw), static_cast<unsigned int>(std::min<size_t>(rdescs.size(), 65535u)));
            GPU_LAUNCH(su_unpack_rm_blocks, blk, 256, 0, 0,
                       d_recv.ptr(), d_descs.ptr(), rdescs.size(), chi0_dev.ptr(), sc.U_C, 1);
            check(GPU_RUNTIME(GetLastError)());
        }
    }
}

inline void shrink_chi0_device_impl(const Grid &grid, const SuperAtomCoefficients &sc,
                                    const SparseUPlanImpl &plan,
                                    Buffer<double> &chi0_dev, bool upper_only, double factor,
                                    double *chi0_small_host_out, int lld_out,
                                    bool consume_chi0_dev) {
    const bool audit = experiment_flag("GDLA_SUPERATOM_AUDIT");
    auto now = [&]() {
        if (audit) check(GPU_RUNTIME(DeviceSynchronize)());
        return std::chrono::steady_clock::now();
    };
    const auto t0 = now();
    su_ensure_panel_groups(grid);

    if (upper_only) mirror_chi0_upper_device(grid, sc, chi0_dev);
    const auto t1 = now();

    const auto handle = sc.blas_ctx.handle();
    const int nr = plan.nr, nc = plan.nc;
    const size_t n_rc = sc.row_clusters.size();
    const size_t n_cc = sc.col_clusters.size();
    const size_t m_s_loc = static_cast<size_t>(plan.m_s_loc);
    const size_t n_s_loc = static_cast<size_t>(plan.n_s_loc);
    const size_t m_s_max = static_cast<size_t>(plan.m_s_max);
    const size_t n_s_max = static_cast<size_t>(plan.n_s_max);
    const double one = 1.0, zero = 0.0;

    // Step 1: S^T (n_s_loc x U_R, col-major) = U * chi0^T across row_comm (nc ranks).
    // Note: S^T(lc, r0 + u) = (chi0 * U^T)(r0 + u, g_col(mycol, lc)).
    Buffer<double> d_s_all;
    d_s_all.reserve(n_s_loc * sc.U_R);
    {
        Buffer<double> d_s_send, d_s_recv, d_tmp;
        for (size_t ri = 0; ri < n_rc; ++ri) {
            const int ca = sc.row_clusters[ri];
            const size_t u_a = sc.part.clusters[ca].aux_total;
            const size_t r0 = sc.row_cl_aux_off[ri];
            const size_t seg_words = n_s_max * u_a;
            if (seg_words == 0) continue;
            d_s_send.reserve(static_cast<size_t>(nc) * seg_words);
            check(GPU_RUNTIME(Memset)(d_s_send.ptr(), 0,
                                      static_cast<size_t>(nc) * seg_words * sizeof(double)));
            for (int q = 0; q < nc; ++q) {
                double *seg_q = d_s_send.ptr() + static_cast<size_t>(q) * seg_words;
                for (size_t ci = 0; ci < n_cc; ++ci) {
                    const auto &e = plan.chi_col.entries[static_cast<size_t>(q) * n_cc + ci];
                    if (e.k == 0 || e.u_cl == 0) continue;
                    const size_t k_c = static_cast<size_t>(e.k);
                    const size_t u_b = static_cast<size_t>(e.u_cl);
                    const size_t c0 = sc.col_cl_aux_off[ci];
                    d_tmp.reserve(k_c * u_a);
                    // Col-major NN: (k_c x u_b) * (u_b x u_a) -> (k_c x u_a)
                    blas(GPU_BLAS(Dgemm)(handle, gpu::no_transpose, gpu::no_transpose,
                                         safe_int(k_c, "chi1 m"), safe_int(u_a, "chi1 n"),
                                         safe_int(u_b, "chi1 k"),
                                         &one,
                                         plan.chi_col.d_vals.ptr() + e.val_off, safe_int(k_c, "chi1 lda"),
                                         chi0_dev.ptr() + r0 * sc.U_C + c0, safe_int(sc.U_C, "chi1 ldb"),
                                         &zero, d_tmp.ptr(), safe_int(k_c, "chi1 ldc")));
                    GPU_LAUNCH(su_scatter_add_rows_cm, grid1d(k_c * u_a), 256, 0, 0,
                               d_tmp.ptr(), k_c, u_a,
                               plan.chi_col.d_idx.ptr() + e.idx_off, seg_q, n_s_max);
                    check(GPU_RUNTIME(GetLastError)());
                }
            }
            if (n_s_loc == n_s_max) {
                su_reduce_scatter(grid, d_s_send.ptr(), d_s_all.ptr() + r0 * n_s_loc,
                                  seg_words, /*row=*/true);
            } else {
                d_s_recv.reserve(seg_words);
                su_reduce_scatter(grid, d_s_send.ptr(), d_s_recv.ptr(), seg_words, /*row=*/true);
                if (n_s_loc > 0) {
                    GPU_LAUNCH(su_copy_cm, grid1d(n_s_loc * u_a), 256, 0, 0,
                               d_s_recv.ptr(), n_s_loc, u_a, n_s_max,
                               d_s_all.ptr() + r0 * n_s_loc, n_s_loc);
                    check(GPU_RUNTIME(GetLastError)());
                }
            }
        }
    }
    if (consume_chi0_dev) chi0_dev.release();
    const auto t2 = now();

    // Step 2: chi0_small (m_s_loc x n_s_loc, col-major) = factor * U * (S^T)^T across col_comm (nr ranks).
    // Note: all ranks in col_comm share the same mycol -> identical n_s_loc!
    double ms_d2h = 0.0;
    if (n_s_loc > 0 && m_s_max > 0) {
        const size_t send_budget_words = (size_t(256) << 20) / sizeof(double);
        const size_t denom = std::max<size_t>(1, static_cast<size_t>(nr) * m_s_max);
        const size_t slab_c = std::max<size_t>(1, std::min(n_s_loc, send_budget_words / denom));
        Buffer<double> d_c_send, d_c_recv, d_tmp;
        const size_t ld_out = static_cast<size_t>(std::max<int>(lld_out, std::max<int>(1, plan.m_s_loc)));

        for (size_t c0 = 0; c0 < n_s_loc; c0 += slab_c) {
            const size_t wc = std::min(slab_c, n_s_loc - c0);
            const size_t seg_words = m_s_max * wc;
            d_c_send.reserve(static_cast<size_t>(nr) * seg_words);
            d_c_recv.reserve(seg_words);
            check(GPU_RUNTIME(Memset)(d_c_send.ptr(), 0,
                                      static_cast<size_t>(nr) * seg_words * sizeof(double)));
            for (size_t ri = 0; ri < n_rc; ++ri) {
                const int ca = sc.row_clusters[ri];
                const size_t u_a = sc.part.clusters[ca].aux_total;
                const size_t r0 = sc.row_cl_aux_off[ri];
                const double *s_sub = d_s_all.ptr() + r0 * n_s_loc + c0; // col-major (wc x u_a), ld = n_s_loc
                for (int p = 0; p < nr; ++p) {
                    const auto &e = plan.chi_row.entries[static_cast<size_t>(p) * n_rc + ri];
                    if (e.k == 0 || u_a == 0) continue;
                    const size_t k_r = static_cast<size_t>(e.k);
                    d_tmp.reserve(k_r * wc);
                    // Col-major NT: factor * (k_r x u_a) * (wc x u_a)^T -> (k_r x wc)
                    blas(GPU_BLAS(Dgemm)(handle, gpu::no_transpose, gpu::transpose,
                                         safe_int(k_r, "chi2 m"), safe_int(wc, "chi2 n"),
                                         safe_int(u_a, "chi2 k"),
                                         &factor,
                                         plan.chi_row.d_vals.ptr() + e.val_off, safe_int(k_r, "chi2 lda"),
                                         s_sub, safe_int(n_s_loc, "chi2 ldb"),
                                         &zero, d_tmp.ptr(), safe_int(k_r, "chi2 ldc")));
                    double *seg_p = d_c_send.ptr() + static_cast<size_t>(p) * seg_words;
                    GPU_LAUNCH(su_scatter_add_rows_cm, grid1d(k_r * wc), 256, 0, 0,
                               d_tmp.ptr(), k_r, wc,
                               plan.chi_row.d_idx.ptr() + e.idx_off, seg_p, m_s_max);
                    check(GPU_RUNTIME(GetLastError)());
                }
            }
            su_reduce_scatter(grid, d_c_send.ptr(), d_c_recv.ptr(), seg_words, /*row=*/false);
            const auto td0 = now();
            if (m_s_loc > 0) {
                if (m_s_loc == m_s_max && ld_out == m_s_loc) {
                    check(GPU_RUNTIME(Memcpy)(chi0_small_host_out + c0 * ld_out, d_c_recv.ptr(),
                                              m_s_loc * wc * sizeof(double), gpu::device_to_host));
                } else {
                    check(GPU_RUNTIME(Memcpy2D)(chi0_small_host_out + c0 * ld_out, ld_out * sizeof(double),
                                                d_c_recv.ptr(), m_s_max * sizeof(double),
                                                m_s_loc * sizeof(double), wc, gpu::device_to_host));
                }
            }
            const auto td1 = now();
            if (audit) ms_d2h += std::chrono::duration<double, std::milli>(td1 - td0).count();
        }
    }
    const auto t3 = now();

    if (grid.rank() == 0 && audit) {
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::fprintf(stderr,
                     "GDLA_SPARSE_U_CHI0 mirror=%.1fms step1=%.1fms step2=%.1fms d2h=%.1fms total=%.1fms "
                     "upper=%d transport=%s\n",
                     ms(t0, t1), ms(t1, t2), ms(t2, t3) - ms_d2h, ms_d2h, ms(t0, t3),
                     int(upper_only), su_transport_label(grid));
    }
}

inline void mirror_w_upper_device(const Grid &grid, const SuperAtomCoefficients &sc,
                                  const superatom_gpu::FarW *far,
                                  superatom_gpu::NearWStore *near_w,
                                  Buffer<double> *w_dev) {
    su_ensure_panel_groups(grid);
    const int nprocs = grid.size();
    const size_t n_r = sc.local_row_atoms.size();
    const size_t n_c = sc.local_col_atoms.size();

    struct AtomTileRef {
        int ca, cb;
        int a, b;
        size_t ri, ci;
        int u_a, u_b;
    };
    std::vector<std::vector<AtomTileRef>> send_by_dst(nprocs);
    std::vector<std::vector<AtomTileRef>> recv_by_src(nprocs);

    for (size_t ri = 0; ri < n_r; ++ri) {
        const int a = sc.local_row_atoms[ri];
        const int ca = sc.part.atom_to_cluster.at(a);
        const int u_a = sc.row_atom_aux[ri];
        for (size_t ci = 0; ci < n_c; ++ci) {
            if (far && !far->near[ri * n_c + ci]) continue;
            const int b = sc.local_col_atoms[ci];
            const int cb = sc.part.atom_to_cluster.at(b);
            const int u_b = sc.col_atom_aux[ci];
            if (ca < cb) {
                const int dst = sc.cluster_owner(cb, ca);
                send_by_dst[dst].push_back({ca, cb, a, b, ri, ci, u_a, u_b});
            } else if (ca > cb) {
                // Sender sends (b, a) of shape (u_b x u_a); we unpack-transpose into (ri, ci) of shape (u_a x u_b).
                const int src = sc.cluster_owner(cb, ca);
                recv_by_src[src].push_back({cb, ca, b, a, ri, ci, u_b, u_a});
            }
        }
    }
    auto cmp_atom = [](const AtomTileRef &x, const AtomTileRef &y) {
        if (x.ca != y.ca) return x.ca < y.ca;
        if (x.cb != y.cb) return x.cb < y.cb;
        if (x.a != y.a) return x.a < y.a;
        return x.b < y.b;
    };
    for (int p = 0; p < nprocs; ++p) {
        std::sort(send_by_dst[p].begin(), send_by_dst[p].end(), cmp_atom);
        std::sort(recv_by_src[p].begin(), recv_by_src[p].end(), cmp_atom);
    }

    size_t total_send_words = 0;
    for (int p = 0; p < nprocs; ++p)
        for (const auto &t : send_by_dst[p]) total_send_words += size_t(t.u_a) * size_t(t.u_b);
    uint64_t max_send = static_cast<uint64_t>(total_send_words);
    MPI_Allreduce(MPI_IN_PLACE, &max_send, 1, MPI_UINT64_T, MPI_MAX, grid.comm());
    const int n_rounds = (max_send * sizeof(double) > (size_t(256) << 20)) ? 2 : 1;

    Buffer<double> d_send, d_recv;
    Buffer<BlockPackDesc> d_bdescs;
    Buffer<NearCopyDesc> d_ndescs;

    for (int round = 0; round < n_rounds; ++round) {
        std::vector<size_t> scounts(nprocs, 0), sdispls(nprocs, 0);
        std::vector<size_t> rcounts(nprocs, 0), rdispls(nprocs, 0);
        std::vector<BlockPackDesc> sbdescs, rbdescs;
        std::vector<NearCopyDesc> sndescs, rndescs;
        size_t s_off = 0, r_off = 0;
        size_t max_sw = 0, max_rw = 0;

        for (int p = 0; p < nprocs; ++p) {
            sdispls[p] = s_off;
            for (const auto &t : send_by_dst[p]) {
                if ((t.ca % n_rounds) != round) continue;
                const size_t w = size_t(t.u_a) * size_t(t.u_b);
                if (near_w) {
                    sndescs.push_back({near_w->block_off[t.ri * n_c + t.ci], s_off, t.u_a, t.u_b});
                } else {
                    sbdescs.push_back({s_off, sc.row_atom_aux_off[t.ri], sc.col_atom_aux_off[t.ci], t.u_a, t.u_b});
                }
                s_off += w;
                max_sw = std::max(max_sw, w);
            }
            scounts[p] = s_off - sdispls[p];

            rdispls[p] = r_off;
            for (const auto &t : recv_by_src[p]) {
                if ((t.ca % n_rounds) != round) continue;
                const size_t w = size_t(t.u_a) * size_t(t.u_b);
                if (near_w) {
                    rndescs.push_back({r_off, near_w->block_off[t.ri * n_c + t.ci], t.u_a, t.u_b});
                } else {
                    rbdescs.push_back({r_off, sc.row_atom_aux_off[t.ri], sc.col_atom_aux_off[t.ci], t.u_a, t.u_b});
                }
                r_off += w;
                max_rw = std::max(max_rw, w);
            }
            rcounts[p] = r_off - rdispls[p];
        }

        d_send.reserve(s_off);
        d_recv.reserve(r_off);
        if (near_w) {
            if (!sndescs.empty()) {
                d_ndescs.upload(sndescs);
                dim3 blk(grid1d(max_sw), static_cast<unsigned int>(std::min<size_t>(sndescs.size(), 65535u)));
                GPU_LAUNCH(su_copy_flat_blocks, blk, 256, 0, 0,
                           near_w->data.ptr(), d_send.ptr(), d_ndescs.ptr(), sndescs.size(), 0);
                check(GPU_RUNTIME(GetLastError)());
            }
        } else if (!sbdescs.empty()) {
            d_bdescs.upload(sbdescs);
            dim3 blk(grid1d(max_sw), static_cast<unsigned int>(std::min<size_t>(sbdescs.size(), 65535u)));
            GPU_LAUNCH(su_pack_rm_blocks, blk, 256, 0, 0,
                       w_dev->ptr(), sc.U_C, d_bdescs.ptr(), sbdescs.size(), d_send.ptr());
            check(GPU_RUNTIME(GetLastError)());
        }

        su_world_alltoallv(grid, d_send.ptr(), scounts, sdispls, d_recv.ptr(), rcounts, rdispls);

        if (near_w) {
            if (!rndescs.empty()) {
                d_ndescs.upload(rndescs);
                dim3 blk(grid1d(max_rw), static_cast<unsigned int>(std::min<size_t>(rndescs.size(), 65535u)));
                GPU_LAUNCH(su_copy_flat_blocks, blk, 256, 0, 0,
                           d_recv.ptr(), near_w->data.ptr(), d_ndescs.ptr(), rndescs.size(), 1);
                check(GPU_RUNTIME(GetLastError)());
            }
        } else if (!rbdescs.empty()) {
            d_bdescs.upload(rbdescs);
            dim3 blk(grid1d(max_rw), static_cast<unsigned int>(std::min<size_t>(rbdescs.size(), 65535u)));
            GPU_LAUNCH(su_unpack_rm_blocks, blk, 256, 0, 0,
                       d_recv.ptr(), d_bdescs.ptr(), rbdescs.size(), w_dev->ptr(), sc.U_C, 1);
            check(GPU_RUNTIME(GetLastError)());
        }
    }
}

// Unfold W_large = U^T * W_small * U directly on GPU into either NearWStore (when near_w != nullptr)
// or dense W_dev (when w_dev != nullptr). All temporary scratch is released before returning.
inline void unfold_w_device_impl(const Grid &grid, const SuperAtomCoefficients &sc,
                                 const SparseUPlanImpl &plan,
                                 const double *w_small_ptr, int lld_s,
                                 bool w_small_on_device, bool symmetric_w,
                                 const superatom_gpu::FarW *far,
                                 superatom_gpu::NearWStore *near_w,
                                 Buffer<double> *w_dev,
                                 bool do_mirror = true) {
    const bool audit = experiment_flag("GDLA_SUPERATOM_AUDIT");
    auto now = [&]() {
        if (audit) check(GPU_RUNTIME(DeviceSynchronize)());
        return std::chrono::steady_clock::now();
    };
    const auto t0 = now();
    su_ensure_panel_groups(grid);

    const int nr = plan.nr, nc = plan.nc, myrow = plan.myrow, mycol = plan.mycol;
    const int M = sc.num_clusters();
    const size_t m_s_loc = static_cast<size_t>(plan.m_s_loc);
    const size_t n_s_loc = static_cast<size_t>(plan.n_s_loc);
    const size_t ld_in = static_cast<size_t>(std::max<int>(lld_s, std::max<int>(1, plan.m_s_loc)));
    const auto handle = sc.blas_ctx.handle();
    const double one = 1.0, zero = 0.0;

    if (near_w) {
        near_w->init(sc, *far);
    } else if (w_dev) {
        w_dev->reserve(sc.U_R * sc.U_C);
        if (sc.U_R * sc.U_C > 0)
            check(GPU_RUNTIME(Memset)(w_dev->ptr(), 0, sc.U_R * sc.U_C * sizeof(double)));
    }

    // Ensure W_small is resident on GPU without copying if caller already supplied a device pointer.
    Buffer<double> d_w_small_owned;
    const double *d_w_small = nullptr;
    size_t d_w_small_ld = m_s_loc;
    if (m_s_loc > 0 && n_s_loc > 0) {
        if (w_small_on_device) {
            d_w_small = w_small_ptr;
            d_w_small_ld = ld_in;
        } else {
            d_w_small_owned.reserve(m_s_loc * n_s_loc);
            if (ld_in == m_s_loc) {
                check(GPU_RUNTIME(Memcpy)(d_w_small_owned.ptr(), w_small_ptr,
                                          m_s_loc * n_s_loc * sizeof(double), gpu::host_to_device));
            } else {
                check(GPU_RUNTIME(Memcpy2D)(d_w_small_owned.ptr(), m_s_loc * sizeof(double),
                                            w_small_ptr, ld_in * sizeof(double),
                                            m_s_loc * sizeof(double), n_s_loc, gpu::host_to_device));
            }
            d_w_small = d_w_small_owned.ptr();
            d_w_small_ld = m_s_loc;
        }
    }

    // Group clusters by target process column q = c % nc.
    std::vector<std::vector<int>> cl_by_q(nc);
    size_t max_per_q = 0;
    size_t max_u_cl = 1;
    for (int c = 0; c < M; ++c) {
        cl_by_q[c % nc].push_back(c);
        max_u_cl = std::max(max_u_cl, sc.part.clusters[c].aux_total);
    }
    for (int q = 0; q < nc; ++q) max_per_q = std::max(max_per_q, cl_by_q[q].size());

    // Choose wave width w_cl (clusters per q) identically across all ranks using global m_s_max
    // so col_comm ranks always execute the exact same wave schedule.
    const size_t send_budget_words = (size_t(256) << 20) / sizeof(double);
    const size_t one_cl_send_words =
        std::max<size_t>(1, static_cast<size_t>(nc) * max_u_cl * std::max<size_t>(1, static_cast<size_t>(plan.m_s_max)));
    const size_t w_cl = std::max<size_t>(1, std::min(max_per_q, send_budget_words / one_cl_send_words));

    double ms_s1 = 0.0, ms_s2 = 0.0;
    {
        Buffer<double> d_w_sub, d_t_send, d_t_own, d_t_sub, d_wb, d_w_send, d_w_recv;
        Buffer<BlockPackDesc> d_bdescs;
        Buffer<NearCopyDesc> d_ndescs;

        for (size_t wb = 0; wb < max_per_q; wb += w_cl) {
            const size_t w_cur = std::min(w_cl, max_per_q - wb);
            size_t wave_max_u = 0;
            for (int q = 0; q < nc; ++q) {
                for (size_t j = 0; j < w_cur; ++j) {
                    if (wb + j < cl_by_q[q].size()) {
                        const int c = cl_by_q[q][wb + j];
                        wave_max_u = std::max(wave_max_u, sc.part.clusters[c].aux_total);
                    }
                }
            }
            if (wave_max_u == 0) continue;

            // --- Step 1: T_own(cb) = W_small * U(cb) across row_comm (nc ranks) ---
            const auto ts1 = now();
            const size_t slot_words = wave_max_u * m_s_loc;
            const size_t wave_recv_words = w_cur * slot_words;
            if (wave_recv_words > 0) {
                d_t_send.reserve(static_cast<size_t>(nc) * wave_recv_words);
                d_t_own.reserve(wave_recv_words);
                check(GPU_RUNTIME(Memset)(d_t_send.ptr(), 0,
                                          static_cast<size_t>(nc) * wave_recv_words * sizeof(double)));
                for (int q = 0; q < nc; ++q) {
                    for (size_t j = 0; j < w_cur; ++j) {
                        double *dst = d_t_send.ptr() + (static_cast<size_t>(q) * w_cur + j) * slot_words;
                        const int c = (wb + j < cl_by_q[q].size()) ? cl_by_q[q][wb + j] : -1;
                        if (c < 0 || plan.wc_col.entries[c].k == 0 || n_s_loc == 0) continue;
                        const auto &e = plan.wc_col.entries[c];
                        const size_t k_c = static_cast<size_t>(e.k);
                        const size_t u_c = static_cast<size_t>(e.u_cl);
                        d_w_sub.reserve(m_s_loc * k_c);
                        GPU_LAUNCH(su_gather_cols_cm, grid1d(m_s_loc * k_c), 256, 0, 0,
                                   d_w_small, m_s_loc, d_w_small_ld,
                                   plan.wc_col.d_idx.ptr() + e.idx_off, k_c, d_w_sub.ptr());
                        check(GPU_RUNTIME(GetLastError)());
                        // Col-major NT: U_col_T(u_c x k_c) * W_sub(m_s_loc x k_c)^T -> T(u_c x m_s_loc)
                        blas(GPU_BLAS(Dgemm)(handle, gpu::no_transpose, gpu::transpose,
                                             safe_int(u_c, "wc1 m"), safe_int(m_s_loc, "wc1 n"),
                                             safe_int(k_c, "wc1 k"),
                                             &one,
                                             plan.wc_col.d_vals.ptr() + e.val_off, safe_int(u_c, "wc1 lda"),
                                             d_w_sub.ptr(), safe_int(m_s_loc, "wc1 ldb"),
                                             &zero, dst, safe_int(u_c, "wc1 ldc")));
                    }
                }
                su_reduce_scatter(grid, d_t_send.ptr(), d_t_own.ptr(), wave_recv_words, /*row=*/true);
            }
            const auto te1 = now();
            if (audit) ms_s1 += std::chrono::duration<double, std::milli>(te1 - ts1).count();

            // --- Step 2: W(ca, cb) = U(ca)^T * T_own(cb) across col_comm (nr ranks) ---
            const auto ts2 = now();
            struct ActiveAtomOut {
                int a, b;
                size_t a_off, b_off; // offsets inside (ca, cb) cluster matrix
                int u_a, u_b;
                size_t seg_off;      // offset inside p's ReduceScatter segment
            };
            struct ActiveClusterPair {
                size_t j;
                int ca, cb;
                int target_p;
                std::vector<ActiveAtomOut> atoms;
            };
            std::vector<size_t> seg_words(nr, 0);
            std::vector<ActiveClusterPair> active_pairs;

            for (size_t j = 0; j < w_cur; ++j) {
                if (wb + j >= cl_by_q[mycol].size()) continue;
                const int cb = cl_by_q[mycol][wb + j];
                const auto &cl_b = sc.part.clusters[cb];
                for (int ca = 0; ca < M; ++ca) {
                    if (symmetric_w && ca > cb) continue;
                    const auto &cl_a = sc.part.clusters[ca];
                    const int p = ca % nr;
                    ActiveClusterPair cp;
                    cp.j = j;
                    cp.ca = ca;
                    cp.cb = cb;
                    cp.target_p = p;
                    for (int a : cl_a.members) {
                        const int u_a = static_cast<int>(sc.aux_sizes.at(a));
                        const size_t a_off = sc.part.atom_aux_off.at(a);
                        for (int b : cl_b.members) {
                            if (far && !sc.part.atom_c_has(a, b) && !sc.part.atom_c_has(b, a)) continue;
                            const int u_b = static_cast<int>(sc.aux_sizes.at(b));
                            const size_t b_off = sc.part.atom_aux_off.at(b);
                            cp.atoms.push_back({a, b, a_off, b_off, u_a, u_b, seg_words[p]});
                            seg_words[p] += static_cast<size_t>(u_a) * static_cast<size_t>(u_b);
                        }
                    }
                    if (!cp.atoms.empty()) active_pairs.push_back(std::move(cp));
                }
            }

            size_t max_seg_words = 0;
            for (int p = 0; p < nr; ++p) max_seg_words = std::max(max_seg_words, seg_words[p]);
            if (max_seg_words == 0) continue;

            d_w_send.reserve(static_cast<size_t>(nr) * max_seg_words);
            d_w_recv.reserve(max_seg_words);
            check(GPU_RUNTIME(Memset)(d_w_send.ptr(), 0,
                                      static_cast<size_t>(nr) * max_seg_words * sizeof(double)));

            if (m_s_loc > 0) {
                for (const auto &cp : active_pairs) {
                    const auto &e = plan.wc_row.entries[cp.ca];
                    if (e.k == 0) continue;
                    const size_t k_r = static_cast<size_t>(e.k);
                    const size_t u_a = static_cast<size_t>(e.u_cl);
                    const size_t u_b = sc.part.clusters[cp.cb].aux_total;
                    const double *t_cb = d_t_own.ptr() + cp.j * slot_words;

                    d_t_sub.reserve(u_b * k_r);
                    GPU_LAUNCH(su_gather_cols_cm, grid1d(u_b * k_r), 256, 0, 0,
                               t_cb, u_b, u_b,
                               plan.wc_row.d_idx.ptr() + e.idx_off, k_r, d_t_sub.ptr());
                    check(GPU_RUNTIME(GetLastError)());

                    d_wb.reserve(u_b * u_a);
                    // Col-major NN: d_t_sub(u_b x k_r) * U_row(k_r x u_a) -> d_wb(u_b x u_a) == row-major (u_a x u_b)
                    blas(GPU_BLAS(Dgemm)(handle, gpu::no_transpose, gpu::no_transpose,
                                         safe_int(u_b, "wc2 m"), safe_int(u_a, "wc2 n"),
                                         safe_int(k_r, "wc2 k"),
                                         &one,
                                         d_t_sub.ptr(), safe_int(u_b, "wc2 lda"),
                                         plan.wc_row.d_vals.ptr() + e.val_off, safe_int(k_r, "wc2 ldb"),
                                         &zero, d_wb.ptr(), safe_int(u_b, "wc2 ldc")));

                    std::vector<BlockPackDesc> pdescs;
                    pdescs.reserve(cp.atoms.size());
                    size_t max_aw = 0;
                    const size_t base_off = static_cast<size_t>(cp.target_p) * max_seg_words;
                    for (const auto &at : cp.atoms) {
                        pdescs.push_back({base_off + at.seg_off, at.a_off, at.b_off, at.u_a, at.u_b});
                        max_aw = std::max(max_aw, size_t(at.u_a) * size_t(at.u_b));
                    }
                    d_bdescs.upload(pdescs);
                    dim3 blk(grid1d(max_aw), static_cast<unsigned int>(std::min<size_t>(pdescs.size(), 65535u)));
                    GPU_LAUNCH(su_pack_rm_blocks, blk, 256, 0, 0,
                               d_wb.ptr(), u_b, d_bdescs.ptr(), pdescs.size(), d_w_send.ptr());
                    check(GPU_RUNTIME(GetLastError)());
                }
            }

            su_reduce_scatter(grid, d_w_send.ptr(), d_w_recv.ptr(), max_seg_words, /*row=*/false);

            // Scatter received active blocks (target_p == myrow) directly into NearWStore or W_dev.
            if (near_w) {
                std::vector<NearCopyDesc> sdescs;
                size_t max_aw = 0;
                const size_t n_c = sc.local_col_atoms.size();
                for (const auto &cp : active_pairs) {
                    if (cp.target_p != myrow) continue;
                    for (const auto &at : cp.atoms) {
                        const size_t ri = sc.row_atom_pos.at(at.a);
                        const size_t ci = sc.col_atom_pos.at(at.b);
                        sdescs.push_back({at.seg_off, near_w->block_off[ri * n_c + ci], at.u_a, at.u_b});
                        max_aw = std::max(max_aw, size_t(at.u_a) * size_t(at.u_b));
                    }
                }
                if (!sdescs.empty()) {
                    d_ndescs.upload(sdescs);
                    dim3 blk(grid1d(max_aw), static_cast<unsigned int>(std::min<size_t>(sdescs.size(), 65535u)));
                    GPU_LAUNCH(su_copy_flat_blocks, blk, 256, 0, 0,
                               d_w_recv.ptr(), near_w->data.ptr(), d_ndescs.ptr(), sdescs.size(), 0);
                    check(GPU_RUNTIME(GetLastError)());
                }
            } else if (w_dev) {
                std::vector<BlockPackDesc> sdescs;
                size_t max_aw = 0;
                for (const auto &cp : active_pairs) {
                    if (cp.target_p != myrow) continue;
                    for (const auto &at : cp.atoms) {
                        const size_t ri = sc.row_atom_pos.at(at.a);
                        const size_t ci = sc.col_atom_pos.at(at.b);
                        sdescs.push_back({at.seg_off, sc.row_atom_aux_off[ri], sc.col_atom_aux_off[ci], at.u_a, at.u_b});
                        max_aw = std::max(max_aw, size_t(at.u_a) * size_t(at.u_b));
                    }
                }
                if (!sdescs.empty()) {
                    d_bdescs.upload(sdescs);
                    dim3 blk(grid1d(max_aw), static_cast<unsigned int>(std::min<size_t>(sdescs.size(), 65535u)));
                    GPU_LAUNCH(su_unpack_rm_blocks, blk, 256, 0, 0,
                               d_w_recv.ptr(), d_bdescs.ptr(), sdescs.size(), w_dev->ptr(), sc.U_C, 0);
                    check(GPU_RUNTIME(GetLastError)());
                }
            }
            const auto te2 = now();
            if (audit) ms_s2 += std::chrono::duration<double, std::milli>(te2 - ts2).count();
        }
    }
    d_w_small_owned.release();

    const auto tm0 = now();
    if (symmetric_w && do_mirror) mirror_w_upper_device(grid, sc, far, near_w, w_dev);
    const auto tm1 = now();

    if (grid.rank() == 0 && audit) {
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::fprintf(stderr,
                     "GDLA_SPARSE_U_WC step1=%.1fms step2=%.1fms mirror=%.1fms total=%.1fms "
                     "near=%d sym=%d waves=%zu transport=%s\n",
                     ms_s1, ms_s2, ms(tm0, tm1), ms(t0, tm1),
                     int(near_w != nullptr), int(symmetric_w),
                     (max_per_q + w_cl - 1) / w_cl, su_transport_label(grid));
    }
}

} // namespace sparse_u_gpu

SparseUPlanHandle build_sparse_u_plan_device(const Grid &grid, const SuperAtomCache &cache,
                                             const SparseUInput &input, SparseUMode mode,
                                             double *out_density) {
    if (out_density) *out_density = 1.0;
    if (!sparse_u_gpu::env_flag_default("GDLA_SPARSE_U", true)) return {};

    int ok = 1;
    if (!cache || input.n_small <= 0 || input.n_large <= 0 || input.mb <= 0 || input.nb <= 0) ok = 0;
    if (ok && (input.nprows != grid.nrows() || input.npcols != grid.ncols() ||
               input.myprow != grid.myrow() || input.mypcol != grid.mycol())) ok = 0;
    if (ok && (input.n_loc > 0 && (!input.col_ptr || !input.row_idx || !input.values))) ok = 0;
    if (ok && static_cast<size_t>(input.atom_large_range.size()) != cache->n_atoms) ok = 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, grid.comm());
    if (!ok) return {};

    const auto &sc = *cache;
    const int nr = grid.nrows(), nc = grid.ncols();
    const int myrow = grid.myrow(), mycol = grid.mycol();
    const int M = sc.num_clusters();

    // Map every global large index -> (cluster_id, u_in_cluster) and validate atom sizes match sc.aux_sizes.
    std::vector<int> col_to_cl(input.n_large, -1);
    std::vector<int> col_to_u(input.n_large, 0);
    int range_ok = 1;
    for (const auto &kv : input.atom_large_range) {
        const int atom = kv.first;
        const int off = kv.second.first;
        const int sz = kv.second.second;
        auto it_cl = sc.part.atom_to_cluster.find(atom);
        auto it_aux = sc.aux_sizes.find(atom);
        if (it_cl == sc.part.atom_to_cluster.end() || it_aux == sc.aux_sizes.end() ||
            static_cast<int>(it_aux->second) != sz || off < 0 || off + sz > input.n_large) {
            range_ok = 0;
            break;
        }
        const int cid = it_cl->second;
        const int cl_u_off = static_cast<int>(sc.part.atom_aux_off.at(atom));
        for (int u = 0; u < sz; ++u) {
            col_to_cl[off + u] = cid;
            col_to_u[off + u] = cl_u_off + u;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &range_ok, 1, MPI_INT, MPI_MIN, grid.comm());
    if (!range_ok) return {};

    const uint64_t loc_nnz = (input.n_loc > 0 && input.col_ptr) ? static_cast<uint64_t>(input.col_ptr[input.n_loc]) : 0;
    uint64_t glo_nnz = 0;
    MPI_Allreduce(&loc_nnz, &glo_nnz, 1, MPI_UINT64_T, MPI_SUM, grid.comm());
    const double density = static_cast<double>(glo_nnz) /
                           std::max(1.0, static_cast<double>(input.n_small) * static_cast<double>(input.n_large));
    if (out_density) *out_density = density;

    const bool force = sparse_u_gpu::env_flag_default("GDLA_SPARSE_U_FORCE", false);
    const double max_dens = sparse_u_gpu::env_double_default("GDLA_SPARSE_U_MAX_DENS", 0.35);
    if (!force && density > max_dens) return {};

    const auto t0 = std::chrono::steady_clock::now();
    auto plan = std::make_shared<SparseUPlanImpl>();
    plan->mode = mode;
    plan->nr = nr;
    plan->nc = nc;
    plan->myrow = myrow;
    plan->mycol = mycol;
    plan->n_small = input.n_small;
    plan->n_large = input.n_large;
    plan->mb = input.mb;
    plan->nb = input.nb;
    plan->m_s_loc = sparse_u_gpu::numroc_local(input.n_small, input.mb, myrow, nr);
    plan->n_s_loc = sparse_u_gpu::numroc_local(input.n_small, input.nb, mycol, nc);
    plan->m_s_by_row.resize(nr);
    plan->n_s_by_col.resize(nc);
    for (int p = 0; p < nr; ++p) {
        plan->m_s_by_row[p] = sparse_u_gpu::numroc_local(input.n_small, input.mb, p, nr);
        plan->m_s_max = std::max(plan->m_s_max, plan->m_s_by_row[p]);
    }
    for (int q = 0; q < nc; ++q) {
        plan->n_s_by_col[q] = sparse_u_gpu::numroc_local(input.n_small, input.nb, q, nc);
        plan->n_s_max = std::max(plan->n_s_max, plan->n_s_by_col[q]);
    }
    plan->num_clusters = M;
    plan->density = density;

    const int mb = input.mb, nb = input.nb;
    const auto global_small_row = [&](int lr) {
        return (lr / mb) * (nr * mb) + myrow * mb + (lr % mb);
    };
    const auto global_large_col = [&](int lc) {
        return (lc / nb) * (nc * nb) + mycol * nb + (lc % nb);
    };
    auto pack_key = [](int slot, int s_idx, int u_in_cl) -> uint64_t {
        return (static_cast<uint64_t>(slot) << 36) |
               (static_cast<uint64_t>(s_idx) << 18) |
               static_cast<uint64_t>(u_in_cl);
    };

    if (mode == SparseUMode::Chi0Shrink) {
        const int n_rc = static_cast<int>(sc.row_clusters.size());
        const int n_cc = static_cast<int>(sc.col_clusters.size());

        // 1. Build chi_row: rank (myrow, mycol) owns all clusters ca with ca % nr == myrow, for all p_row in [0, nr).
        {
            std::vector<std::vector<uint64_t>> sk(nr);
            std::vector<std::vector<double>> sv(nr);
            for (int lc = 0; lc < input.n_loc; ++lc) {
                const int gl = global_large_col(lc);
                const int cid = col_to_cl[gl];
                if (cid < 0) continue;
                const int dst_p = cid % nr;
                const int ri_at_dst = cid / nr; // row_cluster_pos on dst_p
                const int u_cl = col_to_u[gl];
                const int slot = myrow * n_rc + ri_at_dst; // wait: n_rc may vary across dst_p!
                (void)slot;
                const size_t p0 = input.col_ptr[lc];
                const size_t p1 = input.col_ptr[lc + 1];
                // Encode (myrow, cid) -> unpack slot on receiver using sc.row_cluster_pos[cid]!
                const int raw_slot = myrow * M + cid;
                for (size_t p = p0; p < p1; ++p) {
                    const double v = input.values[p];
                    if (v == 0.0) continue;
                    sk[dst_p].push_back(pack_key(raw_slot, input.row_idx[p], u_cl));
                    sv[dst_p].push_back(v);
                }
            }
            std::vector<uint64_t> rk1, rk2;
            std::vector<double> rv1, rv2;
            sparse_u_gpu::mpi_alltoallv_chunked(grid.panel_group(false), MPI_UINT64_T, sk, rk1);
            sparse_u_gpu::mpi_alltoallv_chunked(grid.panel_group(false), MPI_DOUBLE, sv, rv1);
            std::vector<std::vector<uint64_t>>().swap(sk);
            std::vector<std::vector<double>>().swap(sv);
            sparse_u_gpu::mpi_allgatherv_chunked(grid.panel_group(true), MPI_UINT64_T, rk1, rk2);
            sparse_u_gpu::mpi_allgatherv_chunked(grid.panel_group(true), MPI_DOUBLE, rv1, rv2);
            std::vector<uint64_t>().swap(rk1);
            std::vector<double>().swap(rv1);

            // Remap raw_slot = src_p * M + cid -> compact slot = src_p * n_rc + sc.row_cluster_pos[cid].
            for (size_t i = 0; i < rk2.size(); ++i) {
                const uint64_t key = rk2[i];
                const int raw_slot = static_cast<int>(key >> 36);
                const int src_p = raw_slot / M;
                const int cid = raw_slot % M;
                const int ri = sc.row_cluster_pos[cid];
                const int slot = src_p * n_rc + ri;
                rk2[i] = (static_cast<uint64_t>(slot) << 36) | (key & 0xFFFFFFFFFull);
            }
            std::vector<int> slot_u(nr * n_rc, 0);
            for (int p = 0; p < nr; ++p)
                for (int ri = 0; ri < n_rc; ++ri)
                    slot_u[p * n_rc + ri] = static_cast<int>(sc.part.clusters[sc.row_clusters[ri]].aux_total);
            plan->chi_row.build_from_triples(nr * n_rc, slot_u, plan->m_s_max, false, rk2, rv2);
        }

        // 2. Build chi_col: rank (myrow, mycol) owns all clusters cb with cb % nc == mycol, for all q_col in [0, nc).
        {
            std::vector<std::vector<uint64_t>> sk(nc);
            std::vector<std::vector<double>> sv(nc);
            for (int lc = 0; lc < input.n_loc; ++lc) {
                const int gl = global_large_col(lc);
                const int cid = col_to_cl[gl];
                if (cid < 0) continue;
                const int dst_q = cid % nc;
                const int u_cl = col_to_u[gl];
                const size_t p0 = input.col_ptr[lc];
                const size_t p1 = input.col_ptr[lc + 1];
                for (size_t p = p0; p < p1; ++p) {
                    const double v = input.values[p];
                    if (v == 0.0) continue;
                    const int gs = global_small_row(input.row_idx[p]);
                    const int q_col = (gs / nb) % nc;
                    const int lc_s = (gs / (nc * nb)) * nb + (gs % nb);
                    const int raw_slot = q_col * M + cid;
                    sk[dst_q].push_back(pack_key(raw_slot, lc_s, u_cl));
                    sv[dst_q].push_back(v);
                }
            }
            std::vector<uint64_t> rk1, rk2;
            std::vector<double> rv1, rv2;
            sparse_u_gpu::mpi_alltoallv_chunked(grid.panel_group(true), MPI_UINT64_T, sk, rk1);
            sparse_u_gpu::mpi_alltoallv_chunked(grid.panel_group(true), MPI_DOUBLE, sv, rv1);
            std::vector<std::vector<uint64_t>>().swap(sk);
            std::vector<std::vector<double>>().swap(sv);
            sparse_u_gpu::mpi_allgatherv_chunked(grid.panel_group(false), MPI_UINT64_T, rk1, rk2);
            sparse_u_gpu::mpi_allgatherv_chunked(grid.panel_group(false), MPI_DOUBLE, rv1, rv2);
            std::vector<uint64_t>().swap(rk1);
            std::vector<double>().swap(rv1);

            for (size_t i = 0; i < rk2.size(); ++i) {
                const uint64_t key = rk2[i];
                const int raw_slot = static_cast<int>(key >> 36);
                const int q_col = raw_slot / M;
                const int cid = raw_slot % M;
                const int ci = sc.col_cluster_pos[cid];
                const int slot = q_col * n_cc + ci;
                rk2[i] = (static_cast<uint64_t>(slot) << 36) | (key & 0xFFFFFFFFFull);
            }
            std::vector<int> slot_u(nc * n_cc, 0);
            for (int q = 0; q < nc; ++q)
                for (int ci = 0; ci < n_cc; ++ci)
                    slot_u[q * n_cc + ci] = static_cast<int>(sc.part.clusters[sc.col_clusters[ci]].aux_total);
            plan->chi_col.build_from_triples(nc * n_cc, slot_u, plan->n_s_max, false, rk2, rv2);
        }
    } else {
        std::vector<int> cl_u(M, 0);
        for (int c = 0; c < M; ++c) cl_u[c] = static_cast<int>(sc.part.clusters[c].aux_total);

        // 1. Build wc_row: all nonzeros with p_row == myrow across all large cols (1 Allgatherv on row_comm).
        {
            std::vector<uint64_t> lk, gk;
            std::vector<double> lv, gv;
            lk.reserve(loc_nnz);
            lv.reserve(loc_nnz);
            for (int lc = 0; lc < input.n_loc; ++lc) {
                const int gl = global_large_col(lc);
                const int cid = col_to_cl[gl];
                if (cid < 0) continue;
                const int u_cl = col_to_u[gl];
                const size_t p0 = input.col_ptr[lc];
                const size_t p1 = input.col_ptr[lc + 1];
                for (size_t p = p0; p < p1; ++p) {
                    const double v = input.values[p];
                    if (v == 0.0) continue;
                    lk.push_back(pack_key(cid, input.row_idx[p], u_cl));
                    lv.push_back(v);
                }
            }
            sparse_u_gpu::mpi_allgatherv_chunked(grid.panel_group(true), MPI_UINT64_T, lk, gk);
            sparse_u_gpu::mpi_allgatherv_chunked(grid.panel_group(true), MPI_DOUBLE, lv, gv);
            std::vector<uint64_t>().swap(lk);
            std::vector<double>().swap(lv);
            plan->wc_row.build_from_triples(M, cl_u, plan->m_s_loc, /*transpose_u_first=*/false, gk, gv);
        }

        // 2. Build wc_col: all nonzeros with q_col(gs) == mycol across all large cols (Alltoallv row + Allgatherv col).
        {
            std::vector<std::vector<uint64_t>> sk(nc);
            std::vector<std::vector<double>> sv(nc);
            for (int lc = 0; lc < input.n_loc; ++lc) {
                const int gl = global_large_col(lc);
                const int cid = col_to_cl[gl];
                if (cid < 0) continue;
                const int u_cl = col_to_u[gl];
                const size_t p0 = input.col_ptr[lc];
                const size_t p1 = input.col_ptr[lc + 1];
                for (size_t p = p0; p < p1; ++p) {
                    const double v = input.values[p];
                    if (v == 0.0) continue;
                    const int gs = global_small_row(input.row_idx[p]);
                    const int q_col = (gs / nb) % nc;
                    const int lc_s = (gs / (nc * nb)) * nb + (gs % nb);
                    sk[q_col].push_back(pack_key(cid, lc_s, u_cl));
                    sv[q_col].push_back(v);
                }
            }
            std::vector<uint64_t> rk1, rk2;
            std::vector<double> rv1, rv2;
            sparse_u_gpu::mpi_alltoallv_chunked(grid.panel_group(true), MPI_UINT64_T, sk, rk1);
            sparse_u_gpu::mpi_alltoallv_chunked(grid.panel_group(true), MPI_DOUBLE, sv, rv1);
            std::vector<std::vector<uint64_t>>().swap(sk);
            std::vector<std::vector<double>>().swap(sv);
            sparse_u_gpu::mpi_allgatherv_chunked(grid.panel_group(false), MPI_UINT64_T, rk1, rk2);
            sparse_u_gpu::mpi_allgatherv_chunked(grid.panel_group(false), MPI_DOUBLE, rv1, rv2);
            std::vector<uint64_t>().swap(rk1);
            std::vector<double>().swap(rv1);
            plan->wc_col.build_from_triples(M, cl_u, plan->n_s_loc, /*transpose_u_first=*/true, rk2, rv2);
        }
    }

#ifdef __GLIBC__
    malloc_trim(0);
#endif
    if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT")) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const size_t bytes = (mode == SparseUMode::Chi0Shrink)
                                 ? (plan->chi_row.device_bytes() + plan->chi_col.device_bytes())
                                 : (plan->wc_row.device_bytes() + plan->wc_col.device_bytes());
        std::fprintf(stderr,
                     "GDLA_SPARSE_U_PLAN mode=%s M=%d dens=%.3f%% dev_MB=%.1f init=%.1fms transport=%s\n",
                     mode == SparseUMode::Chi0Shrink ? "chi0" : "wc",
                     M, 100.0 * density, bytes / 1048576.0, ms,
                     sparse_u_gpu::su_transport_label(grid));
    }
    return plan;
}

void chi0_superatom_shrink_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                  const std::map<int, std::array<double, 3>> &positions,
                                  const Map &c, const Map &positive, const Map &negative,
                                  int target_cluster_size, SuperAtomCache &cache,
                                  const SparseUPlanHandle &plan, double factor,
                                  double *chi0_small_out, int lld_out) {
    if (!plan || plan->mode != SparseUMode::Chi0Shrink)
        throw std::invalid_argument("chi0_superatom_shrink_device requires a Chi0Shrink SparseUPlanHandle");
    detail::check_basis(grid, ao, aux);
    if (!cache || !c.empty()) detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, positive, ao, aux, 'G');
    detail::check_field(grid, negative, ao, aux, 'G');
    DevicePanelScope collectives(grid);
    run_sweep(grid, "super-atom chi0 GPU-direct shrink", [&] {
        const auto t0 = std::chrono::steady_clock::now();
        SuperAtomCoefficients &sc = superatom_gpu::ensure_cache(grid, ao, aux, positions, c, target_cluster_size, cache);
        const auto t_cache = std::chrono::steady_clock::now();

        Buffer<double> chi0_dev;
        chi0_dev.reserve(sc.U_R * sc.U_C);
        if (sc.U_R * sc.U_C > 0)
            check(GPU_RUNTIME(Memset)(chi0_dev.ptr(), 0, sc.U_R * sc.U_C * sizeof(double)));

        bool upper_only = false;
        double ms_x = 0.0, ms_cross = 0.0, ms_direct = 0.0;
        size_t n_windows = 0, y_chunks = 0;
        {
            Buffer<double> Gp_dev, Gn_dev;
            superatom_gpu::upload_matrix_2d(grid, sc, positive, false, Gp_dev);
            superatom_gpu::upload_matrix_2d(grid, sc, negative, false, Gn_dev);

            upper_only = !experiment_flag("GDLA_SUPERATOM_NO_UPPER") &&
                chi0_symmetric_g(grid, ao, positive, negative, sc.c_norm);

            superatom_gpu::Workspace ws;
            ws.sub_audit = experiment_flag("GDLA_SUPERATOM_SUBTIMING");
            const auto windows = superatom_gpu::column_windows(grid, sc, 2, size_t(5) << 29);
            n_windows = windows.size();

            Buffer<double> X_dev[2], Y_dev[2];
            const Buffer<double> *G_x[2] = {&Gn_dev, &Gp_dev}, *G_y[2] = {&Gp_dev, &Gn_dev};
            const Buffer<double> *X_const[2] = {&X_dev[0], &X_dev[1]};
            Buffer<double> *X_mut[2] = {&X_dev[0], &X_dev[1]}, *Y_mut[2] = {&Y_dev[0], &Y_dev[1]};
            Buffer<double> *Chi_arr[2] = {&chi0_dev, &chi0_dev};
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
            // Gp_dev, Gn_dev, X_dev, Y_dev, and ws all release here BEFORE shrink allocates scratch!
        }

        const auto t_comp = std::chrono::steady_clock::now();
        sparse_u_gpu::shrink_chi0_device_impl(grid, sc, *plan, chi0_dev, upper_only, factor,
                                              chi0_small_out, lld_out, /*consume_chi0_dev=*/true);
        const auto t_end = std::chrono::steady_clock::now();

        if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT")) {
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::fprintf(stderr,
                         "GDLA_SUPERATOM_CHI0_SHRINK N=%zu M=%d windows=%zu y_chunks=%zu upper=%d "
                         "cache=%.1fms X=%.1fms Y+cross=%.1fms direct=%.1fms shrink=%.1fms total=%.1fms\n",
                         sc.n_atoms, sc.num_clusters(), n_windows, y_chunks, int(upper_only),
                         ms(t0, t_cache), ms_x, ms_cross, ms_direct, ms(t_comp, t_end), ms(t0, t_end));
        }
    });
}

void contract_superatom_pair_from_small_w_device(
    const Grid &grid, const Sizes &ao, const Sizes &aux,
    const std::map<int, std::array<double, 3>> &positions,
    const Map &c, const SparseUPlanHandle &plan,
    const double *w_small_ptr, int lld_s, bool w_small_on_device, bool symmetric_w,
    const Map *w_far_map, const Map &g0, const Map &g1,
    std::array<Map, 2> &sigma, int target_cluster_size, SuperAtomCache &cache,
    const std::function<void()> &on_w_small_consumed) {
    if (!plan || plan->mode != SparseUMode::WcUnfold)
        throw std::invalid_argument("contract_superatom_pair_from_small_w_device requires a WcUnfold SparseUPlanHandle");
    detail::check_basis(grid, ao, aux);
    if (!cache || !c.empty()) detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, g0, ao, aux, 'G');
    detail::check_field(grid, g1, ao, aux, 'G');
    DevicePanelScope collectives(grid);
    run_sweep(grid, "super-atom paired CWCG from small W", [&] {
        const auto t0 = std::chrono::steady_clock::now();
        SuperAtomCoefficients &sc = superatom_gpu::ensure_cache(grid, ao, aux, positions, c, target_cluster_size, cache);
        const auto t_cache = std::chrono::steady_clock::now();

        Buffer<double> W_dev;
        superatom_gpu::NearWStore near_w;
        Buffer<double> w_far;

        const int far_rank = (w_far_map && sc.far_w) ? sc.far_w->rank : superatom_gpu::far_w_rank(grid);
        const bool use_far = far_rank > 0 && superatom_gpu::has_any_far_pair(grid, sc);
        if (w_far_map && (!use_far || !sc.far_w || !sc.far_w->any))
            throw std::logic_error("Split GPU-direct W contraction requires cached active FarW");

        const superatom_gpu::FarW *far = nullptr;
        if (use_far && w_far_map) {
            far = sc.far_w.get();
            // Unfold near blocks directly on GPU into NearWStore; scratch releases before G upload.
            sparse_u_gpu::unfold_w_device_impl(grid, sc, *plan, w_small_ptr, lld_s,
                                               w_small_on_device, symmetric_w, far, &near_w, nullptr);
            if (on_w_small_consumed) {
                check(GPU_RUNTIME(DeviceSynchronize)());
                on_w_small_consumed();
            }
            superatom_gpu::upload_matrix_2d(grid, *far->coefficients, *w_far_map, true, w_far, true);
            superatom_gpu::subtract_far_from_near_w(sc, *far, w_far, near_w);
        } else {
            // Unfold full W_dev directly on GPU (tau=0 FarW build or non-FarW run).
            sparse_u_gpu::unfold_w_device_impl(grid, sc, *plan, w_small_ptr, lld_s,
                                               w_small_on_device, symmetric_w, nullptr, nullptr, &W_dev);
            if (on_w_small_consumed) {
                check(GPU_RUNTIME(DeviceSynchronize)());
                on_w_small_consumed();
            }
            if (use_far) {
                if (!sc.far_w || sc.far_w->rank != far_rank)
                    sc.far_w = superatom_gpu::make_far_w(grid, sc, ao, aux, positions, {}, far_rank, W_dev.ptr());
                far = sc.far_w && sc.far_w->any ? sc.far_w.get() : nullptr;
                if (far) {
                    superatom_gpu::split_far_w_from_device(sc, *far, W_dev.ptr(), near_w, w_far);
                    W_dev.release();
                }
            } else if (!far_rank) {
                sc.far_w.reset();
            } else if (!sc.far_w || sc.far_w->rank != far_rank) {
                auto empty_far = std::make_shared<superatom_gpu::FarW>();
                empty_far->rank = far_rank;
                empty_far->any = false;
                sc.far_w = std::move(empty_far);
            }
        }
        if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT") && far) {
            const size_t dense_bytes = sc.U_R * sc.U_C * sizeof(double);
            const size_t near_bytes = near_w.total_words * sizeof(double);
            const size_t far_bytes = far->coefficients->U_R * far->coefficients->U_C * sizeof(double);
            std::fprintf(stderr, "GDLA_SPARSE_W rank=0 dense_MB=%.1f near_MB=%.1f far_MB=%.1f ratio=%.3f\n",
                         dense_bytes / 1048576.0, near_bytes / 1048576.0, far_bytes / 1048576.0,
                         dense_bytes ? double(near_bytes + far_bytes) / double(dense_bytes) : 0.0);
        }
        const auto t_upload = std::chrono::steady_clock::now();

        Buffer<double> G_dev[2], Sigma_dev[2];
        const Map *g_maps[2] = {&g0, &g1};
        Map *s_maps[2] = {&sigma[0], &sigma[1]};
        for (int gi = 0; gi < 2; ++gi) {
            superatom_gpu::upload_matrix_2d(grid, sc, *g_maps[gi], false, G_dev[gi]);
            Sigma_dev[gi].reserve(sc.A_R * sc.A_C);
            if (sc.A_R * sc.A_C > 0)
                check(GPU_RUNTIME(Memset)(Sigma_dev[gi].ptr(), 0, sc.A_R * sc.A_C * sizeof(double)));
        }
        check(GPU_RUNTIME(DeviceSynchronize)());
        const auto t_far = std::chrono::steady_clock::now();

        superatom_gpu::contract_cwcg_prepared_impl(grid, sc, target_cluster_size, far, W_dev, near_w, w_far,
                                                   2, G_dev, Sigma_dev, s_maps, t0, t_cache, t_upload, t_far);
    });
}

// ---------- Streamed W-Stage Near/Far Split Accumulator ----------

struct StreamedSplitWImpl {
    int n_slots = 0;
    int far_rank = 0;
    bool layout_ready = false;
    size_t near_upper_words = 0;
    size_t far_upper_words = 0;
    size_t near_max_block_words = 0;
    size_t far_max_block_words = 0;
    std::vector<sparse_u_gpu::NearCopyDesc> near_pack_descs;
    std::vector<sparse_u_gpu::NearCopyDesc> near_unpack_descs;
    std::vector<sparse_u_gpu::BlockPackDesc> far_upper_descs;
    SparseUPlanHandle plan_far;
    std::vector<std::vector<double>> near_bufs;
    std::vector<std::vector<double>> far_bufs;
};

namespace sparse_u_gpu {

// Build compact GPU SparseUPlan for U_Q = U * Q (cluster-diagonal Q_a per atom) directly from
// plan_near (WcUnfold) and the cached FarW basis Q. Runs once after ifreq == 0 builds FarW.
inline SparseUPlanHandle build_far_sparse_u_plan_device(const Grid &grid,
                                                        const SuperAtomCoefficients &sc,
                                                        const superatom_gpu::FarW &far,
                                                        const SparseUPlanImpl &plan_near) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto &small = *far.coefficients;
    const int M = sc.num_clusters();
    const auto handle = sc.blas_ctx.handle();
    const double one = 1.0, zero = 0.0;

    // Gather per-atom Q_a (row-major u_a x f_a) for all clusters 0..M-1.
    std::map<int, std::vector<double>> atom_Q;
    for (int k = 0; k < M; ++k) {
        const int root = (k % sc.nr) * sc.nc + (k % sc.nc);
        for (int atom : sc.part.clusters[k].members) {
            const size_t u = sc.aux_sizes.at(atom);
            const size_t f = small.aux_sizes.at(atom);
            std::vector<double> q(u * f, 0.0);
            if (grid.rank() == root && u * f > 0) {
                const size_t r = sc.row_atom_pos.at(atom);
                check(GPU_RUNTIME(Memcpy)(q.data(), far.row.q.ptr() + far.row.off[r],
                                          u * f * sizeof(double), gpu::device_to_host));
            }
            if (u * f > 0) {
                MPI_Bcast(q.data(), safe_int(u * f, "streamed far plan Q"), MPI_DOUBLE, root, grid.comm());
            }
            atom_Q.emplace(atom, std::move(q));
        }
    }

    auto plan_far = std::make_shared<SparseUPlanImpl>();
    plan_far->mode = SparseUMode::WcUnfold;
    plan_far->nr = plan_near.nr;
    plan_far->nc = plan_near.nc;
    plan_far->myrow = plan_near.myrow;
    plan_far->mycol = plan_near.mycol;
    plan_far->n_small = plan_near.n_small;
    plan_far->n_large = static_cast<int>(small.part.clusters.empty() ? 0 : 0);
    {
        size_t tot_far = 0;
        for (int c = 0; c < M; ++c) tot_far += small.part.clusters[c].aux_total;
        plan_far->n_large = static_cast<int>(tot_far);
    }
    plan_far->mb = plan_near.mb;
    plan_far->nb = plan_near.nb;
    plan_far->m_s_loc = plan_near.m_s_loc;
    plan_far->n_s_loc = plan_near.n_s_loc;
    plan_far->m_s_max = plan_near.m_s_max;
    plan_far->n_s_max = plan_near.n_s_max;
    plan_far->m_s_by_row = plan_near.m_s_by_row;
    plan_far->n_s_by_col = plan_near.n_s_by_col;
    plan_far->num_clusters = M;
    plan_far->density = plan_near.density;

    // Helper: copy device index array verbatim (active small indices per cluster are identical).
    auto copy_idx_table = [&](const CompactUTable &src, CompactUTable &dst, size_t &total_val_words) {
        dst.entries.resize(M);
        total_val_words = 0;
        size_t total_idx = 0;
        for (int c = 0; c < M; ++c) {
            dst.entries[c].k = src.entries[c].k;
            dst.entries[c].u_cl = static_cast<int>(small.part.clusters[c].aux_total);
            dst.entries[c].idx_off = src.entries[c].idx_off;
            dst.entries[c].val_off = total_val_words;
            total_val_words += static_cast<size_t>(dst.entries[c].k) * static_cast<size_t>(dst.entries[c].u_cl);
            if (dst.entries[c].k > 0)
                total_idx = std::max(total_idx, dst.entries[c].idx_off + static_cast<size_t>(dst.entries[c].k));
        }
        if (total_idx > 0) {
            dst.d_idx.reserve(total_idx);
            check(GPU_RUNTIME(Memcpy)(dst.d_idx.ptr(), src.d_idx.ptr(),
                                      total_idx * sizeof(int), gpu::device_to_device));
        }
        if (total_val_words > 0) {
            dst.d_vals.reserve(total_val_words);
            check(GPU_RUNTIME(Memset)(dst.d_vals.ptr(), 0, total_val_words * sizeof(double)));
        }
    };

    size_t row_words = 0, col_words = 0;
    copy_idx_table(plan_near.wc_row, plan_far->wc_row, row_words);
    copy_idx_table(plan_near.wc_col, plan_far->wc_col, col_words);

    Buffer<double> d_q;
    for (int c = 0; c < M; ++c) {
        const auto &er_src = plan_near.wc_row.entries[c];
        const auto &er_dst = plan_far->wc_row.entries[c];
        const auto &ec_src = plan_near.wc_col.entries[c];
        const auto &ec_dst = plan_far->wc_col.entries[c];
        if (er_src.k == 0 && ec_src.k == 0) continue;

        const size_t u_cl = sc.part.clusters[c].aux_total;
        const size_t f_cl = small.part.clusters[c].aux_total;
        for (int atom : sc.part.clusters[c].members) {
            const size_t u_a = sc.aux_sizes.at(atom);
            const size_t f_a = small.aux_sizes.at(atom);
            const size_t u_off = sc.part.atom_aux_off.at(atom);
            const size_t f_off = small.part.atom_aux_off.at(atom);
            if (u_a == 0 || f_a == 0) continue;
            const auto &hq = atom_Q.at(atom);
            d_q.upload(hq);

            // wc_row: src is col-major (k_r x u_cl), Q_a is row-major (u_a x f_a) == col-major (f_a x u_a)^T.
            // dst_atom(k_r x f_a) = src_atom(k_r x u_a) * (Q_a^T)^T.
            if (er_src.k > 0) {
                const size_t k_r = static_cast<size_t>(er_src.k);
                const double *src_p = plan_near.wc_row.d_vals.ptr() + er_src.val_off + u_off * k_r;
                double *dst_p = plan_far->wc_row.d_vals.ptr() + er_dst.val_off + f_off * k_r;
                blas(GPU_BLAS(Dgemm)(handle, gpu::no_transpose, gpu::transpose,
                                     safe_int(k_r, "far_u_r m"), safe_int(f_a, "far_u_r n"),
                                     safe_int(u_a, "far_u_r k"),
                                     &one, src_p, safe_int(k_r, "far_u_r lda"),
                                     d_q.ptr(), safe_int(f_a, "far_u_r ldb"),
                                     &zero, dst_p, safe_int(k_r, "far_u_r ldc")));
            }
            // wc_col: src is col-major (u_cl x k_c), dst is col-major (f_cl x k_c).
            // dst_atom(f_a x k_c, ld=f_cl) = Q_a^T(f_a x u_a, ld=f_a) * src_atom(u_a x k_c, ld=u_cl).
            if (ec_src.k > 0) {
                const size_t k_c = static_cast<size_t>(ec_src.k);
                const double *src_p = plan_near.wc_col.d_vals.ptr() + ec_src.val_off + u_off;
                double *dst_p = plan_far->wc_col.d_vals.ptr() + ec_dst.val_off + f_off;
                blas(GPU_BLAS(Dgemm)(handle, gpu::no_transpose, gpu::no_transpose,
                                     safe_int(f_a, "far_u_c m"), safe_int(k_c, "far_u_c n"),
                                     safe_int(u_a, "far_u_c k"),
                                     &one, d_q.ptr(), safe_int(f_a, "far_u_c lda"),
                                     src_p, safe_int(u_cl, "far_u_c ldb"),
                                     &zero, dst_p, safe_int(f_cl, "far_u_c ldc")));
            }
        }
    }
    check(GPU_RUNTIME(DeviceSynchronize)());
    if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT")) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const size_t bytes = plan_far->wc_row.device_bytes() + plan_far->wc_col.device_bytes();
        std::fprintf(stderr, "GDLA_STREAM_SPLIT_FAR_PLAN M=%d rank=%d dev_MB=%.1f init=%.1fms\n",
                     M, far.rank, bytes / 1048576.0, ms);
    }
    return plan_far;
}

inline void init_streamed_upper_layout(const SuperAtomCoefficients &sc,
                                       const superatom_gpu::FarW &far,
                                       const superatom_gpu::NearWStore &near_w,
                                       StreamedSplitWImpl &st) {
    const auto &small = *far.coefficients;
    const size_t n_r = sc.local_row_atoms.size();
    const size_t n_c = sc.local_col_atoms.size();
    st.near_pack_descs.clear();
    st.near_unpack_descs.clear();
    st.near_upper_words = 0;
    st.near_max_block_words = 0;
    for (size_t r = 0; r < n_r; ++r) {
        const int a = sc.local_row_atoms[r];
        const int ca = sc.part.atom_to_cluster.at(a);
        const int u_a = sc.row_atom_aux[r];
        for (size_t c = 0; c < n_c; ++c) {
            if (!far.near[r * n_c + c]) continue;
            const int b = sc.local_col_atoms[c];
            const int cb = sc.part.atom_to_cluster.at(b);
            if (ca > cb) continue;
            const int u_b = sc.col_atom_aux[c];
            const size_t words = static_cast<size_t>(u_a) * static_cast<size_t>(u_b);
            const size_t nw_off = near_w.block_off[r * n_c + c];
            st.near_pack_descs.push_back({nw_off, st.near_upper_words, u_a, u_b});
            st.near_unpack_descs.push_back({st.near_upper_words, nw_off, u_a, u_b});
            st.near_upper_words += words;
            st.near_max_block_words = std::max(st.near_max_block_words, words);
        }
    }

    st.far_upper_descs.clear();
    st.far_upper_words = 0;
    st.far_max_block_words = 0;
    const size_t n_rc = small.row_clusters.size();
    const size_t n_cc = small.col_clusters.size();
    for (size_t ri = 0; ri < n_rc; ++ri) {
        const int ca = small.row_clusters[ri];
        const int f_a = static_cast<int>(small.part.clusters[ca].aux_total);
        const size_t r0 = small.row_cl_aux_off[ri];
        for (size_t ci = 0; ci < n_cc; ++ci) {
            const int cb = small.col_clusters[ci];
            if (ca > cb) continue;
            const int f_b = static_cast<int>(small.part.clusters[cb].aux_total);
            const size_t c0 = small.col_cl_aux_off[ci];
            const size_t words = static_cast<size_t>(f_a) * static_cast<size_t>(f_b);
            st.far_upper_descs.push_back({st.far_upper_words, r0, c0, f_a, f_b});
            st.far_upper_words += words;
            st.far_max_block_words = std::max(st.far_max_block_words, words);
        }
    }
    st.far_rank = far.rank;
    st.layout_ready = true;
}

} // namespace sparse_u_gpu

bool query_streamed_split_w_stats(const Grid &grid, const SuperAtomCache &cache,
                                  StreamedSplitWStats &stats) {
    stats = StreamedSplitWStats{};
    int ok = cache ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, grid.comm());
    if (!ok) return false;
    const auto &sc = *cache;
    const int far_rank = superatom_gpu::far_w_rank(grid);
    if (far_rank <= 0 || !superatom_gpu::has_any_far_pair(grid, sc)) return false;

    const size_t n_r = sc.local_row_atoms.size();
    const size_t n_c = sc.local_col_atoms.size();
    uint64_t loc_near_pairs = 0, loc_tot_pairs = static_cast<uint64_t>(n_r) * static_cast<uint64_t>(n_c);
    uint64_t loc_near_upper_words = 0, loc_far_upper_words = 0;
    for (size_t r = 0; r < n_r; ++r) {
        const int a = sc.local_row_atoms[r];
        const int ca = sc.part.atom_to_cluster.at(a);
        const size_t u_a = static_cast<size_t>(sc.row_atom_aux[r]);
        const size_t f_a = std::min<size_t>(u_a, static_cast<size_t>(far_rank));
        for (size_t c = 0; c < n_c; ++c) {
            const int b = sc.local_col_atoms[c];
            const int cb = sc.part.atom_to_cluster.at(b);
            const size_t u_b = static_cast<size_t>(sc.col_atom_aux[c]);
            const size_t f_b = std::min<size_t>(u_b, static_cast<size_t>(far_rank));
            const bool is_near = sc.part.atom_c_has(a, b) || sc.part.atom_c_has(b, a);
            if (is_near) ++loc_near_pairs;
            if (ca <= cb) {
                if (is_near) loc_near_upper_words += u_a * u_b;
                loc_far_upper_words += f_a * f_b;
            }
        }
    }
    uint64_t glob[4] = {loc_near_pairs, loc_tot_pairs, loc_near_upper_words, loc_far_upper_words};
    MPI_Allreduce(MPI_IN_PLACE, glob, 4, MPI_UINT64_T, MPI_SUM, grid.comm());
    stats.far_rank = far_rank;
    stats.near_pair_fraction = glob[1] ? static_cast<double>(glob[0]) / static_cast<double>(glob[1]) : 1.0;
    stats.near_upper_gib = static_cast<double>(glob[2]) * sizeof(double) / 1073741824.0;
    stats.far_upper_gib = static_cast<double>(glob[3]) * sizeof(double) / 1073741824.0;
    return true;
}

StreamedSplitWHandle create_streamed_split_w(const Grid &grid, const SuperAtomCache &cache,
                                             int n_freqs) {
    if (!cache || n_freqs <= 0) return {};
    const int far_rank = superatom_gpu::far_w_rank(grid);
    if (far_rank <= 0 || !superatom_gpu::has_any_far_pair(grid, *cache)) return {};
    auto st = std::make_shared<StreamedSplitWImpl>();
    st->n_slots = n_freqs;
    st->far_rank = far_rank;
    st->near_bufs.resize(static_cast<size_t>(n_freqs));
    st->far_bufs.resize(static_cast<size_t>(n_freqs));
    return st;
}

void streamed_split_w_push_freq_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                       const std::map<int, std::array<double, 3>> &positions,
                                       SuperAtomCache &cache,
                                       const SparseUPlanHandle &plan_near,
                                       const StreamedSplitWHandle &streamed,
                                       int ifreq,
                                       const double *w_small_ptr, int lld_s,
                                       bool w_small_on_device, bool symmetric_w) {
    if (!cache || !plan_near || plan_near->mode != SparseUMode::WcUnfold || !streamed)
        throw std::invalid_argument("streamed_split_w_push_freq_device: invalid handles");
    if (ifreq < 0 || ifreq >= streamed->n_slots)
        throw std::out_of_range("streamed_split_w_push_freq_device: ifreq out of range");
    DevicePanelScope collectives(grid);
    run_sweep(grid, "streamed W-stage near/far split", [&] {
        const auto t0 = std::chrono::steady_clock::now();
        auto &sc = *cache;
        const int far_rank = streamed->far_rank;
        superatom_gpu::NearWStore near_w;
        Buffer<double> w_far;

        if (!streamed->layout_ready) {
            Buffer<double> W_dev;
            sparse_u_gpu::unfold_w_device_impl(grid, sc, *plan_near, w_small_ptr, lld_s,
                                               w_small_on_device, symmetric_w, nullptr, nullptr, &W_dev,
                                               /*do_mirror=*/true);
            if (!sc.far_w || sc.far_w->rank != far_rank)
                sc.far_w = superatom_gpu::make_far_w(grid, sc, ao, aux, positions, {}, far_rank, W_dev.ptr());
            if (!sc.far_w || !sc.far_w->any)
                throw std::logic_error("streamed_split_w_push_freq_device: FarW inactive");
            streamed->plan_far = sparse_u_gpu::build_far_sparse_u_plan_device(grid, sc, *sc.far_w, *plan_near);
            superatom_gpu::split_far_w_from_device(sc, *sc.far_w, W_dev.ptr(), near_w, w_far);
            W_dev.release();
            sparse_u_gpu::init_streamed_upper_layout(sc, *sc.far_w, near_w, *streamed);
        } else {
            const auto &far = *sc.far_w;
            // Upper-cluster only unfold for both NearW and w_far (no full W_dev, no mirroring!).
            sparse_u_gpu::unfold_w_device_impl(grid, sc, *plan_near, w_small_ptr, lld_s,
                                               w_small_on_device, /*symmetric_w=*/true, &far, &near_w, nullptr,
                                               /*do_mirror=*/false);
            sparse_u_gpu::unfold_w_device_impl(grid, *far.coefficients, *streamed->plan_far,
                                               w_small_ptr, lld_s, w_small_on_device,
                                               /*symmetric_w=*/true, nullptr, nullptr, &w_far,
                                               /*do_mirror=*/false);
            superatom_gpu::subtract_far_from_near_w(sc, far, w_far, near_w, /*upper_cluster_only=*/true);
        }

        // Pack upper-cluster NearW and w_far to Host buffers for this frequency.
        const auto &small = *sc.far_w->coefficients;
        Buffer<double> d_pack;
        if (streamed->near_upper_words > 0) {
            d_pack.reserve(streamed->near_upper_words);
            Buffer<sparse_u_gpu::NearCopyDesc> d_descs;
            d_descs.upload(streamed->near_pack_descs);
            dim3 blk(sparse_u_gpu::grid1d(streamed->near_max_block_words),
                     static_cast<unsigned int>(std::min<size_t>(streamed->near_pack_descs.size(), 65535u)));
            GPU_LAUNCH(sparse_u_gpu::su_copy_flat_blocks, blk, 256, 0, 0,
                       near_w.data.ptr(), d_pack.ptr(), d_descs.ptr(),
                       streamed->near_pack_descs.size(), 0);
            check(GPU_RUNTIME(GetLastError)());
            streamed->near_bufs[static_cast<size_t>(ifreq)].resize(streamed->near_upper_words);
            check(GPU_RUNTIME(Memcpy)(streamed->near_bufs[static_cast<size_t>(ifreq)].data(),
                                      d_pack.ptr(),
                                      streamed->near_upper_words * sizeof(double),
                                      gpu::device_to_host));
        }
        if (streamed->far_upper_words > 0) {
            d_pack.reserve(streamed->far_upper_words);
            Buffer<sparse_u_gpu::BlockPackDesc> d_descs;
            d_descs.upload(streamed->far_upper_descs);
            dim3 blk(sparse_u_gpu::grid1d(streamed->far_max_block_words),
                     static_cast<unsigned int>(std::min<size_t>(streamed->far_upper_descs.size(), 65535u)));
            GPU_LAUNCH(sparse_u_gpu::su_pack_rm_blocks, blk, 256, 0, 0,
                       w_far.ptr(), small.U_C, d_descs.ptr(),
                       streamed->far_upper_descs.size(), d_pack.ptr());
            check(GPU_RUNTIME(GetLastError)());
            streamed->far_bufs[static_cast<size_t>(ifreq)].resize(streamed->far_upper_words);
            check(GPU_RUNTIME(Memcpy)(streamed->far_bufs[static_cast<size_t>(ifreq)].data(),
                                      d_pack.ptr(),
                                      streamed->far_upper_words * sizeof(double),
                                      gpu::device_to_host));
        }
        if (grid.rank() == 0 && experiment_flag("GDLA_SUPERATOM_AUDIT")) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "GDLA_STREAM_SPLIT_PUSH ifreq=%d near_upper_MB=%.1f far_upper_MB=%.1f time=%.1fms\n",
                         ifreq, streamed->near_upper_words * sizeof(double) / 1048576.0,
                         streamed->far_upper_words * sizeof(double) / 1048576.0, ms);
        }
    });
}

void streamed_split_w_release_device(const StreamedSplitWHandle &streamed) {
    if (streamed) streamed->plan_far.reset();
}

void streamed_split_w_transform_f2t(const StreamedSplitWHandle &streamed,
                                    int n_tau, int n_freqs, const double *weights_rm) {
    if (!streamed || !streamed->layout_ready) return;
    if (n_tau != n_freqs || n_freqs != streamed->n_slots)
        throw std::invalid_argument("streamed_split_w_transform_f2t requires n_tau == n_freqs == n_slots");
    auto transform_inplace = [&](std::vector<std::vector<double>> &bufs, size_t n_elem) {
        if (n_elem == 0) return;
        std::vector<double *> ptrs(static_cast<size_t>(n_freqs));
        for (int k = 0; k < n_freqs; ++k) ptrs[static_cast<size_t>(k)] = bufs[static_cast<size_t>(k)].data();
#pragma omp parallel if (n_elem >= 4096)
        {
            std::vector<double> w(static_cast<size_t>(n_freqs));
#pragma omp for schedule(static)
            for (size_t idx = 0; idx < n_elem; ++idx) {
                for (int k = 0; k < n_freqs; ++k) w[static_cast<size_t>(k)] = ptrs[static_cast<size_t>(k)][idx];
                for (int it = 0; it < n_tau; ++it) {
                    const double *row = weights_rm + static_cast<size_t>(it) * static_cast<size_t>(n_freqs);
                    double acc = 0.0;
                    for (int k = 0; k < n_freqs; ++k) acc += row[k] * w[static_cast<size_t>(k)];
                    ptrs[static_cast<size_t>(it)][idx] = acc;
                }
            }
        }
    };
    transform_inplace(streamed->near_bufs, streamed->near_upper_words);
    transform_inplace(streamed->far_bufs, streamed->far_upper_words);
}

void contract_superatom_pair_from_streamed_split_w_device(
    const Grid &grid, const Sizes &ao, const Sizes &aux,
    const std::map<int, std::array<double, 3>> &positions,
    const Map &c, const StreamedSplitWHandle &streamed,
    int itau, bool consume_slot,
    const Map &g0, const Map &g1,
    std::array<Map, 2> &sigma, int target_cluster_size, SuperAtomCache &cache) {
    if (!streamed || !streamed->layout_ready)
        throw std::invalid_argument("contract_superatom_pair_from_streamed_split_w_device: invalid streamed handle");
    if (itau < 0 || itau >= streamed->n_slots)
        throw std::out_of_range("contract_superatom_pair_from_streamed_split_w_device: itau out of range");
    detail::check_basis(grid, ao, aux);
    if (!cache || !c.empty()) detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, g0, ao, aux, 'G');
    detail::check_field(grid, g1, ao, aux, 'G');
    DevicePanelScope collectives(grid);
    run_sweep(grid, "super-atom paired CWCG from streamed split-W", [&] {
        const auto t0 = std::chrono::steady_clock::now();
        SuperAtomCoefficients &sc = superatom_gpu::ensure_cache(grid, ao, aux, positions, c, target_cluster_size, cache);
        if (!sc.far_w || !sc.far_w->any || sc.far_w->rank != streamed->far_rank)
            throw std::logic_error("Streamed split-W contraction requires matching cached FarW");
        const auto &far = *sc.far_w;
        const auto &small = *far.coefficients;
        const auto t_cache = std::chrono::steady_clock::now();

        Buffer<double> W_dev;
        superatom_gpu::NearWStore near_w;
        Buffer<double> w_far;
        near_w.init(sc, far);
        const size_t w_far_words = small.U_R * small.U_C;
        w_far.reserve(w_far_words);
        if (w_far_words > 0)
            check(GPU_RUNTIME(Memset)(w_far.ptr(), 0, w_far_words * sizeof(double)));

        {
            Buffer<double> d_pack;
            if (streamed->near_upper_words > 0) {
                const auto &h_near = streamed->near_bufs[static_cast<size_t>(itau)];
                if (h_near.size() != streamed->near_upper_words)
                    throw std::logic_error("Streamed split-W near slot already consumed or invalid");
                d_pack.reserve(streamed->near_upper_words);
                check(GPU_RUNTIME(Memcpy)(d_pack.ptr(), h_near.data(),
                                          streamed->near_upper_words * sizeof(double),
                                          gpu::host_to_device));
                Buffer<sparse_u_gpu::NearCopyDesc> d_descs;
                d_descs.upload(streamed->near_unpack_descs);
                dim3 blk(sparse_u_gpu::grid1d(streamed->near_max_block_words),
                         static_cast<unsigned int>(std::min<size_t>(streamed->near_unpack_descs.size(), 65535u)));
                GPU_LAUNCH(sparse_u_gpu::su_copy_flat_blocks, blk, 256, 0, 0,
                           d_pack.ptr(), near_w.data.ptr(), d_descs.ptr(),
                           streamed->near_unpack_descs.size(), 0);
                check(GPU_RUNTIME(GetLastError)());
            }
            if (consume_slot) std::vector<double>().swap(streamed->near_bufs[static_cast<size_t>(itau)]);
            if (streamed->far_upper_words > 0) {
                const auto &h_far = streamed->far_bufs[static_cast<size_t>(itau)];
                if (h_far.size() != streamed->far_upper_words)
                    throw std::logic_error("Streamed split-W far slot already consumed or invalid");
                d_pack.reserve(streamed->far_upper_words);
                check(GPU_RUNTIME(Memcpy)(d_pack.ptr(), h_far.data(),
                                          streamed->far_upper_words * sizeof(double),
                                          gpu::host_to_device));
                Buffer<sparse_u_gpu::BlockPackDesc> d_descs;
                d_descs.upload(streamed->far_upper_descs);
                dim3 blk(sparse_u_gpu::grid1d(streamed->far_max_block_words),
                         static_cast<unsigned int>(std::min<size_t>(streamed->far_upper_descs.size(), 65535u)));
                GPU_LAUNCH(sparse_u_gpu::su_unpack_rm_blocks, blk, 256, 0, 0,
                           d_pack.ptr(), d_descs.ptr(), streamed->far_upper_descs.size(),
                           w_far.ptr(), small.U_C, 0);
                check(GPU_RUNTIME(GetLastError)());
            }
            if (consume_slot) std::vector<double>().swap(streamed->far_bufs[static_cast<size_t>(itau)]);
        }
        sparse_u_gpu::mirror_w_upper_device(grid, sc, &far, &near_w, nullptr);
        sparse_u_gpu::mirror_w_upper_device(grid, small, nullptr, nullptr, &w_far);
        const auto t_upload = std::chrono::steady_clock::now();

        Buffer<double> G_dev[2], Sigma_dev[2];
        const Map *g_maps[2] = {&g0, &g1};
        Map *s_maps[2] = {&sigma[0], &sigma[1]};
        for (int gi = 0; gi < 2; ++gi) {
            superatom_gpu::upload_matrix_2d(grid, sc, *g_maps[gi], false, G_dev[gi]);
            Sigma_dev[gi].reserve(sc.A_R * sc.A_C);
            if (sc.A_R * sc.A_C > 0)
                check(GPU_RUNTIME(Memset)(Sigma_dev[gi].ptr(), 0, sc.A_R * sc.A_C * sizeof(double)));
        }
        check(GPU_RUNTIME(DeviceSynchronize)());
        const auto t_far = std::chrono::steady_clock::now();

        superatom_gpu::contract_cwcg_prepared_impl(grid, sc, target_cluster_size, &far, W_dev, near_w, w_far,
                                                   2, G_dev, Sigma_dev, s_maps, t0, t_cache, t_upload, t_far);
    });
}

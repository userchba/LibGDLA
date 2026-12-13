// 3D J-parallel distributed Real FP64 Gamma-point Paired CWCG Term 22.
// Included inside the GPU backend's anonymous namespace after mpi_dense_products.inc.

struct Term22Profile {
    bool summary = false;
    bool enabled = false;
    bool is_3d = false;
    bool c_cache_hit = false;
    int pa = 1, pb = 1, pj = 1;
    const char *map_name = "2d";
    int panel_width = 0;
    int nn_products = 0;
    double total_cwcg_ms = 0.0;
    double term22_ms = 0.0;
    double x_redist_ms = 0.0;
    double x_comm_ms = 0.0;
    double c_redist_ms = 0.0;
    double c_comm_ms = 0.0;
    double w_repl_ms = 0.0;
    double pack_ms = 0.0;
    double wc_gemm_ms = 0.0;
    double final_gemm_ms = 0.0;
    double sigma_reduce_ms = 0.0;
    size_t x_redist_recv_bytes = 0, x_redist_send_bytes = 0;
    size_t x_comm_recv_bytes = 0, x_comm_send_bytes = 0;
    size_t c_redist_recv_bytes = 0, c_redist_send_bytes = 0;
    size_t c_comm_recv_bytes = 0, c_comm_send_bytes = 0;
    size_t w_repl_recv_bytes = 0, w_repl_send_bytes = 0;
    size_t sigma_reduce_recv_bytes = 0, sigma_reduce_send_bytes = 0;
    size_t peak_used_bytes = 0;
    size_t total_vram_bytes = 0;

    void sample_vram() {
        if (!summary) return;
        size_t free_b = 0, total_b = 0;
        if (GPU_RUNTIME(MemGetInfo)(&free_b, &total_b) == gpu::success) {
            total_vram_bytes = total_b;
            const size_t used_b = total_b > free_b ? total_b - free_b : 0;
            if (used_b > peak_used_bytes) peak_used_bytes = used_b;
        }
    }

    template <class Fn>
    double measure(Fn &&fn) {
        if (!enabled) {
            fn();
            return 0.0;
        }
        check(GPU_RUNTIME(DeviceSynchronize)());
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        check(GPU_RUNTIME(DeviceSynchronize)());
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void report(const Grid &grid, int n, bool term22_only) const {
        if (!summary) return;
        double t_local[11] = {
            total_cwcg_ms, term22_ms, x_redist_ms, x_comm_ms, c_redist_ms,
            c_comm_ms, w_repl_ms, pack_ms, wc_gemm_ms, final_gemm_ms, sigma_reduce_ms
        };
        double t_max[11]{};
        MPI_Reduce(t_local, t_max, 11, MPI_DOUBLE, MPI_MAX, 0, grid.comm());

        const double recv_total = double(x_redist_recv_bytes + x_comm_recv_bytes +
            c_redist_recv_bytes + c_comm_recv_bytes + w_repl_recv_bytes + sigma_reduce_recv_bytes);
        const double send_total = double(x_redist_send_bytes + x_comm_send_bytes +
            c_redist_send_bytes + c_comm_send_bytes + w_repl_send_bytes + sigma_reduce_send_bytes);
        double b_local[9] = {
            double(x_redist_recv_bytes), double(x_comm_recv_bytes),
            double(c_redist_recv_bytes), double(c_comm_recv_bytes),
            double(w_repl_recv_bytes), double(sigma_reduce_recv_bytes),
            recv_total, send_total, double(peak_used_bytes)
        };
        double b_max[9]{}, b_sum[9]{};
        MPI_Reduce(b_local, b_max, 9, MPI_DOUBLE, MPI_MAX, 0, grid.comm());
        MPI_Reduce(b_local, b_sum, 9, MPI_DOUBLE, MPI_SUM, 0, grid.comm());
        int nn_sum = 0;
        MPI_Reduce(&nn_products, &nn_sum, 1, MPI_INT, MPI_SUM, 0, grid.comm());
        if (grid.rank() == 0) {
            const double inv_p = 1.0 / double(grid.size());
            constexpr double MiB = 1024.0 * 1024.0;
            std::fprintf(stderr,
                "GDLA_TERM22_PROFILE mode=%s grid=%dx%dx%d map=%s n=%d panel=%d term22_only=%d c_hit=%d nn_sum=%d "
                "cwcg_ms=%.3f term22_ms=%.3f x_redist_ms=%.3f x_comm_ms=%.3f c_redist_ms=%.3f c_comm_ms=%.3f "
                "w_repl_ms=%.3f pack_ms=%.3f wc_gemm_ms=%.3f final_gemm_ms=%.3f sigma_red_ms=%.3f "
                "x_redist_avg_mb=%.2f x_comm_avg_mb=%.2f c_redist_avg_mb=%.2f c_comm_avg_mb=%.2f "
                "w_repl_avg_mb=%.2f sigma_red_avg_mb=%.2f recv_avg_mb=%.2f recv_max_mb=%.2f send_avg_mb=%.2f "
                "peak_vram_max_mb=%.1f\n",
                is_3d ? "3d" : "2d", pa, pb, pj, map_name, n, panel_width, int(term22_only), int(c_cache_hit), nn_sum,
                t_max[0], t_max[1], t_max[2], t_max[3], t_max[4], t_max[5],
                t_max[6], t_max[7], t_max[8], t_max[9], t_max[10],
                b_sum[0] * inv_p / MiB, b_sum[1] * inv_p / MiB,
                b_sum[2] * inv_p / MiB, b_sum[3] * inv_p / MiB,
                b_sum[4] * inv_p / MiB, b_sum[5] * inv_p / MiB,
                b_sum[6] * inv_p / MiB, b_max[6] / MiB, b_sum[7] * inv_p / MiB,
                b_max[8] / MiB);
        }
    }
};

template <class Fn>
inline double timed_stage(Term22Profile *profile, Fn &&fn) {
    if (profile && profile->enabled) return profile->measure(std::forward<Fn>(fn));
    fn();
    return 0.0;
}

enum class Term223DMap : int { LayerMajor = 0, JInner = 1 };

struct Term223DConfig {
    bool active = false;
    int pa = 1, pb = 1, pj = 1;
    Term223DMap map = Term223DMap::LayerMajor;

    const char *map_name() const {
        return map == Term223DMap::JInner ? "j_inner" : "layer_major";
    }
    int rank_of(int ra, int rb, int rj) const {
        if (map == Term223DMap::JInner)
            return (rb * pa + ra) * pj + rj;
        return (rj * pa + ra) * pb + rb;
    }
    void coords_of(int rank, int &ra, int &rb, int &rj) const {
        if (map == Term223DMap::JInner) {
            rj = rank % pj;
            const int ab = rank / pj;
            ra = ab % pa;
            rb = ab / pa;
        } else {
            rb = rank % pb;
            const int ja = rank / pb;
            ra = ja % pa;
            rj = ja / pa;
        }
    }
};

struct Term223DCache {
    int pa = 0, pb = 0, pj = 0;
    Term223DMap map = Term223DMap::LayerMajor;
    int n = 0;
    Buffer<double> c3d; // [nJ3, nB_owned, tile]
};

inline int count_cyclic_3d(int total, int stride, int rem) {
    return (rem < total) ? (1 + (total - 1 - rem) / stride) : 0;
}

inline bool parse_positive_int_strict(std::string_view s, int &out) {
    if (s.empty()) return false;
    long val = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        val = val * 10 + (ch - '0');
        if (val > 1000000) return false;
    }
    if (val <= 0) return false;
    out = static_cast<int>(val);
    return true;
}

inline Term223DConfig parse_term22_3d_config(const Grid &grid) {
    const int p = grid.size();
    int j_layers = 1;
    int has_j_layers = 0;
    int has_grid = 0;
    int pa = grid.nrows(), pb = grid.ncols(), pj = 1;
    int map_opt = 0; // 0=auto, 1=layer_major, 2=j_inner
    int valid = 1;

    if (const char *v = std::getenv("GDLA_TERM22_J_LAYERS")) {
        if (*v) {
            has_j_layers = 1;
            if (!parse_positive_int_strict(v, j_layers)) valid = 0;
        }
    }
    if (const char *v = std::getenv("GDLA_TERM22_3D_GRID")) {
        if (*v) {
            has_grid = 1;
            std::string_view sv(v);
            const size_t x1 = sv.find('x');
            const size_t x2 = (x1 == std::string_view::npos) ? std::string_view::npos : sv.find('x', x1 + 1);
            if (x1 == std::string_view::npos || x2 == std::string_view::npos ||
                sv.find('x', x2 + 1) != std::string_view::npos ||
                !parse_positive_int_strict(sv.substr(0, x1), pa) ||
                !parse_positive_int_strict(sv.substr(x1 + 1, x2 - x1 - 1), pb) ||
                !parse_positive_int_strict(sv.substr(x2 + 1), pj)) {
                valid = 0;
            }
        }
    }
    if (const char *v = std::getenv("GDLA_TERM22_3D_MAP")) {
        if (*v) {
            std::string_view sv(v);
            if (sv == "auto") map_opt = 0;
            else if (sv == "layer_major") map_opt = 1;
            else if (sv == "j_inner") map_opt = 2;
            else valid = 0;
        }
    }

    if (valid) {
        if (has_grid) {
            if (int64_t(pa) * pb * pj != p) valid = 0;
            if (has_j_layers && j_layers != pj) valid = 0;
        } else if (has_j_layers && j_layers > 1) {
            if (p % j_layers != 0) {
                valid = 0;
            } else {
                int dims[2]{0, 0};
                MPI_Dims_create(p / j_layers, 2, dims);
                pa = dims[0];
                pb = dims[1];
                pj = j_layers;
            }
        }
    }

    int packed[7] = {valid, has_grid, has_j_layers, pa, pb, pj, map_opt};
    int lo[7]{}, hi[7]{};
    MPI_Allreduce(packed, lo, 7, MPI_INT, MPI_MIN, grid.comm());
    MPI_Allreduce(packed, hi, 7, MPI_INT, MPI_MAX, grid.comm());
    for (int i = 0; i < 7; ++i) {
        if (lo[i] != hi[i])
            throw std::invalid_argument(
                "GDLA_TERM22_J_LAYERS / GDLA_TERM22_3D_GRID / GDLA_TERM22_3D_MAP must match on all ranks");
    }
    if (!lo[0]) {
        throw std::invalid_argument(
            "Invalid 3D Term 22 configuration: require positive Pa*Pb*Pj == MPI_Comm_size, "
            "matching GDLA_TERM22_J_LAYERS, and GDLA_TERM22_3D_MAP in {auto,layer_major,j_inner}");
    }

    Term223DConfig cfg;
    cfg.pa = pa;
    cfg.pb = pb;
    cfg.pj = pj;
    // Exact native 2D grid with Pj == 1 stays on the untouched 2D SUMMA path.
    if (pj == 1 && pa == grid.nrows() && pb == grid.ncols()) {
        cfg.active = false;
        return cfg;
    }
    cfg.active = (pj > 1) || (has_grid != 0);
    if (!cfg.active) return cfg;

    if (map_opt == 1) {
        cfg.map = Term223DMap::LayerMajor;
    } else if (map_opt == 2) {
        cfg.map = Term223DMap::JInner;
    } else {
        // Auto topology mapping:
        // - For 2D-aligned J-inner cases like 4-GPU 2x1x2 or 1x2x2 (nr=2, nc=2),
        //   JInner matches 2D X ownership (zero X redistribution).
        // - For multi-node 3D grids like 8-GPU 2x2x2, LayerMajor keeps each 2x2 J-layer
        //   100% intra-node and halves cross-node traffic.
        const bool prefer_j_inner =
            (pj > 1) && (pj == grid.ncols()) &&
            ((pa == grid.nrows() && pb == 1) || (pb == grid.nrows() && pa == 1));
        cfg.map = prefer_j_inner ? Term223DMap::JInner : Term223DMap::LayerMajor;
    }
    return cfg;
}

__global__ void copy_indexed_tiles_3d(const double *src, double *dst, const int *src_idx,
                                      const int *dst_idx, int count, int words) {
    const size_t total = size_t(count) * words;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = static_cast<int>(i / words);
    const int w = static_cast<int>(i % words);
    dst[size_t(dst_idx[t]) * words + w] = src[size_t(src_idx[t]) * words + w];
}

__global__ void gather_indexed_tiles_3d(const double *src, double *dst, const int *src_idx,
                                        int count, int words) {
    const size_t total = size_t(count) * words;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = static_cast<int>(i / words);
    const int w = static_cast<int>(i % words);
    dst[i] = src[size_t(src_idx[t]) * words + w];
}

__global__ void scatter_indexed_tiles_3d(const double *src, double *dst, const int *dst_idx,
                                         int count, int words) {
    const size_t total = size_t(count) * words;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = static_cast<int>(i / words);
    const int w = static_cast<int>(i % words);
    dst[size_t(dst_idx[t]) * words + w] = src[i];
}

__global__ void pack_panel_aj_to_ja_3d(const double *src_aj, double *dst_ja, int n_a,
                                       int n_j_total, int j0, int count, int words) {
    const size_t total = size_t(count) * n_a * words;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int w = static_cast<int>(i % words);
    const size_t t = i / words;
    const int a = static_cast<int>(t % n_a);
    const int j = static_cast<int>(t / n_a);
    dst_ja[i] = src_aj[(size_t(a) * n_j_total + (j0 + j)) * words + w];
}

__global__ void interleave_panel_centers_3d(const double *payload, double *strip, int count,
                                            int owned_centers, int all_centers, int root,
                                            int stride, int words) {
    const size_t total = size_t(count) * owned_centers * words;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int w = static_cast<int>(i % words);
    const size_t t = i / words;
    const int sub = static_cast<int>(t % owned_centers);
    const int j = static_cast<int>(t / owned_centers);
    const int center = sub * stride + root;
    strip[(size_t(j) * all_centers + center) * words + w] = payload[i];
}

__global__ void pack_sigma_pair_for_rs_3d(const double *s0, const double *s1, double *rs_send,
                                          const int *src_tile_idx, int total_slots, int ao2) {
    const int pair_words = 2 * ao2;
    const size_t total = size_t(total_slots) * pair_words;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int slot = static_cast<int>(i / pair_words);
    const int rem = static_cast<int>(i % pair_words);
    const int src_tile = src_tile_idx[slot];
    if (src_tile < 0) {
        rs_send[i] = 0.0;
    } else {
        const int sign = rem / ao2;
        const int w = rem % ao2;
        rs_send[i] = (sign ? s1 : s0)[size_t(src_tile) * ao2 + w];
    }
}

__global__ void scatter_add_sigma_pair_3d(const double *rs_tiles, double *out0, double *out1,
                                          const int *src_slot_idx, const int *dst_tile_idx,
                                          int count, int ao2) {
    const int pair_words = 2 * ao2;
    const size_t total = size_t(count) * pair_words;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = static_cast<int>(i / pair_words);
    const int rem = static_cast<int>(i % pair_words);
    const int sign = rem / ao2;
    const int w = rem % ao2;
    const int src_slot = src_slot_idx ? src_slot_idx[t] : t;
    const int dst_tile = dst_tile_idx[t];
    (sign ? out1 : out0)[size_t(dst_tile) * ao2 + w] +=
        rs_tiles[size_t(src_slot) * pair_words + rem];
}

#ifdef GDLA_HAS_PANEL_CCL

class Term223DComms {
    const MPI_Comm world_mpi_;
    const int device_;
    const Term223DConfig cfg_;
    MPI_Comm row_mpi_ = MPI_COMM_NULL;
    MPI_Comm col_mpi_ = MPI_COMM_NULL;
    MPI_Comm j_mpi_ = MPI_COMM_NULL;
    ncclComm_t world_ccl_ = nullptr;
    ncclComm_t row_ccl_ = nullptr;
    ncclComm_t col_ccl_ = nullptr;
    ncclComm_t j_ccl_ = nullptr;
    int ra_ = 0, rb_ = 0, rj_ = 0;

    static ncclComm_t init_sub_ccl(MPI_Comm sub_mpi, int rank, int size) {
        if (size <= 1) return nullptr;
        ncclUniqueId id;
        if (rank == 0) rccl_panels::check_rccl(ncclGetUniqueId(&id));
        rccl_panels::check_mpi(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, sub_mpi));
        ncclComm_t comm = nullptr;
        rccl_panels::check_rccl(ncclCommInitRank(&comm, size, id, rank));
        return comm;
    }

public:
    Term223DComms(const Grid &grid, int device, const Term223DConfig &cfg)
        : world_mpi_(grid.comm()), device_(device), cfg_(cfg) {
        cfg_.coords_of(grid.rank(), ra_, rb_, rj_);
        rccl_panels::check_mpi(MPI_Comm_split(world_mpi_, rj_ * cfg_.pa + ra_, rb_, &row_mpi_));
        rccl_panels::check_mpi(MPI_Comm_split(world_mpi_, rj_ * cfg_.pb + rb_, ra_, &col_mpi_));
        rccl_panels::check_mpi(MPI_Comm_split(world_mpi_, ra_ * cfg_.pb + rb_, rj_, &j_mpi_));
        world_ccl_ = init_sub_ccl(world_mpi_, grid.rank(), grid.size());
        row_ccl_ = init_sub_ccl(row_mpi_, rb_, cfg_.pb);
        col_ccl_ = init_sub_ccl(col_mpi_, ra_, cfg_.pa);
        j_ccl_ = init_sub_ccl(j_mpi_, rj_, cfg_.pj);
    }

    Term223DComms(const Term223DComms &) = delete;
    Term223DComms &operator=(const Term223DComms &) = delete;

    ~Term223DComms() {
        int current = -1;
        if (GPU_RUNTIME(GetDevice)(&current) != gpu::success) MPI_Abort(world_mpi_, 74);
        if (current != device_ && GPU_RUNTIME(SetDevice)(device_) != gpu::success)
            MPI_Abort(world_mpi_, 74);
        for (ncclComm_t c : {world_ccl_, row_ccl_, col_ccl_, j_ccl_}) {
            if (c && ncclCommDestroy(c) != ncclSuccess) MPI_Abort(world_mpi_, 74);
        }
        if (current != device_ && GPU_RUNTIME(SetDevice)(current) != gpu::success)
            MPI_Abort(world_mpi_, 74);
        if (row_mpi_ != MPI_COMM_NULL) MPI_Comm_free(&row_mpi_);
        if (col_mpi_ != MPI_COMM_NULL) MPI_Comm_free(&col_mpi_);
        if (j_mpi_ != MPI_COMM_NULL) MPI_Comm_free(&j_mpi_);
    }

    bool matches(int device, const Term223DConfig &other) const {
        return device_ == device && cfg_.pa == other.pa && cfg_.pb == other.pb &&
               cfg_.pj == other.pj && cfg_.map == other.map;
    }

    int ra() const { return ra_; }
    int rb() const { return rb_; }
    int rj() const { return rj_; }
    ncclComm_t world_ccl() const { return world_ccl_; }
    ncclComm_t row_ccl() const { return row_ccl_; }
    ncclComm_t col_ccl() const { return col_ccl_; }
    ncclComm_t j_ccl() const { return j_ccl_; }
};

inline int term22_3d_comms_key() {
    static const int key = [] {
        int result = MPI_KEYVAL_INVALID;
        const auto release = [](MPI_Comm, int, void *value, void *) {
            delete static_cast<Term223DComms *>(value);
            return MPI_SUCCESS;
        };
        rccl_panels::check_mpi(MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, release, &result, nullptr));
        return result;
    }();
    return key;
}

inline Term223DComms &retain_term22_3d_comms(const Grid &grid, int device, const Term223DConfig &cfg) {
    const MPI_Comm comm = grid.comm();
    const int key = term22_3d_comms_key();
    Term223DComms *existing = nullptr;
    int present = 0;
    rccl_panels::check_mpi(MPI_Comm_get_attr(comm, key, &existing, &present));
    int hit = (present && existing && existing->matches(device, cfg)) ? 1 : 0;
    rccl_panels::check_mpi(MPI_Allreduce(MPI_IN_PLACE, &hit, 1, MPI_INT, MPI_MIN, comm));
    if (hit) return *existing;
    if (present && existing) rccl_panels::check_mpi(MPI_Comm_delete_attr(comm, key));
    auto fresh = std::make_unique<Term223DComms>(grid, device, cfg);
    if (MPI_Comm_set_attr(comm, key, fresh.get()) != MPI_SUCCESS)
        MPI_Abort(comm, 74);
    return *fresh.release();
}

// General device-to-device P2P tile redistribution plan using world_ccl.
// Senders and receivers construct matching per-peer lists in canonical global order.
struct DeviceTileRedistPlan {
    int local_count = 0;
    int total_send = 0;
    int total_recv = 0;
    std::vector<int> peer_send_rank, peer_send_off, peer_send_cnt;
    std::vector<int> peer_recv_rank, peer_recv_off, peer_recv_cnt;
    Buffer<int> d_local_src, d_local_dst;
    Buffer<int> d_send_src, d_recv_dst;

    void finalize(int world_size,
                  const std::vector<int> &h_local_src, const std::vector<int> &h_local_dst,
                  const std::vector<std::vector<int>> &h_send_by_peer,
                  const std::vector<std::vector<int>> &h_recv_by_peer) {
        local_count = static_cast<int>(h_local_src.size());
        if (local_count > 0) {
            d_local_src.upload(h_local_src);
            d_local_dst.upload(h_local_dst);
        }
        std::vector<int> flat_send, flat_recv;
        for (int p = 0; p < world_size; ++p) {
            if (!h_send_by_peer[p].empty()) {
                peer_send_rank.push_back(p);
                peer_send_off.push_back(static_cast<int>(flat_send.size()));
                peer_send_cnt.push_back(static_cast<int>(h_send_by_peer[p].size()));
                flat_send.insert(flat_send.end(), h_send_by_peer[p].begin(), h_send_by_peer[p].end());
            }
            if (!h_recv_by_peer[p].empty()) {
                peer_recv_rank.push_back(p);
                peer_recv_off.push_back(static_cast<int>(flat_recv.size()));
                peer_recv_cnt.push_back(static_cast<int>(h_recv_by_peer[p].size()));
                flat_recv.insert(flat_recv.end(), h_recv_by_peer[p].begin(), h_recv_by_peer[p].end());
            }
        }
        total_send = static_cast<int>(flat_send.size());
        total_recv = static_cast<int>(flat_recv.size());
        if (total_send > 0) d_send_src.upload(flat_send);
        if (total_recv > 0) d_recv_dst.upload(flat_recv);
    }

    void run(const double *src, double *dst, int words, ncclComm_t world_ccl,
             size_t *recv_bytes = nullptr, size_t *send_bytes = nullptr) const {
        if (local_count > 0) {
            const size_t n = size_t(local_count) * words;
            copy_indexed_tiles_3d<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(
                src, dst, d_local_src.ptr(), d_local_dst.ptr(), local_count, words);
            check(GPU_RUNTIME(GetLastError)());
        }
        if (total_send > 0 || total_recv > 0) {
            Buffer<double> send_buf, recv_buf;
            if (total_send > 0) {
                send_buf.reserve(size_t(total_send) * words);
                const size_t n = size_t(total_send) * words;
                gather_indexed_tiles_3d<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(
                    src, send_buf.ptr(), d_send_src.ptr(), total_send, words);
                check(GPU_RUNTIME(GetLastError)());
            }
            if (total_recv > 0) recv_buf.reserve(size_t(total_recv) * words);
            rccl_panels::check_rccl(ncclGroupStart());
            for (size_t i = 0; i < peer_send_rank.size(); ++i) {
                rccl_panels::check_rccl(ncclSend(
                    send_buf.ptr() + size_t(peer_send_off[i]) * words,
                    size_t(peer_send_cnt[i]) * words, ncclDouble,
                    peer_send_rank[i], world_ccl, 0));
            }
            for (size_t i = 0; i < peer_recv_rank.size(); ++i) {
                rccl_panels::check_rccl(ncclRecv(
                    recv_buf.ptr() + size_t(peer_recv_off[i]) * words,
                    size_t(peer_recv_cnt[i]) * words, ncclDouble,
                    peer_recv_rank[i], world_ccl, 0));
            }
            rccl_panels::check_rccl(ncclGroupEnd());
            if (total_recv > 0) {
                const size_t n = size_t(total_recv) * words;
                scatter_indexed_tiles_3d<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(
                    recv_buf.ptr(), dst, d_recv_dst.ptr(), total_recv, words);
                check(GPU_RUNTIME(GetLastError)());
            }
            if (send_bytes) *send_bytes += size_t(total_send) * words * sizeof(double);
            if (recv_bytes) *recv_bytes += size_t(total_recv) * words * sizeof(double);
        }
    }
};

// Build plan to redistribute 2D reversed C [j_loc2, b_loc2, tile] -> 3D c3d [j3, b_sub, tile].
inline void build_c3d_plan(const Grid &grid, const Term223DConfig &cfg,
                           int n, int ra, int rb, int rj, DeviceTileRedistPlan &plan) {
    const int p = grid.size(), me = grid.rank();
    const int nr = grid.nrows(), nc = grid.ncols();
    const int r0 = grid.myrow(), c0 = grid.mycol();
    const int n_r0 = static_cast<int>(grid.row_atoms().size());
    const int n_c0 = static_cast<int>(grid.col_atoms().size());

    std::vector<int> h_local_src, h_local_dst;
    std::vector<std::vector<int>> h_send(p), h_recv(p);

    const int nJ3 = count_cyclic_3d(n, cfg.pj, rj);
    const int nB3 = count_cyclic_3d(n, cfg.pb, rb);
    const int nB_owned = count_cyclic_3d(nB3, cfg.pa, ra);

    // Sender side: ascending (J, B).
    for (int j_loc2 = 0; j_loc2 < n_r0; ++j_loc2) {
        const int J = j_loc2 * nr + r0;
        const int dst_rj = J % cfg.pj;
        const int dst_j3 = J / cfg.pj;
        for (int b_loc2 = 0; b_loc2 < n_c0; ++b_loc2) {
            const int B = b_loc2 * nc + c0;
            const int dst_rb = B % cfg.pb;
            const int b3 = B / cfg.pb;
            const int dst_ra = b3 % cfg.pa;
            const int dst_bsub = b3 / cfg.pa;
            const int dst_rank = cfg.rank_of(dst_ra, dst_rb, dst_rj);
            const int src_tile = j_loc2 * n_c0 + b_loc2;
            if (dst_rank == me) {
                h_local_src.push_back(src_tile);
                h_local_dst.push_back(dst_j3 * nB_owned + dst_bsub);
            } else {
                h_send[dst_rank].push_back(src_tile);
            }
        }
    }

    // Receiver side: ascending (J, B).
    for (int j3 = 0; j3 < nJ3; ++j3) {
        const int J = j3 * cfg.pj + rj;
        const int src_r0 = J % nr;
        for (int b_sub = 0; b_sub < nB_owned; ++b_sub) {
            const int B = (b_sub * cfg.pa + ra) * cfg.pb + rb;
            const int src_c0 = B % nc;
            const int src_rank = src_r0 * nc + src_c0;
            if (src_rank != me) {
                h_recv[src_rank].push_back(j3 * nB_owned + b_sub);
            }
        }
    }

    plan.finalize(p, h_local_src, h_local_dst, h_send, h_recv);
}

// Build plan to redistribute 2D X [a_loc2, j_loc2, tile] -> 3D x3d [j3, a_sub, tile].
// Canonical peer message order: ascending (A, J).
inline void build_x3d_plan(const Grid &grid, const Term223DConfig &cfg,
                           int n, int ra, int rb, int rj, DeviceTileRedistPlan &plan) {
    const int p = grid.size(), me = grid.rank();
    const int nr = grid.nrows(), nc = grid.ncols();
    const int r0 = grid.myrow(), c0 = grid.mycol();
    const int n_r0 = static_cast<int>(grid.row_atoms().size());
    const int n_c0 = static_cast<int>(grid.col_atoms().size());

    std::vector<int> h_local_src, h_local_dst;
    std::vector<std::vector<int>> h_send(p), h_recv(p);

    const int nA3 = count_cyclic_3d(n, cfg.pa, ra);
    const int nA_owned = count_cyclic_3d(nA3, cfg.pb, rb);
    const int nJ3 = count_cyclic_3d(n, cfg.pj, rj);

    // Sender side: ascending (A, J).
    for (int a_loc2 = 0; a_loc2 < n_r0; ++a_loc2) {
        const int A = a_loc2 * nr + r0;
        const int dst_ra = A % cfg.pa;
        const int a3 = A / cfg.pa;
        const int dst_rb = a3 % cfg.pb;
        const int dst_asub = a3 / cfg.pb;
        for (int j_loc2 = 0; j_loc2 < n_c0; ++j_loc2) {
            const int J = j_loc2 * nc + c0;
            const int dst_rj = J % cfg.pj;
            const int dst_j3 = J / cfg.pj;
            const int dst_rank = cfg.rank_of(dst_ra, dst_rb, dst_rj);
            const int src_tile = a_loc2 * n_c0 + j_loc2;
            if (dst_rank == me) {
                h_local_src.push_back(src_tile);
                h_local_dst.push_back(dst_j3 * nA_owned + dst_asub);
            } else {
                h_send[dst_rank].push_back(src_tile);
            }
        }
    }

    // Receiver side: ascending (A, J).
    for (int a_sub = 0; a_sub < nA_owned; ++a_sub) {
        const int A = (a_sub * cfg.pb + rb) * cfg.pa + ra;
        const int src_r0 = A % nr;
        for (int j3 = 0; j3 < nJ3; ++j3) {
            const int J = j3 * cfg.pj + rj;
            const int src_c0 = J % nc;
            const int src_rank = src_r0 * nc + src_c0;
            if (src_rank != me) {
                h_recv[src_rank].push_back(j3 * nA_owned + a_sub);
            }
        }
    }

    plan.finalize(p, h_local_src, h_local_dst, h_send, h_recv);
}

// Build plan to replicate 2D W [a_loc2, b_loc2, aux*aux] -> 3D w3d [a3, b3, aux*aux] across all J layers.
// Canonical peer message order: ascending (A, B).
inline void build_w3d_plan(const Grid &grid, const Term223DConfig &cfg,
                           int n, int ra, int rb, DeviceTileRedistPlan &plan) {
    const int p = grid.size(), me = grid.rank();
    const int nr = grid.nrows(), nc = grid.ncols();
    const int r0 = grid.myrow(), c0 = grid.mycol();
    const int n_r0 = static_cast<int>(grid.row_atoms().size());
    const int n_c0 = static_cast<int>(grid.col_atoms().size());

    std::vector<int> h_local_src, h_local_dst;
    std::vector<std::vector<int>> h_send(p), h_recv(p);

    const int nA3 = count_cyclic_3d(n, cfg.pa, ra);
    const int nB3 = count_cyclic_3d(n, cfg.pb, rb);

    // Sender side: ascending (A, B), replicated to all rJ = 0..Pj-1.
    for (int a_loc2 = 0; a_loc2 < n_r0; ++a_loc2) {
        const int A = a_loc2 * nr + r0;
        const int dst_ra = A % cfg.pa;
        const int dst_a3 = A / cfg.pa;
        for (int b_loc2 = 0; b_loc2 < n_c0; ++b_loc2) {
            const int B = b_loc2 * nc + c0;
            const int dst_rb = B % cfg.pb;
            const int dst_b3 = B / cfg.pb;
            const int src_tile = a_loc2 * n_c0 + b_loc2;
            for (int dst_rj = 0; dst_rj < cfg.pj; ++dst_rj) {
                const int dst_rank = cfg.rank_of(dst_ra, dst_rb, dst_rj);
                if (dst_rank == me) {
                    h_local_src.push_back(src_tile);
                    h_local_dst.push_back(dst_a3 * nB3 + dst_b3);
                } else {
                    h_send[dst_rank].push_back(src_tile);
                }
            }
        }
    }

    // Receiver side: ascending (A, B).
    for (int a3 = 0; a3 < nA3; ++a3) {
        const int A = a3 * cfg.pa + ra;
        const int src_r0 = A % nr;
        for (int b3 = 0; b3 < nB3; ++b3) {
            const int B = b3 * cfg.pb + rb;
            const int src_c0 = B % nc;
            const int src_rank = src_r0 * nc + src_c0;
            if (src_rank != me) {
                h_recv[src_rank].push_back(a3 * nB3 + b3);
            }
        }
    }

    plan.finalize(p, h_local_src, h_local_dst, h_send, h_recv);
}

// Check if 2D X [a_loc2, j_loc2, tile] already holds the exact (A, J) tile set of 3D A_split
// on every rank (zero network redistribution and zero x3d copy).
inline bool check_x_identity_3d(const Grid &grid, const Term223DConfig &cfg,
                                int n, int ra, int rb, int rj) {
    const int nr = grid.nrows(), nc = grid.ncols();
    const int r0 = grid.myrow(), c0 = grid.mycol();
    const int n_r0 = static_cast<int>(grid.row_atoms().size());
    const int n_c0 = static_cast<int>(grid.col_atoms().size());
    const int nA3 = count_cyclic_3d(n, cfg.pa, ra);
    const int nA_owned = count_cyclic_3d(nA3, cfg.pb, rb);
    const int nJ3 = count_cyclic_3d(n, cfg.pj, rj);

    int ok = (nA_owned == n_r0 && nJ3 == n_c0) ? 1 : 0;
    if (ok) {
        for (int a_sub = 0; a_sub < nA_owned; ++a_sub) {
            const int A = (a_sub * cfg.pb + rb) * cfg.pa + ra;
            if (A != a_sub * nr + r0) { ok = 0; break; }
        }
    }
    if (ok) {
        for (int j3 = 0; j3 < nJ3; ++j3) {
            const int J = j3 * cfg.pj + rj;
            if (J != j3 * nc + c0) { ok = 0; break; }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, grid.comm());
    return ok != 0;
}

inline void mpi_term22_3d(const Grid &grid, const Term223DConfig &cfg,
                          const double *cr, const double *w, const double *x0, const double *x1,
                          double *out0, double *out1, int width, Engine &engine,
                          std::unique_ptr<Term223DCache> *c_cache_slot, Term22Profile *profile) {
    constexpr int ao = dense22::ao, aux = dense22::aux, tile = dense22::tile, ao2 = ao * ao;
    const int n = static_cast<int>(grid.atoms().size());
    const int p = grid.size(), me = grid.rank();
    const int nr = grid.nrows(), nc = grid.ncols();
    const int r0 = grid.myrow(), c0 = grid.mycol();
    const int n_c0 = static_cast<int>(grid.col_atoms().size());

    int row_major_ok = (me == r0 * nc + c0) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &row_major_ok, 1, MPI_INT, MPI_MIN, grid.comm());
    if (!row_major_ok)
        throw std::runtime_error("3D Term 22 requires row-major Pair2D rank numbering");

    int device = -1;
    check(GPU_RUNTIME(GetDevice)(&device));
    Term223DComms &comms = retain_term22_3d_comms(grid, device, cfg);
    const int ra = comms.ra(), rb = comms.rb(), rj = comms.rj();

    const int nA3 = count_cyclic_3d(n, cfg.pa, ra);
    const int nB3 = count_cyclic_3d(n, cfg.pb, rb);
    const int nJ3 = count_cyclic_3d(n, cfg.pj, rj);
    const int nA_owned = count_cyclic_3d(nA3, cfg.pb, rb);
    const int nB_owned = count_cyclic_3d(nB3, cfg.pa, ra);

    if (profile) {
        profile->is_3d = true;
        profile->pa = cfg.pa;
        profile->pb = cfg.pb;
        profile->pj = cfg.pj;
        profile->map_name = cfg.map_name();
        profile->panel_width = width;
        profile->sample_vram();
    }

    // 1. Prepare C_3d [nJ3, nB_owned, tile] (reusing cache inside MpiDenseCoefficients when enabled).
    Buffer<double> local_c3d;
    const double *c3d_ptr = nullptr;
    {
        int cache_hit = 0;
        if (c_cache_slot && *c_cache_slot) {
            const auto &c = **c_cache_slot;
            cache_hit = (c.pa == cfg.pa && c.pb == cfg.pb && c.pj == cfg.pj &&
                         c.map == cfg.map && c.n == n) ? 1 : 0;
        }
        MPI_Allreduce(MPI_IN_PLACE, &cache_hit, 1, MPI_INT, MPI_MIN, grid.comm());
        if (profile) profile->c_cache_hit = (cache_hit != 0);

        if (cache_hit) {
            c3d_ptr = (*c_cache_slot)->c3d.ptr();
        } else {
            const double ms = timed_stage(profile, [&] {
                DeviceTileRedistPlan plan;
                build_c3d_plan(grid, cfg, n, ra, rb, rj, plan);
                Buffer<double> *target = &local_c3d;
                if (c_cache_slot) {
                    c_cache_slot->reset();
                    *c_cache_slot = std::make_unique<Term223DCache>();
                    (*c_cache_slot)->pa = cfg.pa;
                    (*c_cache_slot)->pb = cfg.pb;
                    (*c_cache_slot)->pj = cfg.pj;
                    (*c_cache_slot)->map = cfg.map;
                    (*c_cache_slot)->n = n;
                    target = &(*c_cache_slot)->c3d;
                }
                const size_t c3d_words = size_t(nJ3) * nB_owned * tile;
                if (c3d_words > 0) target->reserve(c3d_words);
                plan.run(cr, target->ptr(), tile, comms.world_ccl(),
                         profile ? &profile->c_redist_recv_bytes : nullptr,
                         profile ? &profile->c_redist_send_bytes : nullptr);
                c3d_ptr = target->ptr();
            });
            if (profile) {
                profile->c_redist_ms += ms;
                profile->sample_vram();
            }
        }
    }

    // 2. Prepare X_3d (zero redistribution & zero copy when 2D X matches 3D A_split).
    const bool x_is_identity = check_x_identity_3d(grid, cfg, n, ra, rb, rj);
    Buffer<double> x3d[2];
    if (!x_is_identity) {
        const double ms = timed_stage(profile, [&] {
            DeviceTileRedistPlan plan;
            build_x3d_plan(grid, cfg, n, ra, rb, rj, plan);
            const size_t x3d_words = size_t(nJ3) * nA_owned * tile;
            for (int z = 0; z < 2; ++z) {
                if (x3d_words > 0) x3d[z].reserve(x3d_words);
                plan.run(z ? x1 : x0, x3d[z].ptr(), tile, comms.world_ccl(),
                         profile ? &profile->x_redist_recv_bytes : nullptr,
                         profile ? &profile->x_redist_send_bytes : nullptr);
            }
        });
        if (profile) {
            profile->x_redist_ms += ms;
            profile->sample_vram();
        }
    }

    // 3. Replicate W [nA3, nB3, aux*aux] across J layers.
    Buffer<double> w3d;
    const bool w_is_identity = (cfg.pj == 1 && cfg.pa == nr && cfg.pb == nc &&
                                cfg.map == Term223DMap::LayerMajor);
    const double *w3d_ptr = w;
    if (!w_is_identity) {
        const double ms = timed_stage(profile, [&] {
            DeviceTileRedistPlan plan;
            build_w3d_plan(grid, cfg, n, ra, rb, plan);
            const size_t w3d_words = size_t(nA3) * nB3 * aux * aux;
            if (w3d_words > 0) w3d.reserve(w3d_words);
            plan.run(w, w3d.ptr(), aux * aux, comms.world_ccl(),
                     profile ? &profile->w_repl_recv_bytes : nullptr,
                     profile ? &profile->w_repl_send_bytes : nullptr);
            w3d_ptr = w3d.ptr();
        });
        if (profile) {
            profile->w_repl_ms += ms;
            profile->sample_vram();
        }
    }

    // 4. Allocate layer-local partial Sigma buffers [nA3, nB3, ao*ao] (zero-initialized).
    const int local_sigma_tiles = nA3 * nB3;
    Buffer<double> sigma3d[2];
    if (local_sigma_tiles > 0) {
        const size_t words = size_t(local_sigma_tiles) * ao2;
        for (int z = 0; z < 2; ++z) {
            sigma3d[z].reserve(words);
            check(GPU_RUNTIME(Memset)(sigma3d[z].ptr(), 0, words * sizeof(double)));
        }
    }

    // 5. Layer-internal J-panel contraction loop (strictly within J-layer rj).
    if (nJ3 > 0 && nA3 > 0 && nB3 > 0) {
        const int max_panel = std::min(width, nJ3);
        const int b_chunk_max = 128;
        const int max_b_chunk = std::min(nB3, b_chunk_max);
        const bool direct_x_per_a = (cfg.pb == 1 && x_is_identity);

        const int max_b_owned_any = count_cyclic_3d(nB3, cfg.pa, 0);
        const int max_a_owned_any = count_cyclic_3d(nA3, cfg.pb, 0);

        Buffer<double> c_strip, c_bcast, packed_c;
        Buffer<double> x_strip, x_bcast, packed_x;
        Buffer<double> wc, result, transposed_x;

        if (cfg.pa > 1) {
            c_strip.reserve(size_t(max_panel) * nB3 * tile);
            c_bcast.reserve(size_t(max_panel) * max_b_owned_any * tile);
        }
        packed_c.reserve(size_t(max_panel) * nB3 * tile);
        wc.reserve(size_t(max_panel) * max_b_chunk * tile);

        if (direct_x_per_a) {
            packed_x.reserve(size_t(2) * max_panel * tile);
        } else {
            if (cfg.pb > 1) {
                x_strip.reserve(size_t(max_panel) * nA3 * tile);
                x_bcast.reserve(size_t(max_panel) * max_a_owned_any * tile);
            }
            packed_x.reserve(size_t(2) * max_panel * nA3 * tile);
        }

        const bool gfx906 = supports_ct_pretranspose();
        const bool allow_nn = gfx906 && !experiment_flag("GDLA_TERM22_DISABLE_NN");
        constexpr int split_parts = 16;
        const bool can_nn = allow_nn && max_panel >= 32 && max_b_chunk >= 4;
        const bool can_split = gfx906 && max_panel >= 32 && max_b_chunk >= 4;
        const int reserved_parts = can_nn ? term22_nn_parts : (can_split ? split_parts : 1);
        result.reserve(size_t(2) * max_b_chunk * ao2 * reserved_parts);

        const double one = 1.0, zero = 0.0;
        const dim3 threads(32, 8);
        int nn_products = 0;

        for (int j0 = 0; j0 < nJ3; j0 += width) {
            const int count = std::min(width, nJ3 - j0);
            const int k = count * ao * aux;

            // (a) Gather C panel [count, nB3, tile] via col_ccl (size Pa), then pack.
            const double *c_panel_ptr = nullptr;
            if (cfg.pa == 1) {
                c_panel_ptr = c3d_ptr + size_t(j0) * nB3 * tile;
            } else {
                for (int root = 0; root < cfg.pa; ++root) {
                    const int r_b_owned = count_cyclic_3d(nB3, cfg.pa, root);
                    if (r_b_owned == 0) continue;
                    const size_t words = size_t(count) * r_b_owned * tile;
                    const double *send_src = (root == ra) ? (c3d_ptr + size_t(j0) * r_b_owned * tile) : c_bcast.ptr();
                    const double cms = timed_stage(profile, [&] {
                        rccl_panels::check_rccl(ncclBroadcast(
                            send_src, c_bcast.ptr(), words, ncclDouble, root, comms.col_ccl(), 0));
                    });
                    if (profile) {
                        profile->c_comm_ms += cms;
                        if (ra != root) profile->c_comm_recv_bytes += words * sizeof(double);
                        else profile->c_comm_send_bytes += words * sizeof(double);
                    }
                    const double pms = timed_stage(profile, [&] {
                        interleave_panel_centers_3d<<<static_cast<unsigned int>((words + 255) / 256), 256>>>(
                            c_bcast.ptr(), c_strip.ptr(), count, r_b_owned, nB3, root, cfg.pa, tile);
                        check(GPU_RUNTIME(GetLastError)());
                    });
                    if (profile) profile->pack_ms += pms;
                }
                c_panel_ptr = c_strip.ptr();
            }

            {
                const dim3 cb((ao2 + 31) / 32, (aux + 31) / 32, count * nB3);
                const double pms = timed_stage(profile, [&] {
                    pack_mpi_term22<<<cb, threads>>>(c_panel_ptr, packed_c.ptr(), nB3, count, 0, 1, 0, 1);
                    check(GPU_RUNTIME(GetLastError)());
                });
                if (profile) profile->pack_ms += pms;
            }

            // (b) Gather X panel [count, nA3, tile] via row_ccl (size Pb) and pack, unless direct_x_per_a.
            if (!direct_x_per_a) {
                const dim3 xb((ao2 + 31) / 32, (aux + 31) / 32, count * nA3);
                for (int z = 0; z < 2; ++z) {
                    const double *x_panel_ptr = nullptr;
                    if (cfg.pb == 1) {
                        x_panel_ptr = x3d[z].ptr() + size_t(j0) * nA3 * tile;
                    } else {
                        for (int root = 0; root < cfg.pb; ++root) {
                            const int r_a_owned = count_cyclic_3d(nA3, cfg.pb, root);
                            if (r_a_owned == 0) continue;
                            const size_t words = size_t(count) * r_a_owned * tile;
                            const double *send_src = x_bcast.ptr();
                            if (root == rb) {
                                if (x_is_identity) {
                                    const double pms = timed_stage(profile, [&] {
                                        pack_panel_aj_to_ja_3d<<<static_cast<unsigned int>((words + 255) / 256), 256>>>(
                                            z ? x1 : x0, x_bcast.ptr(), r_a_owned, nJ3, j0, count, tile);
                                        check(GPU_RUNTIME(GetLastError)());
                                    });
                                    if (profile) profile->pack_ms += pms;
                                    send_src = x_bcast.ptr();
                                } else {
                                    send_src = x3d[z].ptr() + size_t(j0) * r_a_owned * tile;
                                }
                            }
                            const double cms = timed_stage(profile, [&] {
                                rccl_panels::check_rccl(ncclBroadcast(
                                    send_src, x_bcast.ptr(), words, ncclDouble, root, comms.row_ccl(), 0));
                            });
                            if (profile) {
                                profile->x_comm_ms += cms;
                                if (rb != root) profile->x_comm_recv_bytes += words * sizeof(double);
                                else profile->x_comm_send_bytes += words * sizeof(double);
                            }
                            const double pms = timed_stage(profile, [&] {
                                interleave_panel_centers_3d<<<static_cast<unsigned int>((words + 255) / 256), 256>>>(
                                    x_bcast.ptr(), x_strip.ptr(), count, r_a_owned, nA3, root, cfg.pb, tile);
                                check(GPU_RUNTIME(GetLastError)());
                            });
                            if (profile) profile->pack_ms += pms;
                        }
                        x_panel_ptr = x_strip.ptr();
                    }
                    const double pms = timed_stage(profile, [&] {
                        pack_mpi_term22<<<xb, threads>>>(x_panel_ptr, packed_x.ptr(), nA3, count, 0, 1, z, 2);
                        check(GPU_RUNTIME(GetLastError)());
                    });
                    if (profile) profile->pack_ms += pms;
                }
            }

            // (c) Compute Q = W * C (shared across +/-tau) and Sigma^+/- += X^+/- * Q, chunking B to <= 128.
            for (int a = 0; a < nA3; ++a) {
                const double *signed_x = nullptr;
                if (direct_x_per_a) {
                    const dim3 xb1((ao2 + 31) / 32, (aux + 31) / 32, count);
                    const double pms = timed_stage(profile, [&] {
                        for (int z = 0; z < 2; ++z) {
                            pack_term22_panel<<<xb1, threads>>>(
                                (z ? x1 : x0) + size_t(a) * nJ3 * tile,
                                packed_x.ptr() + size_t(z) * ao * k, nJ3, j0, count);
                            check(GPU_RUNTIME(GetLastError)());
                        }
                    });
                    if (profile) profile->pack_ms += pms;
                    signed_x = packed_x.ptr();
                } else {
                    signed_x = packed_x.ptr() + size_t(a) * 2 * ao * k;
                }

                for (int b_begin = 0; b_begin < nB3; b_begin += b_chunk_max) {
                    const int b_cnt = std::min(b_chunk_max, nB3 - b_begin);
                    const int m = b_cnt * ao;
                    const int outputs = 2 * b_cnt * ao2;
                    const int output_first = a * nB3 + b_begin;

                    const double wc_ms = timed_stage(profile, [&] {
                        blas(GPU_BLAS(DgemmStridedBatched)(engine.handle, gpu::transpose, gpu::no_transpose,
                            aux, ao * count * ao, aux, &one,
                            w3d_ptr + (size_t(a) * nB3 + b_begin) * aux * aux, aux, aux * aux,
                            packed_c.ptr() + size_t(b_begin) * ao * k, aux, ao * k,
                            &zero, wc.ptr(), aux, ao * k, b_cnt));
                    });
                    if (profile) profile->wc_gemm_ms += wc_ms;

                    const bool run_nn = use_term22_nn(allow_nn, count, b_cnt);
                    const bool run_split = !run_nn && gfx906 && count == 32 && b_cnt >= 4;
                    const double fg_ms = timed_stage(profile, [&] {
                        if (run_nn) {
                            term22_nn_product(engine, wc.ptr(), signed_x, m, k, 0, transposed_x, result);
                            add_term22_panel<term22_nn_parts, true><<<(outputs + 255) / 256, 256>>>(
                                result.ptr(), sigma3d[0].ptr(), sigma3d[1].ptr(), output_first, b_cnt);
                        } else if (run_split) {
                            const int chunk = k / split_parts;
                            blas(GPU_BLAS(DgemmStridedBatched)(engine.handle, gpu::transpose, gpu::no_transpose,
                                m, 2 * ao, chunk, &one, wc.ptr(), k, chunk, signed_x, k, chunk,
                                &zero, result.ptr(), m, outputs, split_parts));
                            add_term22_panel<split_parts><<<(outputs + 255) / 256, 256>>>(
                                result.ptr(), sigma3d[0].ptr(), sigma3d[1].ptr(), output_first, b_cnt);
                        } else {
                            blas(GPU_BLAS(Dgemm)(engine.handle, gpu::transpose, gpu::no_transpose,
                                m, 2 * ao, k, &one, wc.ptr(), k, signed_x, k,
                                &zero, result.ptr(), m));
                            add_term22_panel<1><<<(outputs + 255) / 256, 256>>>(
                                result.ptr(), sigma3d[0].ptr(), sigma3d[1].ptr(), output_first, b_cnt);
                        }
                        check(GPU_RUNTIME(GetLastError)());
                    });
                    if (run_nn) ++nn_products;
                    if (profile) profile->final_gemm_ms += fg_ms;
                }
            }
            if (j0 == 0 && profile) profile->sample_vram();
        }
        if (profile) profile->nn_products += nn_products;
        if (experiment_flag("GDLA_DENSE22_AUDIT"))
            std::fprintf(stderr, "GDLA_MPI_TERM22_3D_NN rank=%d products=%d\n", me, nn_products);
    }

    // Release large temporary buffers before Sigma reduction.
    w3d.release();
    x3d[0].release();
    x3d[1].release();

    // 6. Reduce partial Sigma along J using ncclReduceScatter (never Allreduce)
    //    and accumulate (+=) into original 2D owners out0, out1.
    const double red_ms = timed_stage(profile, [&] {
        auto bucket_assign = [&](int q_ra, int q_rb, std::vector<std::vector<int>> &buckets,
                                 std::vector<std::vector<std::pair<int, int>>> &bucket_ab) {
            const int q_nA3 = count_cyclic_3d(n, cfg.pa, q_ra);
            const int q_nB3 = count_cyclic_3d(n, cfg.pb, q_rb);
            buckets.assign(cfg.pj, {});
            bucket_ab.assign(cfg.pj, {});
            std::vector<int> j_ranks(cfg.pj);
            for (int k = 0; k < cfg.pj; ++k) j_ranks[k] = cfg.rank_of(q_ra, q_rb, k);
            struct TileAB { int tile_id, a, b; };
            std::vector<TileAB> deferred;
            for (int a3 = 0; a3 < q_nA3; ++a3) {
                const int A = a3 * cfg.pa + q_ra;
                for (int b3 = 0; b3 < q_nB3; ++b3) {
                    const int B = b3 * cfg.pb + q_rb;
                    const int owner2d = (A % nr) * nc + (B % nc);
                    int matched_k = -1;
                    for (int k = 0; k < cfg.pj; ++k) {
                        if (j_ranks[k] == owner2d) { matched_k = k; break; }
                    }
                    if (matched_k >= 0) {
                        buckets[matched_k].push_back(a3 * q_nB3 + b3);
                        bucket_ab[matched_k].emplace_back(A, B);
                    } else {
                        deferred.push_back({a3 * q_nB3 + b3, A, B});
                    }
                }
            }
            for (const auto &item : deferred) {
                int best_k = 0;
                for (int k = 1; k < cfg.pj; ++k) {
                    if (buckets[k].size() < buckets[best_k].size()) best_k = k;
                }
                buckets[best_k].push_back(item.tile_id);
                bucket_ab[best_k].emplace_back(item.a, item.b);
            }
        };

        std::vector<std::vector<int>> my_buckets;
        std::vector<std::vector<std::pair<int, int>>> my_bucket_ab;
        bucket_assign(ra, rb, my_buckets, my_bucket_ab);

        int bucket_tiles = 0;
        for (int k = 0; k < cfg.pj; ++k)
            bucket_tiles = std::max(bucket_tiles, static_cast<int>(my_buckets[k].size()));

        Buffer<double> rs_recv;
        const int pair_words = 2 * ao2;
        if (bucket_tiles > 0) {
            const int total_slots = cfg.pj * bucket_tiles;
            std::vector<int> h_src_idx(total_slots, -1);
            for (int k = 0; k < cfg.pj; ++k) {
                for (size_t s = 0; s < my_buckets[k].size(); ++s)
                    h_src_idx[k * bucket_tiles + s] = my_buckets[k][s];
            }
            Buffer<int> d_src_idx;
            d_src_idx.upload(h_src_idx);
            Buffer<double> rs_send;
            rs_send.reserve(size_t(total_slots) * pair_words);
            const size_t pack_n = size_t(total_slots) * pair_words;
            pack_sigma_pair_for_rs_3d<<<static_cast<unsigned int>((pack_n + 255) / 256), 256>>>(
                sigma3d[0].ptr(), sigma3d[1].ptr(), rs_send.ptr(), d_src_idx.ptr(), total_slots, ao2);
            check(GPU_RUNTIME(GetLastError)());

            if (cfg.pj > 1) {
                const size_t recv_words = size_t(bucket_tiles) * pair_words;
                rs_recv.reserve(recv_words);
                rccl_panels::check_rccl(ncclReduceScatter(
                    rs_send.ptr(), rs_recv.ptr(), recv_words, ncclDouble, ncclSum, comms.j_ccl(), 0));
                if (profile) {
                    const size_t ring_bytes = size_t(cfg.pj - 1) * recv_words * sizeof(double);
                    profile->sigma_reduce_recv_bytes += ring_bytes;
                    profile->sigma_reduce_send_bytes += ring_bytes;
                }
            } else {
                rs_recv.swap(rs_send);
            }
        }

        // Deliver each reduced tile to its exact 2D owner (local += directly; remote via world_ccl P2P).
        std::vector<int> h_loc_src, h_loc_dst;
        std::vector<std::vector<int>> h_send_slot(p), h_recv_dst(p);

        for (size_t s = 0; s < my_bucket_ab[rj].size(); ++s) {
            const int A = my_bucket_ab[rj][s].first;
            const int B = my_bucket_ab[rj][s].second;
            const int dst_rank = (A % nr) * nc + (B % nc);
            if (dst_rank == me) {
                const int dst_tile = (A / nr) * n_c0 + (B / nc);
                h_loc_src.push_back(static_cast<int>(s));
                h_loc_dst.push_back(dst_tile);
            } else {
                h_send_slot[dst_rank].push_back(static_cast<int>(s));
            }
        }

        for (int q_ra = 0; q_ra < cfg.pa; ++q_ra) {
            for (int q_rb = 0; q_rb < cfg.pb; ++q_rb) {
                std::vector<std::vector<int>> q_buckets;
                std::vector<std::vector<std::pair<int, int>>> q_ab;
                bucket_assign(q_ra, q_rb, q_buckets, q_ab);
                for (int q_rj = 0; q_rj < cfg.pj; ++q_rj) {
                    const int src_rank = cfg.rank_of(q_ra, q_rb, q_rj);
                    if (src_rank == me) continue;
                    for (const auto &[A, B] : q_ab[q_rj]) {
                        if ((A % nr) == r0 && (B % nc) == c0) {
                            const int dst_tile = (A / nr) * n_c0 + (B / nc);
                            h_recv_dst[src_rank].push_back(dst_tile);
                        }
                    }
                }
            }
        }

        if (!h_loc_src.empty()) {
            Buffer<int> d_lsrc, d_ldst;
            d_lsrc.upload(h_loc_src);
            d_ldst.upload(h_loc_dst);
            const int lcnt = static_cast<int>(h_loc_src.size());
            const size_t nwords = size_t(lcnt) * pair_words;
            scatter_add_sigma_pair_3d<<<static_cast<unsigned int>((nwords + 255) / 256), 256>>>(
                rs_recv.ptr(), out0, out1, d_lsrc.ptr(), d_ldst.ptr(), lcnt, ao2);
            check(GPU_RUNTIME(GetLastError)());
        }

        std::vector<int> flat_send_slot, flat_recv_dst;
        std::vector<int> ps_rank, ps_off, ps_cnt, pr_rank, pr_off, pr_cnt;
        for (int peer = 0; peer < p; ++peer) {
            if (!h_send_slot[peer].empty()) {
                ps_rank.push_back(peer);
                ps_off.push_back(static_cast<int>(flat_send_slot.size()));
                ps_cnt.push_back(static_cast<int>(h_send_slot[peer].size()));
                flat_send_slot.insert(flat_send_slot.end(), h_send_slot[peer].begin(), h_send_slot[peer].end());
            }
            if (!h_recv_dst[peer].empty()) {
                pr_rank.push_back(peer);
                pr_off.push_back(static_cast<int>(flat_recv_dst.size()));
                pr_cnt.push_back(static_cast<int>(h_recv_dst[peer].size()));
                flat_recv_dst.insert(flat_recv_dst.end(), h_recv_dst[peer].begin(), h_recv_dst[peer].end());
            }
        }

        const int t_send = static_cast<int>(flat_send_slot.size());
        const int t_recv = static_cast<int>(flat_recv_dst.size());
        if (t_send > 0 || t_recv > 0) {
            Buffer<double> sbuf, rbuf;
            if (t_send > 0) {
                Buffer<int> d_ss;
                d_ss.upload(flat_send_slot);
                sbuf.reserve(size_t(t_send) * pair_words);
                const size_t nwords = size_t(t_send) * pair_words;
                gather_indexed_tiles_3d<<<static_cast<unsigned int>((nwords + 255) / 256), 256>>>(
                    rs_recv.ptr(), sbuf.ptr(), d_ss.ptr(), t_send, pair_words);
                check(GPU_RUNTIME(GetLastError)());
            }
            if (t_recv > 0) rbuf.reserve(size_t(t_recv) * pair_words);

            rccl_panels::check_rccl(ncclGroupStart());
            for (size_t i = 0; i < ps_rank.size(); ++i) {
                rccl_panels::check_rccl(ncclSend(
                    sbuf.ptr() + size_t(ps_off[i]) * pair_words,
                    size_t(ps_cnt[i]) * pair_words, ncclDouble, ps_rank[i], comms.world_ccl(), 0));
            }
            for (size_t i = 0; i < pr_rank.size(); ++i) {
                rccl_panels::check_rccl(ncclRecv(
                    rbuf.ptr() + size_t(pr_off[i]) * pair_words,
                    size_t(pr_cnt[i]) * pair_words, ncclDouble, pr_rank[i], comms.world_ccl(), 0));
            }
            rccl_panels::check_rccl(ncclGroupEnd());

            if (t_recv > 0) {
                Buffer<int> d_rd;
                d_rd.upload(flat_recv_dst);
                const size_t nwords = size_t(t_recv) * pair_words;
                scatter_add_sigma_pair_3d<<<static_cast<unsigned int>((nwords + 255) / 256), 256>>>(
                    rbuf.ptr(), out0, out1, nullptr, d_rd.ptr(), t_recv, ao2);
                check(GPU_RUNTIME(GetLastError)());
            }
            if (profile) {
                profile->sigma_reduce_send_bytes += size_t(t_send) * pair_words * sizeof(double);
                profile->sigma_reduce_recv_bytes += size_t(t_recv) * pair_words * sizeof(double);
            }
        }
    });
    if (profile) {
        profile->sigma_reduce_ms += red_ms;
        profile->sample_vram();
    }
}

#endif // GDLA_HAS_PANEL_CCL

// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
#pragma once
#include <gdla/contractions/detail/AtomPair_Device.h>
#include "atom_pair_gpu_api.hpp"
#ifdef GDLA_ENABLE_NCCL
#include <nccl.h>
#else
#include <rccl/rccl.h>
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdla::contractions::detail::Pair2D::rccl_panels {
#ifdef GDLA_ENABLE_NCCL
inline constexpr const char *transport_name = "NCCL";
#else
inline constexpr const char *transport_name = "RCCL";
#endif

inline void check_rccl(ncclResult_t result) {
    if (result != ncclSuccess)
        throw std::runtime_error(std::string("device panel broadcast: ") + ncclGetErrorString(result));
}

inline void check_mpi(int result) {
    if (result != MPI_SUCCESS)
        throw std::runtime_error("MPI failed while preparing device panels");
}

// Device collectives require a distinct accelerator for each local rank.
inline bool distinct_devices(const Grid &grid, int device) {
    int name_length;
    std::array<char, MPI_MAX_PROCESSOR_NAME + 32> id{};
    check_mpi(MPI_Get_processor_name(id.data(), &name_length));
    if (GPU_RUNTIME(DeviceGetPCIBusId)(id.data() + MPI_MAX_PROCESSOR_NAME, 32, device) != gpu::success)
        throw std::runtime_error("cannot identify the accelerator for panel collectives");
    std::vector<decltype(id)> all(grid.size());
    check_mpi(MPI_Allgather(id.data(), id.size(), MPI_CHAR, all.data(), id.size(), MPI_CHAR, grid.comm()));
    std::sort(all.begin(), all.end());
    return std::adjacent_find(all.begin(), all.end()) == all.end();
}

class PanelGroups {
    const MPI_Comm comm_;
    const int device_;
    std::array<ncclComm_t, 2> group_{};
    ncclComm_t world_ = nullptr;
    bool enabled_ = false;
    std::map<int, ncclComm_t> transpose_groups_;

    void ensure_world() {
        if (!enabled_ || world_) return;
        int rank = 0, size = 1;
        check_mpi(MPI_Comm_rank(comm_, &rank));
        check_mpi(MPI_Comm_size(comm_, &size));
        if (size <= 1) return;
        ncclUniqueId id{};
        if (rank == 0) check_rccl(ncclGetUniqueId(&id));
        check_mpi(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, comm_));
        check_rccl(ncclCommInitRank(&world_, size, id, rank));
    }

  public:
    PanelGroups(const Grid &grid, int device) : comm_(grid.comm()), device_(device) {
        if (!distinct_devices(grid, device)) return;
        for (int axis = 0; axis < 2; ++axis) {
            const bool row = axis == 0;
            const int rank = row ? grid.mycol() : grid.myrow();
            const int size = row ? grid.ncols() : grid.nrows();
            if (size == 1) continue;
            ncclUniqueId id;
            if (rank == 0) check_rccl(ncclGetUniqueId(&id));
            check_mpi(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, grid.panel_group(row)));
            check_rccl(ncclCommInitRank(&group_[axis], size, id, rank));
        }
        enabled_ = true;
    }

    PanelGroups(const PanelGroups &) = delete;
    PanelGroups &operator=(const PanelGroups &) = delete;

    ~PanelGroups() {
        if (!enabled_) return;
        int current = -1;
        if (GPU_RUNTIME(GetDevice)(&current) != gpu::success)
            MPI_Abort(comm_, 74);
        if (current != device_ && GPU_RUNTIME(SetDevice)(device_) != gpu::success)
            MPI_Abort(comm_, 74);
        for (auto comm : group_)
            if (comm) {
                const auto rc = ncclCommDestroy(comm);
                if (rc != ncclSuccess) {
                    std::fprintf(stderr, "PanelGroups dtor ncclCommDestroy(group) failed: %s\n", ncclGetErrorString(rc));
                    std::fflush(stderr);
                    MPI_Abort(comm_, 74);
                }
            }
        if (world_) {
            const auto rc = ncclCommDestroy(world_);
            if (rc != ncclSuccess) {
                std::fprintf(stderr, "PanelGroups dtor ncclCommDestroy(world) failed: %s\n", ncclGetErrorString(rc));
                std::fflush(stderr);
                MPI_Abort(comm_, 74);
            }
        }
        for (const auto &[peer, comm] : transpose_groups_)
            if (comm && ncclCommDestroy(comm) != ncclSuccess) MPI_Abort(comm_, 74);
        if (current != device_ && GPU_RUNTIME(SetDevice)(current) != gpu::success)
            MPI_Abort(comm_, 74);
    }

    int device() const { return device_; }
    bool enabled() const { return enabled_; }

    void broadcast(double *data, size_t count, int root, bool row) const {
        if (auto comm = group_[row ? 0 : 1])
            check_rccl(ncclBroadcast(data, data, count, ncclDouble, root, comm, 0));
    }

    void reduce_scatter(const double *send, double *recv, size_t recv_count, bool row,
                        gpu::Stream stream = nullptr) const {
        if (recv_count == 0) return;
        if (auto comm = group_[row ? 0 : 1]) {
            check_rccl(ncclReduceScatter(send, recv, recv_count, ncclDouble, ncclSum, comm, stream));
        } else if (send != recv) {
            if (GPU_RUNTIME(MemcpyAsync)(recv, send, recv_count * sizeof(double),
                                         gpu::device_to_device, stream) != gpu::success)
                throw std::runtime_error("device reduce_scatter local copy failed");
        }
    }

    void world_alltoallv(const double *send, const std::vector<size_t> &scounts,
                         const std::vector<size_t> &sdispls, double *recv,
                         const std::vector<size_t> &rcounts, const std::vector<size_t> &rdispls,
                         int myrank, gpu::Stream stream = nullptr) {
        const int nprocs = static_cast<int>(scounts.size());
        if (scounts[myrank] > 0) {
            if (GPU_RUNTIME(MemcpyAsync)(recv + rdispls[myrank], send + sdispls[myrank],
                                         scounts[myrank] * sizeof(double),
                                         gpu::device_to_device, stream) != gpu::success)
                throw std::runtime_error("device world_alltoallv self copy failed");
        }
        if (nprocs <= 1) return;
        ensure_world();
        check_rccl(ncclGroupStart());
        ncclResult_t op_status = ncclSuccess;
        for (int p = 0; p < nprocs; ++p) {
            if (p == myrank) continue;
            if (rcounts[p] > 0) {
                const auto r = ncclRecv(recv + rdispls[p], rcounts[p], ncclDouble, p, world_, stream);
                if (op_status == ncclSuccess && r != ncclSuccess) op_status = r;
            }
            if (scounts[p] > 0) {
                const auto s = ncclSend(send + sdispls[p], scounts[p], ncclDouble, p, world_, stream);
                if (op_status == ncclSuccess && s != ncclSuccess) op_status = s;
            }
        }
        const auto end_status = ncclGroupEnd();
        check_rccl(op_status);
        check_rccl(end_status);
    }

    void exchange_transpose(int rank, int peer, const double *send, double *recv, size_t words) {
        const int local = rank < peer ? 0 : 1;
        auto &transpose = transpose_groups_[peer];
        if (!transpose) {
            ncclUniqueId id;
            if (local == 0) {
                check_rccl(ncclGetUniqueId(&id));
                check_mpi(MPI_Send(&id, sizeof(id), MPI_BYTE, peer, 0, comm_));
            } else {
                check_mpi(MPI_Recv(&id, sizeof(id), MPI_BYTE, peer, 0, comm_, MPI_STATUS_IGNORE));
            }
            check_rccl(ncclCommInitRank(&transpose, 2, id, local));
        }
        check_rccl(ncclGroupStart());
        const auto sent = ncclSend(send, words, ncclDouble, 1 - local, transpose, 0);
        const auto received = ncclRecv(recv, words, ncclDouble, 1 - local, transpose, 0);
        const auto finished = ncclGroupEnd();
        check_rccl(sent);
        check_rccl(received);
        check_rccl(finished);
    }
};

// The private grid communicator owns the row and column handles.
inline int panel_groups_key() {
    static const int key = [] {
        int result = MPI_KEYVAL_INVALID;
        const auto release = [](MPI_Comm, int, void *value, void *) {
            delete static_cast<PanelGroups *>(value);
            return MPI_SUCCESS;
        };
        check_mpi(MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, release, &result, nullptr));
        return result;
    }();
    return key;
}

inline PanelGroups *grid_panel_groups(MPI_Comm comm, int key) {
    PanelGroups *groups = nullptr;
    int present = 0;
    check_mpi(MPI_Comm_get_attr(comm, key, &groups, &present));
    return present ? groups : nullptr;
}

inline PanelGroups &retain_panel_groups(const Grid &grid, int device, bool &reused) {
    const auto comm = grid.comm();
    const int key = panel_groups_key();
    auto *groups = grid_panel_groups(comm, key);
    int hit = groups && groups->device() == device;
    check_mpi(MPI_Allreduce(MPI_IN_PLACE, &hit, 1, MPI_INT, MPI_MIN, comm));
    reused = hit != 0;
    if (hit) return *groups;
    if (groups) check_mpi(MPI_Comm_delete_attr(comm, key));
    auto fresh = std::make_unique<PanelGroups>(grid, device);
    // A rank that fails to attach must abort before destroying groups that
    // the other ranks could already be using.
    if (MPI_Comm_set_attr(comm, key, fresh.get()) != MPI_SUCCESS)
        MPI_Abort(comm, 74);
    return *fresh.release();
}

class Communicators {
    const Grid &grid_;
    std::optional<PanelGroups> local_;
    PanelGroups *groups_ = nullptr;
    bool reused_ = false;
    static inline thread_local Communicators *active_ = nullptr;
    Communicators *previous_ = active_;
    int exceptions_ = std::uncaught_exceptions();

  public:
    enum class Lifetime { Call, Grid };

    explicit Communicators(const Grid &grid, bool enabled = true, Lifetime lifetime = Lifetime::Call)
        : grid_(grid) {
        if (enabled && grid.size() > 1) {
            int device;
            if (GPU_RUNTIME(GetDevice)(&device) != gpu::success)
                throw std::runtime_error("cannot identify the accelerator for panel collectives");
            if (lifetime == Lifetime::Grid)
                groups_ = &retain_panel_groups(grid, device, reused_);
            else
                groups_ = &local_.emplace(grid, device);
        }
        active_ = groups_ && groups_->enabled() ? this : nullptr;
    }

    Communicators(const Communicators &) = delete;
    Communicators &operator=(const Communicators &) = delete;
    static Communicators *active() { return active_; }
    bool reused() const { return reused_; }

    // Device frees and communicator destruction can wait for outstanding
    // collectives. On a rank-local exception abort before that wait, using
    // the same failure policy as the enclosing distributed contraction.
    static void abort_if_unwinding() noexcept {
        if (active_ && std::uncaught_exceptions() > active_->exceptions_)
            MPI_Abort(active_->grid_.comm(), 74);
    }

    ~Communicators() {
        abort_if_unwinding();
        active_ = previous_;
    }

    void broadcast(double *data, size_t count, int root, bool row) const {
        groups_->broadcast(data, count, root, row);
    }

    void exchange_transpose(int peer, const double *send, double *recv, size_t words) const {
        groups_->exchange_transpose(grid_.rank(), peer, send, recv, words);
    }
};

} // namespace gdla::contractions::detail::Pair2D::rccl_panels

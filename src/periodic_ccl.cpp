#include <gdla/contractions/detail/periodic_ccl.hpp>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

#if defined(GDLA_HAS_PANEL_CCL)
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>
using gpuStream_t = hipStream_t;
#else
#include <cuda_runtime.h>
#include <nccl.h>
using gpuStream_t = cudaStream_t;
#endif
#endif

namespace gdla::contractions::periodic_detail {

struct PeriodicCCL {
#if defined(GDLA_HAS_PANEL_CCL)
    ncclComm_t comm = nullptr;
#endif
};

#if defined(GDLA_HAS_PANEL_CCL)
namespace {
inline void check_ccl(ncclResult_t result, const char* context) {
    if (result != ncclSuccess)
        throw std::runtime_error(std::string(context) + ": " + ncclGetErrorString(result));
}
} // namespace
#endif

PeriodicCCL* create_periodic_ccl(MPI_Comm comm) {
#if defined(GDLA_HAS_PANEL_CCL)
    int rank = 0, ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    if (ranks <= 1) return nullptr;
    ncclUniqueId id{};
    std::unique_ptr<PeriodicCCL> handle(new (std::nothrow) PeriodicCCL);
    int failed = !handle;
    if (rank == 0 && ncclGetUniqueId(&id) != ncclSuccess) failed = 1;
    if (MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm) != MPI_SUCCESS || failed)
        throw std::runtime_error("periodic CCL preparation failed");
    if (MPI_Bcast(&id, static_cast<int>(sizeof(id)), MPI_BYTE, 0, comm) != MPI_SUCCESS)
        throw std::runtime_error("periodic CCL MPI_Bcast failed");
    failed = ncclCommInitRank(&handle->comm, ranks, id, rank) != ncclSuccess;
    if (MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm) != MPI_SUCCESS || failed) {
        if (handle->comm) (void)ncclCommAbort(handle->comm);
        throw std::runtime_error("periodic CCL communicator initialization failed");
    }
    return handle.release();
#else
    (void)comm;
    return nullptr;
#endif
}

void destroy_periodic_ccl(PeriodicCCL* ccl) noexcept {
    if (!ccl) return;
#if defined(GDLA_HAS_PANEL_CCL)
    if (ccl->comm) (void)ncclCommDestroy(ccl->comm);
#endif
    delete ccl;
}

void exchange_periodic_ccl(PeriodicCCL* ccl, void* stream,
                           const PeriodicCCLTransfer* sends, std::size_t num_sends,
                           const PeriodicCCLTransfer* recvs, std::size_t num_recvs) {
    if (!num_sends && !num_recvs) return;
#if defined(GDLA_HAS_PANEL_CCL)
    if (!ccl || !ccl->comm)
        throw std::logic_error("Periodic GPU halo exchange requires an active CCL communicator");
    auto gpu_stream = static_cast<gpuStream_t>(stream);
    check_ccl(ncclGroupStart(), "periodic CCL ncclGroupStart");
    ncclResult_t op_status = ncclSuccess;
    for (std::size_t i = 0; i < num_recvs; ++i) {
        if (!recvs[i].bytes) continue;
        ncclResult_t r = ncclRecv(recvs[i].ptr, recvs[i].bytes, ncclChar, recvs[i].peer, ccl->comm, gpu_stream);
        if (op_status == ncclSuccess && r != ncclSuccess) op_status = r;
    }
    for (std::size_t i = 0; i < num_sends; ++i) {
        if (!sends[i].bytes) continue;
        ncclResult_t s = ncclSend(sends[i].ptr, sends[i].bytes, ncclChar, sends[i].peer, ccl->comm, gpu_stream);
        if (op_status == ncclSuccess && s != ncclSuccess) op_status = s;
    }
    ncclResult_t end_status = ncclGroupEnd();
    check_ccl(op_status, "periodic CCL send/recv");
    check_ccl(end_status, "periodic CCL ncclGroupEnd");
#else
    (void)ccl; (void)stream; (void)sends; (void)recvs;
    throw std::runtime_error("Periodic GPU halo exchange requires GDLA_ENABLE_CCL=ON");
#endif
}

void broadcast_periodic_ccl(PeriodicCCL* ccl, void* stream,
                            const PeriodicCCLBroadcast* ops, std::size_t count) {
    if (!count) return;
#if defined(GDLA_HAS_PANEL_CCL)
    if (!ccl || !ccl->comm)
        throw std::logic_error("Periodic GPU broadcast requires an active CCL communicator");
    auto gpu_stream = static_cast<gpuStream_t>(stream);
    check_ccl(ncclGroupStart(), "periodic CCL broadcast ncclGroupStart");
    ncclResult_t op_status = ncclSuccess;
    for (std::size_t i = 0; i < count; ++i) {
        if (!ops[i].bytes) continue;
        ncclResult_t r = ncclBroadcast(ops[i].ptr, ops[i].ptr, ops[i].bytes,
                                       ncclChar, ops[i].root, ccl->comm, gpu_stream);
        if (op_status == ncclSuccess && r != ncclSuccess) op_status = r;
    }
    ncclResult_t end_status = ncclGroupEnd();
    check_ccl(op_status, "periodic CCL broadcast");
    check_ccl(end_status, "periodic CCL broadcast ncclGroupEnd");
#else
    (void)ccl; (void)stream; (void)ops;
    throw std::runtime_error("Periodic GPU broadcast requires GDLA_ENABLE_CCL=ON");
#endif
}

} // namespace gdla::contractions::periodic_detail

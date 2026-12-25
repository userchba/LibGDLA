// Device-to-device point-to-point collectives for periodic GPU contractions via RCCL/NCCL.
#pragma once
#include <mpi.h>
#include <cstddef>

namespace gdla::contractions::periodic_detail {

struct PeriodicCCL;

struct PeriodicCCLTransfer {
    int peer;
    void* ptr;
    std::size_t bytes;
};

struct PeriodicCCLBroadcast {
    void* ptr;
    std::size_t bytes;
    int root;
};

PeriodicCCL* create_periodic_ccl(MPI_Comm comm);
void destroy_periodic_ccl(PeriodicCCL* ccl) noexcept;
void exchange_periodic_ccl(PeriodicCCL* ccl, void* stream,
                           const PeriodicCCLTransfer* sends, std::size_t num_sends,
                           const PeriodicCCLTransfer* recvs, std::size_t num_recvs);
void broadcast_periodic_ccl(PeriodicCCL* ccl, void* stream,
                            const PeriodicCCLBroadcast* ops, std::size_t count);

} // namespace gdla::contractions::periodic_detail

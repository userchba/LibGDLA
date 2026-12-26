// DDLA implementation of the GPU operations used by the ported LibRI kernels.
#pragma once
#include <ddla/ddla.h>
#include <gdla/gdla_config.h>
#include <mpi.h>
#include <limits>
#include <stdexcept>

namespace gdla::contractions::periodic_detail {
#if GDLA_HAS_CHI0_KERNELS
void release_periodic_batch_pool(void* queue_handle) noexcept;
#endif
} // namespace gdla::contractions::periodic_detail

namespace gdla::contractions::detail::GPU_Backend {

using Queue = ddla::DdlaHandle_t;

class Context {
public:
    Context() = default;
    explicit Context(MPI_Comm comm) {
        try {
            prepare();
            // A launcher can expose just this rank's assigned device. Device
            // counts are process-local, even on a multi-GPU node.
            int devices = 0;
            const auto status = ddla::ddlaGetDeviceCount(queue_, &devices);
            int available = status == ddla::ddlaStatus_t::DDLA_STATUS_SUCCESS && devices > 0;
            MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, comm);
            if (!available)
                throw std::runtime_error("Each MPI rank running GPU contractions needs a visible device");
            connect(comm);
        } catch (...) {
            ddla::ddlaDestroy(queue_);
            throw;
        }
    }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    ~Context() {
#if GDLA_HAS_CHI0_KERNELS
        periodic_detail::release_periodic_batch_pool(queue_);
#endif
        ddla::ddlaDestroy(queue_);
    }
    Queue queue() const { return queue_; }

    // Keep handle creation local so callers can agree before collective setup.
    void prepare(bool host_mpi = false) {
        ddla::DDLA_CHECK(ddla::ddlaInit(queue_, ddla::DdlaBackend::GPU));
        if (host_mpi)
            ddla::DDLA_CHECK(ddla::ddlaSetCommunication(queue_, ddla::DdlaCommunication::MPI));
    }
    void connect(MPI_Comm comm) { ddla::DDLA_CHECK(ddla::ddlaSet(queue_, comm)); }

private:
    Queue queue_ = nullptr;
};

template<class T>
std::size_t bytes(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
        throw std::length_error("Device buffer size exceeds size_t");
    return count * sizeof(T);
}

template<class T> void allocate(T** pointer, std::size_t count, Queue queue) {
    ddla::DDLA_CHECK(ddla::ddlaMalloc(queue, pointer, bytes<T>(count)));
}
template<class T> void free(T* pointer, Queue queue) {
    ddla::DDLA_CHECK(ddla::ddlaFree(queue, pointer));
}
template<class T> void upload(std::size_t count, const T* host, T* device, Queue queue) {
    if (count) ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue, device, host, bytes<T>(count)));
}
template<class T> void download(std::size_t count, const T* device, T* host, Queue queue) {
    if (count) ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue, host, device, bytes<T>(count)));
}
inline void sync(Queue queue) { ddla::DDLA_CHECK(ddla::ddlaSynchronize(queue)); }

} // namespace gdla::contractions::detail::GPU_Backend

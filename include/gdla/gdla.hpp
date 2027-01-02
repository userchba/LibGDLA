#pragma once

#include <gdla/factor.hpp>
#include <gdla/options.hpp>
#include <gdla/pgemm.hpp>
#include <array>
#include <exception>
#include <optional>
#include <utility>

namespace gdla {

using Backend = ddla::DdlaBackend;
using Communication = ddla::DdlaCommunication;

// An owning handle for one collective process grid. Initialize MPI before
// creating the context; destroy its matrices and the context before MPI_Finalize.
class Context {
public:
    Context(MPI_Comm comm, Backend backend, int rows, int cols, char order,
            std::optional<Communication> communication) {
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        if (!initialized || finalized || comm == MPI_COMM_NULL)
            throw std::invalid_argument("gdla::init requires an active MPI communicator");
        if (order == 'r') order = 'R';
        if (order == 'c') order = 'C';
        int size;
        MPI_Comm_size(comm, &size);
        const std::array<int,5> args{rows, cols, order, static_cast<int>(backend),
            communication ? static_cast<int>(*communication) : -1};
        std::array<int,5> min_args{}, max_args{};
        MPI_Allreduce(args.data(), min_args.data(), 5, MPI_INT, MPI_MIN, comm);
        MPI_Allreduce(args.data(), max_args.data(), 5, MPI_INT, MPI_MAX, comm);
        const bool automatic = rows == 0 && cols == 0;
        if (min_args != max_args || (order != 'R' && order != 'C') ||
            (!automatic && (rows <= 0 || cols <= 0 || static_cast<long long>(rows)*cols != size)))
            throw std::invalid_argument("Inconsistent or invalid LibGDLA process grid configuration");
        try {
            // A rank can fail before the collective grid setup, e.g. if its
            // requested device backend is unavailable.
            std::exception_ptr error;
            try {
                ddla::DDLA_CHECK(ddla::ddlaInit(handle_, backend));
                if (communication) {
                    if (backend == Backend::GPU)
                        detail::require_device_transport(*communication);
                    ddla::DDLA_CHECK(ddla::ddlaSetCommunication(handle_, *communication));
                }
            } catch (...) { error = std::current_exception(); }
            int failed = error ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm);
            if (error) std::rethrow_exception(error);
            if (failed) throw std::runtime_error("LibGDLA backend initialization failed on a peer");
            if (automatic) ddla::DDLA_CHECK(ddla::ddlaSet(handle_, comm, order));
            else ddla::DDLA_CHECK(ddla::ddlaSet(handle_, comm, rows, cols, order));
        } catch (...) {
            if (handle_) ddla::ddlaDestroy(handle_);
            throw;
        }
    }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    ~Context() { if (handle_) ddla::ddlaDestroy(handle_); }

    Grid grid() const { return Grid(handle_); }
    ddla::DdlaHandle_t handle() const { return handle_; }

private:
    ddla::DdlaHandle_t handle_ = nullptr;
};

inline Context init(MPI_Comm comm, Backend backend, int rows = 0, int cols = 0,
                    char order = 'R', std::optional<Communication> communication = {}) {
    return Context(comm, backend, rows, cols, order, communication);
}

template<class T>
void gemm(char op_a, char op_b, T alpha, const Matrix<T>& a, const Matrix<T>& b,
          T beta, Matrix<T>& c) {
    pgemm(op_a, op_b, alpha, a, b, beta, c);
}

template<class T>
void gemmt(Uplo uplo, char op_a, char op_b, T alpha, const Matrix<T>& a,
           const Matrix<T>& b, T beta, Matrix<T>& c) {
    pgemmt(uplo, op_a, op_b, alpha, a, b, beta, c);
}

} // namespace gdla

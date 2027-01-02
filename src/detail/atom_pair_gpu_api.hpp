#pragma once

// Only the device runtime and BLAS binding vary by compiler.
// The contraction translation unit and device kernels are shared.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#if __has_include(<hipblas/hipblas.h>)
#include <hipblas/hipblas.h>
#else
#include <hipblas.h>
#endif
#define GPU_RUNTIME(name) hip##name
#define GPU_BLAS(name) hipblas##name
namespace gpu {
using Status = hipError_t;
using Stream = hipStream_t;
using BlasStatus = hipblasStatus_t;
using BlasHandle = hipblasHandle_t;
constexpr auto success = hipSuccess;
constexpr auto host_to_device = hipMemcpyHostToDevice;
constexpr auto device_to_host = hipMemcpyDeviceToHost;
constexpr auto device_to_device = hipMemcpyDeviceToDevice;
constexpr auto blas_success = HIPBLAS_STATUS_SUCCESS;
constexpr auto no_transpose = HIPBLAS_OP_N;
constexpr auto transpose = HIPBLAS_OP_T;
} // namespace gpu
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define GPU_RUNTIME(name) cuda##name
#define GPU_BLAS(name) cublas##name
namespace gpu {
using Status = cudaError_t;
using Stream = cudaStream_t;
using BlasStatus = cublasStatus_t;
using BlasHandle = cublasHandle_t;
constexpr auto success = cudaSuccess;
constexpr auto host_to_device = cudaMemcpyHostToDevice;
constexpr auto device_to_host = cudaMemcpyDeviceToHost;
constexpr auto device_to_device = cudaMemcpyDeviceToDevice;
constexpr auto blas_success = CUBLAS_STATUS_SUCCESS;
constexpr auto no_transpose = CUBLAS_OP_N;
constexpr auto transpose = CUBLAS_OP_T;
} // namespace gpu
#else
#error "Build this file with the HIP or CUDA compiler"
#endif

namespace gpu {
enum class BatchAlgorithm { Default, Algo0 };

inline BlasStatus dgemm_batched(BlasHandle handle, decltype(transpose) ta, decltype(transpose) tb,
                                int m, int n, int k, const double *alpha, const double **a, int lda,
                                const double **b, int ldb, const double *beta, double **c, int ldc,
                                int count, [[maybe_unused]] BatchAlgorithm algorithm) {
#if !defined(__HIPCC__) && CUDART_VERSION >= 11000
    if (algorithm == BatchAlgorithm::Algo0) {
        const auto status = cublasGemmBatchedEx(handle, ta, tb, m, n, k, alpha,
            reinterpret_cast<const void *const *>(a), CUDA_R_64F, lda,
            reinterpret_cast<const void *const *>(b), CUDA_R_64F, ldb, beta,
            reinterpret_cast<void *const *>(c), CUDA_R_64F, ldc, count, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_ALGO0);
        if (status != CUBLAS_STATUS_NOT_SUPPORTED) return status;
    }
#endif
    return GPU_BLAS(DgemmBatched)(handle, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, count);
}
} // namespace gpu

#define GPU_LAUNCH(kernel, blocks, threads, shared, stream, ...)                                             \
    kernel<<<blocks, threads, shared, stream>>>(__VA_ARGS__)

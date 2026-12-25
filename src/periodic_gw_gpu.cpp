#include "detail/atom_pair_gpu_api.hpp"
#include "detail/exx_slice.hpp"
#include <gdla/contractions/detail/periodic_chi_copy.hpp>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace gdla::contractions::periodic_detail {
namespace {

// All views index the same raw [v,s,j] tensor. The two closures consume
// [j,v,s] and [s,v,j] respectively. Move whole scalars without arithmetic.
template<class Word, bool both = false>
__global__ void reorder(Word* out,const Word* in,unsigned v,unsigned s,unsigned j,
                        int before,int after) {
    const unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=v*s*j) return;
    const unsigned l=t%j,x=(t/j)%s,h=t/(j*s);
    const unsigned a=(l*v+h)*s+x,b=(x*v+h)*j+l;
    if constexpr (both) {
        out[b]=in[t];
        out[std::size_t(v)*s*j+a]=in[t];
    } else {
        out[after==1 ? a : after==2 ? b : t]=in[before==1 ? a : before==2 ? b : t];
    }
}
} // namespace

// The two exchange attachments share the same [v,s,j] source.
void pack_exx_coeff(void* stream, double* out, const double* in, int v, int s, int j) {
#if defined(__HIPCC__)
    auto queue=static_cast<hipStream_t>(stream);
#else
    auto queue=static_cast<cudaStream_t>(stream);
#endif
    const unsigned n=unsigned(v)*s*j;
    reorder<double,true><<<(n+255)/256,256,0,queue>>>(out,in,v,s,j,0,0);
    const auto status=GPU_RUNTIME(GetLastError)();
    if (status!=gpu::success)
        throw std::runtime_error(GPU_RUNTIME(GetErrorString)(status));
}

void permute_gw_coeff(void* stream,void* scratch,void* block,int bytes,
                      int v,int s,int j,int before,int after) {
#if defined(__HIPCC__)
    auto queue=static_cast<hipStream_t>(stream);
#else
    auto queue=static_cast<cudaStream_t>(stream);
#endif
    // Arena::add already validates each block's element count against INT_MAX.
    const unsigned n=unsigned(v)*s*j;
    if (!n || before==after) return;
    const auto launch=[&](auto word) {
        using Word=decltype(word);
        reorder<Word><<<(n+255)/256,256,0,queue>>>(static_cast<Word*>(scratch),
            static_cast<const Word*>(block),v,s,j,before,after);
    };
    switch (bytes) {
    case 4: launch(std::uint32_t{}); break;
    case 8: launch(std::uint64_t{}); break;
    case 16: launch(uint4{}); break;
    default: throw std::invalid_argument("Unsupported periodic GW scalar size");
    }
    auto status=GPU_RUNTIME(GetLastError)();
    if (status==gpu::success)
        status=GPU_RUNTIME(MemcpyAsync)(block,scratch,std::size_t(n)*bytes,
                                        GPU_RUNTIME(MemcpyDeviceToDevice),queue);
    if (status!=gpu::success)
        throw std::runtime_error(std::string("Periodic GW coefficient permutation failed (")+
                                 GPU_RUNTIME(GetErrorString)(status)+")");
}

namespace {
template<class Scalar>
__device__ inline void add_reduce_scalar(Scalar& acc, Scalar v) { acc += v; }

template<>
__device__ inline void add_reduce_scalar<double2>(double2& acc, double2 v) {
    acc.x += v.x;
    acc.y += v.y;
}

template<class Scalar>
__global__ void reduce_gw_partials_kernel(const GwReduceGroup* groups) {
    const auto g = groups[blockIdx.y];
    const auto* src = static_cast<const Scalar*>(g.partials);
    auto* dst = static_cast<Scalar*>(g.target);
    const std::size_t stride = static_cast<std::size_t>(g.elements);
    for (int e = int(blockIdx.x * blockDim.x + threadIdx.x); e < g.elements;
         e += int(gridDim.x * blockDim.x)) {
        Scalar acc{};
        for (int t = 0; t < g.count; ++t)
            add_reduce_scalar(acc, src[std::size_t(t) * stride + std::size_t(e)]);
        add_reduce_scalar(dst[e], acc);
    }
}

} // namespace

void reduce_gw_partials(void* stream,const GwReduceGroup* device_groups,
                        std::size_t num_groups,std::size_t largest_elements,
                        int scalar_bytes) {
    if (!num_groups || !largest_elements) return;
#if defined(__HIPCC__)
    auto queue=static_cast<hipStream_t>(stream);
#else
    auto queue=static_cast<cudaStream_t>(stream);
#endif
    constexpr unsigned block=256;
    constexpr unsigned blocks_per_group=16;
    const auto blocks=unsigned(std::min<std::size_t>(blocks_per_group,(largest_elements-1)/block+1));
    while (num_groups) {
        const auto n=unsigned(std::min<std::size_t>(65535,num_groups));
        const dim3 grid(blocks,n);
        switch (scalar_bytes) {
        case 4:
            reduce_gw_partials_kernel<float><<<grid,block,0,queue>>>(device_groups);
            break;
        case 8:
            reduce_gw_partials_kernel<double><<<grid,block,0,queue>>>(device_groups);
            break;
        case 16:
            reduce_gw_partials_kernel<double2><<<grid,block,0,queue>>>(device_groups);
            break;
        default:
            throw std::invalid_argument("Unsupported periodic GW reduction scalar size");
        }
        const auto status=GPU_RUNTIME(GetLastError)();
        if (status!=gpu::success)
            throw std::runtime_error(std::string("Periodic GW partial reduction failed (")+
                                     GPU_RUNTIME(GetErrorString)(status)+")");
        device_groups+=n;
        num_groups-=n;
    }
}

namespace {
constexpr int kMaxBatchStreams = 8;
constexpr int kMaxBatchWorkers = kMaxBatchStreams - 1;

#if defined(__HIPCC__)
using GpuStream = hipStream_t;
using GpuEvent = hipEvent_t;
using BlasDoubleComplex = hipblasDoubleComplex;
#else
using GpuStream = cudaStream_t;
using GpuEvent = cudaEvent_t;
using BlasDoubleComplex = cuDoubleComplex;
#endif

int default_batch_streams() noexcept {
    // CUDA cuBLAS handles (~8.5 MiB each, ~4.5 us host dispatch) overlap tail waves strongly at K=4.
    // HIP hipBLAS on DTK 25.04.3 (~104 MiB each, ~14 us host dispatch) regresses DGEMM when fanned out.
#if defined(__HIPCC__)
    return 1;
#else
    return 4;
#endif
}

struct BatchStreamPool {
    GpuEvent ready = nullptr;
    std::array<GpuStream, kMaxBatchWorkers> streams{};
    std::array<gpu::BlasHandle, kMaxBatchWorkers> blas{};
    std::array<GpuEvent, kMaxBatchWorkers> done{};
    int initialized = 0;

    void ensure(int workers) {
        if (!ready) {
            const auto st = GPU_RUNTIME(EventCreateWithFlags)(&ready, GPU_RUNTIME(EventDisableTiming));
            if (st != gpu::success)
                throw std::runtime_error(std::string("Periodic BatchGemm ready event create failed (") +
                                         GPU_RUNTIME(GetErrorString)(st) + ")");
        }
        while (initialized < workers) {
            const int i = initialized;
            auto st = GPU_RUNTIME(StreamCreateWithFlags)(&streams[i], GPU_RUNTIME(StreamNonBlocking));
            if (st != gpu::success)
                throw std::runtime_error(std::string("Periodic BatchGemm stream create failed (") +
                                         GPU_RUNTIME(GetErrorString)(st) + ")");
            const auto bst = GPU_BLAS(Create)(&blas[i]);
            if (bst != gpu::blas_success) {
                (void)GPU_RUNTIME(StreamDestroy)(streams[i]);
                streams[i] = nullptr;
                throw std::runtime_error("Periodic BatchGemm BLAS handle create failed");
            }
            const auto sst = GPU_BLAS(SetStream)(blas[i], streams[i]);
            if (sst != gpu::blas_success) {
                (void)GPU_BLAS(Destroy)(blas[i]);
                (void)GPU_RUNTIME(StreamDestroy)(streams[i]);
                blas[i] = nullptr;
                streams[i] = nullptr;
                throw std::runtime_error("Periodic BatchGemm BLAS set stream failed");
            }
            st = GPU_RUNTIME(EventCreateWithFlags)(&done[i], GPU_RUNTIME(EventDisableTiming));
            if (st != gpu::success) {
                (void)GPU_BLAS(Destroy)(blas[i]);
                (void)GPU_RUNTIME(StreamDestroy)(streams[i]);
                blas[i] = nullptr;
                streams[i] = nullptr;
                throw std::runtime_error(std::string("Periodic BatchGemm done event create failed (") +
                                         GPU_RUNTIME(GetErrorString)(st) + ")");
            }
            ++initialized;
        }
    }

    ~BatchStreamPool() {
        for (int i = 0; i < initialized; ++i) {
            if (done[i]) (void)GPU_RUNTIME(EventDestroy)(done[i]);
            if (blas[i]) (void)GPU_BLAS(Destroy)(blas[i]);
            if (streams[i]) (void)GPU_RUNTIME(StreamDestroy)(streams[i]);
        }
        if (ready) (void)GPU_RUNTIME(EventDestroy)(ready);
    }
};

std::mutex g_batch_pool_mutex;
std::unordered_map<void*, std::shared_ptr<BatchStreamPool>> g_batch_pools;

void check_runtime(gpu::Status st, const char* what) {
    if (st != gpu::success)
        throw std::runtime_error(std::string(what) + " (" + GPU_RUNTIME(GetErrorString)(st) + ")");
}

void check_blas(gpu::BlasStatus st, const char* what) {
    if (st != gpu::blas_success)
        throw std::runtime_error(std::string(what) + " (status=" + std::to_string(int(st)) + ")");
}
} // namespace

bool periodic_batch_default_vbatched() noexcept {
    // HIP gfx906 (DTK 25.04.3): bucketed hipBLAS beats MAGMA vbatched across all tested E2E cases.
    // CUDA V100: MAGMA fused vbatched beats bucketed cuBLAS on 72-atom supercells (bn72/bn72i);
    // LIBGDLA_PERIODIC_GW_BATCH=batched (default K=4) stays available as opt-in.
#if defined(__HIPCC__)
    return false;
#else
    return true;
#endif
}

int periodic_batch_stream_limit() {
    const char* raw = std::getenv("LIBGDLA_PERIODIC_GW_BATCH_STREAMS");
    if (!raw || !*raw) return default_batch_streams();
    errno = 0;
    char* end = nullptr;
    const long val = std::strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || val < 1 || val > kMaxBatchStreams)
        throw std::invalid_argument(
            std::string("Invalid LIBGDLA_PERIODIC_GW_BATCH_STREAMS='") + raw + "' (expected 1..8)");
    return int(val);
}

void release_periodic_batch_pool(void* queue_handle) noexcept {
    if (!queue_handle) return;
    std::shared_ptr<BatchStreamPool> dead;
    {
        std::lock_guard<std::mutex> lock(g_batch_pool_mutex);
        auto it = g_batch_pools.find(queue_handle);
        if (it == g_batch_pools.end()) return;
        dead = std::move(it->second);
        g_batch_pools.erase(it);
    }
    // Destroy outside lock; wait for any pending worker work before teardown.
    if (dead) {
        for (int i = 0; i < dead->initialized; ++i)
            (void)GPU_RUNTIME(StreamSynchronize)(dead->streams[i]);
    }
}

void launch_periodic_batched_gemm(
    void* queue_handle, void* main_stream, int max_streams,
    bool trans_a_col, bool trans_b_col,
    const std::array<int, 6>* dims, const int* counts, const std::size_t* ptr_offsets,
    std::size_t group_count, const void* device_ptrs,
    bool is_complex, const void* alpha, const void* beta,
    void (*run_main)(void*, const std::uint8_t*, std::size_t), void* run_main_ctx) {
    const int active = std::min(std::max(1, std::min(max_streams, kMaxBatchStreams)), int(group_count));
    if (active <= 1) {
        std::vector<std::uint8_t> assign(group_count, 0);
        run_main(run_main_ctx, assign.data(), group_count);
        return;
    }

    // Greedy LPT assignment of buckets onto streams 0 (caller's stream) .. active-1.
    constexpr std::size_t kStackGroups = 64;
    std::array<std::size_t, kStackGroups> stack_order{};
    std::array<std::uint8_t, kStackGroups> stack_assign{};
    std::vector<std::size_t> heap_order;
    std::vector<std::uint8_t> heap_assign;
    std::size_t* order = stack_order.data();
    std::uint8_t* assign = stack_assign.data();
    if (group_count > kStackGroups) {
        heap_order.resize(group_count);
        heap_assign.assign(group_count, 0);
        order = heap_order.data();
        assign = heap_assign.data();
    }
    for (std::size_t b = 0; b < group_count; ++b) order[b] = b;
    std::sort(order, order + group_count, [&](std::size_t x, std::size_t y) {
        const double wx = double(counts[x]) * dims[x][0] * dims[x][1] * dims[x][2];
        const double wy = double(counts[y]) * dims[y][0] * dims[y][1] * dims[y][2];
        return wx > wy;
    });
    std::array<double, kMaxBatchStreams> load{};
    std::array<bool, kMaxBatchWorkers> worker_used{};
    int max_worker = 0;
    for (std::size_t oi = 0; oi < group_count; ++oi) {
        const auto b = order[oi];
        int best = 0;
        for (int s = 1; s < active; ++s)
            if (load[s] < load[best]) best = s;
        assign[b] = std::uint8_t(best);
        load[best] += double(counts[b]) * dims[b][0] * dims[b][1] * dims[b][2];
        if (best > 0) {
            worker_used[best - 1] = true;
            max_worker = std::max(max_worker, best);
        }
    }

    std::shared_ptr<BatchStreamPool> pool;
    {
        std::lock_guard<std::mutex> lock(g_batch_pool_mutex);
        auto& slot = g_batch_pools[queue_handle];
        if (!slot) slot = std::make_shared<BatchStreamPool>();
        pool = slot;
    }
    pool->ensure(max_worker);

    auto main_s = static_cast<GpuStream>(main_stream);
    const auto ta = trans_a_col ? gpu::transpose : gpu::no_transpose;
    const auto tb = trans_b_col ? gpu::transpose : gpu::no_transpose;

    check_runtime(GPU_RUNTIME(EventRecord)(pool->ready, main_s), "Periodic BatchGemm ready event record failed");
    for (int w = 0; w < max_worker; ++w) {
        if (!worker_used[w]) continue;
        check_runtime(GPU_RUNTIME(StreamWaitEvent)(pool->streams[w], pool->ready, 0),
                      "Periodic BatchGemm worker wait failed");
    }

    try {
        // Dispatch worker streams first so the GPU starts them before main-stream submission completes.
        for (std::size_t oi = 0; oi < group_count; ++oi) {
            const auto b = order[oi];
            const int s = int(assign[b]);
            if (s == 0) continue;
            const auto& d = dims[b];
            const int g = counts[b];
            const int w = s - 1;
            if (!is_complex) {
                auto base = static_cast<double* const*>(const_cast<void*>(device_ptrs)) + ptr_offsets[b];
                check_blas(GPU_BLAS(DgemmBatched)(
                    pool->blas[w], ta, tb, d[0], d[1], d[2],
                    static_cast<const double*>(alpha),
                    const_cast<const double* const*>(base), d[3],
                    const_cast<const double* const*>(base + g), d[4],
                    static_cast<const double*>(beta),
                    base + 2 * g, d[5], g), "Periodic BatchGemm DgemmBatched failed");
            } else {
                auto base = static_cast<BlasDoubleComplex* const*>(const_cast<void*>(device_ptrs)) + ptr_offsets[b];
                const auto* a_ptr = static_cast<const double*>(alpha);
                const auto* b_ptr = static_cast<const double*>(beta);
                const BlasDoubleComplex za{a_ptr[0], a_ptr[1]};
                const BlasDoubleComplex zb{b_ptr[0], b_ptr[1]};
                check_blas(GPU_BLAS(ZgemmBatched)(
                    pool->blas[w], ta, tb, d[0], d[1], d[2],
                    &za,
                    const_cast<const BlasDoubleComplex* const*>(base), d[3],
                    const_cast<const BlasDoubleComplex* const*>(base + g), d[4],
                    &zb,
                    base + 2 * g, d[5], g), "Periodic BatchGemm ZgemmBatched failed");
            }
        }
        for (int w = 0; w < max_worker; ++w) {
            if (!worker_used[w]) continue;
            check_runtime(GPU_RUNTIME(EventRecord)(pool->done[w], pool->streams[w]),
                          "Periodic BatchGemm done event record failed");
        }
        // Overlap stream-0 buckets on the caller's stream with active workers.
        run_main(run_main_ctx, assign, group_count);
        for (int w = 0; w < max_worker; ++w) {
            if (!worker_used[w]) continue;
            check_runtime(GPU_RUNTIME(StreamWaitEvent)(main_s, pool->done[w], 0),
                          "Periodic BatchGemm join wait failed");
        }
    } catch (...) {
        for (int w = 0; w < max_worker; ++w) {
            if (worker_used[w]) (void)GPU_RUNTIME(StreamSynchronize)(pool->streams[w]);
        }
        throw;
    }
}

} // namespace gdla::contractions::periodic_detail


namespace gdla::contractions::exx_detail {
namespace {
template<bool scatter>
__global__ void copy_selection(double* dst, const double* src, Slice s) {
    const unsigned t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= unsigned(s.batches*s.rows*s.cols)) return;
    const unsigned col = t%s.cols, row = (t/s.cols)%s.rows, batch = (t/s.cols)/s.rows;
    const unsigned index = (batch*s.source_rows + (s.r ? s.r[row] : row))*s.source_cols
                         + (s.c ? s.c[col] : col);
    // Both axes are injective and successive scatters use the same stream.
    if constexpr (scatter) dst[index] += src[t];
    else dst[t] = src[index];
}
} // namespace

void device_slice(void* stream, double* dst, const double* src, Slice s, bool scatter) {
#if defined(__HIPCC__)
    auto queue = static_cast<hipStream_t>(stream);
#else
    auto queue = static_cast<cudaStream_t>(stream);
#endif
    const auto blocks = (unsigned(s.size())+255)/256;
    if (scatter) copy_selection<true><<<blocks,256,0,queue>>>(dst,src,s);
    else copy_selection<false><<<blocks,256,0,queue>>>(dst,src,s);
    const auto status = GPU_RUNTIME(GetLastError)();
    if (status != gpu::success)
        throw std::runtime_error(GPU_RUNTIME(GetErrorString)(status));
}
} // namespace gdla::contractions::exx_detail

#include "detail/atom_pair_gpu_api.hpp"
#include "detail/exx_slice.hpp"
#include <gdla/contractions/detail/periodic_chi_copy.hpp>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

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

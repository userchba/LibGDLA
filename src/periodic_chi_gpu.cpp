#include <gdla/contractions/detail/periodic_chi_copy.hpp>
#include "detail/atom_pair_gpu_api.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace gdla::contractions::periodic_detail {
namespace {

template<class Word,class Index>
__global__ void copy_tiles(const ChiCopy* copies) {
    const auto tile=copies[blockIdx.y];
    const auto* source=static_cast<const Word*>(tile.source);
    auto* target=static_cast<Word*>(tile.target);
    const Index plane=Index(tile.extent[1])*tile.extent[2];
    const Index size=Index(tile.extent[0])*plane;
    const auto width=Index(tile.extent[2]);
    const bool contiguous=tile.source_stride[2]==1 && tile.target_stride[2]==1 &&
        tile.source_stride[1]==width && tile.target_stride[1]==width;
    for (Index id=Index(blockIdx.x)*blockDim.x+threadIdx.x;
         id<size;id+=Index(gridDim.x)*blockDim.x) {
        const auto u=id/plane,i=id%plane;
        auto to=u*tile.target_stride[0]+i,from=u*tile.source_stride[0]+i;
        if (!contiguous) {
            const auto j=i/width,p=i%width;
            to=u*tile.target_stride[0]+j*tile.target_stride[1]+p*tile.target_stride[2];
            from=u*tile.source_stride[0]+j*tile.source_stride[1]+p*tile.source_stride[2];
        }
        target[to]=source ? source[from] : Word{};
    }
}

} // namespace

void copy_chi_tiles(void* stream,const ChiCopy* device_copies,std::size_t count,
                    std::size_t largest_tile,int scalar_bytes) {
    if (!count) return;
#if defined(__HIPCC__)
    auto queue=static_cast<hipStream_t>(stream);
#else
    auto queue=static_cast<cudaStream_t>(stream);
#endif
    constexpr unsigned block=256;
    constexpr unsigned blocks_per_tile=16;
    const auto blocks=unsigned(std::min<std::size_t>(blocks_per_tile,(largest_tile-1)/block+1));
    const bool wide=largest_tile>std::numeric_limits<std::uint32_t>::max()-block*blocks_per_tile;
    while (count) {
        const auto n=unsigned(std::min<std::size_t>(65535,count));
        const dim3 grid(blocks,n);
        const auto launch=[&](auto word) {
            using Word=decltype(word);
            if (wide) {
                copy_tiles<Word,std::uint64_t><<<grid,block,0,queue>>>(device_copies);
            } else {
                copy_tiles<Word,std::uint32_t><<<grid,block,0,queue>>>(device_copies);
            }
        };
        switch (scalar_bytes) {
        case 4: launch(std::uint32_t{}); break;
        case 8: launch(std::uint64_t{}); break;
        case 16: launch(uint4{}); break;
        default: throw std::invalid_argument("Unsupported periodic chi0 device element size");
        }
        const auto status=GPU_RUNTIME(GetLastError)();
        if (status!=gpu::success)
            throw std::runtime_error(std::string("Periodic chi0 device packing: ")+
                                     GPU_RUNTIME(GetErrorString)(status));
        device_copies+=n;
        count-=n;
    }
}

namespace {

template<int ScalarBytes>
__device__ inline double load_abs_element(const void* data,std::size_t i);

template<>
__device__ inline double load_abs_element<4>(const void* data,std::size_t i) {
    return static_cast<double>(fabsf(static_cast<const float*>(data)[i]));
}

template<>
__device__ inline double load_abs_element<8>(const void* data,std::size_t i) {
    return fabs(static_cast<const double*>(data)[i]);
}

template<>
__device__ inline double load_abs_element<16>(const void* data,std::size_t i) {
    const double2 v=static_cast<const double2*>(data)[i];
    return hypot(v.x,v.y);
}

template<int ScalarBytes>
__global__ void block_max_norms_kernel(const BlockNormSpec* specs,double* norms) {
    __shared__ double shared[256];
    const auto spec=specs[blockIdx.x];
    double local_max=0.0;
    for (std::size_t i=threadIdx.x;i<spec.size;i+=blockDim.x) {
        const double v=load_abs_element<ScalarBytes>(spec.data,i);
        if (v>local_max) local_max=v;
    }
    shared[threadIdx.x]=local_max;
    __syncthreads();
    for (unsigned stride=128;stride>0;stride>>=1) {
        if (threadIdx.x<stride && shared[threadIdx.x+stride]>shared[threadIdx.x]) {
            shared[threadIdx.x]=shared[threadIdx.x+stride];
        }
        __syncthreads();
    }
    if (threadIdx.x==0) norms[blockIdx.x]=shared[0];
}

} // namespace

void compute_block_max_norms(void* stream,const BlockNormSpec* device_specs,
                             std::size_t count,int scalar_bytes,
                             double* device_norms) {
    if (!count) return;
#if defined(__HIPCC__)
    auto queue=static_cast<hipStream_t>(stream);
#else
    auto queue=static_cast<cudaStream_t>(stream);
#endif
    constexpr unsigned block=256;
    while (count) {
        const auto n=unsigned(std::min<std::size_t>(65535,count));
        switch (scalar_bytes) {
        case 4:
            block_max_norms_kernel<4><<<n,block,0,queue>>>(device_specs,device_norms);
            break;
        case 8:
            block_max_norms_kernel<8><<<n,block,0,queue>>>(device_specs,device_norms);
            break;
        case 16:
            block_max_norms_kernel<16><<<n,block,0,queue>>>(device_specs,device_norms);
            break;
        default:
            throw std::invalid_argument("Unsupported periodic block norm device element size");
        }
        const auto status=GPU_RUNTIME(GetLastError)();
        if (status!=gpu::success)
            throw std::runtime_error(std::string("Periodic block norm reduction: ")+
                                     GPU_RUNTIME(GetErrorString)(status));
        device_specs+=n;
        device_norms+=n;
        count-=n;
    }
}

} // namespace gdla::contractions::periodic_detail

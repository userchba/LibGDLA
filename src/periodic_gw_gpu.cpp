#include "detail/atom_pair_gpu_api.hpp"
#include "detail/exx_slice.hpp"
#include "detail/exx_columns.hpp"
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


namespace gdla::contractions::exx_detail {
namespace {
// All threads in the block reach each barrier, including empty rows.
template<int Width>
__device__ double row_sum(double value) {
    __shared__ double sums[Width];
    const int lane = threadIdx.x;
    sums[lane] = value;
    __syncthreads();
    for (int s = Width/2; s; s /= 2) {
        if (lane < s) sums[lane] += sums[lane+s];
        __syncthreads();
    }
    return sums[0];
}

constexpr int threads = 128;
__global__ void squared_norms(double* norms, const double* e, int m, int n) {
    const int i = blockIdx.x;
    double sum = 0;
    for (int v = threadIdx.x; v < m; v += threads) {
        const double a = e[v*n+i];
        sum += a*a;
    }
    sum = row_sum<threads>(sum);
    if (!threadIdx.x) norms[i] = sum;
}

template<bool Dense>
__global__ void expand_columns(double* dst, const double* f, EXXPanel a) {
    const unsigned t = blockIdx.x*blockDim.x+threadIdx.x;
    if (t >= unsigned(a.np*a.nv*a.nk)) return;
    const int k = t%a.nk, v = (t/a.nk)%a.nv, p = t/(a.nk*a.nv);
    const int offset = a.map[p*a.nk+k];
    dst[t] = !Dense && offset < 0 ? 0. : f[v*a.stride+offset];
}

void check_exx_launch() {
    auto status = GPU_RUNTIME(GetLastError)();
    if (status != gpu::success)
        throw std::runtime_error(GPU_RUNTIME(GetErrorString)(status));
}
} // namespace

void device_exx_panel(void* stream, double* dst, const double* f, EXXPanel a) {
    const auto queue = static_cast<GPU_RUNTIME(Stream_t)>(stream);
    const unsigned n = unsigned(a.np)*a.nv*a.nk;
    if (a.dense) expand_columns<true><<<(n+threads-1)/threads,threads,0,queue>>>(dst,f,a);
    else expand_columns<false><<<(n+threads-1)/threads,threads,0,queue>>>(dst,f,a);
    check_exx_launch();
}
void device_exx_norms(void* stream, double* norms, const double* e, int m, int n) {
    const auto queue = static_cast<GPU_RUNTIME(Stream_t)>(stream);
    squared_norms<<<n,threads,0,queue>>>(norms,e,m,n);
    check_exx_launch();
}
} // namespace gdla::contractions::exx_detail

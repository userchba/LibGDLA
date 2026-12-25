#pragma once

#include <cstddef>

namespace gdla::contractions::periodic_detail {

// Both views use the same logical indices (auxiliary, partner AO, local AO).
// The strides are in scalar elements. A missing source represents a zero tile.
struct ChiCopy {
    const void* source;
    void* target;
    std::size_t source_stride[3];
    std::size_t target_stride[3];
    int extent[3];
};

void copy_chi_tiles(void* stream,const ChiCopy* device_copies,std::size_t count,
                    std::size_t largest_tile,int scalar_bytes);

// All offsets are inside the int-bounded X arena. One destination has
// one writer. Its source is a direct GEMM result, never another image.
struct ChiXRow { int begin,end; };
struct ChiXEntry { int index; double weight,imag; };
struct ChiXJob { int src,dst,start[3],dim[3]; bool conjugate; };

#if defined(__HIPCC__) || defined(__CUDACC__)
#define GDLA_X_HD __host__ __device__
#else
#define GDLA_X_HD
#endif
GDLA_X_HD inline double chi_x_element(const ChiXJob& job,const ChiXRow* rows,const ChiXEntry* entries,
                            const double* src,int u,int j,int p) {
    const auto a=rows[job.start[0]+u],b=rows[job.start[1]+j],c=rows[job.start[2]+p];
    double value=0;
    for (int i=a.begin;i<a.end;++i) {
        double partner=0;
        for (int k=b.begin;k<b.end;++k) {
            const int base=(entries[i].index*job.dim[1]+entries[k].index)*job.dim[2];
            double local=0;
            for (int l=c.begin;l<c.end;++l)
                local+=entries[l].weight*src[base+entries[l].index];
            partner+=entries[k].weight*local;
        }
        value+=entries[i].weight*partner;
    }
    return value;
}

// std::complex<double> arrays have interleaved real/imaginary components.
// Keep job offsets in scalar elements, including on HIP/CUDA.
struct ChiXValue {
    double re,im;
    GDLA_X_HD void add(ChiXEntry e,ChiXValue x) {
        re+=e.weight*x.re-e.imag*x.im;
        im+=e.weight*x.im+e.imag*x.re;
    }
};

template<bool Complex>
GDLA_X_HD inline void rotate_x_entry(const ChiXJob& t,const ChiXRow* rows,const ChiXEntry* entries,
                                    const double* src,double* dst,int u,int j,int p) {
    const auto out=std::size_t((u*t.dim[1]+j)*t.dim[2]+p);
    if constexpr (!Complex) {
        dst[out]=chi_x_element(t,rows,entries,src,u,j,p);
    } else {
        const auto a=rows[t.start[0]+u],b=rows[t.start[1]+j],c=rows[t.start[2]+p];
        ChiXValue value{};
        for (int i=a.begin;i<a.end;++i) {
            ChiXValue partner{};
            for (int k=b.begin;k<b.end;++k) {
                const int base=(entries[i].index*t.dim[1]+entries[k].index)*t.dim[2];
                ChiXValue local{};
                for (int l=c.begin;l<c.end;++l) {
                    const auto offset=2*std::size_t(base+entries[l].index);
                    local.add(entries[l],{src[offset],t.conjugate ? -src[offset+1] : src[offset+1]});
                }
                partner.add(entries[k],local);
            }
            value.add(entries[i],partner);
        }
        dst[2*out]=value.re;
        dst[2*out+1]=value.im;
    }
}
#undef GDLA_X_HD

void restore_chi_x(void* stream,void* x,const ChiXJob* jobs,std::size_t count,
                   const ChiXRow* rows,const ChiXEntry* entries,bool complex_values);

struct BlockNormSpec {
    const void* data;
    std::size_t size;
};

void compute_block_max_norms(void* stream,const BlockNormSpec* device_specs,
                             std::size_t count,int scalar_bytes,
                             double* device_norms);

// Sum `count` contiguous partial tiles of length `elements` into `target` in exact order.
struct GwReduceGroup {
    const void* partials;
    void* target;
    int count;
    int elements;
};

void reduce_gw_partials(void* stream,const GwReduceGroup* device_groups,
                        std::size_t num_groups,std::size_t largest_elements,
                        int scalar_bytes);

} // namespace gdla::contractions::periodic_detail

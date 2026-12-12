#pragma once
#include "periodic_distribution.hpp"
#include <RI/global/Blas_Interface.h>
#include <memory>
#include <optional>

namespace gdla::contractions::periodic_detail {
struct Comm {
    MPI_Comm value = MPI_COMM_NULL;
    Comm() = default;
    Comm(const Comm&) = delete;
    ~Comm() {
        if (value==MPI_COMM_NULL) return;
        int finished;
        MPI_Finalized(&finished);
        if (!finished) MPI_Comm_free(&value);
    }
};

inline std::unique_ptr<Comm> duplicate_comm(MPI_Comm comm,Verdict& verdict) {
    std::unique_ptr<Comm> next;
    verdict.run([&] { next=std::make_unique<Comm>(); });
    verdict.agree();
    MPI_Comm_dup(comm,&next->value);
    return next;
}

enum class Stage { LeftCG, RightCG, Close22, Close21, Close12, Pair11, Close11 };
struct Term {
    Key out;
    std::array<Key,3> input;
};
template<class T>
void gemm(bool ta,bool tb,int m,int n,int k,const T* a,const T* b,T* out,bool add=false) {
    RI::Blas_Interface::gemm(ta?'T':'N',tb?'T':'N',m,n,k,T(1),a,ta?m:k,
                             b,tb?k:n,add?T(1):T(0),out,n);
}

// Close21 and Close12 visit W first. All C images joined to that W share
// the same X, so one CPU panel needs only the last packed W-X product.
template<class T> struct ProductScratch {
    std::vector<T> temporary,packed;
    std::optional<Key> last_w;
};

template<class T>
void product(ProductScratch<T>& scratch,Stage stage,const Key& w_key,const RI::Tensor<T>& a,const RI::Tensor<T>& b,
             const RI::Tensor<T>* third,RI::Tensor<T>& out) {
    if (stage==Stage::LeftCG || stage==Stage::RightCG) {
        gemm(false,stage==Stage::RightCG,a.shape[0]*a.shape[1],out.shape[2],a.shape[2],
             a.ptr(),b.ptr(),out.ptr(),true);
        return;
    }
    if (stage==Stage::Close11) {
        gemm(false,false,out.shape[0],out.shape[1],a.shape[1]*a.shape[2],
             a.ptr(),b.ptr(),out.ptr(),true);
        return;
    }
    const auto& c=*third;
    if (stage==Stage::Pair11) {
        // The first GEMM already stores (p,i*v). Its ordinary transpose is (i*v,p).
        const size_t u=a.shape[0],p=a.shape[1],i=a.shape[2],v=b.shape[1],s=c.shape[1];
        scratch.temporary.resize(p*i*v);
        gemm(true,false,p*i,v,u,a.ptr(),b.ptr(),scratch.temporary.data());
        gemm(true,false,i*v,s,p,scratch.temporary.data(),c.ptr(),out.ptr(),true);
        return;
    }
    const bool reverse=stage==Stage::Close12;
    const size_t u=a.shape[0], p=a.shape[1], j=a.shape[2];
    const size_t v=c.shape[0];
    if (stage==Stage::Close22 || scratch.last_w!=w_key) {
        scratch.temporary.resize(v*p*j);
        scratch.packed.resize(p*v*j);
        gemm(!reverse,false,v,p*j,u,b.ptr(),a.ptr(),scratch.temporary.data());
        for (size_t f=0;f<p;++f) for (size_t h=0;h<v;++h)
            std::copy_n(scratch.temporary.data()+(h*p+f)*j,j,scratch.packed.data()+(f*v+h)*j);
        scratch.last_w=w_key;
    }
    if (stage==Stage::Close22) {
        const size_t s=c.shape[1];
        scratch.temporary.resize(s*v*j);
        for (size_t f=0;f<s;++f) for (size_t h=0;h<v;++h)
            std::copy_n(c.ptr()+(h*s+f)*j,j,scratch.temporary.data()+(f*v+h)*j);
        gemm(false,true,p,s,v*j,scratch.packed.data(),scratch.temporary.data(),out.ptr(),true);
    } else if (reverse) {
        // Directly accumulate the transpose of packed * C into physical (I,B).
        gemm(true,true,c.shape[2],p,v*j,c.ptr(),scratch.packed.data(),out.ptr(),true);
    } else {
        gemm(false,false,p,c.shape[2],v*j,scratch.packed.data(),c.ptr(),out.ptr(),true);
    }
}
} // namespace gdla::contractions::periodic_detail

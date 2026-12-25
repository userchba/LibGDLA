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

// Preserve the seven GW profile indices. Crossed is a general Loop3
// contraction only and never indexes a GW stage array.
enum class Stage { LeftCG, RightCG, Close22, Close21, Close12, Pair11, Close11, CloseCrossed };
using Loop3Stage = Stage;

enum class Reuse { None, WC, WX, CW };
struct Operands {
    std::array<Field,3> field;
    int count;
    int varying; // the single operand that changes between time signs
    Reuse reuse;
};

constexpr Operands operands(Stage stage) {
    switch (stage) {
    case Stage::LeftCG: case Stage::RightCG: return {{C,G,G},2,1,Reuse::None};
    case Stage::Pair11: return {{C,W,G},3,2,Reuse::CW};
    case Stage::Close11: return {{H,C,C},2,0,Reuse::None};
    case Stage::Close22: return {{X,W,C},3,0,Reuse::WC};
    case Stage::Close21: case Stage::Close12: return {{X,W,C},3,0,Reuse::WX};
    case Stage::CloseCrossed: return {{X,X,X},2,-1,Reuse::None};
    }
    throw std::logic_error("Unknown periodic stage");
}

// A group owns a single intermediate through its last consumer. The
// order also defines the public GW attachment order and the slice index.
inline constexpr std::array<Stage,3> gw_left{Stage::LeftCG,Stage::Close22,Stage::Close21};
inline constexpr std::array<Stage,2> gw_right{Stage::RightCG,Stage::Close12};
inline constexpr std::array<Stage,2> gw_pair{Stage::Pair11,Stage::Close11};
inline constexpr std::array<Stage,7> gw_stages{
    gw_left[0],gw_left[1],gw_left[2],gw_right[0],gw_right[1],gw_pair[0],gw_pair[1]};

inline bool share_wc(Stage stage, bool paired, const std::set<Key>& direct, const Key& c) {
    return paired && operands(stage).reuse==Reuse::WC && !direct.count(c);
}
struct Term {
    Key out;
    std::array<Key,3> input;
};
template<class T>
void gemm(bool ta,bool tb,int m,int n,int k,const T* a,const T* b,T* out,bool add=false) {
    RI::Blas_Interface::gemm(ta?'T':'N',tb?'T':'N',m,n,k,T(1),a,ta?m:k,
                             b,tb?k:n,add?T(1):T(0),out,n);
}

// The worker-local fallback retains the last packed W-X product.
template<class T> struct ProductScratch {
    std::vector<T> temporary,packed;
    std::optional<Key> last_w;
};

// Pack only coefficients actually read by this exchange. The source may
// include imported tiles and may change between calls with the same plan.
using RealCoefficients = std::map<Key,std::vector<double>>;
template<class Get>
RealCoefficients pack_real_coefficients(const std::vector<Term>& stream,
                                       std::size_t begin, std::size_t end, const Get& get,
                                       std::size_t words = (32u << 20) / sizeof(double)) {
    RealCoefficients packed;
    for (auto i=begin; i<end; ++i) {
        const auto& key=stream[i].input[0];
        auto [it,fresh]=packed.try_emplace(key);
        if (!fresh) continue;
        const auto& a=get(0,key);
        const auto size=a.shape[0]*a.shape[1]*a.shape[2];
        if (size>words) return {};
        words-=size;
        auto& values=it->second;
        values.reserve(size);
        for (std::size_t j=0; j<size; ++j) {
            const auto z=a.ptr()[j];
            if (std::imag(z)!=0 || !std::isfinite(std::real(z))) return {};
            values.push_back(std::real(z));
        }
    }
    return packed;
}

// A real left factor acts independently on the real and imaginary lanes
// of every column. std::complex<double> arrays store these lanes in order.
// For RightCG transpose G without conjugation before doubling the width.
template<class T>
void coefficient_product(ProductScratch<T>& scratch, const double* real,
                         bool ta,bool tb,int m,int n,int k,
                         const T* a,const T* b,T* out,bool add) {
    if constexpr (std::is_same_v<T,std::complex<double>>) {
        if (real && n<=INT_MAX/2 && (!tb || std::size_t(k)*n<=(4u<<20)/sizeof(T))) {
            if (tb) {
                scratch.packed.resize(std::size_t(k)*n);
                for (int i=0;i<k;++i)
                    for (int j=0;j<n;++j)
                        scratch.packed[std::size_t(i)*n+j]=b[std::size_t(j)*k+i];
                b=scratch.packed.data();
            }
            gemm(ta,false,m,2*n,k,real,reinterpret_cast<const double*>(b),
                 reinterpret_cast<double*>(out),add);
            return;
        }
    }
    gemm(ta,tb,m,n,k,a,b,out,add);
}

// Near cancellation between Close22 and Close21 amplifies changes to
// the large terms. Keep XW for C images with unusually large entries
// relative to their central atom. All images still contribute in FP64.
template<class T>
void classify_gw_coeff(std::set<Key>& direct, const Store<T>& store, int rank,
                       MPI_Comm comm, Verdict& verdict) {
    std::vector<double> magnitudes;
    verdict.run([&] {
        magnitudes.reserve(store.owner.size());
        for (const auto& [k,r]:store.owner) {
            double peak=0.;
            if (r==rank) {
                const auto& t=store.local.at(k);
                for (int i=0,n=count(t.shape);i<n;++i)
                    peak=std::max(peak,std::abs(t.ptr()[i]));
            }
            magnitudes.push_back(peak);
        }
    });
    verdict.agree();
    for (std::size_t i=0;i<magnitudes.size();) {
        const int n=int(std::min<std::size_t>(INT_MAX,magnitudes.size()-i));
        MPI_Allreduce(MPI_IN_PLACE,magnitudes.data()+i,n,MPI_DOUBLE,MPI_MAX,comm);
        i+=n;
    }
    verdict.run([&] {
        std::size_t i=0;
        std::vector<double> row;
        for (auto begin=store.owner.begin();begin!=store.owner.end();) {
            auto end=begin;
            row.clear();
            for (;end!=store.owner.end() && end->first[0]==begin->first[0];++end)
                row.push_back(magnitudes[i+row.size()]);
            auto median=row.begin()+row.size()/2;
            std::nth_element(row.begin(),median,row.end());
            for (;begin!=end;++begin,++i)
                if (magnitudes[i]>16.*(*median)) direct.insert(begin->first);
        }
    });
    verdict.agree();
}

// X is [u,p,j], W is [u,v] and C is [v,s,j]. Pack WC once for both
// signs. Reuse the same worker scratch for each X transpose in turn.
template<class T>
bool paired_close22(ProductScratch<T>& scratch, const RI::Tensor<T>& plus,
                    const RI::Tensor<T>& minus, const RI::Tensor<T>& w,
                    const RI::Tensor<T>& c, RI::Tensor<T>& first, RI::Tensor<T>& second) {
    const auto u=w.shape[0],v=w.shape[1],p=plus.shape[1],j=c.shape[2],s=c.shape[1];
    // Fall back for skewed shapes that increase either GEMM work or the
    // temporary beyond the space for the two original signed products.
    if (s*j>std::size_t(INT_MAX)/u || u*s>2*std::max(p*v,s*v) ||
        double(s)*u*(v+2*p)>2.*p*v*(u+s)) return false;
    auto& tmp=scratch.temporary;
    auto& wc=scratch.packed;
    tmp.resize(u*s*j);
    wc.resize(u*s*j);
    gemm(false,false,u,s*j,v,w.ptr(),c.ptr(),tmp.data());
    auto pack=[&](const T* src,T* dst,std::size_t rows) {
        for (std::size_t h=0;h<u;++h) for (std::size_t l=0;l<rows;++l)
            std::copy_n(src+(h*rows+l)*j,j,dst+(l*u+h)*j);
    };
    pack(tmp.data(),wc.data(),s);
    tmp.resize(u*p*j);
    auto close=[&](const auto& x,auto& out) {
        pack(x.ptr(),tmp.data(),p);
        gemm(false,true,p,s,u*j,tmp.data(),wc.data(),out.ptr(),true);
    };
    close(plus,first);
    close(minus,second);
    return true;
}

template<class T>
void pack_wx(bool reverse, const RI::Tensor<T>& x, const RI::Tensor<T>& w,
             std::vector<T>& temporary, std::vector<T>& packed) {
    const std::size_t u=x.shape[0], p=x.shape[1], j=x.shape[2], v=w.shape[reverse ? 0 : 1];
    temporary.resize(v*p*j);
    packed.resize(p*v*j);
    gemm(!reverse,false,v,p*j,u,w.ptr(),x.ptr(),temporary.data());
    for (std::size_t f=0;f<p;++f) for (std::size_t h=0;h<v;++h)
        std::copy_n(temporary.data()+(h*p+f)*j,j,packed.data()+(f*v+h)*j);
}

template<class T>
void close_wx(bool reverse, const std::vector<T>& packed, const RI::Tensor<T>& c, RI::Tensor<T>& out) {
    const auto inner=c.shape[0]*c.shape[1];
    if (reverse) {
        // Directly accumulate the transpose of packed * C into physical (I,B).
        gemm(true,true,out.shape[0],out.shape[1],inner,c.ptr(),packed.data(),out.ptr(),true);
    } else {
        gemm(false,false,out.shape[0],out.shape[1],inner,packed.data(),c.ptr(),out.ptr(),true);
    }
}

template<class T>
void product(ProductScratch<T>& scratch,Stage stage,const Key& w_key,const RI::Tensor<T>& a,const RI::Tensor<T>& b,
             const RI::Tensor<T>* third,RI::Tensor<T>& out,
             const RI::Tensor<T>* other_g=nullptr,RI::Tensor<T>* other_h=nullptr,
             const double* real_c=nullptr) {
    if (stage==Stage::LeftCG || stage==Stage::RightCG) {
        coefficient_product(scratch,real_c,false,stage==Stage::RightCG,
                            a.shape[0]*a.shape[1],out.shape[2],a.shape[2],
                            a.ptr(),b.ptr(),out.ptr(),true);
        if (other_g)
            coefficient_product(scratch,real_c,false,stage==Stage::RightCG,
                                a.shape[0]*a.shape[1],out.shape[2],a.shape[2],
                                a.ptr(),other_g->ptr(),other_h->ptr(),true);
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
        coefficient_product(scratch,real_c,true,false,p*i,v,u,
                            a.ptr(),b.ptr(),scratch.temporary.data(),false);
        // C^T W is sign independent. Consume it for both G fields before
        // this worker reuses scratch. Both transposes are ordinary for complex T.
        gemm(true,false,i*v,s,p,scratch.temporary.data(),c.ptr(),out.ptr(),true);
        if (other_g)
            gemm(true,false,i*v,s,p,scratch.temporary.data(),other_g->ptr(),other_h->ptr(),true);
        return;
    }
    const bool reverse=stage==Stage::Close12;
    if (stage==Stage::Close22 || scratch.last_w!=w_key) {
        pack_wx(reverse,a,b,scratch.temporary,scratch.packed);
        scratch.last_w=w_key;
    }
    if (stage==Stage::Close22) {
        const size_t p=a.shape[1], j=a.shape[2], v=c.shape[0], s=c.shape[1];
        scratch.temporary.resize(s*v*j);
        for (size_t f=0;f<s;++f) for (size_t h=0;h<v;++h)
            std::copy_n(c.ptr()+(h*s+f)*j,j,scratch.temporary.data()+(f*v+h)*j);
        gemm(false,true,p,s,v*j,scratch.packed.data(),scratch.temporary.data(),out.ptr(),true);
    } else {
        close_wx(reverse,scratch.packed,c,out);
    }
}
} // namespace gdla::contractions::periodic_detail

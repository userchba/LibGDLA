// Batched, image-resolved GW products on a DDLA GPU queue.
#pragma once
#include "periodic_products.hpp"
#include "periodic_gpu_context.hpp"
#include <ddla/ddla_vector.h>

namespace gdla::contractions::periodic_detail {
namespace gpu = detail::GPU_Backend;

// Row-major matrices are handed to column-major BLAS in reverse order.
// Each entry has independent output storage, even when terms share a physical key.
template<class T>
class BatchGemm {
    gpu::Queue queue_;
    std::vector<T*> pointers_;
    std::vector<int> sizes_;
    ddla::vector<T*> device_ptrs_;
    ddla::vector<int> device_sizes_;
    std::size_t entries_=0, used_=0;
    bool transpose_a_=false,transpose_b_=false, uniform_=true;
public:
    explicit BatchGemm(gpu::Queue q) : queue_(q),device_ptrs_(q),device_sizes_(q) {}
    void prepare(std::size_t n,bool ta=false,bool tb=false) {
        entries_=n; used_=0; transpose_a_=ta; transpose_b_=tb; uniform_=true;
        pointers_.resize(3*n);
        // MAGMA's batched dimension arrays have a spare sentinel slot.
        sizes_.assign(6*(n+1),0);
    }
    void add(int m,int n,int k,T* a,T* b,T* c,int stride_b=0) {
        auto i=used_++;
        const std::array<int,6> sizes{n,m,k,stride_b ? stride_b : (transpose_b_?k:n),transpose_a_?m:k,n};
        for (std::size_t s=0;s<sizes.size();++s) {
            auto offset=s*(entries_+1);
            sizes_[offset+i]=sizes[s];
            uniform_=uniform_ && sizes_[offset]==sizes[s];
        }
        pointers_[i]=b; pointers_[entries_+i]=a; pointers_[2*entries_+i]=c;
    }
    void launch(T beta=T(0)) {
        if (!entries_) return;
        if (used_!=entries_) throw std::logic_error("Incomplete periodic GEMM batch");
        device_ptrs_.resize(pointers_.size());
        gpu::upload(pointers_.size(),pointers_.data(),device_ptrs_.data(),queue_);
        auto a=device_ptrs_.data(),b=a+entries_,c=b+entries_;
        char ta=transpose_b_?'T':'N',tb=transpose_a_?'T':'N';
        auto stride=entries_+1;
        if (uniform_) {
            ddla::gemmBatched(queue_,ta,tb,sizes_[0],sizes_[stride],sizes_[2*stride],
                              T(1),a,sizes_[3*stride],b,sizes_[4*stride],beta,c,sizes_[5*stride],int(entries_));
        } else {
            device_sizes_.resize(sizes_.size());
            gpu::upload(sizes_.size(),sizes_.data(),device_sizes_.data(),queue_);
            auto d=device_sizes_.data();
            ddla::gemmVbatched(queue_,ta,tb,d,d+stride,d+2*stride,T(1),a,d+3*stride,
                               b,d+4*stride,beta,c,d+5*stride,int(entries_));
        }
    }
};

template<class T>
class PeriodicDevice {
    using Tile=RI::Tensor<T>;
    using Ref=std::pair<Field,Key>;
    using Stores=std::array<const Store<T>*,5>;
    std::shared_ptr<gpu::Context> context_;
    gpu::Queue queue_;
    ddla::vector<T> local_,remote_,target_,tmp_,partials_,ones_;
    BatchGemm<T> first_,second_,reduce_;
    std::map<Ref,std::size_t> local_offsets_;
    std::map<Key,std::size_t> output_offsets_;
    std::vector<T> host_;
public:
    gpu::Queue queue() const { return queue_; }
    struct View { T* ptr; const RI::Shape_Vector& shape; };
    static std::size_t append(std::vector<T>& host,const Tile& t,Stage stage,Field f) {
        auto offset=host.size();
        host.resize(offset+count(t.shape));
        pack(host.data()+offset,t.ptr(),t.shape,stage,f);
        return offset;
    }
    static void pack(T* dst,const T* src,const RI::Shape_Vector& dims,Stage stage,Field f) {
        bool close22=stage==Stage::Close22;
        if (f!=C || !(close22 || stage==Stage::Close21 || stage==Stage::Close12)) {
            std::copy_n(src,count(dims),dst);
        } else {
            // Both closure layouts use (j,v,s). Other stages consume the raw C.
            const auto v=dims[0], j=dims[close22?2:1], s=dims[close22?1:2];
            for (std::size_t l=0;l<j;++l) for (std::size_t h=0;h<v;++h) {
                if (close22) {
                    for (std::size_t x=0;x<s;++x) *dst++=src[(h*s+x)*j+l];
                } else {
                    std::copy_n(src+(h*j+l)*s,s,dst);
                    dst+=s;
                }
            }
        }
    }
    void upload(const std::vector<T>& host,ddla::vector<T>& device) {
        device.resize(host.size());
        gpu::upload(host.size(),host.data(),device.data(),queue_);
    }
public:
    explicit PeriodicDevice(std::shared_ptr<gpu::Context> context)
        : context_(std::move(context)),queue_(context_->queue()),local_(queue_),remote_(queue_),
          target_(queue_),tmp_(queue_),partials_(queue_),ones_(queue_),
          first_(queue_),second_(queue_),reduce_(queue_) {}

    void begin(Stage stage,const Stores& fields,Store<T>& result,Field kind,
               const Basis& ao,const Basis& aux,int rank) {
        local_offsets_.clear(); output_offsets_.clear(); host_.clear();
        auto ops=operands(stage);
        for (int i=0;i<ops.count;++i) {
            Field f=ops.field[i];
            for (const auto& [k,t]:fields[f]->local)
                local_offsets_.emplace(Ref{f,k},append(host_,t,stage,f));
        }
        upload(host_,local_); gpu::sync(queue_);
        host_.clear();
        for (const auto& [k,r]:result.owner) if (r==rank) {
            auto& t=result.local.try_emplace(k,shape(kind,k,ao,aux)).first->second;
            output_offsets_.emplace(k,host_.size());
            host_.insert(host_.end(),t.ptr(),t.ptr()+count(t.shape));
        }
        upload(host_,target_); gpu::sync(queue_);
    }

    void finish(Store<T>& result) {
        host_.resize(target_.size());
        gpu::download(host_.size(),target_.data(),host_.data(),queue_); gpu::sync(queue_);
        for (const auto& [k,offset]:output_offsets_) {
            auto& t=result.local.at(k);
            std::copy_n(host_.data()+offset,count(t.shape),t.ptr());
        }
    }

    void calculate(Stage stage,const std::vector<Term>& batch,const Stores& fields,
                   const std::map<Ref,Tile>& received,const Store<T>& result,int rank) {
        std::map<Key,std::vector<const Term*>> groups;
        std::size_t jobs=0;
        for (const auto& t:batch) if (result.owner.at(t.out)==rank) {
            groups[t.out].push_back(&t); ++jobs;
        }
        if (!jobs) return;
        host_.clear();
        std::map<Ref,std::size_t> remote_offsets;
        for (const auto& [ref,t]:received)
            remote_offsets.emplace(ref,append(host_,t,stage,ref.first));
        upload(host_,remote_);
        auto view=[&](Field f,const Key& k)->View {
            Ref ref{f,k};
            if (fields[f]->owner.at(k)==rank)
                return {local_.data()+local_offsets_.at(ref),fields[f]->local.at(k).shape};
            return {remote_.data()+remote_offsets.at(ref),received.at(ref).shape};
        };

        auto output=[&](const Key& k)->View {
            return {target_.data()+output_offsets_.at(k),result.local.at(k).shape};
        };
        products(stage,groups,jobs,view,output);
    }

    template<class Input,class Output>
    void products(Stage stage,const std::map<Key,std::vector<const Term*>>& groups,
                  std::size_t jobs,Input view,Output output,bool resident=false) {
        if (!jobs) return;
        auto ops=operands(stage);
        const bool pair=stage==Stage::Pair11,reverse=stage==Stage::Close12;
        // For these two closures the W key also fixes X. Neighboring C images
        // read the same temporary in the second GEMM of a resident panel.
        const bool share_wx=resident && (stage==Stage::Close21 || reverse);
        std::map<Key,std::size_t> wx_offsets;
        std::size_t ntemp=0,npartial=0,longest=0;
        for (const auto& [k,terms]:groups) {
            longest=std::max(longest,terms.size());
            npartial+=terms.size()*count(output(k).shape);
            if (ops.count==3) for (auto t:terms) {
                if (share_wx && !wx_offsets.try_emplace(t->input[1],ntemp).second) continue;
                const auto& a=view(ops.field[0],t->input[0]).shape;
                const auto& b=view(W,t->input[1]).shape;
                ntemp+=a[1]*a[2]*b[reverse?0:1];
            }
        }
        tmp_.resize(ntemp); partials_.resize(npartial);
        // Keep this host array alive through the queue synchronization below.
        std::vector<T> units;
        if (ones_.size()<longest) { units.assign(longest,T(1)); upload(units,ones_); }
        first_.prepare(share_wx?wx_offsets.size():jobs,ops.count==3,reverse || stage==Stage::RightCG);
        if (ops.count==3) second_.prepare(jobs,pair||reverse,reverse);
        reduce_.prepare(groups.size());
        std::size_t ti=0,pi=0;
        for (const auto& [k,terms]:groups) {
            const auto target=output(k);
            const auto& out=target.shape;
            auto elements=count(out);
            reduce_.add(1,elements,int(terms.size()),ones_.data(),partials_.data()+pi,
                        target.ptr);
            for (auto t:terms) {
                auto a=view(ops.field[0],t->input[0]), b=view(ops.field[1],t->input[1]);
                T* partial=partials_.data()+pi;
                if (stage==Stage::Close11) {
                    first_.add(out[0],out[1],a.shape[1]*a.shape[2],a.ptr,b.ptr,partial);
                } else if (ops.count==2) {
                    first_.add(a.shape[0]*a.shape[1],out[2],a.shape[2],a.ptr,b.ptr,partial);
                } else {
                    auto c=view(ops.field[2],t->input[2]);
                    auto p=a.shape[1],j=a.shape[2],v=b.shape[reverse?0:1];
                    const auto offset=share_wx ? wx_offsets.at(t->input[1]) : ti;
                    T* tmp=tmp_.data()+offset;
                    if (offset==ti) { // First use in the same traversal order as allocation above.
                        first_.add(p*j,v,a.shape[0],a.ptr,b.ptr,tmp);
                        ti+=p*j*v;
                    }
                    if (pair) second_.add(j*v,c.shape[1],p,tmp,c.ptr,partial);
                    else if (reverse) second_.add(out[0],p,j*v,c.ptr,tmp,partial);
                    else second_.add(p,out[1],j*v,tmp,c.ptr,partial);
                }
                pi+=elements;
            }
        }
        first_.launch();
        if (ops.count==3) second_.launch();
        reduce_.launch(T(1)); gpu::sync(queue_);
    }
};
} // namespace gdla::contractions::periodic_detail

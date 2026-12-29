// Persistent numerical inputs and owner-local outputs for periodic GPU CWCG.
#pragma once
#include <cstdlib>
#include <string_view>
#include "periodic_loop3_gpu.hpp"
#include "periodic_ccl.hpp"
#include "gw_placement.hpp"
#include <memory>
#include <gdla/gdla_config.h>
#if GDLA_HAS_CHI0_KERNELS
#include "periodic_cg.hpp"
#endif

namespace gdla::contractions::periodic_detail {

#if GDLA_HAS_CHI0_KERNELS
void permute_gw_coeff(void* stream,void* scratch,void* block,int bytes,
                      int v,int s,int j,int before,int after);
#endif

// Wall times on this rank. Product time includes batched argument uploads
// and the existing queue fences. No extra barriers or device events.
// The arrays below split those totals without adding timers of their own
// kind. Stage arrays are indexed by Stage. stage_products and stage_flops
// cover the batched GEMM engine, not the packed CG kernels, and count
// FLOPs as issued (8 per complex, 2 per real multiply-add). stage_agreement
// is the wait at the agreements after a stage, i.e. the skew it leaves
// behind; setup_agreement holds those before the first stage. Site arrays
// are indexed by exchanged field (C, W, G, X, Y, H, returned Sigma, partner
// G) and count only the CCL route: site_wait is the time in the exchange's
// own agreements, site_bytes and site_offnode the bytes this rank sends in
// total and to ranks on other nodes.
struct ResidentGWProfile {
    double plan=0,exchange=0,agreement=0,products=0,packed_cg=0,local_work=0;
    std::array<double,7> stages{};
    std::array<double,7> stage_products{},stage_flops{},stage_agreement{};
    std::array<double,8> site_exchange{},site_wait{},site_bytes{},site_offnode{};
    double setup_agreement=0;
    std::size_t cached=0,streamed=0,slices=0,green=0;
    bool reused=false,padded=false,row_policy=false;
    bool reused_w=false,reused_x=false,reversed_close12=false;
    std::size_t mirrored=0,folded_w=0;
    std::size_t resident_real_words=0;
    std::size_t real_pair_terms=0,real_close_terms=0;
    bool real_cw=false;  // Every product of the last call was a real GEMM.
};

// Keep at most one extra receive slice, with space for later intermediates.
inline bool gw_halo_fits(std::size_t words,std::size_t capacity,
                         std::size_t available,std::size_t total) {
    return words<=capacity && available>=4*gw_slice_bytes && available>=total/4;
}

// Preserve the existing one-hit policy for folded and complete rows.
inline bool gw_release_w(bool keep,bool hit,bool spins,bool legacy,bool folded) {
    return !keep || (hit && (!spins || legacy || folded));
}

struct GWInterval {
    double& seconds;
    double start=MPI_Wtime();
    ~GWInterval() { seconds+=MPI_Wtime()-start; }
};

// Product time, also booked to the active stage when there is one.
struct GWProductInterval {
    ResidentGWProfile& profile;
    int stage;
    double start=MPI_Wtime();
    ~GWProductInterval() {
        const double d=MPI_Wtime()-start;
        profile.products+=d;
        if (stage>=0) profile.stage_products[stage]+=d;
    }
};

inline bool gw_finish_slices(bool waves,bool local,std::size_t slices) {
    return waves || (local && slices>1);
}

template<class T>
class PeriodicDevice {
    gpu::Queue queue_;
    ddla::vector<T> pair_tmp_,pair_partials_,ones_;
    PinnedHostBuffer<T> units_;

    // With strictly real C, C^T W can use one real GEMM on the
    // interleaved columns [Re W, Im W]. Neither component is dropped.
    // Reuse verified resident FP64 blocks directly. For complex storage,
    // pack only the current C panel and cap the scratch size.
    bool real_c_=false,resident_real_=false;
    ddla::vector<double> real_panel_{queue_};
    static constexpr std::size_t real_limit=(128u<<20)/sizeof(double);

    struct RealBatch {
        BatchGemm<double> product;
        PinnedHostBuffer<ChiCopy> host;
        ddla::vector<ChiCopy> device;
        std::size_t used=0,offset=0,largest=0;
        explicit RealBatch(gpu::Queue q):product(q),host(q),device(q) {}
        void prepare(std::size_t n) {
            used=offset=largest=0;
            host.resize(n);
            device.resize(n);
            product.prepare(n,true);
        }
        void add(int m,int n,int k,T* c,T* w,T* out,double* storage,double* direct) {
            if (direct) {
                product.add(m,2*n,k,direct,reinterpret_cast<double*>(w),reinterpret_cast<double*>(out));
                return;
            }
            const int words=m*k;  // Checked C tile size.
            auto* packed=storage+offset;
            host[used++]={c,packed,{0,0,2},{0,0,1},{1,1,words}};
            offset+=words;
            largest=std::max(largest,std::size_t(words));
            product.add(m,2*n,k,packed,reinterpret_cast<double*>(w),reinterpret_cast<double*>(out));
        }
        void launch(gpu::Queue q) {
#if GDLA_HAS_CHI0_KERNELS
            if (used) {
                gpu::upload(used,host.data(),device.data(),q);
                copy_chi_tiles(ddla::ddlaGetStream(q),device.data(),used,largest,sizeof(double));
            }
            product.launch();
#else
            throw std::logic_error("Packing real coefficients requires the tile copy kernel");
#endif
        }
    };
    // 2-slot async double-buffered execution for products() / real_products().
    struct ProductSlot {
        gpu::Queue queue;
        ddla::vector<T> tmp,partials,w_expanded;
        BatchGemm<T> first,second,reduce;
        BatchGemm<double> real_first,real_second;
        PinnedHostBuffer<GwReduceGroup> reduce_host;
        ddla::vector<GwReduceGroup> reduce_dev;
        ddla::ddlaEvent_t done=nullptr;
        bool in_flight=false;
        explicit ProductSlot(gpu::Queue q)
            :queue(q),tmp(q),partials(q),w_expanded(q),first(q),second(q),reduce(q),
             real_first(q),real_second(q),reduce_host(q),reduce_dev(q) {
            ddla::DDLA_CHECK(ddla::ddlaEventCreate(queue,&done));
        }
        ProductSlot(const ProductSlot&)=delete;
        ProductSlot& operator=(const ProductSlot&)=delete;
        ~ProductSlot() {
            if (done) {
                if (in_flight) ddla::ddlaEventSynchronize(queue,done);
                ddla::ddlaEventDestroy(queue,done);
            }
        }
        void wait() {
            if (in_flight) {
                ddla::DDLA_CHECK(ddla::ddlaEventSynchronize(queue,done));
                in_flight=false;
            }
        }
        void wait_nothrow() noexcept {
            if (in_flight) {
                ddla::ddlaEventSynchronize(queue,done);
                in_flight=false;
            }
        }
        void record() {
            ddla::DDLA_CHECK(ddla::ddlaEventRecord(queue,done));
            in_flight=true;
        }
        void release_work() {
            wait();
            tmp.reset();
            partials.reset();
            w_expanded.reset();
        }
    };
    // Matrix scratch uses one ordered stream. Keep argument lists and
    // copy descriptors separate until their asynchronous uploads finish.
    struct PairArgs {
        std::optional<RealBatch> real;
        void prepare_real(gpu::Queue q,std::size_t n) {
            if (!real) real.emplace(q);
            real->prepare(n);
        }
        BatchGemm<T> cw,apply,reduce;
        BatchGemm<double> real_cw,real_apply;
        ddla::vector<T> w_expanded;
        PinnedHostBuffer<ChiCopy> w_copy_host;
        ddla::vector<ChiCopy> w_copy_dev;
        PinnedHostBuffer<GwReduceGroup> reduce_host;
        ddla::vector<GwReduceGroup> reduce_dev;
        explicit PairArgs(gpu::Queue q)
            :cw(q),apply(q),reduce(q),real_cw(q),real_apply(q),
             w_expanded(q),w_copy_host(q),w_copy_dev(q),reduce_host(q),reduce_dev(q) {}
    };
    std::array<ProductSlot,2> product_slots_;
    std::size_t product_slot_idx_=0;
    // std::complex arrays store their real and imaginary lanes in turn.
    static double* lanes(T* p) { return reinterpret_cast<double*>(p); }
    std::array<std::optional<PairArgs>,8> pair_args_;
    std::size_t pending_pairs_=0;
    int stage_=-1;

    template<class... Batches>
    void count_flops(Batches&... b) {
        const double f=(b.take_flops()+...);
        if (stage_>=0) profile.stage_flops[stage_]+=f;
    }

    ProductSlot& acquire_product_slot() {
        auto& slot=product_slots_[product_slot_idx_];
        product_slot_idx_^=1;
        slot.wait();
        return slot;
    }

    void ensure_ones(std::size_t n) {
        if (ones_.size()>=n) return;
        finish_products();
        finish_pairs();
        units_.assign(n,T(1));
        ones_.resize(n);
        gpu::upload(n,units_.data(),ones_.data(),queue_);
    }
public:
    void use_real_coeff(bool enabled,bool resident) {
        resident_real_=resident;
        real_c_=enabled && GDLA_HAS_CHI0_KERNELS && std::is_same_v<T,std::complex<double>>;
    }
    ResidentGWProfile profile;
    gpu::Queue queue() const { return queue_; }
    // Book later product time and FLOPs to this stage (-1: none).
    void set_stage(int s) noexcept { stage_=s; }
    using View=typename Loop3Arena<T>::View;
    explicit PeriodicDevice(gpu::Queue q)
        :queue_(q),pair_tmp_(q),pair_partials_(q),ones_(q),units_(q),
         product_slots_{ProductSlot(q),ProductSlot(q)} {}

    ddla::vector<T>& wait_next_slot_w() {
        auto& slot=product_slots_[product_slot_idx_];
        slot.wait();
        return slot.w_expanded;
    }
    void finish_products() {
        bool any=false;
        for (auto& s:product_slots_) any=any || s.in_flight;
        if (!any) return;
        GWProductInterval timer{profile,stage_};
        for (auto& s:product_slots_) s.wait();
        product_slot_idx_=0;
    }
    // Flush only after all queued work finishes.
    void release_work() {
        finish_products();
        finish_pairs();
        real_panel_.reset();
        pair_tmp_.reset();
        pair_partials_.reset();
        for (auto& s:product_slots_) s.release_work();
        for (auto& slot:pair_args_) if (slot) slot->w_expanded.reset();
    }
    void finish_pairs(bool force=false) {
        if (!pending_pairs_ && !force) return;
        GWProductInterval timer{profile,stage_};
        gpu::sync(queue_);
        pending_pairs_=0;
        for (auto& s:product_slots_) s.in_flight=false;
        product_slot_idx_=0;
    }
    void drain_pairs() noexcept {
        for (auto& s:product_slots_) s.wait_nothrow();
        ddla::ddlaSynchronize(queue_);
        pending_pairs_=0;
        product_slot_idx_=0;
    }

    // Generalized Pair11 across W keys for both single-sign and paired runs:
    // every term reads its own W and G (and optional second-sign G).
    // The caller keeps the H outputs of one batch distinct, so the second
    // GEMM accumulates directly with beta=1. Batches are queued asynchronously
    // on the ordered stream; call finish_pairs after the last one.
    template<class Input,class Output,class OtherG,class OtherH,class ExpandW>
    void pair_batch(const std::vector<Term>& batch,Input view,Output output,
                    bool has_partner,OtherG other_g,OtherH other_h,ExpandW expand_w) {
        if (batch.empty()) return;
        std::size_t words=0,packed=0;
        std::size_t max_v=0;
        for (const auto& t:batch) {
            const auto& dims=view(C,t.input[0]).shape;
            const auto v=view(W,t.input[1]).shape[1];
            words+=dims[1]*dims[2]*v;
            max_v=std::max(max_v,v);
            if (has_partner && real_c_ && !resident_real_) packed+=dims[0]*dims[1]*dims[2];
        }
        const bool real_coeff=has_partner && (packed || resident_real_) &&
                              packed<=real_limit && max_v<=INT_MAX/2;
        const bool real_cw_path=!has_partner && view(W,batch.front().input[1]).real!=nullptr;
        if (real_cw_path) words=(words+1)/2;
        if (pending_pairs_==pair_args_.size() || words>pair_tmp_.capacity() ||
            (real_coeff && packed>real_panel_.capacity())) finish_pairs();
        if (words>pair_tmp_.capacity() && pair_tmp_.capacity()) pair_tmp_.reset();
        pair_tmp_.resize(words);
        auto& slot=pair_args_[pending_pairs_];
        if (!slot) slot.emplace(queue_);
        expand_w(slot->w_expanded);
        if (real_cw_path) {
            slot->real_cw.prepare(batch.size(),true);
            slot->real_apply.prepare(batch.size(),true);
            auto* tmp=lanes(pair_tmp_.data());
            for (const auto& t:batch) {
                const auto a=view(C,t.input[0]),b=view(W,t.input[1]),g=view(G,t.input[1]);
                const auto h=output(t.out);
                const auto p=a.shape[1],j=a.shape[2],v=b.shape[1];
                slot->real_cw.add(p*j,v,a.shape[0],a.real,b.real,tmp);
                slot->real_apply.add(j*v,2*g.shape[1],p,tmp,lanes(g.ptr),lanes(h.ptr));
                tmp+=p*j*v;
            }
            GWProductInterval timer{profile,stage_};
            ++pending_pairs_;
            slot->real_cw.launch();
            slot->real_apply.launch(1.);
            count_flops(slot->real_cw,slot->real_apply);
            return;
        }
        if (real_coeff) {
            if (packed>real_panel_.capacity()) real_panel_.reset();
            real_panel_.resize(packed);
            slot->prepare_real(queue_,batch.size());
            profile.real_pair_terms+=batch.size();
        } else slot->cw.prepare(batch.size(),true);
        slot->apply.prepare((has_partner ? 2 : 1)*batch.size(),true);
        auto* tmp=pair_tmp_.data();
        for (const auto& t:batch) {
            const auto a=view(C,t.input[0]),b=view(W,t.input[1]),g=view(G,t.input[1]);
            const auto p=a.shape[1],j=a.shape[2],v=b.shape[1];
            if (real_coeff) slot->real->add(p*j,v,a.shape[0],a.ptr,b.ptr,tmp,real_panel_.data(),a.real);
            else slot->cw.add(p*j,v,a.shape[0],a.ptr,b.ptr,tmp);
            slot->apply.add(j*v,g.shape[1],p,tmp,g.ptr,output(t.out).ptr);
            if (has_partner) slot->apply.add(j*v,g.shape[1],p,tmp,other_g(t.input[1]),other_h(t.out).ptr);
            tmp+=p*j*v;
        }
        GWProductInterval timer{profile,stage_};
        ++pending_pairs_;
        if (real_coeff) slot->real->launch(queue_);
        else slot->cw.launch();
        slot->apply.launch(T(1));
        if (real_coeff) count_flops(slot->real->product,slot->apply);
        else count_flops(slot->cw,slot->apply);
    }

    // Closures with real C and W. A complex tile enters a real GEMM as twice
    // the columns when its free AO index is stored last: X is [aux,partner,p]
    // and H is [aux,partner,i]. Every result has p or i last too. This is the
    // transpose of the output tile except for Close12.
    // wc_first forms the real W C before it meets X. This is cheaper than X W
    // and only applies to Close22, where no two terms share either product.
    template<class Input,class Output>
    void real_products(Stage stage,bool wc_first,const std::map<Key,std::vector<const Term*>>& groups,
                       std::size_t jobs,Input view,Output output) {
        if (!jobs) return;
        auto& slot=acquire_product_slot();
        const bool close11=stage==Stage::Close11,reverse=stage==Stage::Close12;
        const bool share_wx=stage==Stage::Close21 || reverse;
        auto coefficient=[&](const Term* t) {
            const auto c=view(C,t->input[close11 ? 1 : 2]);
            return stage==Stage::Close22 ? c.swapped : c.real;
        };
        std::map<Key,std::size_t> wx;
        std::vector<std::size_t> offsets;
        if (!close11) offsets.reserve(jobs);
        std::size_t ntemp=0,npartial=0,longest=0,nfirst=0,largest_elems=0;
        for (const auto& [k,terms]:groups) {
            longest=std::max(longest,terms.size());
            const auto elems=std::size_t(count(output(k).shape));
            largest_elems=std::max(largest_elems,elems);
            npartial+=terms.size()*elems;
            if (!close11) for (auto t:terms) {
                if (share_wx) {
                    const auto [it,fresh]=wx.try_emplace(t->input[1],ntemp);
                    offsets.push_back(it->second);
                    if (!fresh) continue;
                } else offsets.push_back(ntemp);
                const auto x=view(X,t->input[0]),w=view(W,t->input[1]),c=view(C,t->input[2]);
                ++nfirst;
                ntemp+=wc_first ? w.shape[0]*c.shape[1]*c.shape[2]
                                : 2*w.shape[reverse?0:1]*x.shape[1]*x.shape[2];
            }
        }
        const bool direct_accum=(longest==1);
        const auto words=(ntemp+1)/2;
        if (words>slot.tmp.capacity() && slot.tmp.capacity()) slot.tmp.reset();
        if (!direct_accum && npartial>slot.partials.capacity() && slot.partials.capacity()) slot.partials.reset();
        slot.tmp.resize(words);
        if (!direct_accum) slot.partials.resize(npartial);
        slot.real_first.prepare(nfirst,!wc_first && !reverse);
        slot.real_second.prepare(jobs,true);
        if (!direct_accum) {
#if GDLA_HAS_CHI0_KERNELS
            slot.reduce_host.resize(groups.size());
#else
            ensure_ones(longest);
            slot.reduce.prepare(groups.size());
#endif
        }
        auto* tmp=lanes(slot.tmp.data());
        std::size_t term=0,pi=0,next=0,gi=0;
        for (const auto& [k,terms]:groups) {
            const auto target=output(k);
            const auto elements=count(target.shape);
            if (!direct_accum) {
#if GDLA_HAS_CHI0_KERNELS
                slot.reduce_host[gi++]={slot.partials.data()+pi,target.ptr,int(terms.size()),int(elements)};
#else
                slot.reduce.add(1,elements,int(terms.size()),ones_.data(),slot.partials.data()+pi,target.ptr);
#endif
            }
            for (auto t:terms) {
                auto* partial=direct_accum ? lanes(target.ptr) : lanes(slot.partials.data()+pi);
                if (!direct_accum) pi+=elements;
                auto* c=coefficient(t);
                if (close11) {
                    const auto h=view(H,t->input[0]);
                    const auto i=h.shape[0];
                    slot.real_second.add(elements/i,2*i,h.shape[1]*h.shape[2],c,lanes(h.ptr),partial);
                    continue;
                }
                const auto offset=offsets[term++];
                const auto x=view(X,t->input[0]),w=view(W,t->input[1]);
                const auto u=x.shape[0],p=x.shape[1],j=x.shape[2],v=w.shape[reverse?0:1];
                const auto s=elements/p;
                // Shared X W products follow their first consumer.
                if (offset==next) {
                    if (wc_first) slot.real_first.add(u,j*s,v,w.real,c,tmp+offset);
                    else slot.real_first.add(v,2*j*p,u,w.real,lanes(x.ptr),tmp+offset);
                    next+=wc_first ? u*j*s : 2*v*j*p;
                }
                if (wc_first) slot.real_second.add(s,2*p,u*j,tmp+offset,lanes(x.ptr),partial);
                else slot.real_second.add(s,2*p,v*j,c,tmp+offset,partial);
            }
        }
        GWProductInterval timer{profile,stage_};
        slot.real_first.launch();
        slot.real_second.launch(direct_accum ? 1. : 0.);
        count_flops(slot.real_first,slot.real_second);
        if (!direct_accum) {
#if GDLA_HAS_CHI0_KERNELS
            slot.reduce_dev.resize(groups.size());
            gpu::upload(groups.size(),slot.reduce_host.data(),slot.reduce_dev.data(),queue_);
            reduce_gw_partials(ddla::ddlaGetStream(queue_),slot.reduce_dev.data(),
                               groups.size(),largest_elems,int(sizeof(T)));
#else
            slot.reduce.launch(T(1));
            count_flops(slot.reduce);
#endif
        }
        slot.record();
        profile.real_close_terms+=jobs;
    }

    // Cross-w Close22 batch: all outputs in groups share identical (u,v,p,s,j)
    // dimensions, while different outputs may have different term counts.
    // X is already in [p,j,u] layout. When !real, W[u,v] is read directly
    // untransposed via tb=true; when real, all unique W tiles of this batch
    // are batch-transposed once on GPU via copy_chi_tiles.
    template<class WView,class XView,class OutView>
    void close22_batch(const std::map<Key,std::vector<const Term*>>& groups,std::size_t jobs,
                       WView w_view,XView x_view,OutView out_view) {
        if (!jobs) return;
        const auto& first_w=groups.begin()->first;
        const auto wb=w_view(first_w);
        const auto u=wb.shape[0],v=wb.shape[1];
        const auto [first_plus,first_minus]=out_view(first_w);
        const auto p=first_plus.shape[0],s=first_plus.shape[1];
        const auto j=x_view(*groups.begin()->second.front())[0].shape[2];
        const auto width=count({s,j,u}),elements=count(first_plus.shape);
        std::size_t longest=0;
        for (const auto& [wk,terms]:groups) longest=std::max(longest,terms.size());
        const bool direct_accum=(longest==1);
        const std::size_t nt=jobs*std::size_t(width);
        const std::size_t np=direct_accum ? 0 : 2*jobs*std::size_t(elements);
        const std::size_t packed=resident_real_ ? 0 : jobs*std::size_t(s)*j*v;
        const bool real=real_c_ && packed<=real_limit && u<=INT_MAX/2;
        if (pending_pairs_==pair_args_.size() || nt>pair_tmp_.capacity() ||
            np>pair_partials_.capacity() || (!GDLA_HAS_CHI0_KERNELS && !direct_accum && longest>ones_.size()) ||
            (real && packed>real_panel_.capacity())) finish_pairs();
        auto& slot=pair_args_[pending_pairs_];
        if (!slot) slot.emplace(queue_);
        if (nt>pair_tmp_.capacity() && pair_tmp_.capacity()) pair_tmp_.reset();
        if (np>pair_partials_.capacity() && pair_partials_.capacity()) pair_partials_.reset();
        pair_tmp_.resize(nt);
        if (!direct_accum) pair_partials_.resize(np);
        const std::size_t w_tile_words=std::size_t(u)*v;
        if (real) {
            if (packed>real_panel_.capacity()) real_panel_.reset();
            real_panel_.resize(packed);
            const std::size_t w_words=groups.size()*w_tile_words;
            if (w_words>slot->w_expanded.capacity() && slot->w_expanded.capacity()) slot->w_expanded.reset();
            slot->w_expanded.resize(w_words);
            slot->w_copy_host.resize(groups.size());
            slot->prepare_real(queue_,jobs);
            profile.real_close_terms+=jobs;
        } else {
            slot->cw.prepare(jobs,true,true);
        }
        slot->apply.prepare(2*jobs,false,true);
        if (!direct_accum) {
#if GDLA_HAS_CHI0_KERNELS
            slot->reduce_host.resize(2*groups.size());
#else
            ensure_ones(longest);
            slot->reduce.prepare(2*groups.size());
#endif
        }
        std::size_t wi=0,ti=0,pi=0,gi=0;
        for (const auto& [wk,terms]:groups) {
            const auto b=w_view(wk);
            const auto [plus,minus]=out_view(wk);
            T* w_ptr=b.ptr;
            if (real) {
                w_ptr=slot->w_expanded.data()+wi*w_tile_words;
                slot->w_copy_host[wi]={b.ptr,w_ptr,{std::size_t(v),1,1},{1,std::size_t(u),1},{int(u),int(v),1}};
            }
            const std::size_t n_w=terms.size();
            T* p_plus=direct_accum ? plus.ptr : (pair_partials_.data()+pi);
            T* p_minus=direct_accum ? minus.ptr : (pair_partials_.data()+pi+n_w*std::size_t(elements));
            for (std::size_t idx=0;idx<n_w;++idx) {
                const auto [x,y,c]=x_view(*terms[idx]);
                T* wc=pair_tmp_.data()+ti*std::size_t(width);
                if (real) slot->real->add(s*j,u,v,c.ptr,w_ptr,wc,real_panel_.data(),c.real);
                else slot->cw.add(s*j,u,v,c.ptr,w_ptr,wc);
                slot->apply.add(p,s,j*u,x.ptr,wc,direct_accum ? plus.ptr : (p_plus+idx*std::size_t(elements)));
                slot->apply.add(p,s,j*u,y.ptr,wc,direct_accum ? minus.ptr : (p_minus+idx*std::size_t(elements)));
                ++ti;
            }
            if (!direct_accum) {
#if GDLA_HAS_CHI0_KERNELS
                slot->reduce_host[gi++]={p_plus,plus.ptr,int(n_w),int(elements)};
                slot->reduce_host[gi++]={p_minus,minus.ptr,int(n_w),int(elements)};
#else
                slot->reduce.add(1,elements,int(n_w),ones_.data(),p_plus,plus.ptr);
                slot->reduce.add(1,elements,int(n_w),ones_.data(),p_minus,minus.ptr);
#endif
                pi+=2*n_w*std::size_t(elements);
            }
            ++wi;
        }
        GWProductInterval timer{profile,stage_};
        ++pending_pairs_;
        if (real) {
#if GDLA_HAS_CHI0_KERNELS
            slot->w_copy_dev.resize(groups.size());
            gpu::upload(groups.size(),slot->w_copy_host.data(),slot->w_copy_dev.data(),queue_);
            copy_chi_tiles(ddla::ddlaGetStream(queue_),slot->w_copy_dev.data(),
                           groups.size(),w_tile_words,int(sizeof(T)));
#endif
            slot->real->launch(queue_);
        } else {
            slot->cw.launch();
        }
        slot->apply.launch(direct_accum ? T(1) : T(0));
        if (real) count_flops(slot->real->product,slot->apply);
        else count_flops(slot->cw,slot->apply);
        if (!direct_accum) {
#if GDLA_HAS_CHI0_KERNELS
            slot->reduce_dev.resize(2*groups.size());
            gpu::upload(2*groups.size(),slot->reduce_host.data(),slot->reduce_dev.data(),queue_);
            reduce_gw_partials(ddla::ddlaGetStream(queue_),slot->reduce_dev.data(),
                               2*groups.size(),std::size_t(elements),int(sizeof(T)));
#else
            slot->reduce.launch(T(1));
            count_flops(slot->reduce);
#endif
        }
    }

    template<class Input,class Output>
    void products(Stage stage,const std::map<Key,std::vector<const Term*>>& groups,
                  std::size_t jobs,Input view,Output output,bool x_pju=false) {
        if (!jobs) return;
        auto& slot=acquire_product_slot();
        auto ops=operands(stage);
        const bool pair=ops.reuse==Reuse::CW,reverse=stage==Stage::Close12;
        const bool ta_first=ops.count==3 && !(x_pju && (stage==Stage::Close21 || stage==Stage::Close22));
        // For these two closures the W key also fixes X. Neighboring C images
        // read the same temporary in the second GEMM of a resident panel.
        const bool share_wx=ops.reuse==Reuse::WX;
        struct Product { View a,b; std::size_t offset; };
        std::vector<Product> products;
        std::map<Key,std::size_t> wx_index;
        std::vector<std::size_t> indices;
        if (share_wx) indices.reserve(jobs);
        else if (ops.count==3) products.reserve(jobs);
        std::size_t ntemp=0,npartial=0,longest=0,largest_elems=0;
        for (const auto& [k,terms]:groups) {
            longest=std::max(longest,terms.size());
            const auto elems=std::size_t(count(output(k).shape));
            largest_elems=std::max(largest_elems,elems);
            npartial+=terms.size()*elems;
            if (ops.count==3) for (auto t:terms) {
                if (share_wx) {
                    const auto [it,fresh]=wx_index.try_emplace(t->input[1],products.size());
                    indices.push_back(it->second);
                    if (!fresh) continue;
                }
                const auto a=view(ops.field[0],t->input[0]),b=view(W,t->input[1]);
                products.push_back({a,b,ntemp});
                ntemp+=a.shape[1]*a.shape[2]*b.shape[reverse?0:1];
            }
        }
        const bool direct_accum=(longest==1);
        if (ntemp>slot.tmp.capacity() && slot.tmp.capacity()) slot.tmp.reset();
        if (!direct_accum && npartial>slot.partials.capacity() && slot.partials.capacity()) slot.partials.reset();
        slot.tmp.resize(ntemp);
        if (!direct_accum) slot.partials.resize(npartial);
        slot.first.prepare(share_wx?products.size():jobs,ta_first,reverse || stage==Stage::RightCG);
        if (ops.count==3) slot.second.prepare(jobs,pair||reverse,reverse);
        if (!direct_accum) {
#if GDLA_HAS_CHI0_KERNELS
            slot.reduce_host.resize(groups.size());
#else
            ensure_ones(longest);
            slot.reduce.prepare(groups.size());
#endif
        }
        for (const auto& product:products) {
            const auto& a=product.a;
            const auto& b=product.b;
            slot.first.add(a.shape[1]*a.shape[2],b.shape[reverse?0:1],a.shape[0],
                           a.ptr,b.ptr,slot.tmp.data()+product.offset);
        }
        std::size_t term=0,pi=0,gi=0;
        for (const auto& [k,terms]:groups) {
            const auto target=output(k);
            const auto& out=target.shape;
            auto elements=count(out);
            if (!direct_accum) {
#if GDLA_HAS_CHI0_KERNELS
                slot.reduce_host[gi++]={slot.partials.data()+pi,target.ptr,int(terms.size()),int(elements)};
#else
                slot.reduce.add(1,elements,int(terms.size()),ones_.data(),slot.partials.data()+pi,
                                target.ptr);
#endif
            }
            for (auto t:terms) {
                T* partial=direct_accum ? target.ptr : (slot.partials.data()+pi);
                if (ops.count==2) {
                    const auto a=view(ops.field[0],t->input[0]),b=view(ops.field[1],t->input[1]);
                    if (stage==Stage::Close11)
                        slot.first.add(out[0],out[1],a.shape[1]*a.shape[2],a.ptr,b.ptr,partial);
                    else
                        slot.first.add(a.shape[0]*a.shape[1],out[2],a.shape[2],a.ptr,b.ptr,partial);
                } else {
                    const auto& product=products[share_wx ? indices[term] : term];
                    ++term;
                    auto c=view(ops.field[2],t->input[2]);
                    auto p=product.a.shape[1],j=product.a.shape[2],v=product.b.shape[reverse?0:1];
                    T* tmp=slot.tmp.data()+product.offset;
                    if (pair) slot.second.add(j*v,c.shape[1],p,tmp,c.ptr,partial);
                    else if (reverse) slot.second.add(out[0],p,j*v,c.ptr,tmp,partial);
                    else slot.second.add(p,out[1],j*v,tmp,c.ptr,partial);
                }
                if (!direct_accum) pi+=elements;
            }
        }
        GWProductInterval timer{profile,stage_};
        if (ops.count==2) {
            slot.first.launch(direct_accum ? T(1) : T(0));
            count_flops(slot.first);
        } else {
            slot.first.launch();
            slot.second.launch(direct_accum ? T(1) : T(0));
            count_flops(slot.first,slot.second);
        }
        if (!direct_accum) {
#if GDLA_HAS_CHI0_KERNELS
            slot.reduce_dev.resize(groups.size());
            gpu::upload(groups.size(),slot.reduce_host.data(),slot.reduce_dev.data(),queue_);
            reduce_gw_partials(ddla::ddlaGetStream(queue_),slot.reduce_dev.data(),
                               groups.size(),largest_elems,int(sizeof(T)));
#else
            slot.reduce.launch(T(1));
            count_flops(slot.reduce);
#endif
        }
        slot.record();
    }
};

// For a complete atom-pair grid, keep each X row on its existing rank
// group. Split the (B,R) columns of that row by the two Close22 GEMMs.
// Return all moved contributions to the owner before Close21 updates the tile.
inline Directory close22_layout(const Directory& sigma,const Directory& cs,const Directory& ws,
                                const Directory& left,const Basis& ao,const Basis& aux,
                                const Cell& period,int ranks,bool paired) {
    if (ranks<2 || sigma.size()/ranks<16 || sigma.size()>ws.size()) return {};
    const bool reduced=sigma.size()<ws.size();
    if (reduced ? !paired : left.size()!=ws.size()) return {};
    auto images=ws.size();
    for (std::size_t d:{ao.size(),ao.size(),std::size_t(period[0]),
                        std::size_t(period[1]),std::size_t(period[2])}) {
        if (!d || images%d) return {};
        images/=d;
    }
    if (images!=1) return {};
    // A symmetry sector can omit entire X rows. Count C images as
    // Close22 tasks only if all neighbours of each retained row exist.
    if (reduced) {
        std::map<int,std::size_t> row_tiles;
        for (const auto& [k,r]:left) ++row_tiles[k[0]];
        for (const auto& [k,r]:sigma)
            if (row_tiles[k[0]]!=ws.size()/ao.size()) return {};
    }
    std::map<int,double> width,terms;
    std::set<std::pair<int,int>> partners;
    for (const auto& [k,r]:cs) {
        width[k[0]]+=double(ao.at(k[1]));
        if (reduced) ++terms[k[0]];
        partners.emplace(k[0],k[1]);
    }
    // Each full column already spans the X row. Avoid widening sparse halos.
    if (partners.size()/ao.size()!=ao.size()) return {};
    std::vector<double> before(ranks),after(ranks);
    auto flops=[&](int a,int b) {
        // Per C image, the paired order pays for WC once and X WC twice.
        return paired
            ? 2.*ao.at(b)*width.at(b)*aux.at(a)*(aux.at(b)+2.*ao.at(a))
            : 2.*ao.at(a)*width.at(b)*aux.at(b)*(aux.at(a)+ao.at(b));
    };
    // Short paired panels pay for dispatch and reduction even on small
    // atoms. Give each C image one unit, plus its share of the largest
    // average work per image. Full grids retain their GEMM-only model.
    double unit=0;
    if (reduced)
        for (const auto& [k,r]:sigma)
            unit=std::max(unit,flops(k[0],k[1])/terms.at(k[1]));
    auto cost=[&](int a,int b) {
        return flops(a,b)+(reduced ? unit*terms.at(b) : 0.);
    };
    // With irreducible outputs a rank can own unequal fractions of
    // several rows. Include later rows when selecting the lightest peer.
    if (reduced) {
        for (const auto& [k,r]:sigma) before[r]+=cost(k[0],k[1]);
        after=before;
    }
    Directory plan;
    for (auto begin=sigma.begin();begin!=sigma.end();) {
        const int a=begin->first[0];
        auto end=begin;
        std::map<int,double> work;
        std::set<int> peers;
        std::map<int,int> owner;
        for (;end!=sigma.end() && end->first[0]==a;++end) {
            const int b=end->first[1],r=end->second;
            // Keep the full-grid translation split unchanged. For an
            // irreducible row only use ranks already computing this row.
            if (!reduced && owner.emplace(b,r).first->second!=r) return {};
            work[b]=cost(a,b);
            if (!reduced) {
                before[r]+=work[b];
                after[r]+=work[b];
            }
            peers.insert(r);
        }
        // Keep a tile where it is unless moving it strictly reduces
        // the larger of the two loads. Transfer only the excess.
        std::set<std::pair<double,int>> loads;
        for (int r:peers) loads.emplace(after[r],r);
        for (auto it=begin;it!=end;++it) {
            const auto& [k,src]=*it;
            const int dst=loads.begin()->second;
            const double cost=work.at(k[1]);
            if (after[src]<=after[dst]+cost) {
                plan.emplace(k,src);
                continue;
            }
            loads.erase({after[src],src});
            loads.erase(loads.begin());
            after[src]-=cost;
            after[dst]+=cost;
            loads.emplace(after[src],src);
            loads.emplace(after[dst],dst);
            plan.emplace(k,dst);
        }
        begin=end;
    }
    if (*std::max_element(after.begin(),after.end())>=
        .95 * *std::max_element(before.begin(),before.end())) return {};
    return plan;
}

// Require full, identically placed rows. Reversing Close12 replaces
// every remote Right X import with a much smaller AO return to the owner.
// A sparse C directory or a sector can invalidate that dense estimate.
inline bool gw_reverse_rows(const Directory& sigma,const Directory& right,
                            const Directory& cs,const Directory& ws,
                            std::size_t atoms,Cell period,int ranks,bool split=false) {
    if (atoms<2 || sigma!=right ||
        sigma.size()!=ws.size() || sigma.size()/ranks<16) return false;
    auto n=sigma.size();
    for (auto dim:{atoms,atoms,std::size_t(period[0]),std::size_t(period[1]),std::size_t(period[2])}) {
        if (!dim || n%dim) return false;
        n/=dim;
    }
    if (n!=1) return false;
    std::set<int> c_atoms;
    for (const auto& [k,r]:cs) c_atoms.insert(k[0]);
    if (c_atoms.size()!=atoms) return false;
    std::map<int,std::set<int>> rows;
    bool remote=false;
    for (const auto& [k,r]:sigma) {
        auto& atoms_here=rows[r];
        atoms_here.insert(k[0]);
        if (atoms<=std::size_t(ranks) && !split && atoms_here.size()>1) return false;
        if (right.at(reversed_key(k,period))!=r) remote=true;
    }
    return remote;
}

// Called only for checked, complete GW rows with reversed Close12.
// Neighbour counts vary with B. Spread each (A,B) translation range
// across the ranks already holding X(A,*), without moving Sigma or X.
// Keep a continuous cursor so row totals still differ by at most one.
inline Directory interleave_close22(const Directory& sigma) {
    Directory plan;
    for (auto first=sigma.begin();first!=sigma.end();) {
        auto last=first;
        std::set<int> peers;
        for (;last!=sigma.end() && last->first[0]==first->first[0];++last)
            peers.insert(last->second);
        auto dst=peers.begin();
        for (;first!=last;++first) {
            plan.emplace_hint(plan.end(),first->first,*dst);
            if (++dst==peers.end()) dst=peers.begin();
        }
    }
    if (plan==sigma) return {};
    return plan;
}

// Each peak is the largest owner-plus-halo footprint on any rank.
// Summing the peaks is conservative even when different ranks attain them.
// Only merge keys before building the task indices and peer routes.
template<class Slice>
void merge_gw_slices(std::vector<Slice>& parts,std::size_t budget,const unsigned long long* peaks) {
    std::size_t used=0,held=0;
    for (std::size_t i=0;i<parts.size();++i) {
        if (!used || !fits_words(budget,held,peaks[i])) {
            if (used!=i) parts[used]=std::move(parts[i]);
            ++used;
            held=0;
        } else {
            parts[used-1].keys.merge(parts[i].keys);
        }
        held+=peaks[i];
    }
    parts.resize(used);
}

// Local output and its receive halo occupy disjoint storage. Count the
// unique receive keys in the same order as exchange(), even on idle ranks.
template<class Receives,class Words>
bool gw_field_fits(const Directory& owners,const Receives& recv,int rank,
                   std::size_t remaining,Words words) {
    auto take=[&](const Key& k) {
        const auto n=std::size_t(words(k));
        if (n>remaining) return false;
        remaining-=n;
        return true;
    };
    for (const auto& [k,r]:owners) if (r==rank && !take(k)) return false;
    for (const auto& [peer,keys]:recv)
        for (const auto& k:keys) if (!take(k)) return false;
    return true;
}

template<class T>
class ResidentGW {
    using Engine=PeriodicDevice<T>;
    using View=typename Engine::View;
    using Stores=std::array<const Store<T>*,5>;
    using PeerKeys=std::map<int,std::set<Key>>;
    enum Slot { Coeff, Screened, Green, Left, Right, Pair, Sigma };
    static constexpr auto stages=gw_stages;
    static Slot output_slot(Stage s) {
        if (s==Stage::LeftCG) return Left;
        if (s==Stage::RightCG) return Right;
        if (s==Stage::Pair11) return Pair;
        return Sigma;
    }
    static Slot input_slot(Field f,Stage s) {
        if (f==X) return s==Stage::Close12 ? Right : Left;
        if (f==H) return Pair;
        return static_cast<Slot>(f);
    }
    static Field field(Slot s) {
        if (s==Left || s==Right) return X;
        if (s==Pair) return H;
        if (s==Sigma) return G;
        return static_cast<Field>(s);
    }
    using Route=typename PeriodicLoop3Transport<T>::Route;
public:
    using Arena=Loop3Arena<T>;
    using Inputs=std::array<Arena*,3>;
private:
    Engine engine_;
    ChiXStars no_stars_;
    PeriodicLoop3Transport<T>& transport_;
    MPI_Comm comm_;
    int rank_,ranks_;
    std::vector<int> node_;  // lowest world rank on each rank's node, for byte counts
    Cell period_;
    Basis ao_,aux_;
    const std::size_t limit_;
    std::shared_ptr<const Directory> output_owners_;
    std::array<Directory,7> owners_;
    std::array<Route,7> routes_;
    Route right_return_;

    struct ReverseW {
        Key source;
        RI::Shape_Vector dims;
        std::size_t offset=0;
    };
    // A folded tile is a remote W not used by Close22. Its adjoint
    // is already needed on this rank or held by this rank locally.
    // Keep the full route as well. Replacing W can change the exact
    // adjoint relation without changing either the keys or the owners.
    Route folded_route_;
    bool foldable_=false;
    std::map<Key,ReverseW> reversed_w_;
    // Close22 has several consumers including the paired WC scratch.
    // Always keep its original W. Prefer to reconstruct Pair11, where
    // only one W per panel is needed, over either mixed closure.
    enum class WUse { Pair, Close12, Close21, Close22 };
    using WNeeds=std::map<int,std::map<Key,WUse>>;
    void route_w(const WNeeds& needs) {
        const auto& owners=owners_[Screened];
        for (const auto& [dst,keys]:needs) for (const auto& [k,priority]:keys) {
            const int src=owners.at(k);
            if (src==dst) continue;
            const auto rev=reversed_key(k,period_);
            const auto it=keys.find(rev);
            const bool prefer=owners.at(rev)==dst || (it!=keys.end() &&
                (it->second>priority || (it->second==priority && rev<k)));
            if (priority!=WUse::Close22 && prefer) {
                if (rank_==dst)
                    reversed_w_.emplace(k,ReverseW{rev,shape(W,k,ao_,aux_)});
            } else folded_route_.add(k,src,dst,rank_);
        }
    }
    Directory right_output_;
    Directory close22_;
    const Directory& destination(Stage s) const {
        if (s==Stage::Close12 && !right_output_.empty()) return right_output_;
        return s==Stage::Close22 && !close22_.empty() ? close22_ : owners_[output_slot(s)];
    }
    std::array<std::vector<Term>,7> work_;
    std::array<bool,7> streaming_{};
    std::array<bool,7> skip_work_{};
    std::array<const Arena*,3> sources_{};
    std::array<std::unique_ptr<Arena>,3> halos_;
    std::unique_ptr<Arena> sigma_;
    bool planned_=false,paired_plan_=false,row_policy_=false;
    bool cache_halo_=false,cached_folded_=false;
    bool reuse_spins_=false;
    // The two spin channels share all input routes and slices. Cache only
    // the choice of outputs and the corresponding closure work for the
    // reduced channel. A failed check selects the ordinary work list.
    std::set<Key> skipped_;
    std::array<std::vector<unsigned char>,7> omit_;
    bool reduce_outputs_=false;
    bool keep_real_=false;
    std::unique_ptr<Arena> arena() { return std::make_unique<Arena>(engine_.queue()); }

    template<class Emit> void walk(Stage s,Emit emit) const {
        if (output_slot(s)!=Sigma) {
            visit_intermediate(s,owners_[Coeff],owners_[s==Stage::Pair11 ? Screened : Green],
                               owners_[Green],period_,emit);
            return;
        }
        const auto src=input_slot(operands(s).field[0],s);
        visit_loop3(s, owners_[Coeff],owners_[Coeff],
                    owners_[Screened],owners_[Green],owners_[src],{},period_,emit);
    }

    // Rewrite every tile in place through one bounded panel. emit lists the
    // copies of a tile from its storage to its place in the panel. All memory
    // is allocated before the first tile changes, so a failed allocation
    // leaves the arena as it was.
    template<class Emit>
    static void rewrite_tiles(Arena& a,int bytes,bool clear,Emit emit) {
#if GDLA_HAS_CHI0_KERNELS
        if (!a.length) return;
        std::vector<const typename Arena::Block*> tiles;
        tiles.reserve(a.blocks.size());
        std::size_t largest=0;
        for (const auto& [k,b]:a.blocks) {
            tiles.push_back(&b);
            largest=std::max(largest,std::size_t(b.size));
        }
        std::sort(tiles.begin(),tiles.end(),[](auto* l,auto* r){return l->offset<r->offset;});
        const auto words=std::min(a.length,std::max<std::size_t>((64u<<20)/sizeof(T),largest));
        auto q=a.values.handle();
        ddla::vector<T> panel(q);
        panel.resize(words);
        struct Part { std::size_t start,used,first,last; };
        std::vector<Part> parts;
        std::vector<ChiCopy> copies;
        for (const auto* b:tiles) {
            if (parts.empty() || parts.back().used+b->size>words)
                parts.push_back({b->offset,0,copies.size(),copies.size()});
            auto& part=parts.back();
            emit(*b,a.values.data()+b->offset,panel.data()+part.used,copies);
            part.used+=b->size;
            part.last=copies.size();
        }
        ddla::vector<ChiCopy> args(q);
        args.resize(copies.size());
        gpu::upload(copies.size(),copies.data(),args.data(),q);
        for (const auto& part:parts) {
            if (clear) ddla::DDLA_CHECK(ddla::ddlaMemset(q,panel.data(),0,gpu::bytes<T>(part.used)));
            copy_chi_tiles(ddla::ddlaGetStream(q),args.data()+part.first,part.last-part.first,largest,bytes);
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(q,a.values.data()+part.start,panel.data(),gpu::bytes<T>(part.used)));
        }
        gpu::sync(q);
#else
        throw std::logic_error("Compact GW requires device kernels");
#endif
    }
    // Transpose the last two of [outer,rows,cols] in every tile.
    template<class Dims>
    static void swap_tiles(Arena& a,Dims dims) {
        rewrite_tiles(a,sizeof(T),false,[&](const auto& b,T* from,T* to,auto& copies) {
            const std::array<std::size_t,3> d=dims(b.dims);
            copies.push_back({from,to,{d[1]*d[2],d[2],1},{d[1]*d[2],1,d[1]},{int(d[0]),int(d[1]),int(d[2])}});
        });
    }
    // Replace the complex values of a real C or W by FP64 ones, or go back.
    static void split_real(Arena& a,bool pack) {
        if (a.split==pack) return;
        rewrite_tiles(a,sizeof(double),!pack,[&](const auto& b,T* from,T* to,auto& copies) {
            if (!pack) {
                copies.push_back({from,to,{0,0,1},{0,0,2},{1,1,b.size}});
                return;
            }
            auto* real=reinterpret_cast<double*>(to);
            copies.push_back({from,real,{0,0,2},{0,0,1},{1,1,b.size}});
            if (b.dims.size()!=3) return;
            const auto v=b.dims[0],s=b.dims[1],j=b.dims[2];
            copies.push_back({from,real+b.size,{2*s*j,2*j,2},{s*j,1,s},{int(v),int(s),int(j)}});
        });
        a.split=pack;
    }

    // Rebuild exchanges in the original scalar type. Convert the resident
    // copies only after exact, collective validation of the screened C.
    static void store_real(Arena& a,bool pack) {
#if GDLA_HAS_CHI0_KERNELS
        if (bool(a.real_values)==pack || !a.length) return;
        auto q=a.values.handle();
        auto real=pack ? std::make_unique<ddla::vector<double>>(q) : nullptr;
        if (pack) real->resize(a.length);
        else {
            a.values.resize(a.length);
            ddla::DDLA_CHECK(ddla::ddlaMemset(q,a.values.data(),0,gpu::bytes<T>(a.length)));
        }
        std::vector<ChiCopy> copies;
        copies.reserve(a.blocks.size());
        std::size_t largest=0;
        for (const auto& [k,b]:a.blocks) {
            largest=std::max(largest,std::size_t(b.size));
            auto* z=a.values.data()+b.offset;
            if (pack) copies.push_back({z,real->data()+b.offset,{0,0,2},{0,0,1},{1,1,b.size}});
            else copies.push_back({a.real_values->data()+b.offset,z,{0,0,1},{0,0,2},{1,1,b.size}});
        }
        ddla::vector<ChiCopy> args(q);
        args.resize(copies.size());
        gpu::upload(copies.size(),copies.data(),args.data(),q);
        copy_chi_tiles(ddla::ddlaGetStream(q),args.data(),copies.size(),largest,sizeof(double));
        gpu::sync(q);
        a.real_values=std::move(real);
        if (pack) a.values.reset();
#endif
    }
    // Each mixed closure visits contiguous runs of one C row. The
    // converted row lives only until that atom changes or the stage ends.
    template<class Input>
    void expand_row(int atom,Input input,ddla::vector<T>& row,
                    std::unordered_map<Key,std::size_t,KeyHash>& offsets) {
#if GDLA_HAS_CHI0_KERNELS
        std::size_t size=0,largest=0;
        offsets.clear();
        std::vector<ChiCopy> copies;
        for (auto it=owners_[Coeff].lower_bound({atom,INT_MIN,INT_MIN,INT_MIN,INT_MIN});
             it!=owners_[Coeff].end() && it->first[0]==atom;++it) {
            const auto& k=it->first;
            if (it->second!=rank_ && !halos_[Coeff]->index.count(k)) continue;
            const auto a=input(C,k);
            const int n=count(a.shape);
            offsets.emplace(k,size);
            if (std::size_t(n)>row.max_size()-size)
                throw std::length_error("GW coefficient row overflow");
            size+=n;
            largest=std::max(largest,std::size_t(n));
            copies.push_back({a.real,nullptr,{0,0,1},{0,0,2},{1,1,n}});
        }
        if (size>row.size()) {
            row.reset();
            row.resize(size);
            ddla::DDLA_CHECK(ddla::ddlaMemset(engine_.queue(),row.data(),0,gpu::bytes<T>(size)));
        }
        std::size_t off=0;
        for (auto& copy:copies) {
            copy.target=row.data()+off;
            off+=copy.extent[2];
        }
        auto q=engine_.queue();
        ddla::vector<ChiCopy> args(q);
        args.resize(copies.size());
        gpu::upload(copies.size(),copies.data(),args.data(),q);
        copy_chi_tiles(ddla::ddlaGetStream(q),args.data(),copies.size(),largest,sizeof(double));
        gpu::sync(q);
#endif
    }
    static void arrange(Arena& a,int next) {
#if GDLA_HAS_CHI0_KERNELS
        if (a.compact_layout==next) return;
        if (!a.length) { a.compact_layout=next; return; }
        auto strides_for=[](int layout,std::size_t v,std::size_t s,std::size_t j) -> std::array<std::size_t,3> {
            if (layout==1) return {s,1,v*s};
            if (layout==2) return {j,v*j,1};
            return {s*j,j,1};
        };
        const int before=a.compact_layout;
        auto q=a.values.handle();
        std::vector<const typename Arena::Block*> tiles;
        tiles.reserve(a.blocks.size());
        std::size_t largest=0;
        for (const auto& [k,b]:a.blocks) {
            tiles.push_back(&b);
            largest=std::max(largest,std::size_t(b.size));
        }
        std::sort(tiles.begin(),tiles.end(),[](auto* l,auto* r){return l->offset<r->offset;});
        const bool is_real=bool(a.real_values);
        const std::size_t scalar_bytes=is_real ? sizeof(double) : sizeof(T);
        const auto words=std::min(a.length,std::max<std::size_t>((64u<<20)/scalar_bytes,largest));
        auto run=[&](auto* base_ptr,auto& panel) {
            panel.resize(words);
            struct Part { std::size_t start,used,first,last; };
            std::vector<Part> parts;
            std::vector<ChiCopy> copies;
            copies.reserve(tiles.size());
            for (const auto* b:tiles) {
                if (parts.empty() || parts.back().used+b->size>words)
                    parts.push_back({b->offset,0,copies.size(),copies.size()});
                auto& part=parts.back();
                const std::size_t v=b->dims[0],s=b->dims[1],j=b->dims[2];
                const auto ss=strides_for(before,v,s,j);
                const auto ts=strides_for(next,v,s,j);
                copies.push_back({base_ptr+b->offset,panel.data()+part.used,
                                  {ss[0],ss[1],ss[2]},{ts[0],ts[1],ts[2]},
                                  {int(v),int(s),int(j)}});
                part.used+=b->size;
                part.last=copies.size();
            }
            ddla::vector<ChiCopy> args(q);
            args.resize(copies.size());
            gpu::upload(copies.size(),copies.data(),args.data(),q);
            for (const auto& part:parts) {
                copy_chi_tiles(ddla::ddlaGetStream(q),args.data()+part.first,
                               part.last-part.first,largest,int(scalar_bytes));
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(q,base_ptr+part.start,panel.data(),
                                                  part.used*scalar_bytes));
            }
            gpu::sync(q);
        };
        if (is_real) {
            ddla::vector<double> panel(q);
            run(a.real_values->data(),panel);
        } else {
            ddla::vector<T> panel(q);
            run(a.values.data(),panel);
        }
        a.compact_layout=next;
#else
        throw std::logic_error("Compact GW requires device kernels");
#endif
    }

    // Collective on comm_; computed on the first multi-rank CCL exchange.
    const std::vector<int>& nodes() {
        if (node_.empty()) node_ = shared_node_leaders(comm_, rank_, ranks_);
        return node_;
    }
    // site books the time and bytes; it defaults to the slot (see ResidentGWProfile).
    std::unique_ptr<Arena> exchange(Slot s,Arena& local,Verdict& verdict,const Route* subset=nullptr,int site=-1) {
        auto& prof=engine_.profile;
        const auto at=static_cast<std::size_t>(site<0 ? int(s) : site);
        GWInterval timer{prof.exchange};
        GWInterval site_timer{prof.site_exchange[at]};
        auto wait=[&] {
            GWInterval w{prof.site_wait[at]};
            verdict.agree();
        };
        const auto& route=subset ? *subset : routes_[s];
        auto* ccl=transport_.ccl();
        if (!ccl)
            return transport_.exchange(route,local,[&](const Key& k){return shape(field(s),k,ao_,aux_);},verdict);
        std::unique_ptr<Arena> halo;
        auto queue=engine_.queue();
        ddla::vector<T> outgoing(queue);
        std::vector<std::size_t> sizes;
        std::vector<T*> spans;
        std::vector<std::size_t> recv_offsets,recv_sizes;
        verdict.run([&] {
            halo=arena();
            if (ranks_==1) return;
            sizes.resize(ranks_);
            recv_sizes.resize(ranks_);
            recv_offsets.resize(ranks_);
            for (const auto& [peer,keys]:route.recv) {
                recv_offsets[peer]=halo->length;
                for (const auto& k:keys) halo->add(k,shape(field(s),k,ao_,aux_));
                recv_sizes[peer]=halo->length-recv_offsets[peer];
            }
            halo->values.resize(halo->length);
            for (const auto& [peer,keys]:route.send) {
                for (const auto& k:keys) {
                    const auto n=std::size_t(local.blocks.at(k).size);
                    if (n>outgoing.max_size()-sizes[peer]) throw std::length_error("Periodic GW send buffer too large");
                    sizes[peer]+=n;
                }
            }
            // Whole rows of X or H often already form a contiguous send
            // window. Keep the source live through the synchronized CCL
            // call and allocate packing space only for disjoint blocks.
            spans.resize(ranks_,nullptr);
            std::size_t packed=0;
            for (const auto& [peer,keys]:route.send) {
                if (!sizes[peer]) continue;
                const auto first=local.blocks.at(*keys.begin()).offset;
                auto next=first;
                for (const auto& k:keys) {
                    const auto& b=local.blocks.at(k);
                    if (b.offset!=next) break;
                    next+=b.size;
                }
                if (next-first==sizes[peer]) spans[peer]=local.values.data()+first;
                else packed=std::max(packed,std::size_t(sizes[peer]));
            }
            outgoing.resize(packed);
        });
        wait();
        if (ranks_==1) return halo;
        const auto& node=nodes();
        for (int r=0;r<ranks_;++r) {
            const double b=double(gpu::bytes<T>(sizes[r]));
            prof.site_bytes[at]+=b;
            if (node[r]!=node[rank_]) prof.site_offnode[at]+=b;
        }
        // With contiguous windows no pack buffer is needed. If every
        // sender qualifies, group all peer transfers in one CCL launch.
        int direct=outgoing.size()==0;
        {
            GWInterval w{prof.site_wait[at]};
            MPI_Allreduce(MPI_IN_PLACE,&direct,1,MPI_INT,MPI_MIN,comm_);
        }
        if (direct) {
            std::vector<PeriodicCCLTransfer> sends,recvs;
            verdict.run([&] {
                for (int r=0;r<ranks_;++r) {
                    if (sizes[r]) sends.push_back({r,spans[r],gpu::bytes<T>(sizes[r])});
                    if (recv_sizes[r]) recvs.push_back({r,halo->values.data()+recv_offsets[r],
                                                         gpu::bytes<T>(recv_sizes[r])});
                }
            });
            wait();
            verdict.run([&] {
                exchange_periodic_ccl(ccl,ddla::ddlaGetStream(queue),
                                      sends.data(),sends.size(),recvs.data(),recvs.size());
                gpu::sync(queue);
            });
            wait();
            return halo;
        }
        // Rotate over peers to bound the outgoing buffer by the largest peer.
        for (int step=1;step<ranks_;++step) {
            const int to=(rank_+step)%ranks_, from=(rank_+ranks_-step)%ranks_;
            verdict.run([&] {
                if (spans[to] || !sizes[to]) return;
                // Even a disjoint peer window can contain long runs of
                // adjacent images. Keep the receiver's key order and copy
                // each run once, without adding a second packing buffer.
                std::size_t off=0,start=0,length=0;
                auto flush=[&] {
                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue,outgoing.data()+off,
                        local.values.data()+start,gpu::bytes<T>(length)));
                    off+=length;
                    length=0;
                };
                for (const auto& k:route.send.at(to)) {
                    const auto& blk=local.blocks.at(k);
                    if (length && start+length!=blk.offset) flush();
                    if (!length) start=blk.offset;
                    length+=blk.size;
                }
                if (length) flush();
                if (off!=sizes[to]) throw std::logic_error("Inconsistent send window");
                gpu::sync(queue);
            });
            wait();
            verdict.run([&] {
                PeriodicCCLTransfer send{to,spans[to] ? spans[to] : outgoing.data(),gpu::bytes<T>(sizes[to])};
                PeriodicCCLTransfer recv{from,recv_sizes[from] ? halo->values.data()+recv_offsets[from] : nullptr,
                                         gpu::bytes<T>(recv_sizes[from])};
                exchange_periodic_ccl(ccl,ddla::ddlaGetStream(queue),
                                      &send,sizes[to]?1:0,&recv,recv_sizes[from]?1:0);
                gpu::sync(queue);
            });
            wait();
        }
        return halo;
    }

    void load_halo(Slot s,Arena& local,Verdict& verdict,const Route* subset=nullptr) {
        if (sources_[s]==&local) return;
        if (s==Coeff) {
            // A rank-local failure can leave different C layouts on different
            // peers. Normalize each sender before rebuilding its halo.
            verdict.run([&] {
                restore_complex(local);
                if (!local.compact_layout) return;
                arrange(local,0);
            });
            verdict.agree();
        } else if (s==Screened) {
            verdict.run([&] { split_real(local,false); });
            verdict.agree();
        }
        halos_[s]=exchange(s,local,verdict,subset);
        sources_[s]=&local;
    }
    std::unique_ptr<Arena> zero_output(Slot s,const Directory* subset=nullptr) {
        auto out=arena();
        for (const auto& [k,r]:subset ? *subset : owners_[s])
            if (r==rank_) out->add(k,shape(field(s),k,ao_,aux_));
        out->values.resize(out->length);
        if (out->length) ddla::DDLA_CHECK(ddla::ddlaMemset(engine_.queue(),out->values.data(),
                                                          0,gpu::bytes<T>(out->length)));
        return out;
    }
    struct Slice {
        Directory keys;
        Route route;
        std::array<std::vector<std::uint32_t>,7> tasks;
    };
    std::vector<Slice> left_,right_,pairs_,shared_;
    bool row_waves_=false;
    bool stream_both_=false;
    // The dense planner budgets both signs of one complete row per rank.
    // Each wave gives every rank at most one row, and every row is in one
    // wave (gw_row_waves), so the waves are disjoint in the first atom of
    // every left closure. With one extra row, each rank owns a private row
    // in the first wave and all ranks share the last row in the second.
    void split_rows(Slot slot,std::vector<Slice>& parts) const {
        const auto waves=gw_row_waves(owners_[Sigma]);
        int n=0;
        for (const auto& [atom,w]:waves) n=std::max(n,w+1);
        parts.assign(std::size_t(n),Slice{});
        for (const auto& [k,r]:owners_[slot]) {
            auto& keys=parts.at(std::size_t(waves.at(k[0]))).keys;
            keys.emplace_hint(keys.end(),k,r);
        }
    }
    // Index local work once, preserving the traversal (and FP64 reduction)
    // order within each slice. The key is always the intermediate tile.
    template<std::size_t N>
    void index_slices(Slot slot,std::vector<Slice>& parts,const std::array<Stage,N>& stages_in_slice) {
        if (parts.empty()) return;
        std::map<Key,Slice*> lookup;
        for (auto& part:parts) for (const auto& [k,r]:part.keys) lookup.emplace(k,&part);
        // Both endpoints use the same global intermediate key. Keep
        // each peer's ordering even when its slice spans disjoint rows.
        auto select=[&](const PeerKeys& peers,PeerKeys Route::* side) {
            for (const auto& [peer,keys]:peers) for (const auto& k:keys)
                (lookup.at(k)->route.*side)[peer].insert(k);
        };
        select(routes_[slot].send,&Route::send);
        select(routes_[slot].recv,&Route::recv);
        for (auto s:stages_in_slice) {
            auto idx=static_cast<std::size_t>(s);
            if (skip_work_[idx]) continue;
            const auto& terms=work_[idx];
            for (std::size_t i=0;i<terms.size();++i) {
                const auto& t=terms[i];
                auto* part=lookup.at(output_slot(s)==Sigma ? t.input[0] : t.out);
                part->tasks[idx].push_back(static_cast<std::uint32_t>(i));
            }
        }
    }
    // One tile lives either on its owner or in its receiver's halo. Bound
    // their combined size per sign using the globally ordered directory,
    // so every rank enters the same exchanges (including empty local slices).
    // Keep a single oversized tile indivisible.
    static constexpr std::size_t slice_words(bool two_signs) {
        return gw_slice_bytes/sizeof(T)/(two_signs ? 2 : 1);
    }
    bool fits_locally(Slot slot,bool two_signs) const {
        return gw_field_fits(owners_[slot],routes_[slot].recv,rank_,slice_words(two_signs),
            [&](const Key& k) { return count(shape(field(slot),k,ao_,aux_)); });
    }
    std::vector<Slice> split_large(Slot slot,bool two_signs) const {
        const auto words=slice_words(two_signs);
        const auto& keys=owners_[slot];
        auto size=[&](const Key& k) { return std::size_t(count(shape(field(slot),k,ao_,aux_))); };
        std::size_t held=0;
        bool split=false;
        for (const auto& [k,r]:keys) {
            const auto n=size(k);
            if (!fits_words(words,held,n)) { split=true; break; }
            held+=n;
        }
        if (!split || keys.size()<2) return {};
        std::vector<Key> order;
        order.reserve(keys.size());
        for (const auto& [k,r]:keys) order.push_back(k);
        // The 3D placement groups atom-pair rows on a few ranks. Cut
        // across translations first so those rows advance together at
        // each collective. Retain deterministic key order inside a slice.
        if (ranks_>1) std::sort(order.begin(),order.end(),[](const Key& a,const Key& b) {
            if (cell(a)!=cell(b)) return cell(a)<cell(b);
            return a<b;
        });
        std::vector<Slice> slices;
        held=0;
        for (const auto& k:order) {
            const auto n=size(k);
            if (slices.empty() || !fits_words(words,held,n)) {
                slices.emplace_back();
                held=0;
            }
            slices.back().keys.emplace(k,keys.at(k));
            held+=n;
        }
        return slices;
    }
    // The global cuts include tiles a rank neither owns nor receives.
    // Count only resident intermediates, once per key even with many consumers.
    void slice_sizes(Slot slot,const std::vector<Slice>& parts,
                     std::vector<unsigned long long>& sizes) const {
        const auto& recv=routes_[slot].recv;
        for (const auto& part:parts) {
            std::size_t words=0;
            for (const auto& [k,r]:part.keys) {
                if (r!=rank_) {
                    const auto peer=recv.find(r);
                    if (peer==recv.end() || !peer->second.count(k)) continue;
                }
                words+=count(shape(field(slot),k,ao_,aux_));
            }
            sizes.push_back(words);
        }
    }
    void split_left(std::vector<Slice>& slices) const {
        std::vector<std::array<std::size_t,2>> load(ranks_);
        for (const auto& [k,r]:owners_[Left]) {
            const auto i=load[r][0]<=load[r][1] ? 0 : 1;
            slices[i].keys.emplace(k,r);
            load[r][i]+=count(shape(X,k,ao_,aux_));
        }
    }
    template<class Emit>
    void local_terms(Stage s,const Slice* slice,Emit emit) const {
        const auto index=static_cast<std::size_t>(s);
        const bool reduce=reduce_outputs_ && output_slot(s)==Sigma;
        auto take=[&](const Term& t) {
            if (reduce && skipped(t.out)) return;
            if (!slice || slice->keys.count(output_slot(s)==Sigma ? t.input[0] : t.out)) emit(t);
        };
        if (streaming_[index] || skip_work_[index]) {
            const auto& assigned=destination(s);
            walk(s,[&](const Term& t) {
                auto it=assigned.find(t.out);
                if (it!=assigned.end() && it->second==rank_) take(t);
            });
        } else if (slice) {
            for (auto i:slice->tasks[index])
                if (!reduce || !omit_[index][i]) emit(work_[index][i]);
        } else if (reduce) {
            for (std::size_t i=0;i<work_[index].size();++i)
                if (!omit_[index][i]) emit(work_[index][i]);
        } else for (const auto& t:work_[index]) emit(t);
    }
    std::unique_ptr<Arena> remote_output(const Route* route=nullptr) {
        auto remote=arena();
        for (const auto& [peer,keys]:(route ? *route : routes_[Sigma]).send)
            for (const auto& k:keys) remote->add(k,shape(G,k,ao_,aux_));
        remote->values.resize(remote->length);
        if (remote->length)
            ddla::DDLA_CHECK(ddla::ddlaMemset(engine_.queue(),remote->values.data(),
                                              0,gpu::bytes<T>(remote->length)));
        return remote;
    }
    void return_closure(Arena& remote,Arena& result,Verdict& verdict,
                        bool add=false,const Route* route=nullptr) {
        auto returned=exchange(Sigma,remote,verdict,route);
        verdict.run([&] {
            for (const auto& [k,b]:returned->blocks) {
                auto src=returned->values.data()+b.offset,dst=result.view(k).ptr;
                if (add) ddla::axpy(engine_.queue(),b.size,T(1),src,1,dst,1);
                else ddla::DDLA_CHECK(ddla::ddlaMemcpy(engine_.queue(),dst,src,gpu::bytes<T>(b.size)));
            }
            gpu::sync(engine_.queue());
        });
        verdict.agree();
    }
    // X is [u,p,j] for the direct closures and [p,j,u] for the shared
    // product. Both permutations use the same one-tile scratch buffer.
    void transpose_x(Arena& x,Arena& xh,Arena& y,Arena& yh,
                     ddla::vector<T>& scratch,bool restore) {
#if GDLA_HAS_CHI0_KERNELS
        for (auto* a:{&x,&xh,&y,&yh})
            for (const auto& [k,b]:a->blocks)
                permute_gw_coeff(ddla::ddlaGetStream(engine_.queue()),scratch.data(),
                    a->values.data()+b.offset,sizeof(T),b.dims[0],1,b.size/b.dims[0],
                    restore ? 1 : 0,restore ? 0 : 1);
#endif
    }
    void shared_close22(const Inputs& inputs,const Slice& slice,Arena& x,Arena& xh,
                        Arena& y,Arena& yh,Arena& other_sigma,Arena* remote,Arena* other_remote,
                        ddla::vector<T>& scratch,bool x_pju) {
        engine_.release_work();
#if GDLA_HAS_CHI0_KERNELS
        if (!x_pju) {
            std::size_t mx=scratch.size();
            for (auto* a:{&x,&xh})
                for (const auto& [k,b]:a->blocks) mx=std::max(mx,std::size_t(b.size));
            if (mx>scratch.size()) {
                gpu::sync(engine_.queue());
                scratch.resize(mx);
            }
            transpose_x(x,xh,y,yh,scratch,false);
        }
#endif
        auto source=[&](Slot s,const Key& k) {
            return (owners_[s].at(k)==rank_ ? inputs[s] : halos_[s].get())->view(k);
        };
        auto w_view=[&](const Key& k) { return source(Screened,k); };
        auto x_view=[&](const Term& t) {
            const auto& k=t.input[0];
            const bool here=owners_[Left].at(k)==rank_;
            return std::array<View,3>{(here?x:xh).view(k),(here?y:yh).view(k),source(Coeff,t.input[2])};
        };
        auto out_view=[&](const Key& w) {
            const bool here=owners_[Sigma].at(w)==rank_;
            return std::pair<View,View>{(here?sigma_.get():remote)->view(w),
                                        (here?&other_sigma:other_remote)->view(w)};
        };
        const auto max_jobs=limit_>=256 ? std::max<std::size_t>(limit_,1024)
                                        : std::min<std::size_t>(limit_,128);
        const auto idx=static_cast<std::size_t>(Stage::Close22);
        struct Batch {
            std::map<Key,std::vector<const Term*>> groups;
            std::size_t jobs=0;
            std::size_t cap=0;
        };
        std::map<std::array<std::size_t,5>,Batch> batches;
        auto flush_batch=[&](Batch& b) {
            if (!b.jobs) return;
            engine_.close22_batch(b.groups,b.jobs,w_view,x_view,out_view);
            b.groups.clear();
            b.jobs=0;
        };
        if (streaming_[idx]) {
            std::vector<Term> stream_buf;
            stream_buf.reserve(max_jobs);
            auto flush_all=[&] {
                for (auto& [sig,b]:batches) flush_batch(b);
                stream_buf.clear();
            };
            local_terms(Stage::Close22,&slice,[&](const Term& t) {
                if (!share_wc(Stage::Close22,true,inputs[Coeff]->direct,t.input[2])) return;
                if (stream_buf.size()==max_jobs) flush_all();
                stream_buf.push_back(t);
                const Term* ptr=&stream_buf.back();
                const auto& k=ptr->out;
                const std::size_t u=aux_.at(k[0]),v=aux_.at(k[1]),p=ao_.at(k[0]),s=ao_.at(k[1]);
                const std::size_t j=ao_.at(ptr->input[0][1]);
                auto& b=batches[{u,v,p,s,j}];
                if (!b.cap) {
                    const std::size_t per_term=std::size_t(count({s,j,u}))+2*std::size_t(count({p,s}));
                    b.cap=std::clamp<std::size_t>((48u<<20)/sizeof(T)/std::max<std::size_t>(1,per_term),1,max_jobs);
                }
                b.groups[k].push_back(ptr);
                if (++b.jobs==b.cap) flush_batch(b);
            });
            flush_all();
        } else {
            local_terms(Stage::Close22,&slice,[&](const Term& t) {
                if (!share_wc(Stage::Close22,true,inputs[Coeff]->direct,t.input[2])) return;
                const auto& k=t.out;
                const std::size_t u=aux_.at(k[0]),v=aux_.at(k[1]),p=ao_.at(k[0]),s=ao_.at(k[1]);
                const std::size_t j=ao_.at(t.input[0][1]);
                auto& b=batches[{u,v,p,s,j}];
                if (!b.cap) {
                    const std::size_t per_term=std::size_t(count({s,j,u}))+2*std::size_t(count({p,s}));
                    b.cap=std::clamp<std::size_t>((48u<<20)/sizeof(T)/std::max<std::size_t>(1,per_term),1,max_jobs);
                }
                b.groups[k].push_back(&t);
                if (++b.jobs==b.cap) flush_batch(b);
            });
            for (auto& [sig,b]:batches) flush_batch(b);
        }
        // A slice with no WC panels may still have queued X transposes.
        engine_.finish_pairs(!x_pju);
        engine_.release_work();
    }
public:
    ResidentGW(gpu::Queue q,PeriodicLoop3Transport<T>& transport,MPI_Comm comm,int rank,int ranks,
               Cell period,const Basis& ao,const Basis& aux,std::size_t limit)
        :engine_(q),transport_(transport),comm_(comm),rank_(rank),ranks_(ranks),
         period_(period),ao_(ao),aux_(aux),limit_(limit) {}

    void classify_coeff(Arena& coeff,const Store<T>& store,Verdict& verdict) const {
        classify_gw_coeff(coeff.direct,store,rank_,comm_,verdict);
    }

    // Other contractions read the complex values of the same input.
    static void restore_complex(Arena& input) {
        store_real(input,false);
        split_real(input,false);
    }

    ResidentGWProfile& profile() { return engine_.profile; }
    bool matches(const Stores& stores,bool paired) const {
        return planned_ && paired_plan_==paired && owners_[Coeff]==stores[C]->owner &&
               owners_[Screened]==stores[W]->owner && owners_[Green]==stores[G]->owner;
    }
    void discard(const Arena* input) {
        for (std::size_t i=0;i<sources_.size();++i) if (sources_[i]==input) {
            halos_[i].reset(); sources_[i]=nullptr;
        }
    }
    bool skipped(const Key& k) const { return skipped_.count(k)!=0; }
    void invalidate_plan() { planned_=false; }
    std::unique_ptr<Arena> take_result() { return std::move(sigma_); }
    const std::shared_ptr<const Directory>& output_owners() const { return output_owners_; }
    void plan(const Stores& stores,Directory left,Directory right,Directory h,Directory sigma,
              bool paired,bool row_layout,Verdict& verdict,bool check_pairs=false,bool shared_row=false) {
        const char* balance_setting=std::getenv("LIBGDLA_GW_BALANCE");
        int balance=balance_setting && std::string_view(balance_setting)=="1";
        if (paired && row_layout && !check_pairs && ranks_>1)
            MPI_Allreduce(MPI_IN_PLACE,&balance,1,MPI_INT,MPI_MIN,comm_);
        else balance=0;
        std::array<int,4> fits{};
        planned_=false;
        const char* resident_setting=std::getenv("LIBGDLA_GW_RESIDENT_C");
        int resident=resident_setting && std::string_view(resident_setting)=="1";
        if (paired && row_layout && ranks_>1)
            MPI_Allreduce(MPI_IN_PLACE,&resident,1,MPI_INT,MPI_MIN,comm_);
        else resident=0;
        keep_real_=resident!=0;
        paired_plan_=paired;
        folded_route_={};
        reversed_w_.clear();
        skipped_.clear();
        omit_={};
        row_policy_=row_layout;
        const char* keep_setting=std::getenv("LIBGDLA_GW_KEEP_W");
        int keep=keep_setting && std::string_view(keep_setting)=="1";
        if (paired && row_layout && !check_pairs && ranks_>1)
            MPI_Allreduce(MPI_IN_PLACE,&keep,1,MPI_INT,MPI_MIN,comm_);
        else keep=0;
        cache_halo_=keep!=0;
        const char* spins_setting=std::getenv("LIBGDLA_GW_KEEP_SPINS");
        int spins=spins_setting && std::string_view(spins_setting)=="1";
        if (cache_halo_)
            MPI_Allreduce(MPI_IN_PLACE,&spins,1,MPI_INT,MPI_MIN,comm_);
        else spins=0;
        reuse_spins_=spins!=0;
        std::vector<unsigned long long> peaks;
        verdict.run([&] {
            for (auto& input:halos_) input.reset();
            sources_.fill(nullptr);
            owners_={stores[C]->owner,stores[W]->owner,stores[G]->owner,std::move(left),
                     std::move(right),std::move(h),std::move(sigma)};
            routes_={}; work_={}; streaming_.fill(false); skip_work_.fill(false);
            close22_.clear();
            right_return_={};
            right_output_.clear();
            // Close12 for (A,B,R) reads the right X row of B. Compute
            // it beside that row and return the small AO result. Keep
            // Sigma ownership unchanged, including for the other stages.
            // All directories are global here. Reassign whole right-hand
            // bundles only when every requested output has its reverse.
            // Limit the matching matrix and the rank-pair input scans.
            const auto inputs=owners_[Coeff].size()+owners_[Screened].size()+owners_[Green].size();
            const bool remap=balance && transport_.ccl() && !shared_row &&
                ranks_<=64 && inputs<=std::size_t(1u<<26)/ranks_/ranks_ &&
                inputs<=std::size_t(1u<<18) && !owners_[Sigma].empty() &&
                std::all_of(owners_[Sigma].begin(),owners_[Sigma].end(),
                    [&](const auto& v){return owners_[Right].count(reversed_key(v.first,period_));});
            if (remap) {
                std::array<std::map<Key,std::size_t>,3> ident;
                std::vector<std::size_t> bytes;
                std::vector<int> source;
                for (auto slot:{Coeff,Screened,Green})
                    for (const auto& [k,r]:owners_[slot]) {
                        ident[slot].emplace(k,bytes.size());
                        bytes.push_back(std::size_t(count(shape(field(slot),k,ao_,aux_)))*
                                        sizeof(T)*(slot==Green?2:1));
                        source.push_back(r);
                    }
                gw_placement::BundleCost model(ranks_,bytes);
                for (std::size_t j=0;j<bytes.size();++j) model.consume(false,source[j],j);
                for (Stage st:stages) {
                    const bool move=st==Stage::RightCG || st==Stage::Close12;
                    auto fields=operands(st);
                    auto& output=owners_[output_slot(st)];
                    // Relative operation costs used for balancing only.
                    const double weight=st==Stage::Close22 ? 1.0 : st==Stage::Pair11 ? .8 :
                        st==Stage::Close21 || st==Stage::Close12 ? .33 : .1;
                    walk(st,[&](const Term& t) {
                        auto owner=output.find(t.out);
                        if(owner==output.end())return;
                        int r=st==Stage::Close12 ? owners_[Right].at(reversed_key(t.out,period_))
                                                : owner->second;
                        (move ? model.moving_work : model.fixed_work)[r]+=weight;
                        for(int a=0;a<fields.count;++a) {
                            auto slot=input_slot(fields.field[a],st);
                            if(slot<=Green)model.consume(move,r,ident[slot].at(t.input[a]));
                        }
                    });
                }
                const auto dest=model.match();
                auto ordered=dest;
                std::sort(ordered.begin(),ordered.end());
                for(int r=0;r<ranks_;++r)
                    if(ordered[r]!=r)throw std::logic_error("non-permutation of right owners");
                for(auto& [k,r]:owners_[Right])r=dest.at(r);
            }
            if (paired && transport_.ccl() &&
                (remap || gw_reverse_rows(owners_[Sigma],owners_[Right],owners_[Coeff],
                                 owners_[Screened],ao_.size(),period_,ranks_,shared_row))) {
                for (const auto& [k,r]:owners_[Sigma]) {
                    const auto dst=owners_[Right].at(reversed_key(k,period_));
                    right_output_.emplace_hint(right_output_.end(),k,dst);
                    right_return_.add(k,dst,r,rank_);
                }
            }
            output_owners_=std::make_shared<Directory>(owners_[Sigma]);
            if (transport_.ccl()) {
                close22_=close22_layout(owners_[Sigma],owners_[Coeff],owners_[Screened],
                                         owners_[Left],ao_,aux_,period_,ranks_,paired);
                if (check_pairs && !right_output_.empty() && close22_.empty()) {
                    // Masks are keyed by global output, independent of the
                    // worker. Return both signs before any later closure.
                    plan_gw_mirrors(owners_[Sigma],period_,ranks_,MirrorOrder::Balance,skipped_);
                    close22_=interleave_close22(owners_[Sigma]);
                }
                for (const auto& [k,r]:close22_)
                    routes_[Sigma].add(k,r,owners_[Sigma].at(k),rank_);
            }
            left_.clear(); right_.clear(); pairs_.clear(); shared_.clear();
            // Keep at most 2^20 terms (80 MiB) per stage, plus 32-bit
            // slice indices. Larger stages retain the streaming fallback.
            // Enable W halo transpose folding for real PeriodicGW<double>
            // as well as checked complex spinor pairs.
            foldable_=(std::is_same_v<T,double> || (paired && check_pairs)) && ranks_>1 &&
                std::all_of(owners_[Screened].begin(),owners_[Screened].end(),
                    [&](const auto& entry) {
                        return owners_[Screened].count(reversed_key(entry.first,period_));
                    });
#if GDLA_HAS_CHI0_KERNELS
            // Skip storing unused work_[LeftCG] and work_[RightCG] when
            // packed_cg handles them (fallback local_terms still walks safely).
            skip_work_[static_cast<std::size_t>(Stage::LeftCG)]=
                can_pack_cg_all_ranks<T>(owners_[Left],owners_[Green],ao_,aux_,period_,limit_,ranks_);
            skip_work_[static_cast<std::size_t>(Stage::RightCG)]=
                can_pack_cg_all_ranks<T>(owners_[Right],owners_[Green],ao_,aux_,period_,limit_,ranks_);
#endif
            WNeeds needs;
            constexpr std::size_t max_cached_stage_terms=1u<<20;
            for (auto s:stages) {
                const auto ops=operands(s);
                const auto& dest=destination(s);
                auto index=static_cast<std::size_t>(s);
                std::array<Slot,3> slots{};
                StageReads reads(s,[&](int i) {
                    slots[i]=input_slot(ops.field[i],s);
                    return &owners_[slots[i]];
                });
                auto it=dest.end();
                walk(s,[&](const Term& t) {
                    if (it==dest.end() || it->first!=t.out) it=dest.find(t.out);
                    if (it==dest.end()) return;
                    reads.visit(t,it->second,[&](int i,const Key& k,int src,int dst) {
                        const auto slot=slots[i];
                        routes_[slot].add(k,src,dst,rank_);
                        if (slot==Screened && foldable_) {
                            // Both possible senders and the receiver must agree.
                            if (dst==rank_ || src==rank_ ||
                                owners_[slot].at(reversed_key(k,period_))==rank_) {
                                auto& priority=needs[dst][k];
                                const auto use=s==Stage::Close22 ? WUse::Close22 :
                                    s==Stage::Close21 ? WUse::Close21 :
                                    s==Stage::Close12 ? WUse::Close12 : WUse::Pair;
                                priority=std::max(priority,use);
                            }
                        }
                    });
                    if (it->second!=rank_ || streaming_[index] || skip_work_[index]) return;
                    if (work_[index].size()==max_cached_stage_terms) {
                        std::vector<Term>().swap(work_[index]); streaming_[index]=true;
                    } else work_[index].push_back(t);
                });
            }
            route_w(needs);
            if (!skipped_.empty()) {
                for (auto s:stages) if (output_slot(s)==Sigma) {
                    auto index=static_cast<std::size_t>(s);
                    auto& mask=omit_[index];
                    mask.reserve(work_[index].size());
                    for (const auto& t:work_[index]) mask.push_back(skipped(t.out));
                }
            }
            // A row can fit on every device even when the global field
            // exceeds the slice budget. Never choose a local-only schedule.
            if (row_layout) {
                fits={fits_locally(Left,false),fits_locally(Right,false),
                      fits_locally(Pair,paired),paired && fits_locally(Left,true)};
            }
        });
        if (row_layout) {
            verdict.agree();
            MPI_Allreduce(MPI_IN_PLACE,fits.data(),int(fits.size()),MPI_INT,MPI_MIN,comm_);
        }
        verdict.run([&] {
            row_waves_=shared_row &&
                       !right_output_.empty() && close22_.empty() &&
                       owners_[Left]==owners_[Sigma] && owners_[Pair]==owners_[Sigma];
            if (row_waves_) {
                split_rows(Left,shared_);
                split_rows(Pair,pairs_);
                if (!fits[1]) split_rows(Right,right_);
                return;
            }
            if (!fits[0]) left_=split_large(Left,false);
            if (!fits[1]) right_=split_large(Right,false);
            if (!fits[2]) pairs_=split_large(Pair,paired);
            if (paired && !fits[3]) shared_=split_large(Left,true);
            if (paired && ranks_>1) {
                slice_sizes(Left,left_,peaks);
                slice_sizes(Right,right_,peaks);
                slice_sizes(Pair,pairs_,peaks);
                slice_sizes(Left,shared_,peaks);
            }
        });
        verdict.agree();
        const char* shared_setting=std::getenv("LIBGDLA_GW_SHARED_SLICES");
        int shared=!(shared_setting && std::string_view(shared_setting)=="0");
        if (paired && close22_.empty())
            MPI_Allreduce(MPI_IN_PLACE,&shared,1,MPI_INT,MPI_MIN,comm_);
        else shared=0;
        // Remote Close22 must return its partial sums before Close21.
        stream_both_=shared!=0 && close22_.empty();
        // All ranks have the same global cuts. Agree on the bounds once
        // per plan, including ranks with no local producer or consumer.
        for (std::size_t i=0;i<peaks.size();) {
            const int n=int(std::min<std::size_t>(INT_MAX,peaks.size()-i));
            MPI_Allreduce(MPI_IN_PLACE,peaks.data()+i,n,MPI_UNSIGNED_LONG_LONG,MPI_MAX,comm_);
            i+=n;
        }
        verdict.run([&] {
            if (!peaks.empty()) {
                auto* next=peaks.data();
                auto merge=[&](std::vector<Slice>& parts,bool two_signs) {
                    auto* first=next;
                    next+=parts.size();
                    merge_gw_slices(parts,slice_words(two_signs),first);
                };
                merge(left_,false);
                merge(right_,false);
                merge(pairs_,true);
                merge(shared_,true);
            }
            index_slices(Left,left_,gw_left);
            index_slices(Right,right_,gw_right);
            index_slices(Pair,pairs_,gw_pair);
            if (paired) {
                if (fits[3] && !row_waves_) {
                    shared_.resize(1);
                    shared_.front().keys=owners_[Left];
                }
                if (shared_.empty()) {
                    shared_.resize(2);
                    split_left(shared_);
                }
                if (gw_finish_slices(row_waves_,stream_both_,shared_.size()))
                    index_slices(Left,shared_,gw_left);
                else index_slices(Left,shared_,std::array{gw_left[0],gw_left[1]});
            }
        });
        verdict.agree();
        planned_=true;
    }
    // Collective. A failure on any rank throws on every rank and drops the
    // cached plan and inputs, so the next call rebuilds them consistently.
    std::unique_ptr<Arena> run(const Inputs& inputs,Verdict& verdict,
                               const ChiXStars& stars,std::size_t& restored,Arena* partner=nullptr,
                               bool reduce=false,bool real_coeff=false,bool fold_w=false,bool real_cw=false) {
        const bool resident_real=real_coeff && GDLA_HAS_CHI0_KERNELS &&
            std::is_same_v<T,std::complex<double>> && (row_waves_ || keep_real_) &&
            std::all_of(aux_.begin(),aux_.end(),[](const auto& a){return a.second<=INT_MAX/2;});
        // One density with real C and W, as in exchange with a complex
        // density. X and H tiles then store their free AO index last.
        // Rotated X tiles need the original order.
        real_cw=real_cw && !partner && GDLA_HAS_CHI0_KERNELS && stars.empty() &&
            std::is_same_v<T,std::complex<double>> &&
            std::all_of(ao_.begin(),ao_.end(),[&](const auto& i) {
                return std::all_of(aux_.begin(),aux_.end(),[&](const auto& a) {
                    return a.second*i.second<=std::size_t(INT_MAX/2)/i.second;
                });
            });
        engine_.use_real_coeff(real_coeff,resident_real);
        profile().real_cw=real_cw;
        // Count only the existing agreements between stages. Exchanges
        // and planning include their own synchronization in their timers.
        // Waits after a stage are booked to it (the skew it leaves); the
        // product engine books to the same stage.
        int current=-1;
        auto enter=[&](Stage s) {
            current=static_cast<int>(s);
            engine_.set_stage(current);
        };
        auto agree=[&] {
            const double start=MPI_Wtime();
            verdict.agree();
            const double d=MPI_Wtime()-start;
            profile().agreement+=d;
            (current<0 ? profile().setup_agreement : profile().stage_agreement[current])+=d;
        };
        try {
            for (const auto& work:work_) profile().cached+=work.size();
            profile().streamed=std::count(streaming_.begin(),streaming_.end(),true);
            reduce_outputs_=reduce && !skipped_.empty();
            profile().mirrored=reduce_outputs_ ? skipped_.size() : 0;
            fold_w=fold_w && foldable_;
            profile().folded_w=fold_w ? reversed_w_.size() : 0;
            profile().green=owners_[Green].size();
            profile().row_policy=row_policy_;
            profile().reversed_close12=!right_output_.empty();
            profile().slices=left_.size()+right_.size()+pairs_.size()+shared_.size();
            // A second spin channel may use the same W. Retain at most
            // one halo for one extra call on complete paired rows.
            // discard() clears the source before free or replacement, even
            // when a new W has the same support and the plan survives.
            const bool legacy=partner && row_policy_ && ranks_>1 &&
                               (row_waves_ || (pairs_.empty() && shared_.size()==1));
            // Keep the legacy policy on its existing route. Only consider
            // extending an unfurled paired W on a plan with collective opt-in.
            bool keep_w=legacy || (partner && cache_halo_ && !fold_w);
            int hit=keep_w && sources_[Screened]==inputs[Screened] &&
                    cached_folded_==fold_w && halos_[Screened];
            if (keep_w) MPI_Allreduce(MPI_IN_PLACE,&hit,1,MPI_INT,MPI_MIN,comm_);
            if (!hit) {
                halos_[Screened].reset();
                sources_[Screened]=nullptr;
            }
            profile().reused_w=hit;
            cached_folded_=fold_w;
            // The last call may have left the same C or W in another form.
            if (!real_cw) {
                verdict.run([&] {
                    for (auto s:{Coeff,Screened}) for (auto* a:{inputs[s],halos_[s].get()}) if (a) {
                        if (!resident_real) store_real(*a,false);
                        split_real(*a,false);
                    }
                });
                agree();
            }
            load_halo(Coeff,*inputs[Coeff],verdict);
            if (resident_real || real_cw) {
                verdict.run([&] {
                    for (auto* a:{inputs[Coeff],halos_[Coeff].get()}) {
                        store_real(*a,!real_cw);
                        if (real_cw) split_real(*a,true);
                        profile().resident_real_words+=a->length;
                    }
                });
                agree();
            }
            for (auto s:{Screened,Green}) {
                load_halo(s,*inputs[s],verdict,s==Screened && fold_w ? &folded_route_ : nullptr);
                if (s!=Screened || !real_cw) continue;
                verdict.run([&] {
                    for (auto* a:{inputs[s],halos_[s].get()}) split_real(*a,true);
                });
                agree();
            }
            if (keep_w && !legacy && !hit) {
                // Owner storage lives across spin channels even without the
                // cache. Only the receive arena survives longer. Bound this
                // extra lifetime by one slice and require device headroom
                // after the first W exchange, with both inputs in place.
                int fits=0;
                verdict.run([&] {
                    auto q=engine_.queue();
                    std::size_t free=0,total=0;
                    auto* recv=halos_[Screened].get();
                    fits=recv &&
                         ddla::ddlaSetDevice(q)==ddla::ddlaStatus_t::DDLA_STATUS_SUCCESS &&
                         ddla::ddlaMemGetInfo(q,&free,&total)==ddla::ddlaStatus_t::DDLA_STATUS_SUCCESS &&
                         gw_halo_fits(recv->length,slice_words(false),free,total);
                });
                verdict.agree();
                MPI_Allreduce(MPI_IN_PLACE,&fits,1,MPI_INT,MPI_MIN,comm_);
                keep_w=fits!=0;
            }
            ddla::vector<T> scratch(engine_.queue());
            // All closures with real C and W but Close12 add to transposed
            // output tiles.
            bool sigma_swapped=real_cw;
            auto orient_sigma=[&](bool swapped) {
                if (!real_cw || sigma_swapped==swapped) return;
                swap_tiles(*sigma_,[&](const RI::Shape_Vector& d) {
                    return swapped ? std::array<std::size_t,3>{1,d[0],d[1]}
                                   : std::array<std::size_t,3>{1,d[1],d[0]};
                });
                sigma_swapped=swapped;
            };
            verdict.run([&]{
                sigma_=zero_output(Sigma);
            });
            agree();
            std::unique_ptr<Arena> intermediate,halo,other_sigma,other_h,other_g_halo;
            bool left_x_pju=false;
            auto stage=[&](Stage s,bool second=false,const Slice* slice=nullptr,bool last=true) {
                enter(s);
                auto dest=output_slot(s);
                const bool reverse=s==Stage::Close12 && !right_output_.empty();
                const bool moved=reverse || (s==Stage::Close22 && !close22_.empty());
                bool swapped=false;
                std::unique_ptr<Arena> remote;
                verdict.run([&] {
                    GWInterval stage_timer{profile().stages[static_cast<std::size_t>(s)]};
                    const int layout=real_cw ? 0 : s==Stage::Close22 ? 1 :
                                     (s==Stage::Close21 || s==Stage::Close12) ? 2 : 0;
                    arrange(*inputs[Coeff],layout);
                    arrange(*halos_[Coeff],layout);
                    if (dest!=Sigma) {
                        halo.reset(); intermediate.reset();
                        intermediate=zero_output(dest,slice ? &slice->keys : nullptr);
                        if (partner && s==Stage::Pair11) other_h=zero_output(Pair,slice ? &slice->keys : nullptr);
                    } else orient_sigma(s!=Stage::Close12);
                    Arena& output=dest==Sigma ? *sigma_ : *intermediate;
                    if (moved) remote=remote_output(reverse ? &right_return_ : nullptr);
                    auto target=[&](const Key& k) {
                        return moved && owners_[Sigma].at(k)!=rank_ ? remote->view(k) : output.view(k);
                    };
                    // Recover the original W exactly. The source is [v,u]
                    // row-major, hence [u,v] in column-major BLAS.
                    auto adjoint=[&](const ReverseW& w,T* ptr) {
                        const auto& k=w.source;
                        auto* a=owners_[Screened].at(k)==rank_ ? inputs[Screened] : halos_[Screened].get();
                        const auto u=w.dims[0],v=w.dims[1];
                        ddla::geam<T>(engine_.queue(),std::is_same_v<T,double> ? 'T' : 'C','N',
                                      v,u,T(1),a->view(k).ptr,u,T{},nullptr,1,ptr,v);
                    };
                    ddla::vector<T>* active_expanded=nullptr;
                    auto input=[&](Field f,const Key& k)->View {
                        if (f==W && profile().folded_w) {
                            auto it=reversed_w_.find(k);
                            if (it!=reversed_w_.end()) {
                                const auto& w=it->second;
                                if (s!=Stage::Pair11 && s!=Stage::Close21 && s!=Stage::Close12)
                                    throw std::logic_error("Unexpected adjoint W in Close22");
                                return {active_expanded ? active_expanded->data()+w.offset : nullptr,w.dims};
                            }
                        }
                        auto slot=input_slot(f,s);
                        if (second && slot==Green)
                            return (owners_[Green].at(k)==rank_ ? partner : other_g_halo.get())->view(k);
                        if (slot<=Green) {
                            auto* source=owners_[slot].at(k)==rank_ ? inputs[slot] : halos_[slot].get();
                            if (f==C && source->compact_layout!=layout)
                                throw std::logic_error("Wrong compact coefficient layout");
                            return source->view(k);
                        }
                        return owners_[slot].at(k)==rank_ ? intermediate->view(k) : halo->view(k);
                    };
#if GDLA_HAS_CHI0_KERNELS
                    if (s==Stage::LeftCG || s==Stage::RightCG) {
                        const double start=MPI_Wtime();
                        const bool want_pju=(s==Stage::LeftCG) && !real_cw &&
                            (profile().padded || stars.empty()) &&
                            can_pack_cg_all_ranks<T>(slice ? slice->keys : owners_[Left],
                                                     owners_[Green],ao_,aux_,period_,limit_,ranks_);
                        if (packed_cg<T>(engine_.queue(),s,owners_[Coeff],owners_[Green],
                                         output.blocks,output.values.data(),ao_,aux_,period_,limit_,input,target,
                                         profile().padded ? no_stars_ : stars,restored,
                                         resident_real || real_cw,real_cw,want_pju)) {
                            if (s==Stage::LeftCG) left_x_pju=want_pju;
                            swapped=real_cw;
                            profile().packed_cg+=MPI_Wtime()-start;
                            return;
                        }
                        if (s==Stage::LeftCG) left_x_pju=false;
                    }
#endif
                    GWInterval local{profile().local_work};
                    const auto index=static_cast<std::size_t>(s);
                    if (s==Stage::Pair11) {
                        // Batch equal shapes across W keys for both single-sign and
                        // paired runs. Disjoint H outputs per batch allow direct beta=1
                        // accumulation without partial buffers.
                        const auto max_cap=limit_>=256 ? std::max<std::size_t>(limit_,1024)
                                                       : std::min<std::size_t>(limit_,128);
                        struct Batch {
                            std::vector<Term> terms;
                            std::set<Key> outs;
                            std::size_t cap=0;
                        };
                        std::map<std::array<std::size_t,5>,std::vector<Batch>> batches;
                        auto other_g_ptr=[&](const Key& k) -> T* {
                            auto* src=owners_[Green].at(k)==rank_ ? partner : other_g_halo.get();
                            return src->view(k).ptr;
                        };
                        auto other_h_view=[&](const Key& k) -> View {
                            return other_h->view(k);
                        };
                        auto launch=[&](Batch& b) {
                            if (b.terms.empty()) return;
                            auto expand_w=[&](ddla::vector<T>& w_buf) {
                                active_expanded=&w_buf;
                                if (!profile().folded_w) return;
                                std::set<ReverseW*> active;
                                std::size_t words=0;
                                for (const auto& t:b.terms) {
                                    auto it=reversed_w_.find(t.input[1]);
                                    if (it==reversed_w_.end() || !active.insert(&it->second).second) continue;
                                    auto& w=it->second;
                                    w.offset=words;
                                    auto n=std::size_t(count(w.dims));
                                    if (n>w_buf.max_size()-words) throw std::length_error("GW W panel overflow");
                                    words+=n;
                                }
                                if (words>w_buf.capacity() && w_buf.capacity()) w_buf.reset();
                                w_buf.resize(words);
                                for (const auto* w:active) adjoint(*w,w_buf.data()+w->offset);
                            };
                            engine_.pair_batch(b.terms,input,target,partner!=nullptr,
                                               other_g_ptr,other_h_view,expand_w);
                            active_expanded=nullptr;
                            b.terms.clear(); b.outs.clear();
                        };
                        try {
                            local_terms(s,slice,[&](const Term& t) {
                                const auto& c=t.input[0];
                                const auto& w=t.input[1];
                                const std::size_t u=aux_.at(c[0]),p=ao_.at(c[0]),j=ao_.at(c[1]);
                                const std::size_t v=aux_.at(w[1]),s_dim=ao_.at(w[1]);
                                auto& open=batches[{u,p,j,v,s_dim}];
                                auto b=std::find_if(open.begin(),open.end(),
                                    [&](const Batch& x) { return !x.outs.count(t.out); });
                                if (b==open.end()) {
                                    b=open.emplace(open.end());
                                    const std::size_t per_term=std::max<std::size_t>(1,p*j*v);
                                    b->cap=limit_>=256
                                        ? std::clamp<std::size_t>((48u<<20)/sizeof(T)/per_term,1,max_cap)
                                        : max_cap;
                                }
                                b->terms.push_back(t);
                                b->outs.insert(t.out);
                                if (b->terms.size()==b->cap) launch(*b);
                            });
                            for (auto& [sig,open]:batches) for (auto& b:open) launch(b);
                            engine_.finish_pairs();
                        } catch (...) {
                            engine_.drain_pairs();
                            throw;
                        }
                        return;
                    }
                    // Real C and W leave no complex coefficient to any closure.
                    const bool real_close=real_cw && dest==Sigma;
                    const bool x_pju=(s==Stage::Close21 || s==Stage::Close22) && left_x_pju;
                    // Products that still need complex C traverse the C rows
                    // by first atom. Materialize a row once, keeping the
                    // imaginary lanes zero across all of its panels.
                    std::optional<int> current;
                    std::unordered_map<Key,std::size_t,KeyHash> offsets;
                    ddla::vector<T> row(engine_.queue());
                    auto product_input=[&](Field f,const Key& k) {
                        auto a=input(f,k);
                        if (a.real) a.ptr=row.data()+offsets.at(k);
                        return a;
                    };
                    // Close22 redistribution shares the compact scratch budget
                    // with the W halo; reversed Close12 returns tiny AO tiles
                    // and uses the same product panels as the unreversed route.
                    const auto base_cap=(s==Stage::Close22 && !close22_.empty())
                        ? std::min<std::size_t>(limit_,128) : limit_;
                    const auto wide_cap=limit_>=256
                        ? std::max<std::size_t>(limit_,s==Stage::Close11 ? 2048 : 1024)
                        : base_cap;
                    const std::size_t slot_scratch_words=(48u<<20)/sizeof(T);
                    auto run_groups=[&](const std::map<Key,std::vector<const Term*>>& grp,
                                        std::size_t n_jobs,bool wc_first) {
                        if (!n_jobs) return;
                        if (profile().folded_w && (s==Stage::Close21 || s==Stage::Close12)) {
                            auto& exp=engine_.wait_next_slot_w();
                            active_expanded=&exp;
                            std::set<ReverseW*> active;
                            std::size_t words=0;
                            for (const auto& [key,terms]:grp) for (const auto* t:terms) {
                                auto it=reversed_w_.find(t->input[1]);
                                if (it==reversed_w_.end() || !active.insert(&it->second).second) continue;
                                auto& w=it->second;
                                w.offset=words;
                                auto n=std::size_t(count(w.dims));
                                if (n>exp.max_size()-words) throw std::length_error("GW W panel overflow");
                                words+=n;
                            }
                            if (words>exp.capacity() && exp.capacity()) exp.reset();
                            exp.resize(words);
                            for (const auto* w:active) adjoint(*w,exp.data()+w->offset);
                            engine_.products(s,grp,n_jobs,product_input,target,x_pju);
                            active_expanded=nullptr;
                        } else if (real_close) {
                            engine_.real_products(s,wc_first,grp,n_jobs,input,target);
                        } else {
                            engine_.products(s,grp,n_jobs,product_input,target,x_pju);
                        }
                    };
                    auto skip=[&](const Term& t) {
                        return share_wc(s,partner!=nullptr,inputs[Coeff]->direct,t.input[2]);
                    };
                    const bool stream_terms=streaming_[index] || skip_work_[index];
                    try {
                        if (stream_terms || s==Stage::LeftCG || s==Stage::RightCG) {
                            std::map<Key,std::vector<const Term*>> groups;
                            std::size_t jobs=0;
                            auto flush=[&] {
                                run_groups(groups,jobs,false);
                                groups.clear(); jobs=0;
                            };
                            auto add=[&](const Term& t) {
                                if ((resident_real || real_cw) && !real_close) {
                                    const int ci=s==Stage::Close11 ? 1 : dest==Sigma ? 2 : 0;
                                    const int atom=t.input[ci][0];
                                    if (!current || *current!=atom) {
                                        if (jobs) flush();
                                        engine_.finish_products();
                                        expand_row(atom,input,row,offsets);
                                        current=atom;
                                    }
                                }
                                groups[t.out].push_back(&t);
                                if (++jobs==base_cap) flush();
                            };
                            auto split=[&](const Term& t) {
                                if (!jobs || s!=Stage::Close22) return false;
                                const auto& prev=*groups.begin()->second.front();
                                return prev.out[0]!=t.out[0] || prev.out[1]!=t.out[1] ||
                                       prev.input[0][1]!=t.input[0][1];
                            };
                            if (stream_terms) {
                                std::vector<Term> panel;
                                panel.reserve(base_cap);
                                local_terms(s,slice,[&](const Term& t) {
                                    if (skip(t)) return;
                                    if (panel.size()==base_cap || split(t)) { flush(); panel.clear(); }
                                    panel.push_back(t); add(panel.back());
                                    if (!jobs) panel.clear();
                                });
                                flush();
                            } else {
                                local_terms(s,slice,[&](const Term& t) {
                                    if (skip(t)) return;
                                    if (split(t)) flush();
                                    add(t);
                                });
                                flush();
                            }
                        } else {
                            // Uniform shape-bucketing across outputs and partners for BOTH
                            // unpaired and paired Close11/Close21/Close12/direct-Close22,
                            // guaranteeing uniform gemmBatched launches (no gemmVbatched).
                            struct Batch {
                                std::map<Key,std::vector<const Term*>> groups;
                                std::set<Key> wx_keys;
                                std::size_t jobs=0;
                                std::size_t temp_words=0;
                                std::size_t partial_words=0;
                                bool wc_first=false;
                            };
                            std::map<std::vector<std::size_t>,Batch> batches;
                            const auto ops=operands(s);
                            const bool share_wx=ops.reuse==Reuse::WX;
                            const bool rev_s=s==Stage::Close12;
                            const bool need_row=(resident_real || real_cw) && !real_close;
                            const int ci=s==Stage::Close11 ? 1 : 2;
                            std::vector<std::size_t> shapes;
                            auto launch_b=[&](Batch& b) {
                                if (!b.jobs) return;
                                run_groups(b.groups,b.jobs,b.wc_first);
                                b.groups.clear();
                                b.wx_keys.clear();
                                b.jobs=0;
                                b.temp_words=0;
                                b.partial_words=0;
                            };
                            local_terms(s,slice,[&](const Term& t) {
                                if (skip(t)) return;
                                if (need_row) {
                                    const int atom=t.input[ci][0];
                                    if (!current || *current!=atom) {
                                        for (auto& [sig,b]:batches) launch_b(b);
                                        engine_.finish_products();
                                        expand_row(atom,input,row,offsets);
                                        current=atom;
                                    }
                                }
                                shapes.clear();
                                for (int i=0;i<ops.count;++i)
                                    for (auto d:shape(ops.field[i],t.input[i],ao_,aux_)) shapes.push_back(d);
                                for (auto d:shape(G,t.out,ao_,aux_)) shapes.push_back(d);
                                const bool wc=real_close && share_wc(s,true,inputs[Coeff]->direct,t.input[2]);
                                shapes.push_back(wc);
                                auto& b=batches[shapes];
                                b.wc_first=wc;
                                const std::size_t out_w=ao_.at(t.out[0])*ao_.at(t.out[1]);
                                std::size_t add_temp=0;
                                if (ops.count==3 && (!share_wx || !b.wx_keys.count(t.input[1]))) {
                                    if (wc) add_temp=aux_.at(t.input[1][0])*ao_.at(t.input[2][0])*ao_.at(t.input[2][1]);
                                    else {
                                        const auto xsh=shape(X,t.input[0],ao_,aux_);
                                        const auto wsh=shape(W,t.input[1],ao_,aux_);
                                        add_temp=xsh[1]*xsh[2]*wsh[rev_s ? 0 : 1];
                                    }
                                }
                                if (b.jobs && (b.jobs>=wide_cap ||
                                    b.temp_words+add_temp+b.partial_words+out_w>slot_scratch_words)) {
                                    launch_b(b);
                                    if (ops.count==3 && share_wx) {
                                        const auto xsh=shape(X,t.input[0],ao_,aux_);
                                        const auto wsh=shape(W,t.input[1],ao_,aux_);
                                        add_temp=xsh[1]*xsh[2]*wsh[rev_s ? 0 : 1];
                                    }
                                }
                                if (share_wx) b.wx_keys.insert(t.input[1]);
                                b.temp_words+=add_temp;
                                b.partial_words+=out_w;
                                b.groups[t.out].push_back(&t);
                                ++b.jobs;
                            });
                            for (auto& [sig,b]:batches) launch_b(b);
                        }
                        engine_.finish_products();
                    } catch (...) {
                        engine_.drain_pairs();
                        throw;
                    }
                });
                if (moved) {
                    agree();
                    // A moved tile may already contain contributions from earlier slices.
                    return_closure(*remote,*sigma_,verdict,partner!=nullptr || slice!=nullptr,
                                   reverse ? &right_return_ : nullptr);
                }
                if (dest!=Sigma) {
                    verdict.run([&] {
                        // The reduction panel is dead before the next halo is allocated.
                        engine_.release_work();
                        if (real_cw && !swapped) swap_tiles(*intermediate,[&](const RI::Shape_Vector& d) {
                            return s==Stage::Pair11 ? std::array<std::size_t,3>{1,d[0],d[1]*d[2]}
                                                    : std::array<std::size_t,3>{d[0],d[1],d[2]};
                        });
                        if (s==Stage::Pair11 && last &&
                            gw_release_w(keep_w,hit,reuse_spins_,legacy,fold_w)) {
                            // Close11 uses only H and C.
                            halos_[Screened].reset();
                            sources_[Screened]=nullptr;
                        }
                    });
                    agree();
                    halo=exchange(dest,*intermediate,verdict,slice ? &slice->route : nullptr);
                }
            };
            auto slices=[&](const std::vector<Slice>& parts,auto process) {
                if (parts.empty()) {
                    process(nullptr,true);
                    return;
                }
                for (const auto& part:parts) {
                    process(&part,&part==&parts.back());
                    verdict.run([&] {
                        engine_.release_work();
                        intermediate.reset();
                        halo.reset();
                    });
                    agree();
                }
            };
            // Translation cuts can finish locally when both signs have
            // matching slices. This can reorder the accumulation.
            const bool each_slice=gw_finish_slices(row_waves_,stream_both_,shared_.size());
            const bool reuse_x=partner && (each_slice ||
                               (row_policy_ && left_.empty() && shared_.size()==1));
            profile().reused_x=reuse_x;
            auto close_left=[&](bool second,const Slice* slice) {
                if (!partner || !inputs[Coeff]->direct.empty()) stage(Stage::Close22,second,slice);
                stage(Stage::Close21,second,slice);
            };
            auto single_sign=[&](bool second) {
                if (!reuse_x) slices(left_,[&](const Slice* slice,bool) {
                    stage(Stage::LeftCG,second,slice);
                    close_left(second,slice);
                });
                slices(right_,[&](const Slice* slice,bool) {
                    stage(Stage::RightCG,second,slice);
                    stage(Stage::Close12,second,slice);
                });
            };
            if (!partner) {
                single_sign(false);
            } else {
                std::unique_ptr<Arena> remote,other_remote;
                verdict.run([&] {
                    other_sigma=zero_output(Sigma);
                    if (!close22_.empty()) {
                        remote=remote_output();
                        other_remote=remote_output();
                    }
                });
                agree();
                other_g_halo=exchange(Green,*partner,verdict,nullptr,7);
                std::unique_ptr<Arena> second_x,second_halo;
                auto shared_slice=[&](const Slice& slice) {
                    // Keep only matching slices of X and their halos live.
                    stage(Stage::LeftCG,false,&slice);
                    auto x=std::move(intermediate),xh=std::move(halo);
                    stage(Stage::LeftCG,true,&slice);
                    enter(Stage::Close22);
                    verdict.run([&] {
                        GWInterval stage_timer{profile().stages[static_cast<std::size_t>(Stage::Close22)]};
                        GWInterval local{profile().local_work};
                        try {
                            shared_close22(inputs,slice,*x,*xh,*intermediate,*halo,*other_sigma,
                                           remote.get(),other_remote.get(),scratch,left_x_pju);
                            if (reuse_x) {
                                if (!left_x_pju) {
                                    transpose_x(*x,*xh,*intermediate,*halo,scratch,true);
                                    gpu::sync(engine_.queue());
                                }
                                second_x=std::move(intermediate);
                                second_halo=std::move(halo);
                                intermediate=std::move(x);
                                halo=std::move(xh);
                            }
                        } catch (...) {
                            engine_.drain_pairs();
                            throw;
                        }
                        if (!reuse_x) {
                            intermediate.reset();
                            halo.reset();
                        }
                    });
                    agree();
                };
                // Group same-layout stages back-to-back across both signs
                // to minimize C layout arrange() calls (0->1->2 instead of 0->1->2->1->2).
                auto finish_left=[&](const Slice* slice) {
                    if (!inputs[Coeff]->direct.empty()) {
                        stage(Stage::Close22,false,slice);
                        intermediate.swap(second_x);
                        halo.swap(second_halo);
                        sigma_.swap(other_sigma);
                        stage(Stage::Close22,true,slice);
                        stage(Stage::Close21,true,slice);
                        intermediate.swap(second_x);
                        halo.swap(second_halo);
                        sigma_.swap(other_sigma);
                        stage(Stage::Close21,false,slice);
                    } else {
                        stage(Stage::Close21,false,slice);
                        intermediate=std::move(second_x);
                        halo=std::move(second_halo);
                        sigma_.swap(other_sigma);
                        stage(Stage::Close21,true,slice);
                        sigma_.swap(other_sigma);
                    }
                    second_x.reset();
                    second_halo.reset();
                    intermediate.reset();
                    halo.reset();
                };
                for (const auto& slice:shared_) {
                    shared_slice(slice);
                    if (each_slice) finish_left(&slice);
                }
                if (!close22_.empty()) {
                    return_closure(*remote,*sigma_,verdict);
                    return_closure(*other_remote,*other_sigma,verdict);
                }
                // Large Close21 and Close22 terms can nearly cancel. Close
                // both signs in their original per-output order, releasing
                // both X fields before allocating any right-hand products.
                if (reuse_x && !each_slice) finish_left(nullptr);
                for (bool second:{false,true}) {
                    if (second) sigma_.swap(other_sigma);
                    single_sign(second);
                    if (second) sigma_.swap(other_sigma);
                    verdict.run([&] {
                        intermediate.reset();
                        halo.reset();
                        engine_.release_work();
                    });
                }
            }
            slices(pairs_,[&](const Slice* slice,bool last) {
                stage(Stage::Pair11,false,slice,last);
                stage(Stage::Close11,false,slice);
                if (partner) {
                    // Exchange only the matching H slice of the second sign.
                    verdict.run([&] {
                        engine_.release_work();
                        halo.reset();
                        intermediate=std::move(other_h);
                    });
                    agree();
                    halo=exchange(Pair,*intermediate,verdict,slice ? &slice->route : nullptr);
                    sigma_.swap(other_sigma);
                    stage(Stage::Close11,false,slice);
                    sigma_.swap(other_sigma);
                }
            });
            verdict.run([&]{
                orient_sigma(false);
                gpu::sync(engine_.queue());
            });
            agree();
            engine_.set_stage(-1);
            return other_sigma;
        } catch (...) {
            engine_.set_stage(-1);
            planned_=false;
            for (auto& input:halos_) input.reset();
            sources_.fill(nullptr);
            sigma_.reset();
            throw;
        }
    }
};
} // namespace gdla::contractions::periodic_detail

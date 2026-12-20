// Persistent numerical inputs and owner-local outputs for periodic GPU CWCG.
#pragma once
#include "periodic_loop3_gpu.hpp"
#include "periodic_ccl.hpp"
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
};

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

template<class T>
class PeriodicDevice {
    gpu::Queue queue_;
    ddla::vector<T> tmp_,partials_,ones_;
    BatchGemm<T> first_,second_,reduce_;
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
    // Matrix scratch uses one ordered stream. Keep argument lists and
    // copy descriptors separate until their asynchronous uploads finish.
    struct PairArgs {
        std::optional<RealBatch> real;
        void prepare_real(gpu::Queue q,std::size_t n) {
            if (!real) real.emplace(q);
            real->prepare(n);
        }
        BatchGemm<T> cw,apply,reduce;
        explicit PairArgs(gpu::Queue q):cw(q),apply(q),reduce(q) {}
    };
    std::array<std::optional<PairArgs>,8> pair_args_;
    std::size_t pending_pairs_=0;
    int stage_=-1;

    template<class... Batches>
    void count_flops(Batches&... b) {
        const double f=(b.take_flops()+...);
        if (stage_>=0) profile.stage_flops[stage_]+=f;
    }

    void ensure_ones(std::size_t n) {
        if (ones_.size()>=n) return;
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
        :queue_(q),tmp_(q),partials_(q),ones_(q),first_(q),second_(q),reduce_(q),units_(q) {}

    // Flush only after the last synchronized products call of a stage.
    void release_work() {
        real_panel_.reset();
        tmp_.reset();
        partials_.reset();
    }
    void finish_pairs(bool force=false) {
        if (!pending_pairs_ && !force) return;
        GWProductInterval timer{profile,stage_};
        gpu::sync(queue_);
        pending_pairs_=0;
    }
    void drain_pairs() noexcept {
        // A W transpose or ones upload can precede the first GEMM.
        ddla::ddlaSynchronize(queue_);
        pending_pairs_=0;
    }
    // For fixed W every distinct C image maps to a distinct H output.
    // This lets the second product accumulate directly, without partial H.
    template<class Input,class Output,class Partner>
    void pair_panel(const std::vector<Term>& panel,Input view,Output output,
                    T* other_g,Partner other_h) {
        if (panel.empty()) return;
        const auto& w=panel.front().input[1];
        auto b=view(W,w);
        const auto v=b.shape[1];
        std::size_t words=0,packed=0;
        for (const auto& t:panel) {
            const auto& dims=view(C,t.input[0]).shape;
            words+=dims[1]*dims[2]*v;
            if (real_c_ && !resident_real_) packed+=dims[0]*dims[1]*dims[2];
        }
        // Both GEMMs of a panel precede the next scratch write. Fence
        // before growing scratch or reusing any asynchronous upload.
        const bool real=other_g && (packed || resident_real_) && packed<=real_limit && v<=INT_MAX/2;
        if (pending_pairs_==pair_args_.size() || words>tmp_.capacity() ||
            (real && packed>real_panel_.capacity())) finish_pairs();
        if (words>tmp_.capacity() && tmp_.capacity()) tmp_.reset();
        tmp_.resize(words);
        auto& slot=pair_args_[pending_pairs_];
        if (other_g && !slot) slot.emplace(queue_);
        auto& cw=other_g ? slot->cw : first_;
        auto& apply=other_g ? slot->apply : second_;
        if (real) {
            if (packed>real_panel_.capacity()) real_panel_.reset();
            real_panel_.resize(packed);
            slot->prepare_real(queue_,panel.size());
            profile.real_pair_terms+=panel.size();
        } else cw.prepare(panel.size(),true);
        apply.prepare((other_g ? 2 : 1)*panel.size(),true);
        auto g=view(G,w);
        auto* tmp=tmp_.data();
        for (const auto& t:panel) {
            const auto a=view(C,t.input[0]);
            const auto p=a.shape[1],j=a.shape[2];
            if (real) slot->real->add(p*j,v,a.shape[0],a.ptr,b.ptr,tmp,real_panel_.data(),a.real);
            else cw.add(p*j,v,a.shape[0],a.ptr,b.ptr,tmp);
            apply.add(j*v,g.shape[1],p,tmp,g.ptr,output(t.out).ptr);
            // Both signs consume the same C^T W before the scratch is reused.
            if (other_g) apply.add(j*v,g.shape[1],p,tmp,other_g,other_h(t.out).ptr);
            tmp+=p*j*v;
        }
        GWProductInterval timer{profile,stage_};
        // Count the slot before launching so an exception after the
        // first upload also drains the queue before the arenas unwind.
        if (other_g) ++pending_pairs_;
        if (real) slot->real->launch(queue_);
        else cw.launch();
        apply.launch(T(1));
        if (real) count_flops(slot->real->product,apply);
        else count_flops(cw,apply);
        if (!other_g) gpu::sync(queue_);
    }

    // Single-sign Pair11 across W keys: every term reads its own W and G.
    // The caller keeps the H outputs of one batch distinct, so the second
    // GEMM still accumulates directly.
    // Batches are queued without waiting: the stream orders every reuse of
    // the scratch panel, and each queued batch keeps its own pinned argument
    // lists until the queue is drained. Call finish_pairs after the last one.
    template<class Input,class Output>
    void pair_batch(const std::vector<Term>& batch,Input view,Output output) {
        if (batch.empty()) return;
        std::size_t words=0;
        for (const auto& t:batch) {
            const auto& dims=view(C,t.input[0]).shape;
            words+=dims[1]*dims[2]*view(W,t.input[1]).shape[1];
        }
        if (pending_pairs_==pair_args_.size() || words>tmp_.capacity()) finish_pairs();
        if (words>tmp_.capacity() && tmp_.capacity()) tmp_.reset();
        tmp_.resize(words);
        auto& slot=pair_args_[pending_pairs_];
        if (!slot) slot.emplace(queue_);
        slot->cw.prepare(batch.size(),true);
        slot->apply.prepare(batch.size(),true);
        auto* tmp=tmp_.data();
        for (const auto& t:batch) {
            const auto a=view(C,t.input[0]),b=view(W,t.input[1]),g=view(G,t.input[1]);
            const auto p=a.shape[1],j=a.shape[2],v=b.shape[1];
            slot->cw.add(p*j,v,a.shape[0],a.ptr,b.ptr,tmp);
            slot->apply.add(j*v,g.shape[1],p,tmp,g.ptr,output(t.out).ptr);
            tmp+=p*j*v;
        }
        GWProductInterval timer{profile,stage_};
        // Count the slot before launching so an exception after the
        // first upload also drains the queue before the arenas unwind.
        ++pending_pairs_;
        slot->cw.launch();
        slot->apply.launch(T(1));
        count_flops(slot->cw,slot->apply);
    }

    // W has logical shape [u,v] and transposed storage. X has been transposed
    // once per image to [p,j,u]. Ordinary transposes also apply to complex GW.
    template<class Input>
    void close22_panel(const std::vector<Term>& panel,View w,Input input,View plus,View minus) {
        const auto n=panel.size();
        if (!n) return;
        const auto u=w.shape[0],v=w.shape[1];
        const auto p=plus.shape[0],s=plus.shape[1];
        const auto j=input(panel.front())[0].shape[2];
        const auto width=count({s,j,u}),elements=count(plus.shape);
        const auto nt=n*width,np=2*n*elements;
        const std::size_t packed=resident_real_ ? 0 : n*s*j*v;
        const bool real=real_c_ && packed<=real_limit && u<=INT_MAX/2;
        // A later panel may overwrite workspace in stream order. Reallocation
        // and reuse of pinned upload buffers require a completed queue.
        if (pending_pairs_==pair_args_.size() || nt>tmp_.capacity() ||
            np>partials_.capacity() || n>ones_.size() ||
            (real && packed>real_panel_.capacity())) finish_pairs();
        auto& slot=pair_args_[pending_pairs_];
        if (!slot) slot.emplace(queue_);
        if (nt>tmp_.capacity() && tmp_.capacity()) tmp_.reset();
        if (np>partials_.capacity() && partials_.capacity()) partials_.reset();
        tmp_.resize(nt);
        partials_.resize(np);
        ensure_ones(n);
        if (real) {
            if (packed>real_panel_.capacity()) real_panel_.reset();
            real_panel_.resize(packed);
            slot->prepare_real(queue_,n);
            profile.real_close_terms+=n;
        } else slot->cw.prepare(n,true);
        slot->apply.prepare(2*n,false,true);
        slot->reduce.prepare(2);
        for (std::size_t i=0;i<n;++i) {
            const auto [x,y,c]=input(panel[i]);
            auto* wc=tmp_.data()+i*width;
            // [s*j,u] = C[v,s*j]^T W[u,v]^T, then X[p,j*u] WC[s,j*u]^T.
            if (real) slot->real->add(s*j,u,v,c.ptr,w.ptr,wc,real_panel_.data(),c.real);
            else slot->cw.add(s*j,u,v,c.ptr,w.ptr,wc);
            slot->apply.add(p,s,j*u,x.ptr,wc,partials_.data()+i*elements);
            slot->apply.add(p,s,j*u,y.ptr,wc,partials_.data()+(n+i)*elements);
        }
        slot->reduce.add(1,elements,int(n),ones_.data(),partials_.data(),plus.ptr);
        slot->reduce.add(1,elements,int(n),ones_.data(),partials_.data()+n*elements,minus.ptr);
        GWProductInterval timer{profile,stage_};
        ++pending_pairs_;
        if (real) slot->real->launch(queue_);
        else slot->cw.launch();
        slot->apply.launch();
        slot->reduce.launch(T(1));
        if (real) count_flops(slot->real->product,slot->apply,slot->reduce);
        else count_flops(slot->cw,slot->apply,slot->reduce);
    }

    template<class Input,class Output>
    void products(Stage stage,const std::map<Key,std::vector<const Term*>>& groups,
                  std::size_t jobs,Input view,Output output) {
        if (!jobs) return;
        auto ops=operands(stage);
        const bool pair=stage==Stage::Pair11,reverse=stage==Stage::Close12;
        // For these two closures the W key also fixes X. Neighboring C images
        // read the same temporary in the second GEMM of a resident panel.
        const bool share_wx=stage==Stage::Close21 || reverse;
        // Resolve the first GEMM's inputs once when sizing the scratch
        // panel. Its views live only until this synchronized panel ends.
        struct Product { View a,b; std::size_t offset; };
        std::vector<Product> products;
        std::map<Key,std::size_t> wx_index;
        std::vector<std::size_t> indices;
        if (share_wx) indices.reserve(jobs);
        else if (ops.count==3) products.reserve(jobs);
        std::size_t ntemp=0,npartial=0,longest=0;
        for (const auto& [k,terms]:groups) {
            longest=std::max(longest,terms.size());
            npartial+=terms.size()*count(output(k).shape);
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
        // The previous batch is synchronized and both arrays are scratch.
        // Avoid holding two full panels and copying dead values on growth.
        if (ntemp>tmp_.capacity() && tmp_.capacity()) tmp_.reset();
        if (npartial>partials_.capacity() && partials_.capacity()) partials_.reset();
        tmp_.resize(ntemp); partials_.resize(npartial);
        ensure_ones(longest);
        first_.prepare(share_wx?products.size():jobs,ops.count==3,reverse || stage==Stage::RightCG);
        if (ops.count==3) second_.prepare(jobs,pair||reverse,reverse);
        reduce_.prepare(groups.size());
        for (const auto& product:products) {
            const auto& a=product.a;
            const auto& b=product.b;
            first_.add(a.shape[1]*a.shape[2],b.shape[reverse?0:1],a.shape[0],
                       a.ptr,b.ptr,tmp_.data()+product.offset);
        }
        std::size_t term=0,pi=0;
        for (const auto& [k,terms]:groups) {
            const auto target=output(k);
            const auto& out=target.shape;
            auto elements=count(out);
            reduce_.add(1,elements,int(terms.size()),ones_.data(),partials_.data()+pi,
                        target.ptr);
            for (auto t:terms) {
                T* partial=partials_.data()+pi;
                if (ops.count==2) {
                    const auto a=view(ops.field[0],t->input[0]),b=view(ops.field[1],t->input[1]);
                    if (stage==Stage::Close11)
                        first_.add(out[0],out[1],a.shape[1]*a.shape[2],a.ptr,b.ptr,partial);
                    else
                        first_.add(a.shape[0]*a.shape[1],out[2],a.shape[2],a.ptr,b.ptr,partial);
                } else {
                    const auto& product=products[share_wx ? indices[term] : term];
                    ++term;
                    auto c=view(ops.field[2],t->input[2]);
                    auto p=product.a.shape[1],j=product.a.shape[2],v=product.b.shape[reverse?0:1];
                    T* tmp=tmp_.data()+product.offset;
                    if (pair) second_.add(j*v,c.shape[1],p,tmp,c.ptr,partial);
                    else if (reverse) second_.add(out[0],p,j*v,c.ptr,tmp,partial);
                    else second_.add(p,out[1],j*v,tmp,c.ptr,partial);
                }
                pi+=elements;
            }
        }
        GWProductInterval timer{profile,stage_};
        first_.launch();
        if (ops.count==3) second_.launch();
        reduce_.launch(T(1));
        count_flops(first_,second_,reduce_);
        gpu::sync(queue_);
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

// Require full, identically placed rows. Moving Close12 must reduce
// the number of consumed right rows. A sparse C directory or a sector
// can invalidate that dense footprint estimate.
inline bool gw_reverse_rows(const Directory& sigma,const Directory& right,
                            const Directory& cs,const Directory& ws,
                            std::size_t atoms,Cell period,int ranks,bool split=false) {
    if (atoms<2 || (atoms>std::size_t(ranks) && !split) || sigma!=right ||
        sigma.size()!=ws.size() || sigma.size()/ranks<16) return false;
    auto n=sigma.size();
    for (auto dim:{atoms,atoms,std::size_t(period[0]),std::size_t(period[1]),std::size_t(period[2])}) {
        if (!dim || n%dim) return false;
        n/=dim;
    }
    if (n!=1) return false;
    std::set<std::pair<int,int>> partners;
    for (const auto& [k,r]:cs) partners.emplace(k[0],k[1]);
    if (partners.size()/atoms!=atoms) return false;
    std::map<int,std::set<int>> rows;
    std::set<std::pair<int,int>> columns;
    std::size_t count=0;
    for (const auto& [k,r]:sigma) {
        auto& atoms_here=rows[r];
        count+=atoms_here.insert(k[0]).second;
        if (!split && atoms_here.size()>1) return false;
        columns.emplace(r,k[1]);
    }
    return columns.size()>count;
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
    static constexpr std::array<Stage,7> stages{Stage::LeftCG,Stage::Close22,Stage::Close21,
        Stage::RightCG,Stage::Close12,Stage::Pair11,Stage::Close11};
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
    std::array<const Arena*,3> sources_{};
    std::array<std::unique_ptr<Arena>,3> halos_;
    std::unique_ptr<Arena> sigma_;
    bool planned_=false,paired_plan_=false,row_policy_=false;
    // The two spin channels share all input routes and slices. Cache only
    // the choice of outputs and the corresponding closure work for the
    // reduced channel. A failed check selects the ordinary work list.
    std::set<Key> skipped_;
    std::array<std::vector<unsigned char>,7> omit_;
    bool reduce_outputs_=false;
    std::unique_ptr<Arena> arena() { return std::make_unique<Arena>(engine_.queue()); }

    // Full rows provide both orientations. Choose one original owner
    // per pair, preserving the original intermediate and output routes.
    void plan_mirrors() {
        const auto& outputs=owners_[Sigma];
        // Reserve fixed work before assigning either orientation.
        std::vector<double> load(ranks_);
        std::vector<std::pair<Key,Key>> pairs;
        for (const auto& [k,r]:outputs) {
            const auto other=reversed_key(k,period_);
            // Model irreducible row work (including Pair11) as 7/8
            // of one closure. Only the paired closures can move.
            load[r]+=0.875;
            if (k==other) ++load[r];
            if (k<other) {
                pairs.emplace_back(k,other);
                if (r==outputs.at(other)) ++load[r];
            }
        }
        for (auto& [first,second]:pairs) {
            const int a=outputs.at(first),b=outputs.at(second);
            if (a==b) continue;
            if (load[a]>load[b]) std::swap(first,second);
            ++load[outputs.at(first)];
        }
        // Move a representative only if the larger load drops.
        for (int pass=0;pass<8;++pass) {
            bool moved=false;
            for (auto& [first,second]:pairs) {
                const int a=outputs.at(first),b=outputs.at(second);
                if (load[a]>load[b]+1.) {
                    --load[a]; ++load[b]; moved=true;
                    std::swap(first,second);
                }
            }
            if (!moved) break;
        }
        for (const auto& p:pairs) skipped_.insert(p.second);
    }

    template<class Emit> void walk(Stage s,Emit emit) const {
        const auto src=input_slot(operands(s).field[0],s);
        // Stage and Loop3Stage enumerate these in different orders.
        constexpr std::array<Loop3Stage,7> stages_by_id{
            Loop3Stage::LeftCG, Loop3Stage::RightCG, Loop3Stage::Close22,
            Loop3Stage::Close21, Loop3Stage::Close12, Loop3Stage::Pair11, Loop3Stage::Close11};
        visit_loop3(stages_by_id[static_cast<std::size_t>(s)], owners_[Coeff],owners_[Coeff],
                    owners_[Screened],owners_[Green],owners_[src],{},period_,emit);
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
    static void arrange(Arena& a,int next,ddla::vector<T>& scratch) {
#if GDLA_HAS_CHI0_KERNELS
        if (a.compact_layout==next) return;
        for (const auto& [k,b]:a.blocks)
            permute_gw_coeff(ddla::ddlaGetStream(a.values.handle()),scratch.data(),
                a.real_values ? static_cast<void*>(a.real_values->data()+b.offset)
                              : static_cast<void*>(a.values.data()+b.offset),
                a.real_values ? sizeof(double) : sizeof(T),b.dims[0],b.dims[1],b.dims[2],a.compact_layout,next);
        a.compact_layout=next;
#else
        throw std::logic_error("Compact GW requires device kernels");
#endif
    }

    // Collective on comm_; computed on the first multi-rank CCL exchange.
    const std::vector<int>& nodes() {
        if (!node_.empty()) return node_;
        MPI_Comm local;
        MPI_Comm_split_type(comm_,MPI_COMM_TYPE_SHARED,rank_,MPI_INFO_NULL,&local);
        int leader=rank_;
        MPI_Bcast(&leader,1,MPI_INT,0,local);
        MPI_Comm_free(&local);
        node_.resize(ranks_);
        MPI_Allgather(&leader,1,MPI_INT,node_.data(),1,MPI_INT,comm_);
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
                store_real(local,false);
                if (!local.compact_layout) return;
                std::size_t mx=0;
                for (const auto& [k,b]:local.blocks) mx=std::max(mx,std::size_t(b.size));
                ddla::vector<T> scratch(engine_.queue());
                scratch.resize(mx);
                arrange(local,0,scratch);
                gpu::sync(engine_.queue());
            });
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
    void index_slices(Slot slot,std::vector<Slice>& parts,std::initializer_list<Stage> stages_in_slice) {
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
        if (streaming_[index]) {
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
                        ddla::vector<T>& scratch) {
        engine_.release_work();
        // Transpose each [u,p,j] block of X just once for the shared product,
        // treating it as [u,1,p*j] for the existing [j,v,s] permutation.
#if GDLA_HAS_CHI0_KERNELS
        std::size_t mx=scratch.size();
        for (auto* a:{&x,&xh})
            for (const auto& [k,b]:a->blocks) mx=std::max(mx,std::size_t(b.size));
        for (auto* a:{inputs[Screened],halos_[Screened].get()})
            for (const auto& [k,b]:a->blocks) mx=std::max(mx,std::size_t(b.size));
        if (mx>scratch.size()) {
            gpu::sync(engine_.queue());
            scratch.resize(mx);
        }
        transpose_x(x,xh,y,yh,scratch,false);
#endif
        auto source=[&](Slot s,const Key& k) {
            return (owners_[s].at(k)==rank_ ? inputs[s] : halos_[s].get())->view(k);
        };
        auto input=[&](const Term& t) {
            const auto& k=t.input[0];
            const bool here=owners_[Left].at(k)==rank_;
            return std::array<View,3>{(here?x:xh).view(k),(here?y:yh).view(k),source(Coeff,t.input[2])};
        };
        std::vector<Term> panel;
        const auto max_jobs=std::min<std::size_t>(limit_,128);
        panel.reserve(max_jobs);
        std::size_t capacity=0;
        std::optional<Key> previous;
        auto flush=[&] {
            if (panel.empty()) return;
            const auto& w=panel.front().out;
            const bool here=owners_[Sigma].at(w)==rank_;
            // W is common to every batch for this output. Reuse the tile
            // scratch for its transpose so the tall GEMM has one transpose.
            const auto b=source(Screened,w);
            if (!previous || *previous!=w) {
                // Queued Close22 panels still reference this single W
                // transpose. Finish its readers before overwriting scratch.
                engine_.finish_pairs();
                const auto u=b.shape[0],v=b.shape[1];
                ddla::geam<T>(engine_.queue(),'T','N',u,v,T(1),b.ptr,v,T{},nullptr,1,scratch.data(),u);
                previous=w;
            }
            engine_.close22_panel(panel,{scratch.data(),b.shape},input,
                (here?sigma_.get():remote)->view(w),(here?&other_sigma:other_remote)->view(w));
            panel.clear();
        };
        local_terms(Stage::Close22,&slice,[&](const Term& t) {
            if (inputs[Coeff]->direct.count(t.input[2])) return;
            // The shared W fixes both auxiliary dimensions. After
            // transposing X, the partner AO width alone fixes the
            // remaining GEMM shapes, even across different atoms.
            if (!panel.empty() && (t.out!=panel.front().out ||
                ao_.at(t.input[0][1])!=ao_.at(panel.front().input[0][1]))) flush();
            if (panel.empty()) {
                const auto& k=t.out;
                const auto n=count({ao_.at(k[1]),ao_.at(t.input[0][1]),aux_.at(k[0])});
                // One indivisible WC tile is the minimum workspace.
                capacity=std::clamp<std::size_t>((192u<<20)/sizeof(T)/n,1,max_jobs);
            }
            panel.push_back(t);
            if (panel.size()==capacity) flush();
        });
        flush();
        // A slice with no WC panels may still have queued X transposes.
        engine_.finish_pairs(true);
        engine_.release_work();
    }
public:
    ResidentGW(gpu::Queue q,PeriodicLoop3Transport<T>& transport,MPI_Comm comm,int rank,int ranks,
               Cell period,const Basis& ao,const Basis& aux,std::size_t limit)
        :engine_(q),transport_(transport),comm_(comm),rank_(rank),ranks_(ranks),
         period_(period),ao_(ao),aux_(aux),limit_(limit) {}

    // Near cancellation between Close22 and Close21 amplifies changes to
    // the large terms. Keep XW for C images with unusually large entries
    // relative to their central atom. All images still contribute in FP64.
    void classify_coeff(Arena& coeff,const Store<T>& store,Verdict& verdict) const {
        std::vector<double> magnitudes;
        verdict.run([&] {
            magnitudes.reserve(store.owner.size());
            for (const auto& [k,r]:store.owner) {
                double peak=0.;
                if (r==rank_) {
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
            MPI_Allreduce(MPI_IN_PLACE,magnitudes.data()+i,n,MPI_DOUBLE,MPI_MAX,comm_);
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
                    if (magnitudes[i]>16.*(*median)) coeff.direct.insert(begin->first);
            }
        });
        verdict.agree();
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
        std::array<int,4> fits{};
        planned_=false;
        paired_plan_=paired;
        folded_route_={};
        reversed_w_.clear();
        skipped_.clear();
        omit_={};
        row_policy_=row_layout;
        std::vector<unsigned long long> peaks;
        verdict.run([&] {
            for (auto& input:halos_) input.reset();
            sources_.fill(nullptr);
            owners_={stores[C]->owner,stores[W]->owner,stores[G]->owner,std::move(left),
                     std::move(right),std::move(h),std::move(sigma)};
            routes_={}; work_={}; streaming_.fill(false);
            close22_.clear();
            right_return_={};
            right_output_.clear();
            // Close12 for (A,B,R) reads the right X row of B. Compute
            // it beside that row and return the small AO result. Keep
            // Sigma ownership unchanged, including for the other stages.
            if (paired && row_layout && transport_.ccl() &&
                gw_reverse_rows(owners_[Sigma],owners_[Right],owners_[Coeff],
                                owners_[Screened],ao_.size(),period_,ranks_,shared_row)) {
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
                    plan_mirrors();
                    close22_=interleave_close22(owners_[Sigma]);
                }
                for (const auto& [k,r]:close22_)
                    routes_[Sigma].add(k,r,owners_[Sigma].at(k),rank_);
            }
            left_.clear(); right_.clear(); pairs_.clear(); shared_.clear();
            // Keep at most 2^20 terms (80 MiB) per stage, plus 32-bit
            // slice indices. Larger stages retain the streaming fallback.
            // For the checked spinor case, build the optional smaller W
            // exchange alongside the original, independently of G symmetry.
            foldable_=paired && check_pairs && ranks_>1 &&
                std::all_of(owners_[Screened].begin(),owners_[Screened].end(),
                    [&](const auto& entry) {
                        return owners_[Screened].count(reversed_key(entry.first,period_));
                    });
            WNeeds needs;
            constexpr std::size_t max_cached_stage_terms=1u<<20;
            for (auto s:stages) {
                const auto ops=operands(s);
                const auto& dest=destination(s);
                auto index=static_cast<std::size_t>(s);
                walk(s,[&](const Term& t) {
                    auto it=dest.find(t.out);
                    if (it==dest.end()) return;
                    for (int i=0;i<ops.count;++i) {
                        auto slot=input_slot(ops.field[i],s);
                        const auto& k=t.input[i];
                        const auto src=owners_[slot].at(k),dst=it->second;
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
                    }
                    if (it->second!=rank_ || streaming_[index]) return;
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
            index_slices(Left,left_,{Stage::LeftCG,Stage::Close22,Stage::Close21});
            index_slices(Right,right_,{Stage::RightCG,Stage::Close12});
            index_slices(Pair,pairs_,{Stage::Pair11,Stage::Close11});
            if (paired) {
                if (fits[3] && !row_waves_) {
                    shared_.resize(1);
                    shared_.front().keys=owners_[Left];
                }
                if (shared_.empty()) {
                    shared_.resize(2);
                    split_left(shared_);
                }
                if (row_waves_)
                    index_slices(Left,shared_,{Stage::LeftCG,Stage::Close22,Stage::Close21});
                else index_slices(Left,shared_,{Stage::LeftCG,Stage::Close22});
            }
        });
        verdict.agree();
        planned_=true;
    }
    // Collective. A failure on any rank throws on every rank and drops the
    // cached plan and inputs, so the next call rebuilds them consistently.
    std::unique_ptr<Arena> run(const Inputs& inputs,Verdict& verdict,
                               const ChiXStars& stars,std::size_t& restored,Arena* partner=nullptr,
                               bool reduce=false,bool real_coeff=false,bool fold_w=false) {
        const bool resident_real=real_coeff && GDLA_HAS_CHI0_KERNELS &&
            std::is_same_v<T,std::complex<double>> && row_waves_ &&
            std::all_of(aux_.begin(),aux_.end(),[](const auto& a){return a.second<=INT_MAX/2;});
        engine_.use_real_coeff(real_coeff,resident_real);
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
            const bool keep_w=partner && row_policy_ && ranks_>1 &&
                              (row_waves_ || (pairs_.empty() && shared_.size()==1));
            int hit=keep_w && sources_[Screened]==inputs[Screened];
            if (keep_w) MPI_Allreduce(MPI_IN_PLACE,&hit,1,MPI_INT,MPI_MIN,comm_);
            if (!hit) {
                halos_[Screened].reset();
                sources_[Screened]=nullptr;
            }
            profile().reused_w=hit;
            load_halo(Coeff,*inputs[Coeff],verdict);
            if (resident_real) {
                verdict.run([&] {
                    for (auto* a:{inputs[Coeff],halos_[Coeff].get()}) {
                        store_real(*a,true);
                        profile().resident_real_words+=a->length;
                    }
                });
                agree();
            }
            for (auto s:{Screened,Green})
                load_halo(s,*inputs[s],verdict,s==Screened && fold_w ? &folded_route_ : nullptr);
            ddla::vector<T> scratch(engine_.queue());
            verdict.run([&]{
                sigma_=zero_output(Sigma);
                std::size_t mx=0;
                for (auto a : {inputs[Coeff],halos_[Coeff].get()})
                    for (const auto& [k,b]:a->blocks) mx=std::max(mx,std::size_t(b.size));
                if (fold_w) for (const auto& [key,w]:reversed_w_)
                    mx=std::max(mx,std::size_t(count(w.dims)));
                scratch.resize(mx);
            });
            agree();
            std::unique_ptr<Arena> intermediate,halo,other_sigma,other_h,other_g_halo;
            auto stage=[&](Stage s,bool second=false,const Slice* slice=nullptr,bool last=true) {
                enter(s);
                auto dest=output_slot(s);
                const bool reverse=s==Stage::Close12 && !right_output_.empty();
                const bool moved=reverse || (s==Stage::Close22 && !close22_.empty());
                std::unique_ptr<Arena> remote;
                verdict.run([&] {
                    GWInterval stage_timer{profile().stages[static_cast<std::size_t>(s)]};
                    const int layout=s==Stage::Close22 ? 1 :
                                     (s==Stage::Close21 || s==Stage::Close12) ? 2 : 0;
                    arrange(*inputs[Coeff],layout,scratch);
                    arrange(*halos_[Coeff],layout,scratch);
                    if (dest!=Sigma) {
                        halo.reset(); intermediate.reset();
                        intermediate=zero_output(dest,slice ? &slice->keys : nullptr);
                        if (partner && s==Stage::Pair11) other_h=zero_output(Pair,slice ? &slice->keys : nullptr);
                    }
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
                        ddla::geam<T>(engine_.queue(),'C','N',v,u,T(1),a->view(k).ptr,u,T{},nullptr,1,ptr,v);
                    };
                    ddla::vector<T> expanded(engine_.queue());
                    auto input=[&](Field f,const Key& k)->View {
                        if (f==W && profile().folded_w) {
                            auto it=reversed_w_.find(k);
                            if (it!=reversed_w_.end()) {
                                const auto& w=it->second;
                                if (s==Stage::Pair11) {
                                    // All terms of this panel read the same W.
                                    adjoint(w,scratch.data());
                                    return {scratch.data(),w.dims};
                                }
                                if (s!=Stage::Close21 && s!=Stage::Close12)
                                    throw std::logic_error("Unexpected adjoint W in Close22");
                                return {expanded.data()+w.offset,w.dims};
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
                        if (packed_cg<T>(engine_.queue(),s,owners_[Coeff],owners_[Green],
                                         output.blocks,output.values.data(),ao_,aux_,period_,limit_,input,target,
                                         profile().padded ? no_stars_ : stars,restored,resident_real)) {
                            profile().packed_cg+=MPI_Wtime()-start;
                            return;
                        }
                    }
#endif
                    GWInterval local{profile().local_work};
                    const auto index=static_cast<std::size_t>(s);
                    if (s==Stage::Pair11 && !partner) {
                        // One sign: batch equal shapes across W keys. No two
                        // GEMMs of one launch may write the same H tile, so a
                        // term goes to the first open batch of its shape that
                        // does not hold its tile yet.
                        const auto capacity=std::min<std::size_t>(limit_,128);
                        struct Batch { std::vector<Term> terms; std::set<Key> outs; };
                        std::map<std::array<std::size_t,5>,std::vector<Batch>> batches;
                        auto launch=[&](Batch& b) {
                            engine_.pair_batch(b.terms,input,target);
                            b.terms.clear(); b.outs.clear();
                        };
                        try {
                            local_terms(s,slice,[&](const Term& t) {
                                const auto& c=t.input[0];
                                const auto& w=t.input[1];
                                auto& open=batches[{aux_.at(c[0]),ao_.at(c[0]),ao_.at(c[1]),
                                                    aux_.at(w[1]),ao_.at(w[1])}];
                                auto b=std::find_if(open.begin(),open.end(),
                                    [&](const Batch& x) { return !x.outs.count(t.out); });
                                if (b==open.end()) b=open.emplace(open.end());
                                b->terms.push_back(t);
                                b->outs.insert(t.out);
                                if (b->terms.size()==capacity) launch(*b);
                            });
                            for (auto& [sig,open]:batches) for (auto& b:open) launch(b);
                            engine_.finish_pairs();
                        } catch (...) {
                            engine_.drain_pairs();
                            throw;
                        }
                        return;
                    }
                    if (s==Stage::Pair11) {
                        const auto capacity=std::min<std::size_t>(limit_,128);
                        std::vector<Term> panel;
                        panel.reserve(capacity);
                        auto flush_pair=[&] {
                            if (panel.empty()) return;
                            T* other_g=nullptr;
                            if (partner) {
                                const auto& k=panel.front().input[1];
                                auto* src=owners_[Green].at(k)==rank_ ? partner : other_g_halo.get();
                                other_g=src->view(k).ptr;
                            }
                            engine_.pair_panel(panel,input,target,other_g,
                                [&](const Key& k){return other_h->view(k);});
                            panel.clear();
                        };
                        auto append=[&](const Term& t) {
                            // At fixed W, different output atoms are disjoint.
                            // Equal AO widths give identical GEMM shapes.
                            if (!panel.empty() && (panel.front().input[1]!=t.input[1] ||
                                ao_.at(panel.front().out[0])!=ao_.at(t.out[0]))) flush_pair();
                            panel.push_back(t);
                            if (panel.size()==capacity) flush_pair();
                        };
                        try {
                            local_terms(s,slice,append);
                            flush_pair();
                            engine_.finish_pairs();
                        } catch (...) {
                            engine_.drain_pairs();
                            throw;
                        }
                        return;
                    }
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
                    std::map<Key,std::vector<const Term*>> groups;
                    // Additional result tiles and mixed auxiliary sizes
                    // share the compact scratch budget with the W halo.
                    const auto capacity=moved ? std::min<std::size_t>(limit_,128) : limit_;
                    std::size_t jobs=0;
                    // The two mixed closures can request several distinct
                    // W tiles. Materialize only the missing ones in this
                    // panel. products() synchronizes before reusing them.
                    auto flush=[&] {
                        if (jobs && profile().folded_w &&
                            (s==Stage::Close21 || s==Stage::Close12)) {
                            std::set<ReverseW*> active;
                            std::size_t words=0;
                            for (const auto& [key,terms]:groups) for (const auto* t:terms) {
                                auto it=reversed_w_.find(t->input[1]);
                                if (it==reversed_w_.end() || !active.insert(&it->second).second) continue;
                                auto& w=it->second;
                                w.offset=words;
                                auto n=std::size_t(count(w.dims));
                                if (n>expanded.max_size()-words) throw std::length_error("GW W panel overflow");
                                words+=n;
                            }
                            if (words>expanded.capacity()) expanded.reset();
                            expanded.resize(words);
                            try {
                                for (const auto* w:active) adjoint(*w,expanded.data()+w->offset);
                                engine_.products(s,groups,jobs,product_input,target);
                            } catch (...) {
                                engine_.drain_pairs();
                                throw;
                            }
                        } else engine_.products(s,groups,jobs,product_input,target);
                        groups.clear(); jobs=0;
                    };
                    auto add=[&](const Term& t) {
                        if (resident_real) {
                            const int ci=s==Stage::Close11 ? 1 : dest==Sigma ? 2 : 0;
                            const int atom=t.input[ci][0];
                            if (!current || *current!=atom) {
                                if (jobs) flush();
                                expand_row(atom,input,row,offsets);
                                current=atom;
                            }
                        }
                        groups[t.out].push_back(&t);
                        if (++jobs==capacity) flush();
                    };
                    auto split=[&](const Term& t) {
                        if (!jobs || s!=Stage::Close22) return false;
                        const auto& prev=*groups.begin()->second.front();
                        return prev.out[0]!=t.out[0] || prev.out[1]!=t.out[1] ||
                               prev.input[0][1]!=t.input[0][1];
                    };
                    auto skip=[&](const Term& t) {
                        return partner && s==Stage::Close22 && !inputs[Coeff]->direct.count(t.input[2]);
                    };
                    if (partner && s==Stage::Close22 && !streaming_[index]) {
                        // Large C terms retain the XW-first order. A single output
                        // can have only a few such images per contracted atom j.
                        // Batch the same j across translations of (A,B), keeping
                        // the ordered j reductions and image order of each output.
                        std::map<int,std::map<Key,std::vector<const Term*>>> by_atom;
                        int a=-1,b=-1;
                        auto submit=[&] {
                            for (auto& [j,outputs]:by_atom) {
                                const auto words=count({ao_.at(a),ao_.at(j),aux_.at(b)});
                                const auto cap=std::clamp<std::size_t>((192u<<20)/sizeof(T)/words,1,capacity);
                                for (const auto& [key,terms]:outputs) {
                                    if (jobs && jobs+terms.size()>cap) flush();
                                    for (auto* t:terms) add(*t);
                                }
                                flush();
                            }
                            by_atom.clear();
                        };
                        local_terms(s,slice,[&](const Term& t) {
                            if (skip(t)) return;
                            if (a!=t.out[0] || b!=t.out[1]) {
                                submit();
                                a=t.out[0]; b=t.out[1];
                            }
                            by_atom[t.input[0][1]][t.out].push_back(&t);
                        });
                        submit();
                        return;
                    }
                    if (streaming_[index]) {
                        std::vector<Term> panel;
                        panel.reserve(capacity);
                        local_terms(s,slice,[&](const Term& t) {
                            if (skip(t)) return;
                            // A C row change can flush jobs inside add() while
                            // earlier terms still occupy the streaming panel.
                            // Never grow it with live pointers in groups.
                            if (panel.size()==capacity || split(t)) { flush(); panel.clear(); }
                            panel.push_back(t); add(panel.back());
                            if (!jobs) panel.clear();
                        });
                        flush();
                    } else if (!partner && s!=Stage::LeftCG && s!=Stage::RightCG) {
                        // Paired closures need add()/flush() below to expand real C
                        // and reconstruct folded W before reading the operands.
                        // Batch the closures by equal operand shapes across
                        // outputs and partners, so the GEMMs of a launch are
                        // uniform: Close22 otherwise runs one short batch per
                        // (output, X partner), the others variable-size batches.
                        // Close21 and Close12 still share X W within a batch.
                        // Each output keeps its terms in traversal order within a batch.
                        struct Batch { std::map<Key,std::vector<const Term*>> groups; std::size_t jobs=0; };
                        std::map<std::vector<std::size_t>,Batch> batches;
                        const auto ops=operands(s);
                        std::vector<std::size_t> shapes;
                        auto launch=[&](Batch& b) {
                            engine_.products(s,b.groups,b.jobs,input,target);
                            b.groups.clear(); b.jobs=0;
                        };
                        local_terms(s,slice,[&](const Term& t) {
                            if (skip(t)) return;
                            shapes.clear();
                            for (int i=0;i<ops.count;++i)
                                for (auto d:shape(ops.field[i],t.input[i],ao_,aux_)) shapes.push_back(d);
                            for (auto d:shape(G,t.out,ao_,aux_)) shapes.push_back(d);
                            auto& b=batches[shapes];
                            b.groups[t.out].push_back(&t);
                            if (++b.jobs==capacity) launch(b);
                        });
                        for (auto& [sig,b]:batches) launch(b);
                    } else {
                        local_terms(s,slice,[&](const Term& t) {
                            if (skip(t)) return;
                            if (split(t)) flush();
                            add(t);
                        });
                        flush();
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
                        if (s==Stage::Pair11 && last && (!keep_w || hit)) {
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
            // A complete row feeds both left closures in their original
            // per-output order. Translation cuts still need separate passes.
            const bool reuse_x=partner && row_policy_ && left_.empty() &&
                               (shared_.size()==1 || row_waves_);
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
                                           remote.get(),other_remote.get(),scratch);
                            if (reuse_x) {
                                transpose_x(*x,*xh,*intermediate,*halo,scratch,true);
                                gpu::sync(engine_.queue());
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
                auto finish_left=[&](const Slice* slice) {
                    close_left(false,slice);
                    intermediate=std::move(second_x);
                    halo=std::move(second_halo);
                    sigma_.swap(other_sigma);
                    close_left(true,slice);
                    sigma_.swap(other_sigma);
                    intermediate.reset();
                    halo.reset();
                };
                for (const auto& slice:shared_) {
                    shared_slice(slice);
                    if (row_waves_) finish_left(&slice);
                }
                if (!close22_.empty()) {
                    return_closure(*remote,*sigma_,verdict);
                    return_closure(*other_remote,*other_sigma,verdict);
                }
                // Large Close21 and Close22 terms can nearly cancel. Close
                // both signs in their original per-output order, releasing
                // both X fields before allocating any right-hand products.
                if (reuse_x && !row_waves_) finish_left(nullptr);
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
            verdict.run([&]{ gpu::sync(engine_.queue()); });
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

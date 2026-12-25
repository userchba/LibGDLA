#pragma once

#include "periodic_chi_products.hpp"
#include <gdla/gdla_config.h>

#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
#include "periodic_chi_copy.hpp"
#include <limits>
#include <optional>

namespace gdla::contractions::periodic_detail {

// With few atoms and many translations, splitting the same partner
// across producer batches repeats closure work. Keep one complete atom
// per exchange if each has enough panels and more than one eligible rank.
// Panel keys, C owners and the arena budget are identical on all peers.
template<class T>
bool chi_whole_atom_batches(const std::vector<ChiHalfPanel<T>>& panels,
                            const std::map<int,std::vector<int>>& producers,
                            std::size_t ranks,std::size_t budget) {
    if (producers.empty() || producers.size()>=ranks) return false;
    std::size_t groups=0;
    for (std::size_t first=0;first<panels.size();) {
        const int atom=panels[first].columns.front().key[0];
        if (producers.at(atom).size()<2) return false;
        std::size_t end=first,words=0;
        while (end<panels.size() && panels[end].columns.front().key[0]==atom) {
            const auto n=chi_panel_words(panels[end++]);
            if (!fits_words(budget,words,n)) return false;
            words+=n;
        }
        if (end-first<ranks) return false;
        ++groups;
        first=end;
    }
    return groups==producers.size();
}

template<class T>
bool ChiDeviceClosures<T>::add_resident_group(const Sites& sites,const std::set<int>& left,
        const std::set<int>& right,const Basis& ao,Cell period,const ChiSignGroup<T>& signs,
        bool stream_y,MPI_Comm shared_x,std::size_t arena_words,
        const std::set<Key>* required_x,const ChiXStars* stars,std::size_t& restored,
        const std::map<int,std::vector<int>>* producers) {
    static_assert(sizeof(T)==4 || sizeof(T)==8 || sizeof(T)==16,"Unsupported chi0 GPU scalar");
    using Layout=typename ChiResidentField<T>::Layout;
    using Panels=std::vector<ChiHalfPanel<T>>;
    const bool share_x=shared_x!=MPI_COMM_NULL;
    int rank=0,ranks=1;
    // The X and Y arenas together hold at most arena_words
    // (LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB, the same on every rank).
    // With streamed Y, every X batch leaves room for the crossed group of one
    // atom pair, the largest Y a batch builds. outputs_ follow the key order,
    // so each pair is one run. The scan allocates nothing, so no rank can
    // fail between the caller's agreement and the collectives below.
    unsigned long long y_reserve=0;
    if (stream_y)
        for (std::size_t i=0;i<outputs_.size();) {
            const auto& pair=*outputs_[i].key;
            unsigned long long words=0;
            for (;i<outputs_.size() && (*outputs_[i].key)[0]==pair[0] && (*outputs_[i].key)[1]==pair[1];++i)
                words+=(unsigned long long)outputs_[i].b->aux*outputs_[i].b->ao*outputs_[i].a->ao;
            y_reserve=std::max(y_reserve,words);
        }
    // Ranks sharing X agree on the largest reserve.
    if (share_x) {
        MPI_Comm_rank(shared_x,&rank);
        MPI_Comm_size(shared_x,&ranks);
        MPI_Allreduce(MPI_IN_PLACE,&y_reserve,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,shared_x);
    }
    // Arena offsets and transport counts are int.
    const std::size_t budget=std::min<std::size_t>(arena_words,INT_MAX);
    struct YGroup {
        Panels panels;
        Layout layout;
        std::vector<Output*> outputs;
    };
    // The outputs of one left atom A on this rank that a batch closes.
    struct Segment {
        std::size_t first=0,last=0;
        std::set<int> partners;  // atoms K of its X_{A,K}; empty means all
    };
    struct XBatch {
        std::vector<Segment> segments;
        Panels panels;
        Layout layout;
        std::vector<int> offsets;
        std::vector<YGroup> crossed;
        std::vector<ChiXJob> rotations;
    };
    std::vector<XBatch> batches;
    // Without streamed Y the crossed half of every right atom, built once.
    YGroup whole_y;
    auto crossed_key=[&](const Key& k) {
        return reversed_key(k,period);
    };
    auto& x=x_field_;
    auto& y=y_field_;
    struct FieldChargeGuard {
        ChiResidentField<T>& xf;
        ChiResidentField<T>& yf;
        ~FieldChargeGuard() {
            xf.release_charge();
            yf.release_charge();
        }
    } field_guard{x,y};
    std::size_t x_peak=0,y_peak=0;
    // Scale GPU half-product panel width up to 1024 when the arena allows at
    // least four panels per window; stay at 256 for small-arena tests.
    auto max_rows_of=[&](const std::set<int>& atoms) {
        std::size_t rows=1;
        for (int atom:atoms) {
            const auto& s=sites.at(atom);
            rows=std::max(rows,std::size_t(s.aux)*s.ao);
        }
        return rows;
    };
    const std::size_t max_y_rows=max_rows_of(right);
    const int gpu_y_width=int(std::clamp<std::size_t>(budget/(4*max_y_rows),256,1024));
    // With streamed Y a batch builds Y only for the outputs whose X_A,B(R)
    // it holds, so each crossed term is formed once.
    auto plan_crossed=[&](XBatch& batch) {
        if (batch.layout.words==0) return true;
        // One group per atom pair (A,B), the unit y_reserve bounds.
        for (const auto& segment:batch.segments) {
            std::map<int,std::vector<Output*>> by_site;
            for (std::size_t i=segment.first;i<segment.last;++i) {
                auto& out=outputs_[i];
                if (batch.layout.offsets.count(*out.key)) by_site[(*out.key)[1]].push_back(&out);
            }
            for (auto& [atom,owned]:by_site) {
                std::set<Key> required;
                for (const auto* out:owned) required.insert(crossed_key(*out->key));
                batch.crossed.push_back({chi_half_panels(sites,signs.first_outer,{atom},ao,period,true,
                                                         &required,false,gpu_y_width),
                                         {},std::move(owned)});
            }
        }
        for (auto& group:batch.crossed) {
            if (!group.layout.append(group.panels,budget-x_peak)) return false;
            y_peak=std::max(y_peak,group.layout.words);
        }
        return true;
    };
    auto append_images=[&](XBatch& batch,const std::vector<Key>& images) {
        // The exchanged prefix contains only GEMM results. Restore
        // the remaining tiles locally into the original arena budget.
        for (const auto& k:images) {
            auto& layout=batch.layout;
            const auto src=layout.offsets.at(*stars->source(k));
            const auto& job=batch.rotations.emplace_back(stars->job(k,src,layout.words));
            layout.offsets.emplace(k,layout.words);
            layout.words+=std::size_t(job.dim[0])*job.dim[1]*job.dim[2];
            if (layout.words>budget) return false;
        }
        return true;
    };
    // When each rank holds the C of only some atoms, the panels of an atom
    // are produced by the ranks holding it (producers). Batches then mix
    // atoms: each takes an equal share from every producer's queue, in panel
    // order and whole partner blocks where they fit, so that all ranks
    // produce in every batch. A batch holds at most the X of the largest
    // atom, as one atom per batch would, so the arena does not grow. Each
    // atom of a batch becomes a segment of the outputs this rank closes.
    auto plan_held=[&](Panels& panels,auto&& panel_words,std::size_t x_budget,int gpu_x_width) {
        const auto n=std::size_t(ranks);
        std::vector<std::vector<std::size_t>> queue(n);
        std::vector<std::size_t> load(n,0);
        for (std::size_t i=0;i<panels.size();++i) {
            const auto p=assign_chi_panel(panels[i],producers,load,panel_words(i));
            queue[p].push_back(i);
        }
        std::map<int,std::pair<std::size_t,std::size_t>> range;
        for (std::size_t i=0;i<outputs_.size();) {
            const int atom=(*outputs_[i].key)[0];
            std::size_t j=i;
            while (j<outputs_.size() && (*outputs_[j].key)[0]==atom) ++j;
            range[atom]={i,j};
            i=j;
        }
        auto block_end=[&](const std::vector<std::size_t>& q,std::size_t at) {
            const auto& k=panels[q[at]].columns.front().key;
            std::size_t end=at;
            while (end<q.size() && panels[q[end]].columns.front().key[0]==k[0] &&
                   panels[q[end]].columns.front().key[1]==k[1]) ++end;
            return end;
        };
        std::map<int,std::size_t> atom_words;
        for (std::size_t i=0;i<panels.size();++i) atom_words[panels[i].columns.front().key[0]]+=panel_words(i);
        std::size_t cap=0;
        for (const auto& [atom,words]:atom_words) cap=std::max(cap,words);
        cap=std::min(cap,x_budget);
        const std::size_t share=cap/n;
        std::vector<std::size_t> next(n,0);
        for (;;) {
            std::vector<std::vector<std::size_t>> taken(n);
            std::vector<std::size_t> mine(n,0);
            std::size_t words=0;
            auto take=[&](std::size_t p,std::size_t i) {
                taken[p].push_back(queue[p][i]);
                mine[p]+=panel_words(queue[p][i]);
                words+=panel_words(queue[p][i]);
            };
            // A producer whose next panel exceeds its share takes that panel
            // first, so that it is not starved. The batch stays within the cap,
            // except that a first panel may exceed it (not the arena) and then
            // fills the batch alone.
            for (std::size_t p=0;p<n;++p) {
                if (next[p]==queue[p].size()) continue;
                const auto w=panel_words(queue[p][next[p]]);
                if (w>share && (words==0 ? w<=x_budget : words+w<=cap)) take(p,next[p]++);
            }
            for (std::size_t p=0;p<n;++p) {
                const auto& q=queue[p];
                while (next[p]<q.size()) {
                    const auto end=block_end(q,next[p]);
                    std::size_t block=0;
                    for (auto i=next[p];i<end;++i) block+=panel_words(q[i]);
                    if (mine[p]+block<=share && words+block<=cap) {
                        while (next[p]<end) take(p,next[p]++);
                        continue;
                    }
                    // A block larger than the share is cut between its panels.
                    while (next[p]<end && mine[p]+panel_words(q[next[p]])<=share &&
                           words+panel_words(q[next[p]])<=cap) take(p,next[p]++);
                    break;
                }
            }
            if (words==0) {
                for (std::size_t p=0;p<n;++p)
                    if (next[p]<queue[p].size()) return false;  // a panel exceeds the arena
                return true;
            }
            auto& batch=batches.emplace_back();
            std::map<int,std::set<int>> partners;
            for (const auto& ids:taken)
                for (const auto i:ids)
                    for (const auto& col:panels[i].columns) partners[col.key[0]].insert(col.key[1]);
            for (auto& [atom,atoms]:partners) {
                const auto it=range.find(atom);
                if (it!=range.end()) batch.segments.push_back({it->second.first,it->second.second,std::move(atoms)});
            }
            // Compact only after choosing the batch. A representative may
            // belong to another producer, but must be in this exchange.
            std::vector<Key> images;
            std::vector<Panels> sources;
            if (stars) {
                Panels full;
                for (const auto& ids:taken)
                    for (const auto i:ids) full.push_back(std::move(panels[i]));
                auto direct=chi_x_sources(full,0,full.size(),ao,*stars,images,gpu_x_width);
                sources.resize(n);
                std::fill(mine.begin(),mine.end(),0);
                for (auto& panel:direct) {
                    const auto p=assign_chi_panel(panel,producers,mine,chi_panel_words(panel));
                    sources[p].push_back(std::move(panel));
                }
            }
            batch.offsets.push_back(0);
            for (std::size_t p=0;p<n;++p) {
                Panels owned;
                if (stars) owned=std::move(sources[p]);
                else for (const auto i:taken[p]) owned.push_back(std::move(panels[i]));
                if (!batch.layout.append(owned,budget)) return false;
                batch.offsets.push_back(int(batch.layout.words));
                if (int(p)==rank) batch.panels=std::move(owned);
            }
            if (!append_images(batch,images)) return false;
            x_peak=std::max(x_peak,batch.layout.words);
        }
    };
    auto plan_half=[&] {
        // Without streamed Y every X batch leaves room for the whole Y.
        if (!stream_y) {
            whole_y.panels=chi_half_panels(sites,signs.first_outer,right,ao,period,true,
                                           nullptr,false,gpu_y_width);
            if (!whole_y.layout.append(whole_y.panels,budget)) return false;
            y_peak=whole_y.layout.words;
        }
        const std::size_t reserve=stream_y ? std::size_t(y_reserve) : y_peak;
        const std::size_t x_budget=budget>reserve ? budget-reserve : 0;
        const std::size_t max_x_rows=max_rows_of(left);
        const int gpu_x_width=int(std::clamp<std::size_t>(x_budget/(4*max_x_rows),256,1024));
        auto panels=chi_half_panels(sites,signs.first_inner,left,ao,period,false,
                                    required_x,true,gpu_x_width);
        // Both closures only read X for their output's left atom, so the
        // arena is recycled by atom. With shared X each batch plans its
        // producers before exchange; without it this rank produces
        // every panel. An atom whose X exceeds the arena runs in
        // consecutive panel ranges. Ranges end where the partner atom K
        // changes: the closure walks an output's neighbours in (J,T')
        // order, so a batch holding whole partner blocks feeds every
        // output whole runs of neighbours. Only a partner block larger
        // than the arena is cut by panels; its V=R+T' ranges then leave
        // some reduction slices partly empty.
        std::size_t panel=0,output=0;
        auto panel_words=[&](std::size_t i) {
            return chi_panel_words(panels[i]);
        };
        if (producers && (stars || required_x ||
            !chi_whole_atom_batches(panels,*producers,ranks,x_budget))) {
            if (!plan_held(panels,panel_words,x_budget,gpu_x_width)) return false;
        } else for (int atom:left) {
            const std::size_t first=output;
            while (output<outputs_.size() && (*outputs_[output].key)[0]==atom) ++output;
            const std::size_t begin=panel;
            while (panel<panels.size() && panels[panel].columns.front().key[0]==atom) ++panel;
            for (std::size_t lo=begin;lo<panel || lo==begin;) {
                const auto hi=chi_x_window_end(lo,panel,x_budget,
                    [&](auto i) { return panels[i].columns.front().key[1]; },panel_words);
                auto& batch=batches.emplace_back();
                auto& segment=batch.segments.emplace_back();
                segment.first=first;
                segment.last=output;
                for (std::size_t i=lo;i<hi;++i)
                    for (const auto& col:panels[i].columns) segment.partners.insert(col.key[1]);
                std::vector<Panels> owned(ranks);
                std::vector<Key> images;
                auto assign=[&](Panels& src,std::size_t begin,std::size_t end) {
                    assign_chi_window(src,begin,end,ranks,producers,ChiWindow::Atom,lo,
                                      [&](auto i,auto r) { owned[r].push_back(std::move(src[i])); });
                };
                if (stars) {
                    auto direct=chi_x_sources(panels,lo,hi,ao,*stars,images,gpu_x_width);
                    assign(direct,0,direct.size());
                } else assign(panels,lo,hi);
                batch.offsets.push_back(0);
                for (const auto& producer:owned) {
                    if (!batch.layout.append(producer,budget)) return false;
                    batch.offsets.push_back(int(batch.layout.words));
                }
                if (!append_images(batch,images)) return false;
                batch.panels=std::move(owned[rank]);
                x_peak=std::max(x_peak,batch.layout.words);
                if (hi==lo) break;
                lo=hi;
            }
        }
        // Check both reusable arenas before updating any output for this sign.
        if (!stream_y) return x_peak<=budget-y_peak;
        for (auto& batch:batches)
            if (!plan_crossed(batch)) return false;
        return true;
    };
    Verdict exchange(shared_x);
    if (share_x) {
        int fits=0;
        exchange.run([&] { fits=plan_half(); });
        exchange.agree();
        MPI_Allreduce(MPI_IN_PLACE,&fits,1,MPI_INT,MPI_MIN,shared_x);
        if (!fits) return false;
    } else if (!plan_half()) return false;
    auto allocate_half=[&] {
        x.allocate(x_peak);
        y.allocate(y_peak);
    };
    if (share_x) {
        exchange.run(allocate_half);
        exchange.agree();
    } else {
        allocate_half();
    }

    // The right layout (partner AO, AO, aux) makes each slice contiguous.
    // Cached per (atom, version) up to 512 MiB; transpose only on a cache miss.
    auto right_of=[&](const ChiSite<T>& b) {
        const std::size_t row=std::size_t(b.ao)*b.width;
        const auto words=std::size_t(b.aux)*row;
        const auto key=b.coeff_key();
        const T* host_left=b.left.empty() ? nullptr : b.left.data();
        // The buffer counts complex words even when the payload is real.
        auto [target,fill]=blas_.right_slot(key,blas_.real_c ? (words+1)/2 : words);
        if (!fill) return target;
        // The right C of a real site uses one scalar per coefficient.
        if (blas_.real_c) {
            const auto aux=std::size_t(b.aux);
            const double* r=blas_.real_left(key,host_left,aux*row);
            pending_=true;
            auto* packed=reinterpret_cast<double*>(target);
            transposes_.clear();
            for (std::size_t u=0;u<aux;++u)
                transposes_.add({r+u*row,packed+u,{std::size_t(b.width),1,1},
                                 {aux,std::size_t(b.ao)*aux,1},{b.ao,b.width,1}});
            transposes_.launch(sizeof(double));
            return target;
        }
        const T* left=blas_.resident_left(key,host_left,std::size_t(b.aux)*row);
        pending_=true;
        transposes_.clear();
        const auto aux=std::size_t(b.aux);
        for (std::size_t u=0;u<aux;++u)
            transposes_.add({left+u*row,target+u,{std::size_t(b.width),1,1},
                             {aux,std::size_t(b.ao)*aux,1},{b.ao,b.width,1}});
        transposes_.launch(sizeof(T));
        return target;
    };

    // Upload each sign's G tiles once via pinned DMA; both half-product
    // packing and direct closures read straight from device G.
    std::map<Key,std::size_t> pos_g_offsets,neg_g_offsets;
    auto upload_g_tiles=[&](const ChiTiles<T>& g,ddla::vector<T>& dev_buf,
                            std::map<Key,std::size_t>& offsets) {
        offsets.clear();
        struct Item { const T* src; std::size_t off; int n; };
        std::vector<Item> items;
        items.reserve(g.size());
        std::size_t total=0,largest=0;
        for (const auto& [k,t]:g) {
            const int n=count(t.shape);
            offsets.emplace(k,total);
            items.push_back({t.ptr(),total,n});
            total+=std::size_t(n);
            largest=std::max(largest,std::size_t(n));
        }
        if (total>dev_buf.capacity()) {
            if (pending_) sync();
            if (dev_buf.capacity()) dev_buf.reset();
        }
        dev_buf.resize(total);
        if (!total) return;
        const std::size_t chunk_cap=std::min(total,std::max<std::size_t>((64u<<20)/sizeof(T),largest));
        host_g_stage_.resize(chunk_cap);
        for (std::size_t pos=0;pos<items.size();) {
            const std::size_t base_off=items[pos].off;
            std::size_t end=pos,words=0;
            while (end<items.size() && (end==pos || words+std::size_t(items[end].n)<=chunk_cap)) {
                words+=std::size_t(items[end].n);
                ++end;
            }
            const std::size_t cnt=end-pos;
            parallel_tiles(cnt,[&](std::size_t i) {
                const auto& it=items[pos+i];
                std::copy_n(it.src,it.n,host_g_stage_.data()+(it.off-base_off));
            });
            pending_=true;
            gpu::upload(words,host_g_stage_.data(),dev_buf.data()+base_off,queue_);
            sync();
            pos=end;
        }
    };
    auto upload_both_g=[&] {
        upload_g_tiles(signs.first_inner,dev_pos_g_,pos_g_offsets);
        upload_g_tiles(signs.first_outer,dev_neg_g_,neg_g_offsets);
    };
    if (share_x) {
        exchange.run(upload_both_g);
        exchange.agree();
    } else {
        upload_both_g();
    }

    std::vector<T*> g_ptrs;
    std::vector<std::size_t> active;
    struct Crossed { Output* out; T* left; T* right; };
    std::vector<Crossed> crossed;

    // Pack each half-product G panel on the device from resident G tiles and
    // scatter the GEMM output into X or Y asynchronously without per-panel sync.
    auto build_half=[&](ChiResidentField<T>& field,const Layout& layout,const Panels& panels,
                        const ddla::vector<T>& dev_g,const std::map<Key,std::size_t>& g_offsets,
                        bool reverse) {
        if (panels.empty()) return;
        std::size_t max_nb=0,max_nc=0;
        for (const auto& task:panels) {
            const auto& a=*task.site;
            const auto rows=std::size_t(count({std::size_t(a.aux),std::size_t(a.ao)}));
            max_nb=std::max(max_nb,std::size_t(a.width)*task.width);
            max_nc=std::max(max_nc,rows*task.width);
        }
        blas_.reserve_half_scratch(max_nb,max_nc);
        for (const auto& task:panels) {
            const auto& a=*task.site;
            const std::size_t p=a.ao,n=task.width;
            const auto rows=count({std::size_t(a.aux),p});
            const std::size_t nb=std::size_t(a.width)*n;
            T* panel_dev=blas_.half_right_buffer(nb);
            pack_copies_.clear();
            bool any_missing=false;
            for (const auto& e:a.neighbors) {
                for (const auto& col:task.columns) {
                    const auto delta=reverse ? displacement(cell(e.key),{},cell(col.key),period)
                                             : displacement(cell(col.key),{},cell(e.key),period);
                    const auto k=reverse ? key(col.key[1],e.key[1],delta)
                                         : key(e.key[1],col.key[1],delta);
                    const auto g_it=g_offsets.find(k);
                    if (g_it==g_offsets.end()) {
                        any_missing=true;
                        continue;
                    }
                    const T* src=dev_g.data()+g_it->second;
                    T* dst=panel_dev+std::size_t(e.offset)*n+col.offset;
                    if (reverse)
                        pack_copies_.add({src,dst,{0,1,std::size_t(e.width)},{0,n,1},{1,e.width,col.width}});
                    else
                        pack_copies_.add({src,dst,{0,std::size_t(col.width),1},{0,n,1},{1,e.width,col.width}});
                }
            }
            pending_=true;
            if (any_missing && nb)
                ddla::DDLA_CHECK(ddla::ddlaMemset(queue_,panel_dev,0,gpu::bytes<T>(nb)));
            pack_copies_.launch(sizeof(T));
            const T* raw=blas_.half_gemm_device(rows,task.width,a.width,a.coeff_key(),
                                                a.left.empty() ? nullptr : a.left.data());
            copies_.clear();
            for (const auto& col:task.columns) {
                const std::size_t j=col.width;
                // X tiles are (u,j,p) and Y tiles are (u,p,j).
                copies_.add({raw+col.offset,field.at(layout,col.key),{p*n,1,n},
                             {p*j,reverse?1:p,reverse?j:1},{a.aux,col.width,a.ao}});
            }
            copies_.launch(sizeof(T));
        }
    };

    PeriodicCCL* const pccl=blas_.periodic_ccl();
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
    const bool ddla_ccl=!pccl && ddla::ddlaGetCommunication(queue_)==ddla::DdlaCommunication::CCL;
#else
    constexpr bool ddla_ccl=false;
#endif
    const bool ccl=(pccl!=nullptr) || ddla_ccl;
    std::vector<PeriodicCCLBroadcast> ccl_bcasts;
    auto exchange_batch=[&](const XBatch& batch) {
        if (pccl) {
            ccl_bcasts.clear();
            for (int producer=0; producer<ranks; ++producer) {
                const int offset=batch.offsets[producer];
                const int count=batch.offsets[producer+1]-offset;
                if (count) ccl_bcasts.push_back({x.data()+offset,gpu::bytes<T>(count),producer});
            }
            if (!ccl_bcasts.empty()) {
                pending_=true;
                broadcast_periodic_ccl(pccl,ddla::ddlaGetStream(queue_),
                                       ccl_bcasts.data(),ccl_bcasts.size());
            }
            shared_x_transport_="ccl";
            return;
        }
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
        if (ddla_ccl) {
            // Each producer already owns a contiguous segment with agreed offsets.
            for (int producer=0; producer<ranks; ++producer) {
                const int offset=batch.offsets[producer];
                const int count=batch.offsets[producer+1]-offset;
                if (count) {
                    pending_=true;
                    ddla::DDLA_CHECK(ddla::ddlaBroadcast(queue_,ddla::DdlaCommScope::Grid,
                        x.data()+offset,gpu::bytes<T>(count),producer));
                }
            }
            shared_x_transport_="ccl";
            return;
        }
#endif
        const int next=(rank+1)%ranks,prev=(rank+ranks-1)%ranks;
        bool exchanged=true;
        for (int step=0;step<ranks-1;++step) {
            const int from=(rank+ranks-step)%ranks;
            const int to=(from+ranks-1)%ranks;
            const auto send_count=batch.offsets[from+1]-batch.offsets[from];
            const auto recv_count=batch.offsets[to+1]-batch.offsets[to];
            const int status=MPI_Sendrecv(x.data()+(send_count?batch.offsets[from]:0),send_count,
                                          datatype<T>(),next,0,
                                          x.data()+(recv_count?batch.offsets[to]:0),recv_count,
                                          datatype<T>(),prev,0,shared_x,MPI_STATUS_IGNORE);
            exchanged=exchanged && status==MPI_SUCCESS;
        }
        require(shared_x,exchanged,"Periodic chi0 X exchange failed");
        shared_x_transport_="gpu-aware-mpi";
    };
    auto bind_direct=[&](ddla::vector<T>& dev_outer_g,const std::map<Key,std::size_t>& outer_offsets) {
        g_ptrs.resize(outputs_.size());
        for (std::size_t i=0;i<outputs_.size();++i) {
            const auto g=outer_offsets.find(*outputs_[i].key);
            g_ptrs[i]=g==outer_offsets.end() ? nullptr : dev_outer_g.data()+g->second;
        }
    };
    auto close_batch=[&](const XBatch& batch,ddla::vector<T>& dev_outer_g,
                         const std::map<Key,std::size_t>& outer_offsets) {
        if (!batch.rotations.empty()) {
            auto upload=[&](const auto& host,auto& device) {
                if (host.size()>device.capacity()) {
                    if (pending_) sync();
                    if (device.capacity()) device.reset();
                }
                device.resize(host.size());
                pending_=true;
                gpu::upload(host.size(),host.data(),device.data(),queue_);
            };
            if (uploaded_stars_!=stars) {
                upload(stars->rows(),rows_);
                upload(stars->entries(),entries_);
                uploaded_stars_=stars;
            }
            upload(batch.rotations,jobs_);
            restore_chi_x(ddla::ddlaGetStream(queue_),x.data(),jobs_.data(),batch.rotations.size(),
                          rows_.data(),entries_.data(),!std::is_same_v<T,double>);
            sync();
            restored+=batch.rotations.size();
        }
        // One pair has fixed dimensions. Close disjoint R outputs together and
        // process the reduction slices in order so beta=1 updates never race.
        std::optional<ChiTimer> timer(std::in_place,ChiPhase::Close);
        // The pair runs of every segment, by right atom B, so that a batch of
        // several left atoms transposes the right layout of each B once.
        struct PairRun { std::size_t first,last; const Segment* segment; };
        std::vector<PairRun> runs;
        for (const auto& segment:batch.segments)
            for (std::size_t first=segment.first;first<segment.last;) {
                std::size_t last=first+1;
                while (last<segment.last && outputs_[last].a==outputs_[first].a &&
                       outputs_[last].b==outputs_[first].b) ++last;
                runs.push_back({first,last,&segment});
                first=last;
            }
        // Start with right panels already resident in the multi-atom cache.
        // Runs write disjoint outputs. Keep every output's slice order.
        auto order=[&](const PairRun& run) {
            const auto& out=outputs_[run.first];
            return std::make_tuple(!blas_.has_right(out.b->coeff_key()),(*out.key)[1],run.first);
        };
        std::sort(runs.begin(),runs.end(),[&](const PairRun& a,const PairRun& b) {
            return order(a)<order(b);
        });
        for (const auto& run:runs) {
            const std::size_t first=run.first,last=run.last;
            const auto& segment=*run.segment;
            const auto& a=*outputs_[first].a;
            const auto& b=*outputs_[first].b;
            const std::size_t scratch_per_column=std::size_t(a.aux)*(std::size_t(a.ao)+b.ao);
            const int slice=int(std::clamp(scratch_limit/scratch_per_column/4,std::size_t(1),std::size_t(512)));
            // Neighbours (J,T') of B read X_{A,J}. Both are ordered by J, so
            // the partners of this batch own one column range of B; slicing
            // from its start keeps every slice within the batch.
            int cols_lo=0,cols_hi=b.width;
            if (!segment.partners.empty()) {
                cols_lo=b.width;
                cols_hi=0;
                for (const auto& e:b.neighbors)
                    if (segment.partners.count(e.key[1])) {
                        cols_lo=std::min(cols_lo,e.offset);
                        cols_hi=std::max(cols_hi,e.offset+e.width);
                    }
            }
            T* const coefficients=cols_lo<cols_hi ? right_of(b) : nullptr;
            // Split each complex row into two real rows only while
            // accumulating the direct slices of this pair. Outputs in
            // a run are contiguous. Preserve both components from earlier
            // signs and X batches, then reinterleave before crossed terms.
            auto reorder=[&](bool unpack) {
                if (!blas_.real_c || !coefficients) return;
                const auto n=std::size_t(b.aux),words=n*a.aux;
                const auto step=std::clamp((scratch_limit/2)/words,std::size_t(1),batch_limit);
                for (std::size_t pos=first;pos<last;) {
                    const auto len=std::min(step,last-pos);
                    if (len*words>tmp_.capacity()) {
                        if (pending_) sync();
                        if (tmp_.capacity()) tmp_.reset();
                    }
                    tmp_.resize(len*words);
                    scratch_charge_.set(ChiBuffer::DeviceScratch,(left_.capacity()+tmp_.capacity())*sizeof(T));
                    split_.clear();
                    for (std::size_t i=0;i<len;++i) {
                        auto* from=output_.data()+outputs_[pos+i].offset;
                        auto* to=tmp_.data()+i*words;
                        split_.add({from,to,{2*n,unpack?n:1,unpack?1u:2u},
                                    {2*n,unpack?1:n,unpack?2u:1u},{a.aux,2,b.aux}});
                    }
                    pending_=true;
                    split_.launch(sizeof(double));
                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue_,output_.data()+outputs_[pos].offset,
                                                       tmp_.data(),gpu::bytes<T>(len*words)));
                    pos+=len;
                }
            };
            reorder(false);
            auto neighbor=b.neighbors.begin();
            for (int lo=cols_lo;lo<cols_hi;) {
                const int width=std::min(slice,cols_hi-lo);
                const int hi=lo+width;
                while (neighbor!=b.neighbors.end() && neighbor->offset+neighbor->width<=lo) ++neighbor;
                auto end=neighbor;
                while (end!=b.neighbors.end() && end->offset<hi) ++end;
                const int rows=count({std::size_t(a.aux),std::size_t(width)});
                const int k=count({std::size_t(width),std::size_t(b.ao)});
                const auto left_words=std::size_t(rows)*a.ao,tmp_words=std::size_t(rows)*b.ao;
                const auto work_words=blas_.real_c ? std::max(left_words,tmp_words) : left_words;
                const auto capacity=std::clamp(scratch_limit/(work_words+tmp_words),
                                               std::size_t(1),batch_limit);
                for (std::size_t begin=first;begin<last;) {
                    const auto n=std::min(capacity,last-begin);
                    if (n*work_words>left_.capacity() || n*tmp_words>tmp_.capacity()) {
                        if (pending_) sync();
                        if (n*work_words>left_.capacity() && left_.capacity()) left_.reset();
                        if (n*tmp_words>tmp_.capacity() && tmp_.capacity()) tmp_.reset();
                    }
                    left_.resize(n*work_words);
                    tmp_.resize(n*tmp_words);
                    scratch_charge_.set(ChiBuffer::DeviceScratch,(left_.capacity()+tmp_.capacity())*sizeof(T));
                    copies_.clear();
                    active.clear();
                    for (std::size_t i=begin;i<begin+n;++i) {
                        auto& out=outputs_[i];
                        if (!g_ptrs[i]) continue;
                        const auto& key_out=*out.key;
                        T* target=left_.data()+active.size()*left_words;
                        const auto start=copies_.size();
                        bool present=false;
                        for (auto it=neighbor;it!=end;++it) {
                            const auto& e=*it;
                            const int from=std::max(lo,e.offset),to=std::min(hi,e.offset+e.width);
                            const auto r=displacement(cell(key_out),cell(e.key),{},period);
                            const T* p=x.find(batch.layout,key(key_out[0],e.key[1],r));
                            if (p) {
                                present=true;
                                p+=std::size_t(from-e.offset)*a.ao;
                            }
                            const std::size_t ao_a=a.ao;
                            copies_.add({p,target+std::size_t(from-lo)*ao_a,{e.width*ao_a,ao_a,1},
                                         {width*ao_a,ao_a,1},{a.aux,to-from,a.ao}});
                        }
                        if (present) active.push_back(i);
                        else copies_.discard_from(start);
                    }
                    if (!active.empty()) {
                        pending_=true;
                        copies_.launch(sizeof(T));
                        auto& fslot=acquire_first();
                        fslot.gemm.prepare(active.size());
                        if (blas_.real_c) split_.clear();
                        for (std::size_t j=0;j<active.size();++j) {
                            const auto i=active[j];
                            auto& out=outputs_[i];
                            auto* tmp=tmp_.data()+j*tmp_words;
                            fslot.gemm.add(rows,b.ao,a.ao,left_.data()+j*left_words,g_ptrs[i],tmp);
                            if (blas_.real_c) {
                                // Reuse the X staging area once the ordered
                                // stream has finished all reads by first_.
                                auto* packed=reinterpret_cast<double*>(left_.data()+j*tmp_words);
                                const auto row=std::size_t(k);
                                split_.add({tmp,packed,{2*row,1,2},{2*row,row,1},{a.aux,2,k}});
                            }
                            out.present=true;
                        }
                        fslot.gemm.launch();
                        fslot.record();
                        if (blas_.real_c) split_.launch(sizeof(double));
                        // Fuse the second contraction across contiguous runs of
                        // active outputs into one large GEMM reading C_right once.
                        const auto offset=std::size_t(lo)*b.ao*b.aux;
                        const int row_mult=blas_.real_c ? count({2,std::size_t(a.aux)}) : a.aux;
                        const std::size_t max_run=std::max<std::size_t>(1,std::size_t(INT_MAX/row_mult));
                        for (std::size_t r0=0;r0<active.size();) {
                            std::size_t r1=r0+1;
                            while (r1<active.size() && r1-r0<max_run &&
                                   active[r1]==active[r1-1]+1) ++r1;
                            const int m_fused=int(r1-r0)*row_mult;
                            if (blas_.real_c) {
                                const double* c=reinterpret_cast<const double*>(coefficients)+offset;
                                const double* a_mat=reinterpret_cast<const double*>(left_.data()+r0*tmp_words);
                                double* dst=reinterpret_cast<double*>(output_.data()+outputs_[active[r0]].offset);
                                ddla::gemm(queue_,'N','N',b.aux,m_fused,k,1.,c,b.aux,a_mat,k,1.,dst,b.aux);
                            } else {
                                const T* c=coefficients+offset;
                                const T* a_mat=tmp_.data()+r0*tmp_words;
                                T* dst=output_.data()+outputs_[active[r0]].offset;
                                ddla::gemm(queue_,'N','N',b.aux,m_fused,k,T(1),c,b.aux,a_mat,k,T(1),dst,b.aux);
                            }
                            r0=r1;
                        }
                    }
                    begin+=n;
                }
                lo=hi;
            }
            reorder(true);
        }

        timer.reset();
        // Closes the crossed term of each output whose X_A,B(R) is in this batch.
        auto close_crossed=[&](const Layout& layout,auto&& outputs) {
            ChiTimer close(ChiPhase::Close);
            crossed.clear();
            for (auto* out:outputs) {
                auto* l=x.find(batch.layout,*out->key);
                auto* r=y.find(layout,crossed_key(*out->key));
                if (l && r) crossed.push_back({out,l,r});
            }
            for (std::size_t begin=0;begin<crossed.size();) {
                const auto n=std::min(batch_limit,crossed.size()-begin);
                auto& fslot=acquire_first();
                fslot.gemm.prepare(n,false,true);
                for (std::size_t i=begin;i<begin+n;++i) {
                    const auto& c=crossed[i];
                    auto& out=*c.out;
                    const int k=count({std::size_t(out.a->ao),std::size_t(out.b->ao)});
                    fslot.gemm.add(out.a->aux,out.b->aux,k,c.left,c.right,output_.data()+out.offset);
                    out.present=true;
                }
                pending_=true;
                fslot.gemm.launch(T(1));
                fslot.record();
                begin+=n;
            }
        };
        for (const auto& group:batch.crossed) {
            {
                ChiTimer build(ChiPhase::YBuild);
                build_half(y,group.layout,group.panels,dev_outer_g,outer_offsets,true);
            }
            close_crossed(group.layout,group.outputs);
        }
        if (!stream_y) {
            std::vector<Output*> owned;
            for (const auto& segment:batch.segments)
                for (std::size_t i=segment.first;i<segment.last;++i) owned.push_back(&outputs_[i]);
            close_crossed(whole_y.layout,owned);
        }
    };
    auto execute_sign=[&](ddla::vector<T>& dev_inner_g,const std::map<Key,std::size_t>& inner_offsets,
                          ddla::vector<T>& dev_outer_g,const std::map<Key,std::size_t>& outer_offsets) {
        if (share_x) {
            exchange.run([&] { bind_direct(dev_outer_g,outer_offsets); });
            for (const auto& batch:batches) {
                if (batch.layout.words==0) continue;
                // Synchronize producers before GPU-aware MPI reads X. For CCL
                // on the same stream, the stream orders X production before
                // broadcast; only sync for accurate ledger timing if recording.
                exchange.run([&] {
                    ChiTimer timer(ChiPhase::XProduce);
                    build_half(x,batch.layout,batch.panels,dev_inner_g,inner_offsets,false);
                    if (!ccl || ChiMemoryLedger::instance().recording()) sync();
                });
                exchange.agree();
                {
                    ChiTimer timer(ChiPhase::XExchange);
                    exchange_batch(batch);
                    if (ccl && ChiMemoryLedger::instance().recording()) exchange.run([&] { sync(); });
                }
                exchange.run([&] { close_batch(batch,dev_outer_g,outer_offsets); });
            }
            // Agree on any asynchronous error before starting the next sign's exchange.
            exchange.run([&] { if (pending_) sync(); });
            exchange.agree();
        } else {
            bind_direct(dev_outer_g,outer_offsets);
            if (!stream_y) {
                ChiTimer timer(ChiPhase::YBuild);
                build_half(y,whole_y.layout,whole_y.panels,dev_outer_g,outer_offsets,true);
            }
            for (const auto& batch:batches) {
                if (batch.layout.words==0) continue;
                {
                    ChiTimer timer(ChiPhase::XProduce);
                    build_half(x,batch.layout,batch.panels,dev_inner_g,inner_offsets,false);
                }
                close_batch(batch,dev_outer_g,outer_offsets);
            }
            if (pending_) sync();
        }
    };
    try {
        for (int i=0;i<signs.size();++i) {
            if (i==0) execute_sign(dev_pos_g_,pos_g_offsets,dev_neg_g_,neg_g_offsets);
            else execute_sign(dev_neg_g_,neg_g_offsets,dev_pos_g_,pos_g_offsets);
        }
    } catch (...) {
        // Both the host inputs and temporary device views are local here.
        if (pending_) (void)ddla::ddlaSynchronize(queue_);
        pending_=false;
        for (auto& s:first_) s.in_flight=false;
        first_cur_=0;
        copies_.mark_synced();
        pack_copies_.mark_synced();
        transposes_.mark_synced();
        split_.mark_synced();
        throw;
    }
    return true;
}

} // namespace gdla::contractions::periodic_detail
#endif

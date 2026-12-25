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

class ChiCopyBatch {
    gpu::Queue queue_;
    std::vector<ChiCopy> host_;
    ddla::vector<ChiCopy> device_;
    std::size_t largest_=0;
public:
    explicit ChiCopyBatch(gpu::Queue queue) : queue_(queue),device_(queue) {}
    void clear() { host_.clear(); largest_=0; }
    std::size_t size() const { return host_.size(); }
    void discard_from(std::size_t start) { host_.resize(start); }
    void add(ChiCopy copy) {
        largest_=std::max(largest_,std::size_t(copy.extent[0])*copy.extent[1]*copy.extent[2]);
        host_.push_back(copy);
    }
    void launch(int scalar_bytes) {
        device_.resize(host_.size());
        gpu::upload(host_.size(),host_.data(),device_.data(),queue_);
        copy_chi_tiles(ddla::ddlaGetStream(queue_),device_.data(),host_.size(),largest_,scalar_bytes);
    }
};

template<class T>
class ChiResidentField {
    ddla::vector<T> data_;
    ChiCharge charge_;
public:
    struct Layout {
        std::map<Key,std::size_t> offsets;
        std::size_t words=0;

        bool append(const std::vector<ChiHalfPanel<T>>& panels,std::size_t budget) {
            for (const auto& panel:panels) {
                const auto rows=count({std::size_t(panel.site->aux),std::size_t(panel.site->ao)});
                for (const auto& col:panel.columns) {
                    const auto size=std::size_t(rows)*col.width;
                    if (!fits_words(budget,words,size)) return false;
                    offsets.emplace(col.key,words);
                    words+=size;
                }
            }
            return true;
        }
    };

    ChiResidentField(gpu::Queue queue,ChiBuffer kind) : data_(queue),charge_(kind,0) {}
    void allocate(std::size_t words) { data_.resize(words); charge_.set(words*sizeof(T)); }
    T* data() { return data_.data(); }
    T* find(const Layout& layout,const Key& key) {
        const auto it=layout.offsets.find(key);
        return it==layout.offsets.end() ? nullptr : data_.data()+it->second;
    }
    T* at(const Layout& layout,const Key& key) { return data_.data()+layout.offsets.at(key); }
};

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
    ChiResidentField<T> x(queue_,ChiBuffer::DeviceX),y(queue_,ChiBuffer::DeviceY);
    std::size_t x_peak=0,y_peak=0;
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
                batch.crossed.push_back({chi_half_panels(sites,signs.first_outer,{atom},ao,period,true,&required),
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
    auto plan_held=[&](Panels& panels,auto&& panel_words,std::size_t x_budget) {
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
                auto direct=chi_x_sources(full,0,full.size(),ao,*stars,images);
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
        auto panels=chi_half_panels(sites,signs.first_inner,left,ao,period,false,required_x,true);
        // Without streamed Y every X batch leaves room for the whole Y.
        if (!stream_y) {
            whole_y.panels=chi_half_panels(sites,signs.first_outer,right,ao,period,true);
            if (!whole_y.layout.append(whole_y.panels,budget)) return false;
            y_peak=whole_y.layout.words;
        }
        const std::size_t reserve=stream_y ? std::size_t(y_reserve) : y_peak;
        const std::size_t x_budget=budget>reserve ? budget-reserve : 0;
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
            if (!plan_held(panels,panel_words,x_budget)) return false;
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
                    auto direct=chi_x_sources(panels,lo,hi,ao,*stars,images);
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

    ChiCopyBatch copies(queue_),transposes(queue_),split(queue_);
    BatchGemm<double> close_real(queue_);
    // The right layout (partner AO, AO, aux) makes each slice contiguous.
    // Transpose the resident left panel only when the closing site changes.
    auto right_of=[&](const ChiSite<T>& b) {
        const std::size_t row=std::size_t(b.ao)*b.width;
        const auto words=std::size_t(b.aux)*row;
        // The buffer counts complex words even when the payload is real.
        auto [target,fill]=blas_.right_slot(b.left.data(),blas_.real_c ? (words+1)/2 : words);
        if (!fill) return target;
        // The right C of a real site uses one scalar per coefficient.
        if (blas_.real_c) {
            const auto aux=std::size_t(b.aux);
            const double* r=blas_.real_left(b.left.data(),aux*row);
            pending_=true;
            auto* packed=reinterpret_cast<double*>(target);
            transposes.clear();
            for (std::size_t u=0;u<aux;++u)
                transposes.add({r+u*row,packed+u,{std::size_t(b.width),1,1},
                                {aux,std::size_t(b.ao)*aux,1},{b.ao,b.width,1}});
            transposes.launch(sizeof(double));
            sync();
            return target;
        }
        const T* left=blas_.resident_left(b.left.data(),std::size_t(b.aux)*row);
        pending_=true;
        transposes.clear();
        const auto aux=std::size_t(b.aux);
        for (std::size_t u=0;u<aux;++u)
            transposes.add({left+u*row,target+u,{std::size_t(b.width),1,1},
                            {aux,std::size_t(b.ao)*aux,1},{b.ao,b.width,1}});
        transposes.launch(sizeof(T));
        sync();
        return target;
    };
    ddla::vector<T> direct_g(queue_);
    std::vector<T> host_panel;
    std::vector<T> host_g;
    std::vector<std::size_t> g_offsets;
    std::vector<std::size_t> active;
    struct Crossed { Output* out; T* left; T* right; };
    std::vector<Crossed> crossed;

    auto build_half=[&](ChiResidentField<T>& field,const Layout& layout,const Panels& panels,
                        const ChiTiles<T>& g,bool reverse) {
        for (const auto& task:panels) {
            const auto& a=*task.site;
            const std::size_t p=a.ao,n=task.width;
            const auto rows=count({std::size_t(a.aux),p});
            pack_chi_half(task,g,period,reverse,host_panel);
            pending_=true;
            const T* raw=blas_.half_to_device(rows,task.width,a.width,a.left.data(),host_panel.data());
            copies.clear();
            for (const auto& col:task.columns) {
                const std::size_t j=col.width;
                // X tiles are (u,j,p) and Y tiles are (u,p,j).
                copies.add({raw+col.offset,field.at(layout,col.key),{p*n,1,n},
                            {p*j,reverse?1:p,reverse?j:1},{a.aux,col.width,a.ao}});
            }
            copies.launch(sizeof(T));
            sync();
        }
    };

#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
    const bool ccl=ddla::ddlaGetCommunication(queue_)==ddla::DdlaCommunication::CCL;
#else
    constexpr bool ccl=false;
#endif
    auto exchange_batch=[&](const XBatch& batch) {
#if GDLA_HAS_DDLA_BUFFER_COMMUNICATION
        if (ccl) {
            // Each producer already owns a contiguous segment with agreed offsets.
            for (int producer=0; producer<ranks; ++producer) {
                const int offset=batch.offsets[producer];
                const int count=batch.offsets[producer+1]-offset;
                if (count)
                    ddla::DDLA_CHECK(ddla::ddlaBroadcast(queue_,ddla::DdlaCommScope::Grid,
                        x.data()+offset,gpu::bytes<T>(count),producer));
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
    const auto missing=std::numeric_limits<std::size_t>::max();
    auto upload_direct=[&](const ChiTiles<T>& outer) {
        host_g.clear();
        g_offsets.clear();
        // G for the direct closures is small and reused by every reduction slice.
        for (const auto& out:outputs_) {
            const auto g=outer.find(*out.key);
            if (g==outer.end()) {
                g_offsets.push_back(missing);
                continue;
            }
            const auto* p=g->second.ptr();
            g_offsets.push_back(host_g.size());
            host_g.insert(host_g.end(),p,p+std::size_t(out.a->ao)*out.b->ao);
        }
        direct_g.resize(host_g.size());
        pending_=true;
        gpu::upload(host_g.size(),host_g.data(),direct_g.data(),queue_);
    };
    ddla::vector<ChiXJob> jobs(queue_);
    ddla::vector<ChiXRow> rows(queue_);
    ddla::vector<ChiXEntry> entries(queue_);
    auto close_batch=[&](const XBatch& batch,const ChiTiles<T>& outer) {
        if (!batch.rotations.empty()) {
            auto upload=[&](const auto& host,auto& device) {
                device.resize(host.size());
                pending_=true;
                gpu::upload(host.size(),host.data(),device.data(),queue_);
            };
            if (!rows.size()) {
                upload(stars->rows(),rows);
                upload(stars->entries(),entries);
            }
            upload(batch.rotations,jobs);
            restore_chi_x(ddla::ddlaGetStream(queue_),x.data(),jobs.data(),batch.rotations.size(),
                          rows.data(),entries.data(),!std::is_same_v<T,double>);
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
        // Start with the right panel left by the previous sign or batch.
        // Runs write disjoint outputs. Keep every output's slice order.
        auto order=[&](const PairRun& run) {
            const auto& out=outputs_[run.first];
            return std::make_tuple(!blas_.has_right(out.b->left.data()),(*out.key)[1],run.first);
        };
        std::sort(runs.begin(),runs.end(),[&](const PairRun& x,const PairRun& y) {
            return order(x)<order(y);
        });
        for (const auto& run:runs) {
            const std::size_t first=run.first,last=run.last;
            const auto& segment=*run.segment;
            const auto& a=*outputs_[first].a;
            const auto& b=*outputs_[first].b;
            const std::size_t scratch_per_column=std::size_t(a.aux)*(std::size_t(a.ao)+b.ao);
            const int slice=int(std::clamp(scratch_limit/scratch_per_column/4,std::size_t(1),std::size_t(128)));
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
                    tmp_.resize(len*words);
                    scratch_charge_.set(ChiBuffer::DeviceScratch,(left_.capacity()+tmp_.capacity())*sizeof(T));
                    split.clear();
                    for (std::size_t i=0;i<len;++i) {
                        auto* from=output_.data()+outputs_[pos+i].offset;
                        auto* to=tmp_.data()+i*words;
                        split.add({from,to,{2*n,unpack?n:1,unpack?1u:2u},
                                   {2*n,unpack?1:n,unpack?2u:1u},{a.aux,2,b.aux}});
                    }
                    pending_=true;
                    split.launch(sizeof(double));
                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue_,output_.data()+outputs_[pos].offset,
                                                       tmp_.data(),gpu::bytes<T>(len*words)));
                    sync();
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
                    left_.resize(n*work_words);
                    tmp_.resize(n*tmp_words);
                    scratch_charge_.set(ChiBuffer::DeviceScratch,(left_.capacity()+tmp_.capacity())*sizeof(T));
                    copies.clear();
                    active.clear();
                    for (std::size_t i=begin;i<begin+n;++i) {
                        auto& out=outputs_[i];
                        if (g_offsets[i]==missing) continue;
                        const auto& key_out=*out.key;
                        T* target=left_.data()+active.size()*left_words;
                        const auto start=copies.size();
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
                            copies.add({p,target+std::size_t(from-lo)*ao_a,{e.width*ao_a,ao_a,1},
                                        {width*ao_a,ao_a,1},{a.aux,to-from,a.ao}});
                        }
                        if (present) active.push_back(i);
                        else copies.discard_from(start);
                    }
                    if (!active.empty()) {
                        pending_=true;
                        copies.launch(sizeof(T));
                        first_.prepare(active.size());
                        if (blas_.real_c) {
                            split.clear();
                            close_real.prepare(active.size());
                        } else second_.prepare(active.size());
                        const auto offset=std::size_t(lo)*b.ao*b.aux;
                        for (std::size_t j=0;j<active.size();++j) {
                            const auto i=active[j];
                            auto& out=outputs_[i];
                            auto* tmp=tmp_.data()+j*tmp_words;
                            first_.add(rows,b.ao,a.ao,left_.data()+j*left_words,direct_g.data()+g_offsets[i],tmp);
                            auto* dst=output_.data()+out.offset;
                            if (blas_.real_c) {
                                // Reuse the X staging area once the ordered
                                // stream has finished all reads by first_.
                                auto* packed=reinterpret_cast<double*>(left_.data()+j*tmp_words);
                                const auto row=std::size_t(k);
                                split.add({tmp,packed,{2*row,1,2},{2*row,row,1},{a.aux,2,k}});
                                auto* c=reinterpret_cast<double*>(coefficients)+offset;
                                close_real.add(count({2,std::size_t(a.aux)}),b.aux,k,packed,c,
                                               reinterpret_cast<double*>(dst));
                            } else second_.add(a.aux,b.aux,k,tmp,coefficients+offset,dst);
                            out.present=true;
                        }
                        first_.launch();
                        if (blas_.real_c) {
                            split.launch(sizeof(double));
                            close_real.launch(1.);
                        } else second_.launch(T(1));
                        sync();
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
                first_.prepare(n,false,true);
                for (std::size_t i=begin;i<begin+n;++i) {
                    const auto& c=crossed[i];
                    auto& out=*c.out;
                    const int k=count({std::size_t(out.a->ao),std::size_t(out.b->ao)});
                    first_.add(out.a->aux,out.b->aux,k,c.left,c.right,output_.data()+out.offset);
                    out.present=true;
                }
                pending_=true;
                first_.launch(T(1));
                sync();
                begin+=n;
            }
        };
        for (const auto& group:batch.crossed) {
            {
                ChiTimer build(ChiPhase::YBuild);
                build_half(y,group.layout,group.panels,outer,true);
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
    auto execute_sign=[&](const ChiTiles<T>& inner,const ChiTiles<T>& outer) {
        if (share_x) {
            exchange.run([&] { upload_direct(outer); });
            for (const auto& batch:batches) {
                if (batch.layout.words==0) continue;
                // Synchronize producers before MPI reads X. Agree on a failure
                // in the preceding closure before peers post the next exchange.
                exchange.run([&] {
                    ChiTimer timer(ChiPhase::XProduce);
                    build_half(x,batch.layout,batch.panels,inner,false);
                });
                exchange.agree();
                {
                    ChiTimer timer(ChiPhase::XExchange);
                    exchange_batch(batch);
                    // NCCL and RCCL broadcasts complete later on the queue. Only
                    // the memory report waits for them here, so the exchange is
                    // not charged to the closures; a failure there is agreed on
                    // like one in the closures.
                    if (ccl && ChiMemoryLedger::instance().recording()) exchange.run([&] { sync(); });
                }
                exchange.run([&] { close_batch(batch,outer); });
            }
            // Finish before reusing host staging buffers. Agree on any
            // asynchronous error before starting the next sign's exchange.
            exchange.run([&] { if (pending_) sync(); });
            exchange.agree();
        } else {
            upload_direct(outer);
            if (!stream_y) {
                ChiTimer timer(ChiPhase::YBuild);
                build_half(y,whole_y.layout,whole_y.panels,outer,true);
            }
            for (const auto& batch:batches) {
                if (batch.layout.words==0) continue;
                {
                    ChiTimer timer(ChiPhase::XProduce);
                    build_half(x,batch.layout,batch.panels,inner,false);
                }
                close_batch(batch,outer);
            }
            if (pending_) sync();
        }
    };
    try {
        for (int i=0;i<signs.size();++i) execute_sign(signs.inner(i),signs.outer(i));
    } catch (...) {
        // Both the host inputs and temporary device views are local here.
        if (pending_) (void)ddla::ddlaSynchronize(queue_);
        pending_=false;
        throw;
    }
    return true;
}

} // namespace gdla::contractions::periodic_detail
#endif

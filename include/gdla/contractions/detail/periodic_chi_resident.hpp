#pragma once

#include "periodic_chi_products.hpp"

#if DDLA_HAS_GPU && defined(GDLA_HAS_CHI0_KERNELS)
#include "periodic_chi_copy.hpp"
#include <limits>

namespace gdla::contractions::periodic_detail {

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
public:
    struct Layout {
        std::map<Key,std::size_t> offsets;
        std::size_t words=0;

        bool append(const std::vector<ChiHalfPanel<T>>& panels,std::size_t budget) {
            for (const auto& panel:panels) {
                const auto rows=count({std::size_t(panel.site->aux),std::size_t(panel.site->ao)});
                for (const auto& col:panel.columns) {
                    const auto size=std::size_t(rows)*col.width;
                    if (size>budget-words) return false;
                    offsets.emplace(col.key,words);
                    words+=size;
                }
            }
            return true;
        }
    };

    explicit ChiResidentField(gpu::Queue queue) : data_(queue) {}
    void allocate(std::size_t words) { data_.resize(words); }
    T* data() { return data_.data(); }
    T* find(const Layout& layout,const Key& key) {
        const auto it=layout.offsets.find(key);
        return it==layout.offsets.end() ? nullptr : data_.data()+it->second;
    }
    T* at(const Layout& layout,const Key& key) { return data_.data()+layout.offsets.at(key); }
};

template<class T>
bool ChiDeviceClosures<T>::add_resident_sign(const Sites& sites,const std::set<int>& left,
        const std::set<int>& right,const Basis& ao,Cell period,const ChiTiles<T>& inner,
        const ChiTiles<T>& outer,bool stream_y,MPI_Comm shared_x) {
    static_assert(sizeof(T)==4 || sizeof(T)==8 || sizeof(T)==16,"Unsupported chi0 GPU scalar");
    constexpr std::size_t budget=std::size_t(2)*1024*1024*1024/sizeof(T);
    using Layout=typename ChiResidentField<T>::Layout;
    using Panels=std::vector<ChiHalfPanel<T>>;
    const bool share_x=shared_x!=MPI_COMM_NULL;
    int rank=0,ranks=1;
    if (share_x) {
        MPI_Comm_rank(shared_x,&rank);
        MPI_Comm_size(shared_x,&ranks);
    }
    struct YGroup {
        Panels panels;
        Layout layout;
        std::vector<Output*> outputs;
    };
    struct XBatch {
        std::size_t first=0,last=0;
        Panels panels;
        Layout layout;
        std::vector<int> offsets;
        std::vector<YGroup> crossed;
    };
    std::vector<XBatch> batches;
    auto crossed_key=[&](const Key& k) {
        return key(k[1],k[0],displacement({},{},cell(k),period));
    };
    ChiResidentField<T> x(queue_),y(queue_);
    std::size_t x_peak=0,y_peak=0;
    auto plan_crossed=[&](XBatch& batch) {
        if (batch.layout.words==0) return true;
        if (stream_y) {
            std::map<int,std::vector<Output*>> by_site;
            for (std::size_t i=batch.first;i<batch.last;++i) {
                auto& out=outputs_[i];
                if (!share_x || batch.layout.offsets.count(*out.key)) by_site[(*out.key)[1]].push_back(&out);
            }
            for (auto& [atom,owned]:by_site) {
                std::set<Key> required;
                for (const auto* out:owned) required.insert(crossed_key(*out->key));
                batch.crossed.push_back({chi_half_panels(sites,outer,{atom},ao,period,true,&required),
                                         {},std::move(owned)});
            }
        } else {
            auto& group=batch.crossed.emplace_back();
            group.panels=chi_half_panels(sites,outer,right,ao,period,true);
            for (auto& out:outputs_) group.outputs.push_back(&out);
        }
        for (auto& group:batch.crossed) {
            if (!group.layout.append(group.panels,budget-x_peak)) return false;
            y_peak=std::max(y_peak,group.layout.words);
        }
        return true;
    };
    auto plan_half=[&] {
        auto panels=chi_half_panels(sites,inner,left,ao,period,false);
        if (share_x) {
            // Both closures only read X for their output's left atom. Keep
            // the global panel-to-rank mapping, but recycle the arena by atom.
            std::size_t panel=0,output=0;
            for (int atom:left) {
                auto& batch=batches.emplace_back();
                batch.first=output;
                while (output<outputs_.size() && (*outputs_[output].key)[0]==atom) ++output;
                batch.last=output;
                std::vector<Panels> owned(ranks);
                while (panel<panels.size() && panels[panel].columns.front().key[0]==atom) {
                    owned[panel%ranks].push_back(std::move(panels[panel]));
                    ++panel;
                }
                batch.offsets.push_back(0);
                for (const auto& producer:owned) {
                    if (!batch.layout.append(producer,budget)) return false;
                    batch.offsets.push_back(int(batch.layout.words));
                }
                batch.panels=std::move(owned[rank]);
                x_peak=std::max(x_peak,batch.layout.words);
            }
        } else {
            auto& batch=batches.emplace_back();
            batch.last=outputs_.size();
            batch.panels=std::move(panels);
            if (!batch.layout.append(batch.panels,budget)) return false;
            x_peak=batch.layout.words;
        }
        // Check both reusable arenas before updating any output for this sign.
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

    ChiCopyBatch copies(queue_);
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

    auto exchange_batch=[&](const XBatch& batch) {
#if defined(GDLA_HAS_DDLA_BUFFER_COMMUNICATION)
        if (ddla::ddlaGetCommunication(queue_)==ddla::DdlaCommunication::CCL) {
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
    auto upload_direct=[&] {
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
    auto close_batch=[&](const XBatch& batch) {
        // One pair has fixed dimensions. Close disjoint R outputs together and
        // process the reduction slices in order so beta=1 updates never race.
        for (std::size_t first=batch.first;first<batch.last;) {
            const auto& a=*outputs_[first].a;
            const auto& b=*outputs_[first].b;
            std::size_t last=first+1;
            while (last<batch.last && outputs_[last].a==&a && outputs_[last].b==&b) ++last;
            const std::size_t scratch_per_column=std::size_t(a.aux)*(std::size_t(a.ao)+b.ao);
            const int slice=int(std::clamp(scratch_limit/scratch_per_column/4,std::size_t(1),std::size_t(128)));
            const int stride=count({std::size_t(b.width),std::size_t(b.ao)});
            auto neighbor=b.neighbors.begin();
            for (int lo=0;lo<b.width;) {
                const int width=std::min(slice,b.width-lo);
                const int hi=lo+width;
                while (neighbor!=b.neighbors.end() && neighbor->offset+neighbor->width<=lo) ++neighbor;
                auto end=neighbor;
                while (end!=b.neighbors.end() && end->offset<hi) ++end;
                const int rows=count({std::size_t(a.aux),std::size_t(width)});
                const int k=count({std::size_t(width),std::size_t(b.ao)});
                const auto left_words=std::size_t(rows)*a.ao,tmp_words=std::size_t(rows)*b.ao;
                const auto capacity=std::clamp(scratch_limit/(left_words+tmp_words),
                                               std::size_t(1),batch_limit);
                for (std::size_t begin=first;begin<last;) {
                    const auto n=std::min(capacity,last-begin);
                    left_.resize(n*left_words);
                    tmp_.resize(n*tmp_words);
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
                        first_.prepare(active.size()); second_.prepare(active.size(),false,true);
                        auto* coefficient=blas_.right_coefficient(b.right.data(),std::size_t(b.aux)*stride);
                        coefficient+=std::size_t(lo)*b.ao;
                        for (std::size_t j=0;j<active.size();++j) {
                            const auto i=active[j];
                            auto& out=outputs_[i];
                            auto* tmp=tmp_.data()+j*tmp_words;
                            first_.add(rows,b.ao,a.ao,left_.data()+j*left_words,direct_g.data()+g_offsets[i],tmp);
                            second_.add(a.aux,b.aux,k,tmp,coefficient,output_.data()+out.offset,stride);
                            out.present=true;
                        }
                        first_.launch(); second_.launch(T(1));
                        sync();
                    }
                    begin+=n;
                }
                lo=hi;
            }
            first=last;
        }

        for (const auto& group:batch.crossed) {
            if (stream_y || share_x) build_half(y,group.layout,group.panels,outer,true);
            crossed.clear();
            for (auto* out:group.outputs) {
                auto* l=x.find(batch.layout,*out->key);
                auto* r=y.find(group.layout,crossed_key(*out->key));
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
        }
    };
    try {
        if (share_x) {
            exchange.run(upload_direct);
            for (const auto& batch:batches) {
                if (batch.layout.words==0) continue;
                // Synchronize producers before MPI reads X. Agree on a failure
                // in the preceding closure before peers post the next exchange.
                exchange.run([&] { build_half(x,batch.layout,batch.panels,inner,false); });
                exchange.agree();
                exchange_batch(batch);
                exchange.run([&] { close_batch(batch); });
            }
            exchange.agree();
        } else {
            const auto& batch=batches.front();
            build_half(x,batch.layout,batch.panels,inner,false);
            if (!stream_y && !batch.crossed.empty()) {
                const auto& group=batch.crossed.front();
                build_half(y,group.layout,group.panels,outer,true);
            }
            upload_direct();
            close_batch(batch);
        }
        if (pending_) sync();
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

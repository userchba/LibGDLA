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
    std::map<Key,std::size_t> offsets_;
    std::size_t size_=0;
public:
    explicit ChiResidentField(gpu::Queue queue) : data_(queue) {}
    bool plan(const std::vector<ChiHalfPanel<T>>& panels,std::size_t& budget) {
        for (const auto& panel:panels) {
            const auto rows=count({std::size_t(panel.site->aux),std::size_t(panel.site->ao)});
            for (const auto& col:panel.columns) {
                const auto words=std::size_t(rows)*col.width;
                if (words>budget) return false;
                offsets_.emplace(col.key,size_);
                size_+=words;
                budget-=words;
            }
        }
        return true;
    }
    void allocate() { data_.resize(size_); }
    T* find(const Key& key) {
        const auto it=offsets_.find(key);
        return it==offsets_.end() ? nullptr : data_.data()+it->second;
    }
    T* at(const Key& key) { return data_.data()+offsets_.at(key); }
};

template<class T>
bool ChiDeviceClosures<T>::add_resident_sign(const Sites& sites,const std::set<int>& left,
        const std::set<int>& right,const Basis& ao,Cell period,const ChiTiles<T>& inner,
        const ChiTiles<T>& outer) {
    static_assert(sizeof(T)==4 || sizeof(T)==8 || sizeof(T)==16,"Unsupported chi0 GPU scalar");
    // The two fields coexist only for this sign. Fall back before modifying any output.
    std::size_t budget=std::size_t(2)*1024*1024*1024/sizeof(T);
    const auto x_panels=chi_half_panels(sites,inner,left,ao,period,false);
    const auto y_panels=chi_half_panels(sites,outer,right,ao,period,true);
    ChiResidentField<T> x(queue_),y(queue_);
    if (!x.plan(x_panels,budget) || !y.plan(y_panels,budget)) return false;
    x.allocate(); y.allocate();

    ChiCopyBatch copies(queue_);
    ddla::vector<T> direct_g(queue_);
    std::vector<T> host_panel;
    std::vector<T> host_g;
    std::vector<std::size_t> g_offsets;
    std::vector<std::size_t> active;
    struct Crossed { Output* out; T* left; T* right; };
    std::vector<Crossed> crossed;

    auto build_half=[&](ChiResidentField<T>& field,const auto& panels,const ChiTiles<T>& g,bool reverse) {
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
                copies.add({raw+col.offset,field.at(col.key),{p*n,1,n},
                            {p*j,reverse?1:p,reverse?j:1},{a.aux,col.width,a.ao}});
            }
            copies.launch(sizeof(T));
            sync();
        }
    };

    try {
        build_half(x,x_panels,inner,false);
        build_half(y,y_panels,outer,true);

        // G for the direct closures is small and reused by every reduction slice.
        const auto missing=std::numeric_limits<std::size_t>::max();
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

        // One pair has fixed dimensions. Close disjoint R outputs together and
        // process the reduction slices in order so beta=1 updates never race.
        for (std::size_t first=0;first<outputs_.size();) {
            const auto& a=*outputs_[first].a;
            const auto& b=*outputs_[first].b;
            std::size_t last=first+1;
            while (last<outputs_.size() && outputs_[last].a==&a && outputs_[last].b==&b) ++last;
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
                            const T* p=x.find(key(key_out[0],e.key[1],r));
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

        for (auto& out:outputs_) {
            const auto& k=*out.key;
            auto* l=x.find(k);
            auto* r=y.find(key(k[1],k[0],displacement({},{},cell(k),period)));
            if (l && r) crossed.push_back({&out,l,r});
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

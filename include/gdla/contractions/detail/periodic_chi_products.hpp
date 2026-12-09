// Site-centered panels for the direct and crossed periodic polarizability terms.
#pragma once
#include "periodic_products.hpp"
#include <exception>
#include <memory>
#if __has_include(<ddla/ddla_config.h>)
#include <ddla/ddla_config.h>
#endif
#if DDLA_HAS_GPU
#include "periodic_gpu.hpp"
#include <ddla/ddla_vector.h>
#endif

namespace gdla::contractions::periodic_detail {
template<class T> using ChiTiles = std::map<Key,RI::Tensor<T>>;

// The same queue and growable work buffers serve every atom, image and time point.
template<class T> class ChiProducts {
#if DDLA_HAS_GPU
    struct Device {
        detail::GPU_Backend::Queue queue;
        ddla::vector<T> left,right,result,intermediate;
        std::map<const T*,ddla::vector<T>> coefficients;
        const T* half_coefficient=nullptr;
        explicit Device(detail::GPU_Backend::Queue handle)
            : queue(handle),left(handle),right(handle),result(handle),intermediate(handle) {}
    };
    // Retire the device buffers before releasing the queue.
    std::shared_ptr<detail::GPU_Backend::Context> context_;
    std::unique_ptr<Device> device_;
#endif
public:
#if DDLA_HAS_GPU
    explicit ChiProducts(std::shared_ptr<detail::GPU_Backend::Context> context)
        : context_(std::move(context)) {
        if (context_) device_=std::make_unique<Device>(context_->queue());
    }
#else
    explicit ChiProducts(bool gpu) {
        if (gpu) throw std::invalid_argument("Periodic chi0 needs a GPU build of LibDDLA");
    }
#endif
    // C may be replaced or freed between time points.
    void invalidate_coefficients() {
#if DDLA_HAS_GPU
        if (device_) {
            device_->coefficients.clear();
            device_->half_coefficient=nullptr;
        }
#endif
    }
    bool uses_gpu() const {
#if DDLA_HAS_GPU
        return device_!=nullptr;
#else
        return false;
#endif
    }
#if DDLA_HAS_GPU
    gpu::Queue queue() const { return device_->queue; }
    T* half_to_device(int m,int n,int k,const T* coefficient,const T* panel) {
        return multiply_device(m,n,k,coefficient,panel,nullptr,false,true);
    }
    T* right_coefficient(const T* c,std::size_t size) {
        auto& d=*device_;
        auto [it,inserted]=d.coefficients.try_emplace(c,d.queue);
        if (inserted) {
            it->second.resize(size);
            gpu::upload(size,c,it->second.data(),d.queue);
        }
        return it->second.data();
    }
#endif
    // Both direct GEMMs share the device scratch. Only the auxiliary output returns.
    void direct(int u,int p,int v,int s,int width,const T* x,const T* g,const T* c,T* out,bool add) {
        const int rows=count({std::size_t(u),std::size_t(width)});
        const int inner=count({std::size_t(s),std::size_t(width)});
#if DDLA_HAS_GPU
        if (device_) {
            namespace gpu=detail::GPU_Backend;
            auto& d=*device_;
            auto q=d.queue;
            const auto nx=std::size_t(rows)*p,nf=std::size_t(rows)*s,no=std::size_t(u)*v;
            d.half_coefficient=nullptr;
            d.left.resize(nx); d.right.resize(std::size_t(p)*s);
            d.intermediate.resize(nf); d.result.resize(no);
            auto coefficient=right_coefficient(c,std::size_t(v)*inner);
            gpu::upload(nx,x,d.left.data(),q);
            gpu::upload(std::size_t(p)*s,g,d.right.data(),q);
            ddla::gemm(q,'N','N',s,rows,p,T(1),d.right.data(),s,d.left.data(),p,
                       T(0),d.intermediate.data(),s);
            if (add) gpu::upload(no,out,d.result.data(),q);
            ddla::gemm(q,'T','N',v,u,inner,T(1),coefficient,inner,d.intermediate.data(),inner,
                       add?T(1):T(0),d.result.data(),v);
            gpu::download(no,d.result.data(),out,q); gpu::sync(q);
            return;
        }
#endif
        std::vector<T> f(std::size_t(rows)*s);
        gemm(false,false,rows,s,p,x,g,f.data());
        gemm(false,true,u,v,inner,f.data(),c,out,add);
    }
    void half(int m,int n,int k,const T* coefficient,const T* panel,T* out,bool cache_coefficient) {
        multiply_impl(m,n,k,coefficient,panel,out,false,false,cache_coefficient);
    }
    void multiply(int m,int n,int k,const T* a,const T* b,T* c,bool bt=false,bool add=false) {
        multiply_impl(m,n,k,a,b,c,bt,add,false);
    }
private:
#if DDLA_HAS_GPU
    T* multiply_device(int m,int n,int k,const T* a,const T* b,const T* prior,bool bt,bool cache_left) {
        auto& d=*device_;
        const auto q=d.queue;
        const auto na=std::size_t(m)*k,nb=std::size_t(k)*n,nc=std::size_t(m)*n;
        d.left.resize(na); d.right.resize(nb); d.result.resize(nc);
        // Consecutive image panels for one site use the same packed C.
        if (!cache_left || d.half_coefficient!=a) {
            d.half_coefficient=nullptr;
            gpu::upload(na,a,d.left.data(),q);
            if (cache_left) d.half_coefficient=a;
        }
        gpu::upload(nb,b,d.right.data(),q);
        if (prior) gpu::upload(nc,prior,d.result.data(),q);
        ddla::gemm(q,bt?'T':'N','N',n,m,k,T(1),d.right.data(),bt?k:n,
                   d.left.data(),k,prior?T(1):T(0),d.result.data(),n);
        return d.result.data();
    }
#endif
    void multiply_impl(int m,int n,int k,const T* a,const T* b,T* c,bool bt,bool add,
                       [[maybe_unused]] bool cache_left) {
#if DDLA_HAS_GPU
        if (device_) {
            auto* result=multiply_device(m,n,k,a,b,add?c:nullptr,bt,cache_left);
            gpu::download(std::size_t(m)*n,result,c,queue());
            gpu::sync(queue());
            return;
        }
#endif
        gemm(false,bt,m,n,k,a,b,c,add);
    }
};

// OpenMP workers cannot propagate exceptions across the parallel region.
class ChiWorkerErrors {
public:
    template<class F> void run(F&& work) {
        try {
            work();
        } catch (...) {
            #pragma omp critical(gdla_periodic_chi0_failure)
            {
                if (!error_) error_ = std::current_exception();
            }
        }
    }
    void rethrow() const {
        if (error_) std::rethrow_exception(error_);
    }
private:
    std::exception_ptr error_;
};

struct ChiNeighbor { Key key; int offset,width; };
template<class T> struct ChiSite {
    int ao=0,aux=0,width=0;
    std::vector<ChiNeighbor> neighbors;
    std::vector<T> left,right;
};

template<class T>
std::map<int,ChiSite<T>> pack_chi_sites(const ChiTiles<T>& cs) {
    std::map<int,ChiSite<T>> sites;
    for (const auto& [k,c]:cs) {
        auto& a=sites[k[0]];
        a.aux=int(c.shape[0]); a.ao=int(c.shape[1]);
        int width=int(c.shape[2]);
        if (width>INT_MAX-a.width) throw std::length_error("Periodic chi0 AO panel too wide");
        a.neighbors.push_back({k,a.width,width});
        a.width+=width;
    }
    std::vector<ChiSite<T>*> site_ptrs;
    site_ptrs.reserve(sites.size());
    for (auto& [atom,a]:sites) {
        auto size=count({std::size_t(a.aux),std::size_t(a.ao),std::size_t(a.width)});
        a.left.resize(size); a.right.resize(size);
        site_ptrs.push_back(&a);
    }
    #pragma omp parallel for schedule(dynamic) if(site_ptrs.size()>1)
    for (std::size_t si=0;si<site_ptrs.size();++si) {
        auto& a=*site_ptrs[si];
        for (const auto& e:a.neighbors) {
            const T* src=cs.at(e.key).ptr();
            for (int u=0;u<a.aux;++u) for (int p=0;p<a.ao;++p) {
                int row=u*a.ao+p;
                std::copy_n(src+row*e.width,e.width,a.left.data()+row*a.width+e.offset);
                for (int i=0;i<e.width;++i)
                    a.right[(u*a.width+e.offset+i)*a.ao+p]=src[row*e.width+i];
            }
        }
    }
    return sites;
}

// X_A,K(V) = sum_(I,T) C_A,I(T) G_I,K(V-T).
// In the crossed term the right C uses G_K,I(T-V) with a plain transpose.
template<class T> struct ChiHalfPanel {
    const ChiSite<T>* site;
    int width;
    std::vector<ChiNeighbor> columns;
};

template<class T>
std::vector<ChiHalfPanel<T>> chi_half_panels(const std::map<int,ChiSite<T>>& sites,
        const ChiTiles<T>& gs,const std::set<int>& active,const Basis& ao,Cell period,bool reverse,
        const std::set<Key>* required=nullptr) {
    std::map<int,std::vector<Key>> next;
    if (!required)
        for (const auto& [g,t]:gs) next[g[reverse?1:0]].push_back(g);
    std::vector<ChiHalfPanel<T>> panels;
    for (int atom:active) {
        const auto& a=sites.at(atom);
        std::set<Key> keys;
        if (required) {
            for (const auto& col:*required) {
                if (col[0]!=atom) continue;
                const auto found=std::any_of(a.neighbors.begin(),a.neighbors.end(),[&](const auto& e) {
                    const auto delta=reverse?displacement(cell(e.key),{},cell(col),period):
                                             displacement(cell(col),{},cell(e.key),period);
                    const auto g=reverse?key(col[1],e.key[1],delta):key(e.key[1],col[1],delta);
                    return gs.count(g)>0;
                });
                if (found) keys.insert(col);
            }
        } else {
            for (const auto& e:a.neighbors) for (const auto& g:next[e.key[1]]) {
                const auto r=reverse?displacement(cell(e.key),{},cell(g),period):
                                     displacement(cell(e.key),cell(g),{},period);
                keys.insert(key(atom,g[reverse?0:1],r));
            }
        }
        for (auto it=keys.begin();it!=keys.end();) {
            // Bound the translation expansion of G to a panel of AO columns.
            ChiHalfPanel<T> panel{&a,0,{}};
            do {
                const int width=int(ao.at((*it)[1]));
                if (panel.width && width>256-panel.width) break;
                panel.columns.push_back({*it++,panel.width,width});
                panel.width+=width;
            } while (it!=keys.end() && panel.width<256);
            panels.push_back(std::move(panel));
        }
    }
    return panels;
}

template<class T>
void pack_chi_half(const ChiHalfPanel<T>& task,const ChiTiles<T>& gs,Cell period,bool reverse,
                   std::vector<T>& panel) {
    const auto& a=*task.site;
    const int n=task.width;
    panel.assign(std::size_t(a.width)*n,T(0));
    for (const auto& e:a.neighbors) for (const auto& col:task.columns) {
        const auto delta=reverse?displacement(cell(e.key),{},cell(col.key),period):
                                 displacement(cell(col.key),{},cell(e.key),period);
        const auto k=reverse?key(col.key[1],e.key[1],delta):key(e.key[1],col.key[1],delta);
        const auto g=gs.find(k);
        if (g==gs.end()) continue;
        const auto* src=g->second.ptr();
        for (int i=0;i<e.width;++i) {
            T* dst=panel.data()+std::size_t(e.offset+i)*n+col.offset;
            if (reverse) for (int j=0;j<col.width;++j) dst[j]=src[j*e.width+i];
            else std::copy_n(src+i*col.width,col.width,dst);
        }
    }
}

template<class T>
ChiTiles<T> chi_half(ChiProducts<T>& blas,const std::map<int,ChiSite<T>>& sites,
                     const ChiTiles<T>& gs,const std::set<int>& active,const Basis& ao,Cell period,bool reverse) {
    ChiTiles<T> result;
    if (!blas.uses_gpu()) {
        std::map<int,std::vector<Key>> next;
        for (const auto& [g,t]:gs) next[g[reverse?1:0]].push_back(g);
        struct PanelTask {
            const ChiSite<T>* site;
            int n;
            std::vector<ChiNeighbor> cols;
            std::vector<T*> dsts;
        };
        std::vector<PanelTask> tasks;
        for (int atom:active) {
            const auto& a=sites.at(atom);
            std::set<Key> keys;
            for (const auto& e:a.neighbors) for (const auto& g:next[e.key[1]]) {
                auto r=reverse?displacement(cell(e.key),{},cell(g),period):
                               displacement(cell(e.key),cell(g),{},period);
                keys.insert(key(atom,g[reverse?0:1],r));
            }
            for (auto it=keys.begin();it!=keys.end();) {
                PanelTask task{&a,0,{},{}};
                do {
                    int width=int(ao.at((*it)[1]));
                    if (task.n && width>256-task.n) break;
                    Key ck=*it++;
                    auto& tile=result.try_emplace(ck,RI::Shape_Vector{std::size_t(a.aux),std::size_t(reverse?a.ao:width),std::size_t(reverse?width:a.ao)}).first->second;
                    task.cols.push_back({ck,task.n,width});
                    task.dsts.push_back(tile.ptr());
                    task.n+=width;
                } while (it!=keys.end() && task.n<256);
                tasks.push_back(std::move(task));
            }
        }
        ChiWorkerErrors errors;
        #pragma omp parallel if(tasks.size()>1)
        {
            std::vector<T> panel,x;
            #pragma omp for schedule(dynamic)
            for (std::size_t ti=0;ti<tasks.size();++ti) {
                errors.run([&] {
                    const auto& task=tasks[ti];
                    const auto& a=*task.site;
                    const int n=task.n;
                    const auto rows=count({std::size_t(a.aux),std::size_t(a.ao)});
                    panel.assign(std::size_t(a.width)*n,T(0));
                    x.resize(std::size_t(rows)*n);
                    for (const auto& e:a.neighbors) for (const auto& col:task.cols) {
                        auto delta=reverse?displacement(cell(e.key),{},cell(col.key),period):
                                           displacement(cell(col.key),{},cell(e.key),period);
                        auto k=reverse?key(col.key[1],e.key[1],delta):key(e.key[1],col.key[1],delta);
                        auto g=gs.find(k);
                        if (g==gs.end()) continue;
                        auto src=g->second.ptr();
                        for (int i=0;i<e.width;++i) {
                            T* dst=panel.data()+std::size_t(e.offset+i)*n+col.offset;
                            if (reverse) for (int j=0;j<col.width;++j) dst[j]=src[j*e.width+i];
                            else std::copy_n(src+i*col.width,col.width,dst);
                        }
                    }
                    gemm(false,false,rows,n,a.width,a.left.data(),panel.data(),x.data());
                    for (std::size_t ci=0;ci<task.cols.size();++ci) {
                        const auto& col=task.cols[ci];
                        T* dst=task.dsts[ci];
                        if (reverse) {
                            for (int r=0;r<rows;++r)
                                std::copy_n(x.data()+std::size_t(r)*n+col.offset,col.width,dst+r*col.width);
                        } else {
                            for (int u=0;u<a.aux;++u) for (int j=0;j<col.width;++j) for (int p=0;p<a.ao;++p)
                                dst[(u*col.width+j)*a.ao+p]=x[(std::size_t(u)*a.ao+p)*n+col.offset+j];
                        }
                    }
                });
            }
        }
        errors.rethrow();
        return result;
    }
    std::vector<T> panel,x;
    for (const auto& task:chi_half_panels(sites,gs,active,ao,period,reverse)) {
        const auto& a=*task.site;
        const int n=task.width;
        const auto rows=count({std::size_t(a.aux),std::size_t(a.ao)});
        pack_chi_half(task,gs,period,reverse,panel);
        x.resize(std::size_t(rows)*n);
        blas.half(rows,n,a.width,a.left.data(),panel.data(),x.data(),period!=Cell{1,1,1});
        for (const auto& col:task.columns) {
            auto& tile=result.try_emplace(col.key,RI::Shape_Vector{std::size_t(a.aux),std::size_t(reverse?a.ao:col.width),std::size_t(reverse?col.width:a.ao)}).first->second;
            // Normal X is stored (u,j,p), reverse Y is stored (u,p,j).
            // Both closures then consume contiguous AO pairs.
            if (reverse) {
                for (int r=0;r<rows;++r)
                    std::copy_n(x.data()+std::size_t(r)*n+col.offset,col.width,tile.ptr()+r*col.width);
            } else {
                for (int u=0;u<a.aux;++u) for (int j=0;j<col.width;++j) for (int p=0;p<a.ao;++p)
                    tile.ptr()[(u*col.width+j)*a.ao+p]=x[(std::size_t(u)*a.ao+p)*n+col.offset+j];
            }
        }
    }
    return result;
}

template<class T>
const T* chi_direct_input(const Key& k,const ChiNeighbor& e,Cell period,const ChiTiles<T>& x) {
    const auto z=x.find(key(k[0],e.key[1],displacement(cell(k),cell(e.key),{},period)));
    return z==x.end() ? nullptr : z->second.ptr();
}

template<class T>
bool pack_chi_direct(const Key& k,const ChiSite<T>& a,const ChiSite<T>& b,
                     Cell period,const ChiTiles<T>& x,T* left,bool clear_missing=false) {
    bool any=false;
    for (const auto& e:b.neighbors) {
        const T* src=chi_direct_input(k,e,period,x);
        if (src) {
            any=true;
            for (int u=0;u<a.aux;++u)
                std::copy_n(src+std::size_t(u)*e.width*a.ao,std::size_t(e.width)*a.ao,
                            left+(std::size_t(u)*b.width+e.offset)*a.ao);
        } else if (clear_missing) {
            for (int u=0;u<a.aux;++u)
                std::fill_n(left+(std::size_t(u)*b.width+e.offset)*a.ao,
                            std::size_t(e.width)*a.ao,T(0));
        }
    }
    return any;
}

// Each output owner closes both signs locally. F is scratch for this (A,B,R) only.
template<class T>
bool chi_close(ChiProducts<T>& blas,const Key& k,const ChiSite<T>& a,const ChiSite<T>& b,Cell period,
               const ChiTiles<T>& x,const ChiTiles<T>& y,const ChiTiles<T>& g,RI::Tensor<T>& out,bool add) {
    bool have=add;
    auto direct=g.find(k);
    if (direct!=g.end()) {
        auto rows=count({std::size_t(a.aux),std::size_t(b.width)});
        std::vector<T> left(std::size_t(rows)*a.ao);
        if (pack_chi_direct(k,a,b,period,x,left.data())) {
            blas.direct(a.aux,a.ao,b.aux,b.ao,b.width,left.data(),direct->second.ptr(),
                        b.right.data(),out.ptr(),have);
            have=true;
        }
    }
    auto l=x.find(k),r=y.find(key(k[1],k[0],displacement({},{},cell(k),period)));
    if (l!=x.end() && r!=y.end()) {
        auto width=count({std::size_t(a.ao),std::size_t(b.ao)});
        blas.multiply(a.aux,b.aux,width,l->second.ptr(),r->second.ptr(),out.ptr(),true,have);
        have=true;
    }
    return have;
}

#if DDLA_HAS_GPU
// The half products are still produced one sign at a time. Keep the output
// on device between signs, and bound the scratch used to batch closures.
template<class T>
class ChiDeviceClosures {
    struct Output {
        const Key* key;
        const ChiSite<T>* a;
        const ChiSite<T>* b;
        std::size_t offset;
        bool present=false;
        std::size_t size() const { return std::size_t(a->aux)*b->aux; }
    };
    struct Product {
        Output* out;
        const T* a;
        const T* b;
        int m,n,k;
        std::size_t left,right,tmp;
        bool present=true;
    };
    using Sites=std::map<int,ChiSite<T>>;
    static constexpr std::size_t output_limit=256*1024*1024/sizeof(T);
    static constexpr std::size_t scratch_limit=128*1024*1024/sizeof(T);
    static constexpr std::size_t batch_limit=64;

    ChiProducts<T>& blas_;
    gpu::Queue queue_;
    ddla::vector<T> output_,left_,right_,tmp_;
    BatchGemm<T> first_,second_;
    std::vector<T> host_left_,host_right_;
    std::vector<Output> outputs_;
    std::vector<Product> jobs_;
    std::size_t left_size_=0,right_size_=0,tmp_size_=0;
    bool pending_=false;

    void sync() {
        gpu::sync(queue_);
        pending_=false;
    }
    void upload_operands() {
        left_.resize(left_size_); right_.resize(right_size_);
        pending_=true;
        gpu::upload(left_size_,host_left_.data(),left_.data(),queue_);
        gpu::upload(right_size_,host_right_.data(),right_.data(),queue_);
    }
    void clear_batch() {
        jobs_.clear();
        left_size_=right_size_=tmp_size_=0;
    }
    bool batch_full(std::size_t extra) const {
        return !jobs_.empty() && (jobs_.size()==batch_limit ||
               left_size_+right_size_+tmp_size_>scratch_limit-std::min(extra,scratch_limit));
    }
    void enqueue(Output& out,const T* a,const T* b,int m,int n,int k,bool direct) {
        jobs_.push_back({&out,a,b,m,n,k,left_size_,right_size_,tmp_size_});
        left_size_+=std::size_t(m)*k;
        right_size_+=std::size_t(k)*n;
        if (direct) tmp_size_+=std::size_t(m)*n;
    }
    void direct_batch(Cell period,const ChiTiles<T>& x) {
        if (jobs_.empty()) return;
        host_left_.resize(left_size_); host_right_.resize(right_size_);
        ChiWorkerErrors errors;
        #pragma omp parallel for schedule(static) if(jobs_.size()>1 && left_size_>65536)
        for (std::size_t i=0;i<jobs_.size();++i) {
            errors.run([&] {
                auto& j=jobs_[i];
                const auto& out=*j.out;
                j.present=pack_chi_direct(*out.key,*out.a,*out.b,period,x,
                                          host_left_.data()+j.left,true);
                std::copy_n(j.b,std::size_t(j.k)*j.n,host_right_.data()+j.right);
            });
        }
        errors.rethrow();
        const auto live=std::count_if(jobs_.begin(),jobs_.end(),[](const auto& j){return j.present;});
        if (live) {
            tmp_.resize(tmp_size_);
            upload_operands();
            first_.prepare(live); second_.prepare(live,false,true);
            for (const auto& j:jobs_) {
                if (!j.present) continue;
                auto& out=*j.out;
                first_.add(j.m,j.n,j.k,left_.data()+j.left,right_.data()+j.right,tmp_.data()+j.tmp);
                const auto inner=count({std::size_t(out.b->width),std::size_t(out.b->ao)});
                auto* coefficient=blas_.right_coefficient(out.b->right.data(),std::size_t(out.b->aux)*inner);
                second_.add(out.a->aux,out.b->aux,inner,tmp_.data()+j.tmp,coefficient,output_.data()+out.offset);
                out.present=true;
            }
            first_.launch(); second_.launch(T(1));
            sync();
        }
        clear_batch();
    }
    void crossed_batch() {
        if (jobs_.empty()) return;
        host_left_.resize(left_size_); host_right_.resize(right_size_);
        for (const auto& j:jobs_) {
            std::copy_n(j.a,std::size_t(j.m)*j.k,host_left_.data()+j.left);
            std::copy_n(j.b,std::size_t(j.n)*j.k,host_right_.data()+j.right);
        }
        upload_operands();
        first_.prepare(jobs_.size(),false,true);
        for (const auto& j:jobs_) {
            auto& out=*j.out;
            first_.add(j.m,j.n,j.k,left_.data()+j.left,right_.data()+j.right,output_.data()+out.offset);
            out.present=true;
        }
        first_.launch(T(1));
        sync();
        clear_batch();
    }
public:
    explicit ChiDeviceClosures(ChiProducts<T>& blas)
        : blas_(blas),queue_(blas.queue()),output_(queue_),left_(queue_),right_(queue_),tmp_(queue_),
          first_(queue_),second_(queue_) {}
    ~ChiDeviceClosures() {
        // Host operands and metadata must outlive pending copies on error.
        if (pending_) (void)ddla::ddlaSynchronize(queue_);
    }
    bool begin(const std::vector<Key>& local,const Sites& sites) {
        std::size_t size=0;
        for (const auto& k:local) {
            Output out{&k,&sites.at(k[0]),&sites.at(k[1]),size};
            if (out.size()>output_limit-size) return false;
            outputs_.push_back(out);
            size+=out.size();
        }
        output_.resize(size);
        if (size) {
            pending_=true;
            ddla::DDLA_CHECK(ddla::ddlaMemset(queue_,output_.data(),0,gpu::bytes<T>(size)));
        }
        return true;
    }
    void add_sign(Cell period,const ChiTiles<T>& x,const ChiTiles<T>& y,const ChiTiles<T>& g) {
        for (auto& out:outputs_) {
            const auto direct=g.find(*out.key);
            if (direct==g.end()) continue;
            const int m=count({std::size_t(out.a->aux),std::size_t(out.b->width)});
            const int n=out.b->ao,k=out.a->ao;
            const auto words=std::size_t(m)*k+std::size_t(k)*n+std::size_t(m)*n;
            if (batch_full(words)) direct_batch(period,x);
            enqueue(out,nullptr,direct->second.ptr(),m,n,k,true);
        }
        direct_batch(period,x);
        for (auto& out:outputs_) {
            const auto& k=*out.key;
            const auto a=x.find(k);
            const auto b=y.find(key(k[1],k[0],displacement({},{},cell(k),period)));
            if (a==x.end() || b==y.end()) continue;
            const int m=out.a->aux,n=out.b->aux;
            const int width=count({std::size_t(out.a->ao),std::size_t(out.b->ao)});
            if (batch_full((std::size_t(m)+n)*width)) crossed_batch();
            enqueue(out,a->second.ptr(),b->second.ptr(),m,n,width,false);
        }
        crossed_batch();
    }
#if defined(GDLA_HAS_CHI0_KERNELS)
    bool add_resident_sign(const Sites& sites,const std::set<int>& left,const std::set<int>& right,
                           const Basis& ao,Cell period,const ChiTiles<T>& inner,const ChiTiles<T>& outer,
                           bool stream_y,MPI_Comm shared_x);
#endif
    void finish(Native<T>& result) {
        host_left_.resize(output_.size());
        if (!host_left_.empty()) {
            pending_=true;
            gpu::download(host_left_.size(),output_.data(),host_left_.data(),queue_);
            sync();
        }
        for (const auto& out:outputs_) {
            if (!out.present) continue;
            RI::Tensor<T> tile({std::size_t(out.a->aux),std::size_t(out.b->aux)});
            std::copy_n(host_left_.data()+out.offset,out.size(),tile.ptr());
            const auto& k=*out.key;
            result[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(tile));
        }
    }
};
#endif
} // namespace gdla::contractions::periodic_detail

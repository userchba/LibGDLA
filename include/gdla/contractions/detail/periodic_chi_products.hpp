// Site-centered panels for the direct and crossed periodic polarizability terms.
#pragma once
#include "periodic_products.hpp"
#include "periodic_planning.hpp"
#include "periodic_chi_stars.hpp"
#include "periodic_chi_memory.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <numeric>
#include <limits>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <memory>
#include <gdla/gdla_config.h>
#if __has_include(<ddla/ddla_config.h>)
#include <ddla/ddla_config.h>
#endif
#if DDLA_HAS_GPU
#include "periodic_gpu.hpp"
#include "periodic_ccl.hpp"
#if GDLA_HAS_CHI0_KERNELS
#include "periodic_chi_copy.hpp"
#endif
#include <ddla/ddla_vector.h>
#endif

namespace gdla::contractions::periodic_detail {
template<class T> using ChiTiles = std::map<Key,RI::Tensor<T>>;
using ChiCoeffKey = std::pair<int,std::uint64_t>;

// The same queue and growable work buffers serve every atom, image and time point.
template<class T> class ChiProducts {
#if DDLA_HAS_GPU
    struct Device {
        struct RightEntry {
            ddla::vector<T> data;
            std::size_t bytes=0;
            std::uint64_t stamp=0;
            explicit RightEntry(detail::GPU_Backend::Queue handle) : data(handle) {}
        };
        detail::GPU_Backend::Queue queue;
        std::unique_ptr<PeriodicCCL,decltype(&destroy_periodic_ccl)> ccl{nullptr,&destroy_periodic_ccl};
        ddla::vector<T> right,result;
        PinnedHostBuffer<T> upload_stage;
        PinnedHostBuffer<double> real_stage;
        // Packed C on the device: the left panel of every site, keyed by
        // (atom, version) so host copies can be released, and an LRU cache of
        // right layouts up to 256 MiB.
        std::map<ChiCoeffKey,ddla::vector<T>> coefficients;
        std::map<ChiCoeffKey,ddla::vector<double>> real_coefficients;
        std::map<ChiCoeffKey,RightEntry> site_rights;
        ChiCharge scratch_charge,coefficient_charge,right_charge;
        std::size_t coefficient_bytes=0,right_bytes=0;
        std::uint64_t right_clock=0;
        static constexpr std::size_t max_right_cache_bytes=256u<<20;
        explicit Device(detail::GPU_Backend::Queue handle)
            : queue(handle),right(handle),result(handle),upload_stage(handle),real_stage(handle) {}
    };
    // Retire the device buffers and CCL communicator before releasing the queue.
    std::shared_ptr<detail::GPU_Backend::Context> context_;
    std::unique_ptr<Device> device_;
#endif
public:
#if DDLA_HAS_GPU
    explicit ChiProducts(std::shared_ptr<detail::GPU_Backend::Context> context)
        : context_(std::move(context)) {
        if (context_) device_=std::make_unique<Device>(context_->queue());
    }
    void init_ccl(MPI_Comm comm) {
        if (device_) device_->ccl.reset(create_periodic_ccl(comm));
    }
    PeriodicCCL* periodic_ccl() const noexcept {
        return device_ ? device_->ccl.get() : nullptr;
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
            gpu::sync(device_->queue);
            device_->coefficients.clear();
            device_->real_coefficients.clear();
            device_->coefficient_bytes=0;
            device_->coefficient_charge.release();
            device_->site_rights.clear();
            device_->right_bytes=0;
            device_->right_charge.release();
        }
#endif
    }
    void erase_coefficient(ChiCoeffKey key) {
#if DDLA_HAS_GPU
        if (!device_) return;
        auto& d=*device_;
        const bool any=d.coefficients.count(key) || d.real_coefficients.count(key) || d.site_rights.count(key);
        if (!any) return;
        gpu::sync(d.queue);
        if (auto it=d.coefficients.find(key); it!=d.coefficients.end()) {
            d.coefficient_bytes-=it->second.size()*sizeof(T);
            d.coefficients.erase(it);
        }
        if (auto it=d.real_coefficients.find(key); it!=d.real_coefficients.end()) {
            d.coefficient_bytes-=it->second.size()*sizeof(double);
            d.real_coefficients.erase(it);
        }
        if (auto it=d.site_rights.find(key); it!=d.site_rights.end()) {
            d.right_bytes-=it->second.bytes;
            d.site_rights.erase(it);
        }
        d.coefficient_charge.set(ChiBuffer::DeviceC,d.coefficient_bytes);
        d.right_charge.set(ChiBuffer::DeviceC,d.right_bytes);
#else
        (void)key;
#endif
    }
    // Agreed across the communicator after folding C. Separate from the G mirror test.
    bool real_c=false;
    bool uses_gpu() const {
#if DDLA_HAS_GPU
        return device_!=nullptr;
#else
        return false;
#endif
    }
#if DDLA_HAS_GPU
    gpu::Queue queue() const { return device_->queue; }
    // Upload the left panel of a site in bounded pinned chunks, keyed by (atom, version).
    const T* upload_left(ChiCoeffKey key,const T* host,std::size_t size) {
        auto& d=*device_;
        auto it=d.coefficients.find(key);
        if (it!=d.coefficients.end()) return it->second.data();
        ddla::vector<T> values(d.queue);
        values.resize(size);
        const std::size_t chunk=std::min<std::size_t>(size,std::max<std::size_t>(1,(64u<<20)/sizeof(T)));
        if (size) d.upload_stage.resize(chunk);
        for (std::size_t base=0;base<size;) {
            const auto n=std::min(size-base,chunk);
            std::copy_n(host+base,n,d.upload_stage.data());
            gpu::upload(n,d.upload_stage.data(),values.data()+base,d.queue);
            gpu::sync(d.queue);
            base+=n;
        }
        it=d.coefficients.emplace(key,std::move(values)).first;
        d.coefficient_bytes+=size*sizeof(T);
        d.coefficient_charge.set(ChiBuffer::DeviceC,d.coefficient_bytes);
        return it->second.data();
    }
    // Build the real cache entry once. Publish it only after the upload
    // succeeds. Bound the pinned host packing buffer independently of site size.
    const double* upload_real_left(ChiCoeffKey key,const T* src,std::size_t n) {
        auto& d=*device_;
        auto it=d.real_coefficients.find(key);
        if (it!=d.real_coefficients.end()) return it->second.data();
        ddla::vector<double> values(d.queue);
        values.resize(n);
        const std::size_t chunk=std::min<std::size_t>(n,1u<<20);
        if (n) d.real_stage.resize(chunk);
        ChiCharge pack(ChiBuffer::Scratch,chunk*sizeof(double));
        for (std::size_t base=0;base<n;) {
            const auto size=std::min(n-base,chunk);
            for (std::size_t i=0;i<size;++i) d.real_stage[i]=std::real(src[base+i]);
            gpu::upload(size,d.real_stage.data(),values.data()+base,d.queue);
            gpu::sync(d.queue);
            base+=size;
        }
        it=d.real_coefficients.emplace(key,std::move(values)).first;
        d.coefficient_bytes+=n*sizeof(double);
        d.coefficient_charge.set(ChiBuffer::DeviceC,d.coefficient_bytes);
        return it->second.data();
    }
    const double* real_left(ChiCoeffKey key,const T* src,std::size_t n) {
        auto& d=*device_;
        if (auto it=d.real_coefficients.find(key); it!=d.real_coefficients.end())
            return it->second.data();
        if (src) return upload_real_left(key,src,n);
#if GDLA_HAS_CHI0_KERNELS
        if (auto cit=d.coefficients.find(key); cit!=d.coefficients.end()) {
            ddla::vector<double> values(d.queue);
            values.resize(n);
            if (n) {
                ChiCopy desc{cit->second.data(),values.data(),{0,0,2},{0,0,1},{1,1,int(n)}};
                ddla::vector<ChiCopy> dev(d.queue);
                dev.resize(1);
                gpu::upload(1,&desc,dev.data(),d.queue);
                copy_chi_tiles(ddla::ddlaGetStream(d.queue),dev.data(),1,n,sizeof(double));
                gpu::sync(d.queue);
            }
            auto it=d.real_coefficients.emplace(key,std::move(values)).first;
            d.coefficient_bytes+=n*sizeof(double);
            d.coefficient_charge.set(ChiBuffer::DeviceC,d.coefficient_bytes);
            return it->second.data();
        }
#endif
        throw std::logic_error("Missing resident real C on device");
    }
    // The left panel of a site stays on the device while C is unchanged:
    // every X and Y panel of every batch and time point reads it.
    const T* resident_left(ChiCoeffKey key,const T* host,std::size_t size) {
        auto& d=*device_;
        if (auto it=d.coefficients.find(key); it!=d.coefficients.end())
            return it->second.data();
        if (host) return upload_left(key,host,size);
#if GDLA_HAS_CHI0_KERNELS
        if (auto rit=d.real_coefficients.find(key); rit!=d.real_coefficients.end()) {
            ddla::vector<T> values(d.queue);
            values.resize(size);
            if (size) {
                ddla::DDLA_CHECK(ddla::ddlaMemset(d.queue,values.data(),0,gpu::bytes<T>(size)));
                ChiCopy desc{rit->second.data(),values.data(),{0,0,1},{0,0,2},{1,1,int(size)}};
                ddla::vector<ChiCopy> dev(d.queue);
                dev.resize(1);
                gpu::upload(1,&desc,dev.data(),d.queue);
                copy_chi_tiles(ddla::ddlaGetStream(d.queue),dev.data(),1,size,sizeof(double));
                gpu::sync(d.queue);
            }
            auto it=d.coefficients.emplace(key,std::move(values)).first;
            d.coefficient_bytes+=size*sizeof(T);
            d.coefficient_charge.set(ChiBuffer::DeviceC,d.coefficient_bytes);
            return it->second.data();
        }
#endif
        throw std::logic_error("Missing resident C on device");
    }
    // Restore a site's left panel from device to host if a caller switches
    // between multiple named C fields after local host storage was released.
    void download_left(ChiCoeffKey key,std::size_t size,std::vector<T>& out) {
        auto& d=*device_;
        out.resize(size);
        if (!size) return;
        if (auto it=d.coefficients.find(key); it!=d.coefficients.end()) {
            gpu::download(size,it->second.data(),out.data(),d.queue);
            gpu::sync(d.queue);
            return;
        }
        if (auto rit=d.real_coefficients.find(key); rit!=d.real_coefficients.end()) {
            std::vector<double> tmp(size);
            gpu::download(size,rit->second.data(),tmp.data(),d.queue);
            gpu::sync(d.queue);
            for (std::size_t i=0;i<size;++i) out[i]=T(tmp[i]);
            return;
        }
        throw std::logic_error("Cannot restore C panel: missing on device");
    }
    void reserve_half_scratch(std::size_t max_nb,std::size_t max_nc) {
        auto& d=*device_;
        if (max_nb>d.right.capacity() || max_nc>d.result.capacity()) {
            gpu::sync(d.queue);
            if (max_nb>d.right.capacity() && d.right.capacity()) d.right.reset();
            if (max_nc>d.result.capacity() && d.result.capacity()) d.result.reset();
        }
        d.right.resize(max_nb);
        d.result.resize(max_nc);
        d.scratch_charge.set(ChiBuffer::DeviceScratch,(d.right.capacity()+d.result.capacity())*sizeof(T));
    }
    T* half_right_buffer(std::size_t nb) {
        auto& d=*device_;
        if (nb>d.right.capacity()) {
            gpu::sync(d.queue);
            if (d.right.capacity()) d.right.reset();
        }
        d.right.resize(nb);
        d.scratch_charge.set(ChiBuffer::DeviceScratch,(d.right.capacity()+d.result.capacity())*sizeof(T));
        return d.right.data();
    }
    T* half_gemm_device(int m,int n,int k,ChiCoeffKey key,const T* host_coeff) {
        auto& d=*device_;
        const auto q=d.queue;
        const auto nc=std::size_t(m)*n;
        if (nc>d.result.capacity()) {
            gpu::sync(q);
            if (d.result.capacity()) d.result.reset();
        }
        d.result.resize(nc);
        d.scratch_charge.set(ChiBuffer::DeviceScratch,(d.right.capacity()+d.result.capacity())*sizeof(T));
        // In column-major storage the interleaved real and imaginary
        // parts of the G panel form 2*n rows with the same real C.
        if (real_c && n<=std::numeric_limits<int>::max()/2) {
            const auto* lc=real_left(key,host_coeff,std::size_t(m)*k);
            ddla::gemm(q,'N','N',2*n,m,k,1.,reinterpret_cast<const double*>(d.right.data()),
                       2*n,lc,k,0.,reinterpret_cast<double*>(d.result.data()),2*n);
            return d.result.data();
        }
        const T* left=resident_left(key,host_coeff,std::size_t(m)*k);
        ddla::gemm(q,'N','N',n,m,k,T(1),d.right.data(),n,left,k,T(0),d.result.data(),n);
        return d.result.data();
    }
    T* half_to_device(int m,int n,int k,ChiCoeffKey key,const T* coefficient,const T* panel) {
        const auto nb=std::size_t(k)*n;
        T* dst=half_right_buffer(nb);
        gpu::upload(nb,panel,dst,device_->queue);
        return half_gemm_device(m,n,k,key,coefficient);
    }
    bool has_right(ChiCoeffKey key) const { return device_->site_rights.count(key)!=0; }
    // Cached right layouts of sites on device up to 512 MiB (LRU eviction).
    // The second member is true when the caller must fill it.
    std::pair<T*,bool> right_slot(ChiCoeffKey key,std::size_t size) {
        auto& d=*device_;
        if (auto it=d.site_rights.find(key); it!=d.site_rights.end()) {
            it->second.stamp=++d.right_clock;
            return {it->second.data.data(),false};
        }
        const std::size_t need=size*sizeof(T);
        if (!d.site_rights.empty() && d.right_bytes+need>Device::max_right_cache_bytes) {
            gpu::sync(d.queue);
            while (!d.site_rights.empty() && d.right_bytes+need>Device::max_right_cache_bytes) {
                auto victim=std::min_element(d.site_rights.begin(),d.site_rights.end(),
                    [](const auto& a,const auto& b) { return a.second.stamp<b.second.stamp; });
                d.right_bytes-=victim->second.bytes;
                d.site_rights.erase(victim);
            }
        }
        auto [it,inserted]=d.site_rights.try_emplace(key,d.queue);
        it->second.data.resize(size);
        it->second.bytes=it->second.data.capacity()*sizeof(T);
        it->second.stamp=++d.right_clock;
        d.right_bytes+=it->second.bytes;
        d.right_charge.set(ChiBuffer::DeviceC,d.right_bytes);
        return {it->second.data.data(),true};
    }
#endif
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
    int atom=-1;
    std::uint64_t version=0;
    bool on_device=false;
    int ao=0,aux=0,width=0;
    std::vector<ChiNeighbor> neighbors;
    std::vector<T> left,right;
    ChiCoeffKey coeff_key() const noexcept { return {atom,version}; }
    std::size_t panel_size() const noexcept { return std::size_t(aux)*ao*width; }
};

// Packs the C tiles of one atom, given in key order, into its left panel
// (aux, AO, partner AO). The right panel (aux, partner AO, AO) is built only
// on request: the host closures can gather it per neighbour instead, and the
// GPU builds its own copy on the device.
template<class T>
ChiSite<T> pack_chi_site(const std::vector<const std::pair<const Key,RI::Tensor<T>>*>& tiles,bool right) {
    ChiSite<T> a;
    for (const auto* tile:tiles) {
        const auto& c=tile->second;
        a.aux=int(c.shape[0]); a.ao=int(c.shape[1]);
        const int width=int(c.shape[2]);
        if (width>INT_MAX-a.width) throw std::length_error("Periodic chi0 AO panel too wide");
        a.neighbors.push_back({tile->first,a.width,width});
        a.width+=width;
    }
    const auto size=count({std::size_t(a.aux),std::size_t(a.ao),std::size_t(a.width)});
    a.left.resize(size);
    if (right) a.right.resize(size);
    const std::size_t rows=std::size_t(a.aux)*a.ao,width=std::size_t(a.width),ao=std::size_t(a.ao);
    // Neighbours fill disjoint columns of both panels.
    #pragma omp parallel for schedule(dynamic) if(tiles.size()>1)
    for (std::size_t n=0;n<tiles.size();++n) {
        const auto& e=a.neighbors[n];
        const T* src=tiles[n]->second.ptr();
        const std::size_t w=std::size_t(e.width);
        for (std::size_t row=0;row<rows;++row) {
            std::copy_n(src+row*w,w,a.left.data()+row*width+std::size_t(e.offset));
            if (!right) continue;
            const std::size_t u=row/ao,p=row%ao;
            for (std::size_t i=0;i<w;++i)
                a.right[(u*width+std::size_t(e.offset)+i)*ao+p]=src[row*w+i];
        }
    }
    return a;
}

// The shape of an atom whose C this rank does not hold: its neighbour keys,
// in key order as pack_chi_site lays them out, and their AO widths.
template<class T>
ChiSite<T> chi_site_shape(int aux,int ao,const std::vector<Key>& keys,const Basis& basis) {
    ChiSite<T> a;
    a.aux=aux; a.ao=ao;
    for (const auto& k:keys) {
        const int width=int(basis.at(k[1]));
        if (width>INT_MAX-a.width) throw std::length_error("Periodic chi0 AO panel too wide");
        a.neighbors.push_back({k,a.width,width});
        a.width+=width;
    }
    return a;
}

// X_A,K(V) = sum_(I,T) C_A,I(T) G_I,K(V-T).
// In the crossed term the right C uses G_K,I(T-V) with a plain transpose.
template<class T> struct ChiHalfPanel {
    const ChiSite<T>* site;
    int width;
    std::vector<ChiNeighbor> columns;
};

template<class T>
std::size_t chi_panel_words(const ChiHalfPanel<T>& panel) {
    return std::size_t(panel.site->aux)*panel.site->ao*panel.width;
}

// Greedily pack whole groups. When even an empty window cannot hold the
// first group, split only between its indivisible tasks. The arena or MPI
// count check still applies to the resulting window.
template<class Group,class Words>
std::size_t chi_x_window_end(std::size_t lo,std::size_t last,std::size_t budget,
                             Group group,Words words) {
    std::size_t hi=lo,held=0;
    while (hi<last) {
        const auto id=group(hi);
        auto end=hi;
        std::size_t block=0;
        do {
            const auto n=words(end);
            if (!fits_words(budget-held,block,n)) return hi==lo ? std::max(lo+1,end) : hi;
            block+=n;
        } while (++end<last && group(end)==id);
        held+=block;
        hi=end;
    }
    return hi;
}

// One agreed X window, before either MPI or device offsets are formed.
// A panel costs 2*rows*width*K real FLOPs (a common factor for complex),
// exchanges rows*width words. Keep the initial assignment
// unless the alternative reduces the critical rank without growing either
// the largest producer segment or the largest receive volume. All ranks
// already hold the same total X, and a panel stays indivisible.
template<class T>
std::vector<int> chi_producers(const std::vector<ChiHalfPanel<T>>& panels,
                               std::size_t lo,std::size_t hi,int ranks,std::size_t offset,
                               const std::vector<std::size_t>* initial=nullptr) {
    if (ranks<2 || hi-lo<=std::size_t(ranks)) return {};
    struct Load {
        double work=0;
        std::size_t words=0;
        void add(const ChiHalfPanel<T>& p) {
            const auto n=chi_panel_words(p);
            work+=2.*n*p.site->width;
            words+=n;
        }
    };
    std::vector<Load> baseline(ranks),balanced(ranks);
    using Entry=std::pair<double,int>;
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> next;
    for (int r=0;r<ranks;++r) next.emplace(0,r);
    std::vector<int> owners;
    owners.reserve(hi-lo);
    for (auto i=lo;i<hi;++i) {
        baseline[initial ? (*initial)[i-lo] : (offset+i-lo)%ranks].add(panels[i]);
        const int r=next.top().second;
        next.pop();
        balanced[r].add(panels[i]);
        next.emplace(balanced[r].work,r);
        owners.push_back(r);
    }
    auto peak=[](const auto& loads) {
        Load result;
        for (const auto& l:loads) {
            result.work=std::max(result.work,l.work);
            result.words=std::max(result.words,l.words);
        }
        return result;
    };
    const auto before=peak(baseline),after=peak(balanced);
    if (after.work>=before.work || after.words>before.words) return {};
    auto smallest=[](const auto& loads) {
        return std::min_element(loads.begin(),loads.end(),
            [](const Load& a,const Load& b){ return a.words<b.words; })->words;
    };
    if (smallest(balanced)<smallest(baseline)) return {};
    return owners;
}

// Appends the sorted keys (A,K,V) of site a as panels of up to max_width AO
// columns, which bounds the translation expansion of G. With one_partner a
// panel holds a single partner atom K, so GPU X batches can end at K; the
// other panels span partners, which keeps them wide when K has few images.
template<class T,class It>
void append_chi_panels(const ChiSite<T>& a,It it,It end,const Basis& ao,std::vector<ChiHalfPanel<T>>& panels,
                       bool one_partner=false,int max_width=256) {
    while (it!=end) {
        ChiHalfPanel<T> panel{&a,0,{}};
        do {
            const int width=int(ao.at((*it)[1]));
            if (panel.width && (width>max_width-panel.width || (one_partner && (*it)[1]!=panel.columns.back().key[1])))
                break;
            panel.columns.push_back({*it++,panel.width,width});
            panel.width+=width;
        } while (it!=end && panel.width<max_width);
        panels.push_back(std::move(panel));
    }
}

// Compact only within the original round/batch. A representative may
// be screened, outside the demand set or in a different arena window.
template<class T>
std::vector<ChiHalfPanel<T>> chi_x_sources(const std::vector<ChiHalfPanel<T>>& panels,
        std::size_t lo,std::size_t hi,const Basis& ao,const ChiXStars& stars,std::vector<Key>& images,
        int max_width=256) {
    std::set<Key> available;
    for (auto i=lo;i<hi;++i)
        for (const auto& col:panels[i].columns) available.insert(col.key);
    std::vector<ChiHalfPanel<T>> result;
    for (auto i=lo;i<hi;) {
        const auto* a=panels[i].site;
        std::vector<Key> direct;
        do {
            for (const auto& col:panels[i].columns) {
                const auto* source=stars.source(col.key);
                if (source && available.count(*source)) images.push_back(col.key);
                else direct.push_back(col.key);
            }
        } while (++i<hi && panels[i].site==a);
        append_chi_panels(*a,direct.begin(),direct.end(),ao,result,false,max_width);
    }
    return result;
}

// Trace the two closures back to X. The crossed product reads X_AB(R);
// direct G_AB(R) also reads X_AJ(R+T) for each C_BJ(T), even outside
// the output sector. Shared panels must use the same union on every rank.
inline std::set<Key> chi_required_x(const std::vector<std::set<Key>>& outputs,int rank,bool shared,
        const std::map<int,std::vector<Key>>& c_by_atom,const Directory& outer,Cell period) {
    std::set<Key> required;
    for (std::size_t r=0;r<outputs.size();++r) {
        if (!shared && r!=std::size_t(rank)) continue;
        for (const auto& k:outputs[r]) {
            required.insert(k);
            if (!outer.count(k)) continue;
            for (const auto& c:c_by_atom.at(k[1]))
                required.insert(key(k[0],c[1],displacement(cell(k),cell(c),{},period)));
        }
    }
    return required;
}

template<class T>
std::set<Key> chi_reachable_columns(const ChiSite<T>& a,int atom,const ChiTiles<T>& gs,
                                    Cell period,bool reverse,const std::set<Key>& required) {
    std::set<Key> keys;
    for (const auto& col:required) {
        if (col[0]!=atom) continue;
        const auto found=std::any_of(a.neighbors.begin(),a.neighbors.end(),[&](const auto& e) {
            const auto delta=reverse?displacement(cell(e.key),{},cell(col),period):
                                     displacement(cell(col),{},cell(e.key),period);
            const auto g=reverse?key(col[1],e.key[1],delta):key(e.key[1],col[1],delta);
            return gs.count(g)>0;
        });
        if (found) keys.insert(col);
    }
    return keys;
}

// Both host rounds and resident batches use the same reachable columns.
template<class T,class Emit>
void visit_chi_columns(const std::map<int,ChiSite<T>>& sites,const ChiTiles<T>& gs,
        const std::set<int>& active,Cell period,bool reverse,const std::set<Key>* required,Emit emit) {
    const ChiTiles<T> empty;
    const CGSupport support(required?empty:gs,period,reverse);
    for (int atom:active) {
        const auto& a=sites.at(atom);
        std::set<Key> keys;
        if (required) keys=chi_reachable_columns(a,atom,gs,period,reverse,*required);
        else support.visit(a.neighbors,[](const ChiNeighbor& e)->const Key& { return e.key; },
                           [&](const Key& k) { keys.insert(k); });
        emit(atom,a,keys);
    }
}

template<class T>
std::vector<ChiHalfPanel<T>> chi_half_panels(const std::map<int,ChiSite<T>>& sites,
        const ChiTiles<T>& gs,const std::set<int>& active,const Basis& ao,Cell period,bool reverse,
        const std::set<Key>* required=nullptr,bool one_partner=false,int max_width=256) {
    std::vector<ChiHalfPanel<T>> panels;
    visit_chi_columns(sites,gs,active,period,reverse,required,[&](int,const auto& a,const auto& keys) {
        append_chi_panels(a,keys.begin(),keys.end(),ao,panels,one_partner,max_width);
    });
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

// Writes column ci of the product x (rows x width) of panel i to target(i,ci).
template<class T,class Target>
void chi_half_scatter(const ChiHalfPanel<T>& task,std::size_t i,const T* x,bool reverse,Target& target) {
    const auto& a=*task.site;
    const int n=task.width;
    const auto rows=count({std::size_t(a.aux),std::size_t(a.ao)});
    for (std::size_t ci=0;ci<task.columns.size();++ci) {
        const auto& col=task.columns[ci];
        T* dst=target(i,ci);
        if (reverse) {
            for (int r=0;r<rows;++r)
                std::copy_n(x+std::size_t(r)*n+col.offset,col.width,dst+std::size_t(r)*col.width);
        } else {
            for (int u=0;u<a.aux;++u) for (int j=0;j<col.width;++j) for (int p=0;p<a.ao;++p)
                dst[(std::size_t(u)*col.width+j)*a.ao+p]=x[(std::size_t(u)*a.ao+p)*n+col.offset+j];
        }
    }
}

// Computes the listed panels on the host and writes column ci of panel i to
// target(i,ci). X tiles are (aux, partner AO, AO) and Y tiles (aux, AO, partner AO).
// Every product runs inside the thread team, one BLAS thread per call, so the
// speed does not depend on how the BLAS library is threaded. With at least one
// panel per thread the threads take whole panels. With fewer (a round split
// over many ranks) the panels are packed first and the threads share their
// products in row slabs; the buffers are then those of the panels, at most
// one per thread as before.
template<class T,class Target>
void chi_half_compute(const std::vector<ChiHalfPanel<T>>& panels,const std::vector<std::size_t>& tasks,
                      const ChiTiles<T>& gs,Cell period,bool reverse,Target&& target) {
    if (tasks.empty()) return;
    for (const auto i:tasks)
        if (panels[i].site->left.empty()) throw std::logic_error("Periodic chi0 half product of an atom whose C is not held");
    ChiWorkerErrors errors;
#ifdef _OPENMP
    const std::size_t threads=std::size_t(omp_get_max_threads());
#else
    const std::size_t threads=1;
#endif
    if (tasks.size()>=threads) {
        #pragma omp parallel if(tasks.size()>1)
        {
            std::vector<T> panel,x;
            ChiCharge charge;
            #pragma omp for schedule(dynamic)
            for (std::size_t ti=0;ti<tasks.size();++ti) {
                errors.run([&] {
                    const auto i=tasks[ti];
                    const auto& task=panels[i];
                    const auto& a=*task.site;
                    const int n=task.width;
                    const auto rows=count({std::size_t(a.aux),std::size_t(a.ao)});
                    pack_chi_half(task,gs,period,reverse,panel);
                    x.resize(std::size_t(rows)*n);
                    charge.set(ChiBuffer::Scratch,(panel.capacity()+x.capacity())*sizeof(T));
                    gemm(false,false,rows,n,a.width,a.left.data(),panel.data(),x.data());
                    chi_half_scatter(task,i,x.data(),reverse,target);
                });
            }
        }
        errors.rethrow();
        return;
    }
    // Reserve before the team starts, so that only this thread can fail to allocate.
    std::vector<std::vector<T>> packed(tasks.size()),xs(tasks.size());
    std::size_t bytes=0;
    for (std::size_t ti=0;ti<tasks.size();++ti) {
        const auto& task=panels[tasks[ti]];
        const auto& a=*task.site;
        const auto rows=std::size_t(count({std::size_t(a.aux),std::size_t(a.ao)}));
        packed[ti].reserve(std::size_t(a.width)*std::size_t(task.width));
        xs[ti].reserve(rows*std::size_t(task.width));
        bytes+=(packed[ti].capacity()+xs[ti].capacity())*sizeof(T);
    }
    ChiCharge charge;
    charge.set(ChiBuffer::Scratch,bytes);
    // A few slabs per thread balance panels of different widths.
    const std::size_t slabs=(4*threads+tasks.size()-1)/tasks.size();
    #pragma omp parallel
    {
        #pragma omp for schedule(dynamic)
        for (std::size_t ti=0;ti<tasks.size();++ti)
            errors.run([&] {
                const auto& task=panels[tasks[ti]];
                pack_chi_half(task,gs,period,reverse,packed[ti]);
                xs[ti].resize(std::size_t(task.site->aux)*task.site->ao*std::size_t(task.width));
            });
        #pragma omp for schedule(dynamic)
        for (std::size_t item=0;item<tasks.size()*slabs;++item) {
            const auto ti=item/slabs;
            const auto& task=panels[tasks[ti]];
            const auto& a=*task.site;
            const std::size_t rows=std::size_t(a.aux)*a.ao,step=(rows+slabs-1)/slabs;
            const std::size_t lo=std::min(rows,item%slabs*step),hi=std::min(rows,lo+step);
            if (lo<hi && xs[ti].size()==rows*std::size_t(task.width))
                gemm(false,false,int(hi-lo),task.width,a.width,a.left.data()+lo*std::size_t(a.width),
                     packed[ti].data(),xs[ti].data()+lo*std::size_t(task.width));
        }
        #pragma omp for schedule(dynamic)
        for (std::size_t ti=0;ti<tasks.size();++ti)
            errors.run([&] { chi_half_scatter(panels[tasks[ti]],tasks[ti],xs[ti].data(),reverse,target); });
    }
    errors.rethrow();
}

// Both signs can share a plan only if their screened directories,
// including owners, agree. Values are always packed afresh for each sign.
template<class T> struct ChiSignGroup {
    const ChiTiles<T>& first_inner;
    const ChiTiles<T>& first_outer;
    bool paired;
    int size() const { return paired ? 2 : 1; }
    const ChiTiles<T>& inner(int i) const { return i ? first_outer : first_inner; }
    const ChiTiles<T>& outer(int i) const { return i ? first_inner : first_outer; }
};

// Crossed Y has one destination per column, overwritten on every sign.
template<class T> class ChiHalfY {
    std::vector<ChiHalfPanel<T>> panels_;
    std::vector<std::vector<T*>> dsts_;
    std::vector<std::size_t> tasks_;
    ChiTiles<T> tiles_;
    ChiCharge charge_;
public:
    void plan(std::vector<ChiHalfPanel<T>> panels) {
        panels_=std::move(panels);
        dsts_.resize(panels_.size());
        tasks_.resize(panels_.size());
        for (std::size_t i=0;i<panels_.size();++i) {
            tasks_[i]=i;
            const auto& a=*panels_[i].site;
            for (const auto& col:panels_[i].columns) {
                const RI::Shape_Vector shape{std::size_t(a.aux),std::size_t(a.ao),std::size_t(col.width)};
                dsts_[i].push_back(tiles_.try_emplace(col.key,shape).first->second.ptr());
            }
        }
        charge_.set(ChiBuffer::Y,tile_bytes(tiles_));
        ChiMemoryLedger::instance().mark("y_allocated");
    }
    const ChiTiles<T>& compute(const ChiTiles<T>& gs,Cell period) {
        ChiTimer timer(ChiPhase::YBuild);
        chi_half_compute(panels_,tasks_,gs,period,true,[&](std::size_t i,std::size_t ci) { return dsts_[i][ci]; });
        return tiles_;
    }
};

// Words of T in the buffer budget named by the environment variable, given
// in MiB (fractions allowed), or fallback_mib when it is unset. The whole
// value must be a finite positive number. A budget beyond 2^62 words is
// clamped there, and any positive budget holds at least one word.
// set_parallel parses the budgets inside its failure agreement.
template<class T>
std::size_t chi_budget_words(const char* name,double fallback_mib) {
    double mib=fallback_mib;
    if (const char* value=std::getenv(name)) {
        char* end=nullptr;
        errno=0;
        mib=std::strtod(value,&end);
        if (end==value || *end!='\0' || errno==ERANGE || !std::isfinite(mib) || !(mib>0))
            throw std::invalid_argument(std::string(name)+" must be a finite positive number of MiB");
    }
    constexpr double most=4611686018427387904.0;  // 2^62
    const double words=mib*(1024.0*1024.0/double(sizeof(T)));
    return words>=most ? std::size_t(most) : std::max<std::size_t>(1,std::size_t(words));
}

// Panels of the direct half X, cut into rounds of at most budget words. The
// keys X_A,K(V) are grouped by translation V, in the order of the flat index
// over the period, so every round carries a share of each output's
// neighbours. Only translations that hold keys are visited. A translation
// joins the current round while it fits. One larger than the budget starts a
// round and is cut between its tiles, partner atom K by partner atom, so each
// of its rounds still feeds every left atom and the closure keeps all outputs
// (and threads) busy; only a single tile larger than the budget makes a round
// exceed it. Inside a round the panels follow
// chi_half_panels: by left atom, then (K,V), through append_chi_panels.
// ends[r] is one past the last panel of round r. With a single round the
// panels are those of chi_half_panels.
template<class T>
std::vector<ChiHalfPanel<T>> chi_x_panels(const std::map<int,ChiSite<T>>& sites,const ChiTiles<T>& gs,
        const std::set<int>& active,const Basis& ao,Cell period,std::size_t budget,
        std::vector<std::size_t>& ends,const std::set<Key>* required=nullptr) {
    // Use the same ordered task stream as the resident planner. Most
    // supports fit in one round and need no regrouping by translation.
    ends.clear();
    auto panels=chi_half_panels(sites,gs,active,ao,period,false,required);
    std::size_t held=0;
    for (const auto& panel:panels) {
        const auto n=chi_panel_words(panel);
        if (!fits_words(budget,held,n)) {
            std::vector<Key> tasks;
            for (const auto& p:panels)
                for (const auto& col:p.columns) tasks.push_back(col.key);
            panels.clear();
            // The flat cell index follows canonical lexicographic order.
            std::sort(tasks.begin(),tasks.end(),[](const Key& x,const Key& y) {
                if (cell(x)!=cell(y)) return cell(x)<cell(y);
                return x[1]!=y[1] ? x[1]<y[1] : x[0]<y[0];
            });
            for (std::size_t lo=0;lo<tasks.size();) {
                const auto hi=chi_x_window_end(lo,tasks.size(),budget,
                    [&](auto i) { return cell(tasks[i]); },[&](auto i) {
                        const auto& a=sites.at(tasks[i][0]);
                        return std::size_t(a.aux)*a.ao*ao.at(tasks[i][1]);
                    });
                auto it=tasks.begin()+lo,last=tasks.begin()+hi;
                std::sort(it,last);
                while (it!=last) {
                    const auto first=it;
                    const int atom=(*it)[0];
                    do { ++it; } while (it!=last && (*it)[0]==atom);
                    append_chi_panels(sites.at(atom),first,it,ao,panels);
                }
                ends.push_back(panels.size());
                lo=hi;
            }
            return panels;
        }
        held+=n;
    }
    if (!panels.empty()) ends.push_back(panels.size());
    return panels;
}

// The least loaded of the allowed ranks, the first of them on ties.
inline std::size_t chi_least_loaded(const std::vector<int>& allowed,const std::vector<std::size_t>& load) {
    auto p=std::size_t(allowed.front());
    for (const int q:allowed)
        if (load[std::size_t(q)]<load[p]) p=std::size_t(q);
    return p;
}

// Assign one exchange window before choosing host or device offsets.
// A mixed-atom round starts with the longest GEMMs first. A contiguous
// atom window starts cyclically on the ranks that hold its C. In both
// cases chi_producers can improve load without growing the largest
// producer segment or the largest receive volume.
using ChiHolders=std::map<int,std::vector<int>>;
enum class ChiWindow { Mixed, Atom };

template<class T>
std::size_t assign_chi_panel(const ChiHalfPanel<T>& panel,const ChiHolders* holders,
                             std::vector<std::size_t>& load,std::size_t cost) {
    const auto p=holders ? chi_least_loaded(holders->at(panel.columns.front().key[0]),load)
                         : std::size_t(std::min_element(load.begin(),load.end())-load.begin());
    load[p]+=cost;
    return p;
}

template<class T,class Emit>
void assign_chi_window(const std::vector<ChiHalfPanel<T>>& panels,std::size_t lo,std::size_t hi,
                       int ranks,const ChiHolders* holders,ChiWindow window,std::size_t offset,
                       Emit emit) {
    if (lo==hi) return;
    std::vector<std::size_t> initial;
    const std::vector<int>* eligible=nullptr;
    if (window==ChiWindow::Mixed) {
        auto cost=[&](std::size_t i) {
            return chi_panel_words(panels[i])*panels[i].site->width;
        };
        std::vector<std::size_t> order(hi-lo),load(std::size_t(ranks),0);
        std::iota(order.begin(),order.end(),lo);
        std::sort(order.begin(),order.end(),[&](std::size_t x,std::size_t y) {
            const auto cx=cost(x),cy=cost(y);
            return cx!=cy ? cx>cy : x<y;
        });
        initial.resize(hi-lo);
        for (auto i:order) initial[i-lo]=assign_chi_panel(panels[i],holders,load,cost(i));
        // Per-atom eligibility forbids reassigning to arbitrary ranks.
        if (holders) {
            for (auto i=lo;i<hi;++i) emit(i,initial[i-lo]);
            return;
        }
    } else if (holders) {
        eligible=&holders->at(panels[lo].columns.front().key[0]);
    }
    const int n=eligible ? int(eligible->size()) : ranks;
    const auto owners=chi_producers(panels,lo,hi,n,offset,initial.empty() ? nullptr : &initial);
    for (auto i=lo;i<hi;++i) {
        const auto slot=!owners.empty() ? std::size_t(owners[i-lo])
                       : !initial.empty() ? initial[i-lo] : (offset+i-lo)%n;
        emit(i,eligible ? std::size_t((*eligible)[slot]) : slot);
    }
}

// Holds one round of direct X tiles. Each panel of a round is computed by one
// rank (see produce) into that rank's segment; the segments follow rank
// order, so one in-place MPI_Allgatherv completes the round on every rank.
// Each rank thus receives every X tile once, as before, but holds only the
// largest round instead of all of X.
template<class T> class ChiXRounds {
    const ChiXStars* stars_=nullptr;
    std::vector<std::vector<Key>> images_;
    std::vector<ChiXJob> jobs_;
    std::vector<ChiHalfPanel<T>> panels_;
    std::vector<std::size_t> ends_,column_,mine_,producer_;
    // Ranks allowed to produce each left atom's panels; null allows every rank.
    const std::map<int,std::vector<int>>* producers_=nullptr;
    std::vector<T> buffer_;
    std::vector<int> counts_,displs_;
    std::vector<std::pair<Key,std::size_t>> index_;
    ChiCharge charge_;
    std::size_t words(std::size_t i) const {
        return chi_panel_words(panels_[i]);
    }
    std::size_t first(std::size_t r) const { return r ? ends_[r-1] : 0; }
public:
    std::size_t rounds() const { return ends_.size(); }
    std::size_t panels() const { return panels_.size(); }
    std::size_t capacity_bytes() const { return buffer_.size()*sizeof(T); }
    // Allocates the largest round up front so that later steps cannot fail locally.
    // producers, if given, lists for each left atom the ranks that may produce
    // its panels (the ranks holding its C); it must outlive the rounds.
    void plan(std::vector<ChiHalfPanel<T>> panels,std::vector<std::size_t> ends,int ranks,
              const Basis* ao=nullptr,const ChiXStars* stars=nullptr,
              const std::map<int,std::vector<int>>* producers=nullptr) {
        panels_=std::move(panels);
        ends_=std::move(ends);
        producers_=producers;
        std::size_t most=0;
        for (std::size_t r=0;r<ends_.size();++r) {
            std::size_t n=0;
            for (std::size_t i=first(r);i<ends_[r];++i) n+=words(i);
            most=std::max(most,n);
        }
        if (most>std::size_t(INT_MAX)) throw std::length_error("Periodic chi0 X round exceeds MPI counts");
        stars_=stars;
        if (stars_) {
            auto full=std::move(panels_);
            panels_.clear();
            images_.clear();
            std::size_t lo=0;
            for (auto& end:ends_) {
                auto direct=chi_x_sources(full,lo,end,*ao,*stars_,images_.emplace_back());
                lo=end;
                for (auto& p:direct) panels_.push_back(std::move(p));
                end=panels_.size();
            }
        }
        buffer_.resize(most);
        charge_.set(ChiBuffer::XRound,buffer_.capacity()*sizeof(T));
        counts_.assign(std::size_t(ranks),0);
        displs_.assign(std::size_t(ranks),0);
    }
    // Lays out round r and computes this rank's panels into its segment.
    void produce(std::size_t r,const ChiTiles<T>& gs,Cell period,int rank,int ranks) {
        const std::size_t lo=first(r),hi=ends_[r];
        producer_.resize(hi-lo);
        assign_chi_window(panels_,lo,hi,ranks,producers_,ChiWindow::Mixed,0,
                          [&](auto i,auto p) { producer_[i-lo]=p; });
        std::fill(counts_.begin(),counts_.end(),0);
        for (std::size_t i=lo;i<hi;++i) counts_[producer_[i-lo]]+=int(words(i));
        for (int p=1;p<ranks;++p) displs_[p]=displs_[p-1]+counts_[p-1];
        column_.clear(); mine_.clear(); index_.clear();
        std::vector<std::size_t> next(displs_.begin(),displs_.end());
        std::vector<std::size_t> start(hi-lo+1,0);
        for (std::size_t i=lo;i<hi;++i) {
            const auto producer=producer_[i-lo];
            const auto& a=*panels_[i].site;
            start[i-lo]=column_.size();
            for (const auto& col:panels_[i].columns) {
                column_.push_back(next[producer]);
                index_.push_back({col.key,next[producer]});
                next[producer]+=std::size_t(a.aux)*a.ao*col.width;
            }
            if (int(producer)==rank) mine_.push_back(i);
        }
        std::sort(index_.begin(),index_.end());
        if (stars_) {
            jobs_.clear();
            std::size_t tail=displs_.back()+counts_.back();
            for (const auto& k:images_[r]) {
                const auto src=find(*stars_->source(k))-buffer_.data();
                const auto& job=jobs_.emplace_back(stars_->job(k,src,tail));
                tail+=job.dim[0]*job.dim[1]*job.dim[2];
            }
            for (std::size_t i=0;i<jobs_.size();++i) index_.push_back({images_[r][i],jobs_[i].dst});
            std::sort(index_.begin(),index_.end());
        }
        chi_half_compute(panels_,mine_,gs,period,false,[&](std::size_t i,std::size_t ci) {
            return buffer_.data()+column_[start[i-lo]+ci];
        });
    }
    std::size_t restore() {
        if (stars_) stars_->restore(buffer_.data(),jobs_);
        return jobs_.size();
    }
    // Collective over comm. Returns false when the MPI call failed on this rank.
    bool exchange(MPI_Comm comm) {
        return MPI_Allgatherv(MPI_IN_PLACE,0,MPI_DATATYPE_NULL,buffer_.data(),counts_.data(),
                              displs_.data(),datatype<T>(),comm)==MPI_SUCCESS;
    }
    const T* find(const Key& k) const {
        const auto it=std::lower_bound(index_.begin(),index_.end(),k,
                                       [](const auto& e,const Key& key) { return e.first<key; });
        return it!=index_.end() && it->first==k ? buffer_.data()+it->second : nullptr;
    }
};

// Thread-private closure buffers, kept for the whole call.
template<class T> struct ChiCloseScratch {
    std::vector<T> f,right;
    ChiCharge charge;
};

// Adds the terms of output k=(A,B,R) whose X tiles find() returns.
// Direct: every neighbour C_B,J(T') with X_A,J(R+T') gives F = X G_AB(R),
// (aux_A x ao_J ao_B), and out += F C_B,J(T')^T. The right C is a column
// window of b.right when the site keeps it, else gathered from b.left. The
// scratch is one neighbour wide, so it no longer grows with the cell count.
// Crossed: out += X_A,B(R) Y_B,A(-R)^T. Returns whether out holds a value.
template<class T,class Find>
bool chi_close(const Key& k,const ChiSite<T>& a,const ChiSite<T>& b,Cell period,Find&& find,
               const T* g,const T* y,T* out,bool have,ChiCloseScratch<T>& s) {
    const int u=a.aux,p=a.ao,v=b.aux,q=b.ao;
    if (g && b.left.empty() && b.right.empty())
        throw std::logic_error("Periodic chi0 closure of an atom whose C is not held");
    if (g) {
        const std::size_t stride=std::size_t(b.width)*q;
        for (const auto& e:b.neighbors) {
            const T* x=find(key(k[0],e.key[1],displacement(cell(k),cell(e.key),{},period)));
            if (!x) continue;
            const std::size_t w=std::size_t(e.width);
            const int inner=count({w,std::size_t(q)});
            const std::size_t f_words=std::size_t(u)*inner,right_words=b.right.empty()?std::size_t(v)*inner:0;
            if (s.f.size()<f_words || s.right.size()<right_words) {
                s.f.resize(std::max(s.f.size(),f_words));
                s.right.resize(std::max(s.right.size(),right_words));
                s.charge.set(ChiBuffer::Scratch,(s.f.capacity()+s.right.capacity())*sizeof(T));
            }
            gemm(false,false,count({std::size_t(u),w}),q,p,x,g,s.f.data());
            const T* c=nullptr;
            int ldc=int(stride);
            if (!b.right.empty()) {
                c=b.right.data()+std::size_t(e.offset)*q;
            } else {
                for (int r=0;r<v;++r) for (int t=0;t<q;++t) {
                    const T* src=b.left.data()+(std::size_t(r)*q+t)*b.width+std::size_t(e.offset);
                    T* dst=s.right.data()+std::size_t(r)*inner+t;
                    for (std::size_t i=0;i<w;++i) dst[i*std::size_t(q)]=src[i];
                }
                c=s.right.data();
                ldc=inner;
            }
            RI::Blas_Interface::gemm('N','T',u,v,inner,T(1),s.f.data(),inner,c,ldc,have?T(1):T(0),out,v);
            have=true;
        }
    }
    if (y) {
        if (const T* x=find(k)) {
            gemm(false,true,u,v,count({std::size_t(p),std::size_t(q)}),x,y,out,have);
            have=true;
        }
    }
    return have;
}

#if DDLA_HAS_GPU
#if GDLA_HAS_CHI0_KERNELS
// 2-slot async double-buffered ChiCopy launcher using pinned host staging.
class ChiCopyBatch {
    struct Slot {
        gpu::Queue queue;
        PinnedHostBuffer<ChiCopy> host;
        ddla::vector<ChiCopy> device;
        ddla::ddlaEvent_t done=nullptr;
        bool in_flight=false;
        explicit Slot(gpu::Queue q) : queue(q),host(q),device(q) {
            ddla::DDLA_CHECK(ddla::ddlaEventCreate(queue,&done));
        }
        Slot(const Slot&)=delete;
        Slot& operator=(const Slot&)=delete;
        ~Slot() {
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
        void record() {
            ddla::DDLA_CHECK(ddla::ddlaEventRecord(queue,done));
            in_flight=true;
        }
    };
    gpu::Queue queue_;
    std::array<Slot,2> slots_;
    std::size_t cur_=0;
    std::vector<ChiCopy> stage_;
    std::size_t largest_=0;
public:
    explicit ChiCopyBatch(gpu::Queue queue) : queue_(queue),slots_{Slot(queue),Slot(queue)} {}
    void clear() { stage_.clear(); largest_=0; }
    std::size_t size() const { return stage_.size(); }
    void discard_from(std::size_t start) { stage_.resize(start); }
    void add(ChiCopy copy) {
        largest_=std::max(largest_,std::size_t(copy.extent[0])*copy.extent[1]*copy.extent[2]);
        stage_.push_back(copy);
    }
    void launch(int scalar_bytes) {
        if (stage_.empty()) return;
        auto& s=slots_[cur_];
        cur_^=1;
        s.wait();
        s.host.resize(stage_.size());
        std::copy(stage_.begin(),stage_.end(),s.host.data());
        if (stage_.size()>s.device.capacity() && s.device.capacity()) s.device.reset();
        s.device.resize(stage_.size());
        gpu::upload(stage_.size(),s.host.data(),s.device.data(),queue_);
        copy_chi_tiles(ddla::ddlaGetStream(queue_),s.device.data(),stage_.size(),largest_,scalar_bytes);
        s.record();
    }
    void mark_synced() noexcept {
        for (auto& s:slots_) s.in_flight=false;
        cur_=0;
    }
};
#endif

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
    void allocate(std::size_t words) {
        if (words>data_.capacity() && data_.capacity()) data_.reset();
        data_.resize(words);
        charge_.set(words*sizeof(T));
    }
    void release_charge() noexcept { charge_.release(); }
    T* data() { return data_.data(); }
    T* find(const Layout& layout,const Key& key) {
        const auto it=layout.offsets.find(key);
        return it==layout.offsets.end() ? nullptr : data_.data()+it->second;
    }
    T* at(const Layout& layout,const Key& key) { return data_.data()+layout.offsets.at(key); }
};

// Device-resident periodic chi0 closures, persisted across time points so
// arenas, pinned buffers and descriptor slots are reused without churn.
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
    struct GemmSlot {
        gpu::Queue queue;
        BatchGemm<T> gemm;
        ddla::ddlaEvent_t done=nullptr;
        bool in_flight=false;
        explicit GemmSlot(gpu::Queue q) : queue(q),gemm(q) {
            ddla::DDLA_CHECK(ddla::ddlaEventCreate(queue,&done));
        }
        GemmSlot(const GemmSlot&)=delete;
        GemmSlot& operator=(const GemmSlot&)=delete;
        ~GemmSlot() {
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
        void record() {
            ddla::DDLA_CHECK(ddla::ddlaEventRecord(queue,done));
            in_flight=true;
        }
    };
    using Sites=std::map<int,ChiSite<T>>;
    static constexpr std::size_t scratch_limit=192*1024*1024/sizeof(T);
    static constexpr std::size_t batch_limit=256;

    ChiProducts<T>& blas_;
    gpu::Queue queue_;
    ddla::vector<T> output_,left_,tmp_;
    ChiResidentField<T> x_field_,y_field_;
    ddla::vector<T> dev_pos_g_,dev_neg_g_;
    PinnedHostBuffer<T> host_g_stage_,host_download_;
    ChiCharge output_charge_,scratch_charge_,host_charge_;
    std::array<GemmSlot,2> first_;
    std::size_t first_cur_=0;
#if GDLA_HAS_CHI0_KERNELS
    ChiCopyBatch copies_,pack_copies_,transposes_,split_;
    ddla::vector<ChiXJob> jobs_;
    ddla::vector<ChiXRow> rows_;
    ddla::vector<ChiXEntry> entries_;
    const ChiXStars* uploaded_stars_=nullptr;
#endif
    std::vector<Output> outputs_;
    const char* shared_x_transport_=nullptr;
    bool pending_=false;

    void sync() {
        gpu::sync(queue_);
        pending_=false;
        for (auto& s:first_) s.in_flight=false;
        first_cur_=0;
#if GDLA_HAS_CHI0_KERNELS
        copies_.mark_synced();
        pack_copies_.mark_synced();
        transposes_.mark_synced();
        split_.mark_synced();
#endif
    }
    GemmSlot& acquire_first() {
        auto& s=first_[first_cur_];
        first_cur_^=1;
        s.wait();
        return s;
    }
public:
    explicit ChiDeviceClosures(ChiProducts<T>& blas)
        : blas_(blas),queue_(blas.queue()),output_(queue_),left_(queue_),tmp_(queue_),
          x_field_(queue_,ChiBuffer::DeviceX),y_field_(queue_,ChiBuffer::DeviceY),
          dev_pos_g_(queue_),dev_neg_g_(queue_),
          host_g_stage_(queue_),host_download_(queue_),
          first_{GemmSlot(queue_),GemmSlot(queue_)}
#if GDLA_HAS_CHI0_KERNELS
          ,copies_(queue_),pack_copies_(queue_),transposes_(queue_),split_(queue_),
          jobs_(queue_),rows_(queue_),entries_(queue_)
#endif
    {}
    const char* shared_x_transport() const noexcept { return shared_x_transport_; }
    void invalidate_stars() noexcept {
#if GDLA_HAS_CHI0_KERNELS
        uploaded_stars_=nullptr;
#endif
    }
    void end_call() noexcept {
        if (pending_) (void)ddla::ddlaSynchronize(queue_);
        pending_=false;
        for (auto& s:first_) s.in_flight=false;
        first_cur_=0;
#if GDLA_HAS_CHI0_KERNELS
        copies_.mark_synced();
        pack_copies_.mark_synced();
        transposes_.mark_synced();
        split_.mark_synced();
#endif
        outputs_.clear();
        x_field_.release_charge();
        y_field_.release_charge();
        output_charge_.release();
        scratch_charge_.release();
        host_charge_.release();
    }
    ~ChiDeviceClosures() {
        end_call();
    }
    // output_limit caps the device words of the outputs a rank owns
    // (LIBGDLA_PERIODIC_CHI0_DEVICE_OUT_MIB). Returns false if they do not fit.
    bool begin(const std::vector<Key>& local,const Sites& sites,std::size_t output_limit) {
        outputs_.clear();
        outputs_.reserve(local.size());
        shared_x_transport_=nullptr;
        std::size_t size=0;
        for (const auto& k:local) {
            Output out{&k,&sites.at(k[0]),&sites.at(k[1]),size};
            if (!fits_words(output_limit,size,out.size())) {
                outputs_.clear();
                return false;
            }
            outputs_.push_back(out);
            size+=out.size();
        }
        if (size>output_.capacity() && output_.capacity()) output_.reset();
        output_.resize(size);
        output_charge_.set(ChiBuffer::DeviceOut,size*sizeof(T));
        if (size) {
            pending_=true;
            ddla::DDLA_CHECK(ddla::ddlaMemset(queue_,output_.data(),0,gpu::bytes<T>(size)));
        }
        return true;
    }
#if GDLA_HAS_CHI0_KERNELS
    bool add_resident_group(const Sites& sites,const std::set<int>& left,const std::set<int>& right,
                           const Basis& ao,Cell period,const ChiSignGroup<T>& signs,
                           bool stream_y,MPI_Comm shared_x,std::size_t arena_words,
                           const std::set<Key>* required_x,const ChiXStars* stars,std::size_t& restored,
                           const std::map<int,std::vector<int>>* producers=nullptr);
#endif
    void finish(Native<T>& result) {
        const std::size_t n=output_.size();
        host_download_.resize(n);
        host_charge_.set(ChiBuffer::Output,n*sizeof(T));
        if (n) {
            pending_=true;
            gpu::download(n,output_.data(),host_download_.data(),queue_);
            sync();
        }
        for (const auto& out:outputs_) {
            if (!out.present) continue;
            RI::Tensor<T> tile({std::size_t(out.a->aux),std::size_t(out.b->aux)});
            std::copy_n(host_download_.data()+out.offset,out.size(),tile.ptr());
            const auto& k=*out.key;
            result[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(tile));
        }
    }
};
#endif
} // namespace gdla::contractions::periodic_detail

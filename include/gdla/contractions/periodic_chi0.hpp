// Image-resolved independent-particle response for periodic unit cells.
#pragma once
#include "periodic_gw.hpp"
#include "detail/periodic_chi_resident.hpp"
#include <gdla/gdla_config.h>
#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <type_traits>

namespace gdla::contractions {
template<class T=double> class PeriodicPolarizability {
    using Tiles=periodic_detail::ChiTiles<T>;
    using Sites=std::map<int,periodic_detail::ChiSite<T>>;
    using Store=periodic_detail::Store<T>;
    using Key=periodic_detail::Key;
public:
    using Basis=periodic_detail::Basis;
    using Cell=periodic_detail::Cell;
    using Native=periodic_detail::Native<T>;
    using Position=std::array<double,3>;
    // The route the last cal_chi0s took on this rank.
    struct Dispatch {
        bool translation_grid=false;
        bool shared_x=false;            // X exchanged between ranks.
        bool transpose_symmetry=false;  // Mirror pairs share one contraction.
        bool conjugate=false;           // Mirrors are conjugate transposes.
        std::size_t mirrored=0;         // Local blocks returned as a mirror.
    };
    Native chi0s;
    PeriodicPolarizability(Basis ao,Basis aux):ao_(std::move(ao)),aux_(std::move(aux)) {}
    void use_gpu(bool enabled=true) {
        if (comm_) throw std::logic_error("Select the periodic chi0 backend before set_parallel");
        gpu_=enabled;
    }
    // Spread translations of each atom pair across the communicator. With
    // share_x every rank computes part of the half product X and the ranks
    // exchange it: through host MPI on the CPU, and on the GPU through the
    // LibDDLA communication handle created in set_parallel.
    // Without an explicit layout, CPU runs use the translation grid with X
    // shared through host MPI. GPU runs do the same when the build has a device
    // transport for X (GDLA_HAS_SHARED_X) and otherwise use the atom-pair layout.
    // LIBGDLA_PERIODIC_CHI0_LAYOUT=atom-pair, local-y or shared-x replaces that
    // default on either backend. Without that transport, set_parallel rejects
    // shared X on the GPU.
    void use_translation_grid(bool enabled=true,bool share_x=false) {
        if (comm_) throw std::logic_error("Select the periodic chi0 grid before set_parallel");
        translation_grid_=enabled;
        shared_x_=enabled && share_x;
        layout_explicit_=true;
    }
    void use_local_crossed_half(bool enabled=true) {
        if (comm_) throw std::logic_error("Select the periodic chi0 half-product layout before set_parallel");
        local_y_=enabled;
        layout_explicit_=true;
    }
    // The mirror symmetries are off unless the caller enables one; the solver
    // does not check the relation against the inputs.
    // LIBGDLA_PERIODIC_CHI0_SYMMETRY=off, transpose or hermitian applies when
    // the caller has not chosen.
    //
    // Both Green functions must satisfy G_IJ(R) = G_JI(-R)^T, as real
    // time-reversal-symmetric inputs do. Then chi_AB(R) = chi_BA(-R)^T, so
    // one block of each mirror pair is contracted and the other transposed.
    void use_transpose_symmetry(bool enabled=true) {
        if (comm_) throw std::logic_error("Select periodic chi0 transpose symmetry before set_parallel");
        symmetry_=enabled ? Mirror::transpose : Mirror::off;
    }
    // Both Green functions must satisfy G_IJ(R) = G_JI(-R)^H, as Hermitian
    // G(k) does, and every C must be real. Then chi_AB(R) = chi_BA(-R)^H.
    // For real T this is the transpose symmetry.
    void use_hermitian_symmetry(bool enabled=true) {
        if (comm_) throw std::logic_error("Select periodic chi0 Hermitian symmetry before set_parallel");
        symmetry_=enabled ? Mirror::hermitian : Mirror::off;
    }
    const Dispatch& last_dispatch() const { return dispatch_; }
    void set_parallel(MPI_Comm comm,const std::map<int,Position>& atoms,const std::array<Position,3>&,Cell period) {
        using namespace periodic_detail;
        bool ok=!ao_.empty() && ao_.size()==aux_.size() && atoms.size()==ao_.size() && ao_.size()<=INT_MAX/3;
        bool translation_grid=layout_explicit_ && translation_grid_;
        bool shared_x=layout_explicit_ && shared_x_;
        bool local_y=layout_explicit_ && local_y_;
        if (!layout_explicit_) {
            // The CPU exchanges X through host MPI. The GPU exchanges device
            // buffers, so shared X is its default only when the build has a
            // device transport for X.
            const char* fallback=!gpu_ || GDLA_HAS_SHARED_X ? "shared-x" : "atom-pair";
            const char* mode=std::getenv("LIBGDLA_PERIODIC_CHI0_LAYOUT");
            const std::string_view value(mode ? mode : fallback);
            ok=ok && (value=="atom-pair" || value=="local-y" || value=="shared-x");
            shared_x=value=="shared-x";
            translation_grid=shared_x;
            local_y=value=="local-y";
        }
        Mirror mirror=symmetry_;
        if (mirror==Mirror::unset) {
            mirror=Mirror::off;
            if (const char* mode=std::getenv("LIBGDLA_PERIODIC_CHI0_SYMMETRY")) {
                const std::string_view value(mode);
                ok=ok && (value=="off" || value=="transpose" || value=="hermitian");
                mirror=value=="transpose" ? Mirror::transpose :
                       value=="hermitian" ? Mirror::hermitian : Mirror::off;
            }
        }
        // A real Hermitian matrix is symmetric, so real T has one mirror relation.
        if (std::is_floating_point_v<T> && mirror!=Mirror::off) mirror=Mirror::transpose;
        Verdict verdict(comm);
        std::vector<int> spec,ref;
        verdict.run([&] {
            spec={period[0],period[1],period[2],int(gpu_)};
            for (auto n:period) ok=ok && n>0;
            for (auto [a,n]:ao_) {
                auto u=aux_.count(a)?aux_.at(a):0;
                ok=ok && atoms.count(a) && n && u && n<=INT_MAX && u<=INT_MAX;
                spec.insert(spec.end(),{a,int(n),int(u)});
            }
            spec.push_back(int(translation_grid));
            spec.push_back(int(shared_x));
            spec.push_back(int(local_y));
            spec.push_back(int(mirror));
            ref=spec;
        });
        verdict.agree();
        require(comm,ok && spec.size()<=INT_MAX,"Invalid periodic chi0 basis, cell or layout");
        int len=int(spec.size());
        MPI_Bcast(&len,1,MPI_INT,0,comm);
        require(comm,len==int(spec.size()),"Inconsistent periodic chi0 atom count");
        MPI_Bcast(ref.data(),len,MPI_INT,0,comm);
        require(comm,spec==ref,"Inconsistent periodic chi0 configuration");
#if DDLA_HAS_GPU && !GDLA_HAS_SHARED_X
        // Without a device transport for X, the exchange would hand device
        // buffers to a host-only MPI.
        require(comm,!(gpu_ && shared_x),
                "This build has no device transport for periodic chi0 shared X on the GPU");
#endif
        auto next=duplicate_comm(comm,verdict);
        std::unique_ptr<ChiProducts<T>> blas;
#if DDLA_HAS_GPU
        bool use_mpi=true;
#if GDLA_HAS_PERIODIC_CCL && GDLA_HAS_DDLA_BUFFER_COMMUNICATION && !GDLA_HAS_PERIODIC_MPI
        // Opt-in CCL-only builds can share X through their existing DDLA queue.
        use_mpi=!shared_x;
#endif
        auto context=gpu_ ? make_gpu_context(next->value, use_mpi) : nullptr;
        verdict.run([&] { blas=std::make_unique<ChiProducts<T>>(context); });
#else
        verdict.run([&] { blas=std::make_unique<ChiProducts<T>>(gpu_); });
#endif
        verdict.agree();
        blas_=std::move(blas); comm_=std::move(next); period_=period;
        translation_grid_=translation_grid; shared_x_=shared_x; local_y_=local_y;
        mirror_=mirror; dispatch_={};
        MPI_Comm_rank(comm,&rank_); MPI_Comm_size(comm,&ranks_);
        cs_.clear(); positive_.clear(); negative_.clear(); chi0s.clear();
        clear_site_cache();
    }
    void set_symmetry(bool active,const std::map<std::pair<int,int>,std::set<Cell>>&) {
        if (active) throw std::invalid_argument("Periodic chi0 requires unrestricted output sectors");
    }
    void set_Cs(const Native& input,double threshold,const std::string& name="") {
        auto store=inputs(periodic_detail::C,input,threshold);
        // The Hermitian mirror needs C to be real on every rank.
        int real=1;
        if constexpr (!std::is_floating_point_v<T>) {
            for (const auto& [k,t]:store.local)
                real=real && std::all_of(t.ptr(),t.ptr()+periodic_detail::count(t.shape),
                                         [](const T& x){return x.imag()==0;});
            MPI_Allreduce(MPI_IN_PLACE,&real,1,MPI_INT,MPI_MIN,comm_->value);
        }
        // Allocate the map node before any rank changes its inputs. Moving the
        // agreed node into cs_ allocates nothing, so either every rank stores
        // the new C or none does.
        std::map<std::string,CInput> next;
        periodic_detail::Verdict verdict(comm_->value);
        verdict.run([&] { next.emplace(name,CInput{std::move(store),real!=0}); });
        verdict.agree();
        invalidate_sites(name);
        cs_.erase(name);
        cs_.insert(next.extract(next.begin()));
    }
    void set_Gs_pos(const Native& input,double threshold,const std::string& name="") {
        positive_.insert_or_assign(name,inputs(periodic_detail::G,input,threshold));
    }
    void set_Gs_neg(const Native& input,double threshold,const std::string& name="") {
        negative_.insert_or_assign(name,inputs(periodic_detail::G,input,threshold));
    }
    void free_Cs(const std::string& name="") { invalidate_sites(name); cs_.erase(name); }
    void free_Gs_pos(const std::string& name="") { positive_.erase(name); }
    void free_Gs_neg(const std::string& name="") { negative_.erase(name); }

    void cal_chi0s(const std::array<std::string,3>& names={"","",""}) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic chi0 needs set_parallel");
        require(comm_->value,cs_.count(names[0]) && positive_.count(names[1]) && negative_.count(names[2]),
                "Missing periodic chi0 input");
        const auto& c_input=cs_.at(names[0]);
        const auto& cs_store=c_input.store;
        const auto& pos_store=positive_.at(names[1]);
        const auto& neg_store=negative_.at(names[2]);
        // Every rank holds the same reduced flag for C, so all ranks agree here.
        if (mirror_==Mirror::hermitian && !c_input.real)
            throw std::invalid_argument("Periodic chi0 Hermitian symmetry requires real C");
        Native result;
        Dispatch route;
        route.translation_grid=translation_grid_;
        route.transpose_symmetry=mirror_!=Mirror::off;
        route.conjugate=mirror_==Mirror::hermitian;
        if (pos_store.owner.empty() || neg_store.owner.empty() || cs_store.owner.empty()) {
            chi0s.swap(result);
            dispatch_=route;
            return;
        }
        Verdict verdict(comm_->value);
        try {
            std::map<int,std::vector<Key>> c_by_atom;
            std::vector<Key> local;
            std::map<Key,Key> mirrors;
            std::vector<std::set<int>> left_all,right_all,needed_c_all,left_nbrs,right_nbrs;
            std::vector<std::set<Key>> local_all;
            verdict.run([&] {
                // Allocate inside run() so that a local failure reaches every rank.
                for (auto* sets:{&left_all,&right_all,&needed_c_all,&left_nbrs,&right_nbrs}) sets->resize(ranks_);
                local_all.resize(ranks_);
                for (const auto& [k,owner]:cs_store.owner) c_by_atom[k[0]].push_back(k);
                // A direct term needs G_AB(R). A crossed term needs a C_AI G_IB path.
                std::set<Key> outputs;
                for (const auto* gs:{&pos_store.owner,&neg_store.owner}) {
                    std::map<int,std::vector<Key>> from;
                    for (const auto& [g,owner]:*gs) {
                        if (c_by_atom.count(g[0]) && c_by_atom.count(g[1])) outputs.insert(g);
                        if (c_by_atom.count(g[1])) from[g[0]].push_back(g);
                    }
                    for (const auto& [a,ckeys]:c_by_atom) for (const auto& ck:ckeys)
                        for (const auto& g:from[ck[1]])
                            outputs.insert(key(a,g[1],displacement(cell(ck),cell(g),{},period_)));
                }
                std::map<Key,int> owners;
                // Only the contracted block of each mirror pair gets an owner.
                if (route.transpose_symmetry) outputs=mirror_pairs(outputs,mirrors);
                if (translation_grid_) {
                    // The key order keeps each atom pair together and rotates
                    // the starting rank when a pair has a short final stripe.
                    std::size_t index=0;
                    for (const auto& k:outputs) owners[k]=int(index++%ranks_);
                } else {
                    owners=place_3d(outputs,ranks_,[&](const Key& k){return sizeof(T)*aux_.at(k[0])*aux_.at(k[1]);});
                }
                for (const auto& [k,owner]:owners) {
                    left_all[owner].insert(k[0]);
                    right_all[owner].insert(k[1]);
                    needed_c_all[owner].insert(k[0]);
                    needed_c_all[owner].insert(k[1]);
                    local_all[owner].insert(k);
                    if (owner==rank_) local.push_back(k);
                }
                for (int r=0; r<ranks_; ++r) {
                    for (int a:left_all[r])
                        for (const auto& ck:c_by_atom.at(a)) left_nbrs[r].insert(ck[1]);
                    for (int b:right_all[r])
                        for (const auto& ck:c_by_atom.at(b)) right_nbrs[r].insert(ck[1]);
                }
            });
            verdict.agree();

            // Reuse packed C sites across time points when C and active atoms are already cached.
            bool cache_hit=(cached_c_store_==&cs_store);
            if (cache_hit) {
                for (int a:needed_c_all[rank_])
                    if (!cached_c_atoms_.count(a)) { cache_hit=false; break; }
            }
            int all_cached=cache_hit ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE,&all_cached,1,MPI_INT,MPI_MIN,comm_->value);
            if (!all_cached) {
                if (cached_c_store_!=&cs_store) clear_site_cache();
                // Fetch only the C keys needed by each rank's active atoms.
                std::vector<std::set<Key>> want_c;
                verdict.run([&] {
                    want_c.resize(ranks_);
                    for (int r=0; r<ranks_; ++r)
                        for (int a:needed_c_all[r])
                            for (const auto& ck:c_by_atom.at(a)) want_c[r].insert(ck);
                });
                verdict.agree();
                Tiles fetched_c=fetch_needed(C,cs_store,want_c,verdict);
                verdict.run([&] {
                    // Only pack atoms not already in cached_sites_ so GPU coefficient pointers stay valid.
                    Tiles missing_c;
                    for (auto& [k,t]:fetched_c)
                        if (!cached_c_atoms_.count(k[0])) missing_c.emplace(k,std::move(t));
                    auto packed=pack_chi_sites(missing_c);
                    for (auto& [atom,site]:packed) {
                        cached_sites_.emplace(atom,std::move(site));
                        cached_c_atoms_.insert(atom);
                    }
                    cached_c_store_=&cs_store;
                });
                verdict.agree();
            }

            // Fetch only the G+ and G- tiles needed by each rank's half-contractions and direct closures.
            auto build_want_g=[&](const Store& g_store) {
                std::vector<std::set<Key>> want(ranks_);
                for (const auto& [g,owner]:g_store.owner) {
                    for (int r=0; r<ranks_; ++r) {
                        if (left_nbrs[r].count(g[0]) || right_nbrs[r].count(g[1]) || local_all[r].count(g))
                            want[r].insert(g);
                    }
                }
                return want;
            };
            std::vector<std::set<Key>> want_pos,want_neg;
            verdict.run([&] {
                want_pos=build_want_g(pos_store);
                want_neg=build_want_g(neg_store);
            });
            verdict.agree();
            Tiles pos=fetch_needed(G,pos_store,want_pos,verdict);
            Tiles neg=fetch_needed(G,neg_store,want_neg,verdict);

            const auto& cs=cached_sites_;
            const auto& left=left_all[rank_];
            const auto& right=right_all[rank_];
            MPI_Comm x_comm=MPI_COMM_NULL;
#if DDLA_HAS_GPU
            std::unique_ptr<ChiDeviceClosures<T>> device_closures;
            verdict.run([&] {
                if (blas_->uses_gpu() && !local.empty()) {
                    auto candidate=std::make_unique<ChiDeviceClosures<T>>(*blas_);
                    if (!candidate->begin(local,cs))
                        throw std::runtime_error("Periodic chi0 GPU output exceeds device budget");
                    device_closures=std::move(candidate);
                }
            });
#endif
            // Equal left atom sets give all ranks the same X panels and offsets.
            if (shared_x_ && ranks_>1 &&
                std::all_of(left_all.begin(),left_all.end(),[&](const auto& atoms){return atoms==left;})) {
                verdict.agree();
                int ready=!blas_->uses_gpu();
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
                if (blas_->uses_gpu()) ready=device_closures!=nullptr;
#endif
                MPI_Allreduce(MPI_IN_PLACE,&ready,1,MPI_INT,MPI_MIN,comm_->value);
                if (ready) x_comm=comm_->value;
            }
            route.shared_x=x_comm!=MPI_COMM_NULL;
            const bool share=x_comm!=MPI_COMM_NULL;
            // The translation grid and local-y layouts build only the crossed
            // half Y of the outputs they own.
            const bool stream_y=translation_grid_ || local_y_;
            std::set<Key> crossed;
            verdict.run([&] {
                if (stream_y)
                    for (const auto& k:local) crossed.insert(key(k[1],k[0],displacement({},{},cell(k),period_)));
            });
            Tiles sums;
            for (bool swapped:{false,true}) {
                const auto& outer=swapped?neg:pos;
                const auto& inner=swapped?pos:neg;
                if (blas_->uses_gpu()) {
                    verdict.run([&] {
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
                        if (!device_closures) return;
                        if (!device_closures->add_resident_sign(cs,left,right,ao_,period_,inner,outer,stream_y,x_comm))
                            throw std::runtime_error("Periodic chi0 GPU intermediates exceed device budget");
#else
                        throw std::runtime_error("Periodic chi0 GPU requires device-resident kernels");
#endif
                    });
                    if (share) verdict.agree();
                    continue;
                }
                // With shared X each rank computes every ranks-th X panel, then
                // each producer broadcasts its panels.
                std::vector<ChiHalfPanel<T>> x_panels;
                ChiHalfExchange<T> exchange;
                Tiles x;
                verdict.run([&] {
                    x_panels=chi_half_panels(cs,inner,left,ao_,period_,false);
                    if (share) exchange.plan(x_panels,ranks_);
                    x=chi_half(*blas_,x_panels,inner,period_,false,share?rank_:0,share?ranks_:1);
                });
                if (share) {
                    verdict.agree();
                    require(x_comm,exchange.run(x_panels,x,x_comm,rank_,ranks_),"Periodic chi0 X exchange failed");
                }
                verdict.run([&] {
                    auto y=chi_half(*blas_,chi_half_panels(cs,outer,right,ao_,period_,true,stream_y?&crossed:nullptr),
                                    outer,period_,true);
                    if (local.size()>1) {
                        std::vector<Key> keys(local.begin(),local.end());
                        std::vector<RI::Tensor<T>*> outs(keys.size());
                        std::vector<char> was_fresh(keys.size(),0);
                        std::vector<char> kept(keys.size(),0);
                        for (std::size_t i=0;i<keys.size();++i) {
                            auto [it,fresh]=sums.try_emplace(keys[i],shape(W,keys[i],ao_,aux_));
                            outs[i]=&it->second;
                            was_fresh[i]=fresh?1:0;
                        }
                        ChiWorkerErrors errors;
                        #pragma omp parallel for schedule(dynamic)
                        for (std::size_t i=0;i<keys.size();++i) {
                            errors.run([&] {
                                const auto& k=keys[i];
                                if (chi_close(*blas_,k,cs.at(k[0]),cs.at(k[1]),period_,x,y,outer,*outs[i],!was_fresh[i]))
                                    kept[i]=1;
                            });
                        }
                        errors.rethrow();
                        for (std::size_t i=0;i<keys.size();++i)
                            if (!kept[i]) sums.erase(keys[i]);
                    } else {
                        for (const auto& k:local) {
                            auto [it,fresh]=sums.try_emplace(k,shape(W,k,ao_,aux_));
                            if (!chi_close(*blas_,k,cs.at(k[0]),cs.at(k[1]),period_,x,y,outer,it->second,!fresh))
                                sums.erase(it);
                        }
                    }
                });
            }
            verdict.run([&] {
#if DDLA_HAS_GPU
                if (device_closures) device_closures->finish(result);
#endif
                for (auto& [k,t]:sums) result[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(t));
                route.mirrored=add_mirrors(local,mirrors,route.conjugate,result);
            });
            verdict.agree();
        } catch (...) {
            clear_site_cache();
            throw;
        }
        chi0s.swap(result);
        dispatch_=route;
    }
private:
    // Keep one block of each (A,B,R), (B,A,-R) pair and map it to the block
    // returned as its transpose or conjugate transpose. Within each atom pair
    // the kept block alternates, so the atom grid owners of both blocks share
    // the closures. Every rank derives the same choice from the replicated
    // directories.
    std::set<Key> mirror_pairs(const std::set<Key>& outputs,std::map<Key,Key>& mirrors) const {
        using namespace periodic_detail;
        std::set<Key> kept;
        std::map<std::pair<int,int>,std::size_t> pairs;
        for (const auto& k:outputs) {
            const auto m=key(k[1],k[0],displacement({},{},cell(k),period_));
            // A missing mirror, for example after screening, is contracted directly.
            if (m==k || !outputs.count(m)) {
                kept.insert(k);
                continue;
            }
            if (m<k) continue;
            const bool first=pairs[{k[0],k[1]}]++%2==0;
            kept.insert(first?k:m);
            mirrors.emplace(first?k:m,first?m:k);
        }
        return kept;
    }
    static std::size_t add_mirrors(const std::vector<Key>& local,const std::map<Key,Key>& mirrors,
                                   bool conjugate,Native& result) {
        using namespace periodic_detail;
        std::size_t added=0;
        for (const auto& k:local) {
            const auto m=mirrors.find(k);
            if (m==mirrors.end()) continue;
            const auto row=result.find(k[0]);
            if (row==result.end()) continue;
            const auto tile=row->second.find(std::make_pair(k[1],cell(k)));
            if (tile==row->second.end()) continue;
            const auto& source=tile->second;
            const std::size_t rows=source.shape[0],cols=source.shape[1];
            RI::Tensor<T> target({cols,rows});
            constexpr std::size_t edge=32;
            for (std::size_t i0=0;i0<rows;i0+=edge) for (std::size_t j0=0;j0<cols;j0+=edge)
                for (std::size_t i=i0;i<std::min(rows,i0+edge);++i)
                    for (std::size_t j=j0;j<std::min(cols,j0+edge);++j)
                        target.ptr()[j*rows+i]=source.ptr()[i*cols+j];
            if constexpr (!std::is_floating_point_v<T>)
                if (conjugate)
                    for (std::size_t i=0;i<rows*cols;++i) target.ptr()[i]=std::conj(target.ptr()[i]);
            const auto& mirror=m->second;
            result[mirror[0]].emplace(std::make_pair(mirror[1],cell(mirror)),std::move(target));
            ++added;
        }
        return added;
    }
    void clear_site_cache() {
        cached_sites_.clear();
        cached_c_atoms_.clear();
        cached_c_store_=nullptr;
        if (blas_) blas_->invalidate_coefficients();
    }
    void invalidate_sites(const std::string& name) {
        auto it=cs_.find(name);
        if (it!=cs_.end() && &it->second.store==cached_c_store_) clear_site_cache();
    }
    // Single-owner distributed storage; inputs are fetched on demand in cal_chi0s.
    Store inputs(periodic_detail::Field field,const Native& input,double threshold) const {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic chi0 needs set_parallel");
        double root_threshold=threshold;
        MPI_Bcast(&root_threshold,1,MPI_DOUBLE,0,comm_->value);
        require(comm_->value,threshold==root_threshold,"Inconsistent or NaN periodic chi0 threshold");
        return distribute(comm_->value,rank_,ranks_,period_,ao_,aux_,field,input,threshold);
    }
    // Coalesced non-blocking point-to-point fetch of each rank's requested subset of tiles.
    Tiles fetch_needed(periodic_detail::Field field,const Store& store,
                       const std::vector<std::set<Key>>& want,
                       periodic_detail::Verdict& verdict) const {
        using namespace periodic_detail;
        Tiles out;
        std::map<int,std::vector<T>> send_bufs,recv_bufs;
        std::map<int,std::vector<std::pair<Key,int>>> recv_items;
        std::vector<MPI_Request> reqs;
        verdict.run([&] {
            for (const auto& k:want[rank_]) {
                const int owner=store.owner.at(k);
                if (owner==rank_) {
                    out.emplace(k,store.local.at(k));
                } else {
                    recv_items[owner].emplace_back(k,count(shape(field,k,ao_,aux_)));
                }
            }
            for (int r=0; r<ranks_; ++r) {
                if (r==rank_) continue;
                for (const auto& k:want[r]) {
                    if (store.owner.at(k)!=rank_) continue;
                    const auto& t=store.local.at(k);
                    const int n=count(t.shape);
                    auto& buf=send_bufs[r];
                    const auto off=buf.size();
                    buf.resize(off+static_cast<std::size_t>(n));
                    std::copy_n(t.ptr(),n,buf.data()+off);
                }
            }
            std::size_t total_reqs=0;
            auto chunks=[](std::size_t n){ return n/INT_MAX+(n%INT_MAX!=0); };
            for (const auto& [peer,items]:recv_items) {
                std::size_t tot=0;
                for (const auto& [k,n]:items) tot+=static_cast<std::size_t>(n);
                recv_bufs[peer].resize(tot);
                total_reqs+=chunks(tot);
            }
            for (const auto& [peer,buf]:send_bufs) total_reqs+=chunks(buf.size());
            reqs.reserve(total_reqs);
        });
        verdict.agree();
        auto post=[&](T* ptr,std::size_t n,int peer,bool recv) {
            while (n) {
                const int c=static_cast<int>(std::min<std::size_t>(n,INT_MAX));
                auto& req=reqs.emplace_back();
                if (recv) MPI_Irecv(ptr,c,datatype<T>(),peer,2,comm_->value,&req);
                else MPI_Isend(ptr,c,datatype<T>(),peer,2,comm_->value,&req);
                ptr+=c; n-=static_cast<std::size_t>(c);
            }
        };
        for (auto& [peer,buf]:recv_bufs) post(buf.data(),buf.size(),peer,true);
        for (auto& [peer,buf]:send_bufs) post(buf.data(),buf.size(),peer,false);
        for (std::size_t i=0; i<reqs.size();) {
            const int n=static_cast<int>(std::min<std::size_t>(reqs.size()-i,INT_MAX));
            MPI_Waitall(n,reqs.data()+i,MPI_STATUSES_IGNORE);
            i+=static_cast<std::size_t>(n);
        }
        verdict.run([&] {
            for (const auto& [peer,items]:recv_items) {
                const auto& buf=recv_bufs.at(peer);
                std::size_t off=0;
                for (const auto& [k,n]:items) {
                    RI::Tensor<T> t(shape(field,k,ao_,aux_));
                    std::copy_n(buf.data()+off,n,t.ptr());
                    out.emplace(k,std::move(t));
                    off+=static_cast<std::size_t>(n);
                }
            }
        });
        verdict.agree();
        return out;
    }

    Basis ao_,aux_;
    Cell period_{};
    bool gpu_=false;
    bool translation_grid_=false;
    bool shared_x_=false;
    bool local_y_=false;
    // unset: the caller has not chosen, so the environment or off applies.
    enum class Mirror { off, transpose, hermitian, unset };
    Mirror symmetry_=Mirror::unset;       // Requested before set_parallel.
    Mirror mirror_=Mirror::off;           // Agreed in set_parallel.
    bool layout_explicit_=false;
    Dispatch dispatch_;
    int rank_=0,ranks_=0;
    std::unique_ptr<periodic_detail::Comm> comm_;
    std::unique_ptr<periodic_detail::ChiProducts<T>> blas_;
    // C and its realness are stored together so that one map update covers both.
    struct CInput {
        Store store;
        bool real=true;  // Every rank's C is real.
    };
    std::map<std::string,CInput> cs_;
    std::map<std::string,Store> positive_,negative_;
    const Store* cached_c_store_=nullptr;
    std::set<int> cached_c_atoms_;
    Sites cached_sites_;
};
} // namespace gdla::contractions

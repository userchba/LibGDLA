// Image-resolved independent-particle response for periodic unit cells.
#pragma once
#include "periodic_gw.hpp"
#include "detail/chi0_dispatch.hpp"
#include "detail/libri_backend.hpp"
#include "detail/periodic_chi_resident.hpp"
#include "detail/periodic_chi_memory.hpp"
#include <gdla/gdla_config.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <type_traits>

namespace gdla::contractions {
namespace periodic_detail {
// Exact structural support before distributing outputs. X_A,K can close a
// crossed term at B=K or a direct term at any B with C_B,K, even when K
// has no C of its own. Both terms require an opposite-sign G row at A.
inline std::set<Key> chi_output_keys(const std::map<int,std::vector<Key>>& c_by_atom,
                                     const Directory& pos,const Directory& neg,const Cell& period,
                                     const OutputSectors& sectors={}) {
    std::set<int> partners;
    for (const auto& [a,cs]:c_by_atom) {
        partners.insert(a);
        for (const auto& ck:cs) partners.insert(ck[1]);
    }
    std::set<Key> outputs;
    auto close=[&](const Directory& inner,const Directory& outer) {
        const CGSupport support(inner,period,false,&partners);
        if (support.empty()) return;
        for (const auto& entry:c_by_atom) {
            const int a=entry.first;
            constexpr int lo=std::numeric_limits<int>::min();
            auto row=outer.lower_bound(Key{a,lo,lo,lo,lo});
            if (row==outer.end() || row->first[0]!=a) continue;
            // Keep only one row of X_A,K(T+V) = C_A,I(T) G_I,K(V).
            std::set<Key> xs;
            support.visit(entry.second,[](const Key& k)->const Key& { return k; },
                          [&](const Key& k) { xs.insert(k); });
            if (xs.empty()) continue;
            // Crossed: X_A,B(R) with C_B,I(T) and G_A,I(T+R).
            for (const auto& k:xs) {
                if (!sectors.accepts(k)) continue;
                const auto c=c_by_atom.find(k[1]);
                if (c!=c_by_atom.end() && std::any_of(c->second.begin(),c->second.end(),[&](const Key& ck) {
                        return outer.count(key(a,ck[1],displacement(cell(ck),cell(k),{},period)))>0;
                    }))
                    outputs.insert(k);
            }
            // Direct: G_A,B(R) with C_B,J(T) and X_A,J(R+T).
            for (;row!=outer.end() && row->first[0]==a;++row) {
                const auto& k=row->first;
                if (!sectors.accepts(k)) continue;
                const auto c=c_by_atom.find(k[1]);
                if (c!=c_by_atom.end() && !outputs.count(k) &&
                    std::any_of(c->second.begin(),c->second.end(),[&](const Key& ck) {
                        return xs.count(key(a,ck[1],displacement(cell(k),cell(ck),{},period)))>0;
                    }))
                    outputs.insert(k);
            }
        }
    };
    close(pos,neg);
    // Only support matters here, regardless of values and MPI owners.
    if (pos.size()!=neg.size() || !std::equal(pos.begin(),pos.end(),neg.begin(),
            [](const auto& x,const auto& y){return x.first==y.first;}))
        close(neg,pos);
    return outputs;
}
} // namespace periodic_detail

template<class T=double> class PeriodicPolarizability {
    using Tiles=periodic_detail::ChiTiles<T>;
    using Sites=std::map<int,periodic_detail::ChiSite<T>>;
    using Store=periodic_detail::Store<T>;
    using Key=periodic_detail::Key;
public:
    using Basis=periodic_detail::Basis;
    using Cell=periodic_detail::Cell;
    using XStars=periodic_detail::ChiXStars;
    using Native=periodic_detail::Native<T>;
    using Position=std::array<double,3>;
    // The route the last cal_chi0s took on this rank.
    struct Dispatch {
        bool translation_grid=false;
        bool shared_x=false;            // X exchanged between ranks.
        bool transpose_symmetry=false;  // Mirror pairs share one contraction.
        bool conjugate=false;           // Mirrors are conjugate transposes.
        std::size_t restored_x=0;       // X tiles restored on this rank, both signs.
        std::size_t mirrored=0;         // Local blocks returned as a mirror.
    };
    static constexpr bool supports_output_sectors=true;
    static constexpr bool has_libri_backend=libri_detail::available;
    Native chi0s;
    PeriodicPolarizability()=default;
    PeriodicPolarizability(Basis ao,Basis aux):ao_(std::move(ao)),aux_(std::move(aux)) {}
    void set_options(const gdla::Options& opts) {
        if (comm_ || libri_active_)
            throw std::logic_error("Configure periodic chi0 options before set_parallel");
        explicit_options_=opts;
    }
    gdla::Options options() const {
        if (explicit_options_) return *explicit_options_;
        return (comm_ || libri_active_) ? resolved_options_ : gdla::default_options();
    }
    void use_libri(bool enabled=true) {
        if (comm_ || libri_active_)
            throw std::logic_error("Select the LibRI backend before set_parallel");
        libri_requested_=enabled;
    }
    bool using_libri() const noexcept { return libri_active_; }
    bool libri_uses_gpu() const noexcept {
#if GDLA_HAS_LIBRI_BACKEND
        return libri_ && libri_->using_gpu();
#else
        return false;
#endif
    }
    void use_gpu(bool enabled=true) {
        if (comm_ || libri_active_)
            throw std::logic_error("Select the periodic chi0 backend before set_parallel");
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
    Chi0Dispatch chi0_dispatch() const noexcept { return path_; }
    const periodic_detail::PeriodicPlanStats& last_plan() const { return plan_stats_; }
    const Dispatch& last_dispatch() const { return dispatch_; }
    void set_parallel(MPI_Comm comm,const std::map<int,Position>& atoms,const std::array<Position,3>& lattice,Cell period) {
        using namespace periodic_detail;
        const gdla::Options opts=explicit_options_ ? *explicit_options_ : gdla::default_options();
        gdla::detail::ScopedOptions scope(opts);
        const bool use_libri_backend=libri_detail::resolve_use_libri(comm,libri_requested_,opts);
        if (use_libri_backend) {
#if GDLA_HAS_LIBRI_BACKEND
            auto next=std::make_unique<libri_detail::RpaBackend<T>>();
            next->set_parallel(comm,atoms,lattice,period,ao_,gpu_);
            libri_=std::move(next);
            libri_active_=true;
            resolved_options_=opts;
            blas_.reset();
            comm_.reset();
#if DDLA_HAS_GPU
            device_closures_.reset();
#endif
            period_=period;
            translation_grid_=false; shared_x_=false; local_y_=false;
            mirror_=Mirror::off; dispatch_={};
            path_={"libri",libri_->using_gpu() ? "gpu" : "cpu"};
            plan_.reset(); plan_stats_={};
            cs_.clear(); positive_.clear(); negative_.clear(); chi0s.clear();
            sectors_={}; stars_={};
            clear_site_cache();
            return;
#endif
        }
#if GDLA_HAS_LIBRI_BACKEND
        libri_.reset();
#endif
        libri_active_=false;
        bool ok=!ao_.empty() && ao_.size()==aux_.size() && atoms.size()==ao_.size() && ao_.size()<=INT_MAX/3;
        bool translation_grid=layout_explicit_ && translation_grid_;
        bool shared_x=layout_explicit_ && shared_x_;
        bool local_y=layout_explicit_ && local_y_;
        if (!layout_explicit_) {
            // The CPU exchanges X through host MPI. The GPU exchanges device
            // buffers, so shared X is its default only when the build has a
            // device transport for X.
            auto mode=opts.periodic_chi0.layout;
            if (mode==gdla::PeriodicChi0Layout::Auto) {
                mode=(!gpu_ || GDLA_HAS_SHARED_X) ? gdla::PeriodicChi0Layout::SharedX
                                                  : gdla::PeriodicChi0Layout::AtomPair;
            }
            ok=ok && (mode==gdla::PeriodicChi0Layout::AtomPair ||
                      mode==gdla::PeriodicChi0Layout::LocalY ||
                      mode==gdla::PeriodicChi0Layout::SharedX);
            shared_x=mode==gdla::PeriodicChi0Layout::SharedX;
            translation_grid=shared_x;
            local_y=mode==gdla::PeriodicChi0Layout::LocalY;
        }
        Mirror mirror=symmetry_;
        if (mirror==Mirror::unset) {
            switch (opts.periodic_chi0.symmetry) {
            case gdla::PeriodicChi0Symmetry::Auto:
            case gdla::PeriodicChi0Symmetry::Off:
                mirror=Mirror::off; break;
            case gdla::PeriodicChi0Symmetry::Transpose:
                mirror=Mirror::transpose; break;
            case gdla::PeriodicChi0Symmetry::Hermitian:
                mirror=Mirror::hermitian; break;
            default:
                ok=false; mirror=Mirror::off; break;
            }
        }
        // A real Hermitian matrix is symmetric, so real T has one mirror relation.
        if (std::is_floating_point_v<T> && mirror!=Mirror::off) mirror=Mirror::transpose;
        Verdict verdict(comm);
        std::vector<int> spec,ref;
        std::size_t x_round_words=0,device_x_words=0,device_out_words=0;
        bool memory_report=false;
        verdict.run([&] {
            // Memory budgets of the active backend, in words of T. A malformed
            // value throws here, inside the agreement.
            if (gpu_) {
                device_x_words=chi_budget_words<T>(opts.periodic_chi0.device_x_mib,"Options::periodic_chi0.device_x_mib");
                device_out_words=chi_budget_words<T>(opts.periodic_chi0.device_out_mib,"Options::periodic_chi0.device_out_mib");
            } else {
                x_round_words=chi_budget_words<T>(opts.periodic_chi0.x_round_mib,"Options::periodic_chi0.x_round_mib");
            }
            // The memory report is collective, so every rank must agree on it.
            memory_report=opts.periodic_chi0.memory_report;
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
            spec.push_back(int(memory_report));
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
        // Every rank uses the smallest budget set on any rank, so ranks that
        // share X need no reduction in each call.
        std::array<unsigned long long,3> budgets{x_round_words,device_x_words,device_out_words};
        MPI_Allreduce(MPI_IN_PLACE,budgets.data(),3,MPI_UNSIGNED_LONG_LONG,MPI_MIN,comm);
        x_round_words=std::size_t(budgets[0]);
        device_x_words=std::size_t(budgets[1]);
        device_out_words=std::size_t(budgets[2]);
        auto next=duplicate_comm(comm,verdict);
        std::unique_ptr<ChiProducts<T>> blas;
#if DDLA_HAS_GPU
        bool use_mpi=true;
        bool use_periodic_ccl=false;
#if GDLA_HAS_PERIODIC_CCL && !GDLA_HAS_PERIODIC_MPI
        if (gpu_ && shared_x) {
            // Use grouped PeriodicCCL broadcasts without duplicating a DDLA RCCL comm.
            use_periodic_ccl=true;
            use_mpi=true;
        }
#elif GDLA_HAS_PERIODIC_CCL && GDLA_HAS_DDLA_BUFFER_COMMUNICATION && !GDLA_HAS_PERIODIC_MPI
        // Opt-in CCL-only builds can share X through their existing DDLA queue.
        use_mpi=!shared_x;
#endif
        auto context=gpu_ ? make_gpu_context(next->value, use_mpi) : nullptr;
        verdict.run([&] { blas=std::make_unique<ChiProducts<T>>(context); });
#else
        verdict.run([&] { blas=std::make_unique<ChiProducts<T>>(gpu_); });
#endif
        verdict.agree();
#if DDLA_HAS_GPU
        if (use_periodic_ccl && blas) blas->init_ccl(next->value);
        device_closures_.reset();
#endif
        blas_=std::move(blas); comm_=std::move(next); period_=period;
        resolved_options_=opts;
        translation_grid_=translation_grid; shared_x_=shared_x; local_y_=local_y;
        mirror_=mirror; dispatch_={}; path_={};
        plan_.reset(); plan_stats_={};
        x_round_words_=x_round_words; device_x_words_=device_x_words; device_out_words_=device_out_words;
        memory_report_=memory_report;
        MPI_Comm_rank(comm,&rank_); MPI_Comm_size(comm,&ranks_);
        cs_.clear(); positive_.clear(); negative_.clear(); chi0s.clear();
        sectors_={};
        stars_={};
        clear_site_cache();
    }
    void set_symmetry(bool active,const periodic_detail::OutputSectors::Map& sectors) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->set_symmetry(active,sectors);
            return;
        }
#endif
        sectors_.set(comm_ ? comm_->value : MPI_COMM_NULL,period_,ao_,active,sectors);
        plan_.reset(); plan_stats_={};
    }
    // Collective. Caller guarantees that screened C and G transform
    // covariantly on the supplied real-space stars, for both signs.
    void set_x_stars(XStars stars) {
        if (libri_active_) throw std::logic_error("chi0 X stars are not supported by the LibRI backend");
        if (!comm_) throw std::logic_error("Set up periodic parallelism before X stars");
        stars.validate(comm_->value,period_,ao_,aux_,std::is_same_v<T,std::complex<double>>);
        stars_=std::move(stars);
#if DDLA_HAS_GPU
        if (device_closures_) device_closures_->invalidate_stars();
#endif
    }
    void set_Cs(const Native& input,double threshold,const std::string& name="") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_Cs(input,threshold,name); return; }
#endif
        auto store=inputs(periodic_detail::C,input,threshold);
        // The Hermitian mirror needs C to be real on every rank.
        int real=1;
        if constexpr (!std::is_floating_point_v<T>) {
            for (const auto& [k,t]:store.local)
                real=real && std::all_of(t.ptr(),t.ptr()+periodic_detail::count(t.shape),
                                         [](const T& x){return x.imag()==0 && std::isfinite(x.real());});
            MPI_Allreduce(MPI_IN_PLACE,&real,1,MPI_INT,MPI_MIN,comm_->value);
        }
        // Allocate the map node before any rank changes its inputs. Moving the
        // agreed node into cs_ allocates nothing, so either every rank stores
        // the new C or none does.
        std::map<std::string,CInput> next;
        periodic_detail::Verdict verdict(comm_->value);
        const std::uint64_t version=++next_c_version_;
        verdict.run([&] { next.emplace(name,CInput{std::move(store),real!=0,version,false}); });
        verdict.agree();
        invalidate_sites(name);
        cs_.erase(name);
        cs_.insert(next.extract(next.begin()));
    }
    void set_Gs_pos(const Native& input,double threshold,const std::string& name="") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_Gs_pos(input,threshold,name); return; }
#endif
        positive_.insert_or_assign(name,inputs(periodic_detail::G,input,threshold));
    }
    void set_Gs_neg(const Native& input,double threshold,const std::string& name="") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->set_Gs_neg(input,threshold,name); return; }
#endif
        negative_.insert_or_assign(name,inputs(periodic_detail::G,input,threshold));
    }
    void free_Cs(const std::string& name="") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->free_Cs(name); return; }
#endif
        invalidate_sites(name); cs_.erase(name);
    }
    void free_Gs_pos(const std::string& name="") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->free_Gs_pos(name); return; }
#endif
        positive_.erase(name);
    }
    void free_Gs_neg(const std::string& name="") {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) { libri_->free_Gs_neg(name); return; }
#endif
        negative_.erase(name);
    }

    void cal_chi0s(const std::array<std::string,3>& names={"","",""}) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->cal_chi0s(chi0s,names);
            dispatch_={};
            path_={"libri",libri_->using_gpu() ? "gpu" : "cpu"};
            return;
        }
#endif
        calculate(names,false);
    }

    // Collective. Test both screened spinor fields afresh. The ordinary
    // cal_chi0s and its explicit mirror policies remain independent.
    void cal_chi0s_spinor(const std::array<std::string,3>& names={"","",""}) {
#if GDLA_HAS_LIBRI_BACKEND
        if (libri_) {
            libri_->cal_chi0s(chi0s,names);
            dispatch_={};
            path_={"libri",libri_->using_gpu() ? "gpu" : "cpu"};
            return;
        }
#endif
        calculate(names,true);
    }
private:
    // Match each distributed tile to its reversed key without replicating G.
    // A diagonal spin block may be Hermitian, while a time-reversed
    // off-diagonal block can be skew-symmetric. The two minus signs in
    // the bubble cancel only if BOTH Green functions are skew-symmetric.
    enum class SpinMirror { None, Adjoint, Skew };
    SpinMirror spin_mirror(const Store& pos,const Store& neg) const {
        using namespace periodic_detail;
        Verdict verdict(comm_->value);
        std::array<double,6> residual{};
        auto check=[&](const Store& store,double* errors) {
            // Replicated directories make this branch identical on every rank.
            for (const auto& [k,r]:store.owner)
                if (!store.owner.count(reversed_key(k,period_))) return false;
            std::vector<std::set<Key>> want;
            verdict.run([&] {
                want.resize(ranks_);
                for (const auto& [k,r]:store.owner)
                    want[r].insert(reversed_key(k,period_));
            });
            verdict.agree();
            const Tiles reverse=fetch_needed(G,store,want,verdict);
            verdict.run([&] {
                for (const auto& [k,a]:store.local) {
                    const auto& b=reverse.at(reversed_key(k,period_));
                    const auto m=ao_.at(k[0]),n=ao_.at(k[1]);
                    for (std::size_t i=0;i<m;++i) for (std::size_t j=0;j<n;++j) {
                        const std::complex<double> x=a.ptr()[i*n+j],y=b.ptr()[j*m+i];
                        const double scale=std::abs(x);
                        if (!std::isfinite(scale)) {
                            errors[0]=errors[1]=std::numeric_limits<double>::infinity();
                            return;
                        }
                        errors[0]=std::max(errors[0],std::abs(x-std::conj(y)));
                        errors[1]=std::max(errors[1],std::abs(x+y));
                        errors[2]=std::max(errors[2],scale);
                    }
                }
            });
            verdict.agree();
            return true;
        };
        if (!check(pos,residual.data()) || !check(neg,residual.data()+3)) return SpinMirror::None;
        MPI_Allreduce(MPI_IN_PLACE,residual.data(),6,MPI_DOUBLE,MPI_MAX,comm_->value);
        auto matches=[&](int i) {
            for (int offset:{0,3})
                if (residual[offset+i]>std::min(1.e-11,1.e-8*residual[offset+2])) return false;
            return true;
        };
        if (matches(0)) return SpinMirror::Adjoint;
        if (matches(1)) return SpinMirror::Skew;
        return SpinMirror::None;
    }
    void calculate(const std::array<std::string,3>& names,bool check_spinor) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic chi0 needs set_parallel");
        gdla::detail::ScopedOptions scope(resolved_options_);
        require(comm_->value,cs_.count(names[0]) && positive_.count(names[1]) && negative_.count(names[2]),
                "Missing periodic chi0 input");
        auto& c_input=cs_.at(names[0]);
        blas_->real_c=std::is_same_v<T,std::complex<double>> && c_input.real;
        const auto& cs_store=c_input.store;
        const auto& pos_store=positive_.at(names[1]);
        const auto& neg_store=negative_.at(names[2]);
        // Every rank holds the same reduced flag for C, so all ranks agree here.
        if (!check_spinor && mirror_==Mirror::hermitian && !c_input.real)
            throw std::invalid_argument("Periodic chi0 Hermitian symmetry requires real C");
        Native result;
        Dispatch route;
        Chi0Dispatch path;
        route.translation_grid=translation_grid_;
        if (check_spinor) {
            if (c_input.real && !pos_store.owner.empty() && !neg_store.owner.empty() &&
                !cs_store.owner.empty()) {
                const auto relation=spin_mirror(pos_store,neg_store);
                route.transpose_symmetry=relation!=SpinMirror::None;
                route.conjugate=relation==SpinMirror::Adjoint;
            }
        } else {
            route.transpose_symmetry=mirror_!=Mirror::off;
            route.conjugate=mirror_==Mirror::hermitian;
        }
        if (pos_store.owner.empty() || neg_store.owner.empty() || cs_store.owner.empty()) {
            plan_.reset();
            plan_stats_={};
#if DDLA_HAS_GPU
            device_closures_.reset();
#endif
            chi0s.swap(result);
            dispatch_=route;
            path_=path;
            return;
        }
        // The ledger allocates nothing, so it cannot fail on one rank here.
        auto& ledger=ChiMemoryLedger::instance();
        ledger.reset_peaks(memory_report_);
        ledger.mark("begin");
        Verdict verdict(comm_->value);
        bool modifying_sites=false;
        try {
            // Identical signed directories have identical dependency sets.
            // Their numerical tiles and transfers remain independent.
            const bool same_support=pos_store.owner==neg_store.owner;
            const double started=MPI_Wtime();
            // Spinor symmetry can change with values alone. The plan stores
            // which blocks are omitted, while conjugation is chosen per call.
            const bool reuse=plan_ && plan_->use_mirrors==route.transpose_symmetry &&
                plan_->inputs.matches(cs_store.owner,pos_store.owner,neg_store.owner);
            if (!reuse) {
                plan_.reset();
                verdict.run([&] {
                    auto next=std::make_unique<ChiPlan>();
                    next->use_mirrors=route.transpose_symmetry;
                    build_dependencies(*next,cs_store.owner,pos_store.owner,neg_store.owner,same_support);
                    plan_=std::move(next);
                });
                verdict.agree();
            }
            const auto& plan=*plan_;
            const PeriodicPlanStats stats{reuse,plan.outputs,MPI_Wtime()-started};
            if (plan.outputs)
                path={translation_grid_ ? "translation-grid" : local_y_ ? "local-y" : "atom-pair",
                      ranks_>1 ? "host-mpi" : "none"};

            // Reuse packed C across time points while C and the atoms it serves are
            // unchanged. Only the atoms in held_all are packed; the right layout only
            // for this rank's right atoms; the other planned atoms keep their shape.
            const bool right_c=keep_right_c();
            const auto& held=plan.held_all[rank_];
            const auto& right_set=plan.right_all[rank_];
            auto ready=[&](int a) {
                const auto it=cached_sites_.find(a);
                if (it==cached_sites_.end() || it->second.version!=c_input.version) return false;
                if (held.count(a)) {
                    if (blas_->uses_gpu() ? !it->second.on_device : it->second.left.empty()) return false;
                }
                return !(right_c && right_set.count(a) && it->second.right.empty());
            };
            bool cache_hit=cached_c_store_==&cs_store;
            for (int a:plan.needed_c_all[rank_]) cache_hit=cache_hit && ready(a);
            int all_cached=cache_hit ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE,&all_cached,1,MPI_INT,MPI_MIN,comm_->value);
            if (!all_cached) {
                if (cached_c_store_!=&cs_store) {
#if DDLA_HAS_GPU
                    if (cached_c_store_ && blas_->uses_gpu()) {
                        for (auto& entry : cs_) {
                            auto& cin = entry.second;
                            if (&cin.store==cached_c_store_ && cin.dropped_local) {
                                verdict.run([&] { restore_local_from_device(cin); });
                                verdict.agree();
                                break;
                            }
                        }
                    }
#endif
                    clear_site_cache();
                } else {
#if DDLA_HAS_GPU
                    if (c_input.dropped_local && blas_->uses_gpu()) {
                        verdict.run([&] { restore_local_from_device(c_input); });
                        verdict.agree();
                    }
#endif
                }
                modifying_sites=true;
                // Fetch only the C keys of the atoms each rank holds. First drop the
                // packed C of atoms this rank no longer holds, so that the cache stays
                // bounded when the held atoms change between calls; one agreement
                // covers both steps.
                std::vector<std::set<Key>> want_c;
                verdict.run([&] {
                    for (auto& [atom,site]:cached_sites_) {
                        if (held.count(atom) || (site.left.empty() && site.right.empty() && !site.on_device)) continue;
                        auto shape=chi_site_shape<T>(site.aux,site.ao,plan.c_by_atom.at(atom),ao_);
                        shape.atom=atom;
                        shape.version=c_input.version;
                        blas_->erase_coefficient(site.coeff_key());
                        cached_left_bytes_-=site_left_bytes(site);
                        cached_right_bytes_-=site.right.size()*sizeof(T);
                        site=std::move(shape);
                        left_charge_.set(ChiBuffer::CLeft,cached_left_bytes_);
                        right_charge_.set(ChiBuffer::CRight,cached_right_bytes_);
                    }
                    want_c.resize(ranks_);
                    for (int r=0; r<ranks_; ++r)
                        for (int a:plan.held_all[r])
                            for (const auto& ck:plan.c_by_atom.at(a)) want_c[r].insert(ck);
                });
                verdict.agree();
                Tiles fetched_c=fetch_needed(C,cs_store,want_c,verdict);
                ChiCharge fetched_charge(ChiBuffer::CFetch,tile_bytes(fetched_c));
                ledger.mark("c_fetched");
                verdict.run([&] {
                    ChiTimer timer(ChiPhase::Pack);
                    // Pack one atom at a time and drop its fetched tiles at once, so the
                    // fetched copy and the packed panels never coexist in full.
                    for (auto it=fetched_c.begin();it!=fetched_c.end();) {
                        const int atom=it->first[0];
                        auto end=it;
                        std::vector<const std::pair<const Key,RI::Tensor<T>>*> tiles;
                        for (;end!=fetched_c.end() && end->first[0]==atom;++end) tiles.push_back(&*end);
                        if (!ready(atom)) {
                            auto site=pack_chi_site(tiles,right_c && right_set.count(atom));
                            site.atom=atom;
                            site.version=c_input.version;
                            const auto old=cached_sites_.find(atom);
                            if (old!=cached_sites_.end()) {
                                if (!old->second.left.empty() || old->second.on_device)
                                    blas_->erase_coefficient(old->second.coeff_key());
                                cached_left_bytes_-=site_left_bytes(old->second);
                                cached_right_bytes_-=old->second.right.size()*sizeof(T);
                            }
                            cached_left_bytes_+=site_left_bytes(site);
                            cached_right_bytes_+=site.right.size()*sizeof(T);
                            cached_sites_.insert_or_assign(atom,std::move(site));
                            left_charge_.set(ChiBuffer::CLeft,cached_left_bytes_);
                            right_charge_.set(ChiBuffer::CRight,cached_right_bytes_);
                        }
                        it=fetched_c.erase(it,end);
                        fetched_charge.set(tile_bytes(fetched_c));
                    }
                    for (int a:plan.needed_c_all[rank_])
                        if (!cached_sites_.count(a)) {
                            auto shape=chi_site_shape<T>(int(aux_.at(a)),int(ao_.at(a)),plan.c_by_atom.at(a),ao_);
                            shape.atom=a;
                            shape.version=c_input.version;
                            cached_sites_.emplace(a,std::move(shape));
                        }
#if DDLA_HAS_GPU
                    // Upload held sites to device once (keyed by (atom, version)) and
                    // release the redundant host panels while retaining their logical
                    // CLeft ledger charge until the site is evicted.
                    if (blas_->uses_gpu()) {
                        for (int a:held) {
                            auto& site=cached_sites_.at(a);
                            if (site.on_device) continue;
                            if (blas_->real_c)
                                blas_->upload_real_left(site.coeff_key(),site.left.data(),site.left.size());
                            else
                                blas_->upload_left(site.coeff_key(),site.left.data(),site.left.size());
                            site.on_device=true;
                            std::vector<T>().swap(site.left);
                        }
                    }
#endif
                    cached_c_store_=&cs_store;
                    ledger.mark("c_packed");
                });
                verdict.agree();
                modifying_sites=false;
            }

            // Fetch only the G+ and G- tiles needed by each rank's half-contractions and direct closures.
            Tiles pos=fetch_needed(G,pos_store,plan.want_pos,verdict);
            Tiles neg=fetch_needed(G,neg_store,same_support?plan.want_pos:plan.want_neg,verdict);
            ChiCharge g_charge(ChiBuffer::G,tile_bytes(pos)+tile_bytes(neg));
            ledger.mark("g_fetched");

            const auto& cs=cached_sites_;
            const auto& left=plan.left_all[rank_];
            const auto& right=plan.right_all[rank_];
            MPI_Comm x_comm=MPI_COMM_NULL;
#if DDLA_HAS_GPU
            bool use_device_closures=false;
            struct ClosuresGuard {
                ChiDeviceClosures<T>* ptr=nullptr;
                ~ClosuresGuard() { if (ptr) ptr->end_call(); }
            } closures_guard;
            verdict.run([&] {
                // With held C every rank must take part in the shared X batches.
                if (blas_->uses_gpu() && (!plan.local.empty() || !plan.producers.empty())) {
                    if (!device_closures_)
                        device_closures_=std::make_unique<ChiDeviceClosures<T>>(*blas_);
                    if (!device_closures_->begin(plan.local,cs,device_out_words_))
                        throw std::runtime_error("Periodic chi0 GPU output exceeds device budget");
                    closures_guard.ptr=device_closures_.get();
                    use_device_closures=true;
                }
            });
#endif
            // Equal left atom sets give all ranks the same X panels and offsets.
            if (shared_x_ && ranks_>1 &&
                std::all_of(plan.left_all.begin(),plan.left_all.end(),[&](const auto& atoms){return atoms==left;})) {
                verdict.agree();
                int ready=!blas_->uses_gpu();
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
                if (blas_->uses_gpu()) ready=use_device_closures;
#endif
                MPI_Allreduce(MPI_IN_PLACE,&ready,1,MPI_INT,MPI_MIN,comm_->value);
                if (ready) x_comm=comm_->value;
            }
            route.shared_x=x_comm!=MPI_COMM_NULL;
            const bool share=x_comm!=MPI_COMM_NULL;
            const bool gpu=blas_->uses_gpu();
            // With sectors, build only the crossed Y of local outputs and
            // the direct/crossed X needed by this rank or its sharing group.
            const bool stream_y=translation_grid_ || local_y_ || sectors_.active();
            std::array<std::set<Key>,2> required_x;
            std::set<Key> crossed;
            Tiles sums;
            ChiCharge out_charge;
            std::vector<Key> keys;
            std::vector<ChiCloseScratch<T>> scratch;
            verdict.run([&] {
                if (sectors_.active()) {
                    required_x[0]=chi_required_x(plan.local_all,rank_,share,plan.c_by_atom,pos_store.owner,period_);
                    if (!same_support) required_x[1]=chi_required_x(plan.local_all,rank_,share,plan.c_by_atom,neg_store.owner,period_);
                }
                if (stream_y)
                    for (const auto& k:plan.local) crossed.insert(reversed_key(k,period_));
                if (gpu) return;
                keys.assign(plan.local.begin(),plan.local.end());
                scratch.resize(std::size_t(thread_count()));
            });
            // With shared X the GPU sign routine starts with collectives, so a
            // local failure must be agreed on first. The CPU agrees after each
            // sign's planning, before its first exchange. Without sharing
            // nothing below is collective until the final agreement.
            if (share && gpu) verdict.agree();
            // Words of one host round of direct X, at most INT_MAX for the
            // Allgatherv counts.
            const std::size_t round_words=std::min<std::size_t>(x_round_words_,INT_MAX);
            const auto* stars=stars_.empty()?nullptr:&stars_;
            for (int group=0;group<(same_support ? 1 : 2);++group) {
                const ChiSignGroup<T> signs{group ? pos : neg,group ? neg : pos,same_support};
                const auto* demand=sectors_.active()?&required_x[group]:nullptr;
                if (gpu) {
                    verdict.run([&] {
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
                        if (!use_device_closures) return;
                        if (!plan.producers.empty() && !share)
                            throw std::logic_error("Periodic chi0 holds part of C without shared X");
                        if (!device_closures_->add_resident_group(cs,left,right,ao_,period_,signs,stream_y,x_comm,
                                                                 device_x_words_,demand,stars,route.restored_x,
                                                                 plan.producers.empty() ? nullptr : &plan.producers))
                            throw std::runtime_error("Periodic chi0 GPU intermediates exceed device budget");
#else
                        throw std::runtime_error("Periodic chi0 GPU requires device-resident kernels");
#endif
                    });
                    if (share) verdict.agree();
                    continue;
                }
                // Direct X streams through bounded rounds. With shared X the panels
                // of a round are split over the ranks and gathered in place; every
                // output owner then closes the round before the buffer is reused.
                ChiXRounds<T> rounds;
                ChiHalfY<T> half_y;
                std::vector<RI::Tensor<T>*> outs;
                std::vector<const T*> direct_g,crossed_y;
                std::vector<char> have;
                verdict.run([&] {
                    outs.assign(keys.size(),nullptr);
                    direct_g.assign(keys.size(),nullptr);
                    crossed_y.assign(keys.size(),nullptr);
                    have.assign(keys.size(),0);
                    std::vector<std::size_t> ends;
                    auto panels=chi_x_panels(cs,signs.first_inner,left,ao_,period_,round_words,ends,demand);
                    // Restricted producers presume shared X; the planning above ensures it.
                    if (!plan.producers.empty() && !share)
                        throw std::logic_error("Periodic chi0 holds part of C without shared X");
                    rounds.plan(std::move(panels),std::move(ends),share?ranks_:1,&ao_,stars,
                                plan.producers.empty() ? nullptr : &plan.producers);
                    {
                        ChiTimer timer(ChiPhase::YBuild);
                        half_y.plan(chi_half_panels(cs,signs.first_outer,right,ao_,period_,true,
                                                    stream_y?&crossed:nullptr));
                    }
                });
                for (int sign=0;sign<signs.size();++sign) {
                    const bool swapped=group || sign;
                    const auto& outer=signs.outer(sign);
                    const auto& inner=signs.inner(sign);
                    verdict.run([&] {
                        const auto& y=half_y.compute(outer,period_);
                        ledger.mark("y_built");
                        out_charge.set(ChiBuffer::Output,output_bytes(plan.local));
                        for (std::size_t i=0;i<keys.size();++i) {
                            const auto& k=keys[i];
                            auto [it,fresh]=sums.try_emplace(k,shape(W,k,ao_,aux_));
                            outs[i]=&it->second;
                            have[i]=fresh?0:1;
                            const auto g=outer.find(k);
                            direct_g[i]=g==outer.end()?nullptr:g->second.ptr();
                            const auto m=y.find(reversed_key(k,period_));
                            crossed_y[i]=m==y.end()?nullptr:m->second.ptr();
                        }
                    });
                    if (share) verdict.agree();
                    for (std::size_t r=0;r<rounds.rounds();++r) {
                        verdict.run([&] {
                            ChiTimer timer(ChiPhase::XProduce);
                            rounds.produce(r,inner,period_,share?rank_:0,share?ranks_:1);
                        });
                        if (share) {
                            verdict.agree();
                            ChiTimer timer(ChiPhase::XExchange);
                            require(x_comm,rounds.exchange(x_comm),"Periodic chi0 X exchange failed");
                        }
                        if (!r) ledger.mark(swapped ? "x_round0_neg" : "x_round0_pos");
                        verdict.run([&] {
                            ChiTimer timer(ChiPhase::Close);
                            route.restored_x+=rounds.restore();
                            ChiWorkerErrors errors;
                            auto find=[&](const Key& k) { return rounds.find(k); };
                            #pragma omp parallel for schedule(dynamic) if(keys.size()>1)
                            for (std::size_t i=0;i<keys.size();++i) {
                                errors.run([&] {
                                    const auto& k=keys[i];
                                    have[i]=chi_close(k,cs.at(k[0]),cs.at(k[1]),period_,find,direct_g[i],crossed_y[i],
                                                      outs[i]->ptr(),have[i]!=0,scratch[thread_index()])?1:0;
                                });
                            }
                            errors.rethrow();
                        });
                    }
                    verdict.run([&] {
                        for (std::size_t i=0;i<keys.size();++i)
                            if (!have[i]) sums.erase(keys[i]);
                        ledger.mark(swapped ? "closed_neg" : "closed_pos");
                    });
                }
            }
            verdict.run([&] {
#if DDLA_HAS_GPU
                if (use_device_closures) {
                    device_closures_->finish(result);
                    if (const char* transport=device_closures_->shared_x_transport())
                        path={"shared-x",transport};
                }
#endif
                for (auto& [k,t]:sums) result[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(t));
                route.mirrored=add_mirrors(plan.local,plan.mirrors,route.conjugate,result);
                // The returned blocks, mirrors included.
                std::size_t bytes=0;
                for (const auto& [atom,row]:result) bytes+=tile_bytes(row);
                out_charge.set(ChiBuffer::Output,bytes);
                ledger.mark("mirrored");
            });
            verdict.agree();
#if DDLA_HAS_GPU
            // Drop redundant host C store once every atom of this C is resident on
            // device on every rank (reversible via restore_local_from_device if needed).
            if (blas_->uses_gpu() && !c_input.dropped_local) {
                int all_atoms_on_device=1;
                for (const auto& [atom,keys]:plan.c_by_atom) {
                    const auto it=cached_sites_.find(atom);
                    if (it==cached_sites_.end() || !it->second.on_device ||
                        it->second.version!=c_input.version) {
                        all_atoms_on_device=0;
                        break;
                    }
                }
                MPI_Allreduce(MPI_IN_PLACE,&all_atoms_on_device,1,MPI_INT,MPI_MIN,comm_->value);
                if (all_atoms_on_device) {
                    c_input.store.local.clear();
                    c_input.dropped_local=true;
                }
            }
#endif
            if (memory_report_) ledger.report(comm_->value,"cal_chi0s");
            plan_stats_=stats;
        } catch (...) {
            plan_.reset();
#if DDLA_HAS_GPU
            device_closures_.reset();
            if (!blas_->uses_gpu() || modifying_sites) clear_site_cache();
#else
            clear_site_cache();
#endif
            throw;
        }
        chi0s.swap(result);
        dispatch_=route;
        path_=path;
    }
private:
    // Retain topology and routes only. Numerical G tiles, packed C and
    // device pointers are always rebound to the current time point.
    struct ChiPlan {
        periodic_detail::PeriodicPlanKey inputs;
        std::size_t outputs=0;
        bool use_mirrors=false;
        std::map<int,std::vector<Key>> c_by_atom;
        std::vector<Key> local;
        std::map<Key,Key> mirrors;
        std::vector<std::set<int>> left_all,right_all,needed_c_all,held_all;
        std::vector<std::set<Key>> local_all;
        std::map<int,std::vector<int>> producers;
        std::vector<std::vector<Key>> want_pos,want_neg;
    };
    std::unique_ptr<ChiPlan> plan_;
    periodic_detail::PeriodicPlanStats plan_stats_;

    void build_dependencies(ChiPlan& plan,const periodic_detail::Directory& cs,
                            const periodic_detail::Directory& pos,const periodic_detail::Directory& neg,
                            bool same_support) const {
        using namespace periodic_detail;
        plan.inputs={cs,pos,neg};
        std::vector<std::set<int>> left_nbrs,right_nbrs;
        for (auto* sets:{&plan.left_all,&plan.right_all,&plan.needed_c_all,&left_nbrs,&right_nbrs}) sets->resize(ranks_);
        plan.local_all.resize(ranks_);
        for (const auto& [k,owner]:cs) plan.c_by_atom[k[0]].push_back(k);
        // Summed AO width of the C neighbours of each atom.
        std::map<int,double> width;
        for (const auto& [a,ckeys]:plan.c_by_atom)
            for (const auto& ck:ckeys) width[a]+=double(ao_.at(ck[1]));
        auto outputs=chi_output_keys(plan.c_by_atom,pos,neg,period_,sectors_);
        std::map<Key,int> owners;
        // Only the contracted block of each mirror pair gets an owner.
        if (plan.use_mirrors) outputs=mirror_pairs(outputs,plan.mirrors);
        auto bytes=[&](const Key& k){return sizeof(T)*aux_.at(k[0])*aux_.at(k[1]);};
        if (translation_grid_) {
            // Estimated closure cost of an output (A,B,R).
            auto cost=[&](const Key& k) {
                const double u=double(aux_.at(k[0])),p=double(ao_.at(k[0]));
                const double v=double(aux_.at(k[1])),q=double(ao_.at(k[1]));
                // Direct: u·W_B·q·(p+v) over the neighbours of B. Crossed: u·v·p·q.
                return u*q*(width.at(k[1])*(p+v)+v*p);
            };
            // The packed C of a right atom, and the device output arena of a rank.
            auto held=[&](int b) {
                return double(sizeof(T))*double(aux_.at(b))*double(ao_.at(b))*width.at(b);
            };
            const double cap=blas_->uses_gpu() ? double(device_out_words_)*double(sizeof(T)) :
                                                 std::numeric_limits<double>::infinity();
            owners=translation_owners(outputs,ranks_,aux_,ao_,cost,bytes,held,cap);
        } else {
            owners=place_periodic(outputs,ranks_,Placement::AtomGrid,bytes);
        }
        plan.outputs=owners.size();
        for (const auto& [k,owner]:owners) {
            plan.left_all[owner].insert(k[0]);
            plan.right_all[owner].insert(k[1]);
            plan.needed_c_all[owner].insert(k[0]);
            plan.needed_c_all[owner].insert(k[1]);
            plan.local_all[owner].insert(k);
            if (owner==rank_) plan.local.push_back(k);
        }
        if (translation_grid_ && shared_x_) {
            // Shared X needs the same left atoms, so the same X panels, on
            // every rank, also on a rank that closes none of an atom's outputs.
            std::set<int> all;
            for (const auto& atoms:plan.left_all) all.insert(atoms.begin(),atoms.end());
            for (int r=0; r<ranks_; ++r) {
                plan.left_all[r]=all;
                plan.needed_c_all[r].insert(all.begin(),all.end());
            }
        }
        // A rank holds the packed C of the atoms in held_all and only the
        // shape (neighbours, widths) of the other atoms it plans with.
        // With shared X, the X panels of an atom go to the ranks that
        // close it as a right atom and so hold its C anyway, widened to
        // neighbouring ranks until the atom has at least its share of the
        // X work in producers. Few atoms (dense k) keep every rank
        // producing every atom, as before; many atoms (supercells) spread C.
        plan.held_all=plan.needed_c_all;
        if (translation_grid_ && shared_x_ && ranks_>1) {
            const auto& all=plan.left_all[rank_];
            auto x_work=[&](int a) { return double(aux_.at(a))*double(ao_.at(a))*width.at(a); };
            double total=0;
            for (int a:all) total+=x_work(a);
            for (int r=0; r<ranks_; ++r)
                for (int b:plan.right_all[r])
                    if (all.count(b)) plan.producers[b].push_back(r);
            for (int a:all) {
                auto& ranks=plan.producers[a];
                // An atom no rank closes as a right atom stays on every rank.
                const auto need=ranks.empty() ? std::size_t(ranks_) : std::size_t(
                    std::clamp(std::ceil(double(ranks_)*x_work(a)/total-1e-9),1.0,double(ranks_)));
                std::set<int> chosen(ranks.begin(),ranks.end());
                int lo=ranks.empty() ? 0 : ranks.front(),hi=ranks.empty() ? -1 : ranks.back();
                for (bool up=true; chosen.size()<need; up=!up) {
                    if ((up || lo==0) && hi+1<ranks_) chosen.insert(++hi);
                    else if (lo>0) chosen.insert(--lo);
                    else for (int r=0; r<ranks_ && chosen.size()<need; ++r) chosen.insert(r);
                }
                ranks.assign(chosen.begin(),chosen.end());
            }
            if (std::all_of(plan.producers.begin(),plan.producers.end(),
                            [&](const auto& entry){return entry.second.size()==std::size_t(ranks_);}))
                plan.producers.clear();
            else {
                for (int r=0; r<ranks_; ++r) plan.held_all[r]=plan.right_all[r];
                for (const auto& [a,ranks]:plan.producers)
                    for (int r:ranks) plan.held_all[r].insert(a);
            }
        }
        for (int r=0; r<ranks_; ++r) {
            for (int a:plan.left_all[r])
                for (const auto& ck:plan.c_by_atom.at(a)) left_nbrs[r].insert(ck[1]);
            for (int b:plan.right_all[r])
                for (const auto& ck:plan.c_by_atom.at(b)) right_nbrs[r].insert(ck[1]);
        }
        // A rank needs its own requests plus only the keys it sends to
        // peers. Traversing the ordered directory keeps both ends aligned.
        auto requests=[&](const Directory& g) {
            std::vector<std::vector<Key>> want(ranks_);
            for (const auto& entry:g) {
                const Key& k=entry.first;
                auto needs=[&](int r) {
                    return left_nbrs[r].count(k[0]) || right_nbrs[r].count(k[1]) || plan.local_all[r].count(k);
                };
                if (entry.second==rank_) {
                    for (int r=0;r<ranks_;++r) if (needs(r)) want[r].push_back(k);
                } else if (needs(rank_)) want[rank_].push_back(k);
            }
            return want;
        };
        plan.want_pos=requests(pos);
        if (!same_support) plan.want_neg=requests(neg);
        if (!sectors_.active()) plan.local_all.clear();
    }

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
            const auto m=reversed_key(k,period_);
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
        struct Job { const T* src; T* dst; std::size_t rows,cols; };
        std::vector<Job> jobs;
        for (const auto& k:local) {
            const auto m=mirrors.find(k);
            if (m==mirrors.end()) continue;
            const auto row=result.find(k[0]);
            if (row==result.end()) continue;
            const auto tile=row->second.find(std::make_pair(k[1],cell(k)));
            if (tile==row->second.end()) continue;
            const auto& source=tile->second;
            const std::size_t rows=source.shape[0],cols=source.shape[1];
            const auto& mirror=m->second;
            auto [it,fresh]=result[mirror[0]].emplace(std::make_pair(mirror[1],cell(mirror)),
                                                      RI::Tensor<T>({cols,rows}));
            jobs.push_back({source.ptr(),it->second.ptr(),rows,cols});
        }
        parallel_tiles(jobs.size(),[&](std::size_t idx) {
            const auto& job=jobs[idx];
            const std::size_t rows=job.rows,cols=job.cols;
            const T* src=job.src;
            T* dst=job.dst;
            constexpr std::size_t edge=32;
            for (std::size_t i0=0;i0<rows;i0+=edge) for (std::size_t j0=0;j0<cols;j0+=edge)
                for (std::size_t i=i0;i<std::min(rows,i0+edge);++i)
                    for (std::size_t j=j0;j<std::min(cols,j0+edge);++j)
                        dst[j*rows+i]=src[i*cols+j];
            if constexpr (!std::is_floating_point_v<T>)
                if (conjugate)
                    for (std::size_t i=0;i<rows*cols;++i) dst[i]=std::conj(dst[i]);
        });
        return jobs.size();
    }
    std::size_t output_bytes(const std::vector<Key>& keys) const {
        std::size_t bytes=0;
        for (const auto& k:keys) bytes+=sizeof(T)*aux_.at(k[0])*aux_.at(k[1]);
        return bytes;
    }
    // The host closures read the right layout of C from a packed copy unless
    // LIBGDLA_PERIODIC_CHI0_C=left asks them to gather it per neighbour from
    // the left layout. The GPU builds its right layout on the device.
    bool keep_right_c() const {
        if (blas_->uses_gpu()) return false;
        return resolved_options_.periodic_chi0.coeff_storage != gdla::PeriodicChi0CoeffStorage::LeftOnly;
    }
    static int thread_count() {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    }
    static int thread_index() {
#ifdef _OPENMP
        return omp_get_thread_num();
#else
        return 0;
#endif
    }
    static std::size_t site_left_bytes(const periodic_detail::ChiSite<T>& site) noexcept {
        return !site.left.empty() ? site.left.size()*sizeof(T)
                                  : (site.on_device ? site.panel_size()*sizeof(T) : 0);
    }
    void clear_site_cache() {
        cached_left_bytes_=cached_right_bytes_=0;
        left_charge_.release(); right_charge_.release();
        cached_sites_.clear();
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
    template<class Requests>
    Tiles fetch_needed(periodic_detail::Field field,const Store& store,
                       const Requests& want,
                       periodic_detail::Verdict& verdict) const {
        using namespace periodic_detail;
        Tiles out;
        std::map<int,std::vector<T>> send_bufs,recv_bufs;
        std::map<int,std::vector<std::pair<Key,int>>> recv_items;
        std::vector<MPI_Request> reqs;
        ChiCharge buffers;
        verdict.run([&] {
            for (const auto& k:want[rank_]) {
                const int owner=store.owner.at(k);
                if (owner==rank_) {
                    out.emplace(k,store.local.at(k));
                } else {
                    recv_items[owner].emplace_back(k,count(shape(field,k,ao_,aux_)));
                }
            }
            struct SendCopy { const T* src; int peer; std::size_t off; int n; };
            std::vector<SendCopy> send_copies;
            std::map<int,std::size_t> send_sizes;
            for (int r=0; r<ranks_; ++r) {
                if (r==rank_) continue;
                for (const auto& k:want[r]) {
                    if (store.owner.at(k)!=rank_) continue;
                    const auto& t=store.local.at(k);
                    const int n=count(t.shape);
                    auto& off=send_sizes[r];
                    send_copies.push_back({t.ptr(),r,off,n});
                    off+=static_cast<std::size_t>(n);
                }
            }
            for (const auto& [peer,tot]:send_sizes) send_bufs[peer].resize(tot);
            std::vector<T*> send_dsts(send_copies.size());
            for (std::size_t i=0;i<send_copies.size();++i)
                send_dsts[i]=send_bufs.at(send_copies[i].peer).data()+send_copies[i].off;
            parallel_tiles(send_copies.size(),[&](std::size_t i) {
                std::copy_n(send_copies[i].src,send_copies[i].n,send_dsts[i]);
            });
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
            std::size_t words=0;
            for (const auto& [peer,buf]:send_bufs) words+=buf.size();
            for (const auto& [peer,buf]:recv_bufs) words+=buf.size();
            buffers.set(field==C ? ChiBuffer::CFetch : ChiBuffer::G,words*sizeof(T));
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
            struct UnpackCopy { const T* src; T* dst; int n; };
            std::vector<UnpackCopy> copies;
            for (const auto& [peer,items]:recv_items) {
                const auto& buf=recv_bufs.at(peer);
                std::size_t off=0;
                for (const auto& [k,n]:items) {
                    auto [it,fresh]=out.emplace(k,RI::Tensor<T>(shape(field,k,ao_,aux_)));
                    copies.push_back({buf.data()+off,it->second.ptr(),n});
                    off+=static_cast<std::size_t>(n);
                }
            }
            parallel_tiles(copies.size(),[&](std::size_t i) {
                std::copy_n(copies[i].src,copies[i].n,copies[i].dst);
            });
        });
        verdict.agree();
        return out;
    }

    struct CInput {
        Store store;
        bool real=true;  // Every rank's C is real.
        std::uint64_t version=0;
        bool dropped_local=false;
    };
#if DDLA_HAS_GPU
    void restore_local_from_device(CInput& c_in) {
        if (!c_in.dropped_local) return;
        std::map<int,std::vector<Key>> owned_by_atom;
        for (const auto& [k,owner]:c_in.store.owner)
            if (owner==rank_) owned_by_atom[k[0]].push_back(k);
        std::vector<T> panel;
        for (const auto& [atom,keys]:owned_by_atom) {
            const auto& site=cached_sites_.at(atom);
            blas_->download_left(site.coeff_key(),site.panel_size(),panel);
            std::map<Key,const periodic_detail::ChiNeighbor*> lookup;
            for (const auto& e:site.neighbors) lookup.emplace(e.key,&e);
            const std::size_t rows=std::size_t(site.aux)*site.ao,width=std::size_t(site.width);
            for (const auto& k:keys) {
                const auto& e=*lookup.at(k);
                RI::Tensor<T> tile({std::size_t(site.aux),std::size_t(site.ao),std::size_t(e.width)});
                const std::size_t w=std::size_t(e.width);
                for (std::size_t r=0;r<rows;++r)
                    std::copy_n(panel.data()+r*width+std::size_t(e.offset),w,tile.ptr()+r*w);
                c_in.store.local.emplace(k,std::move(tile));
            }
        }
        c_in.dropped_local=false;
    }
#endif

    Basis ao_,aux_;
    std::optional<gdla::Options> explicit_options_;
    gdla::Options resolved_options_{};
    std::optional<bool> libri_requested_;
    bool libri_active_=false;
#if GDLA_HAS_LIBRI_BACKEND
    std::unique_ptr<libri_detail::RpaBackend<T>> libri_;
#endif
    Cell period_{};
    periodic_detail::OutputSectors sectors_;
    XStars stars_;
    bool gpu_=false;
    bool translation_grid_=false;
    bool shared_x_=false;
    bool local_y_=false;
    // unset: the caller has not chosen, so the environment or off applies.
    enum class Mirror { off, transpose, hermitian, unset };
    Mirror symmetry_=Mirror::unset;       // Requested before set_parallel.
    Mirror mirror_=Mirror::off;           // Agreed in set_parallel.
    bool layout_explicit_=false;
    // Agreed in set_parallel: budgets of the active backend in words of T
    // (smallest over the ranks), and whether each call reports its buffers.
    std::size_t x_round_words_=0,device_x_words_=0,device_out_words_=0;
    bool memory_report_=false;
    Dispatch dispatch_;
    Chi0Dispatch path_;
    int rank_=0,ranks_=0;
    std::unique_ptr<periodic_detail::Comm> comm_;
    std::unique_ptr<periodic_detail::ChiProducts<T>> blas_;
#if DDLA_HAS_GPU
    // Declared after blas_ so device buffers are retired before the GPU queue.
    std::unique_ptr<periodic_detail::ChiDeviceClosures<T>> device_closures_;
#endif
    // C and its realness are stored together so that one map update covers both.
    std::uint64_t next_c_version_=0;
    std::map<std::string,CInput> cs_;
    std::map<std::string,Store> positive_,negative_;
    const Store* cached_c_store_=nullptr;
    std::size_t cached_left_bytes_=0,cached_right_bytes_=0;
    periodic_detail::ChiCharge left_charge_,right_charge_;
    Sites cached_sites_;
};
} // namespace gdla::contractions

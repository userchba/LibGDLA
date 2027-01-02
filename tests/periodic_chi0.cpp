#include <gdla/contractions/periodic_chi0.hpp>
#include <gdla/gdla_config.h>
#include <RI/physics/RPA.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <tuple>

namespace {
using namespace gdla::contractions;
using periodic_detail::Cell;
using periodic_detail::Basis;
using Point=std::array<double,3>;
const std::array<Point,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
// verify_held_c swaps in a larger cell for a while.
Basis ao{{3,2},{8,1}}, aux{{3,1},{8,2}};
std::map<int,Point> positions{{3,{0,0,0}},{8,{.5,.5,.5}}};
template<class T> using Input=typename PeriodicPolarizability<T>::Native;
// The GPU default shares X only when the build has a device transport for it.
constexpr bool default_shared_x=GDLA_HAS_SHARED_X;

// automatic and the env_ layouts select no layout; the env_ layouts set the environment.
enum class Layout { automatic, atom_pair, translation, shared_x, local_y, env_atom_pair, env_shared_x };
// The mirror symmetries are opt-in. automatic and transpose use symmetric G,
// and automatic selects nothing, so no mirror runs. env_off keeps the plain
// fixture and selects off through the environment. The Hermitian cases use
// Hermitian G and real C; auto_hermitian selects nothing and env_hermitian
// selects the symmetry through the environment.
enum class Symmetry { off, automatic, transpose, env_off, hermitian, auto_hermitian, env_hermitian };

const char* name(Layout layout) {
    switch (layout) {
    case Layout::automatic: return "default";
    case Layout::atom_pair: return "atom-pair";
    case Layout::translation: return "translation";
    case Layout::shared_x: return "shared-x";
    case Layout::local_y: return "local-y";
    case Layout::env_atom_pair: return "env-atom-pair";
    case Layout::env_shared_x: return "env-shared-x";
    }
    return "?";
}
const char* name(Symmetry symmetry) {
    switch (symmetry) {
    case Symmetry::off: return "off";
    case Symmetry::automatic: return "default";
    case Symmetry::transpose: return "transpose";
    case Symmetry::env_off: return "env-off";
    case Symmetry::hermitian: return "hermitian";
    case Symmetry::auto_hermitian: return "default-hermitian";
    case Symmetry::env_hermitian: return "env-hermitian";
    }
    return "?";
}

template<class T>
Input<T> fixture(int f,int rank,int ranks,Cell period,bool split) {
    Input<T> result;
    int id=0;
    for (auto [a,p] : ao) for (auto [b,q] : ao)
        for (int x=0;x<period[0];++x) for (int y=0;y<period[1];++y,++id) {
            if ((id+f*3)%7==4) continue;
            RI::Shape_Vector shape{p,q};
            if (f==0) shape={aux.at(a),p,q};

            auto add=[&,a=a,b=b](int owner,Cell r,double fraction) {
                if (rank!=owner) return;
                RI::Tensor<T> t(shape);
                for (size_t i=0;i<shape.get_shape_all();++i) {
                    double re=double((id*3+i+f)%13+1)/19;
                    if ((id+i)%3==0) re=-re;
                    if constexpr (std::is_same_v<T,double>) t.ptr()[i]=fraction*re;
                    else t.ptr()[i]=fraction*T(re,double(int((id+f*2+i)%5)-2)/11);
                }
                result[a][{b,r}]=std::move(t);
            };
            add(id%ranks,{x,y,0},split ? .25 : 1);
            if (split) add((id+1)%ranks,{x-period[0],y+period[1],0},.75);
        }
    return result;
}

// Each contribution t at (a,b,r) adds t/2 there and t^T/2 (or t^H/2) at
// (b,a,-r), so the summed G obeys G_ab(R) = G_ba(-R)^T (or ^H).
template<class T>
Input<T> symmetric(const Input<T>& input,bool hermitian=false,bool skew=false) {
    Input<T> result;
    auto add=[&](int a,int b,Cell r,const RI::Tensor<T>& t,bool transpose) {
        const auto m=t.shape[0],n=t.shape[1];
        auto [it,fresh]=result[a].try_emplace({b,r},transpose ? RI::Shape_Vector{n,m} : t.shape);
        for (size_t i=0;i<m;++i) for (size_t j=0;j<n;++j) {
            T v=T(.5)*t.ptr()[i*n+j];
            if constexpr (!std::is_floating_point_v<T>) if (transpose && hermitian) v=std::conj(v);
            if (transpose && skew) v=-v;
            it->second.ptr()[transpose ? j*m+i : i*n+j]+=v;
        }
    };
    for (const auto& [a,row]:input) for (const auto& [br,t]:row) {
        const auto& [b,r]=br;
        add(a,b,r,t,false);
        add(b,a,Cell{-r[0],-r[1],-r[2]},t,true);
    }
    return result;
}

template<class T>
void configure(PeriodicPolarizability<T>& solver,bool gpu,Layout layout,Symmetry symmetry) {
    solver.use_gpu(gpu);
    switch (layout) {
    case Layout::atom_pair: solver.use_translation_grid(false); break;
    case Layout::translation: solver.use_translation_grid(true,false); break;
    case Layout::shared_x: solver.use_translation_grid(true,true); break;
    case Layout::local_y: solver.use_local_crossed_half(); break;
    default: break;
    }
    if (symmetry==Symmetry::off) solver.use_transpose_symmetry(false);
    if (symmetry==Symmetry::transpose) solver.use_transpose_symmetry();
    if (symmetry==Symmetry::hermitian) solver.use_hermitian_symmetry();
}

template<class T>
Input<T> real_part(Input<T> input) {
    if constexpr (!std::is_floating_point_v<T>)
        for (auto& [a,row]:input) for (auto& [br,t]:row)
            for (std::size_t i=0;i<t.shape.get_shape_all();++i) t.ptr()[i]=T(t.ptr()[i].real());
    return input;
}

// Every per-call buffer is released when cal_chi0s returns. The last output
// charge is the returned blocks, mirrors included, so the output peak covers
// them. On the CPU without mirrors the peak is the planned blocks, which all
// get a term, so a double charge shows.
template<class T>
int ledger_bad(const Input<T>& chi0s,bool gpu,bool mirror) {
    using periodic_detail::ChiBuffer;
    const auto& ledger=periodic_detail::ChiMemoryLedger::instance();
    long long held=0;
    for (auto b:{ChiBuffer::CFetch,ChiBuffer::G,ChiBuffer::XRound,ChiBuffer::Y,ChiBuffer::Output,
                 ChiBuffer::Scratch,ChiBuffer::DeviceX,ChiBuffer::DeviceY,ChiBuffer::DeviceOut})
        held+=ledger.current(b);
    long long bytes[2]={0,ledger.peak(ChiBuffer::Output)};
    for (const auto& [a,row]:chi0s) bytes[0]+=(long long)periodic_detail::tile_bytes(row);
    int bad=held!=0 || bytes[1]<bytes[0];
    MPI_Allreduce(MPI_IN_PLACE,bytes,2,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    if (!gpu && !mirror && bytes[0]>0 && bytes[1]>=2*bytes[0]) bad=1;
    return bad;
}

// Sums the blocks of every rank and compares them with ref, which only rank 0
// holds. A block on two ranks, a reference block on none or a wrong shape sets
// bad. Returns the largest absolute error on rank 0.
template<class T>
double reference_error(int rank,Cell period,const Input<T>& chi0s,const Input<T>& ref,int& bad) {
    double error=0;
    for (auto [a,p] : aux) for (auto [b,q] : aux)
        for (int x=-period[0]/2;x<(period[0]+1)/2;++x)
            for (int y=-period[1]/2;y<(period[1]+1)/2;++y) {
                auto k=std::make_pair(b,Cell{x,y,0});
                int present=chi0s.count(a) && chi0s.at(a).count(k);
                std::vector<T> value(p*q);
                if (present) {
                    const auto& t=chi0s.at(a).at(k);
                    if (t.shape.size()!=2 || t.shape[0]!=p || t.shape[1]!=q) bad=1;
                    else std::copy_n(t.ptr(),p*q,value.data());
                }
                MPI_Allreduce(MPI_IN_PLACE,&present,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE,value.data(),int(p*q),periodic_detail::datatype<T>(),MPI_SUM,MPI_COMM_WORLD);
                if (present>1) bad=1;
                if (!rank) {
                    const auto row=ref.find(a);
                    const RI::Tensor<T>* expect=nullptr;
                    if (row!=ref.end() && row->second.count(k)) expect=&row->second.at(k);
                    if (expect && expect->norm(2)>1e-12 && present!=1) bad=1;
                    for (size_t i=0;i<p*q;++i) {
                        double d=std::abs(value[i]-(expect ? expect->ptr()[i] : T(0)));
                        if (!std::isfinite(d)) bad=1;
                        error=std::max(error,d);
                    }
                }
            }
    return error;
}

// Exercise a change of relation on the same solver. Compare every output
// by global key because a mirrored result can live on a different rank.
void checked_spinor(int rank,int ranks,bool gpu) {
    using Z=std::complex<double>;
    const Cell period{3,2,1};
    PeriodicPolarizability<Z> solver(ao,aux);
    configure(solver,gpu,Layout::automatic,Symmetry::off);
    solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    enum Case { Adjoint, Skew, Mixed, Broken, ComplexC, Missing };
    for (Case test:{Adjoint,Skew,Mixed,Broken,ComplexC,Missing,Skew,ComplexC,Adjoint}) {
        auto field=[&](int f,int r,int n) {
            auto g=fixture<Z>(f,r,n,period,false);
            if (f==0) return test==ComplexC ? g : real_part<Z>(std::move(g));
            if (test==Missing && f==1) return g;
            const bool skew=test==Skew || (test==Mixed && f==2);
            auto a=symmetric<Z>(g,!skew,skew);
            if (test==Broken && f==2 && r==0)
                a.at(3).at({3,Cell{0,0,0}}).ptr()[0]+=Z(0,.25);
            return a;
        };
        solver.set_Cs(field(0,rank,ranks),0);
        solver.set_Gs_pos(field(1,rank,ranks),0);
        solver.set_Gs_neg(field(2,rank,ranks),0);
        solver.cal_chi0s_spinor();
        const auto dispatch=solver.last_dispatch();
        const bool enabled=test==Adjoint || test==Skew;
        int bad=dispatch.transpose_symmetry!=enabled || dispatch.conjugate!=(test==Adjoint);
        long count=long(dispatch.mirrored);
        MPI_Allreduce(MPI_IN_PLACE,&count,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD);
        if ((count>0)!=enabled) bad=1;
        Input<Z> ref;
        if (!rank) {
            RI::RPA<int,int,3,Z> plain;
            plain.set_parallel(MPI_COMM_SELF,positions,lattice,period);
            plain.set_symmetry(false,{});
            plain.set_Cs(field(0,0,1),0);
            plain.set_Gs_pos(field(1,0,1),0);
            plain.set_Gs_neg(field(2,0,1),0);
            plain.cal_chi0s();
            ref=std::move(plain.chi0s);
        }
        const double error=reference_error<Z>(rank,period,solver.chi0s,ref,bad);
        if (error>1.e-10) bad=1;
        MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
        if (!rank) std::cout<<"Checked spinor case="<<int(test)<<" mirrored="<<count
                            <<" max_abs="<<error<<" bad="<<bad<<std::endl;
        if (bad) throw std::runtime_error("Incorrect checked spinor mirror");
        solver.cal_chi0s();
        // The ordinary call uses the very same directories. Its dispatch
        // flag alone cannot detect stale mirrors in the cached plan.
        const auto plain=solver.last_dispatch();
        const double ordinary=reference_error<Z>(rank,period,solver.chi0s,ref,bad);
        if (plain.transpose_symmetry || plain.mirrored || (enabled && solver.last_plan().reused)
            || !std::isfinite(ordinary) || ordinary>1.e-10) bad=1;
        MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
        if (!rank) std::cout<<"Ordinary after spinor case="<<int(test)<<" max_abs="<<ordinary
                            <<" bad="<<bad<<std::endl;
        if (bad) throw std::runtime_error("Checked spinor mirror leaked to ordinary call");
    }
}

// shared: 1 requires the X exchange on every rank, 0 forbids it, -1 accepts either.
template<class T>
void verify(int rank,int ranks,Cell period,bool gpu,Layout layout,Symmetry symmetry,int shared=-1) {
    const bool hermitian=symmetry==Symmetry::hermitian || symmetry==Symmetry::auto_hermitian ||
                         symmetry==Symmetry::env_hermitian;
    const bool symmetric_input=hermitian || symmetry==Symmetry::automatic || symmetry==Symmetry::transpose;
    const bool expect_mirror=symmetry==Symmetry::hermitian || symmetry==Symmetry::env_hermitian ||
                             symmetry==Symmetry::transpose;
    const bool expect_conjugate=expect_mirror && hermitian && !std::is_floating_point_v<T>;
    const bool env_shared=layout==Layout::env_shared_x;
    // The CPU default always shares X; the GPU default only with a device transport.
    const bool default_grid=layout==Layout::automatic && (!gpu || default_shared_x);
    const bool expect_grid=layout==Layout::translation || layout==Layout::shared_x || env_shared || default_grid;
    const bool may_share=ranks>1 && (layout==Layout::shared_x || env_shared || default_grid);
    if (!may_share) shared=0;
    // Field 0 is C; the Hermitian cases make it real.
    auto prepare=[&](int f,Input<T> input)->Input<T> {
        if (!f) return hermitian ? real_part<T>(std::move(input)) : input;
        return symmetric_input ? symmetric<T>(input,hermitian) : input;
    };
    auto field=[&](int f){ return prepare(f,fixture<T>(f,rank,ranks,period,true)); };
    PeriodicPolarizability<T> solver(ao,aux);
    configure(solver,gpu,layout,symmetry);
    gdla::Options opts=gdla::default_options();
    if (layout==Layout::env_atom_pair) opts.periodic_chi0.layout=gdla::PeriodicChi0Layout::AtomPair;
    if (env_shared) opts.periodic_chi0.layout=gdla::PeriodicChi0Layout::SharedX;
    if (symmetry==Symmetry::env_off) opts.periodic_chi0.symmetry=gdla::PeriodicChi0Symmetry::Off;
    if (symmetry==Symmetry::env_hermitian) opts.periodic_chi0.symmetry=gdla::PeriodicChi0Symmetry::Hermitian;
    solver.set_options(opts);
    solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    solver.set_Cs(field(0),.15,"c"); solver.set_Gs_pos(field(1),.15,"w"); solver.set_Gs_neg(field(2),.15,"g");
    solver.cal_chi0s({"c","w","g"});
    int ledger=ledger_bad<T>(solver.chi0s,gpu,expect_mirror);
    Input<T> ref;
    if (!rank) {
        RI::RPA<int,int,3,T> original;
        original.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        original.set_symmetry(false,{});
        original.set_Cs(prepare(0,fixture<T>(0,0,1,period,false)),.15);
        original.set_Gs_pos(prepare(1,fixture<T>(1,0,1,period,false)),.15);
        original.set_Gs_neg(prepare(2,fixture<T>(2,0,1,period,false)),.15);
        original.cal_chi0s();
        ref=std::move(original.chi0s);
    }
    int bad=0;
    double error=reference_error<T>(rank,period,solver.chi0s,ref,bad);

    // Check the route that actually ran. Every fixture has mirror pairs.
    const auto route=solver.last_dispatch();
    long mirrored=long(route.mirrored);
    int shared_min=route.shared_x,shared_max=route.shared_x;
    MPI_Allreduce(MPI_IN_PLACE,&mirrored,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&shared_min,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&shared_max,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    int route_bad=route.transpose_symmetry!=expect_mirror || (mirrored>0)!=expect_mirror ||
                  route.conjugate!=expect_conjugate ||
                  route.translation_grid!=expect_grid || shared_min!=shared_max ||
                  (shared>=0 && shared_min!=shared);

    const auto path=solver.chi0_dispatch();
    const std::string_view transport(path.transport);
    if (gpu && route.shared_x) {
        if (std::string_view(path.layout)!="shared-x" ||
            (transport!="ccl" && transport!="gpu-aware-mpi")) route_bad=1;
    } else {
        const char* expected=expect_grid ? "translation-grid" :
                             layout==Layout::local_y ? "local-y" : "atom-pair";
        if (std::string_view(path.layout)!=expected ||
            transport!=(ranks>1 ? "host-mpi" : "none")) route_bad=1;
    }

    // Select a single orientation before the transpose/Hermitian reduction.
    // No mirror outside the requested set may be returned.
    if (period[0]>1 && period[1]>1) {
        const Cell image{-1,0,0};
        solver.set_symmetry(true,{{{3,8},{{period[0]-1,0,0}}}});
        solver.cal_chi0s({"c","w","g"});
        int n=0;
        std::vector<T> values(aux.at(3)*aux.at(8));
        for (const auto& [a,row]:solver.chi0s) for (const auto& [br,t]:row) {
            ++n;
            if (a!=3 || br.first!=8 || br.second!=image ||
                t.shape.size()!=2 || t.shape[0]!=aux.at(3) || t.shape[1]!=aux.at(8)) bad=1;
            else std::copy_n(t.ptr(),values.size(),values.data());
        }
        MPI_Allreduce(MPI_IN_PLACE,&n,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE,values.data(),int(values.size()),periodic_detail::datatype<T>(),
                      MPI_SUM,MPI_COMM_WORLD);
        if (n!=1 || solver.last_dispatch().mirrored) bad=1;
        if (!rank) for (std::size_t i=0;i<values.size();++i)
            if (!(std::abs(values[i]-ref.at(3).at({8,image}).ptr()[i])<=1e-10)) bad=1;
        solver.set_symmetry(true,{});
        solver.cal_chi0s({"c","w","g"});
        if (!solver.chi0s.empty() || std::string_view(solver.chi0_dispatch().layout)!="none" ||
            std::string_view(solver.chi0_dispatch().transport)!="none") bad=1;
        solver.set_symmetry(false,{});
        solver.cal_chi0s({"c","w","g"});
    }
    // Scaling C and its threshold keeps the same tiles and changes both C factors.
    // A sign-only change would miss a failure to invalidate both device caches.
    auto changed=field(0);
    for (auto& [a,row]:changed) for (auto& [br,t]:row)
        for (std::size_t i=0;i<t.shape.get_shape_all();++i) t.ptr()[i]*=T(-2);
    solver.set_Cs(changed,.30,"c");
    auto first=std::move(solver.chi0s);
    solver.cal_chi0s({"c","w","g"});
    if (!solver.last_plan().reused || !solver.last_plan().outputs || solver.last_plan().seconds<0) bad=1;
    ledger=ledger || ledger_bad<T>(solver.chi0s,gpu,expect_mirror);
    for (const auto& [a,row]:first) for (const auto& [br,t]:row) {
        const auto& again=solver.chi0s.at(a).at(br);
        for (std::size_t i=0;i<t.shape.get_shape_all();++i)
            if (std::abs(again.ptr()[i]-T(4)*t.ptr()[i])>1e-10) bad=1;
    }
    solver.set_Gs_neg({},0,"g");
    solver.cal_chi0s({"c","w","g"});
    if (solver.last_plan().reused || solver.last_plan().outputs) bad=1;
    if (!solver.chi0s.empty() || std::string_view(solver.chi0_dispatch().layout)!="none" ||
            std::string_view(solver.chi0_dispatch().transport)!="none") bad=1;
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&route_bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&ledger,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"LibRI chi0 reference ranks="<<ranks<<" period="<<period[0]<<"x"<<period[1]
                        <<" scalar_bytes="<<sizeof(T)<<" layout="<<name(layout)
                        <<" symmetry="<<name(symmetry)<<" route_grid="<<route.translation_grid
                        <<" route_shared_x="<<shared_min<<" route_transpose="<<route.transpose_symmetry
                        <<" route_conjugate="<<route.conjugate<<" mirrored="<<mirrored<<" max_abs="<<error<<" bad="<<bad
                        <<" route_bad="<<route_bad<<" ledger_bad="<<ledger
                        <<" actual_layout="<<path.layout<<" transport="<<path.transport<<std::endl;
    if (bad || route_bad || ledger || error>1e-10) MPI_Abort(MPI_COMM_WORLD,2);
}

#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
// Without shared X the GPU also cuts X into batches. A run with the default
// arena gives this rank's X and Y peaks. An arena of that Y plus room halfway
// between the largest X panel here (512 words) and the default X must then
// hold X to batches within that room and still match the reference. Each
// atom's X is 708 words at 59x2 and 1416 at 59x4, in two partner blocks.
template<class T>
void verify_small_arena(int rank,int ranks,Cell period,Layout layout,Symmetry symmetry) {
    using periodic_detail::ChiBuffer;
    const auto& ledger=periodic_detail::ChiMemoryLedger::instance();
    constexpr long long word=sizeof(T),panel=512;
    verify<T>(rank,ranks,period,true,layout,symmetry,0);
    const long long x=ledger.peak(ChiBuffer::DeviceX)/word,y=ledger.peak(ChiBuffer::DeviceY)/word;
    const long long room=std::max(panel,(x+panel)/2);
    {
        gdla::Options opts=gdla::default_options();
        opts.periodic_chi0.device_x_mib=double((y+room)*word)/(1024.0*1024.0);
        gdla::ScopedDefaultOptions guard(opts);
        verify<T>(rank,ranks,period,true,layout,symmetry,0);
    }
    const long long small=ledger.peak(ChiBuffer::DeviceX)/word;
    int bad=small>room,batched=small<x;
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&batched,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Non-shared GPU X batches layout="<<name(layout)<<" period="<<period[0]<<"x"<<period[1]
                        <<" rank0_x_words="<<x<<"->"<<small<<" room="<<room<<" batched="<<batched<<" bad="<<bad<<std::endl;
    if (bad || !batched) MPI_Abort(MPI_COMM_WORLD,2);
}
#endif

// A supercell-like cell: four atoms of each of two species, listed by species
// as ABACUS lists them, and a short period. The translation grid then cuts the
// atom pairs between the ranks, so a rank packs the C of a few atoms only and
// an atom's X comes from the ranks holding it; on the GPU, X batches mix atoms,
// here also cut by a small arena. Every rank packs less C left than one rank
// holding all of it.
template<class T>
void verify_held_c(int rank,int ranks,bool gpu) {
    using periodic_detail::ChiBuffer;
    const auto& ledger=periodic_detail::ChiMemoryLedger::instance();
    const Basis ao0=ao,aux0=aux;
    const auto positions0=positions;
    ao.clear(); aux.clear(); positions.clear();
    for (int a=0;a<8;++a) {
        ao[a]=a<4 ? 2 : 1;
        aux[a]=a<4 ? 1 : 2;
        positions[a]={.125*a,.25*(a%4),.5*(a%2)};
    }
    const Cell period{2,1,1};
    long long full=0;
    {
        PeriodicPolarizability<T> solver(ao,aux);
        configure(solver,gpu,Layout::automatic,Symmetry::transpose);
        solver.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        solver.set_Cs(fixture<T>(0,0,1,period,false),.15,"c");
        solver.set_Gs_pos(symmetric<T>(fixture<T>(1,0,1,period,false)),.15,"w");
        solver.set_Gs_neg(symmetric<T>(fixture<T>(2,0,1,period,false)),.15,"g");
        solver.cal_chi0s({"c","w","g"});
        full=ledger.peak(ChiBuffer::CLeft);
    }
    verify<T>(rank,ranks,period,gpu,Layout::automatic,Symmetry::off,1);
    long long held=ledger.peak(ChiBuffer::CLeft);
    verify<T>(rank,ranks,period,gpu,Layout::automatic,Symmetry::transpose,1);
    held=std::max(held,ledger.peak(ChiBuffer::CLeft));
    int batched=1;
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
    if (gpu) {
        // An arena of half of X and the largest Y group needs at least two X
        // batches: the batches get the arena less y_reserve, at least that Y.
        constexpr long long word=sizeof(T);
        const long long x=ledger.peak(ChiBuffer::DeviceX)/word,y=ledger.peak(ChiBuffer::DeviceY)/word;
        long long arena=x/2+y+1;
        MPI_Allreduce(MPI_IN_PLACE,&arena,1,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
        {
            gdla::Options opts=gdla::default_options();
            opts.periodic_chi0.device_x_mib=double(arena*word)/(1024.0*1024.0);
            gdla::ScopedDefaultOptions guard(opts);
            verify<T>(rank,ranks,period,gpu,Layout::automatic,Symmetry::transpose,1);
        }
        held=std::max(held,ledger.peak(ChiBuffer::CLeft));
        batched=ledger.peak(ChiBuffer::DeviceX)/word<x;
        MPI_Allreduce(MPI_IN_PLACE,&batched,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    }
#endif
    // One solver keeps its C while G, and with it the outputs, change. Without
    // the G of atom 0 no rank closes atom 0 as a right atom, so every rank holds
    // it; without the G of atom 1 every rank needs atom 1 instead, and the ranks
    // that do not close atom 0 must drop its packed C (and its device copy) on
    // that miss. A call that packs C must then hold what a fresh solver holds,
    // and every call must give a fresh solver's outputs.
    int reuse_bad=0;
    {
        auto without=[](Input<T> g,int atom) {
            g.erase(atom);
            for (auto& [a,row]:g)
                for (auto it=row.begin();it!=row.end();) it=it->first.first==atom ? row.erase(it) : std::next(it);
            return g;
        };
        auto set_g=[&](PeriodicPolarizability<T>& s,int skip) {
            for (const int f:{1,2}) {
                auto g=symmetric<T>(fixture<T>(f,rank,ranks,period,true));
                if (skip>=0) g=without(std::move(g),skip);
                if (f==1) s.set_Gs_pos(std::move(g),.15,"w");
                else s.set_Gs_neg(std::move(g),.15,"g");
            }
        };
        auto same=[](const Input<T>& x,const Input<T>& y) {
            if (x.size()!=y.size()) return false;
            for (const auto& [a,row]:x) {
                const auto it=y.find(a);
                if (it==y.end() || it->second.size()!=row.size()) return false;
                for (const auto& [k,t]:row) {
                    const auto jt=it->second.find(k);
                    if (jt==it->second.end() || jt->second.shape.get_shape_all()!=t.shape.get_shape_all()) return false;
                    for (std::size_t i=0;i<t.shape.get_shape_all();++i)
                        if (std::abs(t.ptr()[i]-jt->second.ptr()[i])>1e-12) return false;
                }
            }
            return true;
        };
        auto start=[&](PeriodicPolarizability<T>& s) {
            configure(s,gpu,Layout::automatic,Symmetry::transpose);
            s.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
            s.set_Cs(fixture<T>(0,rank,ranks,period,true),.15,"c");
        };
        PeriodicPolarizability<T> reused(ao,aux);
        start(reused);
        for (const int skip:{0,1,-1}) {
            set_g(reused,skip);
            reused.cal_chi0s({"c","w","g"});
            if (reused.last_plan().reused) reuse_bad=1;
            const long long mine=ledger.current(ChiBuffer::CLeft);
            PeriodicPolarizability<T> fresh(ao,aux);
            start(fresh);
            set_g(fresh,skip);
            fresh.cal_chi0s({"c","w","g"});
            // The full call reuses the cache without packing, so it may hold more.
            if (skip>=0 && ledger.current(ChiBuffer::CLeft)!=2*mine) reuse_bad=1;
            if (!same(reused.chi0s,fresh.chi0s)) reuse_bad=1;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,&reuse_bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    ao=ao0; aux=aux0; positions=positions0;
    MPI_Allreduce(MPI_IN_PLACE,&held,1,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&full,1,MPI_LONG_LONG,MPI_MIN,MPI_COMM_WORLD);
    const int bad=full<=0 || held>=full || !batched || reuse_bad;
    if (!rank) std::cout<<"Held C ranks="<<ranks<<" scalar_bytes="<<sizeof(T)<<" c_left_bytes max="<<held
                        <<" all="<<full<<" gpu_batched="<<batched<<" reuse_bad="<<reuse_bad<<" bad="<<bad<<std::endl;
    if (bad) MPI_Abort(MPI_COMM_WORLD,2);
}

// Sparse support (review of #23). G couples only the atoms 0, N, 2N and 3N
// of one species (N ranks), or every atom to atom 0 only (hub); C has uneven
// neighbours. The right atoms of the outputs are then four atoms, which species
// dealing over every atom with C gave all to rank 0, or one atom, whose
// outputs must be cut over the ranks. Only the outputs between these atoms
// get a term, and only they are planned: the planned output bytes of every
// rank are its returned ones. Every rank must own at most 1.25 times its share
// of the output blocks and bytes and match LibRI; on the GPU also of the
// device output arena, and the outputs must fit a device budget of the
// largest arena, which is below all outputs on one rank.
template<class T>
void verify_sparse_owners(int rank,int ranks,bool gpu,bool hub) {
    const Basis ao0=ao,aux0=aux;
    const auto positions0=positions;
    ao.clear(); aux.clear(); positions.clear();
    const int atoms=4*ranks;
    for (int a=0;a<atoms;++a) {
        ao[a]=2;
        aux[a]=2;
        positions[a]={double(a)/atoms,.25*(a%4),.5*(a%2)};
    }
    const Cell period{2,1,1};
    // Each G tile on one rank, or all of them for the reference.
    auto sparse_g=[&](int f,bool all) {
        Input<T> g;
        int id=0;
        for (auto [a,p]:ao) for (auto [b,q]:ao) for (int x=0;x<period[0];++x,++id) {
            if (hub ? b!=0 : (a%ranks || b%ranks)) continue;
            if (!all && id%ranks!=rank) continue;
            RI::Tensor<T> t({p,q});
            for (std::size_t i=0;i<t.shape.get_shape_all();++i) t.ptr()[i]=T(double((id*5+i*3+f)%11+1)/17);
            g[a][{b,Cell{x,0,0}}]=std::move(t);
        }
        return g;
    };
    auto run=[&](PeriodicPolarizability<T>& s) {
        configure(s,gpu,Layout::automatic,Symmetry::off);
        s.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        s.set_Cs(fixture<T>(0,rank,ranks,period,true),.15,"c");
        s.set_Gs_pos(sparse_g(1,false),.15,"w");
        s.set_Gs_neg(sparse_g(2,false),.15,"g");
        s.cal_chi0s({"c","w","g"});
    };
    Input<T> ref;
    if (!rank) {
        RI::RPA<int,int,3,T> original;
        original.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        original.set_symmetry(false,{});
        original.set_Cs(fixture<T>(0,0,1,period,false),.15);
        original.set_Gs_pos(sparse_g(1,true),.15);
        original.set_Gs_neg(sparse_g(2,true),.15);
        original.cal_chi0s();
        ref=std::move(original.chi0s);
    }
    int bad=0;
    PeriodicPolarizability<T> solver(ao,aux);
    run(solver);
    double error=reference_error<T>(rank,period,solver.chi0s,ref,bad);
    // Blocks and bytes: this rank's, the largest and the sum over ranks.
    long long most[2]={0,0};
    for (const auto& [a,row]:solver.chi0s) {
        most[0]+=(long long)row.size();
        most[1]+=(long long)periodic_detail::tile_bytes(row);
    }
    // Every planned block gets a term, so the planned output bytes (the host
    // output charge, or the device arena) are the returned ones on every rank.
    {
        using periodic_detail::ChiBuffer;
        const auto& ledger=periodic_detail::ChiMemoryLedger::instance();
        if (ledger.peak(gpu ? ChiBuffer::DeviceOut : ChiBuffer::Output)!=most[1]) bad=1;
    }
    long long all[2]={most[0],most[1]};
    MPI_Allreduce(MPI_IN_PLACE,most,2,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,all,2,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    for (int i:{0,1})
        if (all[i]==0 || 4*most[i]*ranks>5*all[i]) bad=1;
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
    if (gpu) {
        // Retry with a cap just above the largest arena in the first run.
        // One extra word covers rounding in the conversion to MiB.
        const long long arena=periodic_detail::ChiMemoryLedger::instance().peak(periodic_detail::ChiBuffer::DeviceOut);
        long long budget=arena,arenas=arena;
        MPI_Allreduce(MPI_IN_PLACE,&budget,1,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE,&arenas,1,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
        if (4*budget*ranks>5*arenas) bad=1;
        budget+=(long long)sizeof(T);
        PeriodicPolarizability<T> capped(ao,aux);
        gdla::Options opts=gdla::default_options();
        opts.periodic_chi0.device_out_mib=double(budget)/(1024.0*1024.0);
        capped.set_options(opts);
        run(capped);
        error=std::max(error,reference_error<T>(rank,period,capped.chi0s,ref,bad));
        if (budget>=arenas) bad=1;
    }
#endif
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    ao=ao0; aux=aux0; positions=positions0;
    if (!rank) std::cout<<"Sparse owners "<<(hub ? "hub" : "stride")<<" ranks="<<ranks<<" scalar_bytes="<<sizeof(T)
                        <<" blocks max="<<most[0]<<" all="<<all[0]<<" bytes max="<<most[1]<<" all="<<all[1]
                        <<" max_abs="<<error<<" bad="<<bad<<std::endl;
    if (bad || error>1e-10) MPI_Abort(MPI_COMM_WORLD,2);
}

std::vector<double> values(const Input<double>& chi0s) {
    std::vector<double> out;
    for (const auto& [a,row]:chi0s) for (const auto& [key,t]:row)
        out.insert(out.end(),t.ptr(),t.ptr()+t.shape.get_shape_all());
    return out;
}

// Uneven neighbours (review of #23). Atom 0 has C to every atom, the others
// to atom 0, themselves and two ring neighbours each way, with dense symmetric
// G and transpose symmetry. From 4 ranks on, atom order puts atom 0 and light
// atoms on one rank, over 1.25 times the mean cost, and dealing every output
// round-robin would hold every C on every rank. The outputs are cut instead:
// no rank may hold more than half of all packed C or return more than 1.25
// times the mean bytes, and the blocks must match LibRI.
template<class T>
void verify_uneven_c(int rank,int ranks,bool gpu) {
    using periodic_detail::ChiBuffer;
    const auto& ledger=periodic_detail::ChiMemoryLedger::instance();
    const Basis ao0=ao,aux0=aux;
    const auto positions0=positions;
    ao.clear(); aux.clear(); positions.clear();
    const int atoms=std::max(16,8*ranks);
    for (int a=0;a<atoms;++a) {
        ao[a]=2;
        aux[a]=8;
        positions[a]={double(a)/atoms,.25*(a%4),.5*(a%2)};
    }
    const Cell period{2,1,1};
    auto near=[&](int a,int b) {
        const int d=std::abs(a-b),ring=atoms-1;
        return !a || !b || std::min(d,ring-d)<=2;
    };
    // The tiles of this rank (id%ranks), or all of them for the reference.
    auto tiles=[&](int f,bool all) {
        Input<T> out;
        int id=0;
        for (auto [a,p]:ao) for (auto [b,q]:ao) for (int x=0;x<period[0];++x,++id) {
            if (f==0 && (x || !near(a,b))) continue;
            if (!all && id%ranks!=rank) continue;
            RI::Shape_Vector shape{p,q};
            if (f==0) shape={aux.at(a),p,q};
            RI::Tensor<T> t(shape);
            for (std::size_t i=0;i<t.shape.get_shape_all();++i) {
                const double v=double((id*3+i*5+f)%13+1)/19;
                t.ptr()[i]=T((id+i)%3 ? v : -v);
            }
            out[a][{b,Cell{x,0,0}}]=std::move(t);
        }
        return f ? symmetric<T>(out) : out;
    };
    Input<T> ref;
    long long full=0;
    if (!rank) {
        RI::RPA<int,int,3,T> original;
        original.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        original.set_symmetry(false,{});
        original.set_Cs(tiles(0,true),.15);
        original.set_Gs_pos(tiles(1,true),.15);
        original.set_Gs_neg(tiles(2,true),.15);
        original.cal_chi0s();
        ref=std::move(original.chi0s);
        // All packed C, as one rank holds it.
        PeriodicPolarizability<T> one(ao,aux);
        configure(one,gpu,Layout::automatic,Symmetry::transpose);
        one.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        one.set_Cs(tiles(0,true),.15,"c");
        one.set_Gs_pos(tiles(1,true),.15,"w");
        one.set_Gs_neg(tiles(2,true),.15,"g");
        one.cal_chi0s({"c","w","g"});
        full=ledger.peak(ChiBuffer::CLeft);
    }
    MPI_Bcast(&full,1,MPI_LONG_LONG,0,MPI_COMM_WORLD);
    PeriodicPolarizability<T> solver(ao,aux);
    configure(solver,gpu,Layout::automatic,Symmetry::transpose);
    solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    solver.set_Cs(tiles(0,false),.15,"c");
    solver.set_Gs_pos(tiles(1,false),.15,"w");
    solver.set_Gs_neg(tiles(2,false),.15,"g");
    solver.cal_chi0s({"c","w","g"});
    int bad=0;
    const double error=reference_error<T>(rank,period,solver.chi0s,ref,bad);
    long long held=ledger.peak(ChiBuffer::CLeft),most=0;
    for (const auto& [a,row]:solver.chi0s) most+=(long long)periodic_detail::tile_bytes(row);
    long long all=most;
    MPI_Allreduce(MPI_IN_PLACE,&held,1,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&most,1,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&all,1,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    if (ranks>=4 && (2*held>full || 4*most*ranks>5*all)) bad=1;
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    ao=ao0; aux=aux0; positions=positions0;
    if (!rank) std::cout<<"Uneven C ranks="<<ranks<<" scalar_bytes="<<sizeof(T)<<" atoms="<<atoms
                        <<" c_left_bytes max="<<held<<" all="<<full<<" bytes max="<<most<<" all="<<all
                        <<" max_abs="<<error<<" bad="<<bad<<std::endl;
    if (bad || error>1e-10) MPI_Abort(MPI_COMM_WORLD,2);
}

// A plan within 1.25 times the mean whose outputs exceed the device output
// arena (review of #23), on the first two ranks. With on-site C only, right
// atom 0 has 6 left atoms, 1 has 10 and 2 has 4, at four translations: atom
// order gives the ranks 32 and 48 blocks. On the GPU, with an arena of 44
// blocks the outputs are cut to 40 each and match LibRI. Adding 9 blocks
// exceeds the combined capacity by one. Exactly one rank must overflow,
// and the other must receive the collective error. The CPU has no such cap.
// With unequal blocks, atom order fits exactly (192 bytes each), but the
// slightly cheaper cost-based plan needs 224 and 160 bytes.
void verify_device_cap(int rank,bool gpu,bool unequal) {
    using T=double;
    MPI_Comm pair=MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD,rank<2 ? 0 : MPI_UNDEFINED,rank,&pair);
    const Basis ao0=ao,aux0=aux;
    const auto positions0=positions;
    ao.clear(); aux.clear(); positions.clear();
    for (int a=0;a<(unequal ? 8 : 10);++a) {
        ao[a]=2;
        aux[a]=4;
        positions[a]={.1*a,.25*(a%4),.5*(a%2)};
    }
    if (unequal) {
        ao={{0,1},{1,1},{2,1},{3,1},{4,3},{5,3},{6,2},{7,2}};
        aux={{0,4},{1,4},{2,4},{3,4},{4,3},{5,3},{6,4},{7,2}};
    }
    const Cell period{4,1,1};
    auto tiles=[&](int f,bool all,bool grow=false) {
        Input<T> out;
        int id=0;
        for (auto [a,p]:ao) for (auto [b,q]:ao) for (int x=-2;x<2;++x,++id) {
            if (f==0) {
                if (a!=b || x) continue;
            } else if (unequal) {
                constexpr int partner[]{0,2,1,3};
                if (x || a<4 || b!=partner[a-4]) continue;
            } else if (!((b==0 && a<6) || b==1 || (b==2 && a<4) ||
                         (grow && b==3 && (a<2 || (a==2 && x==0))))) continue;
            if (!all && id%2!=rank) continue;
            RI::Shape_Vector shape{p,q};
            if (f==0) shape={aux.at(a),p,q};
            RI::Tensor<T> t(shape);
            for (std::size_t i=0;i<t.shape.get_shape_all();++i) t.ptr()[i]=double((id*7+i*3+f)%11+1)/13;
            out[a][{b,Cell{x,0,0}}]=std::move(t);
        }
        return out;
    };
    Input<T> ref;
    if (!rank) {
        RI::RPA<int,int,3,T> original;
        original.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        original.set_symmetry(false,{});
        original.set_Cs(tiles(0,true),.15);
        original.set_Gs_pos(tiles(1,true),.15);
        original.set_Gs_neg(tiles(2,true),.15);
        original.cal_chi0s();
        ref=std::move(original.chi0s);
    }
    const long long limit=unequal ? 192 : 44*128;
    PeriodicPolarizability<T> solver(ao,aux);
    long long arena=0;
    int bad=0,errors[2]={},kept=0,retried=0;
    if (pair!=MPI_COMM_NULL) {
        gdla::Options opts=gdla::default_options();
        if (gpu) opts.periodic_chi0.device_out_mib=double(limit)/(1024.0*1024.0);
        solver.set_options(opts);
        configure(solver,gpu,Layout::automatic,Symmetry::off);
        solver.set_parallel(pair,positions,lattice,period);
        solver.set_Cs(tiles(0,false),.15,"c");
        auto set_g=[&](bool grow) {
            solver.set_Gs_pos(tiles(1,false,grow),.15,"w");
            solver.set_Gs_neg(tiles(2,false,grow),.15,"g");
        };
        set_g(false);
        solver.cal_chi0s({"c","w","g"});
        arena=periodic_detail::ChiMemoryLedger::instance().peak(periodic_detail::ChiBuffer::DeviceOut);
        if (gpu && arena!=(unequal ? 192 : 40*128)) bad=1;
        if (gpu && !unequal) {
            // RI tensor copies share storage. Save independent values and shapes.
            auto snapshot=[&] {
                using Block=std::tuple<std::size_t,std::size_t,std::vector<T>>;
                std::map<periodic_detail::Key,Block> blocks;
                for (const auto& [a,row]:solver.chi0s) for (const auto& [bc,t]:row) {
                    if (t.shape.size()!=2) { bad=1; continue; }
                    blocks.emplace(periodic_detail::key(a,bc.first,bc.second),
                                   Block{t.shape[0],t.shape[1],std::vector<T>(t.ptr(),t.ptr()+t.shape.get_shape_all())});
                }
                if (blocks.empty()) bad=1;
                const auto& d=solver.last_dispatch();
                return std::make_tuple(std::move(blocks),d.translation_grid,d.shared_x,
                                       d.transpose_symmetry,d.conjugate,d.restored_x,d.mirrored,
                                       std::string_view(solver.chi0_dispatch().layout),
                                       std::string_view(solver.chi0_dispatch().transport));
            };
            const auto previous=snapshot();
            set_g(true);
            try { solver.cal_chi0s({"c","w","g"}); }
            catch (const std::runtime_error& e) {
                const std::string message=e.what();
                if (message=="Periodic chi0 GPU output exceeds device budget") ++errors[0];
                else if (message=="Periodic contraction failed on another MPI rank") ++errors[1];
                else throw;
            }
            MPI_Allreduce(MPI_IN_PLACE,errors,2,MPI_INT,MPI_SUM,pair);
            kept=snapshot()==previous;
            set_g(false);
            solver.cal_chi0s({"c","w","g"});
            retried=snapshot()==previous;
            if (errors[0]!=1 || errors[1]!=1 || !kept || !retried) bad=1;
        }
    }
    const double error=reference_error<T>(rank,period,solver.chi0s,ref,bad);
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&arena,1,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    if (pair!=MPI_COMM_NULL) MPI_Comm_free(&pair);
    ao=ao0; aux=aux0; positions=positions0;
    if (!rank) std::cout<<"Device cap gpu="<<gpu<<" arena_bytes max="<<arena<<" cap="<<limit
                        <<" budget_errors="<<errors[0]<<" peer_errors="<<errors[1]
                        <<" kept="<<kept<<" retried="<<retried<<" max_abs="<<error<<" bad="<<bad<<std::endl;
    if (bad || error>1e-10) MPI_Abort(MPI_COMM_WORLD,2);
}

// Neither I nor J has centered C. The direct term still needs X_A,J.
// The crossed term instead uses X_A,B and G_A,J. Test both sign orders.
void check_output_keys(int rank) {
    using namespace periodic_detail;
    const Cell period{4,1,1};
    constexpr int a=0,b=1,i=2,j=3;
    const std::map<int,std::vector<Key>> cs{{a,{key(a,i,{1,0,0})}},{b,{key(b,j,{-1,0,0})}}};
    const std::set<Key> expected{key(a,b,{-2,0,0})};
    int bad=0;
    for (bool direct:{true,false}) {
        const Directory inner{{key(i,direct ? j : b,{direct ? 0 : 1,0,0}),0}};
        const Directory outer{{key(a,direct ? b : j,{direct ? -2 : 1,0,0}),1}};
        if (chi_output_keys(cs,inner,outer,period)!=expected ||
            chi_output_keys(cs,outer,inner,period)!=expected ||
            !chi_output_keys(cs,inner,inner,period).empty()) bad=1;
    }
    Directory disjoint;
    for (int k=4;k<128;++k) disjoint.emplace(key(i,k,{}),0);
    if (!chi_output_keys(cs,disjoint,disjoint,period).empty()) bad=1;
    if (!rank) std::cout<<"Symbolic chi0 support bad="<<bad<<std::endl;
    if (bad) MPI_Abort(MPI_COMM_WORLD,2);
}

// A simultaneous permutation of all three indices leaves C unchanged.
// G(-R) swaps both AO indices. Compare the two closures to direct X.
template<class T>
void check_x_stars(int rank,int ranks,bool gpu,int atoms) {
    using Solver=PeriodicPolarizability<T>;
    // The two translations must share a round for restoration. The split
    // case is covered separately in check_rounds.
    gdla::Options x_opts=gdla::default_options();
    x_opts.periodic_chi0.x_round_mib=1.0;
    gdla::ScopedDefaultOptions room(x_opts);
    constexpr bool spin=!std::is_same_v<T,double>;
    Basis basis;
    std::map<int,Point> sites;
    for (int a=0;a<atoms;++a) {
        basis[a]=2;
        sites[a]={double(a)/atoms,0,0};
    }
    Solver solver(basis,basis);
    solver.use_gpu(gpu);
    solver.use_transpose_symmetry(false);
    solver.set_parallel(MPI_COMM_WORLD,sites,lattice,{3,1,1});
    Input<T> c,plus,minus;
    if (!rank) for (int a=0;a<atoms;++a) {
        auto& t=c[a][{a,{0,0,0}}]=RI::Tensor<T>({2,2,2});
        std::fill_n(t.ptr(),8,0.);
        t.ptr()[0]=t.ptr()[7]=1;
        for (int r:{-1,1}) {
            auto& p=plus[a][{a,{r,0,0}}]=RI::Tensor<T>({2,2});
            auto& m=minus[a][{a,{r,0,0}}]=RI::Tensor<T>({2,2});
            for (int i=0;i<4;++i) {
                const int j=r<0 ? 3-i : i;
                p.ptr()[i]=1+j;
                m.ptr()[i]=7-j;
                if constexpr (spin) {
                    p.ptr()[i]+=T(0,2-j);
                    m.ptr()[i]+=T(0,3+j);
                    if (r<0) {
                        p.ptr()[i]=T(0,1)*std::conj(p.ptr()[i]);
                        m.ptr()[i]=T(0,1)*std::conj(m.ptr()[i]);
                    }
                }
            }
        }
    }
    solver.set_Cs(c,0);
    solver.set_Gs_pos(plus,0);
    solver.set_Gs_neg(minus,0);
    solver.cal_chi0s();
    auto ref=std::move(solver.chi0s);
    typename Solver::XStars stars;
    int swap=stars.add_axis(2,[](int i,int j){ return double(i!=j); });
    auto phased=[&](double im) {
        auto plan=stars;
        const int partner=plan.add_axis(2,[&](int i,int j) {
            return std::complex<double>(0,i!=j ? im : 0.);
        });
        for (int a=0;a<atoms;++a)
            plan.add_image({a,a,-1,0,0},{a,a,1,0,0},swap,partner,swap,true);
        return plan;
    };
    if (!spin || ranks>1) {
        bool rejected=false;
        try { solver.set_x_stars(phased(rank ? -1 : 1)); }
        catch (const std::exception&) { rejected=true; }
        if (!rejected) MPI_Abort(MPI_COMM_WORLD,4);
    }
    if constexpr (spin) stars=phased(1);
    else for (int a=0;a<atoms;++a)
        stars.add_image({a,a,-1,0,0},{a,a,1,0,0},swap,swap,swap);
    if (ranks>1) {
        bool rejected=false;
        try { solver.set_x_stars(rank?typename Solver::XStars{}:stars); }
        catch (const std::exception&) { rejected=true; }
        if (!rejected) MPI_Abort(MPI_COMM_WORLD,4);
    }
    solver.set_x_stars(std::move(stars));
    solver.cal_chi0s();
    int restored=int(solver.last_dispatch().restored_x);
    if (atoms>1) {
        // Each rank holds a strict subset of C, but sees the complete
        // exchange and must restore every image of both signs.
        const auto held=periodic_detail::ChiMemoryLedger::instance().peak(periodic_detail::ChiBuffer::CLeft);
        if (!solver.last_dispatch().shared_x || held<=0 || held>=atoms*8LL*sizeof(T))
            MPI_Abort(MPI_COMM_WORLD,5);
    }
    MPI_Allreduce(MPI_IN_PLACE,&restored,1,MPI_INT,atoms>1?MPI_MIN:MPI_MAX,MPI_COMM_WORLD);
    if (restored!=2*atoms || solver.chi0s.size()!=ref.size()) MPI_Abort(MPI_COMM_WORLD,5);
    for (const auto& [a,row]:ref) for (const auto& [br,t]:row)
        for (int i=0;i<4;++i)
            if (solver.chi0s.at(a).at(br).ptr()[i]!=t.ptr()[i]) MPI_Abort(MPI_COMM_WORLD,6);
}

void check_producers() {
    using namespace periodic_detail;
    ChiSite<double> heavy,light;
    heavy.aux=heavy.ao=light.aux=light.ao=1;
    heavy.width=9;
    light.width=1;
    std::vector<ChiHalfPanel<double>> panels{{&heavy,1,{}},{&light,1,{}},{&heavy,1,{}},{&light,1,{}}};
    // Cyclic assignment aliases the two expensive panels. Both assignments
    // send the same number of words and use the same X buffer.
    if (chi_producers(panels,0,4,2,0)!=std::vector<int>{0,1,1,0})
        throw std::runtime_error("Periodic X producer imbalance");
    for (int i=0;i<4;++i) panels[i].columns.push_back({key(7,0,{i,0,0}),0,1});
    const ChiHolders holders{{7,{1,3}}};
    for (auto policy:{ChiWindow::Atom,ChiWindow::Mixed}) {
        std::vector<int> assigned;
        assign_chi_window(panels,0,4,4,&holders,policy,0,
                          [&](auto,auto rank) { assigned.push_back(int(rank)); });
        if (assigned.size()!=4 || std::count(assigned.begin(),assigned.end(),1)!=2 ||
            std::count(assigned.begin(),assigned.end(),3)!=2 || assigned[0]==assigned[2])
            throw std::runtime_error("Periodic X window ignored eligible ranks or cost");
        assign_chi_window(panels,2,2,4,&holders,policy,0,
                          [](auto,auto) { throw std::runtime_error("Nonempty X window"); });
    }
    panels[1].width=panels[2].width=2;
    // Put the two wide panels on different cyclic ranks but the same
    // greedy rank. Even a compute win cannot grow the peak segment.
    if (!chi_producers(panels,0,4,2,1).empty())
        throw std::runtime_error("Periodic X producer communication growth");
    if (!chi_producers(panels,0,2,4,0).empty())
        throw std::runtime_error("Unexpected reassignment of short X batch");
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
    // Nonadjacent producers and two atoms. The larger atom fits exactly.
    const std::map<int,std::vector<int>> owners{{3,{0,2}},{8,{1,3}}};
    std::vector<ChiHalfPanel<double>> dense;
    for (int atom:{3,8}) for (int i=0;i<4;++i)
        dense.push_back({&heavy,atom==3 ? 2 : 1,{{key(atom,0,{i,0,0}),0,1}}});
    if (!chi_whole_atom_batches(dense,owners,4,8) ||
        chi_whole_atom_batches(dense,owners,4,7) ||
        chi_whole_atom_batches(dense,{{3,{0}},{8,{1,3}}},4,8))
        throw std::runtime_error("Invalid whole-atom X selection");
    dense.pop_back();
    if (chi_whole_atom_batches(dense,owners,4,8))
        throw std::runtime_error("Short X producer group");
#endif
}

// chi_x_panels cuts X into rounds of at most the budget and splits a
// translation between its tiles; only a single tile larger than the budget
// makes a larger round. Every X key lands in one round, an empty cell of a
// huge period costs nothing, and a budget that holds everything gives the
// panels of chi_half_panels.
void check_rounds(int rank) {
    using namespace periodic_detail;
    // Left atom 0 (3 aux, 2 AO) is its own only neighbour, so X_0,K(V) has
    // the key of G_0,K(V). Partners 1 to 4 have 4 AO: each X tile is 24 words.
    const Basis basis{{0,2},{1,4},{2,4},{3,4},{4,4}};
    std::map<int,ChiSite<double>> sites;
    auto& a=sites[0];
    a.aux=3; a.ao=2; a.width=2;
    a.neighbors={{key(0,0,{0,0,0}),0,2}};
    const std::set<int> active{0};
    int bad=0;
    auto run=[&](Cell period,const std::vector<Cell>& cells,std::size_t budget,std::vector<std::size_t> expect) {
        ChiTiles<double> gs;
        for (const auto& v:cells) for (int k=1;k<=4;++k) gs.emplace(key(0,k,v),RI::Tensor<double>({1,1}));
        std::vector<std::size_t> ends,words;
        const auto panels=chi_x_panels(sites,gs,active,basis,period,budget,ends);
        std::set<Key> seen;
        std::size_t first=0,columns=0;
        for (auto end:ends) {
            std::size_t w=0;
            for (std::size_t i=first;i<end;++i) {
                w+=std::size_t(a.aux)*a.ao*panels[i].width;
                for (const auto& col:panels[i].columns) { seen.insert(col.key); ++columns; }
            }
            words.push_back(w);
            first=end;
        }
        const bool ok=first==panels.size() && columns==gs.size() && seen.size()==gs.size() &&
                      std::all_of(seen.begin(),seen.end(),[&](const Key& k){ return gs.count(k)>0; }) &&
                      (expect.empty() || words==expect);
        if (!ok) bad=1;
        return panels;
    };
    // One translation of four tiles (96 words) is cut into rounds of 48.
    run({5,1,1},{{0,0,0}},48,{48,48});
    // Two translations, each larger than a 60-word budget.
    run({5,1,1},{{0,0,0},{1,0,0}},60,{48,48,48,48});
    // A tile larger than the budget gets a round of its own.
    run({5,1,1},{{0,0,0},{2,0,0}},10,std::vector<std::size_t>(8,24));
    // A sparse period of about 8e15 cells holds three translations.
    run({200001,200001,200001},{{0,0,0},{100000,-100000,5},{-7,3,99999}},72,{72,24,72,24,72,24});
    // A budget that holds everything reproduces chi_half_panels.
    const std::vector<Cell> cells{{0,0,0},{1,0,0},{-2,0,0}};
    const auto whole=run({5,1,1},cells,1000,{288});
    ChiTiles<double> gs;
    for (const auto& v:cells) for (int k=1;k<=4;++k) gs.emplace(key(0,k,v),RI::Tensor<double>({1,1}));
    const auto plain=chi_half_panels(sites,gs,active,basis,Cell{5,1,1},false);
    bool same=plain.size()==whole.size();
    for (std::size_t i=0;same && i<plain.size();++i) {
        same=plain[i].width==whole[i].width && plain[i].columns.size()==whole[i].columns.size();
        for (std::size_t c=0;same && c<plain[i].columns.size();++c)
            same=plain[i].columns[c].key==whole[i].columns[c].key && plain[i].columns[c].width==whole[i].columns[c].width;
    }
    if (!same) bad=1;
    // The direct dependency wraps from 1+2 to -2. A remote owner needs
    // a crossed column but its G is screened, so it adds no shifted X.
    const Key near=key(0,1,{1,0,0}),far=key(0,4,{0,0,0}),shift=key(0,2,{-2,0,0});
    const std::vector<std::set<Key>> outputs{{near},{far}};
    const std::map<int,std::vector<Key>> cs{{1,{key(1,2,{2,0,0})}},{4,{key(4,3,{1,0,0})}}};
    const Directory outer{{near,1}};
    const Cell period{5,1,1};
    const auto local=chi_required_x(outputs,0,false,cs,outer,period);
    const auto shared=chi_required_x(outputs,1,true,cs,outer,period);
    if (local!=std::set<Key>{near,shift} || shared!=std::set<Key>{near,shift,far} ||
        shared!=chi_required_x(outputs,0,true,cs,outer,period)) bad=1;
    std::vector<std::size_t> ends;
    // The same source is either available in this window or must be
    // recomputed. An unrelated screened source must never be synthesized.
    ChiXStars stars;
    const auto unit=[](int i,int j){return double(i==j);};
    const int u=stars.add_axis(3,unit),j=stars.add_axis(4,unit),p=stars.add_axis(2,unit);
    stars.add_image(near,key(0,1,{0,0,0}),u,j,p);
    stars.add_image(shift,key(0,2,{-1,0,0}),u,j,p);
    stars.validate(MPI_COMM_SELF,period,basis,{{0,3}});
    std::vector<Key> images;
    const auto reduced=chi_x_sources(whole,0,whole.size(),basis,stars,images);
    if (images!=std::vector<Key>{near} || reduced.size()!=whole.size() ||
        reduced.front().width!=whole.front().width-4) bad=1;
    const auto split=chi_x_panels(sites,gs,active,basis,period,96,ends);
    std::size_t first=0;
    for (auto end:ends) {
        images.clear();
        const auto direct=chi_x_sources(split,first,end,basis,stars,images);
        if (!images.empty() || direct.size()!=end-first) bad=1;
        first=end;
    }
    // A chain would race the restoration of its own source.
    stars.add_image(key(0,1,{0,0,0}),key(0,1,{-2,0,0}),u,j,p);
    try {
        stars.validate(MPI_COMM_SELF,period,basis,{{0,3}});
        bad=1;
    } catch (const std::invalid_argument&) {}
    const auto streamed=chi_x_panels(sites,gs,active,basis,period,24,ends,&shared);
    const auto resident=chi_half_panels(sites,gs,active,basis,period,false,&shared,true);
    for (const auto* panels:{&streamed,&resident}) {
        std::set<Key> produced;
        for (const auto& panel:*panels)
            for (const auto& c:panel.columns)
                if (!produced.insert(c.key).second) bad=1;
        if (produced!=shared || panels->size()!=3) bad=1;
    }
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"X round planner bad="<<bad<<std::endl;
    if (bad) MPI_Abort(MPI_COMM_WORLD,3);
}

// A budget of the active backend must be a finite positive number of MiB. A
// bad value on one rank fails set_parallel on every rank and keeps the
// previous result. The other backend's budgets are not read.
// LIBGDLA_CHI0_MEMORY must be set on every rank or on none. Variables set
// for the whole run are restored afterwards.
void rejects_budgets(int rank,int ranks,bool gpu) {
    const Cell period{3,2,1};
    PeriodicPolarizability<double> solver(ao,aux);
    solver.use_gpu(gpu);
    auto run=[&] {
        solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        solver.set_Cs(fixture<double>(0,rank,ranks,period,true),.15,"c");
        solver.set_Gs_pos(fixture<double>(1,rank,ranks,period,true),.15,"w");
        solver.set_Gs_neg(fixture<double>(2,rank,ranks,period,true),.15,"g");
        solver.cal_chi0s({"c","w","g"});
    };
    run();
    const auto previous=values(solver.chi0s);
    int failures=0,cases=0;
    auto expect_failure=[&](const gdla::Options& bad_opts,int victim) {
        int caught=0;
        {
            gdla::Options local=gdla::default_options();
            if (rank==victim) local=bad_opts;
            gdla::ScopedDefaultOptions guard(local);
            try { solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period); }
            catch (const std::exception&) { caught=1; }
        }
        MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        int kept=values(solver.chi0s)==previous;
        MPI_Allreduce(MPI_IN_PLACE,&kept,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        ++cases;
        if (!caught || !kept) ++failures;
    };
    const double bad_values[]={
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN(),
        0.0,
        -1.0
    };
    for (double bad : bad_values) {
        if (gpu) {
            gdla::Options o1; o1.periodic_chi0.device_x_mib=bad; expect_failure(o1,ranks-1);
            gdla::Options o2; o2.periodic_chi0.device_out_mib=bad; expect_failure(o2,ranks-1);
        } else {
            gdla::Options o1; o1.periodic_chi0.x_round_mib=bad; expect_failure(o1,ranks-1);
        }
    }
    if (ranks>1) {
        gdla::Options mem_opts;
        mem_opts.periodic_chi0.memory_report=!gdla::default_options().periodic_chi0.memory_report;
        expect_failure(mem_opts,0);
    }
    // An inactive budget is never validated, and the retry succeeds.
    {
        gdla::Options inactive;
        if (gpu) inactive.periodic_chi0.x_round_mib=-1.0;
        else inactive.periodic_chi0.device_x_mib=-1.0;
        gdla::ScopedDefaultOptions guard(inactive);
        run();
    }
    int same=values(solver.chi0s)==previous;
    MPI_Allreduce(MPI_IN_PLACE,&same,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Rejected bad budgets cases="<<cases<<" failures="<<failures<<" retry="<<same<<std::endl;
    if (failures || !same) MPI_Abort(MPI_COMM_WORLD,3);
}

// An unknown option value fails set_parallel on every rank.
void rejects(int rank,bool gpu,bool test_symmetry) {
    PeriodicPolarizability<double> solver(ao,aux);
    solver.use_gpu(gpu);
    gdla::Options opts;
    if (test_symmetry) opts.periodic_chi0.symmetry=static_cast<gdla::PeriodicChi0Symmetry>(99);
    else opts.periodic_chi0.layout=static_cast<gdla::PeriodicChi0Layout>(99);
    solver.set_options(opts);
    int caught=0;
    try { solver.set_parallel(MPI_COMM_WORLD,positions,lattice,Cell{3,2,1}); }
    catch (const std::exception&) { caught=1; }
    MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Rejected bad "<<(test_symmetry ? "symmetry" : "layout")<<" caught="<<caught<<std::endl;
    if (!caught) MPI_Abort(MPI_COMM_WORLD,3);
}

// Without a device transport for X, set_parallel rejects GPU shared X on every
// rank, whether the caller or Options asks for it.
void rejects_gpu_shared_x(int rank) {
    for (bool via_opts:{false,true}) {
        PeriodicPolarizability<double> solver(ao,aux);
        solver.use_gpu();
        if (via_opts) {
            gdla::Options opts;
            opts.periodic_chi0.layout=gdla::PeriodicChi0Layout::SharedX;
            solver.set_options(opts);
        } else solver.use_translation_grid(true,true);
        int caught=0;
        std::string message;
        try { solver.set_parallel(MPI_COMM_WORLD,positions,lattice,Cell{3,2,1}); }
        catch (const std::invalid_argument& e) { caught=1; message=e.what(); }
        MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        if (!rank) std::cout<<"Rejected GPU shared X from "<<(via_opts ? "Options" : "caller")
                            <<" caught="<<caught<<" ("<<message<<")"<<std::endl;
        if (!caught) MPI_Abort(MPI_COMM_WORLD,3);
    }
}

// An explicit Hermitian symmetry rejects complex C on every rank. The same
// solver then accepts real C.
void rejects_complex_c(int rank,int ranks,bool gpu) {
    using T=std::complex<double>;
    const Cell period{3,2,1};
    PeriodicPolarizability<T> solver(ao,aux);
    solver.use_gpu(gpu);
    solver.use_hermitian_symmetry();
    solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    solver.set_Cs(fixture<T>(0,rank,ranks,period,true),.15,"c");
    solver.set_Gs_pos(symmetric<T>(fixture<T>(1,rank,ranks,period,true),true),.15,"w");
    solver.set_Gs_neg(symmetric<T>(fixture<T>(2,rank,ranks,period,true),true),.15,"g");
    int caught=0;
    try { solver.cal_chi0s({"c","w","g"}); }
    catch (const std::invalid_argument&) { caught=1; }
    solver.set_Cs(real_part<T>(fixture<T>(0,rank,ranks,period,true)),.15,"c");
    solver.cal_chi0s({"c","w","g"});
    int retried=solver.last_dispatch().conjugate && !solver.chi0s.empty();
    MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&retried,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Rejected Hermitian symmetry with complex C caught="<<caught
                        <<" retried="<<retried<<std::endl;
    if (!caught || !retried) MPI_Abort(MPI_COMM_WORLD,3);
}
}
// translation_owners on the planner counterexamples of the review of #23:
// 128 atoms of one species with 600 ABFs, 8 ranks, outputs only between the
// atoms 0, 8, ..., 120 at two translations. Each rank gets 64 blocks (175.78
// MiB in FP64) and each right atom stays on one rank; species dealing over
// every atom gave all 512 to rank 0. With atom 0 the only right atom its
// outputs are cut into one range per rank (32 blocks each). Two species of 8
// atoms on 4 ranks keep each right atom on one rank, 2 atoms of each species
// per rank. Atoms with fewer neighbours are dealt by cost where that lowers
// the largest rank's cost (4 ranks). Where no dealing keeps the ranks within
// 1.25 times the mean cost (8 ranks), or one right atom neighbours every atom,
// or the plan exceeds the device output cap, the right atoms are cut by cost
// or bytes: each stays on at most two ranks, or three for the atom costing
// more than a rank's share, and its C is held only there.
void check_owners(int rank) {
    using namespace periodic_detail;
    int bad=0;
    // width: the C neighbour width of a right atom (its AO count if absent);
    // even_work: every rank must then get the same estimated work; blocks or
    // bytes 0: not checked; spread: ranks per right atom (1 = whole).
    auto check=[&](const Basis& aux,const Basis& ao,const std::set<Key>& outputs,int ranks,
                   std::size_t blocks,std::size_t bytes,std::size_t spread,const Basis& width={},
                   bool even_work=true,double cap=std::numeric_limits<double>::infinity()) {
        auto cost=[&](const Key& k) {
            const double u=double(aux.at(k[0])),p=double(ao.at(k[0])),v=double(aux.at(k[1])),q=double(ao.at(k[1]));
            const double w=double(width.count(k[1]) ? width.at(k[1]) : ao.at(k[1]));
            return u*q*(w*(p+v)+v*p);
        };
        auto size=[&](const Key& k){ return sizeof(double)*aux.at(k[0])*aux.at(k[1]); };
        auto held=[&](int b){ return double(aux.at(b)*ao.at(b)*(width.count(b) ? width.at(b) : ao.at(b))); };
        const auto owners=translation_owners(outputs,ranks,aux,ao,cost,size,held,cap);
        std::vector<std::size_t> count(std::size_t(ranks),0),total(std::size_t(ranks),0);
        std::vector<double> work(std::size_t(ranks),0);
        std::map<int,std::set<int>> b_ranks;
        double all_work=0,all_bytes=0;
        for (const auto& [k,r]:owners) {
            ++count[std::size_t(r)];
            total[std::size_t(r)]+=size(k);
            work[std::size_t(r)]+=cost(k);
            all_work+=cost(k);
            all_bytes+=double(size(k));
            b_ranks[k[1]].insert(r);
        }
        if (owners.size()!=outputs.size()) bad=1;
        for (int r=0;r<ranks;++r) {
            if ((blocks && count[std::size_t(r)]!=blocks) || (bytes && total[std::size_t(r)]!=bytes)) bad=1;
            if (4*work[std::size_t(r)]*ranks>5*all_work || 4*double(total[std::size_t(r)])*ranks>5*all_bytes ||
                double(total[std::size_t(r)])>cap) bad=1;
        }
        for (const auto& [b,rs]:b_ranks) if (rs.size()>spread) bad=1;
        if (!width.empty() && even_work && *std::max_element(work.begin(),work.end())!=*std::min_element(work.begin(),work.end())) bad=1;
        return b_ranks;
    };
    Basis aux,ao;
    for (int a=0;a<128;++a) { aux[a]=600; ao[a]=13; }
    std::set<Key> stride,hub;
    for (int a=0;a<128;++a)
        for (int x=0;x<2;++x) {
            hub.insert(key(a,0,{x,0,0}));
            if (a%8==0) for (int b=0;b<128;b+=8) stride.insert(key(a,b,{x,0,0}));
        }
    check(aux,ao,stride,8,64,std::size_t(64)*600*600*sizeof(double),1);
    check(aux,ao,hub,8,32,std::size_t(32)*600*600*sizeof(double),8);
    Basis aux2,ao2;
    std::set<Key> dense;
    for (int a=0;a<16;++a) { aux2[a]=a<8 ? 97 : 72; ao2[a]=a<8 ? 18 : 13; }
    for (int a=0;a<16;++a) for (int b=0;b<16;++b) for (int x=0;x<3;++x) dense.insert(key(a,b,{x,0,0}));
    const auto b_ranks=check(aux2,ao2,dense,4,192,0,1);
    std::vector<int> per(8,0);
    for (const auto& [b,rs]:b_ranks) ++per[std::size_t(*rs.begin()*2+(b<8 ? 0 : 1))];
    for (int n:per) if (n!=2) bad=1;
    // Every 4th atom keeps only its on-site C (a surface or a vacancy
    // neighbour). Atom-order round-robin would give all of them to rank 0.
    Basis aux3,ao3,width3;
    std::set<Key> thin;
    for (int a=0;a<16;++a) { aux3[a]=600; ao3[a]=13; width3[a]=a%4 ? 390 : 13; }
    for (int a=0;a<16;++a) for (int b=0;b<16;++b) thin.insert(key(a,b,{0,0,0}));
    check(aux3,ao3,thin,4,64,std::size_t(64)*600*600*sizeof(double),1,width3);
    // On 8 ranks every rank gets two atoms and some rank two full ones in any
    // order, 1.31 times the mean cost: the atoms are cut by cost instead.
    check(aux3,ao3,thin,8,0,0,2,width3,false);
    // One atom neighbours all 64, the others 16 (uneven neighbours, review of
    // #23): atom order puts it and 7 others on rank 0, 1.31 times the mean
    // cost, and dealing every output round-robin would hold every C on every
    // rank. Cut by cost, it spans at most three ranks, the others two, and a
    // rank holds at most a fifth of all C.
    Basis aux4,ao4,width4;
    std::set<Key> uneven;
    for (int a=0;a<64;++a) { aux4[a]=8; ao4[a]=2; width4[a]=a ? 32 : 128; }
    for (int a=0;a<64;++a) for (int b=0;b<64;++b) for (int x=0;x<2;++x) uneven.insert(key(a,b,{x,0,0}));
    const auto uneven8=check(aux4,ao4,uneven,8,0,0,3,width4,false);
    {
        std::vector<double> held(8,0);
        double all=0;
        for (const auto& [b,rs]:uneven8) {
            const double c=double(aux4.at(b)*ao4.at(b)*width4.at(b));
            all+=c;
            for (int r:rs) held[std::size_t(r)]+=c;
            if (b && rs.size()>2) bad=1;
        }
        if (5*(*std::max_element(held.begin(),held.end()))>all) bad=1;
    }
    // A plan within 1.25 times the mean but over the device output cap (review
    // of #23): 2 ranks, right atom 0 with 48 left atoms, 1 with 80 and 2 with 32
    // at four translations. Without a cap atom order gives 256 and 384 blocks
    // (1.2 times the mean); with the 1024 MiB cap the cut gives 320 each.
    Basis aux5,ao5;
    std::set<Key> capped;
    for (int a=0;a<80;++a) {
        aux5[a]=600; ao5[a]=13;
        for (int x=0;x<4;++x) {
            if (a<48) capped.insert(key(a,0,{x,0,0}));
            capped.insert(key(a,1,{x,0,0}));
            if (a<32) capped.insert(key(a,2,{x,0,0}));
        }
    }
    const auto uncapped=check(aux5,ao5,capped,2,0,0,2);
    if (uncapped.at(0)!=std::set<int>{0} || uncapped.at(1)!=std::set<int>{1}) bad=1;
    check(aux5,ao5,capped,2,320,0,2,{},true,1024.0*1024*1024);
    // Unequal blocks at the default GPU cap. Atom order gives 960 MiB per
    // rank. The cost-based plan would put 1120 MiB on a single rank.
    const Basis mixed_aux{{0,5120},{1,5120},{2,5120},{3,5120},{4,12288},{5,12288},{6,16384},{7,8192}};
    const Basis mixed_ao{{0,128},{1,128},{2,128},{3,128},{4,256},{5,256},{6,160},{7,160}};
    const std::set<Key> mixed{key(4,0,{}),key(5,2,{}),key(6,1,{}),key(7,3,{})};
    check(mixed_aux,mixed_ao,mixed,2,2,960*1024*1024,1,{},false,1024.0*1024*1024);
    if (!rank) std::cout<<"Translation owners bad="<<bad<<std::endl;
    if (bad) MPI_Abort(MPI_COMM_WORLD,2);
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    gdla::reset_default_options();
    // --shared-x is kept as an alias: the GPU default already exchanges X.
    const std::string mode=argc==2 ? argv[1] : "";
    const bool gpu=mode=="--gpu" || mode=="--shared-x";
    // A GPU build shares X only with a device transport; without one
    // set_parallel rejects an explicit shared-X request.
    const bool x_transport=!gpu || default_shared_x;
    checked_spinor(rank,ranks,gpu);
    // Rectangular auxiliary blocks, odd packed lengths and more than
    // one direct slice. Keep both signs without any mirror shortcut.
    const int old_aux=aux.at(8);
    aux.at(8)=3;
    verify<std::complex<double>>(rank,ranks,Cell{59,2,1},gpu,Layout::automatic,Symmetry::auto_hermitian);
    aux.at(8)=old_aux;
    for (Symmetry symmetry:{Symmetry::off,Symmetry::automatic,Symmetry::transpose}) {
        for (Cell period:{Cell{3,2,1},Cell{1,1,1}}) {
            verify<double>(rank,ranks,period,gpu,Layout::automatic,symmetry);
            verify<std::complex<double>>(rank,ranks,period,gpu,Layout::automatic,symmetry);
            verify<double>(rank,ranks,period,gpu,Layout::atom_pair,symmetry);
        }
        if (ranks>1) {
            verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::translation,symmetry);
            verify<std::complex<double>>(rank,ranks,Cell{3,2,1},gpu,Layout::translation,symmetry);
            if (x_transport) {
                verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::shared_x,symmetry);
                verify<std::complex<double>>(rank,ranks,Cell{3,2,1},gpu,Layout::shared_x,symmetry);
            }
        }
    }
    // An even period has R = -R images on the zone boundary.
    verify<double>(rank,ranks,Cell{4,2,1},gpu,Layout::automatic,Symmetry::transpose);
    verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::automatic,Symmetry::env_off);
    verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::env_atom_pair,Symmetry::automatic);
    if (x_transport) verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::env_shared_x,Symmetry::automatic);
    // Hermitian G with real C: complex T mirrors conjugate transposes when
    // asked, real T falls back to the transpose, and no choice runs no mirror.
    for (Symmetry symmetry:{Symmetry::hermitian,Symmetry::auto_hermitian}) {
        for (Cell period:{Cell{3,2,1},Cell{1,1,1}})
            verify<std::complex<double>>(rank,ranks,period,gpu,Layout::automatic,symmetry);
        if (ranks>1) verify<std::complex<double>>(rank,ranks,Cell{3,2,1},gpu,Layout::translation,symmetry);
    }
    verify<std::complex<double>>(rank,ranks,Cell{4,2,1},gpu,Layout::automatic,Symmetry::hermitian);
    verify<std::complex<double>>(rank,ranks,Cell{3,2,1},gpu,Layout::automatic,Symmetry::env_hermitian);
    verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::automatic,Symmetry::hermitian);
    verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::automatic,Symmetry::env_hermitian);
    rejects_complex_c(rank,ranks,gpu);
    rejects(rank,gpu,true);
    rejects(rank,gpu,false);
    rejects_budgets(rank,ranks,gpu);
    check_output_keys(rank);
    check_producers();
    check_rounds(rank);
    check_owners(rank);
    check_x_stars<double>(rank,ranks,gpu,1);
    check_x_stars<std::complex<double>>(rank,ranks,gpu,1);
    if (ranks>1 && x_transport) {
        check_x_stars<double>(rank,ranks,gpu,ranks);
        check_x_stars<std::complex<double>>(rank,ranks,gpu,ranks);
    }
    if (!x_transport) rejects_gpu_shared_x(rank);
    // CPU shared X. At 59x2 each atom's X spans two 256-column panels, so up
    // to four ranks each produce a panel; local-y builds only the owned Y.
    if (!gpu && ranks>1) {
        verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::automatic,Symmetry::automatic,1);
        verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::atom_pair,Symmetry::automatic,0);
        verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::transpose,1);
        verify<std::complex<double>>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::off,1);
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::shared_x,Symmetry::hermitian,1);
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::local_y,Symmetry::transpose);
        verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::translation,Symmetry::automatic,0);
    }
    if (ranks>1 && x_transport) {
        verify_held_c<double>(rank,ranks,gpu);
        verify_held_c<std::complex<double>>(rank,ranks,gpu);
        for (const bool hub:{false,true}) {
            verify_sparse_owners<double>(rank,ranks,gpu,hub);
            verify_sparse_owners<std::complex<double>>(rank,ranks,gpu,hub);
        }
        verify_uneven_c<double>(rank,ranks,gpu);
        verify_uneven_c<std::complex<double>>(rank,ranks,gpu);
        verify_device_cap(rank,gpu,false);
        verify_device_cap(rank,gpu,true);
    }
    // Host X in rounds of a few panels, and closures that gather the right
    // layout of C from its left layout, on the shared, atom-pair and local-y routes.
    if (!gpu) {
        {
            gdla::Options opts;
            opts.periodic_chi0.x_round_mib=0.0005;
            opts.periodic_chi0.coeff_storage=gdla::PeriodicChi0CoeffStorage::LeftOnly;
            gdla::ScopedDefaultOptions guard(opts);
            verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::automatic,Symmetry::transpose);
            verify<std::complex<double>>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::off);
            verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::atom_pair,Symmetry::hermitian);
            if (ranks>1) verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::local_y,Symmetry::transpose);
        }
        {
            gdla::Options opts;
            opts.periodic_chi0.x_round_mib=0.0005;
            gdla::ScopedDefaultOptions guard(opts);
            verify<double>(rank,ranks,Cell{4,2,1},gpu,Layout::automatic,Symmetry::transpose);
        }
        // Every rank uses the smallest round set on any rank, here rank 0 only.
        if (ranks>1) {
            gdla::Options opts;
            if (!rank) opts.periodic_chi0.x_round_mib=0.0005;
            gdla::ScopedDefaultOptions guard(opts);
            verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::transpose,1);
        }
    }
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
    // The sparse C fixture still spans more than 128 AO columns here.
    // This also exercises partial neighbors at a reduction-slice boundary.
    if (gpu) {
        const int shares=ranks>1 && default_shared_x;
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::atom_pair,Symmetry::off);
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::atom_pair,Symmetry::transpose);
        // Real inputs with the default layout, with and without the transpose symmetry.
        verify<double>(rank,ranks,Cell{59,1,1},gpu,Layout::automatic,Symmetry::automatic,shares);
        verify<double>(rank,ranks,Cell{59,1,1},gpu,Layout::automatic,Symmetry::transpose,shares);
        if (ranks>1) {
            verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::local_y,Symmetry::off);
            verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::local_y,Symmetry::transpose);
            if (x_transport) {
                verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::shared_x,Symmetry::off,1);
                verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::shared_x,Symmetry::transpose,1);
                verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::shared_x,Symmetry::hermitian,1);
                // At 59x2 each atom's X is a 512-word and a 196-word panel and the
                // largest Y group of a rank holds 118 to 236 words, so an arena of
                // 780 words runs every atom in two X batches with its Y beside them.
                {
                    gdla::Options opts; opts.periodic_chi0.device_x_mib=0.00595;
                    gdla::ScopedDefaultOptions guard(opts);
                    verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::transpose,1);
                    verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::off,1);
                }
                {
                    gdla::Options opts; opts.periodic_chi0.device_x_mib=0.0119;
                    gdla::ScopedDefaultOptions guard(opts);
                    verify<std::complex<double>>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::hermitian,1);
                }
                // At 59x4 the first partner block (1024 words) exceeds an arena of
                // 1100 words less Y, so it is cut between its panels.
                {
                    gdla::Options opts; opts.periodic_chi0.device_x_mib=0.00839;
                    gdla::ScopedDefaultOptions guard(opts);
                    verify<double>(rank,ranks,Cell{59,4,1},gpu,Layout::shared_x,Symmetry::transpose,1);
                }
                // Every rank uses the smallest arena set on any rank, here rank 0 only.
                {
                    gdla::Options opts;
                    if (!rank) opts.periodic_chi0.device_x_mib=0.00595;
                    gdla::ScopedDefaultOptions guard(opts);
                    verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::off,1);
                }
            }
            verify_small_arena<std::complex<double>>(rank,ranks,Cell{59,2,1},Layout::local_y,Symmetry::transpose);
            verify_small_arena<double>(rank,ranks,Cell{59,4,1},Layout::translation,Symmetry::off);
        }
        verify_small_arena<double>(rank,ranks,Cell{59,4,1},Layout::atom_pair,Symmetry::transpose);
        verify_small_arena<std::complex<double>>(rank,ranks,Cell{59,2,1},Layout::atom_pair,Symmetry::off);
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::atom_pair,Symmetry::hermitian);
    }
#endif
    MPI_Finalize();
}

#include <gdla/contractions/periodic_chi0.hpp>
#include <gdla/gdla_config.h>
#include <RI/physics/RPA.h>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {
using namespace gdla::contractions;
using periodic_detail::Cell;
using periodic_detail::Basis;
using Point=std::array<double,3>;
const std::array<Point,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
const Basis ao{{3,2},{8,1}}, aux{{3,1},{8,2}};
const std::map<int,Point> positions{{3,{0,0,0}},{8,{.5,.5,.5}}};
template<class T> using Input=typename PeriodicPolarizability<T>::Native;
constexpr const char* layout_env="LIBGDLA_PERIODIC_CHI0_LAYOUT";
constexpr const char* symmetry_env="LIBGDLA_PERIODIC_CHI0_SYMMETRY";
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

            auto add=[&](int owner,Cell r,double fraction) {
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
Input<T> symmetric(const Input<T>& input,bool hermitian=false) {
    Input<T> result;
    auto add=[&](int a,int b,Cell r,const RI::Tensor<T>& t,bool transpose) {
        const auto m=t.shape[0],n=t.shape[1];
        auto [it,fresh]=result[a].try_emplace({b,r},transpose ? RI::Shape_Vector{n,m} : t.shape);
        for (size_t i=0;i<m;++i) for (size_t j=0;j<n;++j) {
            T v=T(.5)*t.ptr()[i*n+j];
            if constexpr (!std::is_floating_point_v<T>) if (transpose && hermitian) v=std::conj(v);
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
    if (layout==Layout::env_atom_pair) setenv(layout_env,"atom-pair",1);
    if (env_shared) setenv(layout_env,"shared-x",1);
    if (symmetry==Symmetry::env_off) setenv(symmetry_env,"off",1);
    if (symmetry==Symmetry::env_hermitian) setenv(symmetry_env,"hermitian",1);
    solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    unsetenv(layout_env);
    unsetenv(symmetry_env);
    solver.set_Cs(field(0),.15,"c"); solver.set_Gs_pos(field(1),.15,"w"); solver.set_Gs_neg(field(2),.15,"g");
    solver.cal_chi0s({"c","w","g"});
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
    double error=0;
    int bad=0;
    for (auto [a,p] : aux) for (auto [b,q] : aux)
        for (int x=-period[0]/2;x<(period[0]+1)/2;++x)
            for (int y=-period[1]/2;y<(period[1]+1)/2;++y) {
                auto k=std::make_pair(b,Cell{x,y,0});
                int present=solver.chi0s.count(a) && solver.chi0s.at(a).count(k);
                std::vector<T> value(p*q);
                if (present) {
                    const auto& t=solver.chi0s.at(a).at(k);
                    if (t.shape.size()!=2 || t.shape[0]!=p || t.shape[1]!=q) bad=1;
                    else std::copy_n(t.ptr(),p*q,value.data());
                }
                MPI_Allreduce(MPI_IN_PLACE,&present,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE,value.data(),int(p*q),periodic_detail::datatype<T>(),MPI_SUM,MPI_COMM_WORLD);
                if (present>1) bad=1;
                if (!rank) {
                    auto it=ref[a].find(k);
                    if (it!=ref[a].end() && it->second.norm(2)>1e-12 && present!=1) bad=1;
                    for (size_t i=0;i<p*q;++i) {
                        double d=std::abs(value[i]-(it==ref[a].end() ? T(0) : it->second.ptr()[i]));
                        if (!std::isfinite(d)) bad=1;
                        error=std::max(error,d);
                    }
                }
            }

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

    // Scaling C and its threshold keeps the same tiles and changes both C factors.
    // A sign-only change would miss a failure to invalidate both device caches.
    auto changed=field(0);
    for (auto& [a,row]:changed) for (auto& [br,t]:row)
        for (std::size_t i=0;i<t.shape.get_shape_all();++i) t.ptr()[i]*=T(-2);
    solver.set_Cs(changed,.30,"c");
    auto first=std::move(solver.chi0s);
    solver.cal_chi0s({"c","w","g"});
    for (const auto& [a,row]:first) for (const auto& [br,t]:row) {
        const auto& again=solver.chi0s.at(a).at(br);
        for (std::size_t i=0;i<t.shape.get_shape_all();++i)
            if (std::abs(again.ptr()[i]-T(4)*t.ptr()[i])>1e-10) bad=1;
    }
    solver.set_Gs_neg({},0,"g");
    solver.cal_chi0s({"c","w","g"});
    if (!solver.chi0s.empty()) bad=1;
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&route_bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"LibRI chi0 reference ranks="<<ranks<<" period="<<period[0]<<"x"<<period[1]
                        <<" scalar_bytes="<<sizeof(T)<<" layout="<<name(layout)
                        <<" symmetry="<<name(symmetry)<<" route_grid="<<route.translation_grid
                        <<" route_shared_x="<<shared_min<<" route_transpose="<<route.transpose_symmetry
                        <<" route_conjugate="<<route.conjugate<<" mirrored="<<mirrored<<" max_abs="<<error<<" bad="<<bad
                        <<" route_bad="<<route_bad<<std::endl;
    if (bad || route_bad || error>1e-10) MPI_Abort(MPI_COMM_WORLD,2);
}

// An unknown environment value fails set_parallel on every rank.
void rejects(int rank,bool gpu,const char* variable) {
    PeriodicPolarizability<double> solver(ao,aux);
    solver.use_gpu(gpu);
    setenv(variable,"unknown",1);
    int caught=0;
    try { solver.set_parallel(MPI_COMM_WORLD,positions,lattice,Cell{3,2,1}); }
    catch (const std::exception&) { caught=1; }
    unsetenv(variable);
    MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Rejected "<<variable<<"=unknown caught="<<caught<<std::endl;
    if (!caught) MPI_Abort(MPI_COMM_WORLD,3);
}

// Without a device transport for X, set_parallel rejects GPU shared X on every
// rank, whether the caller or the environment asks for it.
void rejects_gpu_shared_x(int rank) {
    for (bool env:{false,true}) {
        PeriodicPolarizability<double> solver(ao,aux);
        solver.use_gpu();
        if (env) setenv(layout_env,"shared-x",1);
        else solver.use_translation_grid(true,true);
        int caught=0;
        std::string message;
        try { solver.set_parallel(MPI_COMM_WORLD,positions,lattice,Cell{3,2,1}); }
        catch (const std::invalid_argument& e) { caught=1; message=e.what(); }
        unsetenv(layout_env);
        MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        if (!rank) std::cout<<"Rejected GPU shared X from the "<<(env ? "environment" : "caller")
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
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    // Test the built-in defaults. The environment cases set their own values.
    unsetenv(layout_env);
    unsetenv(symmetry_env);
    // --shared-x is kept as an alias: the GPU default already exchanges X.
    const std::string mode=argc==2 ? argv[1] : "";
    const bool gpu=mode=="--gpu" || mode=="--shared-x";
    // A GPU build shares X only with a device transport; without one
    // set_parallel rejects an explicit shared-X request.
    const bool x_transport=!gpu || default_shared_x;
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
    rejects(rank,gpu,symmetry_env);
    rejects(rank,gpu,layout_env);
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
            }
        }
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::atom_pair,Symmetry::hermitian);
    }
#endif
    MPI_Finalize();
}

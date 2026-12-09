#include <gdla/contractions/periodic_chi0.hpp>
#include <RI/physics/RPA.h>
#include <cmath>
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

template<class T>
void verify(int rank,int ranks,Cell period,bool gpu,bool translation_grid=false,
            bool local_y=false,bool share_x=false) {
    auto field=[&](int f){ return fixture<T>(f,rank,ranks,period,true); };
    PeriodicPolarizability<T> solver(ao,aux);
    solver.use_gpu(gpu);
    solver.use_translation_grid(translation_grid,share_x);
    if (local_y) solver.use_local_crossed_half();
    solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    solver.set_Cs(field(0),.15,"c"); solver.set_Gs_pos(field(1),.15,"w"); solver.set_Gs_neg(field(2),.15,"g");
    solver.cal_chi0s({"c","w","g"});
    Input<T> ref;
    if (!rank) {
        RI::RPA<int,int,3,T> original;
        original.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        original.set_symmetry(false,{});
        original.set_Cs(fixture<T>(0,0,1,period,false),.15);
        original.set_Gs_pos(fixture<T>(1,0,1,period,false),.15);
        original.set_Gs_neg(fixture<T>(2,0,1,period,false),.15);
        original.cal_chi0s();
        ref=std::move(original.chi0s);
    }
    double error=0;
    int bad=0;
    const auto dispatch=solver.chi0_dispatch();
    if (share_x && ranks>1) {
        const std::string_view transport(dispatch.transport);
        if (std::string_view(dispatch.layout)!="shared-x" ||
            (transport!="ccl" && transport!="gpu-aware-mpi")) bad=1;
    } else {
        const char* layout=translation_grid ? "translation-grid" : gpu && local_y ? "local-y" : "atom-pair";
        if (std::string_view(dispatch.layout)!=layout ||
            std::string_view(dispatch.transport)!=(ranks>1 ? "host-mpi" : "none")) bad=1;
    }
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
    if (!solver.chi0s.empty() || std::string_view(solver.chi0_dispatch().layout)!="none") bad=1;
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"LibRI chi0 reference ranks="<<ranks<<" period="<<period[0]<<"x"<<period[1]
                        <<" scalar_bytes="<<sizeof(T)<<" translation_grid="<<translation_grid
                        <<" local_y="<<local_y<<" shared_x="<<share_x
                        <<" layout="<<dispatch.layout<<" transport="<<dispatch.transport
                        <<" max_abs="<<error<<" bad="<<bad<<std::endl;
    if (bad || error>1e-10) MPI_Abort(MPI_COMM_WORLD,2);
}
}
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    const bool share_x=argc==2 && std::string(argv[1])=="--shared-x";
    const bool gpu=share_x || (argc==2 && std::string(argv[1])=="--gpu");
    for (Cell period:{Cell{3,2,1},Cell{1,1,1}}) {
        verify<double>(rank,ranks,period,gpu);
        verify<std::complex<double>>(rank,ranks,period,gpu);
    }
    if (ranks>1) {
        verify<double>(rank,ranks,Cell{3,2,1},gpu,true,false,share_x);
        verify<std::complex<double>>(rank,ranks,Cell{3,2,1},gpu,true,false,share_x);
    }
#if DDLA_HAS_GPU && defined(GDLA_HAS_CHI0_KERNELS)
    // The sparse C fixture still spans more than 128 AO columns here.
    // This also exercises partial neighbors at a reduction-slice boundary.
    if (gpu) {
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu);
        if (ranks>1) {
            verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,false,true);
            verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,true,false,share_x);
        }
    }
#endif
    MPI_Finalize();
}

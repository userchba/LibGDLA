#include <gdla/contractions.hpp>
#include <gdla/contractions/detail/gw_placement.hpp>
#include <RI/physics/GW.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
// Observe the actual collective in the two-rank integration test without
// exposing a scheduler diagnostic on the public solver.
struct Choices {
    int calls=0;
    std::array<int,2> widths{-1,-1};
};
thread_local std::optional<Choices> recording;
thread_local std::optional<int> panel_sends;
thread_local std::optional<int> panel_agreements;
}

extern "C" int MPI_Isend(const void* buf,int n,MPI_Datatype type,int to,int tag,
                         MPI_Comm comm,MPI_Request* req) {
    if (panel_sends && tag==3) ++*panel_sends;
    return PMPI_Isend(buf,n,type,to,tag,comm,req);
}

extern "C" int MPI_Allreduce(const void* send,void* recv,int n,MPI_Datatype type,
                             MPI_Op op,MPI_Comm comm) {
    if (panel_agreements && n==1 && type==MPI_INT && op==MPI_MAX) ++*panel_agreements;
    return PMPI_Allreduce(send,recv,n,type,op,comm);
}

extern "C" int MPI_Allgather(const void* send,int n,MPI_Datatype type,
                             void* recv,int m,MPI_Datatype result,MPI_Comm comm) {
    const int rc=PMPI_Allgather(send,n,type,recv,m,result,comm);
    if (recording && rc==MPI_SUCCESS && n==1 && m==1 && type==MPI_INT && result==MPI_INT) {
        int size;
        PMPI_Comm_size(comm,&size);
        if (size==2) {
            ++recording->calls;
            std::copy_n(static_cast<const int*>(recv),2,recording->widths.begin());
        }
    }
    return rc;
}

namespace {
using namespace gdla::contractions;
using Point=std::array<double,3>;
const std::array<Point,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
const Basis ao{{3,2},{8,1}}, aux{{3,1},{8,2}};
const std::map<int,Point> positions{{3,{0,0,0}},{8,{.5,.5,.5}}};
template<class T> using Input=typename PeriodicGW<T>::Native;

// A large single-source W may bypass both packed buffers. Repeated
// translations still fold first, screening is strict, and the result
// must own its storage after the caller edits or releases the input.
void check_w_distribution(int rank,int ranks) {
    using namespace periodic_detail;
    using Z=std::complex<double>;
    for (bool overlap:{false,true}) {
        Input<Z> input;
        auto add=[&](int r,Z value) {
            RI::Tensor<Z> tile({64,64});
            tile.ptr()[4095]=value;
            input[3][{8,Cell{r,0,0}}]=std::move(tile);
        };
        if (!rank) {
            add(0,{0.,2.}); add(9,{0.,-1.});  // exactly the threshold
            add(1,{0.,3.}); add(10,{0.,-1.});
            add(2,{2.,0.}); add(3,{.75,0.});
        }
        if (rank==ranks-1) {
            add(4,{.8,.8});
            if (overlap && ranks>1) add(3,{.75,0.});
        }
        auto calc=[&](bool direct) {
            return distribute_shaped(MPI_COMM_WORLD,rank,ranks,{9,1,1},
                [](const Key&){return RI::Shape_Vector{64,64};},input,1.,nullptr,nullptr,direct);
        };
        auto ref=calc(false),got=calc(true);
        for (auto& [i,row]:input)
            for (auto& [j,t]:row) t.ptr()[4095]=Z(-9.,-9.);
        int bad=got.owner!=ref.owner || got.owner.size()!=std::size_t(3+(overlap && ranks>1)) ||
                got.local.size()!=ref.local.size();
        for (const auto& [k,t]:ref.local) {
            auto it=got.local.find(k);
            if (it==got.local.end() || !std::equal(t.ptr(),t.ptr()+4096,it->second.ptr())) bad=1;
        }
        MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
        if (bad) throw std::runtime_error("Direct periodic W changed screening, ownership or storage");
    }
    if (!rank) std::cout<<"Checked direct W distribution and fallback"<<std::endl;
}

// The initial owner of the third equal-weight key is rank 2. Summing
// its contribution first would round away the one and screen the tile.
void check_screening_order(int rank, int ranks) {
    if (ranks < 3) return;
    Input<double> input;
    auto add = [&](int cell, double value) {
        RI::Tensor<double> tile({1,1});
        tile.ptr()[0] = value;
        input[0][{0,Cell{cell,0,0}}] = std::move(tile);
    };
    if (rank == 0) { add(-1,2); add(0,2); add(1,1e16); }
    if (rank == 1) add(1,-1e16);
    if (rank == 2) add(1,1);
    const Basis basis{{0,1}};
    auto store = periodic_detail::distribute(MPI_COMM_WORLD,rank,ranks,{3,1,1},
        basis,basis,periodic_detail::G,input,0.5);
    auto it = store.local.find(periodic_detail::key(0,0,{1,0,0}));
    double value = it == store.local.end() ? 0. : it->second.ptr()[0];
    MPI_Allreduce(MPI_IN_PLACE,&value,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    if (value != 1.) throw std::runtime_error("Periodic screening changed contributor order");
}

template<class T>
Input<T> fixture(int f,int rank,int ranks,Cell period,bool split,bool dense=false,const Basis& sizes=ao,
                 bool extra_direct=false) {
    Input<T> result;
    int id=0;
    for (auto [a,p] : sizes) for (auto [b,q] : sizes)
        for (int x=0;x<period[0];++x) for (int y=0;y<period[1];++y,++id) {
            if (!dense && (id+f*3)%7==4) continue;
            RI::Shape_Vector shape{p,q};
            if (f==0) shape={aux.at(a),p,q};
            if (f==1) shape={aux.at(a),aux.at(b)};
            auto add=[&,a=a,b=b](int owner,Cell r,double fraction) {
                if (rank!=owner) return;
                RI::Tensor<T> t(shape);
                for (size_t i=0;i<shape.get_shape_all();++i) {
                    double re=double((id*3+i+f)%13+1)/19;
                    if (dense) re+=.16; // Keep singleton blocks above the screening threshold.
                    // Exercise mixed Close22 orders on moved and local outputs.
                    if (dense && f==0 && !y && i==0 &&
                        ((a==b && !x) || (extra_direct && a!=b && x<2))) re=16.;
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
void verify(int rank,int ranks,Cell period,bool gpu,std::size_t panel=7,
            std::array<int,2> expected={-1,-1},bool dense=false,
            const Basis& dense_sizes={{3,5},{8,4}},bool extra_direct=false) {
    const Basis& sizes=dense ? dense_sizes : ao;
    auto field=[&](int f){ return fixture<T>(f,rank,ranks,period,true,dense,sizes,extra_direct); };
    PeriodicGW<T> gw(sizes,aux,panel);
    gw.use_gpu(gpu);
    gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    const bool model=!std::is_same_v<T,double> && period==Cell{2,3,1};
    if (model) {
        bool rejected=false;
        try { gw.set_cost_model({rank ? 2. : (ranks>1 ? 1. : -1.),1.,1.,1.}); }
        catch (const std::invalid_argument&) { rejected=true; }
        if (!rejected) throw std::runtime_error("Bad GW weights accepted");
        const auto weights=gw.calibrate_cost_model();
        if (!(weights.flop>0 && weights.local_byte>0 && weights.remote_byte>0) ||
            (ranks>1)!=(weights.transfer_byte>0))
            throw std::runtime_error("Invalid GW calibration");
    }
    gw.set_Cs(field(0),.15,"c"); gw.set_Ws(field(1),.15,"w"); gw.set_Gs(field(2),.15,"g");
    const bool check_choices=expected[0]>=0;
    if (check_choices) recording.emplace();
    gw.cal_Sigmas({"c","w","g"});
    const char* layout=std::getenv("LIBGDLA_PERIODIC_GW_LAYOUT");
    const bool forced_layout=gw.uses_compact_gpu() && layout && std::string_view(layout)!="auto";
    if (model && !forced_layout && (!gw.placement_cost() || gw.placement_cost()->critical_seconds<=0 ||
        gw.placement_cost()->ranks.size()!=std::size_t(ranks)))
        throw std::runtime_error("Missing periodic GW cost");
    if (check_choices) {
        const auto observed=*recording;
        recording.reset();
        if (observed.calls!=1 || observed.widths!=expected)
            throw std::runtime_error("Unexpected per-owner Close22 choices");
        if (!rank) std::cout<<"close22 panel="<<panel<<" choices="<<observed.widths[0]
                            <<","<<observed.widths[1]<<std::endl;
    }
    Input<T> ref;
    if (!rank) {
        RI::GW<int,int,3,T> original;
        original.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        original.set_symmetry(false,{});
        original.set_Cs(fixture<T>(0,0,1,period,false,dense,sizes,extra_direct),.15);
        original.set_Ws(fixture<T>(1,0,1,period,false,dense,sizes),.15);
        original.set_Gs(fixture<T>(2,0,1,period,false,dense,sizes),.15);
        original.cal_Sigmas();
        ref=std::move(original.Sigmas);
    }
    double error=0;
    int bad=0;
    std::size_t local=0;
    for (auto [a,p] : sizes) for (auto [b,q] : sizes)
        for (int x=-period[0]/2;x<(period[0]+1)/2;++x)
            for (int y=-period[1]/2;y<(period[1]+1)/2;++y) {
                auto k=std::make_pair(b,Cell{x,y,0});
                int present=gw.Sigmas.count(a) && gw.Sigmas.at(a).count(k);
                std::vector<T> value(p*q);
                if (present) {
                    ++local;
                    const auto& t=gw.Sigmas.at(a).at(k);
                    if (t.shape.size()!=2 || t.shape[0]!=p || t.shape[1]!=q ||
                        !t.data || t.data->size()!=p*q) bad=1;
                    else std::copy_n(t.ptr(),p*q,value.data());
                }
                MPI_Allreduce(MPI_IN_PLACE,&present,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE,value.data(),int(p*q),periodic_detail::datatype<T>(),MPI_SUM,MPI_COMM_WORLD);
                if (present>1) bad=1;
                if (!rank) {
                    auto it=ref[a].find(k);
                    if (check_choices && present!=int(it!=ref[a].end())) bad=1;
                    if (it!=ref[a].end() && it->second.norm(2)>1e-12 && present!=1) bad=1;
                    for (size_t i=0;i<p*q;++i) {
                        double d=std::abs(value[i]-(it==ref[a].end() ? T(0) : it->second.ptr()[i]));
                        if (!std::isfinite(d)) bad=1;
                        error=std::max(error,d);
                    }
                }
            }
    std::size_t actual=0;
    for (const auto& row : gw.Sigmas) actual+=row.second.size();
    if (actual!=local) bad=1;
    if constexpr (std::is_same_v<T,double>) {
        GW api;
        if (period==Cell{1,1,1}) api.use_periodic_atom_pairs(sizes,aux);
        else api.use_atom_pairs(sizes,aux);
        api.use_gpu(gpu);
        api.prefer_compact_gpu();
        api.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        const char* override_mode=std::getenv("LIBGDLA_PERIODIC_GW_COMPACT");
        const bool forced=override_mode && std::string_view(override_mode)=="1";
        const bool preferred=override_mode ? forced : bool(GDLA_HAS_CHI0_KERNELS);
        if (api.uses_compact_gpu()!=(gpu && preferred) || gw.uses_compact_gpu()!=(gpu && forced)) bad=1;
        api.set_Cs(field(0),.15); api.set_Ws(field(1),.15); api.set_Gs(field(2),.15);
        api.cal_Sigmas();
        if (!gpu) {
            const char* setting=std::getenv("LIBGDLA_PERIODIC_GW_PAIR");
            const bool enabled=!setting || std::string_view(setting)=="1";
            std::array<Input<T>,2> both{api.Sigmas,api.Sigmas};
            if (api.can_try_Sigmas_pair()!=enabled ||
                api.try_cal_Sigmas_pair("","",{"",""},both)!=enabled) bad=1;
            for (const auto& sign:both) {
                if (sign.size()!=api.Sigmas.size()) bad=1;
                for (const auto& [a,row]:api.Sigmas) for (const auto& [br,t]:row) {
                    const auto& got=sign.at(a).at(br);
                    if (!((got-t).norm(2)<=1e-10) || (enabled==(got.ptr()==t.ptr()))) bad=1;
                }
            }
        }
        if (api.Sigmas.size()!=gw.Sigmas.size()) bad=1;
        for (const auto& [a,row] : gw.Sigmas) for (const auto& [br,t] : row) {
            auto& got=api.Sigmas[a][br];
            if (got.empty() || (got-t).norm(2)>1e-10) bad=1;
        }
        if (period==Cell{1,1,1}) {
            api.set_symmetry(true,{{{3,8},{{0,0,0}}}});
            api.cal_Sigmas();
            int count=0;
            for (const auto& [a,row]:api.Sigmas) for (const auto& [br,t]:row) {
                if (a!=3 || br.first!=8 || br.second!=Cell{}) bad=1;
                ++count;
            }
            MPI_Allreduce(MPI_IN_PLACE,&count,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
            if (count!=1) bad=1;
        }
    }
    // Keep one non-self sector, specified by a periodic alias. Owners may
    // change with the smaller output set. Compare against the full LibRI map.
    if (period==Cell{2,3,1}) {
        const Cell image{-1,0,0};
        periodic_detail::OutputSectors::Map sectors{{{3,8},{{1,3,0},image}}};
        gw.set_symmetry(true,sectors);
        if (ranks>1) {
            bool caught=false;
            try { gw.set_symmetry(true,{{{3,8},{{rank ? 1 : 0,0,0}}}}); }
            catch (const std::invalid_argument&) { caught=true; }
            if (!caught) bad=1;
        }
        auto check_sector=[&](const Input<T>& sigma) {
            std::vector<T> values(sizes.at(3)*sizes.at(8));
            int n=0;
            for (const auto& [a,row]:sigma) for (const auto& [br,t]:row) {
                ++n;
                if (a!=3 || br.first!=8 || br.second!=image ||
                    t.shape.size()!=2 || t.shape[0]!=sizes.at(3) || t.shape[1]!=sizes.at(8)) bad=1;
                else std::copy_n(t.ptr(),values.size(),values.data());
            }
            MPI_Allreduce(MPI_IN_PLACE,&n,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE,values.data(),int(values.size()),periodic_detail::datatype<T>(),
                          MPI_SUM,MPI_COMM_WORLD);
            if (n!=1) bad=1;
            if (!rank) for (std::size_t i=0;i<values.size();++i)
                if (!(std::abs(values[i]-ref.at(3).at({8,image}).ptr()[i])<=1e-10)) bad=1;
        };
        gw.cal_Sigmas({"c","w","g"});
        check_sector(gw.Sigmas);
        if (!gpu) {
            if (gw.last_plan().reused) bad=1;
            gw.cal_Sigmas({"c","w","g"});
            if (!gw.last_plan().reused || gw.last_plan().outputs!=1) bad=1;
            check_sector(gw.Sigmas);
        }
#if DDLA_HAS_GPU
        if (gpu && gw.uses_compact_gpu()) {
            const char* setting=std::getenv("LIBGDLA_PERIODIC_GW_LAYOUT");
            const bool row=setting && std::string_view(setting)=="row";
            if (gw.compact_profile().row_policy!=row) bad=1;
        }
#endif
        if (gw.can_try_Sigmas_pair()) {
            std::array<Input<T>,2> both;
            if (!gw.try_cal_Sigmas_pair("c","w",{"g","g"},both)) bad=1;
            check_sector(both[0]);
            check_sector(both[1]);
        }
        gw.set_symmetry(true,{});
        gw.cal_Sigmas({"c","w","g"});
        if (!gw.Sigmas.empty() || (!gpu && gw.last_plan().reused)) bad=1;
        gw.set_symmetry(false,{});
        gw.cal_Sigmas({"c","w","g"});
        std::size_t restored=0;
        for (const auto& row:gw.Sigmas) restored+=row.second.size();
        if (restored!=actual) bad=1;
    }
    auto previous=gw.Sigmas;
    {
        // Preserve the screened keys but vary the second field entry by entry.
        auto partner=field(2);
        for (auto& [a,row]:partner) for (auto& [br,t]:row) {
            for (std::size_t i=0;i<t.shape.get_shape_all();++i)
                if ((i+a+br.first)%3) t.ptr()[i]=-t.ptr()[i];
        }
        gw.set_Gs(partner,.15,"other");
        const char* setting=std::getenv("LIBGDLA_PERIODIC_GW_COMPACT");
        const bool compact=setting && std::string_view(setting)=="1";
        std::array<Input<T>,2> result;
        if (check_choices) recording.emplace();
        bool paired=gw.try_cal_Sigmas_pair("c","w",{"g","other"},result);
        const char* pairing=std::getenv("LIBGDLA_PERIODIC_GW_PAIR");
        const bool expected_pair=(!gpu || compact) && (!pairing || std::string_view(pairing)=="1");
        if (paired!=expected_pair || gw.can_try_Sigmas_pair()!=expected_pair) bad=1;
        if (check_choices) {
            // This fixture fits in 1 MiB. Only the panel-by-panel
            // exchange needs the owners to agree on a shared turn.
            const auto* budget=std::getenv("LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB");
            const bool streamed=budget && std::string_view(budget)=="0";
            if (recording->calls!=int(paired && streamed)) bad=1;
            recording.reset();
        }
        if (paired) {
            if (gw.Sigmas.size()!=previous.size()) bad=1;
            for (const auto& [a,row]:previous)
                for (const auto& [br,t]:row)
                    if (gw.Sigmas.at(a).at(br).ptr()!=t.ptr()) bad=1;
            // Reuse the paired plan with reversed signs, then switch back to
            // the single-sign Close22 layout on exactly the same directories.
            std::array<Input<T>,2> reversed;
            if (!gw.try_cal_Sigmas_pair("c","w",{"other","g"},reversed)) bad=1;
            gw.cal_Sigmas({"c","w","other"});
            auto check=[&](const Input<T>& actual,const Input<T>& expected) {
                if (actual.size()!=expected.size()) bad=1;
                for (const auto& [a,row]:expected) {
                    if (!actual.count(a) || actual.at(a).size()!=row.size()) { bad=1; continue; }
                    for (const auto& [br,t]:row) {
                        if (!actual.at(a).count(br)) { bad=1; continue; }
                        const auto& got=actual.at(a).at(br);
                        if (got.shape.size()!=2 || got.shape[0]!=t.shape[0] || got.shape[1]!=t.shape[1] ||
                            !got.data || got.data->size()!=t.data->size()) {
                            bad=1;
                            continue;
                        }
                        if (!((got-t).norm(2)<=1e-10)) bad=1;
                    }
                }
            };
            check(result[0],previous);
            check(result[1],gw.Sigmas);
            check(reversed[1],previous);
            check(reversed[0],gw.Sigmas);
#if DDLA_HAS_GPU
            if (gpu && forced_layout && std::string_view(layout)=="row" && extra_direct && ranks>1) {
                // The preceding single-sign call rebuilt the plan. Replacing W
                // must refresh its halo even with identical screened keys.
                std::array<Input<T>,2> changed;
                if (!gw.try_cal_Sigmas_pair("c","w",{"g","other"},changed) ||
                    gw.compact_profile().reused_w || !gw.compact_profile().reused_x) bad=1;
                check(changed[0],result[0]);
                check(changed[1],result[1]);
                auto opposite=field(1);
                for (auto& [a,row]:opposite)
                    for (auto& [br,t]:row) for (auto& x:*t.data) x=-x;
                gw.set_Ws(opposite,.15,"w");
                for (int pass=0;pass<2;++pass) {
                    if (!gw.try_cal_Sigmas_pair("c","w",{"g","other"},changed) ||
                        gw.compact_profile().reused_w!=(pass==1)) bad=1;
                    for (int i=0;i<2;++i) {
                        for (auto& [a,row]:changed[i])
                            for (auto& [br,t]:row) for (auto& x:*t.data) x=-x;
                        check(changed[i],result[i]);
                    }
                }
                gw.free_Ws("w");
                gw.set_Ws(field(1),.15,"w");
                if (!gw.try_cal_Sigmas_pair("c","w",{"g","other"},changed) ||
                    gw.compact_profile().reused_w) bad=1;
                check(changed[0],result[0]);
                check(changed[1],result[1]);
                if (!rank) std::cout<<"Paired X reuse and W replacement checked, ranks="<<ranks<<std::endl;
            }
#endif
            // A valid empty contraction clears both paired outputs only.
            gw.set_Ws({},0,"empty");
            if (!gw.try_cal_Sigmas_pair("c","empty",{"g","other"},reversed) ||
                !reversed[0].empty() || !reversed[1].empty()) bad=1;
            gw.free_Ws("empty");
            partner.erase(3);
            gw.set_Gs(partner,.15,"other");
            if (gw.try_cal_Sigmas_pair("c","w",{"g","other"},result)) bad=1;
            check(result[0],previous);
            check(result[1],gw.Sigmas);
        }
        gw.free_Gs("other");
        if (gw.try_cal_Sigmas_pair("c","w",{"g","other"},result)) bad=1;
    }
    if (gpu) {
        auto g=field(2);
        for (auto& row:g) for (auto& entry:row.second) {
            auto& t=entry.second;
            for (std::size_t i=0;i<t.shape.get_shape_all();++i) t.ptr()[i]=-t.ptr()[i];
        }
        gw.free_Gs("g");
        gw.set_Gs(g,.15,"g");
        gw.cal_Sigmas_device({"c","w","g"});
        if (!gw.Sigmas.empty()) bad=1;
        std::size_t visited=0,expected=0;
        for (auto& row:previous) expected+=row.second.size();
        gw.for_each_device_sigma([&](int a,int b,Cell r,const RI::Shape_Vector& dims,const T* ptr){
            if (!ptr || !previous.count(a) || !previous.at(a).count({b,r}) ||
                dims.get_shape_all()!=previous.at(a).at({b,r}).shape.get_shape_all()) bad=1;
            ++visited;
        });
        if (visited!=expected) bad=1;
        gw.download_Sigmas();
        for (auto& [a,row]:previous) for (auto& [br,t]:row) {
            if (!gw.Sigmas.count(a) || !gw.Sigmas.at(a).count(br) ||
                (gw.Sigmas.at(a).at(br)+t).norm(2)>1e-10) bad=1;
        }
        gw.set_Ws({},0,"w"); gw.cal_Sigmas_device({"c","w","g"});
        gw.for_each_device_sigma([&](auto&&...){bad=1;});
        gw.download_Sigmas();
        if (!gw.Sigmas.empty()) bad=1;
    }
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"reference ranks="<<ranks<<" period="<<period[0]<<"x"<<period[1]<<"x1 scalar_bytes="
                        <<sizeof(T)<<" max_abs="<<error<<" bad="<<bad<<std::endl;
    if (bad || error>1e-10) MPI_Abort(MPI_COMM_WORLD,2);
}

// With single-term panels all reuse must cross panel boundaries. Compare
// output keys and values on each owner as well as actual transfer counts.
void check_stage_cache(int rank,int ranks) {
    if (ranks!=2 && ranks!=4) return;
    constexpr const char* var="LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB";
    const bool had=std::getenv(var)!=nullptr;
    const std::string previous=had ? std::getenv(var) : "";
    const Cell period{2,3,1};
    {
        using GW=PeriodicGW<std::complex<double>>;
        auto gw=rank==0 ? GW(ao,aux) : GW(ao,aux,32);
        bool rejected=false;
        try { gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period); }
        catch (const std::invalid_argument&) { rejected=true; }
        if (!rejected) throw std::runtime_error("Mixed automatic and explicit CPU panels accepted");
    }
    for (const char* setting : {"-1","1"}) {
        setenv(var,rank==0 ? setting : "0",1);
        PeriodicGW<double> gw(ao,aux,1);
        bool rejected=false;
        try { gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period); }
        catch (const std::exception&) { rejected=true; }
        if (!rejected) throw std::runtime_error("Invalid or inconsistent CPU cache budget accepted");
    }
    auto run=[&](const char* setting,int& sends) {
        setenv(var,setting,1);
        PeriodicGW<double> gw(ao,aux,1);
        gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        gw.set_Cs(fixture<double>(0,rank,ranks,period,true),0.);
        gw.set_Ws(fixture<double>(1,rank,ranks,period,true),0.);
        gw.set_Gs(fixture<double>(2,rank,ranks,period,true),0.);
        panel_sends=0;
        gw.cal_Sigmas();
        sends=*panel_sends;
        panel_sends.reset();
        MPI_Allreduce(MPI_IN_PLACE,&sends,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
        std::map<periodic_detail::Key,std::vector<double>> result;
        for (const auto& [a,row]:gw.Sigmas) for (const auto& [br,t]:row)
            result[{a,br.first,br.second[0],br.second[1],br.second[2]}].assign(t.ptr(),t.ptr()+t.shape.get_shape_all());
        return result;
    };
    int before,after;
    auto baseline=run("0",before);
    auto cached=run("1",after);
    if (had) setenv(var,previous.c_str(),1);
    else unsetenv(var);
    if (baseline!=cached || after<=0 || after>=before)
        throw std::runtime_error("Periodic GW stage cache changed outputs or failed to reduce traffic");
    if (!rank) std::cout<<"CPU panel sends "<<before<<" -> "<<after<<std::endl;
}

// A single density on the automatic CPU panels, as for exchange. Compare
// short panels, several bounded exchanges and one exchange per stage to an
// explicit panel width.
template<class T>
void check_staged_panels(int rank,int ranks,bool real_c,bool paired) {
    constexpr const char* var="LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB";
    const bool had=std::getenv(var)!=nullptr;
    const std::string previous=had ? std::getenv(var) : "";
    // Large enough to exceed 1 MiB of remote blocks per rank on two ranks.
    const Cell period{12,6,1};
    auto run=[&](bool automatic,const char* setting,int& sends,int& agreements) {
        setenv(var,setting,1);
        auto gw=automatic ? PeriodicGW<T>(ao,aux) : PeriodicGW<T>(ao,aux,32);
        gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        auto c=fixture<T>(0,rank,ranks,period,true);
        if (real_c) for (auto& [a,row]:c) for (auto& [br,t]:row) for (auto& z:*t.data) z=std::real(z);
        gw.set_Cs(c,0.);
        gw.set_Ws(fixture<T>(1,rank,ranks,period,true),0.);
        auto g=fixture<T>(2,rank,ranks,period,true);
        gw.set_Gs(g,0.);
        std::array<Input<T>,2> result;
        if (paired) {
            for (auto& [a,row]:g) for (auto& [br,t]:row) for (auto& z:*t.data) z*=T(-.5);
            gw.set_Gs(g,0.,"m");
        }
        panel_sends=0;
        panel_agreements=0;
        if (!paired) {
            gw.cal_Sigmas();
            result[0]=std::move(gw.Sigmas);
        } else if (!gw.try_cal_Sigmas_pair("","",{"","m"},result))
            throw std::runtime_error("CPU pair declined");
        sends=*panel_sends;
        agreements=*panel_agreements;
        panel_sends.reset();
        panel_agreements.reset();
        MPI_Allreduce(MPI_IN_PLACE,&sends,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
        return result;
    };
    int explicit_sends,explicit_agreements;
    std::array<int,3> sends,agreements;
    const auto reference=run(false,"0",explicit_sends,explicit_agreements);
    double error=0;
    int bad=0;
    const std::array<const char*,3> budgets{"0","1","64"};
    for (int i=0;i<3;++i) {
        const auto results=run(true,budgets[i],sends[i],agreements[i]);
        for (int sign=0;sign<2;++sign) {
        const auto& result=results[sign];
        if (result.size()!=reference[sign].size()) bad=1;
        for (const auto& [a,row]:reference[sign]) {
            if (!result.count(a) || result.at(a).size()!=row.size()) { bad=1; continue; }
            for (const auto& [br,t]:row) {
                if (!result.at(a).count(br)) { bad=1; continue; }
                const auto& other=result.at(a).at(br);
                for (std::size_t i=0;i<t.data->size();++i) {
                    const double d=std::abs(other.ptr()[i]-t.ptr()[i]);
                    if (!std::isfinite(d)) bad=1;
                    error=std::max(error,d);
                }
            }
        }
        }
    }
    if (had) setenv(var,previous.c_str(),1);
    else unsetenv(var);
    // Wide panels agree once per exchange, short panels once per panel.
    if (ranks>1 && (agreements[1]>=agreements[0] || agreements[2]>agreements[1])) bad=1;
    if (ranks>1 ? sends[0]!=explicit_sends || sends[1]>=sends[0] || sends[2]>=sends[1] || sends[2]<=0
                : sends[2]!=0) bad=1;
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"CPU staged panels paired="<<paired<<" scalar_bytes="<<sizeof(T)<<" real_c="<<real_c<<" sends "<<sends[0]
                        <<" -> "<<sends[1]<<" -> "<<sends[2]<<" max_abs="<<error<<" bad="<<bad<<std::endl;
    if (bad || !(error<=1.e-11)) throw std::runtime_error("Incorrect staged CPU panels");
}

// One term per panel forces many exchanges when the cache is disabled.
// Use exact binary inputs so both signs have a deterministic transpose.
void check_paired_cpu(int rank,int ranks) {
    using Native=PeriodicGW<>::Native;
    const char* pairing=std::getenv("LIBGDLA_PERIODIC_GW_PAIR");
    if (pairing && std::string_view(pairing)=="0") return;
    struct Setting {
        const char* name;
        std::optional<std::string> saved;
        explicit Setting(const char* key):name(key) {
            if (auto value=std::getenv(name)) saved=value;
        }
        void set(const char* value) const { setenv(name,value,1); }
        ~Setting() { if (saved) set(saved->c_str()); else unsetenv(name); }
    };
    Setting cache("LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB"),sym("LIBGDLA_PERIODIC_GW_CPU_TRANSPOSE");
    const Cell period{5,1,1};
    for (auto option:{"bad","1"}) {
        if (ranks==1 && std::string_view(option)=="1") continue;
        bool rejected=false;
        sym.set(rank ? "0" : option);
        PeriodicGW<> gw({{0,2}},{{0,2}},1);
        try { gw.set_parallel(MPI_COMM_WORLD,{{0,{}}},lattice,period); }
        catch (const std::exception&) { rejected=true; }
        if (!rejected) throw std::runtime_error("CPU transpose option not checked collectively");
    }
    auto field=[&](double scale,bool broken=false) {
        Native data;
        for (int r=rank;r<5;r+=ranks) {
            RI::Tensor<double> t({2,2});
            for (int i=0;i<2;++i) for (int j=0;j<2;++j)
                t.ptr()[i*2+j]=scale*(1+i+j+(i-j)*(r<=2 ? r : r-5));
            if (broken && r==1) t.ptr()[0]+=.25;
            data[0][{0,{r,0,0}}]=std::move(t);
        }
        return data;
    };
    Native c;
    for (int r=rank;r<5;r+=ranks) {
        RI::Tensor<double> t({2,2,2});
        for (int i=0;i<8;++i) t.ptr()[i]=(i+1)*(r==0 ? 32. : .25);
        c[0][{0,{r,0,0}}]=std::move(t);
    }
    PeriodicGW<> plain({{0,2}},{{0,2}},1),staged({{0,2}},{{0,2}},1),checked({{0,2}},{{0,2}},1);
    auto setup=[&](auto& gw,const char* budget,const char* transpose) {
        cache.set(budget); sym.set(transpose);
        gw.set_parallel(MPI_COMM_WORLD,{{0,{}}},lattice,period);
        gw.set_Cs(c,0);
    };
    setup(plain,"0","0"); setup(staged,"1","0"); setup(checked,"1","1");
    using Result=std::array<Native,2>;
    auto run=[&](auto& gw,int pass,Result& result) {
        gw.set_Ws(field(.125,pass==1),0);
        gw.set_Gs(field(.5,pass==2),0,"p");
        gw.set_Gs(field(-.25,pass==3),0,"m");
        panel_agreements=0;
        panel_sends=0;
        if (!gw.try_cal_Sigmas_pair("","",{"p","m"},result))
            throw std::runtime_error("CPU pair declined");
        int count=*panel_agreements;
        int sends=*panel_sends;
        panel_agreements.reset();
        panel_sends.reset();
        MPI_Allreduce(MPI_IN_PLACE,&sends,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
        return std::pair{count,sends};
    };
    auto compare=[](const Result& a,const Result& b) {
        for (int sign:{0,1}) {
            if (a[sign].size()!=b[sign].size()) throw std::runtime_error("CPU GW owner changed");
            for (auto& [atom,row]:a[sign]) {
                const auto& other=b[sign].at(atom);
                if (row.size()!=other.size()) throw std::runtime_error("CPU GW missing outputs");
                for (auto& [br,t]:row) {
                    const auto& x=other.at(br);
                    for (int i=0;i<4;++i) if (t.ptr()[i]!=x.ptr()[i])
                        throw std::runtime_error("Incorrect paired CPU GW tile");
                }
            }
        }
    };
    for (int pass=0;pass<5;++pass) {
        Result full,actual;
        const int before=run(plain,pass,full).first;
        const auto [after,staged_sends]=run(staged,pass,actual);
        compare(full,actual);
        if (!pass) {
            if (after>=before) throw std::runtime_error("No reduction in CPU GW agreements");
            if (!rank) std::cout<<"CPU paired agreements "<<before<<" -> "<<after<<std::endl;
        }
        const int sends=run(checked,pass,actual).second;
        // With asymmetric W or G both orientations still run. Only reuse
        // of remote operands across closures can remove these sends.
        if (ranks>1 && ranks<=5 && sends>=staged_sends)
            throw std::runtime_error("No reduction in paired CPU GW transfers");
        if (checked.restored_sigma_blocks()!=((pass==0 || pass==4) ? 2u : 0u))
            throw std::runtime_error("Incorrect paired CPU transpose dispatch");
        compare(full,actual);
    }
}

// Check term order exactly in interleave_order(). With a single OpenMP
// thread, compare each panel with the serial reference exactly. In an
// active team even a single-threaded BLAS can round a GEMM differently.
// Keep the local key set and shape fixed across runs, including zero tiles.
// Period 2x1x1 also exercises ranks with empty slices.
template<class T>
void schedule_invariance(int rank,int ranks,Cell period) {
    auto field=[&](int f){ return fixture<T>(f,rank,ranks,period,true); };
    std::vector<std::vector<T>> first;
    int bad=0,runs=0,team=1;
#ifdef _OPENMP
    team=omp_get_max_threads();
#endif
    std::vector<int> teams{1};
    if (team>1) teams.push_back(team);
    for (std::size_t panel : {1,2,7,32}) for (int nt : teams) {
#ifdef _OPENMP
        omp_set_num_threads(nt);
#endif
        PeriodicGW<T> gw(ao,aux,panel);
        gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        gw.set_Cs(field(0),.15,"c"); gw.set_Ws(field(1),.15,"w"); gw.set_Gs(field(2),.15,"g");
        gw.cal_Sigmas({"c","w","g"});
#ifdef _OPENMP
        omp_set_num_threads(team);
#endif
        // Compare locally so a move to a different owner cannot be hidden
        // by summing values. Empty vectors denote absent tiles on this rank.
        std::vector<std::vector<T>> all;
        std::vector<int> owners;
        std::size_t local=0;
        for (auto [a,p] : ao) for (auto [b,q] : ao)
            for (int x=-period[0]/2;x<(period[0]+1)/2;++x)
                for (int y=-period[1]/2;y<(period[1]+1)/2;++y) {
                    auto k=std::make_pair(b,Cell{x,y,0});
                    const bool present=gw.Sigmas.count(a) && gw.Sigmas.at(a).count(k);
                    owners.push_back(present);
                    auto& value=all.emplace_back();
                    if (!present) continue;
                    ++local;
                    const auto& t=gw.Sigmas.at(a).at(k);
                    if (t.shape.size()!=2 || t.shape[0]!=p || t.shape[1]!=q ||
                        !t.data || t.data->size()!=p*q) { bad=1; continue; }
                    value.assign(t.ptr(),t.ptr()+p*q);
                    for (const T& v : value) if (!std::isfinite(std::abs(v))) bad=1;
                }
        std::size_t actual=0;
        for (const auto& row : gw.Sigmas) actual+=row.second.size();
        if (local!=actual) bad=1; // Unexpected key outside the fixture.
        MPI_Allreduce(MPI_IN_PLACE,owners.data(),int(owners.size()),MPI_INT,MPI_SUM,MPI_COMM_WORLD);
        for (int n : owners) if (n>1) bad=1;
        if (!runs++) { first=std::move(all); continue; }
        for (std::size_t i=0;i<all.size();++i) {
            if (all[i].size()!=first[i].size()) { bad=1; continue; }
            for (std::size_t j=0;j<all[i].size();++j) {
                const T a=all[i][j], b=first[i][j];
                // A small absolute floor covers cancellation in this fixture.
                const double scale=std::max({1.,std::abs(a),std::abs(b)});
                const double tol=128*std::numeric_limits<double>::epsilon()*scale;
                if (nt==1 ? a!=b : std::abs(a-b)>tol) bad=1;
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"schedule ranks="<<ranks<<" period="<<period[0]<<"x"<<period[1]<<"x1 scalar_bytes="
                        <<sizeof(T)<<" threads="<<team<<" runs="<<runs<<" schedule_ok="<<!bad<<std::endl;
    if (bad) MPI_Abort(MPI_COMM_WORLD,6);
}

// Every exchange must respect the budget on both ranks and keep all terms.
void exchange_plan() {
    using namespace periodic_detail;
    const Cell period{8,2,1};
    Directory all;
    for (int a:{0,1}) for (int b:{0,1}) for (int x=0;x<8;++x) for (int y=0;y<2;++y)
        all.emplace(key(a,b,displacement({x,y,0},{},{},period)),(x+y)%2);
    std::vector<std::vector<Term>> walk(2);
    visit_loop3(Loop3Stage::Close22,all,all,all,all,all,{},period,
                [&](const Term& t) { walk[all.at(t.out)].push_back(t); });
    auto bind=[&](int) { return &all; };
    const std::array<std::size_t,3> words{4,3,1}; // X (both signs), W, C
    auto cost=[&](int i,const Key&) { return std::make_pair(words[i],std::size_t(i==0 ? 2 : 1)); };
    std::size_t last=0;
    for (std::size_t budget:{1000,130,60,1}) {
        auto streams=walk;
        const auto rounds=plan_exchanges(Loop3Stage::Close22,streams,64,budget,bind,cost);
        if (budget==1 ? rounds!=0 : rounds<=last) throw std::runtime_error("Wrong number of CPU exchanges");
        last=rounds;
        for (int r:{0,1}) {
            if (rounds<2 && streams[r].front().input!=walk[r].front().input)
                throw std::runtime_error("CPU exchange plan changed the walk");
            auto sorted=[](const std::vector<Term>& s) {
                std::multiset<std::array<Key,3>> terms;
                for (const auto& t:s) terms.insert(t.input);
                return terms;
            };
            if (sorted(streams[r])!=sorted(walk[r])) throw std::runtime_error("CPU exchange plan lost terms");
            if (!rounds) continue;
            EvenSplit split(streams[r].size(),rounds);
            for (std::size_t b=0,pos=0;b<rounds;++b) {
                std::set<std::pair<int,Key>> seen;
                std::size_t received=0;
                for (const auto end=split.advance();pos<end;++pos)
                    for (int i=0;i<3;++i) {
                        const auto& k=streams[r][pos].input[i];
                        if (all.at(k)!=r && seen.insert({i,k}).second) received+=words[i];
                    }
                if (received>budget) throw std::runtime_error("CPU exchange exceeds its budget");
            }
        }
    }
    // All remote X blocks fit in 128 words once W and C are resident.
    // The same budget needs more than one exchange without the cache.
    auto x_only=[&](int i) { return i==0 ? &all : nullptr; };
    auto streams=walk;
    if (plan_exchanges(Loop3Stage::Close22,streams,64,128,x_only,cost)!=1)
        throw std::runtime_error("Resident inputs consumed exchange budget");
}

// EvenSplit must reproduce floor(n*(b+1)/parts) even where n*(b+1) or the
// carry plus remainder overflows std::size_t. No allocation.
void even_split() {
    auto check=[](std::size_t n,std::size_t parts,std::size_t steps,auto reference) {
        periodic_detail::EvenSplit split(n,parts);
        for (std::size_t b=0;b<steps;++b) {
            const std::size_t from=split.end(),to=split.advance();
            if (to<from || to-from>n/parts+1 || to!=reference(b+1))
                throw std::runtime_error("EvenSplit boundary is wrong");
        }
        if (steps==parts && split.end()!=n) throw std::runtime_error("EvenSplit lost items");
    };
    for (std::size_t n=0;n<=40;++n) for (std::size_t parts=1;parts<=12;++parts)
        check(n,parts,parts,[&](std::size_t b){ return n*b/parts; });
    std::size_t cases=41*12;
#ifdef __SIZEOF_INT128__
    __extension__ typedef unsigned __int128 Wide;
    const std::size_t top=std::numeric_limits<std::size_t>::max();
    for (std::size_t n : {top,top-1,top/2+5,top/3})
        for (std::size_t parts : {std::size_t(3),std::size_t(7),std::size_t(1000),(std::size_t(1)<<40)+1}) {
            const std::size_t steps=std::min<std::size_t>(parts,4096);
            check(n,parts,steps,[&](std::size_t b){ return std::size_t(Wide(n)*b/parts); });
            ++cases;
        }
    for (std::size_t parts : {top,top-1,top/2+1})
        for (std::size_t n : {std::size_t(5),top/2,top-1,top}) {
            check(n,parts,4096,[&](std::size_t b){ return std::size_t(Wide(n)*b/parts); });
            ++cases;
        }
#endif
    std::cout<<"even_split cases="<<cases<<" ok"<<std::endl;
}

// interleave_outputs must deal terms round-robin over outputs in order of first
// appearance, keep each output's terms in order, and preserve the input vector's
// storage. Temporary indices and the lane directory allocate separately.
void interleave_order() {
    using periodic_detail::Term;
    using periodic_detail::Key;
    auto make=[](const std::vector<int>& outs) {
        std::vector<Term> terms;
        for (std::size_t i=0;i<outs.size();++i)
            terms.push_back(Term{{outs[i],0,0,0,0},{{{int(i),0,0,0,0},{},{}}}});
        return terms;
    };
    auto reference=[](const std::vector<Term>& terms) {
        std::vector<std::vector<Term>> lanes;
        std::vector<Key> seen;
        for (const auto& t : terms) {
            const auto it=std::find(seen.begin(),seen.end(),t.out);
            const auto lane=std::size_t(it-seen.begin());
            if (it==seen.end()) { seen.push_back(t.out); lanes.emplace_back(); }
            lanes[lane].push_back(t);
        }
        std::vector<Term> out;
        for (std::size_t round=0;out.size()<terms.size();++round)
            for (const auto& lane : lanes) if (round<lane.size()) out.push_back(lane[round]);
        return out;
    };
    auto same=[](const std::vector<Term>& a,const std::vector<Term>& b) {
        if (a.size()!=b.size()) return false;
        for (std::size_t i=0;i<a.size();++i) if (a[i].out!=b[i].out || a[i].input!=b[i].input) return false;
        return true;
    };
    auto check=[&](const std::vector<int>& outs) {
        auto terms=make(outs);
        const auto expected=reference(terms);
        const auto* data=terms.data();
        const auto capacity=terms.capacity();
        periodic_detail::interleave_outputs(terms);
        if (!same(terms,expected) || terms.data()!=data || terms.capacity()!=capacity)
            throw std::runtime_error("interleave_outputs order or allocation is wrong");
    };
    // Partner and translation components also distinguish output keys.
    {
        auto terms=make({5,5,5,5,5,5,5});
        for (int d=1;d<5;++d) terms[d+1].out[d]=1;
        for (auto& t : terms) { t.input[1]=t.out; t.input[2]=t.input[0]; }
        const auto expected=reference(terms);
        periodic_detail::interleave_outputs(terms);
        if (!same(terms,expected)) throw std::runtime_error("interleave_outputs lost a key component");
    }
    check({});
    check({7});
    check({2,2,2});
    // Outputs 5, 9 and 1 first appear in that order: 5 5 9 1 1 5 1 1 -> 5 9 1 5 1 5 1 1.
    {
        auto terms=make({5,5,9,1,1,5,1,1});
        periodic_detail::interleave_outputs(terms);
        const std::vector<std::pair<int,int>> want{{5,0},{9,2},{1,3},{5,1},{1,4},{5,5},{1,6},{1,7}};
        for (std::size_t i=0;i<want.size();++i)
            if (terms[i].out[0]!=want[i].first || terms[i].input[0][0]!=want[i].second)
                throw std::runtime_error("interleave_outputs order is wrong");
    }
    std::uint64_t state=12345;
    int cases=5;
    for (int trial=0;trial<500;++trial,++cases) {
        state=state*6364136223846793005ull+1442695040888963407ull;
        const std::size_t n=(state>>33)%200, outputs=1+(state>>17)%40;
        std::vector<int> outs(n);
        for (auto& o : outs) {
            state=state*6364136223846793005ull+1442695040888963407ull;
            o=int((state>>33)%outputs);
        }
        check(outs);
    }
    std::cout<<"interleave_outputs cases="<<cases<<" ok"<<std::endl;
}

void row_placement() {
    using namespace periodic_detail;
#if DDLA_HAS_GPU
    const Key local{3,7,0,0,0}, remote{7,8,0,0,0}, unused{8,3,0,0,0};
    const Directory fields{{local,0},{remote,1},{unused,1}};
    const std::map<int,std::set<Key>> recv{{1,{remote}}};
    auto words=[&](const Key& k) { return k==local ? 5u : 13u; };
    if (!gw_field_fits(fields,recv,0,18,words) || gw_field_fits(fields,recv,0,17,words)
        || gw_field_fits(fields,recv,2,12,words))
        throw std::runtime_error("Incorrect GW owner plus halo slice budget");
#endif
    std::set<Key> keys;
    for (int a : {3, 7, 8, 11, 15})
        for (int b : {3, 7, 8, 11, 15})
            for (int t = 0; t < 64; ++t) keys.insert(Key{a,b,t,0,0});
    const auto uniform = [](const Key&) { return 1u; };
    const auto owners = place_gw_rows(keys, 16, uniform);
    std::array<std::set<int>,16> rows;
    std::array<int,16> loads{};
    for (const auto& k : keys) {
        int rank = owners.at(k);
        rows.at(rank).insert(k[0]);
        ++loads.at(rank);
    }
    for (int r=0; r<16; ++r)
        if (rows[r].size()!=1 || loads[r]!=(r<4 ? 80 : (r-4)%3==2 ? 106 : 107))
            throw std::runtime_error("Unexpected GW row ownership or remainder");
    // Each owner gets consecutive whole blocks, even across a B boundary.
    if (owners.at({3,3,63,0,0})!=0 || owners.at({3,7,15,0,0})!=0 ||
        owners.at({3,7,16,0,0})!=1 || owners.at({3,7,63,0,0})!=1)
        throw std::runtime_error("Unexpected split across partner atoms");
    Basis orbitals, auxiliary;
    for (int a : {3, 7, 8, 11, 15}) {
        orbitals[a]=22;
        auxiliary[a]=a<8 ? 426 : 421;
    }
    auto automatic = [&](int np,Cell period,std::size_t ng,std::size_t nw,bool expect_rows) {
        auto bytes=[&](const Key& k) { return sizeof(std::complex<double>)*orbitals.at(k[0])*orbitals.at(k[1]); };
        const auto grid=place_3d(keys,np,bytes);
        auto selected=grid;
        const bool row=select_gw_rows<std::complex<double>>(keys,selected,np,period,orbitals,auxiliary,ng,nw);
        if (row!=expect_rows || selected!=(row ? owners : grid))
            throw std::runtime_error("Incorrect automatic GW placement");
    };
    const auto n=keys.size();
    automatic(16,{64,1,1},n,n,true);
    automatic(4,{64,1,1},n,n,false);
    automatic(16,{64,1,1},n-1,n,false);
    automatic(16,{64,1,1},n,n-1,false);
    automatic(16,{65,1,1},n,n,false);
    automatic(16,{INT_MAX,INT_MAX,INT_MAX},n,n,false);
    // The automatic policy can admit a remainder only when the saved
    // traffic pays for the extra work and all devices have room.
    Directory coefficients;
    for (const auto& k : keys) if (k[2] < 26) coefficients.emplace(k,0);
    auto budgeted = [&](int np, std::size_t free, bool expect) {
        const GwRowBudget budget{free,256,coefficients};
        // Use the same byte scale for both owners and the grid cost.
        auto bytes = [&](const Key& k) { return sizeof(std::complex<double>)*orbitals.at(k[0])*orbitals.at(k[1]); };
        const auto grid = place_3d(keys,np,bytes);
        auto selected = grid;
        const bool row = select_gw_rows<std::complex<double>>(keys,selected,np,{64,1,1},
                                      orbitals,auxiliary,n,n,&budget);
        if (row!=expect || selected!=(row ? place_gw_rows(keys,np,bytes,true) : grid))
            throw std::runtime_error("Incorrect memory-aware GW placement");
    };
    constexpr std::size_t plentiful = std::size_t(16)<<30;
    // Four ranks own a private row each plus one quarter of the last
    // row. Both signs together must fit for every individual X/H row.
    budgeted(4,plentiful,true);
    constexpr std::size_t gib=std::size_t(1)<<30;
    budgeted(4,13*gib,false);
    budgeted(4,gw_row_capacity(13*gib,plentiful,gib),true);
    if (gw_row_capacity(0,plentiful,gib) || gw_row_capacity(15*gib,plentiful,2*gib)!=plentiful)
        throw std::runtime_error("Invalid GW capacity with resident W");
    budgeted(4,std::size_t(8)<<30,false);
    // Three ranks: three private rows, then two rows striped over all.
    budgeted(3,plentiful,true);
    // Waves for 3, 4 and 8 ranks: every rank owns the same number of blocks
    // and one row per wave. Sixteen ranks keep groups of 4, 3, 3, 3 and 3.
    auto check_waves=[&](int np,int expect) {
        const auto owners=place_gw_rows(keys,np,uniform,true);
        const auto waves=gw_row_waves(owners);
        std::vector<int> loads(np);
        std::map<std::pair<int,int>,int> per_wave;
        for (const auto& [k,r]:owners) {
            ++loads.at(r);
            ++per_wave[{r,waves.at(k[0])}];
        }
        std::map<std::pair<int,int>,std::set<int>> rows_in_wave;
        for (const auto& [k,r]:owners) rows_in_wave[{r,waves.at(k[0])}].insert(k[0]);
        for (const auto& [rw,rows]:rows_in_wave)
            if (rows.size()!=1) throw std::runtime_error("Two GW rows on a rank in one wave");
        if (gw_wave_count(owners)!=expect || (expect>1 &&
            *std::max_element(loads.begin(),loads.end())-*std::min_element(loads.begin(),loads.end())>expect))
            throw std::runtime_error("Unbalanced GW row waves");
    };
    check_waves(3,3);
    check_waves(4,2);
    check_waves(8,2);
    check_waves(16,1);
    {
        const auto eight=place_gw_rows(keys,8,uniform,true);
        for (const auto& [k,r]:eight) {
            const int row=k[0]==3 ? 0 : k[0]==7 ? 1 : k[0]==8 ? 2 : k[0]==11 ? 3 : 4;
            const int j=(k[1]==3 ? 0 : k[1]==7 ? 1 : k[1]==8 ? 2 : k[1]==11 ? 3 : 4)*64+k[2];
            if (r!=(row<4 ? 2*row+j%2 : j%8))
                throw std::runtime_error("Unexpected eight-rank GW waves");
        }
        if (place_gw_rows(keys,16,uniform,true)!=place_gw_rows(keys,16,uniform))
            throw std::runtime_error("Sixteen ranks should keep GW row groups");
    }
    const auto split=place_gw_rows(keys,4,uniform,true);
    const std::array<int,4> primary{3,7,8,11};
    std::array<int,4> extra{};
    for (const auto& [k,r]:split) {
        if (k[0]==15) {
            if (r!=k[2]%4) throw std::runtime_error("Incorrect shared GW row stripe");
            ++extra.at(r);
        } else if (k[0]!=primary.at(r))
            throw std::runtime_error("Split a private GW row");
    }
    if (extra!=std::array<int,4>{80,80,80,80})
        throw std::runtime_error("Uneven GW remainder");
    if (place_gw_rows(keys,4,uniform)!=place_3d(keys,4,uniform))
        throw std::runtime_error("Unbudgeted shared GW row");
    budgeted(8,plentiful,true);
    budgeted(8,std::size_t(8)<<30,false);
    budgeted(8,0,false);
    budgeted(9,plentiful,false); // Insufficient reduction after load penalty.
    budgeted(12,plentiful,true);
    budgeted(12,0,false);
    for (int t=0; t<26; ++t) coefficients.erase({3,7,t,0,0});
    budgeted(8,plentiful,false);
    budgeted(4,plentiful,false);
    automatic(8,{64,1,1},n,n,false); // Existing unbudgeted placement stays guarded.
    auxiliary.at(3)=512;
    automatic(16,{64,1,1},n,n,false); // A single row exceeds the paired budget.
    for (auto& item : auxiliary) item.second=8;
    automatic(16,{64,1,1},n,n,false); // The full intermediate already fits.
    const auto skew = [](const Key& k) { return k[0]==15 ? 100u : 1u; };
    if (place_gw_rows(keys, 16, skew) != place_3d(keys, 16, skew) ||
        place_gw_rows(keys, 3, uniform) != place_3d(keys, 3, uniform))
        throw std::runtime_error("Expected GW row fallback");
    std::set<Key> tiny{*keys.begin()};
    if (place_gw_rows(tiny, 4, uniform)!=place_3d(tiny, 4, uniform))
        throw std::runtime_error("Expected fallback for a short row");

    // The three irreducible rows need 11,10,11 ranks. Giving the shorter
    // middle row a spare rank would force only Sigma back to 3D.
    std::set<Key> mask, full;
    for (int a : {3, 7, 15}) for (int j = 0; j < 1080; ++j) {
        Key k{a, 3, j, 0, 0};
        full.insert(k);
        if (j < (a == 7 ? 320 : 630)) mask.insert(k);
    }
    const auto groups = gw_sector_groups(mask, 32, uniform);
    if (groups != GwRowGroups{{3,11},{7,10},{15,11}} ||
        place_gw_rows(mask,32,uniform) != place_3d(mask,32,uniform))
        throw std::runtime_error("Unexpected sector remainder");
    for (const auto* field : {&mask, &full}) {
        const auto placed = place_periodic(*field,32,Placement::GwRows,uniform,groups);
        std::array<int,32> loads{};
        for (const auto& [k,r] : placed) {
            if (k[0] != (r < 11 ? 3 : r < 21 ? 7 : 15))
                throw std::runtime_error("Sector and intermediate rows separated");
            ++loads.at(r);
        }
        if (placed.size() != field->size() ||
            32 * *std::max_element(loads.begin(),loads.end()) > 1.25 * field->size())
            throw std::runtime_error("Sector groups exceeded the owned block budget");
    }
    if (!gw_sector_groups(full,32,uniform).empty() || !gw_sector_groups(mask,30,uniform).empty() ||
        !gw_sector_groups(mask,32,skew).empty() ||
        place_gw_rows(full,32,skew,false,groups) != place_3d(full,32,skew) ||
        place_gw_rows(keys,32,uniform,false,groups) != place_gw_rows(keys,32,uniform))
        throw std::runtime_error("Unexpected sector fallback or changed unrelated support");
    // Two unequal atoms: one pair per rank is 13% out of balance. A device
    // accepts that, the host balances bytes. Two equal pairs of atoms fit both.
    std::vector<Key> two,four;
    for (int a=0;a<4;++a) for (int b=0;b<4;++b) for (int x=0;x<64;++x) {
        if (a<2 && b<2) two.push_back({a,b,x,0,0});
        four.push_back({a,b,x,0,0});
    }
    auto pairs=[](const Key& k) { return std::size_t(k[0]%2 ? 22 : 25)*(k[1]%2 ? 22 : 25); };
    const auto grid=place_periodic(two,4,Placement::AtomGrid,pairs);
    if (grid.at({0,0,0,0,0})!=grid.at({0,0,63,0,0}) ||
        place_periodic(two,4,Placement::HostGrid,pairs)!=place(two,4,pairs) ||
        place_periodic(four,4,Placement::HostGrid,pairs)!=place_3d(four,4,pairs))
        throw std::runtime_error("Unexpected host grid");

    // 3-atom / 4-rank MoS2-like non-uniform basis (Mo=27/183, S=25/179):
    // allow_remainder=true must select balanced 2-wave placement instead of
    // skewed (2,1,1) or 3D fallback.
    {
        const Basis mos2_ao{{0,27},{1,25},{2,25}}, mos2_aux{{0,183},{1,179},{2,179}};
        const Cell mos2_period{6,6,1};
        std::set<Key> mos2_keys;
        Directory mos2_c;
        for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            for (int x=-3;x<3;++x) for (int y=-3;y<3;++y) {
                const Key k{a,b,x,y,0};
                mos2_keys.insert(k);
                mos2_c.emplace(k,0);
            }
        auto mos2_bytes=[&](const Key& k) {
            return sizeof(double)*mos2_ao.at(k[0])*mos2_ao.at(k[1]);
        };
        const auto waves=place_gw_rows(mos2_keys,4,mos2_bytes,true);
        const auto grid3d=place_3d(mos2_keys,4,mos2_bytes);
        if (waves==grid3d || gw_wave_count(waves)!=2)
            throw std::runtime_error("3-atom/4-rank MoS2 did not select 2-wave row placement");
        std::array<double,4> rbytes{};
        double tot_bytes=0;
        for (const auto& [k,r]:waves) {
            if (k[0]==0 && (r<0 || r>1)) throw std::runtime_error("Mo row not on ranks 0..1");
            if (k[0]==1 && (r<2 || r>3)) throw std::runtime_error("S1 row not on ranks 2..3");
            const double w=double(mos2_bytes(k));
            rbytes[std::size_t(r)]+=w;
            tot_bytes+=w;
        }
        if (*std::max_element(rbytes.begin(),rbytes.end())*4. > 1.05*tot_bytes)
            throw std::runtime_error("3-atom/4-rank MoS2 wave placement is unbalanced");
        // Budgeted auto selection for 3-atom MoS2 on 4 ranks (12x12x1 exceeds 2 GiB total X).
        const Cell dense_period{12,12,1};
        std::set<Key> dense_keys;
        Directory dense_c;
        for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            for (int x=-6;x<6;++x) for (int y=-6;y<6;++y) {
                const Key k{a,b,x,y,0};
                dense_keys.insert(k);
                if (x>=-2 && x<=2 && y>=-2 && y<=2) dense_c.emplace(k,0);
            }
        auto dense_grid=place_3d(dense_keys,4,mos2_bytes);
        const GwRowBudget budget{std::size_t(16)<<30,256,dense_c};
        if (!select_gw_rows<double>(dense_keys,dense_grid,4,dense_period,mos2_ao,mos2_aux,
                                    dense_keys.size(),dense_keys.size(),&budget) ||
            gw_wave_count(dense_grid)!=2)
            throw std::runtime_error("Budgeted 3-atom/4-rank MoS2 auto selection missed row waves");
    }
}

void close22_schedule() {
    using namespace periodic_detail;
    Store<double> c,w,x;
    const std::array<const Store<double>*,5> data{&c,&w,nullptr,&x,nullptr};
    const periodic_detail::Basis basis{{0,1}};
    std::vector<Term> terms;
    for (int output=0;output<8;++output) {
        const Key out{0,0,output,0,0};
        w.owner[out]=1;
        for (int k=0;k<4;++k) {
            const Key in{0,0,output,k,0};
            c.owner[in]=x.owner[in]=0;
            terms.push_back({out,{in,out,in}});
        }
    }
    // Eight terms per slice. A turn of four leaves two independent
    // outputs per slice, a turn of two leaves four, and singles leave eight.
    // Three threads need four steps for four pairs but three for eight singles.
    for (int team : {2,3,4,7}) {
        auto actual=terms;
        OutputLanes lanes(actual);
        const auto chunk=close22_chunk(actual,lanes,data,basis,basis,0,4,team);
        const std::size_t want=team==2 ? 4 : team==4 ? 2 : 1;
        if (chunk!=want) throw std::runtime_error("Incorrect Close22 group width");
        lanes.apply(actual,chunk);
        for (std::size_t i=0;i<actual.size();++i) {
            const auto& expected=terms[(i/chunk%8)*4+(i/(8*chunk))*chunk+i%chunk];
            if (actual[i].out!=expected.out || actual[i].input!=expected.input)
                throw std::runtime_error("Incorrect grouped Close22 order");
        }
    }
    // With two outputs and seven threads no schedule can split either
    // panel. Walk order receives two remote W blocks, all widths need four.
    {
        std::vector<Term> two;
        for (int output=0;output<2;++output) {
            const Key out{0,0,output,0,0};
            w.owner[out]=1;
            for (int k=0;k<32;++k) {
                const Key in{0,0,output,k,0};
                c.owner[in]=x.owner[in]=0;
                two.push_back({out,{in,out,in}});
            }
        }
        OutputLanes lanes(two);
        if (close22_chunk(two,lanes,data,basis,basis,0,2,7)!=close22_walk_order)
            throw std::runtime_error("Close22 retransmitted W without gaining parallelism");
        // With two threads, both round-robin panels can instead run in parallel.
        if (close22_chunk(two,lanes,data,basis,basis,0,2,2)!=1)
            throw std::runtime_error("Close22 sacrificed eligible panels");
    }
    // All remote C terms of one turn can share a large tile. A W-only
    // estimate would still pick four and retransmit C across batches.
    for (auto& t : terms) {
        t.input[2]={0,0,0,t.input[0][3],0};
        c.owner[t.input[2]]=1;
    }
    const periodic_detail::Basis large{{0,8}};
    if (close22_chunk(terms,OutputLanes(terms),data,large,basis,0,4,2)!=1)
        throw std::runtime_error("Close22 ignored remote C reuse");
    // Two signs double remote X cost only. With aux=5 and AO=2 a W
    // costs 25 elements and X costs 20. Share each X across all eight outputs.
    for (auto& t : terms) {
        t.input[0]=t.input[2];
        c.owner[t.input[2]]=0;
        x.owner[t.input[0]]=1;
    }
    const periodic_detail::Basis ao2{{0,2}},aux5{{0,5}};
    if (close22_chunk(terms,OutputLanes(terms),data,ao2,aux5,0,4,2)!=4 ||
        close22_chunk(terms,OutputLanes(terms),data,ao2,aux5,0,4,2,true)!=2)
        throw std::runtime_error("Close22 ignored the second signed X");
}

// The same storage can serve a new shape, but never two live receives.
void receive_pool() {
    using Tile=RI::Tensor<double>;
    periodic_detail::ReceivePool<double> pool;
    Tile first({2,3},pool.acquire(6));
    std::fill_n(first.ptr(),6,std::numeric_limits<double>::quiet_NaN());
    std::weak_ptr<std::valarray<double>> previous=first.data;
    pool.release(std::move(first.data));
    Tile a({3,2},pool.acquire(6)), b({1,6},pool.acquire(6));
    if (previous.lock()!=a.data || a.ptr()==b.ptr() || a.shape[0]!=3 || a.shape[1]!=2)
        throw std::runtime_error("Incorrect receive pool reuse or alias");
    double x[]={1,2,3,4,5,6}, y[]={7,8,9,10,11,12};
    MPI_Request req[4];
    MPI_Irecv(a.ptr(),6,MPI_DOUBLE,0,0,MPI_COMM_SELF,&req[0]);
    MPI_Irecv(b.ptr(),6,MPI_DOUBLE,0,0,MPI_COMM_SELF,&req[1]);
    MPI_Isend(x,6,MPI_DOUBLE,0,0,MPI_COMM_SELF,&req[2]);
    MPI_Isend(y,6,MPI_DOUBLE,0,0,MPI_COMM_SELF,&req[3]);
    MPI_Waitall(4,req,MPI_STATUSES_IGNORE);
    if (!std::equal(x,x+6,a.ptr()) || !std::equal(y,y+6,b.ptr()))
        throw std::runtime_error("Incorrect receive pool overwrite");
    pool.release(std::move(a.data));
    pool.release(std::move(b.data));
    // Many disjoint size classes must stay bounded even during checkout.
    for (std::size_t n=1;n<=12;++n) {
        auto buffer=pool.acquire(n);
        if (pool.live_elements()>24) throw std::runtime_error("Receive pool exceeded budget");
        pool.release(std::move(buffer));
    }
    if (!previous.expired()) throw std::runtime_error("Idle receive was never evicted");
}

void wrapped_attachment(int rank,int ranks,bool gpu) {
    // A=0,B=1,I=1,J=0. Only term 22 has a stored Green block.
    PeriodicGW<> gw({{0,1},{1,1}},{{0,1},{1,1}},2);
    gw.use_gpu(gpu);
    gw.set_parallel(MPI_COMM_WORLD,{{0,{}},{1,{.5,.5,.5}}},lattice,{8,8,8});
    Native c,w,g;
    auto add=[](Native& map,int a,int b,Cell r,RI::Shape_Vector dims,double value) {
        RI::Tensor<double> t(dims); t.ptr()[0]=value; map[a][{b,r}]=std::move(t);
    };
    if (rank==0) add(c,0,1,{3,-3,2},{1,1,1},2);
    if (rank==1%ranks) add(c,1,0,{3,5,-3},{1,1,1},7);
    if (rank==2%ranks) add(w,0,1,{2,-2,3},{1,1},5);
    if (rank==3%ranks) add(g,1,0,{2,-2,-2},{1,1},3);
    gw.set_Cs(c,0);gw.set_Ws(w,0);gw.set_Gs(g,0);gw.cal_Sigmas();
    double target=0,other=0;
    int blocks=0;
    for (auto& [a,row]:gw.Sigmas) for(auto& [br,t]:row) {
        if (a==0 && br.first==1 && br.second==Cell{2,-2,3}) {target+=t.ptr()[0];++blocks;}
        else other+=std::abs(t.ptr()[0]);
    }
    MPI_Allreduce(MPI_IN_PLACE,&target,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&other,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&blocks,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
    if (!rank) std::cout<<"wrapped ranks="<<ranks<<" mesh=8x8x8 sigma="<<target<<" off_target="<<other<<std::endl;
    if (target!=210 || other!=0 || blocks!=1) MPI_Abort(MPI_COMM_WORLD,4);
}

void mesh8(int rank,int ranks,bool gpu) {
    // On-site C=2. All four attachments give 4 W(R)G(R) in the same output.
    PeriodicGW<> gw({{5,1}},{{5,1}});
    gw.use_gpu(gpu);
    gw.set_parallel(MPI_COMM_WORLD,{{5,{0,0,0}}},lattice,{8,8,8});
    Native c,w,g;
    if (!rank) { RI::Tensor<double> t({1,1,1}); t.ptr()[0]=2; c[5][{5,{0,0,0}}]=t; }
    for (int i=rank;i<512;i+=ranks) {
        Cell r{i/64,i/8%8,i%8};
        RI::Tensor<double> a({1,1}),b({1,1});
        a.ptr()[0]=i+1; b.ptr()[0]=1+(i%3);
        w[5][{5,r}]=a; g[5][{5,r}]=b;
    }
    gw.set_Cs(c,0); gw.set_Gs(g,0); gw.set_Ws(w,0);
    gw.cal_Sigmas();
    int count=0;
    double err=0;
    for(const auto& [a,row]:gw.Sigmas) for(const auto& [br,t]:row) {
        const auto& r=br.second;
        const int i=((r[0]+8)%8)*64+((r[1]+8)%8)*8+(r[2]+8)%8;
        err=std::max(err,std::abs(t.ptr()[0]-16.*(i+1)*(1+i%3)));
        ++count;
    }
    unsigned long long bytes=gw.local_input_bytes(),hi=bytes,total=bytes;
    MPI_Allreduce(MPI_IN_PLACE,&count,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&err,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&hi,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&total,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    if (!rank) std::cout<<"analytic ranks="<<ranks<<" mesh=8x8x8 outputs="<<count<<" max_abs="<<err
                        <<" input_total="<<total<<" input_max_rank="<<hi<<std::endl;
    if (count!=512 || err!=0 || total!=8200 || hi>8+16*((512+ranks-1)/ranks)) MPI_Abort(MPI_COMM_WORLD,3);
}
#if DDLA_HAS_GPU
void spin_halo_lifetime() {
    using periodic_detail::gw_release_w;
    if (gw_release_w(true,true,true,false,false) ||
        gw_release_w(true,false,false,false,false) ||
        !gw_release_w(false,false,true,false,false) ||
        !gw_release_w(true,true,false,false,false) ||
        !gw_release_w(true,true,true,true,false) ||
        !gw_release_w(true,true,true,false,true))
        throw std::runtime_error("Incorrect screened halo release policy");
}

void resident_slice_budget() {
    {
        using namespace periodic_detail;
        const std::size_t unit=gw_slice_bytes;
        if (!gw_halo_fits(100,100,4*unit,16*unit) ||
            gw_halo_fits(101,100,4*unit,16*unit) ||
            gw_halo_fits(100,100,4*unit-1,12*unit) ||
            gw_halo_fits(100,100,4*unit,20*unit))
            throw std::runtime_error("Incorrect screened halo budget");
    }
    using namespace periodic_detail;
    struct Part { Directory keys; };
    std::vector<Part> parts;
    merge_gw_slices(parts,10,nullptr);
    // Exact fit, an oversized tile, two smaller runs and a partial tail.
    const unsigned long long peak[]{6,4,11,2,3,6,3,2};
    const int expected[]{0,0,1,2,2,3,3,4};
    for (int i=0;i<8;++i) {
        parts.emplace_back();
        parts.back().keys.emplace(key(3,8,{i,0,0}),i%2);
    }
    merge_gw_slices(parts,10,peak);
    if (parts.size()!=5) throw std::runtime_error("Incorrect resident slice count");
    int count=0;
    for (int i=0;i<5;++i)
        for (const auto& [k,r]:parts[i].keys) {
            if (expected[k[2]]!=i || r!=k[2]%2)
                throw std::runtime_error("Incorrect resident slice or owner");
            ++count;
        }
    if (count!=8) throw std::runtime_error("Lost resident slice key");
}

void reduced_close22_schedule() {
    using periodic_detail::gw_finish_slices;
    if (!gw_finish_slices(true,false,1) || !gw_finish_slices(false,true,2) ||
        gw_finish_slices(false,false,2) || gw_finish_slices(false,true,0) ||
        gw_finish_slices(false,true,1))
        throw std::runtime_error("Invalid paired X lifetime");
    using namespace periodic_detail;
    const Cell period{32,1,1};
    const periodic_detail::Basis sizes{{0,2},{1,2}};
    Directory w,x,c,sector;
    for (int a:{0,1}) for (int b:{0,1}) {
        c[key(a,b,{})]=0;
        for (int i=-16;i<16;++i) {
            const auto k=key(a,b,{i,0,0});
            w[k]=0;
            if (a==0) {
                x[k]=0;
                if (i<8) sector[k]=i<4 ? 0 : 1;
            }
        }
    }
    Directory rows;
    for (const auto& [k,r]:w) rows.emplace(k,k[0]);
    if (!gw_reverse_rows(rows,rows,c,w,2,period,2) ||
        gw_reverse_rows(sector,sector,c,w,2,period,2) ||
        gw_reverse_rows(rows,rows,Directory{},w,2,period,2))
        throw std::runtime_error("Incorrect reversed Close12 selection");
    // 2 atoms split into 4 (a,b) quadrants (as in 6x6x6 BN/MgO on 4 ranks):
    // off-diagonal ranks hold one atom and one column, yet Close12 reads
    // the transposed quadrant from a peer.
    Directory quadrants;
    for (const auto& [k,r]:w) quadrants.emplace(k,2*k[0]+k[1]);
    if (!gw_reverse_rows(quadrants,quadrants,c,w,2,period,4))
        throw std::runtime_error("Missed reversed Close12 on 2x2 atom quadrants");
    // More atoms than ranks with sparse C (as in a 72-atom supercell on 4 ranks).
    Directory many_w,many_c,many_sigma,single,missing_atom_c;
    const Cell unit{1,1,1};
    for (int a=0;a<8;++a) {
        many_c.emplace(key(a,(a+1)%8,{0,0,0}),a/2);
        if (a!=7) missing_atom_c.emplace(key(a,(a+1)%8,{0,0,0}),a/2);
        for (int b=0;b<8;++b) {
            const auto k=key(a,b,{0,0,0});
            many_w.emplace(k,a/2);
            many_sigma.emplace(k,a/2);
            single.emplace(k,0);
        }
    }
    if (!gw_reverse_rows(many_sigma,many_sigma,many_c,many_w,8,unit,4) ||
        gw_reverse_rows(many_sigma,many_sigma,missing_atom_c,many_w,8,unit,4) ||
        gw_reverse_rows(single,single,many_c,many_w,8,unit,1))
        throw std::runtime_error("Incorrect reversed Close12 for atoms>ranks, sparse C or np=1");
    if (!interleave_close22(rows).empty())
        throw std::runtime_error("Single-rank rows need no extra Close22 return");
    Directory split;
    for (const auto& [k,r]:rows) split.emplace(k,3*r+(k[1]*32+k[2]+16)/22);
    const auto rotated=interleave_close22(split);
    if (rotated.size()!=split.size())
        throw std::runtime_error("Interleaving lost a Close22 output");
    int column[2][2][3]{};
    for (const auto& [k,r]:rotated) {
        if (!split.count(k) || r/3!=k[0])
            throw std::runtime_error("Interleaving crossed an X row");
        ++column[k[0]][k[1]][r%3];
    }
    for (const auto& row:column) for (const auto& col:row)
        for (int n:col) if (n<10 || n>11)
            throw std::runtime_error("Unbalanced translations in a Close22 column");
    auto mixed=rows;
    mixed.begin()->second=1;
    if (gw_reverse_rows(rows,mixed,c,w,2,period,2) ||
        gw_reverse_rows(mixed,mixed,c,w,2,period,2))
        throw std::runtime_error("Reversed Close12 needs matching disjoint rows");
    auto check=[&](const periodic_detail::Basis& ao,int expected) {
        const auto plan=close22_layout(sector,c,w,x,ao,sizes,period,2,true);
        int count[2]{};
        for (const auto& [k,r]:plan) {
            if (!sector.count(k) || r<0 || r>1) throw std::runtime_error("Invalid Close22 route");
            ++count[r];
        }
        if (count[0]!=expected || count[1]!=48-expected)
            throw std::runtime_error("Unbalanced reduced Close22");
    };
    check(sizes,24);
    if (!close22_layout(sector,c,w,x,sizes,sizes,period,2,false).empty())
        throw std::runtime_error("Unpaired reduced grid should retain its owners");
    // Same total GEMM work, but twice as many small tiles on rank 1.
    sector.clear();
    for (const auto& [k,r]:x)
        if (k[1] || k[2]<0) sector[k]=k[1];
    check({{0,4},{1,2}},21);
    x.erase(x.begin());
    if (!close22_layout(sector,c,w,x,sizes,sizes,period,2,true).empty())
        throw std::runtime_error("Close22 moved a tile on an incomplete X row");
}
#endif

void check_gw_cost() {
    using namespace periodic_detail::gw_placement;
    // The result is indexed by bundle. Check the direction as well as cost.
    if (assignment({{8,0,9},{9,7,0},{0,6,8}})!=std::vector<int>{2,0,1} ||
        !assignment({}).empty())
        throw std::runtime_error("Incorrect GW rank permutation");
    BundleCost model(2,{4,8});
    model.consume(false,0,0);
    model.consume(false,1,1);
    model.consume(true,0,1);
    model.consume(true,1,0);
    if (model.match()!=std::vector<int>{1,0})
        throw std::runtime_error("Failed to co-locate shared input blocks");
    for (int n=1;n<=6;++n) {
        std::vector<std::vector<double>> matrix(n,std::vector<double>(n));
        std::vector<int> perm(n);
        std::iota(perm.begin(),perm.end(),0);
        for (int a=0;a<n;++a) for (int b=0;b<n;++b)
            matrix[a][b]=(a*a+3*b+2*a*b)%7;
        const auto result=assignment(matrix);
        auto order=result;
        std::sort(order.begin(),order.end());
        if (order!=perm || assignment(matrix)!=result)
            throw std::runtime_error("Invalid or unstable GW assignment");
        auto score=[&](const auto& v) {
            double sum=0;
            for (int b=0;b<n;++b) sum+=matrix[v[b]][b];
            return sum;
        };
        do {
            if (score(perm)<score(result)) throw std::runtime_error("Nonoptimal GW assignment");
        } while (std::next_permutation(perm.begin(),perm.end()));
    }
    using namespace periodic_detail;
    const Basis one{{0,1}};
    const Directory here{{Key{},0}},there{{Key{},1}};
    // One scalar per field, all three intermediates on rank 0, inputs
    // and output on rank 1. Each input crosses only once, despite reuse.
    for (bool pair:{false,true}) {
        const auto cost=gw_cost<double>(Placement::ByBytes,2,{1,0,0,0},one,one,{1,1,1},pair,
                                        there,there,there,here,here,here,there);
        const int signs=pair ? 2 : 1;
        const auto& a=cost.ranks[0];
        const auto& b=cost.ranks[1];
        if (a.flops!=2*(3*signs+1) || b.flops!=14*signs || cost.critical_seconds!=b.flops ||
            a.sent!=24*signs || b.sent!=8*(2+signs) || a.received!=b.sent || b.received!=a.sent ||
            a.local!=a.sent || b.remote!=a.sent || cost.peak_intermediate_bytes!=a.sent)
            throw std::runtime_error("Incorrect GW graph cost");
    }
}

// Reflection exchanges the two cells r and -r and flips the odd AO.
// An on-site diagonal C gives sigma(r) = 4 W(r) G(r) for all four attachments.
template<class T>
void gw_stars(int rank,int ranks,bool gpu) {
    using Native=typename PeriodicGW<T>::Native;
    constexpr bool spin=!std::is_same_v<T,double>;
    constexpr int n=64;
    PeriodicGW<T> gw({{0,2}},{{0,1}},256);
    gw.use_gpu(gpu);
    gw.set_parallel(MPI_COMM_WORLD,{{0,{0,0,0}}},lattice,{n,1,1});
    Native c,w,g,minus;
    if (!rank) {
        RI::Tensor<T> t({1,2,2});
        t.ptr()[0]=t.ptr()[3]=1;
        t.ptr()[1]=t.ptr()[2]=0;
        c[0][{0,{0,0,0}}]=t;
    }
    typename PeriodicGW<T>::XStars stars;
    const int aux=stars.add_axis(1,[](int,int){if constexpr (spin) return T(0,1); else return 1.;});
    const int ao=stars.add_axis(2,[](int i,int j){return i!=j ? 0. : (i ? -1. : 1.);});
    periodic_detail::OutputSectors::Map all;
    auto value=[](int r,int i) {
        T z=i==0 ? 1. : i==3 ? 2. : r==-n/2 ? 0. : (i==1 ? r : -r);
        if constexpr (spin) {
            z*=T(1,2);
            if (r>0) z=T(0,1)*std::conj(z);
        }
        return z;
    };
    for (int r=-n/2;r<n/2;++r) {
        all[{0,0}].insert({r,0,0});
        if (r>0) stars.add_image({0,0,r,0,0},{0,0,-r,0,0},aux,ao,ao,spin);
        if ((r+n/2)%ranks!=rank) continue;
        RI::Tensor<T> a({1,1}),b({2,2}),d({2,2});
        a.ptr()[0]=1;
        for (int i=0;i<4;++i) {
            b.ptr()[i]=value(r,i);
            d.ptr()[i]=-2.*b.ptr()[i];
        }
        w[0][{0,{r,0,0}}]=a; g[0][{0,{r,0,0}}]=b; minus[0][{0,{r,0,0}}]=d;
    }
    gw.set_Cs(c,0); gw.set_Ws(w,0); gw.set_Gs(g,0); gw.set_Gs(minus,0,"minus");
    gw.set_symmetry(true,all);
    gw.set_x_stars(std::move(stars));
    auto check=[&](const Native& out,double scale,int expected=-1) {
        int count=0;
        for (const auto& [a,row]:out) for (const auto& [br,t]:row) {
            ++count;
            for (int i=0;i<4;++i)
                if (t.ptr()[i]!=scale*value(br.second[0],i)) MPI_Abort(MPI_COMM_WORLD,7);
        }
        MPI_Allreduce(MPI_IN_PLACE,&count,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
        if (count!=(expected<0?n:expected)) MPI_Abort(MPI_COMM_WORLD,7);
    };
    gw.cal_Sigmas();
    check(gw.Sigmas,4);
    if (ranks==1 && (!gpu || gw.uses_compact_gpu()) && !gw.restored_x_blocks())
        MPI_Abort(MPI_COMM_WORLD,7);
    std::array<Native,2> pair;
    if (gw.try_cal_Sigmas_pair("","",{"","minus"},pair)) {
        check(pair[0],4); check(pair[1],-8);
    }
    // Distinct screened holes break the reflection covariance. An
    // already filtered-out value must remain zero after redistribution.
    if (gw.uses_compact_gpu() && gw.can_try_Sigmas_pair()) {
        for (int common : {0, 6}) {
            auto positive=g, negative=minus;
            for (int sign : {0,1}) {
                auto& field=sign ? negative : positive;
                for (auto& [a,row]:field) for (auto& [br,t]:row) {
                    const int r=br.second[0];
                    if (r==(sign ? -3 : 5) || (r>=10 && r<10+common)) {
                        RI::Tensor<T> tiny({2,2});
                        tiny.ptr()[0]=0.0125;
                        t=std::move(tiny);
                    }
                }
            }
            gw.set_Gs_pair(positive,negative,.1,{"p","m"});
            if (!gw.try_cal_Sigmas_pair("","",{"p","m"},pair)) MPI_Abort(MPI_COMM_WORLD,9);
            for (int sign : {0,1}) {
                int found=0;
                for (const auto& [a,row]:pair[sign]) for (const auto& [br,t]:row) {
                    const int r=br.second[0];
                    const bool hole=r==(sign ? -3 : 5) || (r>=10 && r<10+common);
                    for (int i=0;i<4;++i)
                        if (t.ptr()[i]!=(hole ? 0. : (sign ? -8. : 4.)*value(r,i)))
                            MPI_Abort(MPI_COMM_WORLD,9);
                    ++found;
                }
                MPI_Allreduce(MPI_IN_PLACE,&found,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
                if (found!=n-common) MPI_Abort(MPI_COMM_WORLD,9);
            }
        }
        Native little;
        if (!rank) little[0][{0,{0,0,0}}]=RI::Tensor<T>({2,2});
        if (!rank) little.at(0).begin()->second.ptr()[0]=1.;
        gw.set_Gs_pair(g,little,0,{"p","m"});
        if (gw.try_cal_Sigmas_pair("","",{"p","m"},pair)) MPI_Abort(MPI_COMM_WORLD,9);
        gw.free_Gs("p"); gw.free_Gs("m");
    }
    gw.set_symmetry(false,{});
    gw.cal_Sigmas();
    check(gw.Sigmas,4);
    if (gw.restored_x_blocks()) MPI_Abort(MPI_COMM_WORLD,7);
    if (!gpu) {
        // Same directory, new values. Then drop one W and rebuild the plan.
        gw.set_cost_model({1.,1.,0.,0.});
        gw.cal_Sigmas();
        check(gw.Sigmas,4);
        const double full=gw.placement_cost().value().critical_seconds;
        gw.cal_Sigmas({"","","minus"});
        check(gw.Sigmas,-8);
        if (!gw.last_plan().reused || gw.last_plan().outputs!=n || gw.last_plan().seconds<0)
            MPI_Abort(MPI_COMM_WORLD,7);
        if (w.count(0)) w.at(0).erase({0,{0,0,0}});
        gw.set_Ws(w,0,"short");
        gw.cal_Sigmas({"","short",""});
        check(gw.Sigmas,4,n-1);
        if (gw.last_plan().reused || gw.last_plan().outputs!=n-1) MPI_Abort(MPI_COMM_WORLD,7);
        if (ranks==1 && !(gw.placement_cost().value().critical_seconds<full))
            MPI_Abort(MPI_COMM_WORLD,7);
        gw.set_cost_model({1.,0.,0.,0.});
        if (gw.placement_cost()) MPI_Abort(MPI_COMM_WORLD,7);
    }
}

#if DDLA_HAS_GPU
// Non-symmetric complex W forces both orientations to be computed.
// Exercise unequal auxiliary widths and both a short panel and a queue
// rollover. The complex input on one rank must veto the entire fast path.
void checked_real_products(int rank,int ranks) {
    using Z=std::complex<double>;
    const Cell period{5,4,1};
    const Basis sizes{{3,3},{8,2}};
    PeriodicGW<Z> reference(sizes,aux,3),candidate(sizes,aux,3);
    candidate.check_spinor_pairs();
    const std::array<std::string,2> signs{"p","m"};
    for (auto* s:{&reference,&candidate}) {
        s->use_gpu();
        s->set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        s->set_Ws(fixture<Z>(1,rank,ranks,period,false,true,sizes),0);
        s->set_Gs_pair(fixture<Z>(2,rank,ranks,period,false,true,sizes),
                       fixture<Z>(3,rank,ranks,period,false,true,sizes),0,signs);
    }
    for (int pass=0;pass<3;++pass) {
        auto c=fixture<Z>(0,rank,ranks,period,false,true,sizes,true);
        for (auto& [a,row]:c)
            for (auto& [br,t]:row)
                for (auto& z:*t.data) z=Z(z.real()/8.,0.);
        if (pass==1 && rank==0) c.begin()->second.begin()->second.ptr()[0]+=Z(0.,.015625);
        std::array<Input<Z>,2> direct,actual;
        const auto order=pass==2 ? std::array<std::string,2>{"m","p"} : signs;
        for (auto* s:{&reference,&candidate}) {
            s->set_Cs(c,0);
            if (!s->try_cal_Sigmas_pair("","",order,s==&reference ? direct : actual))
                throw std::runtime_error("Expected two-signed periodic GW products");
        }
        const auto p=candidate.compact_profile();
        const auto ref=reference.compact_profile();
        const char* opt=std::getenv("LIBGDLA_GW_RESIDENT_C");
        int enabled=opt && std::string_view(opt)=="1";
        MPI_Allreduce(MPI_IN_PLACE,&enabled,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        if (enabled) {
            int stored=p.resident_real_words!=0;
            MPI_Allreduce(MPI_IN_PLACE,&stored,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
            if (bool(stored)!=(pass!=1 && GDLA_HAS_CHI0_KERNELS) || ref.resident_real_words)
                throw std::runtime_error("Invalid real panel residency");
        }
        int bad=p.mirrored || ref.real_pair_terms || ref.real_close_terms;
        unsigned long long terms[2]={p.real_pair_terms,p.real_close_terms};
        MPI_Allreduce(MPI_IN_PLACE,terms,2,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
        for (auto n:terms)
            if (bool(n)!=(pass!=1 && GDLA_HAS_CHI0_KERNELS)) bad=1;
        double error=0;
        for (int i:{0,1}) {
            if (direct[i].size()!=actual[i].size()) bad=1;
            for (const auto& [a,row]:direct[i]) {
                if (row.size()!=actual[i].at(a).size()) bad=1;
                for (const auto& [br,t]:row) {
                    const auto& other=actual[i].at(a).at(br);
                    if (other.data->size()!=t.data->size())
                        throw std::runtime_error("Mismatched paired output size");
                    for (std::size_t j=0;j<t.data->size();++j) {
                        const auto diff=std::abs(other.ptr()[j]-t.ptr()[j]);
                        if (!(diff<=1.e-10)) bad=1;
                        error=std::max(error,diff);
                    }
                }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        if (!rank) std::cout<<"Real C pass="<<pass<<" pair="<<terms[0]<<" close="<<terms[1]
                            <<" max_abs="<<error<<" bad="<<bad<<std::endl;
        if (bad) throw std::runtime_error("Invalid paired real-coefficient dispatch or result");
    }
}

// One complex G with real C and W, as for exchange with a complex density.
// Compare the real products to LibRI. An imaginary part in W must veto them
// although C is still held in FP64, and so must the option on a single rank.
void real_single_density(int rank,int ranks,Cell period,const Basis& sizes,std::size_t panel,bool dense) {
    using Z=std::complex<double>;
    constexpr const char* option="LIBGDLA_PERIODIC_REAL_CW";
    const char* old=std::getenv(option);
    const bool had=old!=nullptr;
    const std::string saved=old ? old : "";
    auto field=[&](int f,int r,int n) {
        auto x=fixture<Z>(f,r,n,period,n>1,dense,sizes,true);
        if (f!=2) for (auto& [a,row]:x) for (auto& [br,t]:row) for (auto& z:*t.data) z=z.real();
        return x;
    };
    const Cell origin{};
    auto spoil=[&](Input<Z>& w,int r) { if (!r) w.at(3).at({3,origin}).ptr()[0]+=Z(0.,.125); };
    periodic_detail::OutputSectors::Map sectors;
    for (auto [a,p]:sizes) for (auto [b,q]:sizes) if (a<=b) sectors[{a,b}].insert({{0,0,0},{1,0,0}});
    PeriodicGW<Z> gw(sizes,aux,panel);
    gw.use_gpu();
    gw.prefer_compact_gpu();
    gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    unsetenv(option);
    gw.set_Cs(field(0,rank,ranks),.15);
    gw.set_Gs(field(2,rank,ranks),.15);
    double error=0;
    int bad=0;
    for (int pass=0;pass<5;++pass) {
        const bool mixed=pass==1,veto=pass==3;
        if (pass==4) gw.set_symmetry(true,sectors);
        if (veto && !rank) setenv(option,"0",1);
        if (pass>2) gw.set_Cs(field(0,rank,ranks),.15);
        auto w=field(1,rank,ranks);
        if (mixed) spoil(w,rank);
        gw.set_Ws(w,.15);
        unsetenv(option);
        gw.cal_Sigmas();
        if (gw.compact_profile().real_cw!=(!mixed && !veto)) bad=1;
        RI::GW<int,int,3,Z> original;
        original.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        original.set_symmetry(false,{});
        auto full=field(1,0,1);
        if (mixed) spoil(full,0);
        original.set_Cs(field(0,0,1),.15); original.set_Ws(full,.15); original.set_Gs(field(2,0,1),.15);
        original.cal_Sigmas();
        unsigned long long found=0,expected=0;
        for (const auto& [a,row]:gw.Sigmas) for (const auto& [br,t]:row) {
            ++found;
            const auto& ref=original.Sigmas.at(a).at(br);
            for (std::size_t i=0;i<t.data->size();++i) {
                const double d=std::abs(t.ptr()[i]-ref.ptr()[i]);
                if (!std::isfinite(d)) bad=1;
                error=std::max(error,d);
            }
        }
        for (const auto& [a,row]:original.Sigmas) for (const auto& [br,t]:row)
            expected+=pass<4 || (a<=br.first && !br.second[1] && (!br.second[0] ||
                periodic_detail::displacement(br.second,{},{1,0,0},period)==origin));
        MPI_Allreduce(MPI_IN_PLACE,&found,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
        if (found!=expected) bad=1;
    }
    if (had) setenv(option,saved.c_str(),1);
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Real C and W, complex G: panel="<<panel<<" max_abs="<<error<<" bad="<<bad<<std::endl;
    if (bad || !(error<=1.e-10)) throw std::runtime_error("Incorrect real products for a complex density");
}

// Compare the sector-only fast path to the same solver with the option
// disabled. One dissenting rank or a nonzero imaginary part must veto it.
void sector_real_products(int rank,int ranks) {
    using Z=std::complex<double>;
    constexpr const char* option="LIBGDLA_GW_SECTOR_REAL_C";
    const char* old=std::getenv(option);
    const bool had=old!=nullptr;
    const std::string saved=old ? old : "";
    const Cell period{3,2,1};
    const std::array<std::string,2> signs{"p","m"};
    periodic_detail::OutputSectors::Map sectors;
    for (int a:{3,8}) for (int b:{3,8}) if (a<=b)
        for (int r=-1;r<=1;++r) for (int y=-1;y<=0;++y)
            sectors[{a,b}].insert({r,y,0});
    for (int pass=0;pass<4;++pass) {
        auto c=fixture<Z>(0,rank,ranks,period,false,true,ao,true);
        for (auto& [a,row]:c) for (auto& [br,t]:row)
            for (auto& z:*t.data) z=Z(z.real()/8.,0.);
        if (pass==2 && rank==0) c.begin()->second.begin()->second.ptr()[0]+=Z(0.,1.e-25);
        std::array<Input<Z>,2> reference;
        for (bool enable:{false,true}) {
            setenv(option,enable && (pass!=3 || rank!=0) ? "1" : "0",1);
            PeriodicGW<Z> gw(ao,aux,3);
            gw.use_gpu();
            gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
            if (pass==1) gw.set_symmetry(true,sectors);
            gw.set_Cs(c,0);
            if (pass!=1) gw.set_symmetry(true,sectors);
            gw.set_Ws(fixture<Z>(1,rank,ranks,period,false,true),0);
            gw.set_Gs_pair(fixture<Z>(2,rank,ranks,period,false,true),
                           fixture<Z>(3,rank,ranks,period,false,true),0,signs);
            std::array<Input<Z>,2> actual;
            if (!gw.try_cal_Sigmas_pair("","",signs,actual))
                throw std::runtime_error("Missing signed sector result");
            const auto p=gw.compact_profile();
            int fast=p.real_pair_terms || p.real_close_terms;
            MPI_Allreduce(MPI_IN_PLACE,&fast,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
            if (bool(fast)!=(enable && pass<2 && GDLA_HAS_CHI0_KERNELS))
                throw std::runtime_error("Invalid sector C classification");
            if (!enable) { reference=std::move(actual); continue; }
            for (int s:{0,1}) {
                if (actual[s].size()!=reference[s].size())
                    throw std::runtime_error("Changed sector ownership");
                for (const auto& [a,row]:reference[s]) {
                    if (row.size()!=actual[s].at(a).size())
                        throw std::runtime_error("Changed sector support");
                    for (const auto& [key,t]:row)
                        if (!((actual[s].at(a).at(key)-t).norm(2)<=1.e-10))
                            throw std::runtime_error("Incorrect sector product");
                }
            }
        }
    }
    if (had) setenv(option,saved.c_str(),1);
    else unsetenv(option);
}

// Alternate the adjoint and direct schedules on one W. Compare every
// owner-local block with a full paired contraction using the same inputs.
void checked_spinor_pair(int rank,int ranks) {
    using Z=std::complex<double>;
    using Blocks=Input<Z>;
    const Cell period{4,2,1};
    Basis sizes;
    std::map<int,Point> pos;
    for (int a=0;a<ranks;++a) {
        sizes[a]=2;
        pos[a]={double(a)/ranks,0,0};
    }
    PeriodicGW<Z> direct(sizes,sizes),checked(sizes,sizes);
    checked.check_spinor_pairs();
    for (auto* s:{&direct,&checked}) {
        s->use_gpu();
        s->set_parallel(MPI_COMM_WORLD,pos,lattice,period);
    }
    auto coefficients=[&](bool complex) {
        Blocks c;
        for (int b=0;b<ranks;++b) {
            RI::Tensor<Z> t({2,2,2});
            for (int i=0;i<8;++i) t.ptr()[i]=double(i+rank+2*b+1)/64.;
            if (complex && rank==0 && b==1) t.ptr()[1]+=Z(0,.125);
            c[rank][{b,{0,0,0}}]=std::move(t);
        }
        return c;
    };
    auto field=[&](double factor,bool broken,bool hole=false) {
        Blocks values;
        for (int b=0;b<ranks;++b) for (int x=-2;x<2;++x) for (int y=-1;y<=0;++y) {
            if (hole && rank==0 && b==1 && !x && !y) continue;
            RI::Tensor<Z> t({2,2});
            for (int i=0;i<2;++i) for (int j=0;j<2;++j)
                t.ptr()[2*i+j]=factor*Z(5+rank+b+i+j+x*x+y,rank-b+i-j+(x==-2 ? 0 : x));
            if (broken && rank==0 && !b && !x && !y) t.ptr()[0]+=Z(0,1.e-6);
            values[rank][{b,{x,y,0}}]=std::move(t);
        }
        return values;
    };
    const std::array<std::string,2> names{"p","m"};
    for (int pass=0;pass<9;++pass) {
        std::array<Blocks,2> ref,actual;
        for (auto* s:{&direct,&checked}) {
            if (pass==0 || pass==6 || pass==7) s->set_Cs(coefficients(pass==6),0);
            if (pass==4) s->free_Ws();
            if (pass!=1 && pass!=3)
                s->set_Ws(field(pass<2 ? 1./128. : -1./128.,pass==5,pass==8),0);
            s->set_Gs_pair(field(.03125,pass==3),field(-.015625,pass==1),0,names);
            auto& out=s==&checked ? actual : ref;
            if (!s->try_cal_Sigmas_pair("","",names,out))
                throw std::runtime_error("Expected signed GW call");
        }
        auto p=checked.compact_profile();
        const bool active=pass==0 || pass==2 || pass==4 || pass==7;
        const auto expected=std::size_t((8*ranks*ranks-4*ranks)/2);
        // Unlike Sigma mirroring, folding W only needs the exact W
        // relation. Recheck it after replacing W on the same support.
        unsigned long long folded=p.folded_w;
        MPI_Allreduce(MPI_IN_PLACE,&folded,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
        int bad=(direct.compact_profile().folded_w || ((pass==5 || pass==8) && folded) ||
                 (p.reversed_close12 && pass!=5 && pass!=8 && !folded) ||
                 p.mirrored!=(active ? expected : 0) || direct.compact_profile().mirrored ||
                 p.reused_w!=(pass==1 || pass==3) || (pass<8 && p.reused!=(pass!=0)));
        double error=0;
        auto compare=[&](const Blocks& candidate,const Blocks& reference) {
            if (candidate.size()!=reference.size()) bad=1;
            for (const auto& [a,row]:reference) {
                const auto& other=candidate.at(a);
                if (other.size()!=row.size()) bad=1;
                for (const auto& [br,t]:row) {
                    const auto& u=other.at(br);
                    if (u.data->size()!=t.data->size()) throw std::runtime_error("Bad spinor block");
                    for (std::size_t i=0;i<t.data->size();++i) {
                        const double delta=std::abs(t.ptr()[i]-u.ptr()[i]);
                        if (!(delta<=1.e-10)) bad=1;
                        error=std::max(error,delta);
                    }
                }
            }
        };
        for (int i:{0,1}) compare(actual[i],ref[i]);
        checked.download_Sigmas();
        compare(checked.Sigmas,actual[0]);
        MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
        if (!rank) std::cout<<"Checked GW pass="<<pass<<" mirrored="<<p.mirrored<<" folded_w="<<folded
                            <<" cache="<<p.reused<<" W="<<p.reused_w
                            <<" max_abs="<<error<<" bad="<<bad<<std::endl;
        if (bad) throw std::runtime_error("Incorrect checked spinor GW result or reuse");
    }
}
#endif

// On one rank, 1025^2 terms exceed the compact planner's 2^20 term cap.
// A complex G keeps real C and W in FP64 on the compact path.
template<class T>
void streaming_panel(int rank,int ranks) {
    constexpr bool real=std::is_same_v<T,double>;
    T density=1.;
    if constexpr (!real) density={1.,-2.};
    const char* mode=std::getenv("LIBGDLA_PERIODIC_GW_COMPACT");
    const int cells=mode && std::string_view(mode)=="1" ? 1025 : 257;
    PeriodicGW<T> gw({{0,1}},{{0,1}},256);
    gw.use_device_residency();
    gw.set_parallel(MPI_COMM_WORLD,{{0,{}}},lattice,{cells,1,1});
    Input<T> c,w,g;
    for (int i=rank;i<cells;i+=ranks) {
        auto key=std::make_pair(0,Cell{i,0,0});
        RI::Tensor<T> coeff({1,1,1}), scalar({1,1}), value({1,1});
        // Leave one large image on the original XW path, including in
        // streamed plans. The other images share WC across signs.
        coeff.ptr()[0]=i==0 ? 32. : 1.;
        scalar.ptr()[0]=1.;
        value.ptr()[0]=density;
        c[0][key]=coeff; w[0][key]=scalar; g[0][key]=value;
    }
    gw.set_Cs(c,0); gw.set_Ws(w,0); gw.set_Gs(g,0);
    gw.cal_Sigmas();
#if DDLA_HAS_GPU
    if (gw.uses_compact_gpu() && (!gw.compact_profile().streamed ||
        gw.compact_profile().real_cw==real)) MPI_Abort(MPI_COMM_WORLD,5);
#endif
    int blocks=0;
    double error=0;
    for (auto& row:gw.Sigmas) for (auto& entry:row.second) {
        ++blocks;
        error=std::max(error,std::abs(entry.second.ptr()[0]-4.*(cells+31)*(cells+31)*density));
    }
    MPI_Allreduce(MPI_IN_PLACE,&blocks,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (blocks!=cells || error!=0) MPI_Abort(MPI_COMM_WORLD,5);
    if constexpr (real) if (gw.can_try_Sigmas_pair()) {
        // An odd X count exercises the panel tail in a streamed traversal.
        // Keep the two signs distinguishable.
        Native other;
        for (const auto& [k,t]:g.at(0)) {
            RI::Tensor<double> scalar({1,1});
            scalar.ptr()[0]=-2;
            other[0][k]=std::move(scalar);
        }
        gw.set_Gs(other,0,"other");
        std::array<Native,2> pair;
        if (!gw.try_cal_Sigmas_pair("","",{"","other"},pair)) MPI_Abort(MPI_COMM_WORLD,6);
#if DDLA_HAS_GPU
        if (gw.uses_compact_gpu() && !gw.compact_profile().streamed) MPI_Abort(MPI_COMM_WORLD,6);
#endif
        for (int i=0;i<2;++i) {
            if (pair[i].size()!=1 || pair[i].at(0).size()!=gw.Sigmas.at(0).size())
                MPI_Abort(MPI_COMM_WORLD,7);
            for (const auto& [k,t]:gw.Sigmas.at(0))
                if (pair[i].at(0).at(k).ptr()[0]!=(i ? -2. : 1.)*t.ptr()[0])
                    MPI_Abort(MPI_COMM_WORLD,8);
        }
    }
    if (!rank) std::cout<<"streaming outputs="<<blocks<<" max_abs="<<error<<std::endl;
}

// 3-atom non-uniform paired GW (Mo-like + 2 S-like atoms) with exact symmetric
// real W(A,B,R) == W(B,A,-R)^T. Exercises 3-atom/4-rank row waves, paired
// non-uniform shape-bucketing across species, and real W halo transpose folding.
void check_three_atom_real_folding(int rank,int ranks,bool gpu) {
    using namespace periodic_detail;
    const Basis three_ao{{0,5},{1,3},{2,3}}, three_aux{{0,7},{1,5},{2,5}};
    const std::map<int,Point> three_pos{{0,{0,0,0}},{1,{.33,.67,.2}},{2,{.33,.67,-.2}}};
    const Cell period{4,2,1};
    auto build_c=[&](int owner_rank,int owner_ranks) {
        Input<double> out;
        int id=0;
        for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            for (int x=-2;x<2;++x) for (int y=-1;y<1;++y,++id) {
                if (owner_ranks>1 && id%owner_ranks!=owner_rank) continue;
                RI::Tensor<double> t({three_aux.at(a),three_ao.at(a),three_ao.at(b)});
                for (std::size_t i=0;i<t.data->size();++i) {
                    double v=double((id*5+i*3)%13+1)/23.;
                    if (a==0 && b==0 && !x && !y && i==0) v=16.; // Exercise mixed direct + shared Close22
                    if ((id+i)%3==0) v=-v;
                    t.ptr()[i]=v;
                }
                out[a][{b,Cell{x,y,0}}]=std::move(t);
            }
        return out;
    };
    auto build_sym_w=[&](int owner_rank,int owner_ranks,double scale) {
        Input<double> out;
        int id=0;
        for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            for (int x=-2;x<2;++x) for (int y=-1;y<1;++y,++id) {
                if (owner_ranks>1 && id%owner_ranks!=owner_rank) continue;
                const Key k=key(a,b,{x,y,0}), rev=reversed_key(k,period);
                const bool flip=rev<k;
                const Key canon=flip ? rev : k;
                const auto m=three_aux.at(a), n=three_aux.at(b);
                RI::Tensor<double> t({m,n});
                for (std::size_t i=0;i<m;++i) for (std::size_t j=0;j<n;++j) {
                    const std::size_t ci=(rev==k) ? std::min(i,j) : (flip ? j : i);
                    const std::size_t cj=(rev==k) ? std::max(i,j) : (flip ? i : j);
                    const int seed=(canon[0]*7+canon[1]*13+(canon[2]+4)*5+(canon[3]+4)*11+int(ci*17+cj*19))%29;
                    t.ptr()[i*n+j]=scale*double(seed-14)/31.;
                }
                out[a][{b,Cell{x,y,0}}]=std::move(t);
            }
        return out;
    };
    auto build_g=[&](int owner_rank,int owner_ranks,int salt) {
        Input<double> out;
        int id=0;
        for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            for (int x=-2;x<2;++x) for (int y=-1;y<1;++y,++id) {
                if (owner_ranks>1 && id%owner_ranks!=owner_rank) continue;
                const auto m=three_ao.at(a), n=three_ao.at(b);
                RI::Tensor<double> t({m,n});
                for (std::size_t i=0;i<m*n;++i) {
                    double v=double((id*3+i*7+salt*11)%19+1)/29.;
                    if ((id+i+salt)%2) v=-v;
                    t.ptr()[i]=v;
                }
                out[a][{b,Cell{x,y,0}}]=std::move(t);
            }
        return out;
    };

    PeriodicGW<double> gw(three_ao,three_aux);
    gw.use_gpu(gpu);
    gw.prefer_compact_gpu();
    gw.set_parallel(MPI_COMM_WORLD,three_pos,lattice,period);
    gw.set_Cs(build_c(rank,ranks),0.);
    gw.set_Ws(build_sym_w(rank,ranks,1.),0.);
    gw.set_Gs_pair(build_g(rank,ranks,1),build_g(rank,ranks,2),0.,{"p","m"});
    std::array<Input<double>,2> paired;
    const bool did_pair=gw.try_cal_Sigmas_pair("","",{"p","m"},paired);
    if (gw.can_try_Sigmas_pair() && !did_pair)
        throw std::runtime_error("3-atom non-uniform paired GW was declined");
    if (!did_pair) {
        gw.cal_Sigmas({"","","p"}); paired[0]=gw.Sigmas;
        gw.cal_Sigmas({"","","m"}); paired[1]=gw.Sigmas;
    }
    std::array<Input<double>,2> ref;
    if (!rank) {
        for (int s:{0,1}) {
            RI::GW<int,int,3,double> orig;
            orig.set_parallel(MPI_COMM_SELF,three_pos,lattice,period);
            orig.set_symmetry(false,{});
            orig.set_Cs(build_c(0,1),0.);
            orig.set_Ws(build_sym_w(0,1,1.),0.);
            orig.set_Gs(build_g(0,1,s+1),0.);
            orig.cal_Sigmas();
            ref[s]=std::move(orig.Sigmas);
        }
    }
    double err=0;
    int bad=0;
    for (int s:{0,1}) {
        for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            for (int x=-2;x<2;++x) for (int y=-1;y<1;++y) {
                const auto k=std::make_pair(b,Cell{x,y,0});
                const auto p=three_ao.at(a), q=three_ao.at(b);
                int present=paired[s].count(a) && paired[s].at(a).count(k);
                std::vector<double> vals(p*q);
                if (present) std::copy_n(paired[s].at(a).at(k).ptr(),p*q,vals.data());
                MPI_Allreduce(MPI_IN_PLACE,&present,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE,vals.data(),int(p*q),MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
                if (present!=1) bad=1;
                if (!rank) {
                    const auto& expected=ref[s].at(a).at(k);
                    for (std::size_t i=0;i<p*q;++i) {
                        const double d=std::abs(vals[i]-expected.ptr()[i]);
                        if (!std::isfinite(d)) bad=1;
                        err=std::max(err,d);
                    }
                }
            }
    }
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&err,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"three-atom non-uniform real W folding ranks="<<ranks<<" gpu="<<gpu
                        <<" max_abs="<<err<<" bad="<<bad<<std::endl;
    if (bad || !(err<=1.e-10)) throw std::runtime_error("3-atom non-uniform GW mismatch");

    // Localized (home-cell) C with dense symmetric W exercises real W halo
    // transpose folding on multi-rank row GPU (partners cover all atom pairs).
    auto build_local_c=[&](int owner_rank,int owner_ranks) {
        Input<double> out;
        int id=0;
        for (int a=0;a<3;++a) for (int b=0;b<3;++b,++id) {
            if (owner_ranks>1 && id%owner_ranks!=owner_rank) continue;
            RI::Tensor<double> t({three_aux.at(a),three_ao.at(a),three_ao.at(b)});
            for (std::size_t i=0;i<t.data->size();++i)
                t.ptr()[i]=double(int((id*7+i*3)%13)-6)/19.;
            out[a][{b,Cell{0,0,0}}]=std::move(t);
        }
        return out;
    };
    PeriodicGW<double> gw_fold(three_ao,three_aux);
    gw_fold.use_gpu(gpu);
    gw_fold.prefer_compact_gpu();
    gw_fold.set_parallel(MPI_COMM_WORLD,three_pos,lattice,period);
    gw_fold.set_Cs(build_local_c(rank,ranks),0.);
    gw_fold.set_Ws(build_sym_w(rank,ranks,1.),0.);
    gw_fold.set_Gs_pair(build_g(rank,ranks,3),build_g(rank,ranks,4),0.,{"p","m"});
    std::array<Input<double>,2> folded_out;
    if (!gw_fold.try_cal_Sigmas_pair("","",{"p","m"},folded_out)) {
        gw_fold.cal_Sigmas({"","","p"}); folded_out[0]=gw_fold.Sigmas;
        gw_fold.cal_Sigmas({"","","m"}); folded_out[1]=gw_fold.Sigmas;
    }
    unsigned long long folded_total=0;
#if DDLA_HAS_GPU
    if (gpu && gw_fold.uses_compact_gpu()) {
        folded_total=gw_fold.compact_profile().folded_w;
        MPI_Allreduce(MPI_IN_PLACE,&folded_total,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    }
#endif
    std::array<Input<double>,2> fold_ref;
    if (!rank) {
        for (int s:{0,1}) {
            RI::GW<int,int,3,double> orig;
            orig.set_parallel(MPI_COMM_SELF,three_pos,lattice,period);
            orig.set_symmetry(false,{});
            orig.set_Cs(build_local_c(0,1),0.);
            orig.set_Ws(build_sym_w(0,1,1.),0.);
            orig.set_Gs(build_g(0,1,s+3),0.);
            orig.cal_Sigmas();
            fold_ref[s]=std::move(orig.Sigmas);
        }
    }
    double fold_err=0;
    int fold_bad=0;
    for (int s:{0,1}) {
        for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            for (int x=-2;x<2;++x) for (int y=-1;y<1;++y) {
                const auto k=std::make_pair(b,Cell{x,y,0});
                const auto p=three_ao.at(a), q=three_ao.at(b);
                int present=folded_out[s].count(a) && folded_out[s].at(a).count(k);
                std::vector<double> vals(p*q);
                if (present) std::copy_n(folded_out[s].at(a).at(k).ptr(),p*q,vals.data());
                MPI_Allreduce(MPI_IN_PLACE,&present,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE,vals.data(),int(p*q),MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
                if (present!=1) fold_bad=1;
                if (!rank) {
                    const auto& expected=fold_ref[s].at(a).at(k);
                    for (std::size_t i=0;i<p*q;++i) {
                        const double d=std::abs(vals[i]-expected.ptr()[i]);
                        if (!std::isfinite(d)) fold_bad=1;
                        fold_err=std::max(fold_err,d);
                    }
                }
            }
    }
    MPI_Allreduce(MPI_IN_PLACE,&fold_bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&fold_err,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"localized-C real W folding ranks="<<ranks<<" gpu="<<gpu
                        <<" folded_w="<<folded_total<<" max_abs="<<fold_err<<" bad="<<fold_bad<<std::endl;
    if (fold_bad || !(fold_err<=1.e-10)) throw std::runtime_error("localized-C real W folding mismatch");
}

}
void check_real_coefficients() {
    using namespace periodic_detail;
    using Z=std::complex<double>;
    RI::Tensor<Z> c({2,3,2});
    for (int i=0;i<12;++i) c.ptr()[i]=double(i-4)/7.;
    std::vector<Term> stream(2);
    auto get=[&](int,const Key&) -> const auto& { return c; };
    const auto real=pack_real_coefficients(stream,0,2,get,12);
    if (real.size()!=1 || !pack_real_coefficients(stream,0,2,get,11).empty())
        throw std::runtime_error("Bad real coefficient budget");
    ProductScratch<Z> scratch;
    for (const auto stage : {Stage::LeftCG,Stage::RightCG,Stage::Pair11}) {
        const bool ta=stage==Stage::Pair11,tb=stage==Stage::RightCG;
        constexpr int m=6,k=2,n=5;
        std::vector<Z> b(k*n),out(m*n,Z(1,2)),ref=out;
        for (int i=0;i<k*n;++i) b[i]=Z(1-i,2*i+1)/11.;
        gemm(ta,tb,m,n,k,c.ptr(),b.data(),ref.data(),!ta);
        coefficient_product(scratch,real.begin()->second.data(),ta,tb,m,n,k,
                            c.ptr(),b.data(),out.data(),!ta);
        for (int i=0;i<m*n;++i)
            if (!(std::abs(out[i]-ref[i])<1e-13))
                throw std::runtime_error("Real C lost a complex lane");
    }
    for (Z z : {Z(1,1e-100),Z(std::numeric_limits<double>::infinity(),0)}) {
        c.ptr()[11]=z;
        if (!pack_real_coefficients(stream,0,2,get).empty())
            throw std::runtime_error("Invalid real coefficient shortcut");
    }
}

void check_wx_panels() {
    using namespace periodic_detail;
    // Two signed 128 x 128 x 64 products per W take 16 MiB.
    // The other orientation exceeds the entire budget with one W.
    RI::Tensor<double> x({1,128,128}),w({129,64});
    auto get=[&](int slot,const Key&) -> const auto& { return slot ? w : x; };
    std::vector<Term> terms(6);
    for (int i=0;i<6;++i) terms[i].input[1][0]=i/2;
    if (wx_panel_end<double>(Stage::Close21,terms,0,6,2,get)!=4 ||
        wx_panel_end<double>(Stage::Close21,terms,1,6,2,get)!=4 ||
        wx_panel_end<double>(Stage::Close21,terms,4,6,2,get)!=6 ||
        wx_panel_end<double>(Stage::Close12,terms,0,6,2,get)!=2 ||
        wx_panel_end<double>(Stage::Close12,terms,3,6,2,get)!=4 ||
        // One density packs half as much, so all three W fit.
        wx_panel_end<double>(Stage::Close21,terms,0,6,1,get)!=6)
        throw std::runtime_error("Incorrect paired W*X panel boundary");
    // A W run is indivisible even when it is too large for one density.
    if (wx_panel_end<double>(Stage::Close12,terms,0,6,1,get)!=2 ||
        wx_panel_end<double>(Stage::Close12,terms,3,6,1,get)!=4)
        throw std::runtime_error("Incorrect single-density W*X panel boundary");
}

void check_common_gw_plan() {
    using namespace periodic_detail;
    if (gw_local_panel(Stage::LeftCG,2048)!=128 || gw_local_panel(Stage::Pair11,4096)!=256 ||
        gw_local_panel(Stage::Close22,65536)!=2048 || gw_local_panel(Stage::Close21,65536)!=128 ||
        gw_local_panel(Stage::Close12,65536)!=128)
        throw std::runtime_error("Invalid staged GW panel width");
    constexpr auto labels=gw_attachments();
    constexpr std::array<Loop3Topology,4> order{Loop3Topology::Close22,Loop3Topology::Close21,
                                                Loop3Topology::Close12,Loop3Topology::Pair11};
    for (std::size_t i=0;i<labels.size();++i)
        if (canonicalize(labels[i]).topology!=order[i]) throw std::runtime_error("GW closure order");
    std::set<Stage> seen;
    for (const auto s:gw_stages) {
        const auto op=operands(s);
        if (!seen.insert(s).second || op.varying<0 || op.varying>=op.count)
            throw std::runtime_error("Invalid GW stage");
        Term term{};
        std::array<Directory,3> dirs;
        for (int i=0;i<op.count;++i) dirs[i][term.input[i]]=i;
        StageReads plan(s,[&](int i) { return &dirs[i]; });
        for (int dest:{3,4}) {
            int reads=0;
            auto record=[&](int i,const Key&,int from,int to) {
                const auto f=op.field[i];
                if (i!=reads++ || from!=i || to!=dest || ((i==op.varying)!=(f==X || f==H || f==G)))
                    throw std::runtime_error("Invalid GW dependency");
            };
            plan.visit(term,dest,record);
            plan.visit(term,dest,record);
            if (reads!=op.count) throw std::runtime_error("Missing GW input");
        }
        term.input[0][0]=1;
        try {
            plan.visit(term,4,[](auto&&...) {});
            throw std::runtime_error("Stale GW input owner");
        } catch (const std::out_of_range&) {}
    }
    const Cell period{5,1,1};
    const auto a=key(0,1,{1,0,0}),b=reversed_key(a,period);
    const auto self=key(0,0,{}),single=key(1,0,{2,0,0});
    const Directory outputs{{a,0},{b,1},{self,1},{single,0}};
    for (auto policy:{MirrorOrder::Translation,MirrorOrder::Balance}) {
        std::set<Key> skipped;
        plan_gw_mirrors(outputs,period,2,policy,skipped);
        if (skipped.size()!=1 || skipped.count(a)+skipped.count(b)!=1)
            throw std::runtime_error("Invalid GW mirror orbit");
    }
}

template<class T>
void check_single_density_hermitian(int rank,int ranks,bool active_sectors) {
    constexpr const char* var="LIBGDLA_PERIODIC_CPU_HERMITIAN";
    const bool had=std::getenv(var)!=nullptr;
    const std::string previous=had ? std::getenv(var) : "";
    const Cell period{4,3,1};
    // Build a strictly Hermitian field from an arbitrary fixture: M <- 0.5 * (M + M^dagger).
    auto make_hermitian=[&](const Input<T>& raw) {
        using namespace periodic_detail;
        std::map<Key,RI::Tensor<T>> gathered;
        for (const auto& [a,row]:raw) for (const auto& [br,t]:row) {
            const auto k=reversed_key(reversed_key(key(a,br.first,br.second),period),period);
            gathered.try_emplace(k,t);
        }
        Input<T> out;
        for (const auto& [k,t]:gathered) {
            const auto r=reversed_key(k,period);
            const auto it=gathered.find(r);
            if (it==gathered.end())
                throw std::runtime_error("make_hermitian fixture missing reverse key");
            RI::Tensor<T> m(t.shape);
            const auto rows=t.shape[0],cols=t.shape[1];
            for (std::size_t i=0;i<rows;++i) for (std::size_t j=0;j<cols;++j) {
                const T x=t.ptr()[i*cols+j];
                const T v=it->second.ptr()[j*rows+i];
                T y{};
                if constexpr (std::is_same_v<T,std::complex<double>>) y=std::conj(v);
                else y=v;
                m.ptr()[i*cols+j]=T(0.5)*(x+y);
            }
            out[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(m));
        }
        return out;
    };
    auto build_sectors=[&]() {
        periodic_detail::OutputSectors::Map sectors;
        // Include both members of several conjugate pairs plus a self-conjugate key
        // and one unpaired key whose reverse is intentionally excluded.
        sectors[{3,3}].insert({0,0,0});
        sectors[{3,3}].insert({1,0,0});
        sectors[{3,3}].insert({-1,0,0});
        sectors[{3,8}].insert({0,1,0});
        sectors[{8,3}].insert({0,-1,0});
        sectors[{3,8}].insert({1,1,0}); // reverse (8,3,{-1,-1,0}) intentionally absent
        return sectors;
    };
    auto run=[&](const char* setting,bool hermitian_g,std::size_t& restored) {
        setenv(var,setting,1);
        PeriodicGW<T> gw(ao,aux);
        gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        if (active_sectors) gw.set_symmetry(true,build_sectors());
        // Pass full deterministic tensors on rank 0 so make_hermitian sees every reverse key.
        auto c=fixture<T>(0,0,1,period,false,true);
        for (auto& [a,row]:c) for (auto& [br,t]:row) for (auto& z:*t.data) z=std::real(z);
        auto w=make_hermitian(fixture<T>(1,0,1,period,false,true));
        auto g_raw=fixture<T>(2,0,1,period,false,true);
        auto g=hermitian_g ? make_hermitian(g_raw) : g_raw;
        Input<T> empty;
        gw.set_Cs(rank==0 ? c : empty,0.);
        gw.set_Ws(rank==0 ? w : empty,0.);
        gw.set_Gs(rank==0 ? g : empty,0.);
        gw.cal_Sigmas();
        restored=gw.restored_sigma_blocks();
        return std::move(gw.Sigmas);
    };
    auto check_same=[&](const Input<T>& ref,const Input<T>& got,const char* label) {
        double err=0.;
        int bad=0;
        if (got.size()!=ref.size()) bad=1;
        for (const auto& [a,row]:ref) {
            if (!got.count(a) || got.at(a).size()!=row.size()) { bad=1; continue; }
            for (const auto& [br,t]:row) {
                if (!got.at(a).count(br)) { bad=1; continue; }
                const auto& o=got.at(a).at(br);
                if (o.data->size()!=t.data->size()) { bad=1; continue; }
                for (std::size_t i=0;i<t.data->size();++i) {
                    const double d=std::abs(o.ptr()[i]-t.ptr()[i]);
                    if (!std::isfinite(d)) bad=1;
                    err=std::max(err,d);
                }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE,&err,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        if (bad || err>1e-11)
            throw std::runtime_error(std::string("Single-density Hermitian mirror mismatch (")+label+") err="+std::to_string(err));
    };
    std::size_t r0=0,r1=0,r_nonh0=0,r_nonh1=0;
    const auto ref=run("0",true,r0);
    const auto got=run("1",true,r1);
    check_same(ref,got,active_sectors ? "sectors" : "unrestricted");
    if (r0!=0 || r1==0)
        throw std::runtime_error("Single-density Hermitian mirror did not trigger as expected: r0="+std::to_string(r0)+" r1="+std::to_string(r1));
    const auto ref_nh=run("0",false,r_nonh0);
    const auto got_nh=run("1",false,r_nonh1);
    check_same(ref_nh,got_nh,"non-hermitian-fallback");
    if (r_nonh1!=0)
        throw std::runtime_error("Non-Hermitian single-density input was mirrored unexpectedly");
    if (had) setenv(var,previous.c_str(),1);
    else unsetenv(var);
    if (!rank) std::cout<<"Checked single-density Hermitian mirror ("<<(std::is_same_v<T,double> ? "real" : "complex")
                        <<(active_sectors ? ", active sectors" : ", unrestricted")<<", restored="<<r1<<")"<<std::endl;
}

#if DDLA_HAS_GPU
template<class T>
void check_batch_gemm(MPI_Comm comm) {
    using namespace periodic_detail;
    auto ctx = make_gpu_context(comm, true);
    auto q = ctx->queue();
    auto check_one=[&](const char* mode_env, const char* stream_env) {
        if (mode_env) setenv("LIBGDLA_PERIODIC_GW_BATCH", mode_env, 1);
        else unsetenv("LIBGDLA_PERIODIC_GW_BATCH");
        if (stream_env) setenv("LIBGDLA_PERIODIC_GW_BATCH_STREAMS", stream_env, 1);
        else unsetenv("LIBGDLA_PERIODIC_GW_BATCH_STREAMS");
        for (bool ta : {false, true})
            for (bool tb : {false, true})
                for (int extra_stride : {0, 2})
                    for (double beta : {0.0, 1.0}) {
                        const std::vector<std::array<int, 3>> shapes = {
                            {3, 4, 5}, {2, 3, 4}, {3, 4, 5}, {4, 2, 3},
                            {2, 3, 4}, {3, 4, 5}, {2, 5, 3}, {4, 2, 3},
                            {5, 2, 4}, {3, 2, 6}, {1, 4, 3}, {6, 3, 2},
                            {2, 2, 2}, {3, 3, 3}};
                        const int n = int(shapes.size());
                        std::size_t oa_tot = 0, ob_tot = 0, oc_tot = 0;
                        std::vector<std::size_t> oa(n), ob(n), oc(n);
                        std::vector<int> lda(n), ldb(n);
                        for (int i = 0; i < n; ++i) {
                            const auto [m, cols, k] = shapes[i];
                            lda[i] = ta ? m : k;
                            ldb[i] = (tb ? k : cols) + extra_stride;
                            oa[i] = oa_tot; oa_tot += std::size_t(ta ? k : m) * lda[i];
                            ob[i] = ob_tot; ob_tot += std::size_t(tb ? cols : k) * ldb[i];
                            oc[i] = oc_tot; oc_tot += std::size_t(m) * cols;
                        }
                        std::vector<T> ha(oa_tot), hb(ob_tot), hc(oc_tot), ref(oc_tot);
                        for (std::size_t i = 0; i < oa_tot; ++i)
                            if constexpr (std::is_same_v<T, std::complex<double>>)
                                ha[i] = T(double(int(i * 7 % 19) - 9) * 0.1, double(int(i * 5 % 13) - 6) * 0.1);
                            else ha[i] = double(int(i * 7 % 19) - 9) * 0.1;
                        for (std::size_t i = 0; i < ob_tot; ++i)
                            if constexpr (std::is_same_v<T, std::complex<double>>)
                                hb[i] = T(double(int(i * 11 % 23) - 11) * 0.1, double(int(i * 3 % 17) - 8) * 0.1);
                            else hb[i] = double(int(i * 11 % 23) - 11) * 0.1;
                        for (std::size_t i = 0; i < oc_tot; ++i) {
                            T val{};
                            if constexpr (std::is_same_v<T, std::complex<double>>)
                                val = T(double(int(i * 13 % 29) - 14) * 0.1, double(int(i * 2 % 11) - 5) * 0.1);
                            else val = double(int(i * 13 % 29) - 14) * 0.1;
                            hc[i] = ref[i] = val;
                        }
                        for (int i = 0; i < n; ++i) {
                            const auto [m, cols, k] = shapes[i];
                            for (int r = 0; r < m; ++r)
                                for (int c = 0; c < cols; ++c) {
                                    T acc = T(beta) * ref[oc[i] + r * cols + c];
                                    for (int p = 0; p < k; ++p) {
                                        const T av = ha[oa[i] + (ta ? p * lda[i] + r : r * lda[i] + p)];
                                        const T bv = hb[ob[i] + (tb ? c * ldb[i] + p : p * ldb[i] + c)];
                                        acc += av * bv;
                                    }
                                    ref[oc[i] + r * cols + c] = acc;
                                }
                        }
                        ddla::vector<T> da(q), db(q), dc(q);
                        da.resize(oa_tot); db.resize(ob_tot); dc.resize(oc_tot);
                        gpu::upload(oa_tot, ha.data(), da.data(), q);
                        gpu::upload(ob_tot, hb.data(), db.data(), q);
                        gpu::upload(oc_tot, hc.data(), dc.data(), q);
                        BatchGemm<T> bg(q);
                        bg.prepare(n, ta, tb);
                        for (int i = 0; i < n; ++i)
                            bg.add(shapes[i][0], shapes[i][1], shapes[i][2],
                                   da.data() + oa[i], db.data() + ob[i], dc.data() + oc[i],
                                   extra_stride ? ldb[i] : 0);
                        bg.launch(T(beta));
                        gpu::download(oc_tot, dc.data(), hc.data(), q);
                        gpu::sync(q);
                        double err = 0;
                        for (std::size_t i = 0; i < oc_tot; ++i) err = std::max(err, double(std::abs(hc[i] - ref[i])));
                        if (!(err < 1e-12)) throw std::runtime_error("Bucketed BatchGemm mismatch");
                    }
    };
    const char* prev_mode = std::getenv("LIBGDLA_PERIODIC_GW_BATCH");
    const std::string saved_mode = prev_mode ? prev_mode : "";
    const bool had_prev_mode = prev_mode != nullptr;
    const char* prev = std::getenv("LIBGDLA_PERIODIC_GW_BATCH_STREAMS");
    const std::string saved = prev ? prev : "";
    const bool had_prev = prev != nullptr;
    check_one(nullptr, nullptr);
    check_one("batched", "1");
    check_one("batched", "4");
    check_one("vbatched", nullptr);
    setenv("LIBGDLA_PERIODIC_GW_BATCH", "bogus", 1);
    {
        bool rejected = false;
        try { (void)periodic_detail::periodic_batch_use_vbatched(); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Invalid LIBGDLA_PERIODIC_GW_BATCH accepted");
    }
#if GDLA_HAS_CHI0_KERNELS
    for (const char* bad : {"0", "9", "abc"}) {
        setenv("LIBGDLA_PERIODIC_GW_BATCH_STREAMS", bad, 1);
        bool rejected = false;
        try { (void)periodic_detail::periodic_batch_stream_limit(); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Invalid LIBGDLA_PERIODIC_GW_BATCH_STREAMS accepted");
    }
#endif
    unsetenv("LIBGDLA_PERIODIC_GW_BATCH");
    const bool def_vb = periodic_detail::periodic_batch_use_vbatched();
    if (had_prev_mode) setenv("LIBGDLA_PERIODIC_GW_BATCH", saved_mode.c_str(), 1);
    else unsetenv("LIBGDLA_PERIODIC_GW_BATCH");
    if (had_prev) setenv("LIBGDLA_PERIODIC_GW_BATCH_STREAMS", saved.c_str(), 1);
    else unsetenv("LIBGDLA_PERIODIC_GW_BATCH_STREAMS");
    std::cout << "BatchGemm default_vbatched=" << def_vb << " batched/vbatched scalar_bytes=" << sizeof(T) << " ok" << std::endl;
}
#endif

int main(int argc,char** argv) {
    int level,rank,ranks;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_MULTIPLE,&level);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    try {
        if (level<MPI_THREAD_MULTIPLE) throw std::runtime_error("LibRI reference needs MPI_THREAD_MULTIPLE");
        if (argc>1 && std::string(argv[1])=="--close22-owners") {
            if (ranks!=2) throw std::runtime_error("Close22 owner test needs two ranks");
            omp_set_num_threads(rank==0 ? 1 : 3);
            // Both ranks must observe the same choices, which differ between
            // the ranks for a panel of five. Reuse the independent LibRI
            // comparison after each complete solve.
            for (const auto* budget:{"0","1"}) {
                setenv("LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB",budget,1);
                verify<double>(rank,ranks,{2,3,1},false,5,{1,2});
                verify<double>(rank,ranks,{2,3,1},false,2,{periodic_detail::close22_walk_order,periodic_detail::close22_walk_order});
                verify<double>(rank,ranks,{2,3,1},false,11,{2,2});
            }
            // The default budget follows the team size, which differs here.
            unsetenv("LIBGDLA_PERIODIC_GW_CPU_CACHE_MIB");
            verify<double>(rank,ranks,{2,3,1},false,5,{1,2});
            MPI_Finalize();
            return 0;
        }
#if DDLA_HAS_GPU
        resident_slice_budget();
        spin_halo_lifetime();
        reduced_close22_schedule();
#endif
        check_real_coefficients();
        check_common_gw_plan();
        check_wx_panels();
        check_screening_order(rank,ranks);
        check_w_distribution(rank,ranks);
        if (!rank) { check_gw_cost(); row_placement(); even_split(); interleave_order(); close22_schedule(); receive_pool(); exchange_plan(); }
        const bool gpu=argc>1 && std::string(argv[1])=="--gpu";
        verify<double>(rank,ranks,{2,3,1},gpu); verify<std::complex<double>>(rank,ranks,{2,3,1},gpu);
        verify<double>(rank,ranks,{1,1,1},gpu,7,{-1,-1},true);
        verify<std::complex<double>>(rank,ranks,{1,1,1},gpu,7,{-1,-1},true);
        gw_stars<double>(rank,ranks,gpu);
        gw_stars<std::complex<double>>(rank,ranks,gpu);
        check_three_atom_real_folding(rank,ranks,gpu);
        mesh8(rank,ranks,gpu); wrapped_attachment(rank,ranks,gpu);
        if (!gpu) {
            check_stage_cache(rank,ranks);
            const char* pairing=std::getenv("LIBGDLA_PERIODIC_GW_PAIR");
            for (bool paired:{false,true}) {
                if (paired && pairing && std::string_view(pairing)=="0") continue;
                check_staged_panels<double>(rank,ranks,true,paired);
                check_staged_panels<std::complex<double>>(rank,ranks,false,paired);
                check_staged_panels<std::complex<double>>(rank,ranks,true,paired);
            }
            check_single_density_hermitian<double>(rank,ranks,false);
            check_single_density_hermitian<double>(rank,ranks,true);
            check_single_density_hermitian<std::complex<double>>(rank,ranks,false);
            check_single_density_hermitian<std::complex<double>>(rank,ranks,true);
            check_paired_cpu(rank,ranks);
            verify<double>(rank,ranks,{2,1,1},gpu); verify<std::complex<double>>(rank,ranks,{2,1,1},gpu);
            for (Cell period : {Cell{2,3,1},Cell{2,1,1}}) {
                schedule_invariance<double>(rank,ranks,period);
                schedule_invariance<std::complex<double>>(rank,ranks,period);
            }
        }
        if (gpu && ranks==1) {
#if DDLA_HAS_GPU
            check_batch_gemm<double>(MPI_COMM_WORLD);
            check_batch_gemm<std::complex<double>>(MPI_COMM_WORLD);
#endif
            streaming_panel<double>(rank,ranks); streaming_panel<std::complex<double>>(rank,ranks);
        }
#if DDLA_HAS_GPU
        if (gpu && (ranks==2 || ranks==4) && std::getenv("LIBGDLA_PERIODIC_GW_LAYOUT") &&
            std::string_view(std::getenv("LIBGDLA_PERIODIC_GW_LAYOUT"))=="row" &&
            std::getenv("LIBGDLA_PERIODIC_GW_COMPACT") &&
            std::string_view(std::getenv("LIBGDLA_PERIODIC_GW_COMPACT"))=="1" &&
            std::getenv("LIBGDLA_PERIODIC_GW_PAIR") &&
            std::string_view(std::getenv("LIBGDLA_PERIODIC_GW_PAIR"))=="1")
        {
            checked_spinor_pair(rank,ranks);
            checked_real_products(rank,ranks);
            sector_real_products(rank,ranks);
        }
#endif
#if DDLA_HAS_GPU
        const char* compact=std::getenv("LIBGDLA_PERIODIC_GW_COMPACT");
        if (gpu && GDLA_HAS_CHI0_KERNELS && !(compact && std::string_view(compact)=="0")) {
            const Basis wide{{3,5},{8,4}};
            // Sparse sums and short panels, then the packed C*G panels.
            real_single_density(rank,ranks,{2,3,1},ao,7,false);
            real_single_density(rank,ranks,{4,2,1},wide,5,true);
            real_single_density(rank,ranks,{7,3,1},wide,256,true);
        }
#endif
        // Unequal AO/aux dimensions and 21 translations exercise both panel
        // tails, transposed complex G and the four-rank Close22 return route.
        if (gpu && std::getenv("LIBGDLA_PERIODIC_GW_COMPACT")) {
            // Both contracted atoms have direct terms. Mix one and two C
            // images per output, unequal AO widths and a short last panel.
            verify<std::complex<double>>(rank,ranks,{4,2,1},gpu,5,{-1,-1},true,ao,true);
            // Different atoms with equal AO widths can share a fixed-W
            // Pair11 panel, even when their auxiliary bases differ.
            verify<double>(rank,ranks,{3,2,1},gpu,7,{-1,-1},true,{{3,2},{8,2}});
            // On one rank each fixed W sees 18 C images in nine panels.
            // Cross the eight-slot queue boundary and drain a short final
            // group, then replay with the signs reversed and compare both.
            verify<double>(rank,ranks,{3,3,1},gpu,2,{-1,-1},true,{{3,2},{8,2}});
            // A fixed W can close against different atoms with equal AO
            // widths. A five-job limit crosses a nine-image boundary
            // when the direct path skips images. Also exercise a short tail.
            verify<std::complex<double>>(rank,ranks,{3,3,1},gpu,5,{-1,-1},true,{{3,2},{8,2}},true);
            // Exercise slot reuse and a short final panel with complex data.
            verify<std::complex<double>>(rank,ranks,{3,3,1},gpu,3,{-1,-1},true,{{3,2},{8,2}});
            verify<double>(rank,ranks,{7,3,1},gpu,256,{-1,-1},true);
            verify<std::complex<double>>(rank,ranks,{7,3,1},gpu,256,{-1,-1},true);
        }
        if (gpu) {
            PeriodicGW<> gw(ao,aux);
            gw.use_gpu();
            bool api_rejected=false, env_rejected=false;
            try { gw.use_device_residency(false); }
            catch (const std::invalid_argument&) { api_rejected=true; }
            // A stale opt-out on just one rank must be rejected on every rank.
            constexpr const char* setting="LIBGDLA_PERIODIC_DEVICE_RESIDENCY";
            if (rank==0 && setenv(setting,"0",1)!=0) throw std::runtime_error("Cannot set residency opt-out");
            try { gw.set_parallel(MPI_COMM_WORLD,positions,lattice,{2,3,1}); }
            catch (const std::invalid_argument&) { env_rejected=true; }
            if (unsetenv(setting)!=0) throw std::runtime_error("Cannot clear residency setting");
            if (!api_rejected || !env_rejected) throw std::runtime_error("Obsolete GPU staging was accepted");
            if (ranks>1 && std::getenv("LIBGDLA_PERIODIC_GW_COMPACT")
                && std::string(std::getenv("LIBGDLA_PERIODIC_GW_COMPACT"))=="1") {
                constexpr const char* var="LIBGDLA_PERIODIC_GW_LAYOUT";
                const bool had=std::getenv(var)!=nullptr;
                const std::string previous=had ? std::getenv(var) : "";
                setenv(var,rank==0 ? "row":"auto",1);
                bool rejected=false;
                try { gw.set_parallel(MPI_COMM_WORLD,positions,lattice,{2,3,1}); }
                catch (const std::invalid_argument&) { rejected=true; }
                if (had) setenv(var,previous.c_str(),1);
                else unsetenv(var);
                if (!rejected) throw std::runtime_error("Inconsistent GW placement was accepted");
                setenv(var,"invalid",1);
                rejected=false;
                try { gw.set_parallel(MPI_COMM_WORLD,positions,lattice,{2,3,1}); }
                catch (const std::invalid_argument&) { rejected=true; }
                if (had) setenv(var,previous.c_str(),1);
                else unsetenv(var);
                if (!rejected) throw std::runtime_error("Unknown GW placement was accepted");
            }
            if (!rank) std::cout<<"periodic GPU staging opt-outs rejected"<<std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<std::endl; MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
}

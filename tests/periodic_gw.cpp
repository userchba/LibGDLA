#include <gdla/contractions.hpp>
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
Input<T> fixture(int f,int rank,int ranks,Cell period,bool split) {
    Input<T> result;
    int id=0;
    for (auto [a,p] : ao) for (auto [b,q] : ao)
        for (int x=0;x<period[0];++x) for (int y=0;y<period[1];++y,++id) {
            if ((id+f*3)%7==4) continue;
            RI::Shape_Vector shape{p,q};
            if (f==0) shape={aux.at(a),p,q};
            if (f==1) shape={aux.at(a),aux.at(b)};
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
void verify(int rank,int ranks,Cell period,bool gpu,std::size_t panel=7,
            std::array<int,2> expected={-1,-1}) {
    auto field=[&](int f){ return fixture<T>(f,rank,ranks,period,true); };
    PeriodicGW<T> gw(ao,aux,panel);
    gw.use_gpu(gpu);
    gw.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    gw.set_Cs(field(0),.15,"c"); gw.set_Ws(field(1),.15,"w"); gw.set_Gs(field(2),.15,"g");
    const bool check_choices=expected[0]>=0;
    if (check_choices) recording.emplace();
    gw.cal_Sigmas({"c","w","g"});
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
        original.set_Cs(fixture<T>(0,0,1,period,false),.15);
        original.set_Ws(fixture<T>(1,0,1,period,false),.15);
        original.set_Gs(fixture<T>(2,0,1,period,false),.15);
        original.cal_Sigmas();
        ref=std::move(original.Sigmas);
    }
    double error=0;
    int bad=0;
    std::size_t local=0;
    for (auto [a,p] : ao) for (auto [b,q] : ao)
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
        api.use_atom_pairs(ao,aux);
        api.use_gpu(gpu);
        api.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        api.set_Cs(field(0),.15); api.set_Ws(field(1),.15); api.set_Gs(field(2),.15);
        api.cal_Sigmas();
        if (api.Sigmas.size()!=gw.Sigmas.size()) bad=1;
        for (const auto& [a,row] : gw.Sigmas) for (const auto& [br,t] : row) {
            auto& got=api.Sigmas[a][br];
            if (got.empty() || (got-t).norm(2)>1e-10) bad=1;
        }
    }
    if (gpu) {
        auto previous=gw.Sigmas;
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
    for (int team : {2,3,7}) {
        auto actual=terms;
        OutputLanes lanes(actual);
        const auto chunk=close22_chunk(actual,lanes,data,basis,basis,0,4,team);
        const std::size_t want=team==2 ? 4 : team==3 ? 2 : 1;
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
// Each stage has 257^2 terms on one rank, just over the topology cache limit.
void streaming_panel(int rank,int ranks) {
    constexpr int cells=257;
    PeriodicGW<> gw({{0,1}},{{0,1}},256);
    gw.use_device_residency();
    gw.set_parallel(MPI_COMM_WORLD,{{0,{}}},lattice,{cells,1,1});
    Native c,w,g;
    for (int i=rank;i<cells;i+=ranks) {
        auto key=std::make_pair(0,Cell{i,0,0});
        RI::Tensor<double> coeff({1,1,1}), scalar({1,1});
        coeff.ptr()[0]=scalar.ptr()[0]=1;
        c[0][key]=coeff; w[0][key]=scalar; g[0][key]=scalar;
    }
    gw.set_Cs(c,0); gw.set_Ws(w,0); gw.set_Gs(g,0);
    gw.cal_Sigmas();
    int blocks=0;
    double error=0;
    for (auto& row:gw.Sigmas) for (auto& entry:row.second) {
        ++blocks;
        error=std::max(error,std::abs(entry.second.ptr()[0]-4.*cells*cells));
    }
    MPI_Allreduce(MPI_IN_PLACE,&blocks,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (blocks!=cells || error!=0) MPI_Abort(MPI_COMM_WORLD,5);
    if (!rank) std::cout<<"streaming outputs="<<blocks<<" max_abs="<<error<<std::endl;
}

}
int main(int argc,char** argv) {
    int level,rank,ranks;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_MULTIPLE,&level);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    try {
        if (level<MPI_THREAD_MULTIPLE) throw std::runtime_error("LibRI reference needs MPI_THREAD_MULTIPLE");
        if (argc>1 && std::string(argv[1])=="--close22-owners") {
            if (ranks!=2) throw std::runtime_error("Close22 owner test needs two ranks");
            omp_set_num_threads(rank==0 ? 1 : 3);
            // Both ranks must observe the same two different choices. Reuse
            // the independent LibRI comparison after each complete solve.
            verify<double>(rank,ranks,{2,3,1},false,3,{periodic_detail::close22_walk_order,1});
            verify<double>(rank,ranks,{2,3,1},false,6,{4,2});
            MPI_Finalize();
            return 0;
        }
        check_screening_order(rank,ranks);
        if (!rank) { even_split(); interleave_order(); close22_schedule(); receive_pool(); }
        const bool gpu=argc>1 && std::string(argv[1])=="--gpu";
        verify<double>(rank,ranks,{2,3,1},gpu); verify<std::complex<double>>(rank,ranks,{2,3,1},gpu);
        mesh8(rank,ranks,gpu); wrapped_attachment(rank,ranks,gpu);
        if (!gpu) {
            verify<double>(rank,ranks,{2,1,1},gpu); verify<std::complex<double>>(rank,ranks,{2,1,1},gpu);
            for (Cell period : {Cell{2,3,1},Cell{2,1,1}}) {
                schedule_invariance<double>(rank,ranks,period);
                schedule_invariance<std::complex<double>>(rank,ranks,period);
            }
        }
        if (gpu && ranks==1) streaming_panel(rank,ranks);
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
            if (!rank) std::cout<<"periodic GPU staging opt-outs rejected"<<std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<std::endl; MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
}

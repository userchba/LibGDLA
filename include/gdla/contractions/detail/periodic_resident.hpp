// Persistent numerical inputs and owner-local outputs for periodic GPU CWCG.
#pragma once
#include "periodic_gpu.hpp"
#include "periodic_ccl.hpp"
#include <memory>

namespace gdla::contractions::periodic_detail {

template<class T>
class ResidentGW {
    using Engine=PeriodicDevice<T>;
    using View=typename Engine::View;
    using Stores=std::array<const Store<T>*,5>;
    using PeerKeys=std::map<int,std::set<Key>>;
    enum Slot { Coeff, Screened, Green, Left, Right, Pair, Sigma };
    static constexpr std::array<Stage,7> stages{Stage::LeftCG,Stage::Close22,Stage::Close21,
        Stage::RightCG,Stage::Close12,Stage::Pair11,Stage::Close11};
    static Slot output_slot(Stage s) {
        if (s==Stage::LeftCG) return Left;
        if (s==Stage::RightCG) return Right;
        if (s==Stage::Pair11) return Pair;
        return Sigma;
    }
    static Slot input_slot(Field f,Stage s) {
        if (f==X) return s==Stage::Close12 ? Right : Left;
        if (f==H) return Pair;
        return static_cast<Slot>(f);
    }
    static Field field(Slot s) {
        if (s==Left || s==Right) return X;
        if (s==Pair) return H;
        if (s==Sigma) return G;
        return static_cast<Field>(s);
    }
    struct Route {
        PeerKeys send,recv;
        void add(const Key& k,int from,int dest,int rank) {
            if (from==dest) return;
            if (rank==from) send[dest].insert(k);
            if (rank==dest) recv[from].insert(k);
        }
    };
public:
    struct Arena {
        struct Block { std::size_t offset; RI::Shape_Vector dims; int size; };
        ddla::vector<T> values;
        std::map<Key,Block> blocks;
        std::size_t length=0;
        explicit Arena(gpu::Queue q):values(q) {}
        void add(const Key& k,RI::Shape_Vector dims,int layouts=1) {
            const int n=count(dims);
            if (std::size_t(n)>(values.max_size()-length)/layouts)
                throw std::length_error("Resident GW arena exceeds addressable storage");
            blocks.emplace(k,Block{length,std::move(dims),n});
            length+=std::size_t(layouts)*n;
        }
        View view(const Key& k,int layout=0) {
            const auto& b=blocks.at(k);
            return {values.data()+b.offset+std::size_t(layout)*b.size,b.dims};
        }
        std::vector<T> download() const {
            std::vector<T> host(length);
            gpu::download(length,values.data(),host.data(),values.handle());
            gpu::sync(values.handle());
            return host;
        }
    };
    using Inputs=std::array<Arena*,3>;
private:
    std::unique_ptr<Engine> engine_;
    std::unique_ptr<PeriodicCCL,decltype(&destroy_periodic_ccl)> ccl_{nullptr,&destroy_periodic_ccl};
    MPI_Comm comm_;
    int rank_,ranks_;
    Cell period_;
    Basis ao_,aux_;
    const std::size_t limit_;
    std::array<Directory,7> owners_;
    std::array<Route,6> routes_;
    std::array<std::vector<Term>,7> work_;
    std::array<bool,7> streaming_{};
    std::array<const Arena*,3> sources_{};
    std::array<std::unique_ptr<Arena>,3> halos_;
    std::unique_ptr<Arena> sigma_;
    bool planned_=false;
    std::unique_ptr<Arena> arena() { return std::make_unique<Arena>(engine_->queue()); }

    template<class Emit> void walk(Stage s,Emit emit) const {
        const auto src=input_slot(operands(s).field[0],s);
        visit(s,owners_[Coeff],owners_[Screened],owners_[Green],owners_[src],period_,emit);
    }

    // Each round rotates a fixed-size block on the DDLA grid. This moves
    // all peers for the same displacement with one collective device copy.
    void exchange_packets(const std::vector<unsigned long long>& all_sizes,
                          const std::vector<std::size_t>& send_offsets,
                          const std::vector<std::size_t>& recv_offsets,
                          const ddla::vector<T>& outgoing,Arena& halo,Verdict& verdict) {
        auto queue=engine_->queue();
        int rows,cols,row,col;
        ddla::ddlaGetGridDims(queue,rows,cols);
        ddla::ddlaGetGridCoords(queue,row,col);
        const auto limit=std::size_t(INT_MAX/rows);
        const auto at=[&](int source,int dest){return all_sizes[std::size_t(source)*ranks_+dest];};
        ddla::vector<T> send_scratch(queue),recv_scratch(queue);
        for (int dr=0;dr<rows;++dr) for (int dc=0;dc<cols;++dc) {
            if (dr==0 && dc==0) continue;
            std::size_t width=0;
            for (int source=0;source<ranks_;++source) {
                int sr,sc;
                ddla::ddlaRankToRc(queue,source,sr,sc);
                const int dest=ddla::ddlaRcToRank(queue,(sr+dr)%rows,(sc+dc)%cols);
                width=std::max(width,std::size_t(at(source,dest)));
            }
            if (!width) continue;
            const int send_peer=ddla::ddlaRcToRank(queue,(row+dr)%rows,(col+dc)%cols);
            const int recv_peer=ddla::ddlaRcToRank(queue,(row+rows-dr)%rows,(col+cols-dc)%cols);
            const std::size_t send_size=at(rank_,send_peer),recv_size=at(recv_peer,rank_);
            for (std::size_t offset=0;offset<width;) {
                const int n=int(std::min(limit,width-offset));
                const auto ns=offset<send_size ? std::min<std::size_t>(n,send_size-offset) : 0;
                const auto nr=offset<recv_size ? std::min<std::size_t>(n,recv_size-offset) : 0;
                const T* send=nullptr;
                T* recv=nullptr;
                std::array<int,ddla::DDLA_DLEN_> a{},c{};
                verdict.run([&] {
                    if (ns==std::size_t(n)) {
                        send=outgoing.data()+send_offsets[send_peer]+offset;
                    } else {
                        send_scratch.resize(n);
                        if (ns) ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue,send_scratch.data(),
                            outgoing.data()+send_offsets[send_peer]+offset,gpu::bytes<T>(ns)));
                        ddla::DDLA_CHECK(ddla::ddlaMemset(queue,send_scratch.data()+ns,0,gpu::bytes<T>(n-ns)));
                        send=send_scratch.data();
                    }
                    if (nr==std::size_t(n)) recv=halo.values.data()+recv_offsets[recv_peer]+offset;
                    else { recv_scratch.resize(n); recv=recv_scratch.data(); }
                    ddla::DDLA_CHECK(ddla::ddlaDescInit(a.data(),queue,n*rows,cols,n,1,0,0));
                    ddla::DDLA_CHECK(ddla::ddlaDescInit(c.data(),queue,n*rows,cols,n,1,dr,dc));
                });
                verdict.agree();
                verdict.run([&] {
                    ddla::pgeadd<T>(queue,'N','N',n*rows,cols,T(1),send,1,1,a.data(),
                                    T{},recv,1,1,c.data(),recv,1,1,c.data());
                    if (nr && nr<std::size_t(n)) ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue,
                        halo.values.data()+recv_offsets[recv_peer]+offset,recv,gpu::bytes<T>(nr)));
                });
                verdict.agree();
                offset+=n;
            }
        }
        verdict.run([&] { gpu::sync(queue); });
        verdict.agree();
    }

    std::unique_ptr<Arena> exchange(Slot s,const Arena& local,Verdict& verdict) {
        const auto& route=routes_[s];
        const int layouts=s==Coeff ? 3 : 1;
        std::unique_ptr<Arena> halo;
        auto queue=engine_->queue();
        ddla::vector<T> outgoing(queue);
        std::vector<unsigned long long> sizes,all_sizes;
        std::vector<std::size_t> send_offsets,recv_offsets,recv_sizes;
        verdict.run([&] {
            halo=arena();
            if (ranks_==1) return;
            sizes.resize(ranks_);
            if (ccl_) recv_sizes.resize(ranks_);
            else all_sizes.resize(std::size_t(ranks_)*ranks_);
            send_offsets.resize(ranks_); recv_offsets.resize(ranks_);
            for (const auto& [peer,keys]:route.recv) {
                recv_offsets[peer]=halo->length;
                for (const auto& k:keys) halo->add(k,shape(field(s),k,ao_,aux_),layouts);
                if (ccl_) recv_sizes[peer]=halo->length-recv_offsets[peer];
            }
            halo->values.resize(halo->length);
            std::size_t total=0;
            for (const auto& [peer,keys]:route.send) {
                send_offsets[peer]=total;
                for (const auto& k:keys) {
                    const auto n=std::size_t(local.blocks.at(k).size)*layouts;
                    if (n>outgoing.max_size()-total) throw std::length_error("Periodic GW send buffer too large");
                    total+=n;
                }
                sizes[peer]=total-send_offsets[peer];
            }
            outgoing.resize(total);
            for (const auto& [peer,keys]:route.send) {
                auto offset=send_offsets[peer];
                for (const auto& k:keys) {
                    const auto& b=local.blocks.at(k);
                    const auto n=std::size_t(b.size)*layouts;
                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue,outgoing.data()+offset,
                                                       local.values.data()+b.offset,gpu::bytes<T>(n)));
                    offset+=n;
                }
            }
            gpu::sync(queue);
        });
        verdict.agree();
        if (ranks_==1) return halo;
        if (ccl_) {
            std::vector<PeriodicCCLTransfer> sends,recvs;
            verdict.run([&] {
                sends.reserve(route.send.size());
                for (const auto& [peer,keys]:route.send)
                    if (sizes[peer]) sends.push_back({peer,outgoing.data()+send_offsets[peer],
                                                     gpu::bytes<T>(sizes[peer])});
                recvs.reserve(route.recv.size());
                for (const auto& [peer,keys]:route.recv)
                    if (recv_sizes[peer]) recvs.push_back({peer,halo->values.data()+recv_offsets[peer],
                                                          gpu::bytes<T>(recv_sizes[peer])});
            });
            verdict.agree();
            verdict.run([&] {
                exchange_periodic_ccl(ccl_.get(),ddla::ddlaGetStream(queue),
                                      sends.data(),sends.size(),recvs.data(),recvs.size());
                gpu::sync(queue);
            });
            verdict.agree();
            return halo;
        }
        MPI_Allgather(sizes.data(),ranks_,MPI_UNSIGNED_LONG_LONG,
                      all_sizes.data(),ranks_,MPI_UNSIGNED_LONG_LONG,comm_);
        exchange_packets(all_sizes,send_offsets,recv_offsets,outgoing,*halo,verdict);
        return halo;
    }

    void load_halo(Slot s,const Arena& local,Verdict& verdict) {
        if (sources_[s]==&local) return;
        halos_[s]=exchange(s,local,verdict);
        sources_[s]=&local;
    }
    std::unique_ptr<Arena> zero_output(Slot s) {
        auto out=arena();
        for (const auto& [k,r]:owners_[s])
            if (r==rank_) out->add(k,shape(field(s),k,ao_,aux_));
        out->values.resize(out->length);
        if (out->length) ddla::DDLA_CHECK(ddla::ddlaMemset(engine_->queue(),out->values.data(),
                                                          0,gpu::bytes<T>(out->length)));
        return out;
    }
public:
    ResidentGW(std::unique_ptr<Engine> engine,MPI_Comm comm,int rank,int ranks,Cell period,
               const Basis& ao,const Basis& aux,std::size_t limit)
        :engine_(std::move(engine)),comm_(comm),rank_(rank),ranks_(ranks),period_(period),ao_(ao),aux_(aux),limit_(limit) {}

    void initialize_transport() {
        if (ddla::ddlaGetCommunication(engine_->queue())==ddla::DdlaCommunication::CCL)
            ccl_.reset(create_periodic_ccl(comm_));
    }

    std::unique_ptr<Arena> upload_input(Field f,const Store<T>& store) {
        auto input=arena();
        for (const auto& [k,tile]:store.local) input->add(k,tile.shape,f==C ? 3 : 1);
        std::vector<T> packed(input->length);
        for (const auto& [k,b]:input->blocks) {
            const auto* src=store.local.at(k).ptr();
            auto* dst=packed.data()+b.offset;
            Engine::pack(dst,src,b.dims,Stage::LeftCG,f);
            if (f==C) {
                Engine::pack(dst+b.size,src,b.dims,Stage::Close22,C);
                Engine::pack(dst+2*std::size_t(b.size),src,b.dims,Stage::Close21,C);
            }
        }
        engine_->upload(packed,input->values);
        gpu::sync(engine_->queue());
        return input;
    }

    bool matches(const Stores& stores) const {
        return planned_ && owners_[Coeff]==stores[C]->owner && owners_[Screened]==stores[W]->owner
                        && owners_[Green]==stores[G]->owner;
    }
    void discard(const Arena* input) {
        for (std::size_t i=0;i<sources_.size();++i) if (sources_[i]==input) {
            halos_[i].reset(); sources_[i]=nullptr;
        }
    }
    void clear_result() { sigma_.reset(); }
    void plan(const Stores& stores,Directory left,Directory right,Directory h,Directory sigma,Verdict& verdict) {
        planned_=false;
        verdict.run([&] {
            for (auto& input:halos_) input.reset();
            sources_.fill(nullptr);
            owners_={stores[C]->owner,stores[W]->owner,stores[G]->owner,std::move(left),
                     std::move(right),std::move(h),std::move(sigma)};
            routes_={}; work_={}; streaming_.fill(false);
            // Cache small topologies. For larger stages regenerate local work by
            // visiting the sparse directories, retaining at most one numerical panel.
            constexpr std::size_t max_cached_stage_terms=65536;
            for (auto s:stages) {
                const auto ops=operands(s);
                const auto& dest=owners_[output_slot(s)];
                auto index=static_cast<std::size_t>(s);
                walk(s,[&](const Term& t) {
                    auto it=dest.find(t.out);
                    if (it==dest.end()) return;
                    for (int i=0;i<ops.count;++i) {
                        auto slot=input_slot(ops.field[i],s);
                        routes_[slot].add(t.input[i],owners_[slot].at(t.input[i]),it->second,rank_);
                    }
                    if (it->second!=rank_ || streaming_[index]) return;
                    if (work_[index].size()==max_cached_stage_terms) {
                        std::vector<Term>().swap(work_[index]); streaming_[index]=true;
                    } else work_[index].push_back(t);
                });
            }
        });
        verdict.agree();
        planned_=true;
    }
    // Collective. A failure on any rank throws on every rank and drops the
    // cached plan and inputs, so the next call rebuilds them consistently.
    void run(const Inputs& inputs,Verdict& verdict) {
        try {
            for (auto s:{Coeff,Screened,Green}) load_halo(s,*inputs[s],verdict);
            verdict.run([&]{ sigma_=zero_output(Sigma); });
            std::unique_ptr<Arena> intermediate,halo;
            for (auto s:stages) {
                auto dest=output_slot(s);
                verdict.run([&] {
                    if (dest!=Sigma) {
                        halo.reset(); intermediate.reset();
                        intermediate=zero_output(dest);
                    }
                    Arena& output=dest==Sigma ? *sigma_ : *intermediate;
                    auto target=[&](const Key& k){return output.view(k);};
                    auto input=[&](Field f,const Key& k)->View {
                        auto slot=input_slot(f,s);
                        if (slot<=Green) {
                            int layout=f!=C ? 0 : s==Stage::Close22 ? 1 :
                                       (s==Stage::Close21 || s==Stage::Close12) ? 2 : 0;
                            return owners_[slot].at(k)==rank_ ? inputs[slot]->view(k,layout) : halos_[slot]->view(k,layout);
                        }
                        return owners_[slot].at(k)==rank_ ? intermediate->view(k) : halo->view(k);
                    };
                    std::map<Key,std::vector<const Term*>> groups;
                    std::size_t jobs=0;
                    auto flush=[&] {
                        engine_->products(s,groups,jobs,input,target);
                        groups.clear(); jobs=0;
                    };
                    auto add=[&](const Term& t) {
                        groups[t.out].push_back(&t);
                        if (++jobs==limit_) flush();
                    };
                    auto index=static_cast<std::size_t>(s);
                    if (streaming_[index]) {
                        std::vector<Term> panel;
                        panel.reserve(limit_);
                        walk(s,[&](const Term& t) {
                            auto it=owners_[dest].find(t.out);
                            if (it==owners_[dest].end() || it->second!=rank_) return;
                            panel.push_back(t); add(panel.back());
                            if (!jobs) panel.clear();
                        });
                        flush();
                    } else {
                        for (const auto& t:work_[index]) add(t);
                        flush();
                    }
                });
                if (dest!=Sigma) {
                    verdict.agree();
                    halo=exchange(dest,*intermediate,verdict);
                }
            }
            verdict.run([&]{ gpu::sync(engine_->queue()); });
            verdict.agree();
        } catch (...) {
            planned_=false;
            for (auto& input:halos_) input.reset();
            sources_.fill(nullptr);
            sigma_.reset();
            throw;
        }
    }
    template<class Visit> void visit_result(Visit visit) const {
        if (!sigma_) return;
        for (const auto& [k,b]:sigma_->blocks)
            visit(k[0],k[1],cell(k),b.dims,static_cast<const T*>(sigma_->values.data()+b.offset));
    }
    Native<T> download_result() const {
        Native<T> result;
        if (!sigma_) return result;
        auto data=sigma_->download();
        for (const auto& [k,b]:sigma_->blocks) {
            RI::Tensor<T> tile(b.dims);
            std::copy_n(data.data()+b.offset,b.size,tile.ptr());
            result[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(tile));
        }
        return result;
    }
};
} // namespace gdla::contractions::periodic_detail

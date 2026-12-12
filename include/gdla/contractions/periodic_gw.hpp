// Image-resolved, single-owner periodic CWCG, real or complex BLAS.
#pragma once
#include "detail/periodic_products.hpp"
#include <memory>
#include <iterator>
#include <cstdlib>
#include <string_view>
#include <valarray>
#include <unordered_map>
#include <ddla/ddla_config.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if DDLA_HAS_GPU
#include "detail/periodic_resident.hpp"
#endif

namespace gdla::contractions {
namespace periodic_detail {
struct Comm {
    MPI_Comm value = MPI_COMM_NULL;
    Comm() = default;
    Comm(const Comm&) = delete;
    ~Comm() {
        if (value==MPI_COMM_NULL) return;
        int finished;
        MPI_Finalized(&finished);
        if (!finished) MPI_Comm_free(&value);
    }
};

// One linked list of indices per output, in first-appearance order.
// The links become the old-to-new permutation as each index is consumed.
class OutputLanes {
    std::vector<std::size_t> heads_,next_;
public:
    explicit OutputLanes(const std::vector<Term>& terms) : next_(terms.size(),terms.size()) {
        std::map<Key,std::size_t> tail;
        for (std::size_t i=0;i<terms.size();) {
            // In Close22 each output is already one contiguous run.
            const auto first=i++;
            while (i<terms.size() && terms[i].out==terms[first].out) {
                next_[i-1]=i;
                ++i;
            }
            const auto [it,fresh]=tail.try_emplace(terms[first].out,i-1);
            if (fresh) heads_.push_back(first);
            else {
                next_[it->second]=first;
                it->second=i-1;
            }
        }
    }
    const std::vector<std::size_t>& heads() const { return heads_; }
    // Consume each lane in order, dropping exhausted lanes after each round.
    template<class Emit>
    void walk(std::size_t chunk,Emit emit) const {
        auto active=heads_;
        while (!active.empty()) {
            std::size_t kept=0;
            for (std::size_t i : active) {
                for (std::size_t k=0;k<chunk && i!=next_.size();++k) {
                    const auto current=i;
                    i=next_[current];
                    emit(current);
                }
                if (i!=next_.size()) active[kept++]=i;
            }
            active.resize(kept);
        }
    }
    void apply(std::vector<Term>& terms,std::size_t chunk) {
        std::size_t pos=0;
        walk(chunk,[&](std::size_t i){ next_[i]=pos++; });
        for (std::size_t i=0;i<terms.size();++i) {
            while (next_[i]!=i) {
                const auto j=next_[i];
                std::swap(terms[i],terms[j]);
                std::swap(next_[i],next_[j]);
            }
        }
    }
};

inline void interleave_outputs(std::vector<Term>& terms) {
    OutputLanes(terms).apply(terms,1);
}

// Zero identifies the unmodified term stream. It is never a lane width.
inline constexpr int close22_walk_order=0;

// Close22 has one W per output. A wider turn can save repeated transfers
// of a remote W, at the expense of C/X reuse and independent output tiles.
// Score exactly the same owner slices and remote references as run_batch.
template<class T>
std::size_t close22_chunk(const std::vector<Term>& terms,const OutputLanes& lanes,
                          const std::array<const Store<T>*,5>& data,const Basis& ao,
                          const Basis& aux,int owner,std::size_t batches,std::size_t team) {
    if (batches<2 || terms.size()<=batches) return 1;
    const bool remote_w=std::any_of(lanes.heads().begin(),lanes.heads().end(),
        [&](std::size_t i){ return data[W]->owner.at(terms[i].out)!=owner; });
    // In Close22 each W forms one run with distinct X and C keys. If all
    // runs start on panel boundaries, walk order has no X/C reuse. Keep
    // the local-W fast path for aligned panels (including MgO k444).
    if (!remote_w && terms.size()%batches==0) {
        const std::size_t panel=terms.size()/batches;
        if (std::all_of(lanes.heads().begin(),lanes.heads().end(),
                        [&](std::size_t i){ return i%panel==0; })) return 1;
    }

    // Resolve ownership and dimensions only once per distinct operand.
    // The last panel stamp deduplicates a tile without a per-batch allocation.
    struct Ref { std::size_t stamp=0; int elements=0; };
    struct Hash {
        std::size_t operator()(const Key& k) const noexcept {
            std::size_t h=0;
            for (int x : k) h=h*1000003u+static_cast<unsigned>(x);
            return h;
        }
    };
    std::array<std::unordered_map<Key,Ref,Hash>,3> refs;
    const auto ops=operands(Stage::Close22);
    std::size_t stamp=0;
    std::size_t best=1,required=0;
    std::uint64_t best_elements=0;
    for (int chunk : {1,2,4,close22_walk_order}) {
        if (!remote_w && (chunk==2 || chunk==4)) continue;
        EvenSplit split(terms.size(),batches);
        std::size_t pos=0,end=0,eligible=0;
        std::uint64_t elements=0;
        std::size_t outputs=0;
        auto score=[&](std::size_t index) {
            if (pos==end) {
                end=split.advance();
                ++stamp;
                outputs=0;
            }
            const auto& t=terms[index];
            for (int i=0;i<ops.count;++i) {
                const auto f=ops.field[i];
                const auto& k=t.input[i];
                const auto [it,fresh]=refs[i].try_emplace(k);
                auto& ref=it->second;
                if (fresh && data[f]->owner.at(k)!=owner)
                    ref.elements=count(shape(f,k,ao,aux));
                if (ref.stamp==stamp) continue;
                ref.stamp=stamp;
                elements+=ref.elements;
                if (f==W) ++outputs; // In Close22 the W key is the output key.
            }
            if (++pos==end && outputs>=team) ++eligible;
        };
        if (chunk==close22_walk_order) {
            for (std::size_t i=0;i<terms.size();++i) score(i);
        } else {
            lanes.walk(chunk,score);
        }
        if (chunk==1) required=eligible;
        if (chunk==1 || (eligible>=required && elements<best_elements)) {
            best_elements=elements;
            best=chunk;
        }
    }
    return best;
}

// Stage-local payload, in elements. Active receives plus idle buffers never
// exceed twice the largest batch seen so far. Only idle buffers can be evicted.
template<class T>
class ReceivePool {
    using Buffer=std::shared_ptr<std::valarray<T>>;
    std::map<std::size_t,std::vector<Buffer>> spare_;
    std::size_t active_=0, largest_=0, live_=0;
public:
    Buffer acquire(std::size_t n) {
        active_+=n;
        largest_=std::max(largest_,active_);
        auto it=spare_.find(n);
        if (it!=spare_.end() && !it->second.empty()) {
            auto buffer=std::move(it->second.back());
            it->second.pop_back();
            return buffer;
        }
        // Evict largest idle tiles first to free space with few releases.
        while (live_+n>2*largest_) {
            auto last=std::prev(spare_.end());
            if (!last->second.empty()) {
                live_-=last->first;
                last->second.pop_back();
            }
            if (last->second.empty()) spare_.erase(last);
        }
        live_+=n;
        return std::make_shared<std::valarray<T>>(n);
    }
    // Called only after all MPI requests and all worker reads are complete.
    void release(Buffer buffer) {
        const auto n=buffer->size();
        spare_[n].push_back(std::move(buffer));
        active_-=n;
    }
    std::size_t live_elements() const { return live_; }
};

inline std::unique_ptr<Comm> duplicate_comm(MPI_Comm comm,Verdict& verdict) {
    std::unique_ptr<Comm> next;
    verdict.run([&] { next=std::make_unique<Comm>(); });
    verdict.agree();
    MPI_Comm_dup(comm,&next->value);
    return next;
}
} // namespace periodic_detail

template<class T=double>
class PeriodicGW {
    using Field = periodic_detail::Field;
    using Key = periodic_detail::Key;
    using Store = periodic_detail::Store<T>;
    using FieldKey = std::pair<Field,std::string>;
    struct Input : Store {
        explicit Input(Store&& store) : Store(std::move(store)) {}
#if DDLA_HAS_GPU
        std::unique_ptr<typename periodic_detail::ResidentGW<T>::Arena> device;
#endif
    };
    using Term = periodic_detail::Term;
    using Stage = periodic_detail::Stage;
    using Directory = periodic_detail::Directory;
    using Tile = RI::Tensor<T>;
public:
    using Basis = periodic_detail::Basis;
    using Cell = periodic_detail::Cell;
    using Position = std::array<double,3>;
    using Native = periodic_detail::Native<T>;
    Native Sigmas;
    // The panel limit counts terms per rank and batch on CPU and GPU.
    // All ranks must use the same setup, field names, thresholds and call order.
    PeriodicGW(Basis ao,Basis aux) : PeriodicGW(std::move(ao),std::move(aux),32) { default_panel_=true; }
    PeriodicGW(Basis ao,Basis aux,std::size_t panel_terms)
        : ao_(std::move(ao)),aux_(std::move(aux)),limit_(panel_terms) {}

    void use_gpu(bool enabled=true) {
        if (comm_) throw std::logic_error("Select the periodic backend before set_parallel");
        gpu_requested_=enabled;
        if (default_panel_) limit_=enabled ? 256 : 32;
    }

    // Kept as an alias for callers that explicitly selected device residency.
    void use_device_residency(bool enabled=true) {
        if (comm_) throw std::logic_error("Select periodic device residency before set_parallel");
        if (enabled) use_gpu();
        else if (gpu_requested_) throw std::invalid_argument("Periodic GPU GW requires device residency");
    }

    void set_parallel(MPI_Comm comm,const std::map<int,Position>& positions,
                      const std::array<Position,3>&,Cell period) {
        using namespace periodic_detail;
        int rank,ranks;
        MPI_Comm_rank(comm,&rank); MPI_Comm_size(comm,&ranks);
        bool ok = !ao_.empty() && ao_.size()==aux_.size() && positions.size()==ao_.size()
                  && limit_>0 && limit_<=INT_MAX/8 && ao_.size()<=INT_MAX/3;
        for (int extent : period) ok = ok && extent>0;
        Verdict verdict(comm);
        std::vector<int> spec,reference;
        verdict.run([&] {
            for (auto [a,n] : ao_) {
                ok = ok && positions.count(a) && aux_.count(a) && n && n<=INT_MAX;
                auto m = aux_.count(a) ? aux_.at(a) : 0;
                ok = ok && m && m<=INT_MAX;
                spec.insert(spec.end(),{a,int(n),int(m)});
            }
            reference=spec;
        });
        verdict.agree();
        require(comm,ok,"Invalid periodic GW basis, period or panel size");
        int size=int(spec.size());
        MPI_Bcast(&size,1,MPI_INT,0,comm);
        require(comm,std::size_t(size)==spec.size(),"Inconsistent periodic GW atom count");
        MPI_Bcast(reference.data(),size,MPI_INT,0,comm);
        if (gpu_requested_) {
            const char* setting=std::getenv("LIBGDLA_PERIODIC_DEVICE_RESIDENCY");
            ok=!setting || std::string_view(setting)=="1";
        }
        require(comm,ok,"Periodic GPU GW requires device residency; unset LIBGDLA_PERIODIC_DEVICE_RESIDENCY");
        auto panel_terms=limit_;
        if (gpu_requested_ && default_panel_) {
            // A term needs at most two tiles of max_aux * max_ao^2 scalars.
            // Widen small-tile panels within 64 MiB of temporary and partial products.
            std::size_t max_ao=1,max_aux=1;
            for (const auto& [atom,n]:ao_) {
                max_ao=std::max(max_ao,n);
                max_aux=std::max(max_aux,aux_.at(atom));
            }
            const auto fitting=(64u << 20)/sizeof(T)/2/max_aux/max_ao/max_ao;
            panel_terms=std::clamp<std::size_t>(fitting,limit_,1024);
        }
        std::array<int,5> config{period[0],period[1],period[2],int(panel_terms),int(gpu_requested_)}, root=config;
        MPI_Bcast(root.data(),int(root.size()),MPI_INT,0,comm);
        require(comm,root==config && reference==spec,"Inconsistent periodic GW setup across ranks");
        auto next=duplicate_comm(comm,verdict);
#if DDLA_HAS_GPU
        auto context=gpu_requested_ ? make_gpu_context(next->value, false) : nullptr;
        if (context) require(comm,ranks==1 || ddla::ddlaGetCommunication(context->queue())==ddla::DdlaCommunication::CCL,
                             "Multi-rank periodic GPU GW requires a CCL-enabled LibDDLA");
        std::unique_ptr<ResidentGW<T>> next_resident;
        verdict.run([&] {
            if (context) next_resident=std::make_unique<ResidentGW<T>>(
                std::make_unique<PeriodicDevice<T>>(context),next->value,rank,ranks,period,ao_,aux_,panel_terms);
        });
        verdict.agree();
        if (next_resident) next_resident->initialize_transport();
#else
        if (gpu_requested_) throw std::invalid_argument("Periodic GPU contractions require a GPU-enabled LibDDLA");
#endif
        fields_.clear(); // Device inputs must be destroyed before replacing their queue.
#if DDLA_HAS_GPU
        resident_=std::move(next_resident);
#endif
        comm_=std::move(next);
        rank_=rank; ranks_=ranks; period_=period;
        Sigmas.clear();
    }
    void set_symmetry(bool active,const std::map<std::pair<int,int>,std::set<Cell>>&) {
        if (active) throw std::invalid_argument("Periodic GW requires unrestricted output sectors");
    }
    void set_Cs(const Native& v,double t,const std::string& s="") { set(Field::C,v,t,s); }
    void set_Ws(const Native& v,double t,const std::string& s="") { set(Field::W,v,t,s); }
    void set_Gs(const Native& v,double t,const std::string& s="") { set(Field::G,v,t,s); }
    void free_Cs(const std::string& s="") { erase({Field::C,s}); }
    void free_Ws(const std::string& s="") { erase({Field::W,s}); }
    void free_Gs(const std::string& s="") { erase({Field::G,s}); }
    std::size_t local_input_bytes() const {
        std::size_t n=0;
        for (const auto& field : fields_)
            for (const auto& [k,owner] : field.second.owner)
                if (owner==rank_) n+=sizeof(T)*periodic_detail::count(
                    periodic_detail::shape(field.first.first,k,ao_,aux_));
        return n;
    }

    void cal_Sigmas(const std::array<std::string,3>& suffix={"","",""}) {
        calculate(suffix,true);
    }
    // Leave the completed owner-local Sigma on the device for GPU consumers.
    void cal_Sigmas_device(const std::array<std::string,3>& suffix={"","",""}) {
        if (!gpu_requested_ || !comm_) throw std::logic_error("Device output requires periodic device residency");
        calculate(suffix,false);
    }
    void download_Sigmas() {
#if DDLA_HAS_GPU
        if (resident_) { Sigmas=resident_->download_result(); return; }
#endif
        throw std::logic_error("Select periodic device residency before downloading Sigma");
    }
    // Borrowed, read-only pointers. Finish external device work before the next
    // calculation, set_parallel or solver destruction. Empty ranks get no callback.
    template<class Visit> void for_each_device_sigma(Visit visit) const {
#if DDLA_HAS_GPU
        if (resident_) { resident_->visit_result(visit); return; }
#endif
        throw std::logic_error("Device output requires periodic device residency");
    }
private:
    void calculate(const std::array<std::string,3>& suffix,bool download) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic GW needs set_parallel");
        std::array<const Store*,5> data{};
#if DDLA_HAS_GPU
        typename ResidentGW<T>::Inputs device_inputs{};
#endif
        for (auto f : {C,W,G}) {
            auto it=fields_.find({f,suffix[f]});
            require(comm_->value,it!=fields_.end(),"Missing periodic GW input field");
            data[f]=&it->second;
#if DDLA_HAS_GPU
            device_inputs[f]=it->second.device.get();
#endif
        }
        // Local failures are agreed before every exchange and before return.
        Verdict verdict(comm_->value);
#if DDLA_HAS_GPU
        // Sigma is cleared below and replaced only after every rank has its result.
        auto run_resident=[&] {
            resident_->run(device_inputs,verdict);
            Native result;
            verdict.run([&]{ if (download) result=resident_->download_result(); });
            verdict.agree();
            Sigmas.swap(result);
        };
        if (resident_) {
            resident_->clear_result();
            Sigmas.clear();
            if (resident_->matches(data)) {
                run_resident();
                return;
            }
        }
#endif
        if (data[C]->owner.empty() || data[W]->owner.empty() || data[G]->owner.empty()) {
            Sigmas.clear();
            return;
        }
        const Directory empty;
        auto walk=[&](Stage stage,const Directory& tmp,auto emit) {
            visit(stage,data[C]->owner,data[W]->owner,data[G]->owner,tmp,period_,emit);
        };
        Directory left,right,h;
        std::set<Key> outputs;
        Store sigma;
        verdict.run([&] {
            auto candidates=[&](Stage stage) {
                Directory keys;
                walk(stage,empty,[&](const Term& t){keys.try_emplace(t.out,-1);});
                return keys;
            };
            left=candidates(Stage::LeftCG); right=candidates(Stage::RightCG); h=candidates(Stage::Pair11);
            auto close_plan=[&](Stage stage,Directory& tmp) {
                walk(stage,tmp,[&](const Term& t){
                    outputs.insert(t.out);
                    tmp.at(t.input[0])=0; // This intermediate can reach a requested output.
                    if (stage!=Stage::Close11) {
                        const auto& x=t.input[0];
                        count({aux_.at(t.input[2][0]),ao_.at(x[0]),ao_.at(x[1])});
                    }
                });
            };
            close_plan(Stage::Close22,left); close_plan(Stage::Close21,left);
            close_plan(Stage::Close12,right); close_plan(Stage::Close11,h);
            if (outputs.empty()) return;
            auto place_stage=[&](const auto& keys,Field kind) {
                auto bytes=[&](const Key& k){return sizeof(T)*count(shape(kind,k,ao_,aux_));};
#if DDLA_HAS_GPU
                if (resident_) return place_3d(keys,ranks_,bytes);
#endif
                // The CPU balances bytes; interleaved batches keep every owner busy.
                return place(keys,ranks_,bytes);
            };
            auto assign_needed=[&](Directory& tmp,Field kind) {
                std::vector<Key> needed;
                for (const auto& [k,used] : tmp) if (used==0) needed.push_back(k);
                tmp=place_stage(needed,kind);
            };
            assign_needed(left,X); assign_needed(right,X); assign_needed(h,H);
            // Pair11 reorders (p,i,v), whose size can exceed either input tile.
            walk(Stage::Pair11,empty,[&](const Term& t){
                if (h.count(t.out)) count({ao_.at(t.input[0][0]),ao_.at(t.input[0][1]),aux_.at(t.input[1][1])});
            });
            sigma.owner=place_stage(outputs,G);
        });
        verdict.agree();
        // The directories are replicated, so every rank takes the same branch.
        if (outputs.empty()) { Sigmas.clear(); return; }
#if DDLA_HAS_GPU
        if (resident_) {
            resident_->plan(data,std::move(left),std::move(right),std::move(h),std::move(sigma.owner),verdict);
            run_resident();
            return;
        }
#endif
        outputs.clear();
        // Consecutive walk terms often share one output owner. Each batch takes an
        // equal slice of every owner's terms, so every owner with terms left
        // computes in each batch. Slices hold equal term counts, not equal costs,
        // and an owner with fewer terms than batches has empty slices. Each owner's
        // terms are normally dealt round-robin over outputs, preserving
        // per-output order. Close22 may retain the original stream to save
        // transfers. Close21 and Close12 keep walk order because consecutive
        // terms share one packed W-X product.
        auto evaluate=[&](Stage stage,const Directory& tmp,Store& target,Field kind) {
            if (target.owner.empty()) return;
            std::vector<std::vector<Term>> streams;
            std::vector<Term> batch;
            // Batch b takes terms [floor(n*b/batches), floor(n*(b+1)/batches)) of
            // each owner's n terms. Everything a batch needs is allocated before
            // the agreement, so a failure on one rank stops all ranks before any
            // exchange.
            std::vector<EvenSplit> splits;
            std::size_t batches=0;
            std::vector<int> chunks;
            int local_chunk=1;
            verdict.run([&] {
                streams.resize(static_cast<std::size_t>(ranks_));
                auto it=target.owner.end();
                walk(stage,tmp,[&](const Term& term){
                    // Close22 emits all contributions to one W together.
                    if (stage!=Stage::Close22 || it==target.owner.end() || it->first!=term.out)
                        it=target.owner.find(term.out);
                    if (it!=target.owner.end()) streams[static_cast<std::size_t>(it->second)].push_back(term);
                });
                for (const auto& s : streams) batches=std::max(batches,(s.size()+limit_-1)/limit_);
                if (stage==Stage::Close22) {
                    chunks.resize(ranks_);
                    int team=1;
#ifdef _OPENMP
                    team=omp_get_max_threads();
#endif
                    const auto& s=streams[rank_];
                    local_chunk=static_cast<int>(close22_chunk(s,OutputLanes(s),data,ao_,aux_,rank_,batches,team));
                } else if (stage!=Stage::Close21 && stage!=Stage::Close12) {
                    for (auto& s : streams) interleave_outputs(s);
                }
                std::size_t widest=0;
                for (const auto& s : streams) widest+=batches ? (s.size()+batches-1)/batches : 0;
                batch.reserve(widest);
                if (batches) {
                    splits.reserve(streams.size());
                    for (const auto& s : streams) splits.emplace_back(s.size(),batches);
                }
            });
            verdict.agree();
            if (stage==Stage::Close22) {
                // Each owner scores only its own terms. All senders follow the
                // same choices even if OpenMP team sizes differ across ranks.
                MPI_Allgather(&local_chunk,1,MPI_INT,chunks.data(),1,MPI_INT,comm_->value);
                verdict.run([&] {
                    for (int r=0;r<ranks_;++r) {
                        if (chunks[r]==close22_walk_order) continue;
                        OutputLanes(streams[r]).apply(streams[r],chunks[r]);
                    }
                });
                verdict.agree();
            }
            // Released with the stage, so it never holds another stage's tile shapes.
            ReceivePool<T> pool;
            for (std::size_t b=0;b<batches;++b) {
                for (std::size_t r=0;r<streams.size();++r) {
                    const auto first=streams[r].begin();
                    const auto from=static_cast<std::ptrdiff_t>(splits[r].end());
                    const auto to=static_cast<std::ptrdiff_t>(splits[r].advance());
                    batch.insert(batch.end(),first+from,first+to);
                }
                run_batch(stage,batch,data,target,kind,pool,verdict);
                batch.clear();
            }
        };
        // Each scope releases its numerical pair intermediate before the next is allocated.
        {
            Store x{std::move(left),{}};
            evaluate(Stage::LeftCG,empty,x,X); data[X]=&x;
            evaluate(Stage::Close22,x.owner,sigma,G); evaluate(Stage::Close21,x.owner,sigma,G);
        }
        {
            Store x{std::move(right),{}};
            evaluate(Stage::RightCG,empty,x,X); data[X]=&x;
            evaluate(Stage::Close12,x.owner,sigma,G);
        }
        {
            Store pairs{std::move(h),{}};
            evaluate(Stage::Pair11,empty,pairs,H); data[H]=&pairs;
            evaluate(Stage::Close11,pairs.owner,sigma,G);
        }
        // A failed call keeps the previous Sigma on every rank: each rank swaps
        // in its new Sigma only after all ranks have assembled theirs.
        Native result;
        verdict.run([&] {
            for (auto& [k,tile] : sigma.local) result[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(tile));
        });
        verdict.agree();
        Sigmas.swap(result);
    }
private:
    Basis ao_,aux_;
    std::size_t limit_;
    bool gpu_requested_=false,default_panel_=false;
    Cell period_{};
    int rank_=0,ranks_=0;
    std::unique_ptr<periodic_detail::Comm> comm_;
#if DDLA_HAS_GPU
    std::unique_ptr<periodic_detail::ResidentGW<T>> resident_;
#endif
    std::map<FieldKey,Input> fields_;

    void erase(const FieldKey& key) {
        const auto it=fields_.find(key);
        if (it==fields_.end()) return;
#if DDLA_HAS_GPU
        if (resident_) resident_->discard(it->second.device.get());
#endif
        fields_.erase(it);
    }
    void set(Field f,const Native& v,double t,const std::string& s) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic GW needs set_parallel");
        double root_threshold=t;
        MPI_Bcast(&root_threshold,1,MPI_DOUBLE,0,comm_->value);
        require(comm_->value,t==root_threshold,"Inconsistent or NaN periodic GW threshold");
        auto next=distribute(comm_->value,rank_,ranks_,period_,ao_,aux_,f,v,t);
        Verdict verdict(comm_->value);
        // Prepare map nodes off to the side so a failed allocation on one rank
        // leaves the previous input and its cached device halo valid everywhere.
        decltype(fields_) staged;
        verdict.run([&] {
            [[maybe_unused]] const auto it=staged.try_emplace(FieldKey{f,s},std::move(next)).first;
#if DDLA_HAS_GPU
            auto& input=it->second;
            if (resident_) {
                input.device=resident_->upload_input(f,input);
                input.local.clear();
            }
#endif
        });
        verdict.agree();
        erase(staged.begin()->first);
        fields_.merge(staged);
    }
    void run_batch(Stage stage,const std::vector<Term>& batch,const std::array<const Store*,5>& data,
                   Store& result,Field kind,periodic_detail::ReceivePool<T>& pool,
                   periodic_detail::Verdict& verdict) const {
        using namespace periodic_detail;
        using Ref=std::pair<Field,Key>;
        std::map<Ref,std::set<int>> targets;
        std::map<Ref,Tile> received;
        std::vector<MPI_Request> requests;
        const auto ops=operands(stage);
        // Every rank traverses identical refs and destinations. Tiles move from
        // the owner's tile straight into the receiver's tile, with no staging copy.
        verdict.run([&] {
            for (const Term& t : batch) {
                int target=result.owner.at(t.out);
                for (int i=0;i<ops.count;++i) {
                    Ref ref{ops.field[i],t.input[i]};
                    if (data[ref.first]->owner.at(ref.second)!=target) targets[ref].insert(target);
                }
            }
            std::size_t messages=0;
            for (const auto& [ref,destinations] : targets) {
                if (rank_==data[ref.first]->owner.at(ref.second)) messages+=destinations.size();
                else if (destinations.count(rank_)) {
                    const auto tile_shape=shape(ref.first,ref.second,ao_,aux_);
                    const auto n=static_cast<std::size_t>(count(tile_shape));
                    // MPI overwrites the entire tile, including on a shape change.
                    received.try_emplace(ref,Tile(tile_shape,pool.acquire(n)));
                    ++messages;
                }
            }
            requests.reserve(messages);
        });
        verdict.agree();
        // MPI preserves message order for each peer pair on this solver's private communicator.
        for (const auto& [ref,destinations] : targets) {
            const auto& [f,k]=ref;
            const int from=data[f]->owner.at(k);
            if (rank_==from) {
                const Tile& tile=data[f]->local.at(k);
                for (int to : destinations)
                    MPI_Isend(tile.ptr(),count(tile.shape),datatype<T>(),to,1,comm_->value,&requests.emplace_back());
            } else if (destinations.count(rank_)) {
                Tile& tile=received.at(ref);
                MPI_Irecv(tile.ptr(),count(tile.shape),datatype<T>(),from,1,comm_->value,&requests.emplace_back());
            }
        }
        // One MPI_Waitall takes at most INT_MAX requests.
        for (std::size_t i=0;i<requests.size();) {
            const int n=static_cast<int>(std::min<std::size_t>(requests.size()-i,INT_MAX));
            MPI_Waitall(n,requests.data()+i,MPI_STATUSES_IGNORE);
            i+=static_cast<std::size_t>(n);
        }
        verdict.run([&] {
            auto get=[&](Field f,const Key& k)->const Tile& {
                return data[f]->owner.at(k)==rank_ ? data[f]->local.at(k) : received.at({f,k});
            };
            std::map<Key,std::vector<const Term*>> groups;
            for (const Term& t : batch) if (result.owner.at(t.out)==rank_) groups[t.out].push_back(&t);
            std::vector<std::pair<Tile*,std::vector<const Term*>>> tasks;
            tasks.reserve(groups.size());
            for (auto& [k,terms] : groups) {
                auto& target=result.local.try_emplace(k,shape(kind,k,ao_,aux_)).first->second;
                tasks.emplace_back(&target,std::move(terms));
            }
            // Threads split output tiles only when each thread gets one; fewer
            // tiles run in order and let the BLAS thread each product.
#ifdef _OPENMP
            const bool split=tasks.size()>=static_cast<std::size_t>(omp_get_max_threads());
#else
            const bool split=false;
#endif
            std::exception_ptr worker_error;
            #pragma omp parallel if(split)
            {
                ProductScratch<T> scratch;
                #pragma omp for schedule(dynamic)
                for (std::size_t ti=0; ti<tasks.size(); ++ti) {
                    try {
                        auto& [target,terms]=tasks[ti];
                        for (const Term* t : terms) {
                            const Tile* third=ops.count==3 ? &get(ops.field[2],t->input[2]) : nullptr;
                            product(scratch,stage,t->input[1],get(ops.field[0],t->input[0]),
                                    get(ops.field[1],t->input[1]),third,*target);
                        }
                    } catch (...) {
                        #pragma omp critical(gdla_periodic_gw_cpu_failure)
                        {
                            if (!worker_error) worker_error=std::current_exception();
                        }
                    }
                }
            }
            if (worker_error) std::rethrow_exception(worker_error);
            for (auto& [ref,tile] : received) pool.release(std::move(tile.data));
        });
    }
};
} // namespace gdla::contractions

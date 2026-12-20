// Logical work and unique halo traffic of the four periodic GW attachments.
#pragma once
#include "periodic_loop3_core.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <cstdint>
#include <unordered_map>

namespace gdla::contractions::periodic_detail {

struct GwCostWeights {
    double flop, transfer_byte, local_byte, remote_byte;
};

struct GwRankCost {
    double flops=0, sent=0, received=0, local=0, remote=0;
    double seconds(const GwCostWeights& w) const {
        return flops*w.flop+(sent+received)*w.transfer_byte+
               local*w.local_byte+remote*w.remote_byte;
    }
};

struct GwCost {
    Placement placement;
    std::vector<GwRankCost> ranks;
    double critical_seconds=0, peak_intermediate_bytes=0;
};

// Evaluate the screened graph before packing/slicing. Count a remote tile
// once per destination and field, including separate left and right X.
// The paired path shares C^T W. Repacking, padding, retransmission and
// executor-specific reuse of W-X are deliberately outside this model.
template<class T>
GwCost gw_cost(Placement policy,int ranks,const GwCostWeights& weights,
               const Basis& ao,const Basis& aux,Cell period,bool paired,
               const Directory& c,const Directory& w,const Directory& g,
               const Directory& left,const Directory& right,const Directory& h,
               const Directory& sigma) {
    using S=Loop3Stage;
    GwCost cost{policy,std::vector<GwRankCost>(ranks)};
    const double signs=paired ? 2 : 1;
    constexpr double ops=std::is_same_v<T,double> ? 2 : 8;
    const Directory empty;
    for (auto field:{&left,&right,&h})
        for (const auto& [k,p]:*field)
            cost.ranks[p].local+=signs*sizeof(T)*count(shape(field==&h ? H : X,k,ao,aux));

    std::set<std::tuple<int,Field,bool,Key>> halo;
    auto read=[&](int p,Field f,const Directory& owners,const Key& k,bool right_x=false) {
        const int from=owners.at(k);
        if (from==p || !halo.emplace(p,f,right_x,k).second) return;
        const double bytes=(f==C || f==W ? 1 : signs)*sizeof(T)*count(shape(f,k,ao,aux));
        cost.ranks[from].sent+=bytes;
        cost.ranks[p].received+=bytes;
        if (f==X || f==H) cost.ranks[p].remote+=bytes;
    };
    for (auto stage:{S::LeftCG,S::RightCG,S::Pair11,S::Close22,S::Close21,S::Close12,S::Close11}) {
        const bool cg=stage==S::LeftCG || stage==S::RightCG;
        const bool pair=stage==S::Pair11;
        const auto& tmp=pair || stage==S::Close11 ? h :
                        stage==S::RightCG || stage==S::Close12 ? right : left;
        const auto& target=cg || pair ? tmp : sigma;
        visit_loop3(stage,c,c,w,g,tmp,empty,period,[&](const Term& t) {
            const auto dst=target.find(t.out);
            if (dst==target.end()) return;
            const int p=dst->second;
            const auto& [a,b,d]=t.input;
            double work=0;
            if (cg) {
                read(p,C,c,a);
                read(p,G,g,b);
                work=signs*aux.at(a[0])*ao.at(a[0])*ao.at(a[1])*ao.at(t.out[1]);
            } else if (pair) {
                read(p,C,c,a);
                read(p,W,w,b);
                read(p,G,g,d);
                work=double(ao.at(a[0]))*ao.at(a[1])*aux.at(b[1])*
                     (aux.at(a[0])+signs*ao.at(d[1]));
            } else if (stage==S::Close11) {
                read(p,H,h,a);
                read(p,C,c,b);
                work=signs*ao.at(a[0])*aux.at(a[1])*ao.at(a[1])*ao.at(b[1]);
            } else {
                read(p,X,tmp,a,stage==S::Close12);
                read(p,W,w,b);
                read(p,C,c,d);
                const auto width=ao.at(d[stage==S::Close22 ? 0 : 1]);
                work=signs*ao.at(a[0])*ao.at(a[1])*aux.at(d[0])*(aux.at(a[0])+double(width));
            }
            cost.ranks[p].flops+=ops*work;
        });
    }
    for (const auto& r:cost.ranks) {
        cost.critical_seconds=std::max(cost.critical_seconds,r.seconds(weights));
        cost.peak_intermediate_bytes=std::max(cost.peak_intermediate_bytes,r.local+r.remote);
    }
    return cost;
}

// The current automatic layout wins ties. Never increase the maximum
// per-rank footprint of owned plus imported intermediates.
template<class T,class Specs>
GwCost choose_gw_placement(Placement baseline,int ranks,const GwCostWeights& weights,
                           const Basis& ao,const Basis& aux,Cell period,bool paired,
                           const Directory& c,const Directory& w,const Directory& g,
                           Specs& specs,Directory& sigma) {
    using S=Loop3Stage;
    std::array<Directory*,3> current{};
    for (auto& spec:specs)
        current[spec.stage==S::LeftCG ? 0 : spec.stage==S::RightCG ? 1 : 2]=&spec.dir;
    if (!current[0] || !current[1] || !current[2])
        throw std::logic_error("Incomplete GW placement");
    auto score=[&](Placement policy,const Directory& l,const Directory& r,
                   const Directory& h,const Directory& out) {
        return gw_cost<T>(policy,ranks,weights,ao,aux,period,paired,c,w,g,l,r,h,out);
    };
    auto best=score(baseline,*current[0],*current[1],*current[2],sigma);
    const auto limit=best.peak_intermediate_bytes;
    for (auto policy:{Placement::ByBytes,Placement::AtomGrid,Placement::GwRows}) {
        if (policy==baseline || ranks==1) continue;
        auto place=[&](const Directory& dir,Field field) {
            std::vector<Key> keys;
            keys.reserve(dir.size());
            for (const auto& entry:dir) keys.push_back(entry.first);
            return place_periodic(keys,ranks,policy,[&](const Key& k) {
                return sizeof(T)*count(shape(field,k,ao,aux));
            });
        };
        auto l=place(*current[0],X),r=place(*current[1],X),h=place(*current[2],H),out=place(sigma,G);
        if (l==*current[0] && r==*current[1] && h==*current[2] && out==sigma) continue;
        auto candidate=score(policy,l,r,h,out);
        if (candidate.critical_seconds>=best.critical_seconds ||
            candidate.peak_intermediate_bytes>limit) continue;
        current[0]->swap(l);
        current[1]->swap(r);
        current[2]->swap(h);
        sigma.swap(out);
        best=std::move(candidate);
    }
    return best;
}

// Fixed cost of one term (a batched GEMM entry or a packed CG copy) in FLOP.
// On gfx906 MnF2 Pair11 and LeftCG both spent about 8.6 us per term beyond
// their FLOPs at 2.6 TFLOP/s (2.2e7). The balanced placement ran fastest
// with a smaller value, as the extra halo of a moved column also costs time.
#ifndef GDLA_GW_TERM_FLOP
#define GDLA_GW_TERM_FLOP 1.2e7
#endif

// Estimated cost of each key of X (left, right), H and Sigma: the work model
// of gw_cost, summed over the terms each key closes, plus a fixed cost per
// term. Only the key sets matter, not the owners.
struct GwKeyHash {
    std::size_t operator()(const Key& k) const noexcept {
        std::size_t h=0;
        for (int x:k) h=h*1000003u^std::size_t(std::uint32_t(x));
        return h;
    }
};
using GwKeyCost=std::unordered_map<Key,double,GwKeyHash>;

template<class T>
std::array<GwKeyCost,4> gw_key_costs(const Basis& ao,const Basis& aux,Cell period,bool paired,
        const Directory& c,const Directory& w,const Directory& g,
        const Directory& left,const Directory& right,const Directory& h,const Directory& sigma) {
    using S=Loop3Stage;
    std::array<GwKeyCost,4> cost;
    // One lookup per term: the targets start at zero cost. The sums follow
    // the deterministic visit order, so every rank gets the same values.
    const std::array<const Directory*,4> targets{&left,&right,&h,&sigma};
    for (int i=0;i<4;++i) {
        cost[i].reserve(targets[i]->size());
        for (const auto& entry:*targets[i]) cost[i].emplace(entry.first,0.);
    }
    const double signs=paired ? 2 : 1;
    constexpr double ops=std::is_same_v<T,double> ? 2 : 8;
    const Directory empty;
    for (auto stage:{S::LeftCG,S::RightCG,S::Pair11,S::Close22,S::Close21,S::Close12,S::Close11}) {
        const bool cg=stage==S::LeftCG || stage==S::RightCG;
        const bool pair=stage==S::Pair11;
        const auto& tmp=pair || stage==S::Close11 ? h :
                        stage==S::RightCG || stage==S::Close12 ? right : left;
        auto& out=cost[stage==S::LeftCG ? 0 : stage==S::RightCG ? 1 : pair ? 2 : 3];
        visit_loop3(stage,c,c,w,g,tmp,empty,period,[&](const Term& t) {
            const auto slot=out.find(t.out);
            if (slot==out.end()) return;
            const auto& [a,b,d]=t.input;
            double work;
            if (cg) work=signs*aux.at(a[0])*ao.at(a[0])*ao.at(a[1])*ao.at(t.out[1]);
            else if (pair) work=double(ao.at(a[0]))*ao.at(a[1])*aux.at(b[1])*(aux.at(a[0])+signs*ao.at(d[1]));
            else if (stage==S::Close11) work=signs*ao.at(a[0])*aux.at(a[1])*ao.at(a[1])*ao.at(b[1]);
            else {
                const auto width=ao.at(d[stage==S::Close22 ? 0 : 1]);
                work=signs*ao.at(a[0])*ao.at(a[1])*aux.at(d[0])*(aux.at(a[0])+double(width));
            }
            slot->second+=ops*work+GDLA_GW_TERM_FLOP;
        });
    }
    return cost;
}

// An atom grid deals whole right atoms to the columns of each row group.
// With atoms of unequal size the columns can hold equal bytes but unequal
// work, e.g. one large atom against two small ones. Move part of one right
// atom's keys from the costliest rank to the cheapest rank of the same row
// group (same set of first atoms), so the receiver needs at most one extra
// right atom and no new left row. Stops within 2% of the mean.
inline std::size_t balance_gw_columns(Directory& owners,int ranks,const GwKeyCost& cost) {
    if (ranks<2 || owners.empty()) return 0;
    std::vector<double> load(ranks);
    std::vector<std::set<int>> rows(ranks),cols(ranks);
    std::vector<bool> gained(ranks,false);
    for (const auto& [k,r]:owners) {
        const auto it=cost.find(k);
        load[r]+=it==cost.end() ? 0. : it->second;
        rows[r].insert(k[0]);
        cols[r].insert(k[1]);
    }
    double mean=0;
    for (double x:load) mean+=x;
    mean/=ranks;
    if (mean<=0) return 0;
    std::size_t moved_keys=0;
    for (int step=0;step<4*ranks;++step) {
        const int h=int(std::max_element(load.begin(),load.end())-load.begin());
        if (load[h]<=1.02*mean) break;
        int l=-1;
        for (int r=0;r<ranks;++r)
            if (r!=h && !gained[r] && rows[r]==rows[h] && (l<0 || load[r]<load[l])) l=r;
        if (l<0 || load[l]>=load[h]) break;
        const double gap=(load[h]-load[l])/2;
        std::map<int,std::vector<Key>> by_col;
        for (const auto& [k,r]:owners)
            if (r==h && !cols[l].count(k[1])) by_col[k[1]].push_back(k);
        gained[l]=true;
        if (by_col.empty()) continue;
        auto best=by_col.begin();
        for (auto it=by_col.begin();it!=by_col.end();++it)
            if (it->second.size()>best->second.size()) best=it;
        // Execution cuts each field into slices of translations and agrees
        // after every stage of a slice. Spread the moved share evenly over
        // the column's keys, so that every slice keeps the balance.
        const auto& keys=best->second;
        double column=0;
        for (const auto& k:keys) {
            const auto it=cost.find(k);
            column+=it==cost.end() ? 0. : it->second;
        }
        const double share=std::min(1.,gap/column);
        double moved=0,due=0;
        for (const auto& k:keys) {
            const auto it=cost.find(k);
            const double c=it==cost.end() ? 0. : it->second;
            due+=share*c;
            if (moved+c/2>due) continue;
            owners[k]=l;
            moved+=c;
            ++moved_keys;
        }
        if (moved>0) cols[l].insert(best->first);
        load[h]-=moved;
        load[l]+=moved;
    }
    return moved_keys;
}

template<class T,class Specs>
void balance_gw_placement(int ranks,const Basis& ao,const Basis& aux,Cell period,bool paired,
                          const Directory& c,const Directory& w,const Directory& g,
                          Specs& specs,Directory& sigma) {
    using S=Loop3Stage;
    std::array<Directory*,3> dirs{};
    for (auto& spec:specs) {
        auto& slot=dirs[spec.stage==S::LeftCG ? 0 : spec.stage==S::RightCG ? 1 : 2];
        if (slot) return;  // Only the single-pattern GW graph is modelled.
        slot=&spec.dir;
    }
    if (!dirs[0] || !dirs[1] || !dirs[2]) return;
    const auto cost=gw_key_costs<T>(ao,aux,period,paired,c,w,g,*dirs[0],*dirs[1],*dirs[2],sigma);
    for (int i=0;i<3;++i) balance_gw_columns(*dirs[i],ranks,cost[i]);
    balance_gw_columns(sigma,ranks,cost[3]);
}

} // namespace gdla::contractions::periodic_detail

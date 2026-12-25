// Logical work and unique halo traffic of the four periodic GW attachments.
#pragma once
#include "periodic_loop3_core.hpp"
#include <cmath>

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
    for (auto stage:gw_stages) {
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

// Even out the estimated work of an atom grid for one paired CWCG call by
// moving some keys of X (left, right), H and Sigma to other owners. This is
// compiled into LibGDLA. As a template it changed how GCC inlined the rest of
// a consumer's file, even for calls that never get here.
void balance_gw_owners(int ranks,const Basis& ao,const Basis& aux,Cell period,bool real,
                       const Directory& c,const Directory& w,const Directory& g,
                       const std::array<Directory*,3>& fields,Directory& sigma);

template<class T,class Specs>
void balance_gw_placement(int ranks,const Basis& ao,const Basis& aux,Cell period,
                          const Directory& c,const Directory& w,const Directory& g,
                          Specs& specs,Directory& sigma) {
    using S=Loop3Stage;
    std::array<Directory*,3> fields{};
    for (auto& spec:specs) {
        auto& slot=fields[spec.stage==S::LeftCG ? 0 : spec.stage==S::RightCG ? 1 : 2];
        if (slot) return;  // Only the single-pattern GW graph is modelled.
        slot=&spec.dir;
    }
    if (!fields[0] || !fields[1] || !fields[2]) return;
    balance_gw_owners(ranks,ao,aux,period,std::is_same_v<T,double>,c,w,g,fields,sigma);
}

} // namespace gdla::contractions::periodic_detail

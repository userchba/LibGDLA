// Work balance of the atom grid for paired compact GPU GW.
#include <gdla/contractions/detail/periodic_gw_cost.hpp>
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <unordered_map>

namespace gdla::contractions::periodic_detail {
namespace {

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

std::array<GwKeyCost,4> gw_key_costs(const Basis& ao,const Basis& aux,Cell period,bool real,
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
    const double signs=2,ops=real ? 2 : 8;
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
void balance_gw_columns(Directory& owners,int ranks,const GwKeyCost& cost) {
    if (ranks<2 || owners.empty()) return;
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
    if (mean<=0) return;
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
        }
        if (moved>0) cols[l].insert(best->first);
        load[h]-=moved;
        load[l]+=moved;
    }
}

} // namespace

void balance_gw_owners(int ranks,const Basis& ao,const Basis& aux,Cell period,bool real,
                       const Directory& c,const Directory& w,const Directory& g,
                       const std::array<Directory*,3>& fields,Directory& sigma) {
    const auto cost=gw_key_costs(ao,aux,period,real,c,w,g,*fields[0],*fields[1],*fields[2],sigma);
    for (int i=0;i<3;++i) balance_gw_columns(*fields[i],ranks,cost[i]);
    balance_gw_columns(sigma,ranks,cost[3]);
}

} // namespace gdla::contractions::periodic_detail

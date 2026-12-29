// Backend-independent support planning for periodic C-G products.
#pragma once
#include "periodic_distribution.hpp"

namespace gdla::contractions::periodic_detail {

// One plan per solver. The setup fixes the bases, period and communicator.
// Exact ownership equality also detects screening and redistribution.
struct PeriodicPlanKey {
    Directory c, first, second;
    bool matches(const Directory& cs,const Directory& a,const Directory& b) const {
        return c==cs && first==a && second==b;
    }
};

// Rank-local, without an extra synchronization or numerical work.
struct PeriodicPlanStats {
    bool reused=false;
    std::size_t outputs=0; // global, before mirror reconstruction
    double seconds=0;      // ownership and dependency planning, including lookup
};

inline Key reversed_key(const Key& k,Cell period) {
    return key(k[1],k[0],displacement({},{},cell(k),period));
}

// Only use canonical, unique input keys (after folding and screening).
// A run is one atom pair. Keep iterators rather than copying all G tiles.
template<class Green>
class CGSupport {
    using Iterator=typename Green::const_iterator;
    struct Run { int partner; Iterator first,last; std::size_t size; };
    std::map<int,std::vector<Run>> by_atom_;
    Cell period_;
    bool reverse_;
    std::size_t volume_=1;
public:
    CGSupport(const Green& gs,Cell period,bool reverse,const std::set<int>* partners=nullptr)
        :period_(period),reverse_(reverse) {
        for (auto n:period) {
            if (volume_>std::numeric_limits<std::size_t>::max()/n) {
                volume_=std::numeric_limits<std::size_t>::max();
                break;
            }
            volume_*=n;
        }
        for (auto it=gs.begin();it!=gs.end();) {
            const auto first=it;
            const auto& g=first->first;
            std::size_t n=0;
            do { ++it; ++n; }
            while (it!=gs.end() && it->first[0]==g[0] && it->first[1]==g[1]);
            const int partner=g[reverse?0:1];
            if (!partners || partners->count(partner))
                by_atom_[g[reverse?1:0]].push_back({partner,first,it,n});
        }
    }

    bool empty() const { return by_atom_.empty(); }

    // Visit support only. Numerical execution still enumerates every
    // contributing term in its original order. Emit may see duplicates.
    template<class Range,class GetKey,class Emit>
    void visit(const Range& cs,GetKey get,Emit emit) const {
        std::set<int> complete;
        for (auto it=cs.begin();it!=cs.end();) {
            const auto first=it;
            const auto& c=get(*first);
            std::size_t n=0;
            do { ++it; ++n; }
            while (it!=cs.end() && get(*it)[0]==c[0] && get(*it)[1]==c[1]);
            const auto found=by_atom_.find(c[1]);
            if (found!=by_atom_.end()) for (const auto& run:found->second) {
                if (complete.count(run.partner)) continue;
                // For any V, C intersects V +/- G if |C|+|G| exceeds
                // the group order. Equality is insufficient for coverage.
                if (n>volume_-run.size) {
                    complete.insert(run.partner);
                    const Cell lo{-period_[0]/2,-period_[1]/2,-period_[2]/2};
                    for (int i=lo[0];i<lo[0]+period_[0];++i)
                        for (int j=lo[1];j<lo[1]+period_[1];++j)
                            for (int k=lo[2];k<lo[2]+period_[2];++k)
                                emit(key(c[0],run.partner,{i,j,k}));
                } else {
                    for (auto a=first;a!=it;++a) for (auto g=run.first;g!=run.last;++g) {
                        const auto t=cell(get(*a)),r=cell(g->first);
                        emit(key(c[0],run.partner,reverse_?displacement(t,{},r,period_):
                                                            displacement(t,r,{},period_)));
                    }
                }
            }
            if (it==cs.end() || get(*it)[0]!=c[0]) complete.clear();
        }
    }
};

template<class Emit>
void visit_cg_support(const Directory& cs,const Directory& gs,Cell period,bool reverse,Emit emit) {
    CGSupport(gs,period,reverse).visit(cs,[](const auto& e)->const Key& { return e.first; },emit);
}

enum class GwLayout { Auto, Grid, Row };
inline constexpr std::size_t gw_slice_bytes = std::size_t(2) << 30;

// Extra cost of each atom row a rank touches, as a fraction of the row
// width. Touching a row means building, exchanging and holding its X and
// H rows, whatever share of the row's blocks the rank owns.
#ifndef GDLA_GW_WAVE_ROW_COST
#define GDLA_GW_WAVE_ROW_COST 0.25
#endif

// Waves of equal-width rows. Each wave takes as many of the remaining rows
// as divide the ranks evenly, and gives each of them its own group of
// ranks. Every rank is in one group per wave, so all ranks touch the same
// number of rows. Returns (first rank, group size) for each row in order.
inline std::vector<std::pair<int,int>> gw_wave_groups(std::size_t rows,int ranks) {
    std::vector<std::pair<int,int>> groups;
    if (ranks<1) return groups;
    while (groups.size()<rows) {
        int m=int(std::min<std::size_t>(rows-groups.size(),std::size_t(ranks)));
        while (ranks%m) --m;
        for (int j=0;j<m;++j) groups.emplace_back(j*(ranks/m),ranks/m);
    }
    return groups;
}

// Assign each first atom to a wave. Rows that share a rank get different
// waves; atoms are visited in order and take the lowest free wave. This
// only depends on the owners, so every rank derives the same waves.
inline std::map<int,int> gw_row_waves(const Directory& owners) {
    std::map<int,std::set<int>> ranks;
    for (const auto& [k,r]:owners) ranks[k[0]].insert(r);
    std::map<int,std::set<int>> busy;
    std::map<int,int> waves;
    for (const auto& [atom,group]:ranks) {
        int w=0;
        while (std::any_of(group.begin(),group.end(),[&](int r){ return busy[r].count(w)!=0; })) ++w;
        waves[atom]=w;
        for (int r:group) busy[r].insert(w);
    }
    return waves;
}

inline int gw_wave_count(const Directory& owners) {
    int n=0;
    for (const auto& [atom,w]:gw_row_waves(owners)) n=std::max(n,w+1);
    return n;
}

// Largest per-rank load, in blocks plus the row cost above.
inline double gw_row_load(const Directory& owners,int ranks,std::size_t width) {
    std::vector<double> load(ranks);
    std::set<std::pair<int,int>> touched;
    for (const auto& [k,r]:owners) {
        load[r]+=1;
        if (touched.emplace(r,k[0]).second) load[r]+=GDLA_GW_WAVE_ROW_COST*double(width);
    }
    return *std::max_element(load.begin(),load.end());
}

// A reduced output sector can have unequal row lengths even with identical
// orbitals. If a row's average per rank already violates the skew limit,
// try giving the spare ranks to the heaviest rows instead of the first ones.
// Use the complete mask so screening cannot change the output distribution.
using GwRowGroups = std::map<int, int>;

template<class Weight>
GwRowGroups gw_sector_groups(const std::set<Key>& mask, int ranks, Weight bytes) {
    std::map<int, double> load;
    double total = 0;
    for (const auto& k : mask) {
        const double n = double(bytes(k));
        load[k[0]] += n;
        total += n;
    }
    if (load.empty() || load.size() >= std::size_t(ranks)) return {};
    const int rows = int(load.size()), base = ranks / rows, extra = ranks % rows;
    if (!extra) return {};
    int i = 0;
    bool skew = false;
    for (const auto& [atom, n] : load) {
        const int group = base + int(i++ < extra);
        if (n * ranks > 1.25 * total * group) skew = true;
    }
    if (!skew) return {};
    std::vector<std::pair<double, int>> order;
    for (const auto& [atom, n] : load) order.emplace_back(-n, atom);
    std::sort(order.begin(), order.end());
    GwRowGroups groups;
    for (int j = 0; j < rows; ++j) {
        const int group = base + int(j < extra);
        if (-order[j].first * ranks > 1.25 * total * group) return {};
        groups.emplace(order[j].second, group);
    }
    return groups;
}

// Keep each first-atom row on a disjoint rank group. Within a row, consecutive
// (partner, cell) keys share a rank, limiting the X/H rows and W columns that
// must cross the network. The input is the same ordered key set on every rank.
//
// The budgeted dense planner may instead process equal rows in waves (see
// gw_wave_groups), dealing the (partner, translation) blocks of each row
// round-robin over its group. It does so when the rows outnumber the ranks
// or do not divide them, and the waves lower the largest per-rank load.
// With one extra row this gives each rank a private row plus a stripe of
// the last row. Execution handles one wave at a time.
template<class Range, class Weight>
Directory place_gw_rows(const Range& keys, int ranks, Weight bytes,
                        bool allow_remainder = false, const GwRowGroups& groups = {}) {
    std::map<int, std::size_t> lengths;
    for (const auto& k : keys) ++lengths[k[0]];
    Directory waves;
    std::size_t width=0;
    if (allow_remainder && ranks>=3 && !lengths.empty() &&
        (lengths.size()>std::size_t(ranks) || ranks%int(lengths.size()))) {
        width=lengths.begin()->second;
        if (width>=std::size_t(ranks) &&
            std::all_of(lengths.begin(),lengths.end(),[&](auto& a){return a.second==width;})) {
            const auto groups=gw_wave_groups(lengths.size(),ranks);
            std::size_t i=0;
            for (const auto& k:keys) {
                const auto [first,size]=groups[i/width];
                waves.emplace_hint(waves.end(),k,first+int((i%width)%std::size_t(size)));
                ++i;
            }
        }
    }
    if (lengths.empty() || lengths.size() > std::size_t(ranks))
        return waves.empty() ? place_3d(keys, ranks, bytes) : waves;

    const int rows = int(lengths.size());
    // X and H benefit from sharing the output rank groups only on matching
    // rows. Retain the ordinary planner for different or unsuitable supports.
    const bool aligned = !allow_remainder && lengths.size() == groups.size() &&
        std::all_of(lengths.begin(), lengths.end(), [&](const auto& item) {
            auto it = groups.find(item.first);
            return it != groups.end() && item.second >= std::size_t(it->second);
        });
    Directory owners;
    auto it = keys.begin();
    int first = 0, row = 0;
    double total = 0, peak = 0;
    for (const auto& entry : lengths) {
        const int group = aligned ? groups.at(entry.first) : ranks / rows + int(row++ < ranks % rows);
        const auto n = entry.second;
        if (n < std::size_t(group)) return place_3d(keys, ranks, bytes);
        // Distribute the remainder without multiplying two large sizes.
        for (int i = 0; i < group; ++i) {
            const auto count = n / group + std::size_t(i < int(n % group));
            double local = 0;
            for (std::size_t j = 0; j < count; ++j, ++it) {
                owners.emplace_hint(owners.end(), *it, first + i);
                local += double(bytes(*it));
            }
            total += local;
            peak = std::max(peak, local);
        }
        first += group;
    }
    // Waves of equal rows remove the unequal group sizes below (and break
    // exact ties, e.g. 3 rows on 4 ranks, in favor of balanced waves).
    if (!waves.empty() && gw_row_load(waves,ranks,width) <= gw_row_load(owners,ranks,width))
        return waves;
    // Uneven atom sizes or sparse rows can defeat the locality gain.
    if (peak * ranks > 1.25 * total) {
        if (aligned) return place_gw_rows(keys, ranks, bytes);
        // For equal, dense rows distinguish the unavoidable extra tiles of
        // the smallest group from skew due to mismatched basis sizes.
        const auto length = lengths.begin()->second;
        const auto group = std::size_t(ranks / rows);
        const auto tiles = length / group + std::size_t(length % group != 0);
        if (!allow_remainder || ranks % rows == 0 || keys.size() / ranks < 16 ||
            peak * keys.size() > 1.25 * total * tiles ||
            std::any_of(lengths.begin(), lengths.end(),
                        [&](const auto& item) { return item.second != length; }))
            return place_3d(keys, ranks, bytes);
    }
    return owners;
}

// Passed only for automatic, checked, paired GPU plans. All quantities
// must be identical across the communicator before planning begins.
struct GwRowBudget {
    std::size_t free_bytes, panel_terms;
    const Directory& coefficients;
};

// The extra-row estimate includes the complete W. Its local payload
// already occupies part of the device at the time of the free-memory
// query. Count it once, preserving the reserve and failed-query fallback.
inline std::size_t gw_row_capacity(std::size_t available,std::size_t total,
                                   std::size_t resident_w) {
    if (!available) return 0;
    available=std::min(available,total);
    return available+std::min(total-available,resident_w);
}

// Model the bytes each rank would need if it used complete intermediate
// rows. Close22/21 read X(A,*), Close11 reads H(A,*), and the reversed
// Close12 reads X(B,*). Count each distinct row once per rank and field.
// This is a dense support estimate. The resident plan still checks the
// exact peer routes before combining any slices.
template<class T>
bool select_gw_rows(const std::set<Key>& outputs, Directory& grid, int ranks,
                    Cell period, const Basis& ao, const Basis& aux,
                    std::size_t green, std::size_t screened,
                    const GwRowBudget* budget = nullptr) {
    const auto n = ao.size();
    if (n < 2 || (n > std::size_t(ranks) && !(budget && ranks>=3)) || outputs.size() != green ||
        outputs.size() != screened || grid.size() != outputs.size()) return false;
    // The canonical directories contain unique keys. Test full coverage
    // by division so a large sparse supercell cannot overflow the product.
    auto cells = outputs.size();
    for (auto d : {n,n,std::size_t(period[0]),std::size_t(period[1]),std::size_t(period[2])}) {
        if (!d || cells % d) return false;
        cells /= d;
    }
    if (cells != 1) return false;
    cells = outputs.size() / n / n;
    double orbitals = 0, weighted = 0;
    for (const auto& [a,m] : ao) {
        orbitals += double(m);
        weighted += double(m) * aux.at(a);
    }
    // Price both signs even for a single call.
    const double scale = 2.0 * sizeof(T) * cells;
    if (scale * orbitals * weighted <= gw_slice_bytes) return false;
    std::map<int,double> x,h;
    for (const auto& [a,m] : ao) {
        x[a] = scale * m * aux.at(a) * orbitals;
        h[a] = scale * m * weighted;
        if (std::max(x[a],h[a]) > gw_slice_bytes) return false;
    }
    if (budget) {
        // Count full C and W without assuming adjoint folding, two
        // signs of G, Sigma and its return buffer, one live two-sign row
        // and the C/W product panel. Leave 20% free for other workspaces.
        double c = 0, u = 0, m = 0, row = 0;
        std::set<std::pair<int,int>> partners;
        for (const auto& [k,r] : budget->coefficients) {
            c += double(aux.at(k[0])) * ao.at(k[0]) * ao.at(k[1]);
            partners.emplace(k[0],k[1]);
        }
        if (partners.size() != n*n) return false;
        double aux_sum = 0;
        for (const auto& [a,width] : ao) {
            m = std::max(m,double(width));
            u = std::max(u,double(aux.at(a)));
            aux_sum += aux.at(a);
            row = std::max({row,x.at(a),h.at(a)});
        }
        const double inputs = c + cells * (aux_sum*aux_sum + 6*orbitals*orbitals);
        const double panel = budget->panel_terms * (2*u*m*m + u*u);
        if (row + sizeof(T)*(inputs + panel) > 0.8*budget->free_bytes) return false;
    }
    auto rows = place_gw_rows(outputs,ranks,[&](const Key& k) {
        return sizeof(T) * ao.at(k[0]) * ao.at(k[1]);
    }, budget != nullptr);
    if (rows == grid) return false;
    // Several waves imply the reversed Close12 route; see gw_reverse_rows.
    const bool split = budget && gw_wave_count(rows)>1;
    if (n > std::size_t(ranks) && !split) return false;
    auto footprint = [&](const Directory& owners,bool reverse=false) {
        std::vector<double> bytes(ranks);
        std::set<std::pair<int,int>> left, right;
        for (const auto& [k,r] : owners) {
            if (left.emplace(r,k[0]).second) bytes[r] += x.at(k[0]) + h.at(k[0]);
            const auto b=reverse ? k[0] : k[1];
            if (right.emplace(r,b).second) bytes[r] += x.at(b);
        }
        double total = 0, peak = 0;
        for (double b : bytes) { total += b; peak = std::max(peak,b); }
        return std::make_pair(total,peak);
    };
    const auto before = footprint(grid), after = footprint(rows,split);
    double penalty = 1;
    if (budget) {
        // Penalize the row footprint by the worst peak/mean work proxy
        // across Sigma, X and H. Discount nothing for a balanced layout.
        std::vector<std::array<double,3>> assigned(ranks);
        std::array<double,3> sums{}, peaks{};
        for (const auto& [k,r] : rows) {
            const double b = double(ao.at(k[0]))*ao.at(k[1]);
            const std::array<double,3> weights{b,b*aux.at(k[0]),b*aux.at(k[1])};
            for (int i=0; i<3; ++i) {
                sums[i] += weights[i];
                assigned[r][i] += weights[i];
                peaks[i] = std::max(peaks[i],assigned[r][i]);
            }
        }
        for (int i=0; i<3; ++i) penalty = std::max(penalty,peaks[i]*ranks/sums[i]);
        if (split && penalty>1.25) return false;
        if (penalty <= 1.25) penalty = 1;
    }
    if (penalty*after.first >= before.first || penalty*after.second >= before.second) return false;
    grid.swap(rows);
    return true;
}

// The executor chooses locality. Placement and its deterministic tie
// breaking are shared by intermediates and outputs on either backend.
enum class Placement { ByBytes, AtomGrid, HostGrid, Translations, GwRows };

template<class Range,class Weight>
Directory place_periodic(const Range& keys,int ranks,Placement policy,Weight bytes,
                         const GwRowGroups& groups = {}) {
    if (policy==Placement::GwRows) return place_gw_rows(keys,ranks,bytes,false,groups);
    if (policy==Placement::ByBytes) return place(keys,ranks,bytes);
    if (policy==Placement::AtomGrid || policy==Placement::HostGrid)
        return place_3d(keys,ranks,bytes,policy==Placement::HostGrid);
    Directory owners;
    int rank=0;
    for (const auto& k:keys) {
        owners.emplace_hint(owners.end(),k,rank);
        if (++rank==ranks) rank=0;
    }
    return owners;
}

// Workspace sizes are in scalar elements. An indivisible tile can be
// larger than a soft limit, but must then occupy a round on its own.
inline bool fits_words(std::size_t limit,std::size_t held,std::size_t add) {
    return held<=limit && add<=limit-held;
}

} // namespace gdla::contractions::periodic_detail

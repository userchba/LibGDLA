// Distributed real-space atom-pair blocks. Only key directories are replicated.
#pragma once
#include <RI/global/Tensor.hpp>
#include <mpi.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace gdla::contractions::periodic_detail {
using Cell = std::array<int, 3>;
using Key = std::array<int, 5>; // central atom, partner atom, three relative cell coordinates
using Basis = std::map<int, std::size_t>;
using Directory = std::map<Key, int>;
enum Field { C, W, G, X, H };
template<class T> using Native = std::map<int, std::map<std::pair<int, Cell>, RI::Tensor<T>>>;

inline Key key(int a, int b, Cell r) { return {a,b,r[0],r[1],r[2]}; }
inline Cell cell(const Key& k) { return {k[2],k[3],k[4]}; }
inline Cell displacement(Cell r, Cell plus, Cell minus, Cell period) {
    for (int d=0; d<3; ++d) {
        const std::int64_t n = period[d];
        auto t = (std::int64_t(r[d]) + plus[d] - minus[d] + n/2) % n;
        r[d] = static_cast<int>((t < 0 ? t+n : t) - n/2);
    }
    return r;
}
inline void require(MPI_Comm comm, bool valid, const char* message) {
    int ok = valid;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    if (!ok) throw std::invalid_argument(message);
}
// A local failure, such as a device allocation, must not leave peers waiting
// in a point-to-point exchange. Local work runs through run(). agree() before
// each exchange makes every rank throw together.
class Verdict {
public:
    explicit Verdict(MPI_Comm comm) : comm_(comm) {}
    template<class F> void run(F&& f) {
        if (error_) return;
        try { f(); } catch (...) { error_ = std::current_exception(); }
    }
    void agree() {
        int failed = error_ ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm_);
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
        if (failed) throw std::runtime_error("Periodic contraction failed on another MPI rank");
    }
private:
    MPI_Comm comm_;
    std::exception_ptr error_;
};
// Index shared-memory domains by the first participating rank. Allocate
// collectively before splitting, including for ranks with no owned tiles.
inline std::vector<int> shared_node_leaders(MPI_Comm comm, int rank, int ranks) {
    Verdict verdict(comm);
    std::vector<int> leaders;
    verdict.run([&] { leaders.resize(ranks); });
    verdict.agree();
    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int leader = rank;
    MPI_Bcast(&leader, 1, MPI_INT, 0, local);
    MPI_Comm_free(&local);
    MPI_Allgather(&leader, 1, MPI_INT, leaders.data(), 1, MPI_INT, comm);
    return leaders;
}

// The caller supplies representatives of ordered (I,J,R) sectors and
// restores their stars. Only final outputs are restricted. Inputs and
// intermediate translations can be outside the irreducible sector.
class OutputSectors {
    bool active_=false;
    std::set<Key> keys_;
public:
    using Map=std::map<std::pair<int,int>,std::set<Cell>>;
    const std::set<Key>& placement_keys(const std::set<Key>& present) const {
        return active_ ? keys_ : present;
    }
    bool active() const { return active_; }
    bool accepts(const Key& k) const { return !active_ || keys_.count(k); }

    // Compare the exact canonical set before changing any rank's plan.
    // A hash collision here could cause unmatched sends in a later call.
    void set(MPI_Comm comm,Cell period,const Basis& basis,bool active,const Map& sectors) {
        if (comm==MPI_COMM_NULL) {
            if (active) throw std::logic_error("Set up periodic parallelism before selecting output sectors");
            return;
        }
        Verdict verdict(comm);
        std::set<Key> next;
        verdict.run([&] {
            if (!active) return;
            for (const auto& [ab,images]:sectors) {
                if (!basis.count(ab.first) || !basis.count(ab.second))
                    throw std::invalid_argument("Unknown atom in periodic output sector");
                for (const Cell& r:images)
                    next.insert(key(ab.first,ab.second,displacement(r,{},{},period)));
            }
        });
        verdict.agree();
        std::array<unsigned long long,2> spec{active,next.size()},root=spec;
        MPI_Bcast(root.data(),2,MPI_UNSIGNED_LONG_LONG,0,comm);
        require(comm,root==spec,"Inconsistent periodic output sector count or mode");
        std::array<Key,256> page;
        auto it=next.begin();
        bool same=true;
        for (auto left=next.size();left;) {
            const auto n=std::min(left,page.size());
            std::copy_n(it,n,page.begin());
            MPI_Bcast(page[0].data(),int(5*n),MPI_INT,0,comm);
            for (std::size_t i=0;i<n;++i,++it) same &= page[i]==*it;
            left-=n;
        }
        require(comm,same,"Inconsistent periodic output sectors");
        keys_.swap(next);
        active_=active;
    }
};

template<class T> MPI_Datatype datatype() {
    static_assert(std::is_same_v<T,double> || std::is_same_v<T,std::complex<double>>);
    if constexpr (std::is_same_v<T,double>) return MPI_DOUBLE;
    else return MPI_CXX_DOUBLE_COMPLEX;
}
inline RI::Shape_Vector shape(Field f, const Key& k, const Basis& ao, const Basis& aux) {
    if (f == C || f == X) return {aux.at(k[0]), ao.at(k[0]), ao.at(k[1])};
    if (f == H) return {ao.at(k[0]), aux.at(k[1]), ao.at(k[1])};
    if (f == W) return {aux.at(k[0]), aux.at(k[1])};
    return {ao.at(k[0]), ao.at(k[1])};
}
// Each individual tile and each flattened BLAS dimension must fit an MPI/BLAS int.
inline int count(const RI::Shape_Vector& s) {
    int n = 1;
    for (size_t i=0; i<s.size(); ++i) {
        if (!s[i] || s[i] > std::size_t(INT_MAX/n)) throw std::length_error("Periodic GW tile too large");
        n *= int(s[i]);
    }
    return n;
}
template<class T>
inline bool is_absent_tile(const RI::Tensor<T>& t) noexcept {
    return t.empty() && (!t.data || t.data->size() == 0);
}
template<class T>
inline bool has_valid_shape_and_storage(const RI::Tensor<T>& t, const RI::Shape_Vector& expected) {
    if (t.shape.size() != expected.size() ||
        !std::equal(t.shape.begin(), t.shape.end(), expected.begin(), expected.end()))
        return false;
    const std::size_t n = static_cast<std::size_t>(count(expected));
    return t.data != nullptr && t.data->size() == n;
}
// Cuts n items into `parts` > 0 consecutive ranges. Range b ends at
// floor(n*(b+1)/parts). The carry keeps (n%parts)*b mod parts and is compared
// by subtraction, so neither n*b nor carry+extra is formed, and nothing
// overflows over the `parts` advances.
class EvenSplit {
public:
    EvenSplit(std::size_t n, std::size_t parts) : base_(n/parts), extra_(n%parts), parts_(parts) {}
    std::size_t end() const { return end_; }
    // Moves to the next range and returns its end.
    std::size_t advance() {
        end_ += base_;
        if (carry_ >= parts_ - extra_) { carry_ -= parts_ - extra_; ++end_; }
        else carry_ += extra_;
        return end_;
    }
private:
    std::size_t base_, extra_, parts_, carry_ = 0, end_ = 0;
};

template<class Range, class Weight>
Directory place(const Range& keys, int ranks, Weight weight) {
    using Load = std::pair<std::uint64_t,int>;
    std::vector<std::pair<std::size_t, Key>> order;
    for (const auto& k : keys) order.emplace_back(weight(k),k);
    std::sort(order.begin(),order.end(),[](const auto& a,const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::priority_queue<Load,std::vector<Load>,std::greater<Load>> next;
    for (int r=0; r<ranks; ++r) next.emplace(0,r);
    Directory owners;
    for (const auto& [bytes,k] : order) {
        const auto [load,r] = next.top();
        next.pop();
        owners.emplace(k,r);
        next.emplace(load+bytes,r);
    }
    return owners;
}

template<class Range, class Weight>
Directory place_3d(const Range& keys, int ranks, Weight weight, bool host = false) {
    if (ranks <= 1 || keys.empty()) return place(keys, ranks, weight);
    // Products take most of the time on the host. It accepts a grid only within
    // 5% of equal loads and if atom pairs stay on fewer ranks, since a split over
    // translations alone saves no transfers. Otherwise it balances bytes.
    const double max_imbalance = host ? 1.05 : 1.25, fallback = host ? 1.05 : 1.5;
    std::map<int, std::size_t> weight_a, weight_b;
    std::set<Cell> all_r_set;
    struct TileCost { int a,b,r; std::size_t bytes; };
    std::vector<TileCost> tiles;
    tiles.reserve(keys.size());
    double total_bytes = 0.0;
    for (const Key& k : keys) {
        const std::size_t w = std::max<std::size_t>(1, weight(k));
        weight_a[k[0]] += w;
        weight_b[k[1]] += w;
        all_r_set.insert(cell(k));
        tiles.push_back({0,0,0,w});
        total_bytes += double(w);
    }
    const int na = int(weight_a.size());
    const int nb = int(weight_b.size());
    const int nr = int(all_r_set.size());
    const double avg_bytes = total_bytes / double(ranks);

    auto sort_atoms = [](const std::map<int, std::size_t>& wm) {
        std::vector<std::pair<std::size_t, int>> vec;
        vec.reserve(wm.size());
        for (const auto& [atom, w] : wm) vec.emplace_back(w, atom);
        std::sort(vec.begin(), vec.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.first != rhs.first ? lhs.first > rhs.first : lhs.second < rhs.second;
        });
        std::vector<int> out;
        out.reserve(vec.size());
        for (const auto& [w, atom] : vec) out.push_back(atom);
        return out;
    };
    const std::vector<int> atoms_a = sort_atoms(weight_a);
    const std::vector<int> atoms_b = sort_atoms(weight_b);

    std::map<Cell, int> r_index;
    int r_cnt = 0;
    for (const Cell& c : all_r_set) r_index.emplace(c, r_cnt++);

    struct Candidate {
        bool valid = false;
        int pr = 1, pc = 1, pR = 1;
        double imbalance = 1e30;
    };
    Candidate best_balanced, best_any;

    // Compute the tile cost and axis indices once. Grid trials need only
    // rank loads, not a full directory of map nodes for every factorization.
    std::map<int,int> a_index,b_index;
    for (int i=0;i<na;++i) a_index.emplace(atoms_a[i],i);
    for (int i=0;i<nb;++i) b_index.emplace(atoms_b[i],i);
    std::size_t index=0;
    for (const auto& k:keys) {
        auto& tile=tiles[index++];
        tile.a=a_index.at(k[0]);
        tile.b=b_index.at(k[1]);
        tile.r=r_index.at(cell(k));
    }
    auto stripe=[](int i,int n) { return (i/n)%2 ? n-1-i%n : i%n; };
    auto owner=[&](const TileCost& t,int pr,int pc,int pR) {
        return (stripe(t.a,pr)*pc+stripe(t.b,pc))*pR+t.r%pR;
    };
    std::vector<double> rank_bytes(ranks);
    for (int pr = 1; pr <= ranks; ++pr) {
        if (ranks % pr != 0 || pr > na) continue;
        const int rem = ranks / pr;
        for (int pc = 1; pc <= rem; ++pc) {
            if (rem % pc != 0 || pc > nb) continue;
            const int pR = rem / pc;
            if (pR > nr || (host && pR == ranks)) continue;

            std::fill(rank_bytes.begin(),rank_bytes.end(),0.);
            for (const auto& t:tiles) rank_bytes[owner(t,pr,pc,pR)]+=double(t.bytes);
            double max_b = 0.0;
            for (double b : rank_bytes) max_b = std::max(max_b, b);
            const double imb = (avg_bytes > 0.0) ? (max_b / avg_bytes) : 1.0;

            auto better_balanced = [&](const Candidate& cur) {
                if (!cur.valid) return true;
                if (pr * pc != cur.pr * cur.pc) return pr * pc > cur.pr * cur.pc;
                if (std::abs(pr - pc) != std::abs(cur.pr - cur.pc))
                    return std::abs(pr - pc) < std::abs(cur.pr - cur.pc);
                return imb < cur.imbalance;
            };
            if (imb <= max_imbalance && better_balanced(best_balanced)) {
                best_balanced = {true, pr, pc, pR, imb};
            } else if (!best_any.valid || imb < best_any.imbalance ||
                       (imb == best_any.imbalance && pr * pc > best_any.pr * best_any.pc)) {
                best_any = {true, pr, pc, pR, imb};
            }
        }
    }

    const auto& best=best_balanced.valid ? best_balanced : best_any;
    if (!best_balanced.valid && (!best.valid || best.imbalance>fallback)) return place(keys,ranks,weight);
    Directory owners;
    auto it=tiles.begin();
    for (const auto& k:keys)
        owners.emplace_hint(owners.end(),k,owner(*it++,best.pr,best.pc,best.pR));
    return owners;
}
// Owners of the outputs (A,B,R) on the translation grid. The outputs of a left
// atom A are split over all ranks (the GPU closes X batches in lockstep, the CPU
// closes X rounds of all atoms), per atom pair (A,B) in one of three ways:
//  - A pair too costly for one rank whose R outputs still give every rank a
//    long run (dense k) is dealt round-robin: each rank closes 1/N of it,
//    whatever the cost model says.
//  - Otherwise the pair goes whole to the rank of its right atom B. Each species
//    (atoms of equal aux and AO sizes) of these right atoms gives every rank the
//    same number of its atoms, so every rank closes the same species mix and
//    needs the right C of a share of the atoms only. The atoms of a species
//    are dealt round-robin in atom order, unless dealing them by estimated
//    cost, the costliest first to the least loaded rank, lowers the largest
//    rank's estimated cost, as when atoms with fewer neighbours (at a surface
//    or a vacancy) fall on one rank. Atoms of equal cost (dense supercells)
//    always keep atom order. Feasibility under the cap and the balance
//    limit takes precedence over a reduction in estimated cost.
//  - The atoms left over when a species does not divide by N are cut, per A,
//    into one contiguous range per rank of equal estimated cost, in an order
//    that interleaves the species.
// This plan is kept when no rank gets more output bytes than cap (the device
// arena) and none more than max_imbalance times the mean estimated cost or
// output bytes. Sparse support can break that, for example when most pairs
// share one right atom, one right atom has far more neighbours than the rest,
// or right atoms of one species are too few to deal. The whole runs are then
// cut again: the outputs of each right atom, in the order that interleaves
// the species, are laid end to end and cut into one contiguous range per rank
// of equal estimated cost, of equal output bytes, or of equal sum of the two
// shares. A right atom then spans one rank, or two, unless it alone exceeds a
// rank's share. Of these cuts, the first plan, and every output dealt
// round-robin in key order (as on the plain translation grid), the planner
// takes one within cap, then one within max_imbalance, then the one whose
// largest rank holds the fewest packed C bytes of its right atoms (held(b)
// for atom b), then the best balanced.
template<class Cost, class Bytes, class Held>
Directory translation_owners(const std::set<Key>& outputs, int ranks, const Basis& aux, const Basis& ao,
                             Cost cost, Bytes bytes, Held held,
                             double cap = std::numeric_limits<double>::infinity(), double max_imbalance = 1.25) {
    constexpr std::size_t long_run = 8;
    const auto n = std::size_t(ranks);
    struct Run { std::set<Key>::const_iterator begin, end; std::size_t n = 0; double cost = 0; bool dealt = false; };
    // The runs of each left atom, one per right atom.
    std::vector<std::vector<Run>> by_left;
    std::set<int> whole_b;
    for (auto it = outputs.begin(); it != outputs.end();) {
        auto& runs = by_left.emplace_back();
        double total = 0;
        for (const int a = (*it)[0]; it != outputs.end() && (*it)[0] == a;) {
            Run run{it, it};
            for (; run.end != outputs.end() && (*run.end)[0] == a && (*run.end)[1] == (*it)[1]; ++run.end) {
                ++run.n;
                run.cost += cost(*run.end);
            }
            total += run.cost;
            it = run.end;
            runs.push_back(run);
        }
        for (auto& run : runs) {
            run.dealt = run.n >= long_run*n && run.cost > total/double(ranks)/2;
            if (!run.dealt) whole_b.insert((*run.begin)[1]);
        }
    }
    // The estimated cost of the whole runs of each right atom, and its species.
    std::map<int, double> b_cost;
    for (const auto& runs : by_left)
        for (const auto& run : runs)
            if (!run.dealt) b_cost[(*run.begin)[1]] += run.cost;
    std::map<std::pair<std::size_t, std::size_t>, std::vector<int>> species;
    for (const int b : whole_b) species[{aux.at(b), ao.at(b)}].push_back(b);
    std::map<int, double> place;
    for (const auto& [shape, atoms] : species)
        for (std::size_t i = 0; i < atoms.size(); ++i) place[atoms[i]] = (double(i)+.5)/double(atoms.size());
    // Every rank gets the same number of right atoms of each species: in atom
    // order, or the costliest first, each to the least loaded rank that has
    // fewer than its share. Either way the cheapest or last are left over.
    auto deal = [&](bool by_cost) {
        std::map<int, int> rank_of;
        std::vector<double> load(n, 0);
        for (const auto& [shape, atoms] : species) {
            const std::size_t share = atoms.size()/n;
            if (!by_cost) {
                for (std::size_t i = 0; i < share*n; ++i) rank_of[atoms[i]] = int(i%n);
                continue;
            }
            // The pairs order totally, and std::sort, unlike stable_sort,
            // allocates nothing (an allocation failure there would not throw).
            std::vector<std::pair<double, int>> order;
            order.reserve(atoms.size());
            for (const int b : atoms) order.emplace_back(-b_cost.at(b), b);
            std::sort(order.begin(), order.end());
            std::vector<std::size_t> count(n, 0);
            for (std::size_t i = 0; i < share*n; ++i) {
                const int b = order[i].second;
                std::size_t r = n;
                for (std::size_t s = 0; s < n; ++s)
                    if (count[s] < share && (r == n || load[s] < load[r])) r = s;
                rank_of[b] = int(r);
                ++count[r];
                load[r] += b_cost.at(b);
            }
        }
        return rank_of;
    };
    auto build = [&](const std::map<int, int>& rank_of) {
        Directory owners;
        std::size_t dealt = 0;
        for (const auto& runs : by_left) {
            std::vector<const Run*> cut;
            double rest = 0;
            for (const auto& run : runs) {
                const int b = (*run.begin)[1];
                if (run.dealt) {
                    for (auto k = run.begin; k != run.end; ++k) owners[*k] = int(dealt++%n);
                } else if (rank_of.count(b)) {
                    for (auto k = run.begin; k != run.end; ++k) owners[*k] = rank_of.at(b);
                } else {
                    cut.push_back(&run);
                    rest += run.cost;
                }
            }
            // The runs of one A have distinct right atoms, so the order is total;
            // std::sort, unlike stable_sort, allocates nothing.
            std::sort(cut.begin(), cut.end(), [&](const Run* x, const Run* y) {
                const int bx = (*x->begin)[1], by = (*y->begin)[1];
                return std::make_pair(place.at(bx), bx) < std::make_pair(place.at(by), by);
            });
            double done = 0;
            for (const Run* run : cut)
                for (auto k = run->begin; k != run->end; ++k) {
                    const double w = cost(*k);
                    owners[*k] = int(std::min(double(ranks-1), std::floor(double(ranks)*(done+w/2)/rest)));
                    done += w;
                }
        }
        return owners;
    };
    // The largest per-rank cost and bytes over their means.
    auto imbalance = [&](const Directory& plan) {
        std::vector<double> load(n, 0), size(n, 0);
        double total_load = 0, total_size = 0;
        for (const auto& [k, r] : plan) {
            const double c = cost(k), s = double(bytes(k));
            load[std::size_t(r)] += c;
            size[std::size_t(r)] += s;
            total_load += c;
            total_size += s;
        }
        auto worst = [&](const std::vector<double>& v, double total) {
            return total > 0 ? *std::max_element(v.begin(), v.end())*double(ranks)/total : 1.;
        };
        return std::make_tuple(worst(load, total_load), worst(size, total_size),
                               *std::max_element(size.begin(), size.end()));
    };
    // Once a species plan is discarded the later cuts cannot recover it.
    // Prefer a feasible plan even if the other one saves a little work.
    auto priority = [&](const Directory& plan) {
        const auto [load, size, most] = imbalance(plan);
        return std::make_tuple(most > cap, std::max(load, size) > max_imbalance, load);
    };
    const auto in_order = deal(false);
    Directory owners = build(in_order);
    if (ranks == 1) return owners;
    auto first = priority(owners);
    if (const auto by_cost = deal(true); by_cost != in_order) {
        Directory costed = build(by_cost);
        if (const auto candidate = priority(costed); candidate < first) {
            owners = std::move(costed);
            first = candidate;
        }
    }
    if (!std::get<0>(first) && !std::get<1>(first)) return owners;
    // Over cap, over max_imbalance, the largest packed C of right atoms on a
    // rank, and the worse imbalance: the smaller the better.
    auto score = [&](const Directory& plan) {
        const auto [load, size, most] = imbalance(plan);
        const double worse = std::max({1., load, size});
        std::vector<std::set<int>> right(n);
        for (const auto& [k, r] : plan) right[std::size_t(r)].insert(k[1]);
        double c = 0;
        for (const auto& atoms : right) {
            double mine = 0;
            for (const int b : atoms) mine += held(b);
            c = std::max(c, mine);
        }
        return std::make_tuple(most > cap, worse > max_imbalance, c, worse);
    };
    auto best = score(owners);
    auto consider = [&](Directory plan) {
        if (const auto mine = score(plan); mine < best) {
            best = mine;
            owners = std::move(plan);
        }
    };
    // The outputs of the whole runs, right atom by right atom in the
    // species-interleaved order.
    std::vector<int> order(whole_b.begin(), whole_b.end());
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        return std::make_pair(place.at(x), x) < std::make_pair(place.at(y), y);
    });
    std::map<int, std::vector<const Run*>> runs_of;
    double whole_cost = 0, whole_bytes = 0;
    for (const auto& runs : by_left)
        for (const auto& run : runs)
            if (!run.dealt) {
                runs_of[(*run.begin)[1]].push_back(&run);
                for (auto k = run.begin; k != run.end; ++k) {
                    whole_cost += cost(*k);
                    whole_bytes += double(bytes(*k));
                }
            }
    std::vector<Key> line;
    for (const int b : order)
        for (const Run* run : runs_of.at(b))
            for (auto k = run->begin; k != run->end; ++k) line.push_back(*k);
    // The same outputs, those of the i-th of m atoms of a species spread evenly
    // over [i/m, (i+1)/m) and all species laid over each other, so any range of
    // them mixes the species in proportion. One species keeps the order above.
    struct Mark { double at; int b; Key k; };
    std::vector<Mark> marks;
    marks.reserve(line.size());
    for (const auto& [shape, atoms] : species)
        for (std::size_t i = 0; i < atoms.size(); ++i) {
            const auto& runs = runs_of.at(atoms[i]);
            std::size_t m = 0, j = 0;
            for (const Run* run : runs) m += run->n;
            for (const Run* run : runs)
                for (auto k = run->begin; k != run->end; ++k, ++j)
                    marks.push_back({(double(i)+(double(j)+.5)/double(m))/double(atoms.size()), atoms[i], *k});
        }
    std::sort(marks.begin(), marks.end(), [](const Mark& x, const Mark& y) {
        return std::tie(x.at, x.b, x.k) < std::tie(y.at, y.b, y.k);
    });
    std::vector<Key> mixed;
    mixed.reserve(marks.size());
    for (const auto& mark : marks) mixed.push_back(mark.k);
    // Deals the long runs as before and cuts the whole runs, in the given
    // order, into one range of equal weight per rank.
    auto cut = [&](const std::vector<Key>& keys, auto weight) {
        Directory plan;
        std::size_t dealt = 0;
        for (const auto& runs : by_left)
            for (const auto& run : runs)
                if (run.dealt)
                    for (auto k = run.begin; k != run.end; ++k) plan.emplace(*k, int(dealt++%n));
        double total = 0, done = 0;
        for (const Key& k : keys) total += weight(k);
        for (const Key& k : keys) {
            const double w = weight(k);
            plan.emplace(k, int(std::min(double(ranks-1), std::floor(double(ranks)*(done+w/2)/total))));
            done += w;
        }
        return plan;
    };
    if (!line.empty()) {
        consider(cut(line, [&](const Key& k) { return cost(k); }));
        consider(cut(line, [&](const Key& k) { return double(bytes(k)); }));
        consider(cut(mixed, [&](const Key& k) { return cost(k)/whole_cost + double(bytes(k))/whole_bytes; }));
    }
    Directory dealt_all;
    std::size_t index = 0;
    for (const auto& k : outputs) dealt_all.emplace_hint(dealt_all.end(), k, int(index++%n));
    consider(std::move(dealt_all));
    return owners;
}
// Exchange keys only. Chunk broadcasts to avoid a global MPI int displacement limit.
template<class Visit>
void visit_keys(MPI_Comm comm, int rank, int ranks, const std::vector<Key>& local, Visit visit) {
    for (int root=0; root<ranks; ++root) {
        unsigned long long n = rank == root ? local.size() : 0;
        MPI_Bcast(&n,1,MPI_UNSIGNED_LONG_LONG,root,comm);
        std::array<Key,256> page;
        for (unsigned long long i=0; i<n; i+=page.size()) {
            auto len = std::min<unsigned long long>(n-i,page.size());
            if (rank==root) std::copy_n(local.begin()+i,len,page.begin());
            MPI_Bcast(page[0].data(),int(5*len),MPI_INT,root,comm);
            for (size_t j=0; j<len; ++j) visit(page[j],root);
        }
    }
}
template<class T>
struct Store {
    Directory owner;
    std::map<Key,RI::Tensor<T>> local;
};

// Run f(i) for i < n on the OpenMP threads, one tile per iteration. The
// first exception is rethrown on the calling thread after the loop.
template<class F>
void parallel_tiles(std::size_t n,F f) {
    std::exception_ptr failure;
    #pragma omp parallel for schedule(dynamic,64)
    for (std::ptrdiff_t i=0; i<static_cast<std::ptrdiff_t>(n); ++i) {
        try {
            f(static_cast<std::size_t>(i));
        } catch (...) {
            #pragma omp critical(gdla_parallel_tiles)
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
}

// Complete a packed exchange on the private communicator. Post nothing
// until all ranks have successfully allocated both buffers and requests.
template<class T>
void exchange_packed(MPI_Comm comm, Verdict& verdict, std::map<int,std::vector<T>>& sends,
                     std::map<int,std::vector<T>>& recvs, int tag) {
    std::vector<MPI_Request> reqs;
    verdict.run([&] {
        auto chunks=[](std::size_t n){ return n/INT_MAX+(n%INT_MAX!=0); };
        std::size_t total_reqs=0;
        for (const auto& [peer,buf]:recvs) total_reqs+=chunks(buf.size());
        for (const auto& [peer,buf]:sends) total_reqs+=chunks(buf.size());
        reqs.reserve(total_reqs);
    });
    verdict.agree();
    auto post=[&](T* ptr,std::size_t n,int peer,bool is_recv) {
        while (n) {
            const int c=static_cast<int>(std::min<std::size_t>(n,INT_MAX));
            auto& req=reqs.emplace_back();
            if (is_recv) MPI_Irecv(ptr,c,datatype<T>(),peer,tag,comm,&req);
            else MPI_Isend(ptr,c,datatype<T>(),peer,tag,comm,&req);
            ptr+=c; n-=static_cast<std::size_t>(c);
        }
    };
    for (auto& [peer,buf]:recvs) post(buf.data(),buf.size(),peer,true);
    for (auto& [peer,buf]:sends) post(buf.data(),buf.size(),peer,false);
    for (std::size_t i=0; i<reqs.size();) {
        const int n=static_cast<int>(std::min<std::size_t>(reqs.size()-i,INT_MAX));
        MPI_Waitall(n,reqs.data()+i,MPI_STATUSES_IGNORE);
        i+=static_cast<std::size_t>(n);
    }
}

// A block present in keep stays even when it falls below the threshold.
template<class T, class ShapeFn>
Store<T> distribute_shaped(MPI_Comm comm,int rank,int ranks,Cell period,
                           const ShapeFn& shape_fn,const Native<T>& input,double threshold,
                           const Directory* destinations=nullptr,const Directory* keep=nullptr,bool direct_w=false) {
    using Tile = RI::Tensor<T>;
    Verdict verdict(comm);
    std::map<Key,std::vector<const Tile*>> aliases;
    std::vector<Key> keys;
    bool valid = true;
    verdict.run([&] {
        for (const auto& [a,row] : input) for (const auto& [br,t] : row) {
            if (is_absent_tile(t)) continue;
            auto k = key(a,br.first,displacement(br.second,{},{},period));
            RI::Shape_Vector expected;
            try {
                expected = shape_fn(k);
            } catch (const std::out_of_range&) {
                valid = false;
                continue;
            } catch (const std::invalid_argument&) {
                valid = false;
                continue;
            }
            if (!has_valid_shape_and_storage(t, expected)) valid=false;
            else aliases[k].push_back(&t);
        }
        if (valid) {
            keys.reserve(aliases.size());
            for (const auto& it : aliases) keys.push_back(it.first);
        }
    });
    verdict.agree();
    require(comm,valid,"Invalid periodic input atom, shape or backing storage");
    std::map<Key,std::vector<int>> senders;
    visit_keys(comm,rank,ranks,keys,[&](const Key& k,int r){
        verdict.run([&]{ senders[k].push_back(r); });
    });
    auto weight = [&](const Key& k){return sizeof(T)*std::size_t(count(shape_fn(k)));};
    // A screened W block with one contributor can go straight to its
    // final owner. Keep coalesced transfers for small tiles and retain
    // the ordinary fold before screening when several ranks contribute.
    int direct=direct_w && !destinations && !senders.empty();
    if (direct) verdict.run([&] {
        for (const auto& [k,r]:senders)
            if (r.size()!=1 || weight(k)<64*1024) { direct=0; break; }
    });
    MPI_Allreduce(MPI_IN_PLACE,&direct,1,MPI_INT,MPI_MIN,comm);
    verdict.agree();
    if (direct) {
        // A single sender can still hold periodic aliases. Reduce
        // those in the original order and retain them through Waitall.
        std::map<Key,Tile> folded;
        std::map<Key,const Tile*> source;
        verdict.run([&] {
            std::vector<std::pair<const Key*,const std::vector<const Tile*>*>> entries;
            entries.reserve(aliases.size());
            for (const auto& entry : aliases) entries.emplace_back(&entry.first,&entry.second);
            std::vector<Tile> folded_vec(entries.size());
            std::vector<const Tile*> src_vec(entries.size(),nullptr);
            std::vector<char> kept_flag(entries.size(),0);
            parallel_tiles(entries.size(),[&](std::size_t i) {
                const auto& k=*entries[i].first;
                const auto& parts=*entries[i].second;
                const Tile* t=parts.front();
                if (parts.size()>1) {
                    Tile sum(shape_fn(k));
                    for (auto p:parts) sum+=*p;
                    folded_vec[i]=std::move(sum);
                    t=&folded_vec[i];
                }
                // LibRI's infinity norm is max(0, abs(t_i)...).
                if (threshold<0 || std::any_of(std::begin(*t->data),std::end(*t->data),
                        [threshold](const T& x){return std::abs(x)>threshold;})) {
                    kept_flag[i]=1;
                    src_vec[i]=t;
                }
            });
            keys.clear();
            keys.reserve(entries.size());
            for (std::size_t i=0;i<entries.size();++i) {
                if (!kept_flag[i]) continue;
                const auto& k=*entries[i].first;
                keys.push_back(k);
                if (entries[i].second->size()>1) {
                    auto it=folded.emplace_hint(folded.end(),k,std::move(folded_vec[i]));
                    source.emplace_hint(source.end(),k,&it->second);
                } else {
                    source.emplace_hint(source.end(),k,src_vec[i]);
                }
            }
        });
        verdict.agree();
        std::vector<Key> retained;
        visit_keys(comm,rank,ranks,keys,[&](const Key& k,int) {
            verdict.run([&]{retained.push_back(k);});
        });
        verdict.agree();
        Store<T> result;
        struct Transfer { const T* src; T* dst; int n,peer; };
        struct SelfCopy { const T* src; T* dst; int n; };
        std::vector<Transfer> moves;
        std::vector<SelfCopy> self_copies;
        std::vector<MPI_Request> requests;
        verdict.run([&] {
            result.owner=place(retained,ranks,weight);
            for (const auto& [k,to]:result.owner) {
                const int from=senders.at(k).front();
                if (from!=rank && to!=rank) continue;
                const auto shape=shape_fn(k);
                const int n=count(shape);
                auto* dst=to==rank ? result.local.try_emplace(k,shape).first->second.ptr() : nullptr;
                const auto* src=from==rank ? source.at(k)->ptr() : nullptr;
                if (from==to) self_copies.push_back({src,dst,n});
                else moves.push_back({src,dst,n,to==rank ? from : to});
            }
            parallel_tiles(self_copies.size(),[&](std::size_t i) {
                std::copy_n(self_copies[i].src,self_copies[i].n,self_copies[i].dst);
            });
            requests.resize(moves.size());
        });
        verdict.agree();
        // All peers traverse the same ordered directory. Allocate and
        // validate everything before posting the first transfer.
        for (std::size_t i=0;i<moves.size();++i) {
            const auto& m=moves[i];
            if (m.dst) MPI_Irecv(m.dst,m.n,datatype<T>(),m.peer,0,comm,&requests[i]);
            else MPI_Isend(m.src,m.n,datatype<T>(),m.peer,0,comm,&requests[i]);
        }
        for (std::size_t i=0;i<requests.size();) {
            const int n=static_cast<int>(std::min<std::size_t>(requests.size()-i,INT_MAX));
            MPI_Waitall(n,requests.data()+i,MPI_STATUSES_IGNORE);
            i+=std::size_t(n);
        }
        return result;
    }
    Directory first;
    std::map<int,std::vector<T>> send_bufs,recv_bufs;
    verdict.run([&] {
        keys.clear();
        keys.reserve(senders.size());
        for (const auto& it : senders) keys.push_back(it.first);
        first = place(keys,ranks,weight);
        // Lay out every send buffer first, then fill the tiles in parallel.
        struct Pack { const std::vector<const Tile*>* parts; RI::Shape_Vector dims; int owner; std::size_t offset; };
        std::vector<Pack> packs;
        std::map<int,std::size_t> send_sizes,recv_sizes;
        for (const auto& [k,contributors] : senders) {
            int owner = first.at(k);
            if (rank!=owner && !aliases.count(k)) continue;
            auto dims = shape_fn(k);
            const auto n = static_cast<std::size_t>(count(dims));
            for (int r : contributors) {
                if (rank==r) {
                    if (rank!=owner) {
                        auto& size = send_sizes[owner];
                        packs.push_back({&aliases.at(k),dims,owner,size});
                        size += n;
                    }
                } else if (rank==owner) {
                    recv_sizes[r] += n;
                }
            }
        }
        for (const auto& [peer,tot] : send_sizes) send_bufs[peer].resize(tot);
        for (const auto& [peer,tot] : recv_sizes) recv_bufs[peer].resize(tot);
        std::vector<T*> bases(packs.size());
        for (std::size_t i=0; i<packs.size(); ++i) bases[i] = send_bufs.at(packs[i].owner).data()+packs[i].offset;
        parallel_tiles(packs.size(),[&](std::size_t i) {
            const auto& pack = packs[i];
            const auto& parts = *pack.parts;
            const int n = count(pack.dims);
            if (parts.size()==1) {
                std::copy_n(parts.front()->ptr(),n,bases[i]);
            } else {
                Tile partial(pack.dims);
                for (auto part : parts) partial += *part;
                std::copy_n(partial.ptr(),n,bases[i]);
            }
        });
    });
    exchange_packed(comm,verdict,send_bufs,recv_bufs,0);
    std::map<Key,Tile> combined;
    verdict.run([&] {
        // Find every owned tile's contributions in contributor order, sum the
        // tiles in parallel and keep the map insertion serial and ordered.
        struct Sum { const Key* key; RI::Shape_Vector dims; std::size_t first,last; };
        struct Part { const std::vector<const Tile*>* local; const T* remote; };
        std::vector<Sum> sums;
        std::vector<Part> parts;
        std::map<int,std::size_t> recv_pos;
        for (const auto& [k,contributors] : senders) {
            int owner = first.at(k);
            if (rank!=owner) continue;
            auto dims = shape_fn(k);
            const auto n = static_cast<std::size_t>(count(dims));
            const auto begin = parts.size();
            for (int r : contributors) {
                if (r==rank) {
                    parts.push_back({&aliases.at(k),nullptr});
                } else {
                    auto& off = recv_pos[r];
                    parts.push_back({nullptr,recv_bufs.at(r).data()+off});
                    off += n;
                }
            }
            sums.push_back({&k,std::move(dims),begin,parts.size()});
        }
        std::vector<Tile> tiles(sums.size());
        std::vector<char> kept(sums.size(),0);
        parallel_tiles(sums.size(),[&](std::size_t i) {
            const auto& job = sums[i];
            Tile sum(job.dims);
            const int n = count(job.dims);
            for (auto p=job.first; p<job.last; ++p) {
                if (parts[p].local) {
                    for (auto part : *parts[p].local) sum += *part;
                } else {
                    T* dst = sum.ptr();
                    const T* src = parts[p].remote;
                    for (int e=0; e<n; ++e) dst[e] += src[e];
                }
            }
            kept[i] = sum.norm(std::numeric_limits<double>::max()) > threshold || (keep && keep->count(*job.key));
            tiles[i] = std::move(sum);
        });
        for (std::size_t i=0; i<sums.size(); ++i)
            if (kept[i]) combined.emplace_hint(combined.end(),*sums[i].key,std::move(tiles[i]));
        keys.clear();
        keys.reserve(combined.size());
        for (const auto& it : combined) keys.push_back(it.first);
    });
    verdict.agree();
    std::vector<Key> retained;
    visit_keys(comm,rank,ranks,keys,[&](const Key& k,int){
        verdict.run([&]{ retained.push_back(k); });
    });
    verdict.agree();
    Store<T> result;
    std::map<int,std::vector<std::pair<Key,int>>> recv_items;
    verdict.run([&] {
        // A distributed inner product needs only the intersection, at the
        // owners of the other operand. Ordinary inputs are balanced by size.
        if (destinations) {
            for (const Key& k : retained) {
                auto it = destinations->find(k);
                if (it != destinations->end()) result.owner.insert(*it);
            }
        } else result.owner = place(retained,ranks,weight);
        send_bufs.clear(); recv_bufs.clear();
        struct SendPack { Tile tile; int to; std::size_t off; int n; };
        std::vector<SendPack> send_packs;
        std::map<int,std::size_t> send_sizes;
        for (const auto& [k,to] : result.owner) {
            int from = first.at(k);
            if (rank!=from && rank!=to) continue;
            if (from==to) {
                result.local.insert(combined.extract(k));
            } else if (rank==from) {
                auto node = combined.extract(k);
                const int n = count(node.mapped().shape);
                auto& off = send_sizes[to];
                send_packs.push_back({std::move(node.mapped()),to,off,n});
                off += static_cast<std::size_t>(n);
            } else {
                recv_items[from].emplace_back(k,count(shape_fn(k)));
            }
        }
        for (const auto& [peer,tot] : send_sizes) send_bufs[peer].resize(tot);
        std::vector<T*> send_dsts(send_packs.size());
        for (std::size_t i=0; i<send_packs.size(); ++i)
            send_dsts[i] = send_bufs.at(send_packs[i].to).data()+send_packs[i].off;
        parallel_tiles(send_packs.size(),[&](std::size_t i) {
            std::copy_n(send_packs[i].tile.ptr(),send_packs[i].n,send_dsts[i]);
        });
        for (const auto& [peer,items] : recv_items) {
            std::size_t tot=0;
            for (const auto& [k,n] : items) tot+=static_cast<std::size_t>(n);
            recv_bufs[peer].resize(tot);
        }
    });
    exchange_packed(comm,verdict,send_bufs,recv_bufs,1);
    verdict.run([&] {
        struct UnpackCopy { const T* src; T* dst; int n; };
        std::vector<UnpackCopy> copies;
        for (const auto& [peer,items] : recv_items) {
            const auto& buf = recv_bufs.at(peer);
            std::size_t off=0;
            for (const auto& [k,n] : items) {
                auto [it,fresh] = result.local.emplace(k,Tile(shape_fn(k)));
                copies.push_back({buf.data()+off,it->second.ptr(),n});
                off += static_cast<std::size_t>(n);
            }
        }
        parallel_tiles(copies.size(),[&](std::size_t i) {
            std::copy_n(copies[i].src,copies[i].n,copies[i].dst);
        });
    });
    verdict.agree();
    return result;
}

template<class T>
Store<T> distribute(MPI_Comm comm,int rank,int ranks,Cell period,const Basis& ao,const Basis& aux,
                    Field f,const Native<T>& input,double threshold) {
    return distribute_shaped(comm,rank,ranks,period,
        [&](const Key& k) { return shape(f,k,ao,aux); },input,threshold);
}
} // namespace gdla::contractions::periodic_detail
